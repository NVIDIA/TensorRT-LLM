# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for selection membership words, ascending union, SMEM sort, and MTP union."""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.attention.index_union import (
    _index_bits_kernel,
    _index_union_kernel,
    _mtp_union_smem_kernel,
    _sort_rows_smem_kernel,
)


def _validate_mtp_union_smem(
    indices: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    w: int,
) -> None:
    assert 1 <= w <= 4, f"MtpUnionSmem requires 1 <= w <= 4, got {w}"
    assert indices.ndim == 2 and indices.dtype == torch.int32 and indices.stride(1) == 1
    n_rows, topk = indices.shape
    assert n_rows % w == 0 and topk > 0
    num_tiles = n_rows // w
    cap = triton.next_power_of_2(w * topk)
    assert scratch.dtype == torch.int32 and scratch.is_contiguous()
    assert scratch.numel() >= num_tiles * cap
    assert union.ndim == 2 and union.dtype == torch.int32 and union.stride(1) == 1
    assert union.shape[0] >= num_tiles and union.shape[1] >= w * topk
    assert union_mask.ndim == 2 and union_mask.dtype == torch.uint8 and union_mask.stride(1) == 1
    assert union_mask.shape[0] >= num_tiles and union_mask.shape[1] >= w * topk
    assert (
        union_count.ndim == 1
        and union_count.dtype == torch.int32
        and union_count.stride(0) == 1
        and union_count.shape[0] >= num_tiles
    )


class MtpUnionSmem(OpWrapper):
    """Compute O(1)-in-seqlen sorted union and compact uint8 row masks for ``1 <= w <= 4`` rows/req."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="MTP width-3 decode verify union with compact uint8 mask",
            spec=dict(tiles=4, w=3, topk=256),
        ),
        Cell(
            why="MTP width-4 decode verify union with sparse -1 padding",
            spec=dict(tiles=2, w=4, topk=192),
        ),
    )

    def __call__(
        self,
        indices: torch.Tensor,
        scratch: torch.Tensor,
        union: torch.Tensor,
        union_mask: torch.Tensor,
        union_count: torch.Tensor,
        w: int,
    ) -> torch.Tensor:
        _validate_mtp_union_smem(indices, scratch, union, union_mask, union_count, w)
        n_rows, topk = indices.shape
        num_tiles = n_rows // w
        if num_tiles == 0:
            return union_count
        cap = triton.next_power_of_2(w * topk)
        _mtp_union_smem_kernel[(num_tiles,)](
            indices,
            indices.stride(0),
            scratch,
            union,
            union.stride(0),
            union_mask,
            union_mask.stride(0),
            union_count,
            W=w,
            TOPK=topk,
            CAP=cap,
            num_warps=16,
        )
        return union_count

    def reference(
        self,
        indices: torch.Tensor,
        scratch: torch.Tensor,
        union: torch.Tensor,
        union_mask: torch.Tensor,
        union_count: torch.Tensor,
        w: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del scratch
        n_rows = indices.shape[0]
        num_tiles = n_rows // w
        out_union = torch.full_like(union, -1)
        out_mask = torch.zeros_like(union_mask)
        out_count = torch.zeros_like(union_count)
        for t in range(num_tiles):
            tile = indices[t * w : (t + 1) * w]
            uniq = torch.unique(tile[tile >= 0])
            cnt = uniq.numel()
            out_count[t] = cnt
            if cnt == 0:
                continue
            out_union[t, :cnt] = uniq.to(out_union.dtype)
            mask = torch.zeros((cnt,), dtype=torch.int32, device=indices.device)
            for r in range(w):
                row_vals = tile[r]
                row_vals = row_vals[row_vals >= 0]
                if row_vals.numel():
                    present = torch.isin(uniq, row_vals)
                    mask |= present.to(torch.int32) << r
            out_mask[t, :cnt] = mask.to(torch.uint8)
        return out_union, out_mask, out_count

    def is_valid(
        self,
        indices: torch.Tensor,
        scratch: torch.Tensor,
        union: torch.Tensor,
        union_mask: torch.Tensor,
        union_count: torch.Tensor,
        w: int,
    ) -> None:
        _validate_mtp_union_smem(indices, scratch, union, union_mask, union_count, w)


mtp_union_smem_op = MtpUnionSmem()


def mtp_union_smem(
    indices: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    w: int,
) -> torch.Tensor:
    """Compute O(1)-in-seqlen sorted union and compact uint8 row-membership masks for w<=4 rows/req."""
    return mtp_union_smem_op(indices, scratch, union, union_mask, union_count, w)


class SortRowsSmem(OpWrapper):
    """Sort single-row selection tiles directly in SMEM, padding invalid slots with ``-1``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="SMEM row sort with non-power-of-two topk and permuted tile_row0",
            spec=dict(lens=(8192, 120, 4096), topk=192),
        ),
    )

    note = """
    Sorts each addressed row's non-negative indices in ascending order in SMEM without allocating
    or touching membership bitmask or scratch buffers, and pads the tail to `topk` with `-1`.
    """

    def __call__(
        self,
        indices: torch.Tensor,
        tile_row0: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
    ) -> torch.Tensor:
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return union_count
        topk = indices.shape[1]
        if not 0 < topk <= 4096:
            raise ValueError(f"SortRowsSmem requires 0 < topk <= 4096, got {topk}")
        _sort_rows_smem_kernel[(num_tiles,)](
            indices,
            indices.stride(0),
            tile_row0,
            union,
            union.stride(0),
            union_count,
            TOPK=topk,
            BLOCK_TOPK=triton.next_power_of_2(topk),
            num_warps=4,
        )
        return union_count

    def reference(
        self,
        indices: torch.Tensor,
        tile_row0: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(union, union_count)`` with each addressed row sorted and ``-1`` padded."""
        out = torch.full_like(union, -1)
        counts = torch.zeros_like(union_count)
        for t, row in enumerate(tile_row0.tolist()):
            chosen = indices[row]
            valid = torch.sort(chosen[chosen >= 0]).values
            out[t, : valid.numel()] = valid.to(out.dtype)
            counts[t] = valid.numel()
        return out, counts

    def is_valid(
        self,
        indices: torch.Tensor,
        tile_row0: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
    ) -> None:
        assert indices.ndim == 2 and indices.dtype == torch.int32 and indices.stride(1) == 1
        n_rows, topk = indices.shape
        assert 0 < topk <= 4096
        assert tile_row0.ndim == 1 and tile_row0.dtype == torch.int32 and tile_row0.stride(0) == 1
        num_tiles = tile_row0.numel()
        assert (
            union.ndim == 2
            and union.dtype == torch.int32
            and union.stride(1) == 1
            and union.shape[0] >= num_tiles
            and union.shape[1] >= topk
        )
        assert (
            union_count.ndim == 1
            and union_count.dtype == torch.int32
            and union_count.stride(0) == 1
            and union_count.shape[0] >= num_tiles
        )
        if num_tiles > 0:
            assert bool(((tile_row0 >= 0) & (tile_row0 < n_rows)).all())


sort_rows_smem_op = SortRowsSmem()


def sort_rows_smem(
    indices: torch.Tensor,
    tile_row0: torch.Tensor,
    union: torch.Tensor,
    union_count: torch.Tensor,
) -> torch.Tensor:
    """Sort single-row selection tiles directly in SMEM, padding invalid slots with ``-1``."""
    return sort_rows_smem_op(indices, tile_row0, union, union_count)


class IndexUnion(OpWrapper):
    """Build per-row membership words and ascending key-position unions for query row tiles.

    For every row tile ``t`` (rows ``tile_row0[t] .. + tile_rows[t]``, consecutive rows of one
    request in increasing length order): write each row's membership words in ``bits``, then write
    the ascending union to ``union[t, :count]`` and ``count`` to ``union_count[t]``; with
    ``pad=True``, fill ``union[t, count:topk]`` with ``-1``. Pass ``scratch=None`` when
    ``expand=True`` to omit the unused scratch buffer.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: verify rows of one request share a tile",
            spec=dict(rows_per_tile=(3, 3, 1), lens=(9000, 2500, 700)),
        ),
        Cell(
            why="decode rows sorted one by one, padded with -1",
            spec=dict(rows_per_tile=(1, 1, 1), lens=(131072, 9000, 700), pad=True),
        ),
        Cell(
            why="prefill tiles of consecutive rows, written by expansion",
            spec=dict(rows_per_tile=(16, 16, 5), lens=(1000, 4200, 8400), expand=True),
        ),
    )

    note = """
    Each program clears and sets its tile's words (plain stores, then relaxed atomic ORs) and
    then reads them back through L2, each phase closed by a CTA barrier. When `expand=True`, the
    kernel does not touch `scratch`, so callers may pass `scratch=None`.
    """

    def __call__(
        self,
        indices: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        bits: torch.Tensor,
        scratch: torch.Tensor | None,
        union: torch.Tensor,
        union_count: torch.Tensor,
        pad: bool = False,
        expand: bool = False,
        row_programs: int = 0,
    ) -> torch.Tensor:
        if not expand and scratch is None:
            raise ValueError("IndexUnion requires scratch when expand=False")
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return union_count
        topk = indices.shape[1]
        if row_programs:
            _index_bits_kernel[(num_tiles, row_programs)](
                indices,
                indices.stride(0),
                row_len,
                tile_row0,
                tile_rows,
                bits,
                bits.stride(0),
                TOPK=topk,
                BLOCK_E=1024,
                num_warps=4,
            )
        # When expand=True, scratch is compile-time dead in _index_union_kernel.
        scratch_buf = union if expand else scratch
        assert scratch_buf is not None
        scratch_stride = 0 if expand else scratch_buf.stride(0)
        _index_union_kernel[(num_tiles,)](
            indices,
            indices.stride(0),
            row_len,
            tile_row0,
            tile_rows,
            bits,
            bits.stride(0),
            scratch_buf,
            scratch_stride,
            union,
            union.stride(0),
            union_count,
            TOPK=topk,
            BLOCK_E=4096,
            BLOCK_W=128 if expand else 1024,
            PAD=pad,
            EXPAND=expand,
            BITS_DONE=row_programs > 0,
            num_warps=8,
        )
        return union_count

    def reference(
        self,
        indices: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        bits: torch.Tensor,
        scratch: torch.Tensor | None,
        union: torch.Tensor,
        union_count: torch.Tensor,
        pad: bool = False,
        expand: bool = False,
        row_programs: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(union, union_count)`` as fresh torch tensors without mutating inputs."""
        del row_len, bits, scratch, pad, expand, row_programs
        out = torch.full_like(union, -1)
        counts = torch.zeros_like(union_count)
        for t, (row0, n) in enumerate(zip(tile_row0.tolist(), tile_rows.tolist())):
            chosen = indices[row0 : row0 + n].flatten()
            chosen = torch.unique(chosen[chosen >= 0])
            out[t, : chosen.numel()] = chosen.to(out.dtype)
            counts[t] = chosen.numel()
        return out, counts

    def is_valid(
        self,
        indices: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        bits: torch.Tensor,
        scratch: torch.Tensor | None,
        union: torch.Tensor,
        union_count: torch.Tensor,
        pad: bool = False,
        expand: bool = False,
        row_programs: int = 0,
    ) -> None:
        assert indices.ndim == 2 and indices.dtype == torch.int32 and indices.stride(1) == 1
        n_rows, topk = indices.shape
        assert topk > 0
        for name, vec in (
            ("row_len", row_len),
            ("tile_row0", tile_row0),
            ("tile_rows", tile_rows),
            ("union_count", union_count),
        ):
            assert vec.ndim == 1 and vec.dtype == torch.int32 and vec.stride(0) == 1, (
                f"IndexUnion {name} must be a contiguous 1-D int32 tensor"
            )
        num_tiles = tile_row0.numel()
        assert tile_rows.numel() == num_tiles
        assert union_count.shape[0] >= num_tiles
        assert bits.ndim == 2 and bits.dtype == torch.int32 and bits.stride(1) == 1
        assert (
            union.ndim == 2
            and union.dtype == torch.int32
            and union.stride(1) == 1
            and union.shape[0] >= num_tiles
        )
        assert row_programs >= 0
        if not expand:
            assert (
                scratch is not None
                and scratch.ndim == 2
                and scratch.dtype == torch.int32
                and scratch.stride(1) == 1
                and scratch.shape[0] >= num_tiles
            ), "IndexUnion requires a 2-D contiguous int32 scratch buffer when expand=False"
        intervals: list[tuple[int, int]] = []
        for t, (row0, n) in enumerate(zip(tile_row0.tolist(), tile_rows.tolist())):
            assert n >= 1, f"IndexUnion tile {t} must address at least one row"
            assert 0 <= row0 and row0 + n <= n_rows
            assert row0 + n <= row_len.shape[0] and row0 + n <= bits.shape[0]
            assert not row_programs or n <= row_programs
            intervals.append((row0, row0 + n))
            last_len = int(row_len[row0 + n - 1])
            assert last_len >= 0
            words = (last_len + 31) // 32
            assert bits.shape[1] >= words
            if not expand:
                assert scratch is not None and scratch.shape[1] >= 2 * words
            tile_vals = indices[row0 : row0 + n]
            valid_vals = tile_vals[tile_vals >= 0]
            if valid_vals.numel() > 0:
                assert int((valid_vals >> 5).max()) < words
            required_cap = min(n * topk, words * 32)
            if pad:
                required_cap = max(required_cap, topk)
            assert union.shape[1] >= required_cap, (
                f"IndexUnion tile {t} needs union width >= {required_cap}, got {union.shape[1]}"
            )
        intervals.sort()
        for (_, prev_end), (start, _) in zip(intervals, intervals[1:]):
            assert prev_end <= start, (
                f"IndexUnion tiles must address disjoint rows; overlap at row {start}"
            )


index_union = IndexUnion()

__all__ = [
    "IndexUnion",
    "MtpUnionSmem",
    "SortRowsSmem",
    "index_union",
    "mtp_union_smem",
    "mtp_union_smem_op",
    "sort_rows_smem",
    "sort_rows_smem_op",
]
