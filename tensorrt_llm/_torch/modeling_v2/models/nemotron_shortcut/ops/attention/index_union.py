# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for selection membership words, ascending union, and SMEM MTP union."""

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
    assert union.dtype == torch.int32 and union.stride(1) == 1
    assert union.shape[0] >= num_tiles and union.shape[1] >= w * topk
    assert union_mask.dtype == torch.uint8 and union_mask.stride(1) == 1
    assert union_mask.shape[0] >= num_tiles and union_mask.shape[1] >= w * topk
    assert union_count.dtype == torch.int32 and union_count.numel() >= num_tiles


class MtpUnionSmem(OpWrapper):
    """Compute O(1)-in-seqlen sorted union and compact uint8 row masks for ``1 <= w <= 4`` rows/req."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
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


class IndexUnion(OpWrapper):
    """Build per-row membership words and ascending key-position unions for query row tiles.

    For every row tile ``t`` (rows ``tile_row0[t] .. + tile_rows[t]``, consecutive rows of one
    request in increasing length order): write each row's membership words in ``bits`` (unless
    ``single_row=True``, which sorts each single row directly in SMEM without touching ``bits`` or
    ``scratch``), then write the ascending union to ``union[t, :count]`` and ``count`` to
    ``union_count[t]``; with ``pad=True``, fill ``union[t, count:topk]`` with ``-1``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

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
        Cell(
            why="single_row SMEM sort with non-power-of-two topk and permuted tile_row0",
            spec=dict(
                rows_per_tile=(1, 1, 1), lens=(8192, 120, 4096), topk=192, pad=True, single_row=True
            ),
        ),
    )

    note = """
    Each program clears and sets its tile's words (plain stores, then relaxed atomic ORs) and
    then reads them back through L2, each phase closed by a CTA barrier. With `single_row=True`,
    each single-row tile is sorted directly in SMEM without reading or writing `bits`/`scratch`.
    """

    def __call__(
        self,
        indices: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        bits: torch.Tensor,
        scratch: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
        pad: bool = False,
        expand: bool = False,
        row_programs: int = 0,
        single_row: bool = False,
    ) -> torch.Tensor:
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return union_count
        topk = indices.shape[1]
        if single_row:
            if not (pad and not expand and row_programs == 0 and 0 < topk <= 4096):
                raise ValueError(
                    "IndexUnion(single_row=True) requires pad=True, expand=False, "
                    f"row_programs=0, and 0 < topk <= 4096 (got topk={topk}, pad={pad}, "
                    f"expand={expand}, row_programs={row_programs})"
                )
            block_topk = triton.next_power_of_2(topk)
            _sort_rows_smem_kernel[(num_tiles,)](
                indices,
                indices.stride(0),
                tile_row0,
                union,
                union.stride(0),
                union_count,
                TOPK=topk,
                BLOCK_TOPK=block_topk,
                num_warps=4,
            )
            return union_count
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
        _index_union_kernel[(num_tiles,)](
            indices,
            indices.stride(0),
            row_len,
            tile_row0,
            tile_rows,
            bits,
            bits.stride(0),
            scratch,
            scratch.stride(0),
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
        indices,
        row_len,
        tile_row0,
        tile_rows,
        bits,
        scratch,
        union,
        union_count,
        pad=False,
        expand=False,
        row_programs=0,
        single_row=False,
    ):
        """Return ``(union, union_count)`` as fresh torch tensors without mutating inputs."""
        del row_len, bits, scratch, pad, expand, row_programs, single_row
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
        indices,
        row_len,
        tile_row0,
        tile_rows,
        bits,
        scratch,
        union,
        union_count,
        pad=False,
        expand=False,
        row_programs=0,
        single_row=False,
    ) -> None:
        words = (int(row_len.max()) + 31) // 32 if row_len.numel() else 0
        if single_row:
            assert (
                pad
                and not expand
                and row_programs == 0
                and 0 < indices.shape[1] <= 4096
                and (tile_rows.numel() == 0 or bool((tile_rows == 1).all()))
            ), "IndexUnion(single_row=True) requires single-row padded tiles with topk <= 4096"
        else:
            assert (
                bits.dtype == torch.int32
                and bits.stride(1) == 1
                and bits.shape[1] >= words
                and scratch.dtype == torch.int32
                and scratch.stride(1) == 1
                and (expand or scratch.shape[1] >= 2 * words)
            ), "IndexUnion received undersized bits or scratch buffer"
        assert (
            indices.dtype == torch.int32
            and indices.stride(1) == 1
            and row_len.dtype == torch.int32
            and union.dtype == torch.int32
            and union.stride(1) == 1
            and (not pad or union.shape[1] >= indices.shape[1])
            and union_count.dtype == torch.int32
            and tile_row0.dtype == torch.int32
            and tile_rows.dtype == torch.int32
            and (not row_programs or tile_rows.numel() == 0 or int(tile_rows.max()) <= row_programs)
        ), "IndexUnion received unsupported inputs"


index_union = IndexUnion()

__all__ = ["IndexUnion", "MtpUnionSmem", "index_union", "mtp_union_smem", "mtp_union_smem_op"]
