# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for NVFP4 KV decoding and union-of-rows sparse GQA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.attention.union_sparse_attention import (
    MAX_SPLITS,
    TILE_QUERY_ROWS,
    _decode_kv_kernel,
    _union_merge_kernel,
    _union_sparse_attention_kernel,
)
from .qsa_paged_sparse_gqa_nvfp4 import _dequantize_tokens


@dataclass(frozen=True)
class SplitHalfKv:
    """Decoded FP16 K and V planes with even and odd head halves stored separately."""

    k: torch.Tensor
    v: torch.Tensor


def _validate_kv_scales(kv_scale_quant_orig: torch.Tensor, device: torch.device) -> None:
    """Validate that kv_scale_quant_orig is a packed 1-D FP32 vector on the target device."""
    if (
        kv_scale_quant_orig.ndim != 1
        or kv_scale_quant_orig.shape[0] < 3
        or kv_scale_quant_orig.stride(0) != 1
        or kv_scale_quant_orig.dtype != torch.float32
        or kv_scale_quant_orig.device != device
    ):
        raise ValueError(
            "kv_scale_quant_orig must be a contiguous 1-D FP32 tensor with at least 3 entries "
            "on the query device"
        )


def rows_per_tile(heads_per_kv: int) -> int:
    """Return the largest power-of-two request row count fitting one 128-row tensor-core tile."""
    return 1 << max(0, (TILE_QUERY_ROWS // max(1, heads_per_kv)).bit_length() - 1)


class DecodeKvNvfp4(OpWrapper):
    """Decode requested NVFP4 K and V tokens from the paged pool into contiguous FP16 buffers.

    Returns ``SplitHalfKv`` with even and odd head halves separated, or a single
    ``[2, rows, Hkv, D]`` tensor in natural element order when ``natural=True``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one prompt and a prompt after a cached prefix", spec=dict(lens=(8400, 3000))),
    )

    @overload
    def __call__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: Literal[False] = False,
    ) -> SplitHalfKv: ...

    @overload
    def __call__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: Literal[True],
    ) -> torch.Tensor: ...

    def __call__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: bool = False,
    ) -> SplitHalfKv | torch.Tensor:
        _, num_kv_heads, tokens_per_block, packed = k_cache.shape
        head_dim = 2 * packed
        kv = torch.zeros(
            2, total_rows, num_kv_heads, head_dim, dtype=torch.float16, device=k_cache.device
        )
        k, v = kv[0], kv[1]
        result: SplitHalfKv | torch.Tensor = kv if natural else SplitHalfKv(k=k, v=v)
        if total_rows == 0 or requests.numel() == 0:
            return result
        grid = (triton.cdiv(max_length, tokens_per_block), requests.numel(), num_kv_heads)
        _decode_kv_kernel[grid](
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            block_table,
            requests,
            lengths,
            bases,
            k,
            v,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            k_scale_cache.stride(0),
            k_scale_cache.stride(1),
            v_scale_cache.stride(0),
            v_scale_cache.stride(1),
            block_table.stride(0),
            TOKENS_PER_BLOCK=tokens_per_block,
            HEAD_DIM=head_dim,
            NATURAL=natural,
            num_warps=4,
        )
        return result

    @overload
    def reference(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: Literal[False] = False,
    ) -> SplitHalfKv: ...

    @overload
    def reference(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: Literal[True],
    ) -> torch.Tensor: ...

    def reference(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: bool = False,
    ) -> SplitHalfKv | torch.Tensor:
        """Decode the requested pages in PyTorch; rows not covered by any request stay zero."""
        del max_length
        tokens_per_block = k_cache.shape[2]
        one = torch.ones((), dtype=torch.float32, device=k_cache.device)
        outs: list[torch.Tensor] = []
        for cache, scales, grouped in (
            (k_cache, k_scale_cache, False),
            (v_cache, v_scale_cache, True),
        ):
            out = torch.zeros(
                total_rows,
                cache.shape[1],
                2 * cache.shape[3],
                dtype=torch.float16,
                device=cache.device,
            )
            for b, n, base in zip(requests.tolist(), lengths.tolist(), bases.tolist()):
                if n <= 0:
                    continue
                pos = torch.arange(n, device=cache.device)
                pages = block_table[b, pos // tokens_per_block].long()
                values = _dequantize_tokens(
                    cache, scales, pages, pos % tokens_per_block, one, grouped
                )
                if not natural:
                    values = torch.cat((values[..., 0::2], values[..., 1::2]), -1)
                out[base : base + n] = values.half()
            outs.append(out)
        return torch.stack(outs) if natural else SplitHalfKv(k=outs[0], v=outs[1])

    def is_valid(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: bool = False,
    ) -> None:
        del natural
        assert k_cache.ndim == 4 and v_cache.ndim == 4
        assert k_cache.dtype == torch.uint8 and v_cache.dtype == torch.uint8
        assert v_cache.shape == k_cache.shape
        assert k_cache.stride(3) == 1 and v_cache.stride(3) == 1
        num_pages, num_kv_heads, tokens_per_block, packed = k_cache.shape
        head_dim = 2 * packed
        assert head_dim >= 32 and (head_dim & (head_dim - 1)) == 0
        # The standalone decoder builds tile offsets with tl.arange(0, TOKENS_PER_BLOCK).
        assert tokens_per_block >= 4 and (tokens_per_block & (tokens_per_block - 1)) == 0
        scale_shape = (num_pages, num_kv_heads, tokens_per_block, head_dim // 16)
        for name, plane in (("k_scale_cache", k_scale_cache), ("v_scale_cache", v_scale_cache)):
            assert (
                plane.ndim == 4
                and plane.dtype == torch.uint8
                and tuple(plane.shape) == scale_shape
                and plane.stride(3) == 1
                and plane.stride(2) == head_dim // 16
            ), f"DecodeKvNvfp4 {name} must have contiguous inner [tpb, D/16] block scales"
        assert (
            block_table.ndim == 2
            and block_table.dtype == torch.int32
            and block_table.stride(1) == 1
        )
        for name, vec in (("requests", requests), ("lengths", lengths), ("bases", bases)):
            assert vec.ndim == 1 and vec.dtype == torch.int32 and vec.stride(0) == 1, (
                f"DecodeKvNvfp4 {name} must be a contiguous 1-D int32 tensor"
            )
        assert requests.numel() == lengths.numel() == bases.numel()
        assert total_rows >= 0 and max_length >= 0
        intervals: list[tuple[int, int]] = []
        for b, n, base in zip(requests.tolist(), lengths.tolist(), bases.tolist()):
            assert 0 <= b < block_table.shape[0]
            assert 0 <= n <= max_length
            assert 0 <= base and base + n <= total_rows
            if n > 0:
                intervals.append((base, base + n))
                needed_pages = triton.cdiv(n, tokens_per_block)
                assert needed_pages <= block_table.shape[1]
                pages = block_table[b, :needed_pages]
                assert bool(((pages >= 0) & (pages < num_pages)).all())
        intervals.sort()
        for (_, prev_end), (start, _) in zip(intervals, intervals[1:]):
            assert prev_end <= start, (
                f"DecodeKvNvfp4 decoded output ranges must be disjoint; overlap at row {start}"
            )


class UnionSparseAttentionNvfp4(OpWrapper):
    """Sparse GQA over the NVFP4 HND paged pool for row tiles that share their keys.

    Supports causal dense prefixes (``causal=True``), 32-bit per-row membership words
    (``compact_mask=False``), compact uint8 MTP per-column masks (``compact_mask=True``),
    decoded FP16 split-half K/V buffers (``dense_kv``), and runtime split-K merging.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: verify rows of 4 requests over their union, split-K",
            spec=dict(rows_per_tile=4, lens=(9000, 6000, 2500, 3000), width=3, splits=8),
        ),
        Cell(
            why="prefill: 16-row tiles over their union and causal tiles below the top-k",
            spec=dict(rows_per_tile=16, prompt=8400, causal_rows="top-k", splits=1),
        ),
        Cell(
            why="prefill over decoded f16 K/V, bitwise the pool-reading result",
            spec=dict(rows_per_tile=16, prompt=8400, dense_kv=True, splits=1),
        ),
        Cell(
            why="MTP decode verify union with compact uint8 mask",
            spec=dict(rows_per_tile=4, lens=(4096, 1500), width=3, splits=2, compact_mask=True),
        ),
    )

    note = """
    Numerics follow the catalog NVFP4 sparse GQA (f16 MMA operands, fp32 accumulation, P
    rounded to f16, base-2 online softmax), with keys reduced in ascending position order over
    the tile's union in `block_n` chunks. Calls are deterministic per split count.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        tile_request: torch.Tensor,
        row_len: torch.Tensor,
        union: torch.Tensor | None,
        union_count: torch.Tensor | None,
        bits: torch.Tensor | None,
        tokens_per_block: int,
        softmax_scale: float,
        rows_per_tile: int,
        causal: bool = False,
        splits: int = 1,
        block_n: int = 64,
        num_warps: int | None = None,
        num_stages: int | None = None,
        output: torch.Tensor | None = None,
        dense_kv: tuple[SplitHalfKv, torch.Tensor] | None = None,
        compact_mask: bool = False,
    ) -> torch.Tensor:
        _validate_kv_scales(kv_scale_quant_orig, q.device)
        if dense_kv is not None:
            if (
                not isinstance(dense_kv, tuple)
                or len(dense_kv) != 2
                or not isinstance(dense_kv[0], SplitHalfKv)
            ):
                raise TypeError(
                    "dense_kv must be a (SplitHalfKv, tile_kv_base) pair from "
                    "decode_kv_nvfp4(..., natural=False)"
                )
        rows, num_q_heads, head_dim = q.shape
        num_kv_heads = k_cache.shape[1]
        group = num_q_heads // num_kv_heads
        if output is None:
            output = torch.empty_like(q, memory_format=torch.contiguous_format)
        num_tiles = tile_row0.numel()
        if rows == 0 or num_tiles == 0:
            return output
        bq = max(triton.next_power_of_2(rows_per_tile), triton.cdiv(16, group))
        m_pad = max(16, triton.next_power_of_2(bq * group))
        if num_warps is None or num_stages is None:
            wide = m_pad >= 128
            num_warps = num_warps or (8 if wide else 4)
            num_stages = num_stages or (1 if wide else 2)
        if not 1 <= splits <= MAX_SPLITS:
            raise ValueError(f"Union sparse attention takes 1 to {MAX_SPLITS} splits, got {splits}")
        partial_shape = (splits, rows, num_q_heads) if splits > 1 else (1,)
        partial_output = torch.empty(
            (*partial_shape, head_dim) if splits > 1 else (1,),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = (
            torch.full(partial_shape, float("-inf"), dtype=torch.float32, device=q.device)
            if splits > 1
            else torch.empty(partial_shape, dtype=torch.float32, device=q.device)
        )
        if causal:
            union = union_count = bits = row_len
            union_stride = bits_stride = 0
        else:
            assert union is not None and union_count is not None and bits is not None
            union_stride, bits_stride = union.stride(0), bits.stride(0)
        k_src, v_src, kv_base = k_cache, v_cache, tile_row0
        if dense_kv is not None:
            split_kv, kv_base = dense_kv
            k_src, v_src = split_kv.k, split_kv.v
        _union_sparse_attention_kernel[(num_tiles, num_kv_heads, splits)](
            q,
            k_src,
            v_src,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            block_table,
            tile_row0,
            tile_rows,
            tile_request,
            kv_base,
            row_len,
            union,
            union_count,
            bits,
            partial_output,
            partial_lse,
            output,
            softmax_scale,
            rows,
            splits,
            num_kv_heads,
            k_cache.shape[0],
            block_table.shape[1],
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            k_scale_cache.stride(0),
            k_scale_cache.stride(1),
            v_scale_cache.stride(0),
            v_scale_cache.stride(1),
            block_table.stride(0),
            row_len.stride(0),
            union_stride,
            bits_stride,
            output.stride(0),
            output.stride(1),
            GROUP=group,
            NUM_QUERY_HEADS=num_q_heads,
            BQ=bq,
            M_PAD=m_pad,
            TOKENS_PER_BLOCK=tokens_per_block,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            CAUSAL=causal,
            DENSE_KV=dense_kv is not None,
            COMPACT_MASK=compact_mask,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if splits > 1:
            _union_merge_kernel[(rows, num_q_heads)](
                partial_output,
                partial_lse,
                output,
                rows,
                splits,
                output.stride(0),
                output.stride(1),
                NUM_QUERY_HEADS=num_q_heads,
                MAX_SPLITS=MAX_SPLITS,
                HEAD_DIM=head_dim,
                num_warps=4,
                num_stages=1,
            )
        return output

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        tile_request: torch.Tensor,
        row_len: torch.Tensor,
        union: torch.Tensor | None,
        union_count: torch.Tensor | None,
        bits: torch.Tensor | None,
        tokens_per_block: int,
        softmax_scale: float,
        rows_per_tile: int,
        causal: bool = False,
        splits: int = 1,
        block_n: int = 64,
        num_warps: int | None = None,
        num_stages: int | None = None,
        output: torch.Tensor | None = None,
        dense_kv: tuple[SplitHalfKv, torch.Tensor] | None = None,
        compact_mask: bool = False,
    ) -> torch.Tensor:
        """Compute FP32 sparse attention per row using unit-scaled NVFP4 K/V and one final cast."""
        del rows_per_tile, splits, block_n, num_warps, num_stages, output, dense_kv
        rows, num_q_heads, head_dim = q.shape
        num_pages, num_kv_heads = k_cache.shape[0], k_cache.shape[1]
        table_width = block_table.shape[1]
        groups = num_q_heads // num_kv_heads
        k_global = kv_scale_quant_orig[1].float()
        v_global = kv_scale_quant_orig[2].float()
        unit_scale = torch.ones((), dtype=torch.float32, device=q.device)
        out = torch.zeros(rows, num_q_heads, head_dim, dtype=torch.float32, device=q.device)
        with true_fp32_matmul():
            for t in range(tile_row0.numel()):
                row0, n = int(tile_row0[t]), int(tile_rows[t])
                if n <= 0:
                    continue
                request = int(tile_request[t])
                if causal:
                    tile_max_len = max(0, int(row_len[row0 : row0 + n].max()))
                    keys = torch.arange(tile_max_len, device=q.device, dtype=torch.long)
                else:
                    assert union is not None and union_count is not None and bits is not None
                    cnt = int(union_count[t])
                    keys = union[t, :cnt].long()
                if keys.numel() == 0:
                    continue
                logical_pages = keys // tokens_per_block
                in_table = (keys >= 0) & (logical_pages < table_width)
                pages = torch.where(
                    in_table,
                    block_table[request, logical_pages.clamp(0, table_width - 1)].long(),
                    torch.full_like(logical_pages, -1),
                )
                resident = in_table & (pages >= 0) & (pages < num_pages)
                resident_idx = torch.nonzero(resident, as_tuple=False).squeeze(-1)
                if resident_idx.numel() == 0:
                    continue
                res_keys = keys[resident_idx]
                res_pages = pages[resident_idx]
                res_within = res_keys % tokens_per_block
                k = _dequantize_tokens(
                    k_cache, k_scale_cache, res_pages, res_within, unit_scale, False
                )
                v = _dequantize_tokens(
                    v_cache, v_scale_cache, res_pages, res_within, unit_scale, True
                )
                for local_r, r in enumerate(range(row0, row0 + n)):
                    if causal:
                        member = res_keys < int(row_len[r])
                    elif compact_mask:
                        assert bits is not None
                        masks = bits[t, resident_idx].to(torch.int32)
                        member = ((masks >> local_r) & 1) != 0
                    else:
                        assert bits is not None
                        words = bits[r, res_keys // 32]
                        member = ((words >> (res_keys % 32)) & 1) != 0
                    grouped = q[r].reshape(num_kv_heads, groups, head_dim).float()
                    scores = torch.einsum("hgd,khd->hgk", grouped, k) * (softmax_scale * k_global)
                    scores = scores.masked_fill(~member[None, None, :], float("-inf"))
                    weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
                    out[r] = (torch.einsum("hgk,khd->hgd", weights, v) * v_global).reshape(
                        num_q_heads, head_dim
                    )
        return out.to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        tile_request: torch.Tensor,
        row_len: torch.Tensor,
        union: torch.Tensor | None,
        union_count: torch.Tensor | None,
        bits: torch.Tensor | None,
        tokens_per_block: int,
        softmax_scale: float,
        rows_per_tile: int,
        causal: bool = False,
        splits: int = 1,
        block_n: int = 64,
        num_warps: int | None = None,
        num_stages: int | None = None,
        output: torch.Tensor | None = None,
        dense_kv: tuple[SplitHalfKv, torch.Tensor] | None = None,
        compact_mask: bool = False,
    ) -> None:
        del softmax_scale, num_warps, num_stages
        _validate_kv_scales(kv_scale_quant_orig, q.device)
        assert q.ndim == 3 and q.dtype in (torch.bfloat16, torch.float16) and q.stride(2) == 1
        rows, num_q_heads, head_dim = q.shape
        assert head_dim >= 32 and (head_dim & (head_dim - 1)) == 0
        assert k_cache.ndim == 4 and v_cache.ndim == 4
        assert k_cache.dtype == torch.uint8 and v_cache.dtype == torch.uint8
        assert v_cache.shape == k_cache.shape
        assert k_cache.stride(3) == 1 and v_cache.stride(3) == 1
        num_pages, num_kv_heads, cache_tpb, packed = k_cache.shape
        assert 2 * packed == head_dim
        assert num_kv_heads > 0 and num_q_heads % num_kv_heads == 0
        assert tokens_per_block > 0 and tokens_per_block % 4 == 0 and cache_tpb == tokens_per_block
        scale_shape = (num_pages, num_kv_heads, tokens_per_block, head_dim // 16)
        for name, plane in (("k_scale_cache", k_scale_cache), ("v_scale_cache", v_scale_cache)):
            assert (
                plane.ndim == 4
                and plane.dtype == torch.uint8
                and tuple(plane.shape) == scale_shape
                and plane.stride(3) == 1
                and plane.stride(2) == head_dim // 16
            ), f"UnionSparseAttentionNvfp4 {name} must have contiguous inner [tpb, D/16] scales"
        assert (
            block_table.ndim == 2
            and block_table.dtype == torch.int32
            and block_table.stride(1) == 1
        )
        for name, vec in (
            ("tile_row0", tile_row0),
            ("tile_rows", tile_rows),
            ("tile_request", tile_request),
        ):
            assert vec.ndim == 1 and vec.dtype == torch.int32 and vec.stride(0) == 1, (
                f"UnionSparseAttentionNvfp4 {name} must be a contiguous 1-D int32 tensor"
            )
        num_tiles = tile_row0.numel()
        assert tile_rows.numel() == num_tiles and tile_request.numel() == num_tiles
        assert row_len.ndim == 1 and row_len.dtype == torch.int32 and row_len.shape[0] >= rows
        assert 1 <= splits <= MAX_SPLITS
        assert block_n >= 16 and (block_n & (block_n - 1)) == 0
        assert rows_per_tile >= 1
        assert not compact_mask or rows_per_tile <= 8
        if output is not None:
            assert (
                output.ndim == 3
                and tuple(output.shape) == tuple(q.shape)
                and output.dtype == q.dtype
                and output.stride(2) == 1
                and output.device == q.device
            ), "UnionSparseAttentionNvfp4 output must match q shape/dtype with unit last stride"
        if not causal:
            expected_bits_dtype = torch.uint8 if compact_mask else torch.int32
            assert union is not None and union_count is not None and bits is not None
            assert (
                union.ndim == 2
                and union.dtype == torch.int32
                and union.stride(1) == 1
                and union.shape[0] >= num_tiles
            )
            assert (
                union_count.ndim == 1
                and union_count.dtype == torch.int32
                and union_count.stride(0) == 1
                and union_count.shape[0] >= num_tiles
            )
            assert (
                bits.ndim == 2
                and bits.dtype == expected_bits_dtype
                and bits.stride(1) == 1
                and bits.shape[0] >= (num_tiles if compact_mask else rows)
            )
        if dense_kv is not None:
            assert (
                isinstance(dense_kv, tuple)
                and len(dense_kv) == 2
                and isinstance(dense_kv[0], SplitHalfKv)
            ), "dense_kv must be a (SplitHalfKv, tile_kv_base) pair"
            split_kv, kv_base = dense_kv
            assert (
                split_kv.k.ndim == 3
                and split_kv.v.shape == split_kv.k.shape
                and split_kv.k.dtype == torch.float16
                and split_kv.v.dtype == torch.float16
                and split_kv.k.is_contiguous()
                and split_kv.v.is_contiguous()
                and split_kv.k.shape[1:] == (num_kv_heads, head_dim)
            )
            assert (
                kv_base.ndim == 1
                and kv_base.dtype == torch.int32
                and kv_base.stride(0) == 1
                and kv_base.shape[0] >= num_tiles
            )
        if num_tiles > 0:
            row0_vals = tile_row0.tolist()
            nrows_vals = tile_rows.tolist()
            req_vals = tile_request.tolist()
            staged_rows = dense_kv[0].k.shape[0] if dense_kv is not None else 0
            kv_base_vals = dense_kv[1].tolist() if dense_kv is not None else None
            for t, (r0, n, req) in enumerate(zip(row0_vals, nrows_vals, req_vals)):
                assert 0 <= n <= rows_per_tile
                assert 0 <= r0 and r0 + n <= rows
                assert 0 <= req < block_table.shape[0]
                if causal:
                    if kv_base_vals is not None and n > 0:
                        max_len = int(row_len[r0 : r0 + n].max())
                        if max_len > 0:
                            base = kv_base_vals[t]
                            assert 0 <= base and base + max_len <= staged_rows, (
                                f"UnionSparseAttentionNvfp4 tile {t} staged causal rows "
                                f"[{base}, {base + max_len}) exceed {staged_rows}"
                            )
                else:
                    assert union is not None and union_count is not None and bits is not None
                    cnt = int(union_count[t])
                    assert 0 <= cnt <= union.shape[1]
                    if compact_mask:
                        assert cnt <= bits.shape[1]
                    if cnt > 0:
                        keys = union[t, :cnt]
                        if not compact_mask:
                            assert bool((keys >= 0).all())
                            assert int((keys >> 5).max()) < bits.shape[1]
                        if kv_base_vals is not None:
                            base = kv_base_vals[t]
                            assert bool((keys >= 0).all())
                            lo = base + int(keys.min())
                            hi = base + int(keys.max())
                            assert 0 <= lo and hi < staged_rows, (
                                f"UnionSparseAttentionNvfp4 tile {t} staged sparse rows "
                                f"[{lo}, {hi}] out of bounds for {staged_rows}"
                            )


decode_kv_nvfp4 = DecodeKvNvfp4()
union_sparse_attention_nvfp4 = UnionSparseAttentionNvfp4()

__all__ = [
    "DecodeKvNvfp4",
    "MAX_SPLITS",
    "SplitHalfKv",
    "TILE_QUERY_ROWS",
    "UnionSparseAttentionNvfp4",
    "decode_kv_nvfp4",
    "rows_per_tile",
    "union_sparse_attention_nvfp4",
]
