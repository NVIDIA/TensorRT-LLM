# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for NVFP4 KV decoding and union-of-rows sparse GQA."""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.attention.union_sparse_attention import (
    MAX_SPLITS,
    TILE_QUERY_ROWS,
    _decode_kv_kernel,
    _union_merge_kernel,
    _union_sparse_attention_kernel,
)
from .qsa_paged_sparse_gqa_nvfp4 import _dequantize_tokens


def rows_per_tile(heads_per_kv: int) -> int:
    """Return the largest power-of-two request row count fitting one 128-row tensor-core tile."""
    return 1 << max(0, (TILE_QUERY_ROWS // max(1, heads_per_kv)).bit_length() - 1)


class DecodeKvNvfp4(OpWrapper):
    """Decode requested NVFP4 K and V tokens from the paged pool into contiguous f16 buffers.

    Returns ``(k, v)`` with even/odd head halves separated, or a single ``[2, rows, Hkv, D]``
    tensor in natural element order when ``natural=True``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one prompt and a prompt after a cached prefix", spec=dict(lens=(8400, 3000))),
    )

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
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        _, num_kv_heads, tokens_per_block, packed = k_cache.shape
        head_dim = 2 * packed
        kv = torch.empty(
            2, total_rows, num_kv_heads, head_dim, dtype=torch.float16, device=k_cache.device
        )
        k, v = kv[0], kv[1]
        result = kv if natural else (k, v)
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

    def reference(
        self,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        block_table,
        requests,
        lengths,
        bases,
        total_rows,
        max_length,
        natural=False,
    ):
        """Decode the requested pages in PyTorch; rows not covered by any request stay zero."""
        del max_length
        tokens_per_block = k_cache.shape[2]
        one = torch.ones((), dtype=torch.float32, device=k_cache.device)
        outs = []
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
                pos = torch.arange(n, device=cache.device)
                pages = block_table[b, pos // tokens_per_block].long()
                values = _dequantize_tokens(
                    cache, scales, pages, pos % tokens_per_block, one, grouped
                )
                if not natural:
                    values = torch.cat((values[..., 0::2], values[..., 1::2]), -1)
                out[base : base + n] = values.half()
            outs.append(out)
        return torch.stack(outs) if natural else tuple(outs)

    def is_valid(
        self,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        block_table,
        requests,
        lengths,
        bases,
        total_rows,
        max_length,
        natural=False,
    ) -> None:
        del v_cache, k_scale_cache, v_scale_cache, max_length, natural
        assert k_cache.ndim == 4 and k_cache.dtype == torch.uint8
        assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
        assert requests.dtype == lengths.dtype == bases.dtype == torch.int32
        assert requests.numel() == lengths.numel() == bases.numel()
        assert total_rows >= 0


class UnionSparseAttentionNvfp4(OpWrapper):
    """Sparse GQA over the NVFP4 HND paged pool for row tiles that share their keys.

    Supports causal dense prefixes (``causal=True``), 32-bit per-row membership words
    (``compact_mask=False``), compact uint8 MTP per-column masks (``compact_mask=True``),
    decoded f16 K/V buffers (``dense_kv``), and runtime split-K merging.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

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
        dense_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        compact_mask: bool = False,
    ) -> torch.Tensor:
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
        partial_lse = torch.empty(partial_shape, dtype=torch.float32, device=q.device)
        if causal:
            union = union_count = bits = row_len
            union_stride = bits_stride = 0
        else:
            assert union is not None and union_count is not None and bits is not None
            union_stride, bits_stride = union.stride(0), bits.stride(0)
        k_src, v_src, kv_base = k_cache, v_cache, tile_row0
        if dense_kv is not None:
            k_src, v_src, kv_base = dense_kv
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
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scale_quant_orig,
        block_table,
        tile_row0,
        tile_rows,
        tile_request,
        row_len,
        union,
        union_count,
        bits,
        tokens_per_block,
        softmax_scale,
        rows_per_tile,
        causal=False,
        splits=1,
        block_n=64,
        num_warps=None,
        num_stages=None,
        output=None,
        dense_kv=None,
        compact_mask=False,
    ) -> torch.Tensor:
        """Compute fp32 sparse attention per row over dequantized K and V rounded to ``q.dtype``."""
        del rows_per_tile, splits, block_n, num_warps, num_stages, output, dense_kv
        rows, num_q_heads, head_dim = q.shape
        num_kv_heads = k_cache.shape[1]
        groups = num_q_heads // num_kv_heads
        out = torch.zeros(rows, num_q_heads, head_dim, dtype=torch.float32, device=q.device)
        for t in range(tile_row0.numel()):
            row0, n = int(tile_row0[t]), int(tile_rows[t])
            request = int(tile_request[t])
            if causal:
                keys = torch.arange(int(row_len[row0 + n - 1]), device=q.device)
            else:
                cnt = int(union_count[t])
                keys = union[t, :cnt].long()
            pages = block_table[request, keys // tokens_per_block].long()
            within = keys % tokens_per_block
            k = _dequantize_tokens(
                k_cache, k_scale_cache, pages, within, kv_scale_quant_orig[1], False
            )
            v = _dequantize_tokens(
                v_cache, v_scale_cache, pages, within, kv_scale_quant_orig[2], True
            )
            k = k.to(q.dtype).float()
            v = v.to(q.dtype).float()
            for local_r, r in enumerate(range(row0, row0 + n)):
                if causal:
                    member = keys < int(row_len[r])
                elif compact_mask:
                    masks = bits[t, : keys.numel()].to(torch.int32)
                    member = ((masks >> local_r) & 1) != 0
                else:
                    words = bits[r, keys // 32]
                    member = ((words >> (keys % 32)) & 1) != 0
                grouped = q[r].reshape(num_kv_heads, groups, head_dim).float()
                scores = torch.einsum("hgd,khd->hgk", grouped, k) * softmax_scale
                scores = scores.masked_fill(~member[None, None, :], float("-inf"))
                weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
                out[r] = torch.einsum("hgk,khd->hgd", weights, v).reshape(num_q_heads, head_dim)
        return out.to(q.dtype)

    def is_valid(
        self,
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scale_quant_orig,
        block_table,
        tile_row0,
        tile_rows,
        tile_request,
        row_len,
        union,
        union_count,
        bits,
        tokens_per_block,
        softmax_scale,
        rows_per_tile,
        causal=False,
        splits=1,
        block_n=64,
        num_warps=None,
        num_stages=None,
        output=None,
        dense_kv=None,
        compact_mask=False,
    ) -> None:
        del (
            v_cache,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            tile_row0,
            tile_request,
            union_count,
            softmax_scale,
            block_n,
            num_warps,
            num_stages,
            output,
        )
        _, num_q_heads, head_dim = q.shape
        expected_bits_dtype = torch.uint8 if compact_mask else torch.int32
        assert (
            q.dtype in (torch.bfloat16, torch.float16)
            and q.stride(2) == 1
            and head_dim >= 32
            and head_dim & (head_dim - 1) == 0
            and num_q_heads % k_cache.shape[1] == 0
            and tokens_per_block % 4 == 0
            and block_table.dtype == torch.int32
            and block_table.stride(1) == 1
            and row_len.dtype == torch.int32
            and 1 <= splits <= MAX_SPLITS
            and (tile_rows.numel() == 0 or int(tile_rows.max()) <= rows_per_tile)
            and (not compact_mask or rows_per_tile <= 8)
            and (causal or (union.dtype == torch.int32 and bits.dtype == expected_bits_dtype))
            and (dense_kv is None or dense_kv[0].dtype == torch.float16)
        ), "UnionSparseAttentionNvfp4 received unsupported inputs"


decode_kv_nvfp4 = DecodeKvNvfp4()
union_sparse_attention_nvfp4 = UnionSparseAttentionNvfp4()

__all__ = [
    "DecodeKvNvfp4",
    "MAX_SPLITS",
    "TILE_QUERY_ROWS",
    "UnionSparseAttentionNvfp4",
    "decode_kv_nvfp4",
    "rows_per_tile",
    "union_sparse_attention_nvfp4",
]
