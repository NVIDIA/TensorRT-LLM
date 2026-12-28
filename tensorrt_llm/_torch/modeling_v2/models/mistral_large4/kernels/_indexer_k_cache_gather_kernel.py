# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiled 16-byte vectorized Triton kernels for paged FP8 DSA indexer K-cache gather."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

#: Token-count crossover above which tiled Triton gather beats C++ indexerKCacheGatherUnifiedKernel.
TRITON_MIN_TOKENS = 49152
_LARGE_ROWS_THRESHOLD = 524288


@triton.jit
def _kcache_gather_contig_kernel(
    k_cache_i32_ptr,
    slot_fp8_ptr,
    slot_scale_ptr,
    out_fp8_i32_ptr,
    out_scale_i32_ptr,
    k_token_start,
    num_tokens,
    HEAD_DIM_I32: tl.constexpr,
    ROWS: tl.constexpr,
    ALIGN16: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    n_tok = num_tokens.to(tl.int64)
    start = k_token_start.to(tl.int64)
    live = tok < n_tok
    slot_idx = tok + start
    flat_fp8 = tl.load(slot_fp8_ptr + slot_idx, mask=live, other=-1)
    flat_scale = tl.load(slot_scale_ptr + slot_idx, mask=live, other=-1)
    valid = live & (flat_fp8 >= 0) & (flat_scale >= 0)

    zeros = tl.zeros([ROWS], dtype=tl.int64)
    safe_fp8_w = tl.where(valid, flat_fp8 >> 2, zeros)
    if ALIGN16:
        safe_fp8_w = tl.multiple_of(safe_fp8_w, 4)
    safe_scale_w = tl.where(valid, flat_scale >> 2, zeros)

    cols = tl.arange(0, HEAD_DIM_I32)
    vals = tl.load(
        k_cache_i32_ptr + safe_fp8_w[:, None] + cols[None, :],
        mask=valid[:, None],
        other=0,
    )
    tl.store(
        out_fp8_i32_ptr + tok[:, None] * HEAD_DIM_I32 + cols[None, :],
        vals,
        mask=valid[:, None],
    )
    sc = tl.load(k_cache_i32_ptr + safe_scale_w, mask=valid, other=0)
    tl.store(out_scale_i32_ptr + tok, sc, mask=valid)


@triton.jit
def _kcache_gather_strided0_kernel(
    k_cache_i32_ptr,
    slot_fp8_ptr,
    slot_scale_ptr,
    out_fp8_i32_ptr,
    out_scale_i32_ptr,
    k_token_start,
    num_tokens,
    page_bytes,
    s0_i32,
    HEAD_DIM_I32: tl.constexpr,
    ROWS: tl.constexpr,
    ALIGN16: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    n_tok = num_tokens.to(tl.int64)
    start = k_token_start.to(tl.int64)
    pb = page_bytes.to(tl.int64)
    stride0 = s0_i32.to(tl.int64)
    live = tok < n_tok
    slot_idx = tok + start
    flat_fp8 = tl.load(slot_fp8_ptr + slot_idx, mask=live, other=-1)
    flat_scale = tl.load(slot_scale_ptr + slot_idx, mask=live, other=-1)
    valid = live & (flat_fp8 >= 0) & (flat_scale >= 0)

    zeros = tl.zeros([ROWS], dtype=tl.int64)
    sf = tl.where(valid, flat_fp8, zeros)
    page_f = sf // pb
    in_page_f = sf - page_f * pb
    src_fp8_w = page_f * stride0 + (in_page_f >> 2)
    if ALIGN16:
        src_fp8_w = tl.multiple_of(src_fp8_w, 4)

    ss = tl.where(valid, flat_scale, zeros)
    page_s = ss // pb
    in_page_s = ss - page_s * pb
    src_scale_w = page_s * stride0 + (in_page_s >> 2)

    cols = tl.arange(0, HEAD_DIM_I32)
    vals = tl.load(
        k_cache_i32_ptr + src_fp8_w[:, None] + cols[None, :],
        mask=valid[:, None],
        other=0,
    )
    tl.store(
        out_fp8_i32_ptr + tok[:, None] * HEAD_DIM_I32 + cols[None, :],
        vals,
        mask=valid[:, None],
    )
    sc = tl.load(k_cache_i32_ptr + src_scale_w, mask=valid, other=0)
    tl.store(out_scale_i32_ptr + tok, sc, mask=valid)


def can_use_triton_kcache_gather(
    k_cache: torch.Tensor,
    slot_mapping_fp8: torch.Tensor,
    slot_mapping_scale: torch.Tensor,
    k_token_start: int,
    num_tokens: int,
    head_dim: int,
    *,
    min_tokens: int = TRITON_MIN_TOKENS,
) -> bool:
    """Return whether inputs satisfy alignment, layout, and bounds for the tiled Triton gather."""
    if num_tokens < min_tokens or k_token_start < 0 or head_dim not in (64, 128):
        return False
    if (
        not k_cache.is_cuda
        or not slot_mapping_fp8.is_cuda
        or not slot_mapping_scale.is_cuda
        or k_cache.device != slot_mapping_fp8.device
        or k_cache.device != slot_mapping_scale.device
    ):
        return False
    if (
        k_cache.dtype != torch.uint8
        or k_cache.dim() != 4
        or slot_mapping_fp8.dtype != torch.int64
        or slot_mapping_scale.dtype != torch.int64
        or slot_mapping_fp8.dim() != 1
        or slot_mapping_scale.dim() != 1
        or not slot_mapping_fp8.is_contiguous()
        or not slot_mapping_scale.is_contiguous()
    ):
        return False
    end = k_token_start + num_tokens
    if end > slot_mapping_fp8.numel() or end > slot_mapping_scale.numel():
        return False
    _, d1, d2, d3 = k_cache.shape
    s0, s1, s2, s3 = k_cache.stride()
    page_bytes = d1 * d2 * d3
    return (
        s3 == 1
        and s2 == d3
        and s1 == d2 * d3
        and d3 % 4 == 0
        and page_bytes > 0
        and page_bytes % 4 == 0
        and s0 % 4 == 0
        and k_cache.data_ptr() % 4 == 0
        and k_cache.storage_offset() % 4 == 0
    )


def triton_indexer_k_cache_gather(
    k_cache: torch.Tensor,
    slot_mapping_fp8: torch.Tensor,
    slot_mapping_scale: torch.Tensor,
    k_token_start: int,
    num_tokens: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather `num_tokens` FP8 indexer keys and FP32 scales using 16B-vectorized Triton tiles."""
    out_fp8 = torch.empty((num_tokens, head_dim), dtype=torch.float8_e4m3fn, device=k_cache.device)
    out_scale = torch.empty((num_tokens, 1), dtype=torch.float32, device=k_cache.device)
    if num_tokens == 0:
        return out_fp8, out_scale
    _, d1, d2, d3 = k_cache.shape
    s0 = k_cache.stride(0)
    page_bytes = d1 * d2 * d3
    rows = 64 if num_tokens >= _LARGE_ROWS_THRESHOLD else 32
    grid = (triton.cdiv(num_tokens, rows),)
    k_i32 = k_cache.view(torch.int32)
    out_fp8_i32 = out_fp8.view(torch.int32)
    out_scale_i32 = out_scale.view(torch.int32)
    align16 = (
        k_cache.data_ptr() % 16 == 0
        and s0 % 16 == 0
        and page_bytes % 16 == 0
        and head_dim % 16 == 0
    )
    if s0 == page_bytes:
        _kcache_gather_contig_kernel[grid](
            k_i32,
            slot_mapping_fp8,
            slot_mapping_scale,
            out_fp8_i32,
            out_scale_i32,
            int(k_token_start),
            int(num_tokens),
            HEAD_DIM_I32=head_dim // 4,
            ROWS=rows,
            ALIGN16=align16,
            num_warps=4,
        )
    else:
        _kcache_gather_strided0_kernel[grid](
            k_i32,
            slot_mapping_fp8,
            slot_mapping_scale,
            out_fp8_i32,
            out_scale_i32,
            int(k_token_start),
            int(num_tokens),
            int(page_bytes),
            int(s0 // 4),
            HEAD_DIM_I32=head_dim // 4,
            ROWS=rows,
            ALIGN16=align16,
            num_warps=4,
        )
    return out_fp8, out_scale
