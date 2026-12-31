# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton SM103 attention helpers: context index offset & strided indexer K-cache update."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ctx_idx_offset_kernel(
    idx_ptr,
    req_ptr,
    off_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass per-row workspace index offset preserving ``-1`` sentinels."""
    row = tl.program_id(0)
    if row >= M:
        return
    req = tl.load(req_ptr + row).to(tl.int64)
    off = tl.load(off_ptr + req).to(tl.int32)
    base = row.to(tl.int64) * K
    for c0 in tl.static_range(0, K, BLOCK_K):
        c = c0 + tl.arange(0, BLOCK_K)
        mask = c < K
        val = tl.load(idx_ptr + base + c, mask=mask, other=-1)
        out = tl.where(val >= 0, val + off, val)
        tl.store(out_ptr + base + c, out, mask=mask)


def launch_ctx_idx_offset(
    idx: torch.Tensor,
    req_idx: torch.Tensor,
    ws_off: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Launch ``_ctx_idx_offset_kernel`` on non-empty ``[M, K]`` int32 indices."""
    m, k = idx.shape
    if m > 0:
        _ctx_idx_offset_kernel[(m,)](
            idx,
            req_idx,
            ws_off,
            out,
            m,
            K=k,
            BLOCK_K=512,
            num_warps=4,
        )
    return out


@triton.jit
def _strided_ix_k_cache_update_kernel(
    kw_ptr,  # bf16 [T, stride_row], first 128 cols are K
    kw_stride_row,
    norm_w_ptr,  # fp32 [128]
    norm_b_ptr,  # fp32 [128]
    pos_ptr,  # int32 [T]
    rope_ptr,  # fp32 [max_pos, 64] -> [max_pos, 2, 32] (cos, sin)
    rope_stride_row,
    k_pool_ptr,  # uint8 base pointer
    slot_fp8_ptr,  # int64 [T]
    slot_scale_ptr,  # int64 [T]
    T,
    page_bytes,
    cache_stride0,
    IS_STRIDED: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    """Fused strided K-slice LayerNorm + RoPE + UE8M0 FP8 quantize + paged cache store."""
    t = tl.program_id(0)
    if t >= T:
        return
    s_fp8 = tl.load(slot_fp8_ptr + t).to(tl.int64)
    s_sc = tl.load(slot_scale_ptr + t).to(tl.int64)
    if s_fp8 < 0 or s_sc < 0:
        return

    c = tl.arange(0, 128)
    row_base = t.to(tl.int64) * kw_stride_row
    x = tl.load(kw_ptr + row_base + c).to(tl.float32)

    mean = tl.sum(x, axis=0) * (1.0 / 128.0)
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) * (1.0 / 128.0)
    inv_std = tl.rsqrt(var + 1.0e-6)
    nw = tl.load(norm_w_ptr + c).to(tl.float32)
    nb = tl.load(norm_b_ptr + c).to(tl.float32)
    y = (diff * inv_std * nw + nb).to(tl.bfloat16).to(tl.float32)

    pos = tl.load(pos_ptr + t).to(tl.int64)
    rb = pos * rope_stride_row
    if IS_NEOX:
        idx_lo = tl.where(c < 32, c, c - 32)
        idx_hi = idx_lo + 32
        x_lo = tl.load(kw_ptr + row_base + idx_lo).to(tl.float32)
        x_hi = tl.load(kw_ptr + row_base + idx_hi).to(tl.float32)
        y_lo = (
            (
                (x_lo - mean) * inv_std * tl.load(norm_w_ptr + idx_lo).to(tl.float32)
                + tl.load(norm_b_ptr + idx_lo).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        y_hi = (
            (
                (x_hi - mean) * inv_std * tl.load(norm_w_ptr + idx_hi).to(tl.float32)
                + tl.load(norm_b_ptr + idx_hi).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        cos = tl.load(rope_ptr + rb + idx_lo).to(tl.float32)
        sin = tl.load(rope_ptr + rb + 32 + idx_lo).to(tl.float32)
        rot = tl.where(c < 32, y_lo * cos - y_hi * sin, y_hi * cos + y_lo * sin)
        rot = rot.to(tl.bfloat16).to(tl.float32)
    else:
        pair = c // 2
        even_idx = pair * 2
        odd_idx = even_idx + 1
        x_e = tl.load(kw_ptr + row_base + even_idx).to(tl.float32)
        x_o = tl.load(kw_ptr + row_base + odd_idx).to(tl.float32)
        y_e = (
            (
                (x_e - mean) * inv_std * tl.load(norm_w_ptr + even_idx).to(tl.float32)
                + tl.load(norm_b_ptr + even_idx).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        y_o = (
            (
                (x_o - mean) * inv_std * tl.load(norm_w_ptr + odd_idx).to(tl.float32)
                + tl.load(norm_b_ptr + odd_idx).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        cos = tl.load(rope_ptr + rb + pair, mask=c < 64, other=1.0).to(tl.float32)
        sin = tl.load(rope_ptr + rb + 32 + pair, mask=c < 64, other=0.0).to(tl.float32)
        is_even = (c % 2) == 0
        rot = tl.where(is_even, y_e * cos - y_o * sin, y_o * cos + y_e * sin)
        rot = rot.to(tl.bfloat16).to(tl.float32)

    k_out = tl.where(c < 64, rot, y)
    amax = tl.max(tl.abs(k_out), axis=0)
    safe_amax = tl.maximum(amax, 1.0e-12)
    raw_scale = safe_amax * (1.0 / 448.0)
    scale_bits = raw_scale.to(tl.int32, bitcast=True)
    mantissa = scale_bits & 0x007FFFFF
    exp_bits = (scale_bits & 0x7F800000) + tl.where(mantissa != 0, 0x00800000, 0)
    scale = exp_bits.to(tl.float32, bitcast=True)
    inv_scale = (0x7F000000 - exp_bits).to(tl.float32, bitcast=True)
    q_fp8 = (k_out * inv_scale).to(tl.float8e4nv)

    if IS_STRIDED:
        p_fp8 = (s_fp8 // page_bytes) * cache_stride0 + (s_fp8 % page_bytes)
        p_sc = (s_sc // page_bytes) * cache_stride0 + (s_sc % page_bytes)
    else:
        p_fp8 = s_fp8
        p_sc = s_sc

    tl.store((k_pool_ptr + p_fp8).to(tl.pointer_type(tl.float8e4nv)) + c, q_fp8)
    tl.store((k_pool_ptr + p_sc).to(tl.pointer_type(tl.float32)), scale)


def launch_strided_ix_k_cache_update(
    kw: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    pos: torch.Tensor,
    rope_2d: torch.Tensor,
    k_cache: torch.Tensor,
    slot_fp8: torch.Tensor,
    slot_scale: torch.Tensor,
    num_tokens: int,
    *,
    is_4d_strided: bool,
    page_bytes: int,
    cache_stride0: int,
    is_neox: bool = False,
) -> torch.Tensor:
    """Launch ``_strided_ix_k_cache_update_kernel`` over ``num_tokens`` rows."""
    if num_tokens > 0:
        _strided_ix_k_cache_update_kernel[(num_tokens,)](
            kw,
            kw.stride(0),
            norm_w,
            norm_b,
            pos,
            rope_2d,
            rope_2d.stride(0),
            k_cache,
            slot_fp8,
            slot_scale,
            num_tokens,
            page_bytes,
            cache_stride0,
            IS_STRIDED=is_4d_strided,
            IS_NEOX=is_neox,
            num_warps=4,
        )
    return k_cache
