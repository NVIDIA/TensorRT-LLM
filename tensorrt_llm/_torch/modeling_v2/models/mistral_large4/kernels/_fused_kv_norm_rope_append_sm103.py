# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm(c_kv) + MLA RoPE + fp8_ds_mla paged latent append for SM103 decode.

Computes `RMSNorm(kv[:, :512])` in registers, rounds at the BF16 boundary, quantizes all four
128-element FP8 tiles with exact power-of-2 scales, ropes `k_pe` (or writes zero on NoPE layers
without a scratch buffer), appends the 656-byte row to `pool`, and ropes `q`'s tail in parallel.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_DIM_NOPE = 512
_DIM_ROPE = 64


@triton.jit
def _pow2_ceil(x):
    """2^ceil(log2(x)) for a positive normal fp32 x, exact from exponent bits."""
    bits = x.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    exp = exp + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return (exp << 23).to(tl.float32, bitcast=True)


@triton.jit
def _kv_norm_rope_append_kernel(
    kv_ptr,  # bf16 [T, 576] (RoPE) or [T, 512] (NoPE)
    kv_stride,
    norm_w_ptr,  # bf16 [512]
    eps,
    q_ptr,  # bf16 [T, H, 576]
    q_stride_t,
    q_stride_h,
    num_q_heads,
    pos_ptr,  # int32/int64 [T]
    table_ptr,  # fp32 [positions, 64]
    max_pos,
    req_ptr,  # int32 [T]
    block_table_ptr,
    bt_stride,
    bt_rows,
    bt_cols,
    pool_ptr,  # uint8 [blocks, owners, TPB, 656]
    num_blocks,
    owners,
    row,
    TPB: tl.constexpr,
    ROPE: tl.constexpr,
    HAS_Q: tl.constexpr,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    safe_pos = tl.minimum(tl.maximum(pos, 0), max_pos)
    half = tl.arange(0, 32)
    if part == 0:
        req = tl.load(req_ptr + t).to(tl.int64)
        page_idx = pos // TPB
        in_bt = (req >= 0) & (req < bt_rows) & (pos >= 0) & (page_idx < bt_cols)
        block = tl.load(block_table_ptr + req * bt_stride + page_idx, mask=in_bt, other=-1).to(
            tl.int64
        )
        valid_block = in_bt & (block >= 0) & (block < num_blocks)
        if valid_block:
            base = ((block * owners + row) * TPB + pos % TPB) * 656
            kv = kv_ptr + t * kv_stride

            cols = tl.arange(0, 512)
            c = tl.load(kv + cols).to(tl.float32)
            w = tl.load(norm_w_ptr + cols).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(c * c) * (1.0 / 512.0) + eps)
            # Round to BF16 before FP8 tile quantization to match flashinfer_rmsnorm output boundary.
            normed = (c * inv_rms * w).to(tl.bfloat16).to(tl.float32)

            tiles = tl.reshape(normed, (4, 128))
            amax = tl.max(tl.abs(tiles), axis=1)
            ratio = tl.maximum(tl.fdiv(amax, 448.0, ieee_rounding=True), 1e-4)
            scales = _pow2_ceil(ratio)
            codes = tl.fdiv(tiles, scales[:, None], ieee_rounding=True).to(tl.float8e4nv)
            tl.store(pool_ptr + base + cols, tl.reshape(codes, (512,)).to(tl.uint8, bitcast=True))

            sp = (pool_ptr + base + 512).to(tl.pointer_type(tl.float32))
            tl.store(sp + tl.arange(0, 4), scales)

            rp = (pool_ptr + base + 528).to(tl.pointer_type(tl.bfloat16))
            if ROPE:
                k0 = tl.load(kv + 512 + 2 * half).to(tl.float32)
                k1 = tl.load(kv + 513 + 2 * half).to(tl.float32)
                kc = tl.load(table_ptr + safe_pos * 64 + half)
                ks = tl.load(table_ptr + safe_pos * 64 + 32 + half)
                tl.store(rp + 2 * half, (k0 * kc - k1 * ks).to(tl.bfloat16))
                tl.store(rp + 2 * half + 1, (k0 * ks + k1 * kc).to(tl.bfloat16))
            else:
                tl.store(rp + tl.arange(0, 64), tl.zeros((64,), dtype=tl.bfloat16))
    else:
        if HAS_Q and ROPE:
            qc = tl.load(table_ptr + safe_pos * 64 + half)
            qs = tl.load(table_ptr + safe_pos * 64 + 32 + half)
            heads = tl.arange(0, H_BLOCK)
            hmask = heads[:, None] < num_q_heads
            qp = (
                q_ptr
                + t * q_stride_t
                + heads[:, None].to(tl.int64) * q_stride_h
                + 512
                + 2 * half[None, :]
            )
            q0 = tl.load(qp, mask=hmask).to(tl.float32)
            q1 = tl.load(qp + 1, mask=hmask).to(tl.float32)
            tl.store(qp, (q0 * qc[None, :] - q1 * qs[None, :]).to(tl.bfloat16), mask=hmask)
            tl.store(qp + 1, (q0 * qs[None, :] + q1 * qc[None, :]).to(tl.bfloat16), mask=hmask)


def ds_mla_kv_norm_rope_append_sm103(
    kv: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    q: Optional[torch.Tensor],
    pos: torch.Tensor,
    table: torch.Tensor,
    req_idx: torch.Tensor,
    block_table: torch.Tensor,
    pool: torch.Tensor,
    row: int,
    rope: bool,
) -> torch.Tensor:
    """Fused `RMSNorm(kv[:, :512]) + ds_mla_rope_append` for RoPE and NoPE owner layers."""
    tokens = kv.shape[0]
    if tokens == 0:
        return pool
    has_q = q is not None
    heads = 0 if q is None else q.shape[1]
    parts = 2 if (has_q and rope) else 1
    _kv_norm_rope_append_kernel[(tokens, parts)](
        kv,
        kv.stride(0),
        norm_w,
        float(eps),
        kv if q is None else q,
        0 if q is None else q.stride(0),
        0 if q is None else q.stride(1),
        heads,
        pos,
        table,
        table.shape[0] - 1,
        req_idx,
        block_table,
        block_table.stride(0),
        block_table.shape[0],
        block_table.shape[1],
        pool,
        pool.shape[0],
        pool.shape[1],
        row,
        TPB=pool.shape[2],
        ROPE=bool(rope),
        HAS_Q=has_q,
        H_BLOCK=max(16, triton.next_power_of_2(max(heads, 1))),
        num_warps=4,
    )
    return pool
