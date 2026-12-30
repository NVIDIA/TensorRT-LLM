# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for SM107 TP4 fused post-Wq SSMax scaling, K-B absorption, and RoPE tail."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

__all__ = ["sm107_tp4_postwq_absorb_rope_kernel"]


def _postwq_jit(**kwargs):
    """Apply ``triton.jit`` with ``do_not_specialize_on_alignment`` fallback for older Triton."""
    try:
        return triton.jit(**kwargs)
    except TypeError:
        kwargs.pop("do_not_specialize_on_alignment", None)
        return triton.jit(**kwargs)


@triton.jit
def _round_bf16(x):
    """Round fp32 to bf16 (nearest, ties to even) and widen back without compiler folding."""
    r = tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )
    return r.to(tl.float32)


@_postwq_jit(
    do_not_specialize=["M", "max_pos"],
    do_not_specialize_on_alignment=["M", "max_pos"],
)
def sm107_tp4_postwq_absorb_rope_kernel(
    q_ptr,  # bf16 [M, H, 128], unit last stride
    q_sm,
    q_sh,
    kb_ptr,  # bf16 [H, K, 512], unit last stride (may have strided head/K dims)
    kb_sh,
    kb_sk,
    pos_ptr,  # contiguous int32/int64 [M]
    s_ptr,  # [H]
    s_st,
    b_ptr,  # [H]
    b_st,
    rope_ptr,  # contiguous fp32 [positions, 64]: 32 cos then 32 sin (unused when not APPLY_ROPE)
    max_pos,
    fq_ptr,  # bf16 [M, H, 576], unit last stride
    fq_sm,
    fq_sh,
    M,
    K: tl.constexpr,
    ROPE: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    M_TILES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_TILES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)

    s_val = _round_bf16(tl.load(s_ptr + h * s_st).to(tl.float32))
    b_val = _round_bf16(tl.load(b_ptr + h * b_st).to(tl.float32))

    q_base = q_ptr + h * q_sh
    fq_base = fq_ptr + h * fq_sh

    if pid_n < N_TILES:
        n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        kb_base = kb_ptr + h * kb_sh
        if K == 64:
            k = tl.arange(0, 64)
            kb = tl.load(
                kb_base + k[:, None].to(tl.int64) * kb_sk + n[None, :],
                eviction_policy="evict_first",
            )
            if USE_PDL:
                gdc_wait()
            for m_idx in tl.static_range(M_TILES):
                m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m < M
                pos_raw = tl.load(pos_ptr + m, mask=m_mask, other=0)
                # Clamp negative dummy positions to 0 so padded rows cannot turn into -inf/NaN.
                pos_f = tl.maximum(pos_raw, 0).to(tl.float32)
                lp = _round_bf16(libdevice.log(pos_f + 1.0))
                scale = _round_bf16(_round_bf16(lp * s_val) + b_val)
                a_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                a = (a_raw * scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a, kb, out_dtype=tl.float32)
                tl.store(
                    fq_base + m[:, None].to(tl.int64) * fq_sm + n[None, :],
                    acc.to(tl.bfloat16),
                    mask=m_mask[:, None],
                )
        else:
            k0 = tl.arange(0, 64)
            k1 = 64 + k0
            kb0 = tl.load(
                kb_base + k0[:, None].to(tl.int64) * kb_sk + n[None, :],
                eviction_policy="evict_first",
            )
            kb1 = tl.load(
                kb_base + k1[:, None].to(tl.int64) * kb_sk + n[None, :],
                eviction_policy="evict_first",
            )
            if USE_PDL:
                gdc_wait()
            for m_idx in tl.static_range(M_TILES):
                m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m < M
                pos_raw = tl.load(pos_ptr + m, mask=m_mask, other=0)
                pos_f = tl.maximum(pos_raw, 0).to(tl.float32)
                lp = _round_bf16(libdevice.log(pos_f + 1.0))
                scale = _round_bf16(_round_bf16(lp * s_val) + b_val)
                a0_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + k0[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                a0 = (a0_raw * scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a0, kb0, out_dtype=tl.float32)
                a1_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + k1[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                a1 = (a1_raw * scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a1, kb1, acc, out_dtype=tl.float32)
                tl.store(
                    fq_base + m[:, None].to(tl.int64) * fq_sm + n[None, :],
                    acc.to(tl.bfloat16),
                    mask=m_mask[:, None],
                )
    else:
        d = tl.arange(0, 64)
        if USE_PDL:
            gdc_wait()
        for m_idx in tl.static_range(M_TILES):
            m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m < M
            if ROPE:
                pos_raw = tl.load(pos_ptr + m, mask=m_mask, other=0)
                pos_f = tl.maximum(pos_raw, 0).to(tl.float32)
                lp = _round_bf16(libdevice.log(pos_f + 1.0))
                scale = _round_bf16(_round_bf16(lp * s_val) + b_val)
                hi_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + (64 + d[None, :]),
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                hi = (hi_raw * scale[:, None]).to(tl.bfloat16)
                if APPLY_ROPE:
                    # Clamp table lookup index to [0, max_pos] to prevent OOB reads on dummy rows.
                    safe_pos = tl.minimum(tl.maximum(pos_raw.to(tl.int64), 0), max_pos)
                    half = tl.arange(0, 32)
                    qc = tl.load(
                        rope_ptr + safe_pos[:, None] * 64 + half[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    qs = tl.load(
                        rope_ptr + safe_pos[:, None] * 64 + 32 + half[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    q0, q1 = tl.split(tl.reshape(hi, [BLOCK_M, 32, 2]))
                    q0 = q0.to(tl.float32)
                    q1 = q1.to(tl.float32)
                    r0 = (q0 * qc - q1 * qs).to(tl.bfloat16)
                    r1 = (q0 * qs + q1 * qc).to(tl.bfloat16)
                    tl.store(
                        fq_base + m[:, None].to(tl.int64) * fq_sm + (512 + d[None, :]),
                        tl.reshape(tl.join(r0, r1), [BLOCK_M, 64]),
                        mask=m_mask[:, None],
                    )
                else:
                    tl.store(
                        fq_base + m[:, None].to(tl.int64) * fq_sm + (512 + d[None, :]),
                        hi,
                        mask=m_mask[:, None],
                    )
            else:
                tl.store(
                    fq_base + m[:, None].to(tl.int64) * fq_sm + (512 + d[None, :]),
                    tl.zeros([BLOCK_M, 64], dtype=tl.bfloat16),
                    mask=m_mask[:, None],
                )
    if USE_PDL:
        gdc_launch_dependents()
