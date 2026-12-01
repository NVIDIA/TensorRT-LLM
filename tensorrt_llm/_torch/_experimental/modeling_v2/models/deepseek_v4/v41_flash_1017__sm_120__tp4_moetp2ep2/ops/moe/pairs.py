# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert-major routed-MoE path for the smallest decode batches (T * top_k <= 47, T <= 7).

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/moe_pairs.py (moe_pairs_expert_major)
and quant_kernels.qdq_fp8. Five launches, fixed shapes, no host sync (CUDA-graph safe):
  * _qdq_kernel: x -> qdq_fp8(x) in BF16 (1x32 UE8M0 / E4M3, the reference's activation quant; exact in BF16);
  * _route_kernel (one program): stable sort of this rank's pairs by local expert and the chunk list (up to PC
    consecutive pairs of one expert per chunk);
  * _gate_up_kernel: program (n-block, chunk) decodes its expert's w1 / w3 FP4 tiles ONCE per 128-wide K block
    (cvt.rn.f16x2.e2m1x2 on SM100a/120a) and applies them to each pair of the chunk with the reference's
    per-pair expression (16-wide and 4-wide sums, FP32 accumulator per pair); epilogue = swiglu_qdq_fp8 on the
    BF16-rounded g, u (route weight before the BF16 round);
  * _down_kernel: the same for w2 on the qdq'd hidden rows -> FP32 K-partial rows [T * top_k, D];
  * _slot_sum_kernel: y[t] = sum over token t's slots in ATen's .sum(dim=1) order (4 accumulators by slot % 4,
    then ((a0 + a1) + a2) + a3); slots on other ranks add +0.0 without being read.
Weights are read in TensorRT-LLM's storage (weights.RoutedExpertWeights: w1 / w3 row ranges of w3_w1_weight,
scales raw or 128x4-swizzled). Engine configuration at P <= 192 (idea 225, jobs 1478 / 1501): PC 1, BN 32, U 2,
prefetch, cvt decode, 8 warps for both GEMVs.

Numerics: engine class "reordered" vs the reference moe_experts (exact products; check: rel_l2 <= 1e-3 vs the
reference, bitwise the ALU-decode / 4-warp configuration); with sharded experts the output is a K-partial
(class precision vs the reference, as persist.py). Its summation order differs from persist.py's.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .helpers import _INV_FP8_MAX, _pow2_ceil_exp, _swiglu_math, sf_off
from .weights import RoutedExpertWeights

PAIRS_MAX = 47          # fast_ops.PAIRS_MAX_PERSIST: 'auto' sends T * top_k <= 47 here when persist serves


@triton.jit
def _qdq_kernel(x_ptr, y_ptr, n_entries, BB: tl.constexpr):
    """y = qdq_fp8(x) over contiguous 1x32 blocks (quant_kernels._fp8_quant_kernel WRITE_Y, no padding)."""
    idx = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB)
    valid = idx < n_entries
    c = tl.arange(0, 32)
    offs = idx[:, None] * 32 + c[None, :]
    m = valid[:, None]
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.math.div_rn(x, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    y = q.to(tl.float8e4nv).to(tl.float32) * s[:, None]
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=m)


def qdq_fp8_bf16(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    n = x.numel() // 32
    if n:
        _qdq_kernel[(triton.cdiv(n, 64),)](x, y, n, BB=64)
    return y


@triton.jit
def _fp4_lo(b):
    h = ((b & 0x8) << 12) | ((b & 0x7) << 9)
    return h.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0


@triton.jit
def _fp4_hi(b):
    h = ((b & 0x80) << 8) | ((b & 0x70) << 5)
    return h.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0


@triton.jit
def _fp4_cvt(b):
    """uint8 b -> (low nibble, high nibble) as exact FP32 E2M1 values: one cvt.rn.f16x2.e2m1x2 per byte
    (sm_100a / sm_120a; low nibble -> low half) and two exact cvt.f32.f16 (= _fp4_lo / _fp4_hi bitwise)."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 q0, q1, q2, q3;
        .reg .b32 d0, d1, d2, d3;
        .reg .b16 l0, l1, l2, l3, h0, h1, h2, h3;
        mov.b32 {q0, q1, q2, q3}, $8;
        cvt.rn.f16x2.e2m1x2 d0, q0;
        cvt.rn.f16x2.e2m1x2 d1, q1;
        cvt.rn.f16x2.e2m1x2 d2, q2;
        cvt.rn.f16x2.e2m1x2 d3, q3;
        mov.b32 {l0, h0}, d0;
        mov.b32 {l1, h1}, d1;
        mov.b32 {l2, h2}, d2;
        mov.b32 {l3, h3}, d3;
        cvt.f32.f16 $0, l0;
        cvt.f32.f16 $1, l1;
        cvt.f32.f16 $2, l2;
        cvt.f32.f16 $3, l3;
        cvt.f32.f16 $4, h0;
        cvt.f32.f16 $5, h1;
        cvt.f32.f16 $6, h2;
        cvt.f32.f16 $7, h3;
        }
        """,
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,r",
        args=[b], dtype=(tl.float32, tl.float32), is_pure=True, pack=4)


@triton.jit
def _ue8m0(sc):
    return tl.where(sc == 0, tl.exp2((sc - 127).to(tl.float32)), (sc << 23).to(tl.float32, bitcast=True))


@triton.jit
def _max_fn(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min_fn(a, b):
    return tl.minimum(a, b)


@triton.jit
def _route_kernel(idx_ptr, perm_ptr, sexp_ptr, chs_ptr, chc_ptr, scratch_ptr, P, NCH, e0, n_local,
                  PB: tl.constexpr, PC: tl.constexpr):
    """perm[s] = pair at sorted position s (local pairs first, by expert, stable), sexp[s] = its local expert;
    chunk c covers sorted positions chs[c] .. chs[c] + chc[c] (chc = 0: unused)."""
    i = tl.arange(0, PB)
    m = i < P
    loc = tl.load(idx_ptr + i, mask=m, other=-1) - e0
    valid = m & (loc >= 0) & (loc < n_local)
    ex = tl.where(valid, loc, n_local).to(tl.int32)
    key = tl.sort(ex * PB + i)
    se = key // PB
    sp = key - se * PB
    tl.store(scratch_ptr + i, se)
    tl.store(chc_ptr + i, tl.zeros([PB], dtype=tl.int32), mask=i < NCH)
    tl.debug_barrier()
    prev = tl.load(scratch_ptr + i - 1, mask=i > 0, other=-1)
    nxt = tl.load(scratch_ptr + i + 1, mask=i < PB - 1, other=-1)
    run_start = tl.associative_scan(tl.where(prev != se, i, 0), 0, _max_fn)
    run_end = tl.associative_scan(tl.where(nxt != se, i + 1, PB), 0, _min_fn, reverse=True)
    rank = i - run_start
    lead = (se < n_local) & (rank % PC == 0)
    chid = tl.cumsum(lead.to(tl.int32), 0) - 1
    tl.store(perm_ptr + i, sp, mask=m)
    tl.store(sexp_ptr + i, se, mask=m)
    tl.debug_barrier()
    tl.store(chs_ptr + chid, i, mask=lead)
    tl.store(chc_ptr + chid, tl.minimum(run_end - i, PC), mask=lead)


@triton.jit
def _pair_dot(lo, hi, sc, xe, xo, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """The reference pair GEMV's per-pair, per-K-block expression."""
    part = lo * xe[None, :] + hi * xo[None, :]                       # [BN, BK/2]
    part = tl.reshape(part, [BLOCK_N, BLOCK_K // 32, 16])
    blk = tl.sum(part, axis=2)                                        # [BN, BK/32]
    return tl.sum(blk * sc, axis=1)


@triton.jit
def _xload(xw_ptr, xrow, k0, half):
    """BF16 x[row, k0 + 2*half] and x[row, k0 + 2*half + 1] as FP32, from int32 words (exact)."""
    w = tl.load(xw_ptr + xrow + k0 // 2 + half)
    xe = (w << 16).to(tl.float32, bitcast=True)
    xo = (w & -65536).to(tl.float32, bitcast=True)
    return xe, xo


@triton.jit
def _block_pass(b, q, xw_ptr, r0, r1, r2, r3, k0, half, c, a0, a1, a2, a3,
                PC: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DEC: tl.constexpr):
    """One decoded K block applied to the chunk's pairs (pair j only if j < c)."""
    if DEC:
        lo, hi = _fp4_cvt(b)
    else:
        bi = b.to(tl.int32)
        lo = _fp4_lo(bi)
        hi = _fp4_hi(bi)
    sc = _ue8m0(q.to(tl.int32))
    xe, xo = _xload(xw_ptr, r0, k0, half)
    a0 += _pair_dot(lo, hi, sc, xe, xo, BLOCK_N, BLOCK_K)
    if PC > 1:
        if c > 1:
            xe, xo = _xload(xw_ptr, r1, k0, half)
            a1 += _pair_dot(lo, hi, sc, xe, xo, BLOCK_N, BLOCK_K)
    if PC > 2:
        if c > 2:
            xe, xo = _xload(xw_ptr, r2, k0, half)
            a2 += _pair_dot(lo, hi, sc, xe, xo, BLOCK_N, BLOCK_K)
        if c > 3:
            xe, xo = _xload(xw_ptr, r3, k0, half)
            a3 += _pair_dot(lo, hi, sc, xe, xo, BLOCK_N, BLOCK_K)
    return a0, a1, a2, a3


@triton.jit
def _sload(s_ptr, e64, srow, kq, kx, m2, K, EROWS, SWZ: tl.constexpr):
    """Scale bytes [BN, BK/32] of rows srow at K offset kx (masked past K: 127 = 1.0)."""
    off = sf_off(e64, srow[:, None], kx // 32 + kq[None, :], EROWS, K // 32, SWZ)
    return tl.load(s_ptr + off, mask=m2 & (kx < K), other=127)


@triton.jit
def _load_group(w_ptr, s_ptr, wbase, e64, srow, kq, k0, m2, K, EROWS, U: tl.constexpr, BLOCK_K: tl.constexpr,
                SWZ: tl.constexpr):
    """Raw FP4 bytes and UE8M0 bytes of the U consecutive K blocks at k0 (masked past K)."""
    b0 = tl.load(w_ptr + wbase + k0 // 2, mask=m2 & (k0 < K), other=0)
    q0 = _sload(s_ptr, e64, srow, kq, k0, m2, K, EROWS, SWZ)
    b1 = b0
    q1 = q0
    b2 = b0
    q2 = q0
    b3 = b0
    q3 = q0
    if U > 1:
        k1 = k0 + BLOCK_K
        b1 = tl.load(w_ptr + wbase + k1 // 2, mask=m2 & (k1 < K), other=0)
        q1 = _sload(s_ptr, e64, srow, kq, k1, m2, K, EROWS, SWZ)
    if U > 2:
        k2 = k0 + 2 * BLOCK_K
        k3 = k0 + 3 * BLOCK_K
        b2 = tl.load(w_ptr + wbase + k2 // 2, mask=m2 & (k2 < K), other=0)
        q2 = _sload(s_ptr, e64, srow, kq, k2, m2, K, EROWS, SWZ)
        b3 = tl.load(w_ptr + wbase + k3 // 2, mask=m2 & (k3 < K), other=0)
        q3 = _sload(s_ptr, e64, srow, kq, k3, m2, K, EROWS, SWZ)
    return b0, b1, b2, b3, q0, q1, q2, q3


@triton.jit
def _group_pass(b0, b1, b2, b3, q0, q1, q2, q3, xw_ptr, r0, r1, r2, r3, k0, half, c, a0, a1, a2, a3,
                PC: tl.constexpr, U: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                DEC: tl.constexpr):
    """The group's U blocks in K order (K is a multiple of U * BLOCK_K)."""
    a0, a1, a2, a3 = _block_pass(b0, q0, xw_ptr, r0, r1, r2, r3, k0, half, c, a0, a1, a2, a3,
                                 PC, BLOCK_N, BLOCK_K, DEC)
    if U > 1:
        a0, a1, a2, a3 = _block_pass(b1, q1, xw_ptr, r0, r1, r2, r3, k0 + BLOCK_K, half, c, a0, a1, a2, a3,
                                     PC, BLOCK_N, BLOCK_K, DEC)
    if U > 2:
        a0, a1, a2, a3 = _block_pass(b2, q2, xw_ptr, r0, r1, r2, r3, k0 + 2 * BLOCK_K, half, c, a0, a1, a2, a3,
                                     PC, BLOCK_N, BLOCK_K, DEC)
        a0, a1, a2, a3 = _block_pass(b3, q3, xw_ptr, r0, r1, r2, r3, k0 + 3 * BLOCK_K, half, c, a0, a1, a2, a3,
                                     PC, BLOCK_N, BLOCK_K, DEC)
    return a0, a1, a2, a3


@triton.jit
def _swiglu_qdq_store(ag, au, wt_ptr, p, h_ptr, n, nmask, N, limit, CLAMP: tl.constexpr, BLOCK_N: tl.constexpr):
    """swiglu_qdq_fp8 on the BF16-rounded g and u of pair p, columns n."""
    g = ag.to(tl.bfloat16).to(tl.float32)
    u = au.to(tl.bfloat16).to(tl.float32)
    h = _swiglu_math(g, u, limit, CLAMP)
    h = tl.load(wt_ptr + p).to(tl.float32) * h
    h = h.to(tl.bfloat16).to(tl.float32)
    hb = tl.reshape(h, [BLOCK_N // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(hb), axis=1), 1e-4)
    v = amax * 0.002232142857142857
    bits = v.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.div_rn(hb, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q = q.to(tl.float8e4nv).to(tl.float32) * s[:, None]
    tl.store(h_ptr + p.to(tl.int64) * N + n, tl.reshape(q, [BLOCK_N]).to(tl.bfloat16), mask=nmask)


@triton.jit
def _chunk_pairs(perm_ptr, s0, c):
    p0 = tl.load(perm_ptr + s0)
    p1 = tl.load(perm_ptr + s0 + tl.minimum(1, c - 1))
    p2 = tl.load(perm_ptr + s0 + tl.minimum(2, c - 1))
    p3 = tl.load(perm_ptr + s0 + tl.minimum(3, c - 1))
    return p0, p1, p2, p3


@triton.jit
def _gate_up_kernel(xw_ptr, w13_ptr, s13_ptr, wt_ptr, perm_ptr, sexp_ptr, chs_ptr, chc_ptr, h_ptr,
                    N, K, EROWS, W1_R0, W3_R0, limit, XDIV: tl.constexpr, CLAMP: tl.constexpr, PC: tl.constexpr,
                    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, U: tl.constexpr, PREFETCH: tl.constexpr,
                    DEC: tl.constexpr = 0, SWZ: tl.constexpr = False):
    nb = tl.program_id(0)
    ch = tl.program_id(1)
    c = tl.load(chc_ptr + ch)
    if c > 0:
        s0 = tl.load(chs_ptr + ch)
        e64 = tl.load(sexp_ptr + s0).to(tl.int64)
        p0, p1, p2, p3 = _chunk_pairs(perm_ptr, s0, c)
        r0 = (p0 // XDIV).to(tl.int64) * (K // 2)
        r1 = (p1 // XDIV).to(tl.int64) * (K // 2)
        r2 = (p2 // XDIV).to(tl.int64) * (K // 2)
        r3 = (p3 // XDIV).to(tl.int64) * (K // 2)
        n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = n < N
        half = tl.arange(0, BLOCK_K // 2)
        kq = tl.arange(0, BLOCK_K // 32)
        g0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        g1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        g2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        g3 = tl.zeros([BLOCK_N], dtype=tl.float32)
        u0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        u1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        u2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        u3 = tl.zeros([BLOCK_N], dtype=tl.float32)
        grow = (W1_R0 + n).to(tl.int64)
        urow = (W3_R0 + n).to(tl.int64)
        gbase = (e64 * EROWS + grow[:, None]) * (K // 2) + half[None, :]
        ubase = (e64 * EROWS + urow[:, None]) * (K // 2) + half[None, :]
        m2 = nmask[:, None]
        if PREFETCH:
            gb0, gb1, gb2, gb3, gq0, gq1, gq2, gq3 = _load_group(w13_ptr, s13_ptr, gbase, e64, grow, kq, 0, m2, K,
                                                                 EROWS, U, BLOCK_K, SWZ)
            ub0, ub1, ub2, ub3, uq0, uq1, uq2, uq3 = _load_group(w13_ptr, s13_ptr, ubase, e64, urow, kq, 0, m2, K,
                                                                 EROWS, U, BLOCK_K, SWZ)
        for k0 in range(0, K, BLOCK_K * U):
            if PREFETCH:
                nk = k0 + BLOCK_K * U
                gn0, gn1, gn2, gn3, gm0, gm1, gm2, gm3 = _load_group(w13_ptr, s13_ptr, gbase, e64, grow, kq, nk, m2,
                                                                     K, EROWS, U, BLOCK_K, SWZ)
                un0, un1, un2, un3, um0, um1, um2, um3 = _load_group(w13_ptr, s13_ptr, ubase, e64, urow, kq, nk, m2,
                                                                     K, EROWS, U, BLOCK_K, SWZ)
            else:
                gb0, gb1, gb2, gb3, gq0, gq1, gq2, gq3 = _load_group(w13_ptr, s13_ptr, gbase, e64, grow, kq, k0, m2,
                                                                     K, EROWS, U, BLOCK_K, SWZ)
                ub0, ub1, ub2, ub3, uq0, uq1, uq2, uq3 = _load_group(w13_ptr, s13_ptr, ubase, e64, urow, kq, k0, m2,
                                                                     K, EROWS, U, BLOCK_K, SWZ)
            g0, g1, g2, g3 = _group_pass(gb0, gb1, gb2, gb3, gq0, gq1, gq2, gq3, xw_ptr, r0, r1, r2, r3, k0, half, c,
                                         g0, g1, g2, g3, PC, U, BLOCK_N, BLOCK_K, DEC)
            u0, u1, u2, u3 = _group_pass(ub0, ub1, ub2, ub3, uq0, uq1, uq2, uq3, xw_ptr, r0, r1, r2, r3, k0, half, c,
                                         u0, u1, u2, u3, PC, U, BLOCK_N, BLOCK_K, DEC)
            if PREFETCH:
                gb0, gb1, gb2, gb3, gq0, gq1, gq2, gq3 = gn0, gn1, gn2, gn3, gm0, gm1, gm2, gm3
                ub0, ub1, ub2, ub3, uq0, uq1, uq2, uq3 = un0, un1, un2, un3, um0, um1, um2, um3
        _swiglu_qdq_store(g0, u0, wt_ptr, p0, h_ptr, n, nmask, N, limit, CLAMP, BLOCK_N)
        if c > 1:
            _swiglu_qdq_store(g1, u1, wt_ptr, p1, h_ptr, n, nmask, N, limit, CLAMP, BLOCK_N)
        if c > 2:
            _swiglu_qdq_store(g2, u2, wt_ptr, p2, h_ptr, n, nmask, N, limit, CLAMP, BLOCK_N)
        if c > 3:
            _swiglu_qdq_store(g3, u3, wt_ptr, p3, h_ptr, n, nmask, N, limit, CLAMP, BLOCK_N)


@triton.jit
def _down_kernel(xw_ptr, w_ptr, s_ptr, perm_ptr, sexp_ptr, chs_ptr, chc_ptr, out_ptr, N, K,
                 PC: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, U: tl.constexpr,
                 PREFETCH: tl.constexpr, DEC: tl.constexpr = 0, SWZ: tl.constexpr = False):
    nb = tl.program_id(0)
    ch = tl.program_id(1)
    c = tl.load(chc_ptr + ch)
    if c > 0:
        s0 = tl.load(chs_ptr + ch)
        e64 = tl.load(sexp_ptr + s0).to(tl.int64)
        p0, p1, p2, p3 = _chunk_pairs(perm_ptr, s0, c)
        p0 = p0.to(tl.int64)
        p1 = p1.to(tl.int64)
        p2 = p2.to(tl.int64)
        p3 = p3.to(tl.int64)
        r0 = p0 * (K // 2)
        r1 = p1 * (K // 2)
        r2 = p2 * (K // 2)
        r3 = p3 * (K // 2)
        n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = n < N
        half = tl.arange(0, BLOCK_K // 2)
        kq = tl.arange(0, BLOCK_K // 32)
        a0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_N], dtype=tl.float32)
        nrow = n.to(tl.int64)
        wbase = (e64 * N + nrow[:, None]) * (K // 2) + half[None, :]
        m2 = nmask[:, None]
        if PREFETCH:
            b0, b1, b2, b3, q0, q1, q2, q3 = _load_group(w_ptr, s_ptr, wbase, e64, nrow, kq, 0, m2, K, N, U, BLOCK_K,
                                                         SWZ)
        for k0 in range(0, K, BLOCK_K * U):
            if PREFETCH:
                n0, n1, n2, n3, m0, m1, mm2, m3 = _load_group(w_ptr, s_ptr, wbase, e64, nrow, kq, k0 + BLOCK_K * U, m2,
                                                              K, N, U, BLOCK_K, SWZ)
            else:
                b0, b1, b2, b3, q0, q1, q2, q3 = _load_group(w_ptr, s_ptr, wbase, e64, nrow, kq, k0, m2, K, N, U,
                                                             BLOCK_K, SWZ)
            a0, a1, a2, a3 = _group_pass(b0, b1, b2, b3, q0, q1, q2, q3, xw_ptr, r0, r1, r2, r3, k0, half, c,
                                         a0, a1, a2, a3, PC, U, BLOCK_N, BLOCK_K, DEC)
            if PREFETCH:
                b0, b1, b2, b3, q0, q1, q2, q3 = n0, n1, n2, n3, m0, m1, mm2, m3
        od = out_ptr.dtype.element_ty            # FP32: the K-partials of sharded experts
        tl.store(out_ptr + p0 * N + n, a0.to(od), mask=nmask)
        if c > 1:
            tl.store(out_ptr + p1 * N + n, a1.to(od), mask=nmask)
        if c > 2:
            tl.store(out_ptr + p2 * N + n, a2.to(od), mask=nmask)
        if c > 3:
            tl.store(out_ptr + p3 * N + n, a3.to(od), mask=nmask)


@triton.jit
def _slot_sum_kernel(y_ptr, idx_ptr, out_ptr, add_ptr, N, e0, n_local, KS: tl.constexpr, BLOCK: tl.constexpr,
                     ADD: tl.constexpr = False):
    """out[t] = y[t*KS:(t+1)*KS].float().sum(0) in ATen's thread_reduce order; off-rank slots = +0.0.
    ADD: + add[t] (FP32) once at the end. Stored in out's dtype."""
    t = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = n < N
    a0 = tl.zeros([BLOCK], dtype=tl.float32)
    a1 = tl.zeros([BLOCK], dtype=tl.float32)
    a2 = tl.zeros([BLOCK], dtype=tl.float32)
    a3 = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(KS):
        loc = tl.load(idx_ptr + t * KS + j) - e0
        ok = (loc >= 0) & (loc < n_local)
        v = tl.load(y_ptr + (t * KS + j) * N + n, mask=m & ok, other=0.0).to(tl.float32)
        if j % 4 == 0:
            a0 = a0 + v
        elif j % 4 == 1:
            a1 = a1 + v
        elif j % 4 == 2:
            a2 = a2 + v
        else:
            a3 = a3 + v
    acc = ((a0 + a1) + a2) + a3
    if ADD:
        acc = acc + tl.load(add_ptr + t * N + n, mask=m, other=0.0)
    tl.store(out_ptr + t * N + n, acc.to(out_ptr.dtype.element_ty), mask=m)


def _route(indices: torch.Tensor, e0: int, n_local: int, pc: int):
    p = indices.numel()
    pb = max(triton.next_power_of_2(p), 16)
    nch = min(p, p // pc + min(n_local, p))
    dev = indices.device
    perm = torch.empty(p, dtype=torch.int32, device=dev)
    sexp = torch.empty(p, dtype=torch.int32, device=dev)
    chs = torch.empty(nch, dtype=torch.int32, device=dev)
    chc = torch.empty(nch, dtype=torch.int32, device=dev)
    scratch = torch.empty(pb, dtype=torch.int32, device=dev)
    _route_kernel[(1,)](indices.contiguous(), perm, sexp, chs, chc, scratch, p, nch, e0, n_local, PB=pb, PC=pc,
                        num_warps=4)
    return perm, sexp, chs, chc, nch


def _group(k: int, want: int, bk: int = 128) -> int:
    """Largest U <= want in (4, 2, 1) with K a multiple of U * bk."""
    for u in (4, 2, 1):
        if u <= want and k % (u * bk) == 0:
            return u
    return 1


def default_config(p: int) -> dict:
    """Engine configuration by pair count (idea 225): P <= 192 -> PC 1, 8 warps; larger P keeps PC 2 / 4."""
    if p <= 192:
        return {"pc": 1, "bn1": 32, "bn2": 32, "u1": 2, "u2": 2, "prefetch": True, "dec": 1, "nw1": 8, "nw2": 8}
    pc = 2 if p <= 256 else 4
    u = 2 if pc <= 2 else 1
    return {"pc": pc, "bn1": 32, "bn2": 32, "u1": u, "u2": u, "prefetch": True, "dec": 1, "nw1": 4, "nw2": 4}


def supported(x: torch.Tensor, indices: torch.Tensor, w: RoutedExpertWeights, max_pairs: int = PAIRS_MAX) -> bool:
    if (not x.is_cuda or x.dim() != 2 or x.dtype != torch.bfloat16 or indices.dim() != 2
            or x.shape[0] != indices.shape[0] or x.shape[1] != w.hidden or x.shape[1] % 128):
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 12:
        return False
    inter = w.n_inter
    bk2 = 128 if inter % 128 == 0 else 64
    return 0 < indices.numel() <= max_pairs and inter % bk2 == 0 and inter % 32 == 0


def routed_decode_pairs(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, w: RoutedExpertWeights, *,
                        add: Optional[torch.Tensor] = None, out_dtype: torch.dtype = torch.float32,
                        cfg: Optional[dict] = None, max_pairs: int = PAIRS_MAX) -> Optional[torch.Tensor]:
    """This rank's routed-expert partial y [T, D] (out_dtype) for T * top_k <= max_pairs, or None when the call
    does not apply (the caller runs its existing path). x [T, D] BF16, indices [T, top_k] global expert ids,
    weights [T, top_k] FP32 route weights. add: FP32 [T, D] added once at the end (shared-expert partial).
    cfg: overrides of default_config (tests)."""
    if not supported(x, indices, w, max_pairs):
        return None
    t, k = indices.shape
    p = t * k
    c = dict(default_config(p), **(cfg or {}))
    pc, bn1, bn2, pf = c["pc"], c["bn1"], c["bn2"], bool(c["prefetch"])
    dec = int(c["dec"])
    nw1, nw2 = int(c["nw1"]), int(c["nw2"])
    n_local, inter, d = w.num_local, w.n_inter, w.hidden
    bk2 = 128 if inter % 128 == 0 else 64
    u1, u2 = _group(d, c["u1"]), _group(inter, c["u2"], bk2)
    xw = qdq_fp8_bf16(x).view(torch.int32)                  # [T, D/2]: BF16 pairs as words
    perm, sexp, chs, chc, nch = _route(indices, w.e0, n_local, pc)
    h = torch.empty(p, inter, dtype=torch.bfloat16, device=x.device)
    wv = weights.reshape(-1).contiguous()
    swz = w.sf_swizzled
    _gate_up_kernel[(triton.cdiv(inter, bn1), nch)](
        xw, w.w13, w.s13, wv, perm, sexp, chs, chc, h, inter, d, w.w13_rows, w.w1_row0, w.w3_row0, float(w.limit),
        XDIV=k, CLAMP=w.limit > 0, PC=pc, BLOCK_N=bn1, BLOCK_K=128, U=u1, PREFETCH=pf, DEC=dec, SWZ=swz,
        num_warps=nw1)
    yp = torch.empty(p, d, dtype=torch.float32, device=x.device)
    _down_kernel[(triton.cdiv(d, bn2), nch)](h.view(torch.int32), w.w2, w.s2, perm, sexp, chs, chc, yp, d, inter,
                                            PC=pc, BLOCK_N=bn2, BLOCK_K=bk2, U=u2, PREFETCH=pf, DEC=dec, SWZ=swz,
                                            num_warps=nw2)
    out = torch.empty(t, d, dtype=out_dtype, device=x.device)
    _slot_sum_kernel[(t, triton.cdiv(d, 1024))](yp, indices.contiguous(), out, add if add is not None else out, d,
                                                w.e0, n_local, KS=k, BLOCK=1024, ADD=add is not None)
    return out
