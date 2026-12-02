# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 router (sqrt-softplus scores, noaux_tc bias, top-6, normalized x routed_scaling_factor) as a
promoted-FP32 BF16 split-K GEMM plus a fused epilogue, and the decode fold of the routing into that epilogue.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/ffn.py:259-421 (_gate_gemm_kernel,
_gate_splitk_kernel, GATE_GEMM_CONFIGS, gate_bf16; fast_ops gate 'bf16_f32out') and kernels/gate_route.py
(_gate_route_kernel without FOLD_GEMM, as served: DSV41_GATE_FOLD = "8,16,32,128", fer_warps). The GEMM's wave-tail
split (_gate_gemm_tail_kernel, M > 1536, non-PDL) is czie main 217fcdc4's (landing 415, idea 711); it is bitwise the
plain launch. This target calls gate_bf16 only from the decode hook (9..128 rows), so the split is reachable only by a
direct call (tests, a future prefill A/B): prefill routes through DeepseekV4Gate.forward (dsv3_router_gemm_op).

gate_bf16(x, w, bias, topk, route_scale) -> (weights [T, k] FP32, indices [T, k] int64):
  * _gate_gemm: x [T, D] BF16 @ w [E, D]^T BF16 on tensor cores; each BK-wide tl.dot starts from zero and is
    added to the running FP32 sum with a separate IEEE add (add.rn.f32), split-K partials [S, T, E] FP32;
  * _gate_splitk (one program per token): scores = sum_s partial[s] in index order (add.rn), softplus
    (threshold 20, libdevice log1p / exp), sqrt_rn, + bias -> top-k by one packed int64 max per pick (lowest
    index wins exact ties, -0.0 ties +0.0), the picked unbiased scores re-derived from their own partials,
    normalized by the exact torch.sum tree of K <= 8 values (lanes (x0 + x4) + (x2 + x6) and (x1 + x5) +
    (x3 + x7), then lane0 + lane1), div_rn by (sum + 1e-20), * route_scale.
gate_route(...): the same two launches, but the epilogue kernel also runs route_decode_q's quant programs
  and, in the last token's CTA (int32 counter, tag "moe_route"), the routing -> (weights, indices, RouteDecode)
  for persist.routed_decode_persist(routing=...): 3 launches -> 2 (engine stage 0, jobs 4366 / 4376: 10.41 /
  10.48 / 11.98 / 14.25 -> 7.27 / 7.60 / 9.33 / 13.28 us per layer at T = 8 / 16 / 32 / 128).

Numerics: engine class "reordered" vs the reference gate (F.linear(x.float(), w.float()) FP32 GEMM; error vs
FP64 ~1.7e-7 relative, the reference's own ~1.4-2e-7); the epilogue is the reference's expressions bitwise on
those scores (engine check: weights within rel_l2 1e-3 / indices equal except near-ties; gate_route bitwise
gate_bf16 + route_decode_q). Against TensorRT-LLM's dsv3_router_gemm_op + DeepSeekV4MoeRoutingMethod: class
precision (another GEMM summation; ties broken by lowest index).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older layout
    from triton.language.extra.cuda import libdevice

from ..common import counters as _cnt
from . import pdl as _pdl
from .helpers import _INV_FP8_MAX, _add_rn, _pick, _pow2_ceil_exp
from .route import RouteDecode, decode_plan, route_shapes, routeq_qb


@triton.jit
def _gate_gemm_kernel(x_ptr, w_ptr, p_ptr, M, N: tl.constexpr, K: tl.constexpr, K_SPLIT: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PDL_TRIGGER: tl.constexpr = False):
    # x [M, K] and w [N, K] row-major (contiguous). No programmatic attribute (edge E_GATE is off): it orders
    # the chain behind every earlier kernel of the stream. PDL_TRIGGER = edge E_EPI: early trigger.
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k0 = ps.to(tl.int64) * K_SPLIT
    ap = x_ptr + rm[:, None].to(tl.int64) * K + k0 + rk[None, :]
    bp = w_ptr + rn[None, :].to(tl.int64) * K + k0 + rk[:, None]
    am, bm = rm[:, None] < M, rn[None, :] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_SPLIT, BK):
        a = tl.load(ap, mask=am, other=0.0)
        b = tl.load(bp, mask=bm, other=0.0)
        acc = _add_rn(acc, tl.dot(a, b))
        ap += BK
        bp += BK
    out = p_ptr + (ps.to(tl.int64) * M + rm[:, None]) * N + rn[None, :]
    tl.store(out, acc, mask=am & bm)


@triton.jit
def _gate_tile(x_ptr, w_ptr, p_ptr, M, row0, pn, ps, N: tl.constexpr, K: tl.constexpr, K_SPLIT: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # _gate_gemm_kernel's per-tile body for rows row0 .. row0 + BM - 1 (same loads, same BK-step tl.dot + _add_rn chain)
    rm = row0 + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k0 = ps.to(tl.int64) * K_SPLIT
    ap = x_ptr + rm[:, None].to(tl.int64) * K + k0 + rk[None, :]
    bp = w_ptr + rn[None, :].to(tl.int64) * K + k0 + rk[:, None]
    am, bm = rm[:, None] < M, rn[None, :] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_SPLIT, BK):
        a = tl.load(ap, mask=am, other=0.0)
        b = tl.load(bp, mask=bm, other=0.0)
        acc = _add_rn(acc, tl.dot(a, b))
        ap += BK
        bp += BK
    out = p_ptr + (ps.to(tl.int64) * M + rm[:, None]) * N + rn[None, :]
    tl.store(out, acc, mask=am & bm)


@triton.jit
def _gate_gemm_tail_kernel(x_ptr, w_ptr, p_ptr, M, N_MAIN, NMB, NNB, N: tl.constexpr, K: tl.constexpr,
                           K_SPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           TBM: tl.constexpr):
    """_gate_gemm_kernel's (BM, BN, split) units in its launch order (pm fastest, then pn, then ps) on a 1-D grid:
    units u < N_MAIN (a whole number of waves of SMs) run as BM x BN tiles; each remaining unit is cut into
    BM // TBM row pieces of TBM x BN, so the last partial wave is spread over many SMs. Every element keeps
    the same K chain (BK-step tl.dot from 0 + _add_rn in k order), so the partials are bitwise the plain launch's."""
    pid = tl.program_id(0)
    if pid < N_MAIN:
        pm = pid % NMB
        pn = (pid // NMB) % NNB
        ps = pid // (NMB * NNB)
        _gate_tile(x_ptr, w_ptr, p_ptr, M, pm * BM, pn, ps, N, K, K_SPLIT, BM, BN, BK)
    else:
        q = pid - N_MAIN
        u = N_MAIN + q // (BM // TBM)
        pm = u % NMB
        pn = (u // NMB) % NNB
        ps = u // (NMB * NNB)
        _gate_tile(x_ptr, w_ptr, p_ptr, M, pm * BM + (q % (BM // TBM)) * TBM, pn, ps, N, K, K_SPLIT, TBM, BN, BK)


@triton.jit
def _topk_token(p_ptr, b_ptr, wo_ptr, io_ptr, route_scale, t, T, N, SPLIT: tl.constexpr, KTOP: tl.constexpr,
                KP: tl.constexpr, BLOCK_E: tl.constexpr, CG: tl.constexpr):
    """One token's epilogue on scores = sum_s partial[s] (index order): the engine's _gate_splitk_kernel body
    (CG: .cg loads, the folded kernel's partials written by another grid in flight)."""
    e = tl.arange(0, BLOCK_E)
    m = e < N
    if CG:
        x = tl.load(p_ptr + t * N + e, mask=m, other=0.0, cache_modifier=".cg")
        for s in tl.static_range(1, SPLIT):
            x = _add_rn(x, tl.load(p_ptr + (s * T + t) * N + e, mask=m, other=0.0, cache_modifier=".cg"))
    else:
        x = tl.load(p_ptr + t * N + e, mask=m, other=0.0)
        for s in tl.static_range(1, SPLIT):
            x = _add_rn(x, tl.load(p_ptr + (s * T + t) * N + e, mask=m, other=0.0))
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))   # F.softplus, threshold 20
    sc = tl.sqrt_rn(sp)
    bias = tl.load(b_ptr + e, mask=m, other=0.0).to(tl.float32)
    biased = tl.where(m, sc + bias, float("-inf"))
    kk = tl.arange(0, KP)
    # one packed int64 max per pick: high word = order-preserving int32 of biased (-0.0 folded onto +0.0, so
    # it ties +0.0 as ==), low word = BLOCK_E - 1 - e (the lowest index wins exact ties)
    fb = biased.to(tl.int32, bitcast=True)
    fb = tl.where(fb == -2147483648, 0, fb)
    fk = tl.where(fb < 0, fb ^ 0x7FFFFFFF, fb)
    key = (fk.to(tl.int64) << 32) | (BLOCK_E - 1 - e).to(tl.int64)
    iv = tl.zeros([KP], dtype=tl.int32)
    for j in tl.static_range(KTOP):
        kmax = tl.max(key, axis=0)
        idx = BLOCK_E - 1 - kmax.to(tl.int32)
        iv = tl.where(kk == j, idx, iv)
        key = tl.where(e == idx, -9223372036854775807, key)   # below every live key (-inf included)
    # the K picked scores re-derived on a [KP] vector from their own partials with sc's op chain (bitwise sc[idx])
    kq = kk < KTOP
    if CG:
        xv = tl.load(p_ptr + t * N + iv, mask=kq, other=0.0, cache_modifier=".cg")
        for s in tl.static_range(1, SPLIT):
            xv = _add_rn(xv, tl.load(p_ptr + (s * T + t) * N + iv, mask=kq, other=0.0, cache_modifier=".cg"))
    else:
        xv = tl.load(p_ptr + t * N + iv, mask=kq, other=0.0)
        for s in tl.static_range(1, SPLIT):
            xv = _add_rn(xv, tl.load(p_ptr + (s * T + t) * N + iv, mask=kq, other=0.0))
    spv = tl.where(xv > 20.0, xv, libdevice.log1p(libdevice.exp(xv)))
    wv = tl.where(kq, tl.sqrt_rn(spv), 0.0)
    # torch's sum(dim=-1) over the K (<= 8) weights, bitwise (every summation tree enumerated against torch)
    lane0 = (_pick(wv, kk, 0) + _pick(wv, kk, 4)) + (_pick(wv, kk, 2) + _pick(wv, kk, 6))
    lane1 = (_pick(wv, kk, 1) + _pick(wv, kk, 5)) + (_pick(wv, kk, 3) + _pick(wv, kk, 7))
    tot = lane0 + lane1
    wn = tl.div_rn(wv, tot + 1e-20) * route_scale
    tl.store(wo_ptr + t * KTOP + kk, wn, mask=kq)
    tl.store(io_ptr + t * KTOP + kk, iv.to(tl.int64), mask=kq)


@triton.jit
def _gate_splitk_kernel(p_ptr, b_ptr, w_out, i_out, T, route_scale, E: tl.constexpr, SPLIT: tl.constexpr,
                        K: tl.constexpr, KP: tl.constexpr, BLOCK_E: tl.constexpr,
                        USE_PDL: tl.constexpr = False, PDL_TRIGGER: tl.constexpr = False):
    """USE_PDL = edge E_EPI (entry wait first, R1 / R2); PDL_TRIGGER = edge E_ROUTE (early trigger)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    _topk_token(p_ptr, b_ptr, w_out, i_out, route_scale, t, T, E, SPLIT, K, KP, BLOCK_E, False)


@triton.jit
def _route_tiles(t_ptr, maxt, cnt, start, jj, BMT: tl.constexpr, TB: tl.constexpr):
    """One tile table (route_decode_q's layout), written per expert: tile texcl[j] + k of expert j is
    (j, start_j + k * BMT, min(start_j + (k + 1) * BMT, start_j + cnt_j)); (0, 0, 0) from the last tile to maxt."""
    nt = (cnt + BMT - 1) // BMT
    tincl = tl.cumsum(nt, axis=0)
    texcl = tincl - nt
    total = tl.sum(nt, axis=0)
    kmx = tl.max(nt, axis=0)
    for k in range(0, kmx):
        ti = texcl + k
        ok = (k < nt) & (ti < maxt)
        r0 = start + k * BMT
        r1 = tl.minimum(r0 + BMT, start + cnt)
        tl.store(t_ptr + 3 * ti, jj, mask=ok)
        tl.store(t_ptr + 3 * ti + 1, r0, mask=ok)
        tl.store(t_ptr + 3 * ti + 2, r1, mask=ok)
    for c0 in range(0, maxt, TB):
        i = c0 + tl.arange(0, TB)
        zm = (i >= total) & (i < maxt)
        z = tl.zeros([TB], dtype=tl.int32)
        tl.store(t_ptr + 3 * i, z, mask=zm)
        tl.store(t_ptr + 3 * i + 1, z, mask=zm)
        tl.store(t_ptr + 3 * i + 2, z, mask=zm)


@triton.jit
def _gate_route_kernel(x_ptr, p_ptr, b_ptr, wo_ptr, io_ptr, route_scale,
                       tiles_ptr, np_ptr, rows_ptr, wsel_ptr, pos_ptr, e0, NL, MAXT13, MAXT2,
                       q_ptr, s_ptr, n_entries, slot_ptr, pad_slot, cnt_ptr, M,
                       N: tl.constexpr, K: tl.constexpr, SPLIT: tl.constexpr, NQ: tl.constexpr,
                       KTOP: tl.constexpr, KP: tl.constexpr, BLOCK_E: tl.constexpr,
                       BM13: tl.constexpr, BM2: tl.constexpr, NLP: tl.constexpr, PB: tl.constexpr,
                       TB: tl.constexpr, QB: tl.constexpr,
                       USE_PDL: tl.constexpr = False, PDL_TRIGGER: tl.constexpr = False,
                       PAD: tl.constexpr = False):
    """Programs [0, NQ): route_decode_q's quant programs on x (the router input = the MoE input). Programs
    [NQ, NQ + T): one token each, _gate_splitk's body, then a release bump of counter 1; the LAST arriver
    (old == T - 1) re-reads all tokens' indices / weights (.cg) and runs route_decode_q's routing (histogram,
    tile tables scattered per expert = the same entries, tl.sort placement), then resets the counter.
    PDL: USE_PDL = edge E_EPI (wait first in every program); PDL_TRIGGER = edge E_PERSIST right after it. The
    persist launch's wait returns only after this whole grid completed, so it sees the last arriver's tables."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    KB: tl.constexpr = K // 32
    if pid < NQ:
        qi = pid.to(tl.int64) * QB + tl.arange(0, QB)
        qv = qi < n_entries
        qr = qi // KB
        qkb = qi - qr * KB
        qc = tl.arange(0, 32)
        qoffs = qr[:, None] * K + qkb[:, None] * 32 + qc[None, :]
        qm = qv[:, None]
        qx = tl.load(x_ptr + qoffs, mask=qm, other=0.0).to(tl.float32)
        qamax = tl.maximum(tl.max(tl.abs(qx), axis=1), 1e-4)
        qe = _pow2_ceil_exp(qamax * _INV_FP8_MAX)
        qs = (qe << 23).to(tl.float32, bitcast=True)
        qq = tl.math.div_rn(qx, qs[:, None])
        qq = tl.minimum(tl.maximum(qq, -448.0), 448.0)
        q8 = qq.to(tl.float8e4nv)
        tl.store(q_ptr + qoffs, q8, mask=qm)
        tl.store(s_ptr + qi, tl.where(qv, qe, 0).to(tl.uint8), mask=qv)
    else:
        T = M
        t = (pid - NQ).to(tl.int64)
        _topk_token(p_ptr, b_ptr, wo_ptr, io_ptr, route_scale, t, T, N, SPLIT, KTOP, KP, BLOCK_E, True)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + 1, 1, sem="acq_rel", scope="gpu")
        if old == T - 1:
            # ---- the last token's CTA: route_decode_q's routing programs, in one program ----
            P = T * KTOP
            jj = tl.arange(0, NLP)
            pp = tl.arange(0, PB)
            pm_ = pp < P
            loc = (tl.load(io_ptr + pp, mask=pm_, other=0, cache_modifier=".cg") - e0).to(tl.int32)
            if PAD:
                rsl = tl.load(slot_ptr + pp // KTOP, mask=pm_, other=0)
                rkey = tl.where(pm_ & (loc >= 0) & (loc < NL) & (rsl != pad_slot), loc, NL)
            else:
                rkey = tl.where(pm_ & (loc >= 0) & (loc < NL), loc, NL)
            cnt = tl.histogram(rkey, NLP)
            cnt = tl.where(jj < NL, cnt, 0)
            start = tl.cumsum(cnt, axis=0) - cnt
            tl.store(np_ptr, tl.sum(cnt, axis=0))
            _route_tiles(tiles_ptr, MAXT13, cnt, start, jj, BM13, TB)
            _route_tiles(tiles_ptr + 3 * MAXT13, MAXT2, cnt, start, jj, BM2, TB)
            srt = tl.sort(rkey * PB + pp)                # unique values: = the stable sort by key
            f = srt % PB                                 # flat pair at sorted position pp
            local = (srt // PB) < NL
            tl.store(pos_ptr + f, tl.where(local, pp, -1), mask=f < P)
            tl.store(rows_ptr + pp, (f // KTOP).to(tl.int32), mask=local)
            tl.store(wsel_ptr + pp, tl.load(wo_ptr + f, mask=local, other=0.0, cache_modifier=".cg").to(tl.float32),
                     mask=local)
            tl.store(cnt_ptr + 1, 0)


# (bound, (BM, BN, BK, SPLIT, num_warps, num_stages)) per token-count bucket (upper bound inclusive): tuned on
# the 384 x 5120 router, RTX PRO 6000 (engine gate_gemm_tune.py job 405; the 32 / 128 buckets re-tuned in job
# 2325).
GATE_GEMM_CONFIGS = ((16, (16, 32, 128, 10, 4, 3)), (32, (16, 16, 64, 10, 2, 4)), (64, (32, 64, 64, 10, 4, 3)),
                     (128, (64, 64, 64, 10, 8, 4)), (256, (64, 64, 64, 5, 4, 3)), (512, (128, 64, 64, 4, 8, 3)),
                     (1024, (64, 64, 64, 4, 4, 3)), (1 << 62, (128, 64, 64, 4, 8, 3)))
# Captured decode T served by the fold (engine DSV41_GATE_FOLD "8,16,32,128" = pdl.TABLE's buckets).
GATE_FOLD_T = (8, 128)
MAX_EXPERTS = 512       # one program holds a token's scores (BLOCK_E lanes)
# Wave-tail split (czie landing 415, idea 711, gate_retune_s0.md): for M > GATE_TAIL_MIN_M on non-PDL launches, when
# the (BM, BN, split) units fill an even number >= 2 of whole SM waves plus a remainder, the remainder units run as
# GATE_TAIL_BM-row pieces (czie pair: -2.5 .. -12% per gate call at 2048 .. 8314 rows). M <= 1536 and every captured
# decode launch keep the plain grid (below 1536 the last bucket's grid is < 2 waves: the host math is skipped).
GATE_TAIL_BM = 32
GATE_TAIL_MIN_M = 1536
_SMS: dict = {}


def _sm_count(dev) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    s = _SMS.get(i)
    if s is None:
        s = _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return s


def gate_gemm_config(m: int):
    for bound, cfg in GATE_GEMM_CONFIGS:
        if m <= bound:
            return cfg
    return GATE_GEMM_CONFIGS[-1][1]


def fold_warps(t: int) -> int:
    """_gate_route_kernel's warps (engine fer_warps, job 4376). Bits do not depend on it."""
    return 2 if t <= 32 else 4


def supported(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, topk: int) -> bool:
    """Host-side gate of gate_bf16 (no sync): BF16 contiguous x [T, D] and w [E, D], FP32 contiguous bias [E],
    top-k <= 8, E <= 512, D a multiple of every config's SPLIT x BK, SM12x."""
    if (x.dim() != 2 or w.dim() != 2 or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16
            or not x.is_cuda or not x.is_contiguous() or not w.is_contiguous() or not bias.is_contiguous()
            or bias.dtype != torch.float32 or x.shape[1] != w.shape[1] or bias.numel() != w.shape[0]
            or not 1 <= topk <= 8 or w.shape[0] > MAX_EXPERTS or x.shape[0] == 0):
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 12:
        return False
    k = w.shape[1]
    return all(k % (c[3] * c[2]) == 0 and c[3] > 1 for _, c in GATE_GEMM_CONFIGS)


def _partials(x, w, cfg, trigger: bool, tail: bool = True) -> torch.Tensor:
    """FP32 split-K partials [SPLIT, M, N]. tail=False forces the plain grid (the bitwise check)."""
    m, k = x.shape
    n = w.shape[0]
    bm, bn, bk, split, warps, stages = cfg
    p = torch.empty(split, m, n, dtype=torch.float32, device=x.device)
    if tail and m > GATE_TAIL_MIN_M and not trigger and GATE_TAIL_BM and bm > GATE_TAIL_BM:
        nmb, nnb = triton.cdiv(m, bm), triton.cdiv(n, bn)
        units = nmb * nnb * split
        sms = _sm_count(x.device)
        waves = units // sms
        n_main = waves * sms
        # only when the whole waves pair up (the cfg runs 2 CTAs per SM): then the leftover units would run as a
        # nearly empty extra round; with an odd count the last round already has a free slot per SM
        if n_main < units and waves >= 2 and waves % 2 == 0:
            grid = n_main + (units - n_main) * (bm // GATE_TAIL_BM)
            _gate_gemm_tail_kernel[(grid,)](x, w, p, m, n_main, nmb, nnb, N=n, K=k, K_SPLIT=k // split, BM=bm,
                                            BN=bn, BK=bk, TBM=GATE_TAIL_BM, num_warps=warps, num_stages=stages)
            return p
    _gate_gemm_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), split)](
        x, w, p, m, N=n, K=k, K_SPLIT=k // split, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages,
        **({"PDL_TRIGGER": True} if trigger else {}))
    return p


def gate_bf16(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, topk: int, route_scale: float, *,
              enable_pdl: bool = True, capturing: Optional[bool] = None) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(weights [T, k] FP32, indices [T, k] int64), or None when supported() fails (the caller runs its own
    router). Two launches; PDL edges E_EPI / E_ROUTE only on captured launches at T in pdl.TABLE (capturing:
    treat the call as captured, for warm-up / tests; None: query)."""
    if not supported(x, w, bias, topk):
        return None
    t = x.shape[0]
    e = w.shape[0]
    cfg = gate_gemm_config(t)
    pe = _pdl.edges(t, enable_pdl, capturing)
    p = _partials(x, w, cfg, _pdl.trig(pe, _pdl.E_EPI))
    split = p.shape[0]
    weights = torch.empty(t, topk, dtype=torch.float32, device=x.device)
    indices = torch.empty(t, topk, dtype=torch.int64, device=x.device)
    skw = dict(_pdl.wait_kw(pe, _pdl.E_EPI))
    if _pdl.trig(pe, _pdl.E_ROUTE):
        skw["PDL_TRIGGER"] = True
    _gate_splitk_kernel[(t,)](p, bias, weights, indices, t, float(route_scale), E=e, SPLIT=split, K=topk,
                              KP=8, BLOCK_E=triton.next_power_of_2(e), num_warps=4, **skw)
    return weights, indices


def gate_route(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, topk: int, route_scale: float, *,
               e0: int, n_local: int, enable_pdl: bool = True, pad=None, n_routed: int = 384,
               capturing: Optional[bool] = None) -> Optional[Tuple[torch.Tensor, torch.Tensor, RouteDecode]]:
    """gate_bf16 + route_decode_q(indices, weights, e0, n_local, bm13, bm2, x, pad=pad) in two launches ->
    (weights, indices, RouteDecode), every tensor bitwise the separate calls'. None when the fold is not
    served: not capturing, PDL off, T outside GATE_FOLD_T, the routed MoE would not run persist (T * top_k <=
    pairs.PAIRS_MAX or no decode plan), or no counter region; the caller then runs gate_bf16 (or its own
    router) and the routed MoE routes itself. x must be the MoE input (the routing pack quantizes it).
    capturing: treat the call as captured (warm-up / tests; None: query)."""
    from .pairs import PAIRS_MAX
    if not _pdl.is_capturing(capturing) or not supported(x, w, bias, topk):
        return None
    t, k = x.shape
    if not GATE_FOLD_T[0] <= t <= GATE_FOLD_T[1] or t * topk <= PAIRS_MAX:
        return None
    pe = _pdl.edges(t, enable_pdl, capturing)
    if pe == 0:
        return None
    plan = decode_plan(t, topk, n_routed)
    if plan is None or plan[0] != plan[2]:
        return None
    bm13, bm2 = plan[0], plan[2]
    cfg = gate_gemm_config(t)
    cnt = _cnt.counters(x.device, 2, "moe_route")
    if cnt is None:
        return None
    e = w.shape[0]
    dev = x.device
    p = _partials(x, w, cfg, _pdl.trig(pe, _pdl.E_EPI))
    split = p.shape[0]
    weights = torch.empty(t, topk, dtype=torch.float32, device=dev)
    indices = torch.empty(t, topk, dtype=torch.int64, device=dev)
    pp, mt13, mt2 = route_shapes(t, topk, n_local, bm13, bm2)
    tiles = torch.empty(3 * (mt13 + mt2), dtype=torch.int32, device=dev)
    n_pairs = torch.empty(1, dtype=torch.int32, device=dev)
    pos = torch.empty(pp, dtype=torch.int32, device=dev)
    rows = torch.empty(pp, dtype=torch.int32, device=dev)
    wsel = torch.empty(pp, dtype=torch.float32, device=dev)
    xq = torch.empty(t, k, dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty(t, k // 32, dtype=torch.uint8, device=dev)
    qb = routeq_qb(t)
    n = t * (k // 32)
    nq = triton.cdiv(n, qb)
    kw = dict(_pdl.wait_kw(pe, _pdl.E_EPI))
    if _pdl.trig(pe, _pdl.E_PERSIST):
        kw["PDL_TRIGGER"] = True
    if pad is not None:
        slot_t, pad_slot = pad
        assert slot_t.shape[0] == t and slot_t.is_contiguous(), "one tag per token row"
        kw["PAD"] = True
    else:
        slot_t, pad_slot = indices, 0
    _gate_route_kernel[(nq + t,)](
        x, p, bias, weights, indices, float(route_scale),
        tiles, n_pairs, rows, wsel, pos, e0, n_local, mt13, mt2, xq, xs, n, slot_t, int(pad_slot), cnt, t,
        N=e, K=k, SPLIT=split, NQ=nq, KTOP=topk, KP=8, BLOCK_E=triton.next_power_of_2(e), BM13=bm13, BM2=bm2,
        NLP=triton.next_power_of_2(n_local + 1), PB=max(triton.next_power_of_2(pp), 128), TB=64, QB=qb,
        num_warps=fold_warps(t), num_stages=cfg[5], **kw)
    rd = RouteDecode(rows, wsel, pos, tiles[:3 * mt13], mt13, tiles[3 * mt13:], mt2, n_pairs, xq, xs)
    return weights, indices, rd
