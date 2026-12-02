# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed MoE at decode sizes (8 <= T <= 341): route_decode_q, ONE persistent w13 + SwiGLU + w2 launch, and the
deterministic per-token pair reduce, on this rank's MXFP4 experts with FP32 K-partial output.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/moe_fp4_decode_persist.py
(_persist_kernel, persist_gemms, moe_decode_persist_run), kernels/moe_fp4.py (_pair_reduce_kernel) and
kernels/moe_fp4_mx.py (_w_tile, the epilogue). Engine knobs fixed at their shipped values: prefetch off
(CZIE_PERSIST_PREFETCH=0), resident programs per SM from the compiled kernel (CZIE_PERSIST_CPS=0), hs rows
padded to 128 bytes with plain loads (cg False), w2 item = 2 x the plan's BN (w2nb 2), no diagnostics mode, no
maxnreg, TMA weight tiles on captured launches at T <= 128 (CZIE_PERSIST_TMA=1; TMA_MAX_T 128 since czie main
217fcdc4, landing 447 / idea 658: host policy only, kernel body unchanged).

The kernel (G = SMs x resident programs per SM, each pulling tickets from an atomic counter):
  * tickets [0, n13): w13 items, pid = (tile * NB13 + nb) * SPLIT + s: g and u of one [BM, BN13] tile over the
    K range of split s, tl.dot_scaled e4m3 x e4m3 (the E2M1 weight widened in registers to E4M3 = v * 2^-6,
    scale byte + 6, exact). SPLIT > 1: FP32 partials to a workspace, one acq_rel int32 bump per CTA on the
    cell counter, the last of the SPLIT CTAs sums s = 0..SPLIT-1 in index order and runs the epilogue
    (g, u rounded to BF16, clamped SwiGLU, * route weight, BF16 round, 1x32 UE8M0 / E4M3 quant -> hq codes +
    hs exponent bytes), then bumps hready[tile] (release).
  * tickets [n13, n13 + n2): w2 items (tile-major), each acquire-spins until hready[tile] == NB13, then
    c[p, n] = sum_k hq[p, k] w2[e, n, k] (FP32 K-partial rows, expert-sorted pairs).
  Deadlock-free under any residency (a w2 item waits only on lower tickets held by running programs);
  self-resetting (the last program to exit zeroes the ticket, the exit counter and hready; the cell counters
  are reset by their completer). Control words live in the target's shared counter pool (ops/common/counters.py,
  tag "moe_persist").
  * _pair_reduce: y[t] = ((0 + c[p1]) + c[p2]) + ... over token t's local pairs in increasing sorted position
    (= increasing local expert id), FP32; no atomics.

Weights are read in TensorRT-LLM's storage (weights.RoutedExpertWeights): w1 / w3 are row ranges of
w3_w1_weight, and the UE8M0 scales are TensorRT-LLM's 128x4-swizzled bytes, read in place (SWZ; the raw
[E, rows, K/32] layout stays for the tests' bitwise raw == swizzled check: same products either way).

Numerics (engine class "reordered" vs the reference moe_experts; the engine checks fp4_decode_persist bitwise
equal to fp4_decode, and within rel_l2 1e-3 of the reference): every product is the reference's exact product
(qdq_fp8(x) x FP4 weight, power-of-two scales), FP32 accumulation in the tensor core, split-K summed in a fixed
order, no float atomics: bitwise reproducible across replays. With the experts' intermediate dim sharded
(moe_tp 2) y is a K-partial, so vs the reference (one BF16 rounding of each expert's output) the class is
"precision" (engine 'half' check: halves sum to the unsplit FP32-row output within rel_l2 1e-6, <= 2.5e-3 of
the reference). Against TensorRT-LLM's CUTLASS / FlashInfer chain: precision (same MXFP8 x MXFP4 products up to
the route weight's place: here it scales the SwiGLU output before the second quant, as the reference does).
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from ..common import counters as _cnt
from . import pdl as _pdl
from .helpers import _e2m1x2_to_e4m3, _swiglu_q_tile, sf_kstep, sf_off
from .route import (DECODE_MAX_PAIRS, N_ROUTED, RouteDecode, decode_plan, route_decode_q, route_shapes,
                    tile_fallback)
from .weights import RoutedExpertWeights

HDR = 32          # control words before hready: [0] ticket, [1] exit counter
_HDR = tl.constexpr(HDR)
HSS = 128         # hs row stride in bytes (rows padded to whole 128-byte lines: plain loads are safe)
W2NB = 2          # w2 item = W2NB x the plan's w2 BN (job 2418: BN2 128 beat 64 at every T; 256 spills)
# TMA weight tiles on captured launches at T <= TMA_MAX_T (idea 635); eager launches never (~25 us host per call to
# encode). czie landing 447 (idea 658, persist_tma_t128_447.md) raised it from 32 to 128: the captured T = 33..128
# bucket runs the same BM16 / BN64 / BK256 tiles (w2 BN128; SPLIT 2 at T <= 64, 1 at T = 128), bitwise the pointer
# path. czie checks: 360 replays x 40 torch.equal main's persist and fp4_decode at T = 64 / 128.
TMA_MAX_T = 128
T_LO = 8          # fast_ops.moe_experts_auto: persist from T * top_k > PAIRS_MAX_PERSIST (47)
T_HI = DECODE_MAX_PAIRS // 6


@triton.jit
def _widen(b, s, BN: tl.constexpr, BK: tl.constexpr):
    """[BN, BK/2] packed E2M1 bytes + [BN, BK/32] UE8M0 -> E4M3 [BN, BK] (k = 2*byte + nibble) and the scale
    bytes + 6 (E4M3 * 2^(s+6-127) = E2M1 * 2^(s-127) exactly)."""
    lo, hi = _e2m1x2_to_e4m3(b)
    w8 = tl.reshape(tl.join(lo, hi), [BN, BK]).to(tl.float8e4nv, bitcast=True)
    return w8, (s.to(tl.int32) + 6).to(tl.uint8)


@triton.jit
def _scales(s_ptr, s_base, k0, SWZ: tl.constexpr):
    """[BN, BK/32] scale bytes of a weight tile at K offset k0: s_base = sf_off(e, rows, kq) at k = 0, plus
    sf_kstep(k0) (raw: + k0/32, the engine's addressing; swizzled: TensorRT-LLM's 128x4 blocks read in place)."""
    return tl.load(s_ptr + s_base + sf_kstep(k0, SWZ))


@triton.jit
def _epi13(acc, acc2, pm, mmask, n, nb, h_ptr, hs_ptr, wsel_ptr, limit, N, HS, CLAMP: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr):
    """w13 epilogue: g = acc, u = acc2 rounded to BF16 -> hq codes [P, N] and exponent bytes (row stride HS)."""
    o_off = pm[:, None].to(tl.int64) * N + n[None, :]
    wt = tl.load(wsel_ptr + pm, mask=mmask, other=0.0).to(tl.float32)
    q8, ex = _swiglu_q_tile(acc.to(tl.bfloat16).to(tl.float32), acc2.to(tl.bfloat16).to(tl.float32),
                            wt, limit, CLAMP, BM, BN)
    tl.store(h_ptr + o_off, q8, mask=mmask[:, None])
    ns = nb * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(hs_ptr + pm[:, None].to(tl.int64) * HS + ns[None, :], ex, mask=mmask[:, None])


@triton.jit
def _persist_kernel(a_ptr, as_ptr, rows_ptr, t13_ptr, w_ptr, v_ptr, s13_ptr, h_ptr, hs_ptr, wsel_ptr, limit,
                    N13, K13, NB13, W13R, W_R0, V_R0, ws_ptr, PN, KPS,
                    t2_ptr, w2_ptr, s2_ptr, o_ptr, N2, K2, NB2,
                    ctl_ptr, MT, G, HS,
                    CLAMP: tl.constexpr, BM: tl.constexpr, BN13: tl.constexpr, BK13: tl.constexpr,
                    BN2: tl.constexpr, BK2: tl.constexpr, SPLIT: tl.constexpr, MTP: tl.constexpr,
                    ST13: tl.constexpr, ST2: tl.constexpr, SWZ: tl.constexpr = False,
                    USE_PDL: tl.constexpr = False, PDL_TRIGGER: tl.constexpr = False,
                    TMA: tl.constexpr = False):
    # w_ptr / v_ptr: w1 (gate) / w3 (up) storage, rows W_R0 / V_R0 + n of each expert's W13R stored rows (both
    # may be the same w3_w1 tensor); TMA: tensor descriptors over [E * W13R, K13/2] (same bytes, same tiles,
    # bitwise the pointer path). s13_ptr: their scales (rows as the weight rows), sf_off + sf_kstep addressing (SWZ:
    # TensorRT-LLM's 128x4-swizzled bytes in place, the served layout; raw [E, rows, K/32]: tests).
    # PDL: USE_PDL = edge E_PERSIST, the wait is the FIRST statement of every program, above the tile-table
    # read, the ticket atomic, every hready / cell-counter access and every load (R1, R2).
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    hr_ptr = ctl_ptr + _HDR
    cc_ptr = ctl_ptr + _HDR + MT                    # split-K cell counters [MT * NB13]
    # valid tiles: the device-built table is compact ((0, 0, 0) past the last tile)
    ti = tl.arange(0, MTP)
    tr0 = tl.load(t13_ptr + 3 * ti + 1, mask=ti < MT, other=0)
    tr1 = tl.load(t13_ptr + 3 * ti + 2, mask=ti < MT, other=0)
    nv = tl.sum((tr1 > tr0).to(tl.int32), axis=0)
    n13 = nv * NB13 * SPLIT
    total = n13 + nv * NB2
    KS13 = K13 // 32
    KS2 = K2 // 32
    tk = tl.atomic_add(ctl_ptr, 1, sem="relaxed", scope="gpu")
    while tk < total:
        nxt = tl.atomic_add(ctl_ptr, 1, sem="relaxed", scope="gpu")     # next ticket, fetched early
        if tk < n13:
            # ---- w13 item ----
            if SPLIT > 1:
                s_k = tk % SPLIT
                cell = tk // SPLIT
            else:
                s_k = 0
                cell = tk
            tile = cell // NB13
            nb = cell - tile * NB13
            e = tl.load(t13_ptr + 3 * tile).to(tl.int64)
            r0 = tl.load(t13_ptr + 3 * tile + 1)
            r1 = tl.load(t13_ptr + 3 * tile + 2)
            pm = r0 + tl.arange(0, BM)
            mmask = pm < r1
            arow = tl.load(rows_ptr + pm, mask=mmask, other=0).to(tl.int64)
            n = (nb * BN13 + tl.arange(0, BN13)).to(tl.int64)
            KH = K13 // 2
            kk = tl.arange(0, BK13)
            kh = tl.arange(0, BK13 // 2)
            kq = tl.arange(0, BK13 // 32)
            a_ptrs = a_ptr + arow[:, None] * K13 + kk[None, :]
            as_ptrs = as_ptr + arow[:, None] * KS13 + kq[None, :]
            wsr = W_R0 + n
            vsr = V_R0 + n
            if TMA:
                wrow = (e * W13R + W_R0 + nb * BN13).to(tl.int32)
                vrow = (e * W13R + V_R0 + nb * BN13).to(tl.int32)
            else:
                w_off = (e * W13R + wsr[:, None]) * KH + kh[None, :]
                v_off = (e * W13R + vsr[:, None]) * KH + kh[None, :]
            ws_base = sf_off(e, wsr[:, None], kq[None, :], W13R, KS13, SWZ)
            vs_base = sf_off(e, vsr[:, None], kq[None, :], W13R, KS13, SWZ)
            acc = tl.zeros([BM, BN13], dtype=tl.float32)
            acc2 = tl.zeros([BM, BN13], dtype=tl.float32)
            if SPLIT > 1:
                k_lo = s_k * KPS
                k_hi = tl.minimum(k_lo + KPS, K13)
            else:
                k_lo = 0
                k_hi = K13
            for k0 in tl.range(k_lo, k_hi, BK13, num_stages=ST13):
                a = tl.load(a_ptrs + k0)
                sa = tl.load(as_ptrs + k0 // 32)
                sw = _scales(s13_ptr, ws_base, k0, SWZ)
                if TMA:
                    wb = w_ptr.load([wrow, k0 // 2])
                else:
                    wb = tl.load(w_ptr + w_off + k0 // 2)
                w8, sw8 = _widen(wb, sw, BN13, BK13)
                acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w8), sw8, "e4m3", acc=acc)
                sv = _scales(s13_ptr, vs_base, k0, SWZ)
                if TMA:
                    vb = v_ptr.load([vrow, k0 // 2])
                else:
                    vb = tl.load(v_ptr + v_off + k0 // 2)
                v8, sv8 = _widen(vb, sv, BN13, BK13)
                acc2 = tl.dot_scaled(a, sa, "e4m3", tl.trans(v8), sv8, "e4m3", acc=acc2)
            if SPLIT > 1:
                p_off = pm[:, None].to(tl.int64) * N13 + n[None, :]
                pmask = mmask[:, None]
                tl.store(ws_ptr + s_k * PN + p_off, acc, mask=pmask)
                tl.store(ws_ptr + (SPLIT + s_k) * PN + p_off, acc2, mask=pmask)
                tl.debug_barrier()
                old = tl.atomic_add(cc_ptr + cell, 1, sem="acq_rel", scope="gpu")
                if old == SPLIT - 1:
                    r = tl.load(ws_ptr + p_off, mask=pmask, other=0.0, cache_modifier=".cg")
                    for i in tl.static_range(1, SPLIT):
                        r += tl.load(ws_ptr + i * PN + p_off, mask=pmask, other=0.0, cache_modifier=".cg")
                    r2 = tl.load(ws_ptr + SPLIT * PN + p_off, mask=pmask, other=0.0, cache_modifier=".cg")
                    for i in tl.static_range(1, SPLIT):
                        r2 += tl.load(ws_ptr + (SPLIT + i) * PN + p_off, mask=pmask, other=0.0,
                                      cache_modifier=".cg")
                    _epi13(r, r2, pm, mmask, n, nb, h_ptr, hs_ptr, wsel_ptr, limit, N13, HS, CLAMP, BM, BN13)
                    tl.store(cc_ptr + cell, 0)
                    tl.debug_barrier()
                    tl.atomic_add(hr_ptr + tile, 1, sem="release", scope="gpu")
            else:
                _epi13(acc, acc2, pm, mmask, n, nb, h_ptr, hs_ptr, wsel_ptr, limit, N13, HS, CLAMP, BM, BN13)
                tl.debug_barrier()
                tl.atomic_add(hr_ptr + tile, 1, sem="release", scope="gpu")
        else:
            # ---- w2 item (A = hq rows p: contiguous sorted pairs) ----
            j = tk - n13
            tile2 = j // NB2
            nb2 = j - tile2 * NB2
            e2 = tl.load(t2_ptr + 3 * tile2).to(tl.int64)
            q0 = tl.load(t2_ptr + 3 * tile2 + 1)
            q1 = tl.load(t2_ptr + 3 * tile2 + 2)
            pm2 = q0 + tl.arange(0, BM)
            mmask2 = pm2 < q1
            arow2 = tl.where(mmask2, pm2, q0).to(tl.int64)
            n2 = (nb2 * BN2 + tl.arange(0, BN2)).to(tl.int64)
            KH2 = K2 // 2
            kk2 = tl.arange(0, BK2)
            kh2 = tl.arange(0, BK2 // 2)
            kq2 = tl.arange(0, BK2 // 32)
            if TMA:
                w2row = (e2 * N2 + nb2 * BN2).to(tl.int32)
            else:
                w2_off = (e2 * N2 + n2[:, None]) * KH2 + kh2[None, :]
            s2_base = sf_off(e2, n2[:, None], kq2[None, :], N2, KS2, SWZ)
            ready = tl.atomic_add(hr_ptr + tile2, 0, sem="acquire", scope="gpu")
            while ready < NB13:
                ready = tl.atomic_add(hr_ptr + tile2, 0, sem="acquire", scope="gpu")
            a2_ptrs = h_ptr + arow2[:, None] * K2 + kk2[None, :]
            as2_ptrs = hs_ptr + arow2[:, None] * HS + kq2[None, :]
            acc3 = tl.zeros([BM, BN2], dtype=tl.float32)
            for kz in tl.range(0, K2, BK2, num_stages=ST2):   # (w2-only names: one type per name across branches)
                # hq rows (K2 bytes = whole 128-byte lines) and hs rows (padded to HS = 128 bytes) never share a
                # line with another tile's rows: no stale L1 line can be read
                a2v = tl.load(a2_ptrs + kz)
                sa2v = tl.load(as2_ptrs + kz // 32)
                s2v = _scales(s2_ptr, s2_base, kz, SWZ)
                if TMA:
                    wb2 = w2_ptr.load([w2row, kz // 2])
                else:
                    wb2 = tl.load(w2_ptr + w2_off + kz // 2)
                w82, sw82 = _widen(wb2, s2v, BN2, BK2)
                acc3 = tl.dot_scaled(a2v, sa2v, "e4m3", tl.trans(w82), sw82, "e4m3", acc=acc3)
            o_off = pm2[:, None].to(tl.int64) * N2 + n2[None, :]
            tl.store(o_ptr + o_off, acc3.to(o_ptr.dtype.element_ty), mask=mmask2[:, None])
        tk = nxt
    if PDL_TRIGGER:
        # edge E_REDUCE: after this program's last item, never inside an acquire-spin
        tl.extra.cuda.gdc_launch_dependents()
    # ---- exit: the last program resets the control words ----
    tl.debug_barrier()
    old_x = tl.atomic_add(ctl_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if old_x == G - 1:
        tl.store(hr_ptr + ti, tl.zeros([MTP], dtype=tl.int32), mask=ti < MT)
        tl.store(ctl_ptr, 0)
        tl.store(ctl_ptr + 1, 0)


@triton.jit
def _pair_reduce_kernel(pos_ptr, c_ptr, y_ptr, add_ptr, D, KTOP: tl.constexpr, KP: tl.constexpr,
                        BD: tl.constexpr, ADD: tl.constexpr = False, USE_PDL: tl.constexpr = False):
    """y[t, d] = ((0 + c[p1, d]) + c[p2, d]) + ... in FP32 over token t's local pair rows in increasing
    position (= increasing local expert id); no atomics. ADD: + add[t, d] (FP32) once at the end, the same
    rounding as the engine's later ``y += part``. Stored in y's dtype (BF16: one RNE of the FP32 value).
    USE_PDL: edge E_REDUCE, the entry wait first in every program (R1, R2)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    dm = d < D
    kk = tl.arange(0, KP)
    pos = tl.load(pos_ptr + t * KTOP + kk, mask=kk < KTOP, other=-1)
    BIG: tl.constexpr = 1 << 30
    pv = tl.where(pos >= 0, pos, BIG)
    acc = tl.zeros([BD], dtype=tl.float32)
    for _ in tl.static_range(KTOP):
        p = tl.min(pv, axis=0)
        pv = tl.where(pv == p, BIG, pv)
        # an absent slot loads +0.0: acc starts at +0.0 and can never be -0.0, so adding +0.0 is the identity
        c = tl.load(c_ptr + p.to(tl.int64) * D + d, mask=dm & (p < BIG), other=0.0)
        acc += c.to(tl.float32)
    if ADD:
        acc = acc + tl.load(add_ptr + t * D + d, mask=dm, other=0.0)
    tl.store(y_ptr + t * D + d, acc.to(y_ptr.dtype.element_ty), mask=dm)


def pair_reduce(pos: torch.Tensor, c: torch.Tensor, t: int, ktop: int, y: torch.Tensor,
                add: Optional[torch.Tensor] = None, pdl: Optional[dict] = None) -> torch.Tensor:
    d = c.shape[1]
    bd = 1024
    _pair_reduce_kernel[(t, triton.cdiv(d, bd))](pos, c, y, add if add is not None else y, d, KTOP=ktop,
                                                 KP=triton.next_power_of_2(ktop), BD=bd, ADD=add is not None,
                                                 num_warps=4, **(pdl or {}))
    return y


# ---- host side ---------------------------------------------------------------------------------------------

_CPS: dict = {}           # (device, constexpr key) -> resident programs per SM of the compiled kernel
_SM: dict = {}


def _occupancy(ck, dev, num_warps) -> int:
    p = torch.cuda.get_device_properties(dev)
    regs = max(int(getattr(ck, "n_regs", 0) or 0), 1)
    meta = getattr(ck, "metadata", None)
    smem = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
    rpw = triton.cdiv(regs * 32, 256) * 256
    by_regs = int(getattr(p, "regs_per_multiprocessor", 65536)) // (rpw * num_warps)
    sm_smem = int(getattr(p, "shared_memory_per_multiprocessor", 102400))
    by_smem = sm_smem // (smem + 1024) if smem > 0 else 32
    by_thr = int(getattr(p, "max_threads_per_multi_processor", 1536)) // (32 * num_warps)
    return max(1, min(by_regs, by_smem, by_thr, 32))


def control_words(mt: int, nb13: int) -> int:
    return HDR + mt + mt * nb13


def _tiles(w: RoutedExpertWeights, cfg13: dict, cfg2: dict):
    """(c13, c2, BN13, BK13, BN2, BK2) of the persistent launch, or None when the shapes do not tile (the engine's
    persist_gemms conditions; DeepSeek-V4.1's I = 1152 / H = 5120 always tile: BN13 64, BK13 256, BN2 128, BK2
    128)."""
    n13, k13 = w.n_inter, w.hidden
    n2, k2 = w.hidden, w.n_inter
    c13 = tile_fallback(cfg13, n13, k13)
    c2 = tile_fallback(cfg2, n2, k2)
    bn13, bk13, bn2, bk2 = c13["BN"], c13["BK"], c2["BN"] * W2NB, c2["BK"]
    if (c13["num_warps"] != c2["num_warps"] or n13 % bn13 or k13 % bk13
            or n2 % bn2 or k2 % bk2 or k2 % 128 or n13 // 32 > HSS):
        return None
    return c13, c2, bn13, bk13, bn2, bk2


def persist_gemms(rd: RouteDecode, w: RoutedExpertWeights, bm: int, cfg13: dict, cfg2: dict, t: int,
                  pdl: Optional[dict] = None, tma: Optional[bool] = None,
                  capturing: Optional[bool] = None) -> Optional[torch.Tensor]:
    """w13 (+ SwiGLU qdq epilogue) and w2 in one persistent launch -> c [P, D] FP32 K-partial rows (sorted
    pairs), or None when the tiles do not fit it or no counter region is available (the caller falls back).
    tma None: the served policy (captured launches at T <= TMA_MAX_T, when Triton has host descriptors)."""
    dev = rd.xq.device
    n13, k13 = w.n_inter, w.hidden
    n2, k2 = w.hidden, w.n_inter
    tiles = _tiles(w, cfg13, cfg2)
    if tiles is None or rd.xq.shape[1] != k13 or rd.mt13 != rd.mt2:
        return None
    c13, c2, bn13, bk13, bn2, bk2 = tiles
    nb13, nb2 = n13 // bn13, n2 // bn2
    split, kps = c13.get("SPLIT", 1), k13
    if split > 1:
        nk = k13 // bk13
        kps = triton.cdiv(nk, min(split, nk)) * bk13
        split = triton.cdiv(k13, kps)
    mt = rd.mt13
    ctl = _cnt.counters(dev, control_words(mt, nb13), "moe_persist")
    if ctl is None:
        return None
    p = rd.rows.shape[0]
    hq = torch.empty(p, n13, dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty(p, HSS, dtype=torch.uint8, device=dev)
    ws = torch.empty((2 * split, p, n13), dtype=torch.float32, device=dev) if split > 1 else hq
    c = torch.empty(p, n2, dtype=torch.float32, device=dev)
    nw = c13["num_warps"]
    st13, st2 = c13["num_stages"], c2["num_stages"]
    if tma is None:
        tma = t <= TMA_MAX_T and _pdl.is_capturing(capturing)
    wa = va = w2a = None
    if tma:
        wa = w.tma_desc("w13", bn13, bk13)
        w2a = w.tma_desc("w2", bn2, bk2)
        tma = wa is not None and w2a is not None
        va = wa
    if not tma:
        wa = va = w.w13
        w2a = w.w2
    key = (dev.index, bm, bn13, bk13, bn2, bk2, split, nw, st13, st2, w.limit > 0, w.sf_swizzled, bool(tma))
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    if di not in _SM:
        _SM[di] = torch.cuda.get_device_properties(di).multi_processor_count
    g = _SM[di] * _CPS.get(key, 2)
    ck = _persist_kernel[(g,)](
        rd.xq, rd.xs, rd.rows, rd.tiles13, wa, va, w.s13, hq, hs, rd.wsel, float(w.limit),
        n13, k13, nb13, w.w13_rows, w.w1_row0, w.w3_row0, ws, p * n13, kps,
        rd.tiles2, w2a, w.s2, c, n2, k2, nb2,
        ctl, mt, g, HSS,
        CLAMP=w.limit > 0, BM=bm, BN13=bn13, BK13=bk13, BN2=bn2, BK2=bk2, SPLIT=split,
        MTP=max(triton.next_power_of_2(mt), 16), ST13=st13, ST2=st2, SWZ=w.sf_swizzled, TMA=bool(tma),
        num_warps=nw, num_stages=c13["num_stages"], **(pdl or {}))
    if key not in _CPS and not torch.cuda.is_current_stream_capturing() and ck is not None:
        _CPS[key] = _occupancy(ck, dev, nw)
    return c


def supported(x: torch.Tensor, indices: torch.Tensor, w: RoutedExpertWeights) -> bool:
    """Host-side gate of routed_decode_persist (no sync)."""
    if (not x.is_cuda or x.dim() != 2 or x.dtype != torch.bfloat16 or indices.dim() != 2
            or x.shape[0] != indices.shape[0] or x.shape[1] != w.hidden):
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 12:
        return False
    t, ktop = indices.shape
    return 0 < t * ktop <= DECODE_MAX_PAIRS and decode_plan(t, ktop) is not None


class PersistRows(NamedTuple):
    """The persistent launch's per-pair FP32 K-partial rows before the pair reduce (engine idea 695's deferral)."""
    c: torch.Tensor       # [T * top_k, D] FP32, expert-sorted local pairs (rows >= n_pairs unwritten)
    pos: torch.Tensor     # [T * top_k] int32, sorted position of flat pair f, -1 when not local
    t: int
    ktop: int


def ready(x: torch.Tensor, ktop: int, w: RoutedExpertWeights, n_routed: int = N_ROUTED) -> bool:
    """Host-side: routed_decode_persist(x, indices [T, ktop], ...) will run (shape / arch / plan / tiles and this
    stream's counter region, which this call creates when the pool exists). No launch, no sync."""
    if x.dim() != 2 or ktop <= 0:
        return False
    t = x.shape[0]
    if not supported(x, torch.empty((t, ktop), device="meta"), w):
        return False
    bm13, cfg13, bm2, cfg2 = decode_plan(t, ktop, n_routed)
    tiles = _tiles(w, cfg13, cfg2) if bm13 == bm2 else None
    if tiles is None:
        return False
    _, mt13, _ = route_shapes(t, ktop, w.num_local, bm13, bm2)
    return _cnt.counters(x.device, control_words(mt13, w.n_inter // tiles[2]), "moe_persist") is not None


def _persist_rows(x, indices, weights, w, enable_pdl, routing, pad, n_routed, tma, capturing, reduce_edge):
    """(PersistRows, edge mask) or None; launches nothing when it returns None (except a given routing's own)."""
    if indices.dim() != 2 or indices.shape[0] != x.shape[0] or not ready(x, indices.shape[1], w, n_routed):
        return None
    t, ktop = indices.shape
    bm13, cfg13, bm2, cfg2 = decode_plan(t, ktop, n_routed)
    _, mt13, mt2 = route_shapes(t, ktop, w.num_local, bm13, bm2)
    pe = _pdl.edges(t, enable_pdl, capturing)
    if not reduce_edge:
        pe &= ~_pdl.E_REDUCE
    if routing is None:
        rkw = dict(_pdl.wait_kw(pe, _pdl.E_ROUTE))
        if _pdl.trig(pe, _pdl.E_PERSIST):
            rkw["PDL_TRIGGER"] = True
        routing = route_decode_q(indices, weights, w.e0, w.num_local, bm13, bm2, x, pdl=rkw, pad=pad)
    else:
        assert routing.rows.numel() == t * ktop and routing.mt13 == mt13 and routing.mt2 == mt2
        assert tuple(routing.xq.shape) == tuple(x.shape)
    pkw = dict(_pdl.wait_kw(pe, _pdl.E_PERSIST))
    if _pdl.trig(pe, _pdl.E_REDUCE):
        pkw["PDL_TRIGGER"] = True
    c = persist_gemms(routing, w, bm13, cfg13, cfg2, t, pdl=pkw, tma=tma, capturing=capturing)
    if c is None:       # (tiles and the counter region were checked above, on this stream)
        raise RuntimeError("persistent MoE launch refused after its gate passed")
    return PersistRows(c, routing.pos, t, ktop), pe


def routed_decode_persist(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
                          w: RoutedExpertWeights, *, enable_pdl: bool = True,
                          routing: Optional[RouteDecode] = None, pad=None, add: Optional[torch.Tensor] = None,
                          out_dtype: torch.dtype = torch.float32, n_routed: int = N_ROUTED,
                          tma: Optional[bool] = None, capturing: Optional[bool] = None) -> Optional[torch.Tensor]:
    """This rank's routed-expert partial y [T, D] (out_dtype; FP32 = the engine's) for decode T, or None when
    the call does not apply (shape / arch / dtype / T * top_k > 2048 / no counter region yet while capturing):
    the caller then runs its existing path. Launches nothing when it returns None, except when ``routing`` was
    passed (its launch already happened).

    x [T, D] BF16 (the MoE input, = the router input); indices [T, top_k] global expert ids (any int dtype);
    weights [T, top_k] FP32 route weights (already * routed_scaling_factor). routing: router.gate_route's
    RouteDecode for exactly (x, indices, weights, w.e0, w.num_local) (skips route_decode_q). pad: (row_tag [T],
    pad_tag) rows routed nowhere. add: FP32 [T, D] added once into y in the pair reduce (the shared-expert
    partial; it must be ready on this stream). enable_pdl: TensorRT-LLM's PDL switch. tma: force the TMA weight
    path on / off (None: served policy). capturing: treat the call as captured (warm-up / tests; None: query)."""
    r = _persist_rows(x, indices, weights, w, enable_pdl, routing, pad, n_routed, tma, capturing,
                      reduce_edge=add is None)     # an add joined by an event: no programmatic edge into the reduce
    if r is None:
        return None
    rows, pe = r
    y = torch.empty(rows.t, x.shape[1], dtype=out_dtype, device=x.device)
    return pair_reduce(rows.pos, rows.c, rows.t, rows.ktop, y, add=add, pdl=_pdl.wait_kw(pe, _pdl.E_REDUCE))


def routed_decode_persist_rows(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
                               w: RoutedExpertWeights, *, enable_pdl: bool = True,
                               routing: Optional[RouteDecode] = None, pad=None, n_routed: int = N_ROUTED,
                               tma: Optional[bool] = None,
                               capturing: Optional[bool] = None) -> Optional[PersistRows]:
    """routed_decode_persist without its pair reduce (engine idea 695, moe_pr_fold): -> PersistRows(c, pos, t,
    ktop) for a combine that folds the reduce into its copy-in (ops/comm/ipc.ipc_moe_pair_combine(c, pos, ktop, t,
    pre=shared FP32 partial): bitwise ipc_combine(pair_reduce(c, pos) + pre, "moe")). When that combine returns
    None, finish with reduce_rows(rows, ...). No PDL edge into whatever follows (engine: E_REDUCE off when
    deferred). Engine served band: T = 8 only (pr_fold_s0.md: the fold lost to the PDL-overlapped reduce above)."""
    r = _persist_rows(x, indices, weights, w, enable_pdl, routing, pad, n_routed, tma, capturing,
                      reduce_edge=False)
    return None if r is None else r[0]


def reduce_rows(rows: PersistRows, *, add: Optional[torch.Tensor] = None,
                out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """pair_reduce of a PersistRows (the deferred reduce's fallback; bitwise routed_decode_persist's y)."""
    y = torch.empty(rows.t, rows.c.shape[1], dtype=out_dtype, device=rows.c.device)
    return pair_reduce(rows.pos, rows.c, rows.t, rows.ktop, y, add=add)
