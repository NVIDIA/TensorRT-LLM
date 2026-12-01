# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch decode routing + activation quant (route_decode_q) and the decode tile plan.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/moe_fp4_decode.py (route_decode_q,
routeq_qb, decode_plan) and kernels/moe_fp4_mx.py (the 'small' MX_CFG bucket, tile_fallback). Same kernel
body, same stores.

route_decode_q(indices, weights, e0, n_local, bm13, bm2, x) -> RouteDecode:
  * programs [0, NBT): the w13 / w2 tile tables, (expert, row start, row end) per BM-row tile in local-expert
    order, (0, 0, 0) past the last tile;
  * program NBT: n_pairs and the stable sort of the local pairs by local expert (tl.sort of the unique key
    key * PB + flat index): rows[j] (token of sorted pair j), wsel[j] (its route weight, FP32), pos[f]
    (sorted position of flat pair f, -1 when not local);
  * programs > NBT: x [T, D] BF16 -> E4M3 codes xq [T, D] + UE8M0 bytes xs [T, D/32] (1x32 blocks, amax floor
    1e-4, scale = pow2-ceil exponent of amax * fp32(1/448), div_rn, clamp +-448, E4M3 RNE).
A pair is local when ``e0 <= indices[t, k] < e0 + n_local`` (TensorRT-LLM: e0 = slot_start of this rank's
expert slice); pairs of other ranks' experts get no row. pad = (row_tag [T] int32, pad_tag): every pair of a
row whose tag equals pad_tag is non-local too (CUDA-graph padding rows; their y rows come out 0).
Numerics: integer routing (exact); the quant is the engine's quant_act bitwise.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from .helpers import _INV_FP8_MAX, _pow2_ceil_exp

# route_decode_q sorts every pair in one block of up to 2048 lanes (engine DECODE_MAX_PAIRS; T_HI = 341).
DECODE_MAX_PAIRS = 2048
# Total routed experts of the model: the host-side bucket is T * top_k / N_ROUTED (no device read).
N_ROUTED = 384

# The engine's decode-size grouped tiles (moe_fp4_mx.MX_CFG["small"], used below 20 rows per routed expert,
# i.e. T < 1280): BM16, BN64 / BK256 / 4 warps / 3 stages for w13 and w2 (jobs 787 / 820: no decode tile faster
# end to end). Every T this package serves (<= 341) is in this bucket.
SMALL_BM = 16
SMALL_CFG = dict(BN=64, BK=256, num_warps=4, num_stages=3)
SMALL_MAX_ROWS_PER_EXPERT = 20

# w13 split-K (engine ideas 226 / 377): S = 3 at T * top_k <= 191, S = 2 at <= 384, else 1.
SPLIT13_MAX_PAIRS = 384
SPLIT13 = 2
SPLIT13_SMALL_MAX_PAIRS = 191
SPLIT13_SMALL = 3


def tile_fallback(cfg: dict, n: int, k: int) -> dict:
    """cfg when its BN divides N and BK divides K, else (sharded widths: N or K = 1152 / 576) the engine's
    generic halving: BK halves (256 -> 128 -> 64) until it divides K, BN halves until it divides N. (The
    engine's FALLBACK_TILES table holds only a 'mid' entry, never asked in the decode bucket.)"""
    bn, bk = cfg["BN"], cfg["BK"]
    if n % bn == 0 and k % bk == 0:
        return cfg
    while k % bk and bk > 64:
        bk //= 2
    while n % bn and bn > 32:
        bn //= 2
    return dict(cfg, BN=bn, BK=bk)


def decode_plan(t: int, ktop: int = 6, n_routed: int = N_ROUTED):
    """(bm13, cfg13, bm2, cfg2) of the engine's decode path for T tokens, or None outside the 'small'
    bucket; w13 split-K S = 3 / 2 by T * top_k."""
    if t * ktop / n_routed >= SMALL_MAX_ROWS_PER_EXPERT:
        return None
    c13 = dict(SMALL_CFG)
    c2 = dict(SMALL_CFG)
    if SPLIT13_SMALL > 1 and t * ktop <= SPLIT13_SMALL_MAX_PAIRS:
        c13["SPLIT"] = SPLIT13_SMALL
    elif SPLIT13 > 1 and t * ktop <= SPLIT13_MAX_PAIRS:
        c13["SPLIT"] = SPLIT13
    return SMALL_BM, c13, SMALL_BM, c2


def routeq_qb(t: int) -> int:
    """1x32 blocks per quant program: 32 at T <= 64, else 128 (engine stage 0, job 2311)."""
    return 32 if t <= 64 else 128


class RouteDecode(NamedTuple):
    rows: torch.Tensor      # [P] int32, token of sorted pair j (j < n_pairs)
    wsel: torch.Tensor      # [P] FP32, its route weight
    pos: torch.Tensor       # [P] int32, sorted position of flat pair f, -1 when not local
    tiles13: torch.Tensor   # [3 * mt13] int32 (expert, r0, r1)
    mt13: int
    tiles2: torch.Tensor    # [3 * mt2] int32
    mt2: int
    n_pairs: torch.Tensor   # [1] int32
    xq: torch.Tensor        # [T, D] E4M3
    xs: torch.Tensor        # [T, D/32] uint8 UE8M0


@triton.jit
def _route_decode_q_kernel(idx_ptr, w_ptr, tiles_ptr, np_ptr, rows_ptr, wsel_ptr, pos_ptr,
                           P, e0, NL, MAXT13, MAXT2, NB13, NBT,
                           x_ptr, q_ptr, s_ptr, K, KB, n_entries, slot_ptr, pad_slot,
                           KTOP: tl.constexpr, BM13: tl.constexpr, BM2: tl.constexpr, NLP: tl.constexpr,
                           PB: tl.constexpr, TB: tl.constexpr, QB: tl.constexpr,
                           USE_PDL: tl.constexpr = False, PDL_TRIGGER: tl.constexpr = False,
                           PAD: tl.constexpr = False):
    # PDL (pdl.py): USE_PDL = edge E_ROUTE, the entry wait first in every program (R1, R2); PDL_TRIGGER =
    # edge E_PERSIST, early trigger right after it (the grid is < SMs: all resident before it fires).
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    if pid > NBT:
        # (q-prefixed names: Triton needs a name bound in both branches to keep one type)
        qi = (pid - NBT - 1).to(tl.int64) * QB + tl.arange(0, QB)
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
        j = tl.arange(0, NLP)
        pp = tl.arange(0, PB)
        m = pp < P
        loc = (tl.load(idx_ptr + pp, mask=m, other=0) - e0).to(tl.int32)
        if PAD:
            # a pair whose token row carries the pad tag is non-local on every rank (key NL)
            rsl = tl.load(slot_ptr + pp // KTOP, mask=m, other=0)
            key = tl.where(m & (loc >= 0) & (loc < NL) & (rsl != pad_slot), loc, NL)
        else:
            key = tl.where(m & (loc >= 0) & (loc < NL), loc, NL)
        cnt = tl.histogram(key, NLP)
        cnt = tl.where(j < NL, cnt, 0)
        start = tl.cumsum(cnt, axis=0) - cnt
        if pid < NBT:
            is13 = pid < NB13
            bmt = tl.where(is13, BM13, BM2)
            blk = tl.where(is13, pid, pid - NB13)
            maxt = tl.where(is13, MAXT13, MAXT2)
            base = tl.where(is13, 0, 3 * MAXT13)
            nt = (cnt + bmt - 1) // bmt
            tincl = tl.cumsum(nt, axis=0)
            texcl = tincl - nt
            total = tl.sum(nt, axis=0)
            i = blk * TB + tl.arange(0, TB)
            e = tl.sum((tincl[None, :] <= i[:, None]).to(tl.int32), axis=1)          # expert of tile i
            sel = j[None, :] == e[:, None]
            ts = tl.sum(tl.where(sel, texcl[None, :], 0), axis=1)
            st = tl.sum(tl.where(sel, start[None, :], 0), axis=1)
            ce = tl.sum(tl.where(sel, cnt[None, :], 0), axis=1)
            r0 = st + (i - ts) * bmt
            r1 = tl.minimum(r0 + bmt, st + ce)
            ok = i < total
            mt = i < maxt
            tl.store(tiles_ptr + base + 3 * i, tl.where(ok, e, 0), mask=mt)
            tl.store(tiles_ptr + base + 3 * i + 1, tl.where(ok, r0, 0), mask=mt)
            tl.store(tiles_ptr + base + 3 * i + 2, tl.where(ok, r1, 0), mask=mt)
        else:
            tl.store(np_ptr, tl.sum(cnt, axis=0))
            s = tl.sort(key * PB + pp)                  # unique values: = the stable sort by key
            f = s % PB                                  # flat pair at sorted position pp
            local = (s // PB) < NL
            tl.store(pos_ptr + f, tl.where(local, pp, -1), mask=f < P)
            tl.store(rows_ptr + pp, (f // KTOP).to(tl.int32), mask=local)
            tl.store(wsel_ptr + pp, tl.load(w_ptr + f, mask=local, other=0.0).to(tl.float32), mask=local)


def route_shapes(t: int, ktop: int, n_local: int, bm13: int, bm2: int):
    """(P, mt13, mt2): pair count and the two tile-table lengths (host ints from shapes only)."""
    p = t * ktop
    return p, triton.cdiv(p, bm13) + n_local, triton.cdiv(p, bm2) + n_local


def route_decode_q(indices: torch.Tensor, weights: torch.Tensor, e0: int, n_local: int, bm13: int, bm2: int,
                   x: torch.Tensor, qb: Optional[int] = None, pdl: Optional[dict] = None,
                   pad=None) -> RouteDecode:
    """The routing of indices / weights [T, top_k] onto local experts [e0, e0 + n_local) and quant_act(x) in ONE
    launch. Grid = route programs + cdiv(T * D/32, QB) quant programs: shapes from T only (graph-safe).
    pdl: extra launch kwargs (pdl.py; default none). pad: (row_tag [T] contiguous int, pad_tag) or None."""
    t, ktop = indices.shape
    dev = indices.device
    x = x.contiguous()
    m, k = x.shape
    kb = k // 32
    qb = qb or routeq_qb(t)
    p, mt13, mt2 = route_shapes(t, ktop, n_local, bm13, bm2)
    tiles = torch.empty(3 * (mt13 + mt2), dtype=torch.int32, device=dev)
    n_pairs = torch.empty(1, dtype=torch.int32, device=dev)
    pos = torch.empty(p, dtype=torch.int32, device=dev)
    rows = torch.empty(p, dtype=torch.int32, device=dev)
    wsel = torch.empty(p, dtype=torch.float32, device=dev)
    xq = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty(m, kb, dtype=torch.uint8, device=dev)
    tb = 64
    nb13 = triton.cdiv(mt13, tb)
    nbt = nb13 + triton.cdiv(mt2, tb)
    n = m * kb
    idx_flat = indices.reshape(-1).contiguous()
    if pad is not None:
        slot_t, pad_slot = pad
        assert slot_t.shape[0] == t and slot_t.is_contiguous(), "one tag per token row"
        pkw = dict(PAD=True)
    else:
        slot_t, pad_slot, pkw = idx_flat, 0, {}
    _route_decode_q_kernel[(nbt + 1 + triton.cdiv(n, qb),)](
        idx_flat, weights.reshape(-1).contiguous(), tiles, n_pairs, rows, wsel, pos, p, e0,
        n_local, mt13, mt2, nb13, nbt, x, xq, xs, k, kb, n, slot_t, int(pad_slot),
        KTOP=ktop, BM13=bm13, BM2=bm2, NLP=triton.next_power_of_2(n_local + 1),
        PB=max(triton.next_power_of_2(p), 128), TB=tb, QB=qb, num_warps=4, **(pdl or {}), **pkw)
    return RouteDecode(rows, wsel, pos, tiles[:3 * mt13], mt13, tiles[3 * mt13:], mt2, n_pairs, xq, xs)
