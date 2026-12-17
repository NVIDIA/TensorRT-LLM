# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""V pass of the sm_120 FP8-PV kernel: E4M3 V with smoothing over the 128 keys of a tile.

* Every key tile of a (batch, head) loses its mean over its keys below SK (rounded to BF16) before the E4M3 cast,
  so the cast spends its range on the variation inside a tile: v8 = E4M3((V - vbar) / v8_scale) and
  v_mean = vbar / v8_scale, with v8_scale the power of two at or above max|V - vbar| / 448 of the call.
* v_mean holds one row per 16 keys, a tile's mean in all 8 of its rows: the rows that the means MMA of the
  attention weights by the 16-key block sums of P.
* The pass shares the basis launch (prep/basis.py): its spare CTAs scan V for max|V - vbar| (the tensor scale
  needs it before any byte is cast) and, when the launch has room for it, run the pass on the tiles a counter
  hands out (_vpass); v_kernel is the pass as its own launch otherwise.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from ...common.expmath import RN, bf16x2, e4m3x4, f2u, pow2_ceil_448, u2f, warp_max
from ...common.mem import gptr, load_invariant, sptr, store_vector
from ...constants import V_MEAN_HEADROOM
from ..prep.basis import (
    EIG_THREADS,
    basis_cta,
    bf16_f32,
    group16,
    key_count,
    kv_rows,
    row_addr,
    scan_max,
    scan_max_word,
    store_slot,
    tok_addr,
    v_partition,
    v_rows,
    vpass_tiles,
    vscan_tiles,
)
from ..ptx.fp8pv import st_global_cs_b32_pred, st_global_cs_b32_v2_pred
from ..ptx.shared import ld_global_nc_b32_hint_pred
from ..valid_len import valid_len
from .scan import bf16_nonfinite, e4m3_nan, flag_tile

V_THREADS = 128


def sum8(xs, n):
    """Return xs and the count n summed over the 8 lanes 8 j .. 8 j + 7 (butterfly 1, 2, 4)."""
    nf = Float32(n)
    for m in (1, 2, 4):
        xs = [x + cute.arch.shuffle_sync_bfly(x, offset=m) for x in xs]
        nf = nf + cute.arch.shuffle_sync_bfly(nf, offset=m)
    return xs, nf


def tile_mean(sums, cnt):
    """Return vbar of the thread's channels over its tile, BF16 values as f32: the tile sums over the key count."""
    sums, nf = sum8(sums, cnt)
    fc = cute.arch.fmax(nf, Float32(1.0))
    mbw = [
        bf16x2(
            cute.math.div(sums[2 * e], fc, rounding=RN),
            cute.math.div(sums[2 * e + 1], fc, rounding=RN),
        )
        for e in range(len(sums) // 2)
    ]
    return [bf16_f32(w, j) for w in mbw for j in range(2)]


def _tile_fold(sums, vmx, vmn, cnt, mx):
    """Return mx updated with max|v - vbar| of the thread's 8 channels; only sums and counts cross the tile's lanes."""
    sums, nf = sum8(sums, cnt)
    fc = cute.arch.fmax(nf, Float32(1.0))
    any_ = Int32(cnt > 0)
    for c in range(8):
        mb = u2f(bf16x2(cute.math.div(sums[c], fc, rounding=RN), Float32(0.0)) << Uint32(16))
        # the deviation, or |mean| times the headroom that keeps the scaled mean finite
        d = cute.arch.fmax(
            cute.arch.fmax(vmx[c] - mb, mb - vmn[c]),
            cute.arch.fmax(mb, -mb) * Float32(V_MEAN_HEADROOM),
        )
        mx = cute.arch.fmax(mx, Float32(cutlass.select_(any_ != 0, d, Float32(0.0))))
    return mx


def _scan_item(it, H, TK):
    """Return (batch, tile, head, 8-channel chunk, 16-key group) of item it of the V scan."""
    bt = (it >> 7) // H
    return bt // TK, bt % TK, (it >> 7) % H, (it >> 3) & 15, it & 7


@cute.jit
def _vscan_gs(
    vr,
    vmax_p: Int64,
    B: Int32,
    cta: Int32,
    ncta: Int32,
    tid: Int32,
    sb: Int32,
    lens_p,
    grouped: cutlass.Constexpr,
    pages,
    page_size: cutlass.Constexpr,
    vtiles=None,
):
    """Scan all of V (vr, as in stage_rows) for max|v - vbar|, grid-stride, and write slot cta.
    Item = (batch, tile, head, 8-channel chunk, 16-key group), the 8 groups of a tile in lanes 8 j .. 8 j + 7: a warp
    takes 32 consecutive items, so its lanes run the same iterations.
    vtiles: None, or where the scan writes one FP32 maximum per warp for v_fix_kernel. Slot cta then stays zero."""
    v_p, SK, H, VP = vr.v_p, vr.SK, vr.H, vr.VP
    TK = (SK + 127) >> 7
    # the scan counts its key tiles itself
    vr = vr._replace(TK=TK)
    slot = cta
    if cutlass.const_expr(grouped):
        ncta = ncta // (B * H)
        bh = cta // ncta
        cta = cta % ncta
        nitems = TK * 128
    else:
        nitems = B * TK * H * 128
    mx = Float32(0.0)
    for it in cutlass.range(cta * EIG_THREADS + tid, nitems, ncta * EIG_THREADS, unroll=1):
        grp = it & 7
        cc = (it >> 3) & 15
        rest = it >> 7
        if cutlass.const_expr(grouped):
            hh = bh % H
            bb = bh // H
            tt = rest
        else:
            hh = rest % H
            rest = rest // H
            tt = rest % TK
            bb = rest // TK
        k0 = tt * 128 + 16 * grp
        nk = valid_len(lens_p, bb, SK)
        cnt = key_count(k0, nk)
        hv = hh // vr.head_groups
        live = cutlass.const_expr(lens_p is None) or tt * 128 < nk
        if live:
            kb = cutlass.min(k0, SK - 1)
            if cutlass.const_expr(pages is not None):
                base, base8, valid, valid8 = kv_rows(
                    v_p, bb, kb, hv, SK, VP, Int64(cc * 16), pages, page_size
                )
                sums, vmx, vmn = group16(
                    base, Int64(VP), cnt, base8=base8, page_valid=(valid, valid8)
                )
            else:
                base = tok_addr(v_p, bb, kb, hv, SK, VP) + Int64(cc * 16)
                t = vr.tile(bb, hv, tt)
                sums, vmx, vmn = group16(base, Int64(VP), cnt, vr.group(t, cc, grp, k0))
            if cutlass.const_expr(vtiles is None):
                mx = _tile_fold(sums, vmx, vmn, cnt, mx)
            else:
                wmx = warp_max(_tile_fold(sums, vmx, vmn, cnt, Float32(0.0)))
                if (tid & 31) == 0:
                    cute.arch.store(gptr(Float32, vtiles + Int64(it >> 5) * 4), wmx)
    store_slot(mx, tid, sb, vmax_p, slot)


@cute.kernel
def v_fix_kernel(
    v_p: Int64,
    vmax_p: Int64,
    vtiles: Int64,
    B: Int32,
    SK: Int32,
    H: Int32,
    VP: Int32,
    nslots: Int32,
    *,
    head_groups: cutlass.Constexpr,
    hot,
):
    """Finish the V scan after the late select. Tiles with moved keys are scanned again through perm, and the others
    keep their maxima in vtiles. CTA c raises slot c % nslots of vmax_p."""
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    ncta, _, _ = cute.arch.grid_dim()
    smem = SmemAllocator()
    red = Int32(smem.allocate_array(Float32, EIG_THREADS // 32, byte_alignment=16).toint())
    lane = tid & 31
    TK = (SK + 127) >> 7
    vr = v_rows(v_p, SK, VP, H, head_groups, TK, hot)
    nrec = B * TK * H * 4
    mx = Float32(0.0)
    for rec in cutlass.range(
        cta * (EIG_THREADS // 32) + (tid >> 5), nrec, ncta * (EIG_THREADS // 32), unroll=1
    ):
        it = rec * 32 + lane
        bb, tt, hh, cc, grp = _scan_item(it, H, TK)
        hv = hh // head_groups
        t = vr.tile(bb, hv, tt)
        if t.moved != 0:
            k0 = tt * 128 + 16 * grp
            cnt = key_count(k0, SK)
            base = tok_addr(v_p, bb, cutlass.min(k0, SK - 1), hv, SK, VP) + Int64(cc * 16)
            sums, vmx, vmn = group16(base, Int64(VP), cnt, vr.group(t, cc, grp, k0))
            mx = _tile_fold(sums, vmx, vmn, cnt, mx)
        else:
            mx = cute.arch.fmax(mx, load_invariant(Float32, vtiles + Int64(rec) * 4))
    mx = warp_max(mx)
    if lane == 0:
        cute.arch.store(sptr(Float32, red + (tid >> 5) * 4), mx)
    cute.arch.sync_threads()
    if tid == 0:
        c2 = Float32(0.0)
        for wi in cutlass.range_constexpr(EIG_THREADS // 32):
            c2 = cute.arch.fmax(c2, cute.arch.load(sptr(Float32, red + wi * 4), Float32))
        cute.arch.atomic_max(
            gptr(Uint32, vmax_p + Int64(cta % nslots) * 4), f2u(c2), sem="relaxed", scope="gpu"
        )


def _encode_tile(v8_p, vmean_p, flags_p, i8, SK, H, TK, lens_p, wv, sv, bh, tt, k0, cnt, tid_h):
    """Encode one tile of the V pass in the basis launch (vpass_tiles) for the thread (group tid_h % 8, quad tid_h / 8).

    * v_mean = vbar / v8_scale (exact) in the row of the thread's group, the E4M3 (V - vbar) / v8_scale of its 16 keys
      below SK, and the flag of the tile.
    * With lengths the mean is over the cnt keys of the group below the length of the batch element, and the keys
      from there on get zero codes.
    """
    grp = tid_h & 7
    cq = tid_h >> 3
    bb = bh // H
    cnt_s = key_count(k0, SK)
    cnt = cnt_s if lens_p is None else cnt
    mf = tile_mean([sv[e] for e in range(4)], cnt)
    mean_dst = (
        vmean_p + ((Int64(bh) * Int64(TK * 8) + Int64(tt * 8 + grp)) * 128 + Int64(cq * 4)) * 2
    )
    mean_words = [bf16x2(mf[2 * e] * i8, mf[2 * e + 1] * i8) for e in range(2)]
    store_vector(gptr(Uint32, mean_dst, 8), mean_words, cop="cs")
    # the tile's flag: a non-finite mean or a NaN code (a NaN code of a key past SK comes with a NaN mean)
    bad = bf16_nonfinite(mean_words[0]) | bf16_nonfinite(mean_words[1])
    # 4 channels per key = 4 bytes, running address
    v8a = row_addr(v8_p, bb, cutlass.min(k0, SK - 1), bh - bb * H, SK, H, 128) + Int64(cq * 4)
    v8st = Int64(H) * 128
    for kk in range(16):
        w0 = wv[kk * 2]
        w1 = wv[kk * 2 + 1]
        pk = e4m3x4(
            (bf16_f32(w0, 0) - mf[0]) * i8,
            (bf16_f32(w0, 1) - mf[1]) * i8,
            (bf16_f32(w1, 0) - mf[2]) * i8,
            (bf16_f32(w1, 1) - mf[3]) * i8,
        )
        if lens_p is not None:
            pk = Uint32(cutlass.select_(kk < cnt, pk, Uint32(0)))
        st_global_cs_b32_pred(v8a, pk, Int32(kk < cnt_s))
        bad = bad | e4m3_nan(pk)
        v8a = v8a + v8st
    flag_tile(flags_p, bh, tt, TK, bad)


@cute.jit
def _vpass(
    vr,
    v8_p: Int64,
    vmean_p: Int64,
    v8s_p: Int64,
    flags_p: Int64,
    done_p: Int64,
    ntiles: Int32,
    pid: Int32,
    tid: Int32,
    sb: Int32,
    lens_p,
):
    """Run the V pass in the basis launch: the tensor scale from the maximum of this launch's scan CTAs, then the
    tiles of vpass_tiles with _encode_tile. A tile without a valid key is left as it is."""
    v8s = pow2_ceil_448(scan_max_word(done_p))
    if pid == 0 and tid == 0:
        cute.arch.store(gptr(Float32, v8s_p), v8s)
    i8 = cute.math.rcp(v8s)
    SK, H, TK = vr.SK, vr.H, vr.TK
    vpass_tiles(
        vr,
        done_p,
        ntiles,
        tid,
        sb,
        lens_p,
        lambda wv, sv, tile, bh, tt, k0, cnt, nk, tid_h: _encode_tile(
            v8_p, vmean_p, flags_p, i8, SK, H, TK, lens_p, wv, sv, bh, tt, k0, cnt, tid_h
        ),
    )


@cute.kernel
def basis_kernel(
    q_p: Int64,
    k_p: Int64,
    v_p: Int64,
    had_p: Int64,
    ut_q_p: Int64,
    ut_k_p: Int64,
    vmax_p: Int64,
    done_p: Int64,
    v8_p: Int64,
    vmean_p: Int64,
    v8s_p: Int64,
    flags_p: Int64,
    B: Int32,
    SQ: Int32,
    SK: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    VP: Int32,
    TK: Int32,
    BH: Int32,
    nspare: Int32,
    rows_q_p: Int64,
    rows_k_p: Int64,
    NQ: Int32,
    NK: Int32,
    neig: Int32,
    weight_q: Float32,
    weight_k: Float32,
    FUSED: cutlass.Constexpr,
    lens,
    rows_mode,
    grams,
    *,
    rank: cutlass.Constexpr,
    separate: cutlass.Constexpr,
    head_groups: cutlass.Constexpr,
    qk_smoothing: cutlass.Constexpr = False,
    tr_p=None,
    k_mean_p=None,
    hot=None,
    vtiles=None,
    grouped: cutlass.Constexpr = False,
    pages=None,
    page_size: cutlass.Constexpr = 0,
):
    """Run the basis launch of the FP8-PV kernel: basis_cta with the scan and the pass of the smoothed V.
    head_groups: the Q heads per head of k and v (chain.make_host). lens: None, or the valid lengths
    (constants.Lens). hot: as in prep/basis.v_rows. vtiles: as in _vscan_gs."""
    lens_p = lens.keys if cutlass.const_expr(lens is not None) else None
    vr = v_rows(v_p, SK, VP, H, head_groups, TK, hot)
    basis_cta(
        q_p,
        k_p,
        had_p,
        done_p,
        SQ,
        SK,
        H,
        QP,
        KP,
        TK,
        BH,
        nspare,
        (ut_q_p, ut_k_p, rows_q_p, rows_k_p, NQ, NK, neig, weight_q, weight_k, rows_mode),
        grams,
        FUSED,
        lambda cta, tid, sb: _vscan_gs(
            vr, vmax_p, B, cta, nspare, tid, sb, lens_p, grouped, pages, page_size, vtiles
        ),
        # thread = (8-channel chunk, 16-key group), the groups of a chunk in lanes 8 j .. 8 j + 7
        lambda ntiles, tid, sb: vscan_tiles(
            vr, done_p, ntiles, tid, sb, lens_p, lambda u: (u & 7, u >> 3), _tile_fold
        ),
        lambda ntiles, pid, tid, sb: _vpass(
            vr, v8_p, vmean_p, v8s_p, flags_p, done_p, ntiles, pid, tid, sb, lens_p
        ),
        lens,
        rank,
        separate,
        head_groups,
        (tr_p, k_mean_p) if cutlass.const_expr(qk_smoothing) else None,
    )


@cute.kernel
def v_kernel(
    v_p: Int64,
    vmax_p: Int64,
    v8_p: Int64,
    vmean_p: Int64,
    v8s_p: Int64,
    flags_p: Int64,
    SK: Int32,
    H: Int32,
    VP: Int32,
    TK: Int32,
    nspare: Int32,
    nitems: Int32,
    ncta: Int32,
    lens_p,
    *,
    head_groups: cutlass.Constexpr,
    hot=None,
    grouped: cutlass.Constexpr = False,
    pages=None,
    page_size: cutlass.Constexpr = 0,
):
    """Run the V pass as its own launch, one 128-key tile of one (batch, head) per iteration; lens_p as in _vpass.
    Thread = (16-key group, 8-channel chunk), the groups of the tile in lanes 8 j .. 8 j + 7: 16 x 16 bytes
    per thread. head_groups: as in stage_rows. hot: as in prep/basis.v_rows."""
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    cta, nspare, vmax_p, v8s_p, item_lo, item_hi = v_partition(
        cta, ncta, nitems, TK, nspare, vmax_p, v8s_p, grouped
    )
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, 64, byte_alignment=128)
    red = Int32(buf.toint())
    v8s = pow2_ceil_448(scan_max(vmax_p, nspare, tid, red, None, V_THREADS, False))
    if cta == 0 and tid == 0:
        cute.arch.store(gptr(Float32, v8s_p), v8s)
    i8 = cute.math.rcp(v8s)
    lane = tid & 31
    warp = tid >> 5
    grp = lane & 7
    cc = (lane >> 3) + 4 * warp
    SP16 = TK * 8
    rstride = Int64(VP)
    vr = v_rows(v_p, SK, VP, H, head_groups, TK, hot)
    for item in cutlass.range(item_lo, item_hi, unroll=1):
        bh = item // TK
        tile = item - bh * TK
        bb = bh // H
        hh = bh - bb * H
        k0 = tile * 128 + 16 * grp
        cnt_s = key_count(k0, SK)
        nk = valid_len(lens_p, bb, SK)
        cnt = cnt_s if cutlass.const_expr(lens_p is None) else key_count(k0, nk)
        kb = cutlass.min(k0, SK - 1)
        hv = hh // head_groups
        base, base8, valid, valid8 = kv_rows(
            v_p, bb, kb, hv, SK, VP, Int64(cc * 16), pages, page_size
        )
        live = cutlass.const_expr(lens_p is None) or tile * 128 < nk
        if live:
            t = vr.tile(bb, hv, tile)
            wv = cute.make_rmem_tensor((64,), Uint32)
            sums = [Float32(0.0)] * 8
            for kk in cutlass.range_constexpr(16):
                if cutlass.const_expr(pages is not None):
                    src = (base8 if kk >= 8 else base) + rstride * (kk % 8)
                    pred = Int32(kk < cnt) & (valid8 if kk >= 8 else valid)
                else:
                    src = base + rstride * kk
                    if cutlass.const_expr(vr.perm is not None):
                        src = vr.addr(t, vr.row(t, 16 * grp + kk, k0 + kk), cc)
                    pred = Int32(kk < cnt)
                w = ld_global_nc_b32_hint_pred(src, pred, "evict_first", 4)
                for e in cutlass.range_constexpr(4):
                    wv[kk * 4 + e] = w[e]
                    sums[2 * e] = sums[2 * e] + bf16_f32(w[e], 0)
                    sums[2 * e + 1] = sums[2 * e + 1] + bf16_f32(w[e], 1)
            mf = tile_mean(sums, cnt)
            # v_mean = vbar / v8_scale (exact), 8 channels = 16 bytes
            mean_dst = (
                vmean_p
                + ((Int64(bh) * Int64(SP16) + Int64(tile * 8 + grp)) * 128 + Int64(cc * 8)) * 2
            )
            mean_words = [bf16x2(mf[2 * e] * i8, mf[2 * e + 1] * i8) for e in range(4)]
            store_vector(gptr(Uint32, mean_dst, 16), mean_words, cop="cs")
            bad = bf16_nonfinite(mean_words[0]) | bf16_nonfinite(mean_words[1])
            bad = bad | bf16_nonfinite(mean_words[2]) | bf16_nonfinite(mean_words[3])
            # E4M3 (V - vbar) / v8_scale: 8 channels per key = 8 bytes
            v8b = row_addr(v8_p, bb, kb, hh, SK, H, 128) + Int64(cc * 8)
            for kk in cutlass.range_constexpr(16):
                w4 = [wv[kk * 4 + e] for e in range(4)]
                lo = e4m3x4(
                    (bf16_f32(w4[0], 0) - mf[0]) * i8,
                    (bf16_f32(w4[0], 1) - mf[1]) * i8,
                    (bf16_f32(w4[1], 0) - mf[2]) * i8,
                    (bf16_f32(w4[1], 1) - mf[3]) * i8,
                )
                hi = e4m3x4(
                    (bf16_f32(w4[2], 0) - mf[4]) * i8,
                    (bf16_f32(w4[2], 1) - mf[5]) * i8,
                    (bf16_f32(w4[3], 0) - mf[6]) * i8,
                    (bf16_f32(w4[3], 1) - mf[7]) * i8,
                )
                if cutlass.const_expr(lens_p is not None):
                    lo = Uint32(cutlass.select_(kk < cnt, lo, Uint32(0)))
                    hi = Uint32(cutlass.select_(kk < cnt, hi, Uint32(0)))
                st_global_cs_b32_v2_pred(v8b + Int64(H) * 128 * kk, lo, hi, Int32(kk < cnt_s))
                bad = bad | e4m3_nan(lo) | e4m3_nan(hi)
            flag_tile(flags_p, bh, tile, TK, bad)
        # the threads of the CTA start the next item together
        cute.arch.sync_threads()
