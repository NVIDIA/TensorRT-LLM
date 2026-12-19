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
# O is the output accumulator and l the row sum of P.
# ruff: noqa: E741
"""Epilogues of the sm_120 FP8-PV attention: output rows, FP32 partials of the split tail and their merge launch.

A thread holds, with O transposed (mma.py):
    * the accumulators of the queries 2q, 2q + 1 (row g of the quads 2q, 2q + 1 of the warp) and 8 + 2q, 9 + 2q
      (row g + 8);
    * the anchors of its own rows g and g + 8, and the partial sums of the quad of their row sums.
So the factors of a row (1 / l, or the rescale of a merge) are reduced over the quad and fetched from the lanes that
own the rows. With an LSE output, lane q = 0 of a quad stores the log2 LSE of the rows g and g + 8 (store_lse).
"""

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64

from ...common.expmath import RN
from ...common.mem import gptr, load_invariant, load_vector, sptr, store_vector
from ...constants import LSE_LANDING_BIAS_LOG2
from ..valid_len import live_rows, valid_len
from .layout import EP, NTHR, QT

PART_N = 68  # FP32 words per thread of a piece's partials: 64 of O, 2 anchors, 2 row sums


def quad_sums(l0, l1):
    """Return the row sums of the rows g and g + 8 of the lane from the partial row sums l0, l1 of the quad."""
    l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=1)
    l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=1)
    l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=2)
    l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=2)
    return l0, l1


@cute.jit
def store_lse(lse_ptr, anc0, anc1, l0, l1, pre, g, q, warp, qt, bb, hh, SQ, H, nv=None):
    """Store the log2 LSE of the warp's rows g and g + 8 into FP32 [B, SQ, H] at lse_ptr.

    * anc0, anc1: the anchors of the rows (log2 units); l0, l1: the partial row sums of the quad.
    * The landing puts the weight of a score at the anchor on 2^pre, so the log2 LSE is anchor + log2 l - pre, less
      the landing bias (constants.LSE_LANDING_BIAS_LOG2).
    * A row without weight (l = 0), or from nv on (with lengths), gets -inf.
    """
    l0, l1 = quad_sums(l0, l1)
    if q == 0:
        for rr in cutlass.range_constexpr(2):
            anchor, l = (anc0, l0) if rr == 0 else (anc1, l1)
            oq = qt * QT + warp * 16 + g + 8 * rr
            lse = anchor + cute.math.log2(l, fastmath=True) - Float32(pre + LSE_LANDING_BIAS_LOG2)
            empty = l == Float32(0.0)
            if cutlass.const_expr(nv is not None):
                empty = empty | (oq >= nv)
            if oq < SQ:
                dst = lse_ptr.toint() + Int64((bb * SQ + oq) * H + hh) * 4
                cute.arch.store(
                    gptr(Float32, dst), Float32(cutlass.select_(empty, -Float32.inf, lse))
                )


@cute.jit
def store_empty_lse(lse_ptr, lane, warp, qt, bb, hh, SQ, H):
    """Store -inf as the log2 LSE of the 16 rows of the warp of a unit without a valid query row."""
    if lane < 16:
        oq = qt * QT + warp * 16 + lane
        if oq < SQ:
            cute.arch.store(
                gptr(Float32, lse_ptr.toint() + Int64((bb * SQ + oq) * H + hh) * 4), -Float32.inf
            )


def inv_row_sums(l0, l1, q):
    """Return 1 / l of the O^T columns of the lane from the partial row sums l0, l1 of the quad (module docstring)."""
    l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=1)
    l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=1)
    l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=2)
    l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=2)
    r0 = Float32(1.0) / l0
    r1 = Float32(1.0) / l1
    return (
        cute.arch.shuffle_sync(r0, 8 * q),
        cute.arch.shuffle_sync(r0, 8 * q + 4),
        cute.arch.shuffle_sync(r1, 8 * q),
        cute.arch.shuffle_sync(r1, 8 * q + 4),
    )


@cute.jit
def store_rows(
    O,
    f,
    vsc,
    ep,
    g,
    q,
    lane,
    warp,
    qt,
    ob,
    bb,
    hh,
    SQ,
    H,
    nv=None,
):
    """Store the 16 output rows of the warp, o = O f v8_scale as BF16, staged in shared memory at ep (EP bytes apart).

    * f = inv_row_sums: O is normalized first, as v8_scale / l may underflow where (O / l) v8_scale does not.
    * 16-byte global stores of the rows below SQ (query QT qt + 16 warp + row), as zeros from nv on (with lengths).
    """
    for ct in cutlass.range_constexpr(8):
        for h in cutlass.range_constexpr(2):
            ch = ep + (16 * ct + 8 * h + g) * 2
            for r in cutlass.range_constexpr(4):
                sptr(BFloat16, ch + (2 * q + (0, 1, 8, 9)[r]) * EP).store(
                    cute.math.mul(
                        cute.math.mul(
                            O[8 * ct + 4 * (r >> 1) + 2 * h + (r & 1)], f[r], rounding=RN
                        ),
                        vsc,
                        rounding=RN,
                    ).to(BFloat16)
                )
    cute.arch.sync_warp()
    for it in cutlass.range_constexpr(8):
        row = 2 * it + (lane >> 4)
        c16 = lane & 15
        w = load_vector(sptr(Int32, ep + row * EP + c16 * 16, 16), 4)
        oq = qt * QT + warp * 16 + row
        if cutlass.const_expr(nv is not None):
            w = [Int32(cutlass.select_(oq < nv, x, Int32(0))) for x in w]
        if oq < SQ:
            store_vector(gptr(Int32, ob + Int64((bb * SQ + oq) * H + hh) * 256 + c16 * 16, 16), w)


@cute.jit
def store_zero_rows(lane, warp, qt, ob, bb, hh, SQ, H):
    """Store zeros as the 16 output rows of the warp of a unit without a valid query row (the stores of store_rows)."""
    for it in cutlass.range_constexpr(8):
        oq = qt * QT + warp * 16 + 2 * it + (lane >> 4)
        if oq < SQ:
            dst = ob + Int64((bb * SQ + oq) * H + hh) * 256 + (lane & 15) * 16
            store_vector(gptr(Int32, dst, 16), [Int32(0)] * 4)


def store_partials(part_ptr, bid, tidx, O, anc0, anc1, l0, l1):
    """Store the FP32 state of piece bid (O transposed, anchors, partial row sums), element-major (coalesced writes)."""
    pbase = part_ptr.toint() + Int64(bid * PART_N) * (NTHR * 4) + tidx * 4
    for i in range(64):
        dst = pbase + i * (NTHR * 4)
        o = O[i]
        cute.arch.store(gptr(Float32, dst), o)
    for i, x in enumerate((anc0, anc1, l0, l1)):
        cute.arch.store(gptr(Float32, pbase + (64 + i) * (NTHR * 4)), x)


@cute.jit
def _merge_rows(
    part_ptr, vs_ptr, ob, lse, bid, tidx, warp, lane, g, q, qt, bb, hh, split, SQ, H, nv
):
    """Merge the `split` pieces of one unit (merge_partial_kernel) and store its rows, those from nv on as zeros.
    lse: None, or (lse_ptr, pre) for store_lse."""
    pb0 = part_ptr.toint() + Int64(bid * split * PART_N) * (NTHR * 4) + tidx * 4
    m0 = load_invariant(Float32, pb0 + 64 * (NTHR * 4))
    m1 = load_invariant(Float32, pb0 + 65 * (NTHR * 4))
    for p in cutlass.range(1, split, unroll=1):
        pb = pb0 + Int64(p * PART_N) * (NTHR * 4)
        m0 = cute.arch.fmax(m0, load_invariant(Float32, pb + 64 * (NTHR * 4)))
        m1 = cute.arch.fmax(m1, load_invariant(Float32, pb + 65 * (NTHR * 4)))
    O = cute.make_rmem_tensor(cute.make_layout(64), Float32)
    O.fill(0.0)
    l0 = Float32(0.0)
    l1 = Float32(0.0)
    for p in cutlass.range(split, unroll=1):
        pb = pb0 + Int64(p * PART_N) * (NTHR * 4)
        # the anchors are in log2 units already: the score scale is not applied again
        a0 = cute.arch.exp2(load_invariant(Float32, pb + 64 * (NTHR * 4)) - m0)
        a1 = cute.arch.exp2(load_invariant(Float32, pb + 65 * (NTHR * 4)) - m1)
        l0 = cute.math.fma(load_invariant(Float32, pb + 66 * (NTHR * 4)), a0, l0, rounding=RN)
        l1 = cute.math.fma(load_invariant(Float32, pb + 67 * (NTHR * 4)), a1, l1, rounding=RN)
        # the factors of rows g, g + 8 go to the queries 2q, 2q + 1, 8 + 2q, 9 + 2q of the transposed O
        fa = cute.arch.shuffle_sync(a0, 8 * q)
        fb = cute.arch.shuffle_sync(a0, 8 * q + 4)
        fc = cute.arch.shuffle_sync(a1, 8 * q)
        fd = cute.arch.shuffle_sync(a1, 8 * q + 4)
        for i in cutlass.range_constexpr(64):
            if cutlass.const_expr(i % 8 < 4):
                factor = fa if i % 2 == 0 else fb
            else:
                factor = fc if i % 2 == 0 else fd
            O[i] = cute.math.fma(
                load_invariant(Float32, pb + i * (NTHR * 4)), factor, O[i], rounding=RN
            )
    if cutlass.const_expr(lse is not None):
        store_lse(lse[0], m0, m1, l0, l1, lse[1], g, q, warp, qt, bb, hh, SQ, H, nv)
    f = inv_row_sums(l0, l1, q)
    vsc = load_invariant(Float32, vs_ptr.toint())
    smem = Int32(cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16).toint())
    store_rows(O, f, vsc, smem + warp * (16 * EP), g, q, lane, warp, qt, ob, bb, hh, SQ, H, nv)


@cute.kernel
def merge_partial_kernel(
    part_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    SQ: Int32,
    H: Int32,
    split: Int32,
    unit0: Int32,
    lens_ptr,
    lse_ptr,
    pre: cutlass.Constexpr,
):
    """Merge the split key-range pieces of unit unit0 + CTA index, in the thread mapping of the attention.

    * The partials are brought to their common anchor and summed; the rows are normalized and stored as in a whole unit.
    * With lengths the rows from the length on are zeros; a piece without a valid key tile left -inf anchors and zeros.
    * lse_ptr: None, or the FP32 [B, SQ, H] log2 LSE output (store_lse, with the log2 P of the anchor pre).
    """
    bid_, _, _ = cute.arch.block_idx()
    tidx_, _, _ = cute.arch.thread_idx()
    bid = Int32(bid_)
    tidx = Int32(tidx_)
    nQ = (SQ + QT - 1) // QT
    unit = unit0 + bid
    qt = unit % nQ
    hh = (unit // nQ) % H
    bb = unit // (nQ * H)
    warp = tidx >> 5
    lane = tidx & 31
    g = lane >> 2
    q = lane & 3
    ob = o_ptr.toint()
    lse = None if lse_ptr is None else (lse_ptr, pre)
    if cutlass.const_expr(lens_ptr is None):
        _merge_rows(
            part_ptr, vs_ptr, ob, lse, bid, tidx, warp, lane, g, q, qt, bb, hh, split, SQ, H, None
        )
    else:
        # the valid rows; SQ bounds the keys, as only a count of zero keys matters
        lens = lens_ptr.map(lambda p: p.toint())
        nv = live_rows(lens, valid_len(lens.queries, bb, SQ), valid_len(lens.keys, bb, SQ))
        if qt * QT >= nv:
            # the unit has no valid query row: its pieces wrote no partials, its rows are zeros
            store_zero_rows(lane, warp, qt, ob, bb, hh, SQ, H)
            if cutlass.const_expr(lse_ptr is not None):
                store_empty_lse(lse_ptr, lane, warp, qt, bb, hh, SQ, H)
        else:
            _merge_rows(
                part_ptr,
                vs_ptr,
                ob,
                lse,
                bid,
                tidx,
                warp,
                lane,
                g,
                q,
                qt,
                bb,
                hh,
                split,
                SQ,
                H,
                nv if lens.queries is not None else None,
            )
