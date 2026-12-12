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
"""V pass of the DeCo preparation: E4M3 V with smoothing over V_BLOCK keys.

* Every block of V_BLOCK keys of a (batch, head) loses its mean (rounded to BF16) before the E4M3 cast, so the cast
  spends its range on the variation inside a block; a BF16 MMA of the attention over the block sums of P adds it back.
* Two launches of one grid over the same chunks per thread: the scan writes the BF16 means and folds the largest
  deviation from them into gmax, the encode reads that maximum and writes the codes and the scaled means. The scan is
  a programmatic dependent of the eigensolver launch and runs beside it; the encode follows both in stream order. No
  CTA waits for another CTA of its grid, so neither launch needs its whole grid resident.
* A unit of work is a block of one batch element. A CTA of either launch takes every gdim-th unit from its index
  on, so the encode of a unit runs where its scan ran. A scan that shares its SMs with the eigensolver CTAs takes
  its work from a counter of the call instead (COUNTED), a unit in pieces of one chunk per thread.
* Key scores (a call without valid lengths). A softmax that a few keys dominate gives them nearly all of the weight
  of their block, and the output then carries the rounding error of V at these keys.
    - The score of a key is the dot product of its row of K with the mean of the sampled rows of Q, both of head
      0, over sqrt(128). The clear launch sums the rows (q_sum_kernel), and the score launch after it (k_score_kernel)
      writes the weight exp(score - best score of the block) + V_WEIGHT_FLOOR of every key and the best score of
      every block.
    - The scan takes the mean of a block weighted by these weights, in every head. A key of high score lies near that
      mean and rounds with a small error.
    - The encode writes the HOT_TILES full blocks of highest best score (every full block of a shorter sequence) to
      the last full blocks of the operands, the best one last, and the other blocks before them in their order. A
      partial last block keeps its place. Row j of the table ktile holds the block of k and v that block j of the
      operands holds, and the Q'/K' pass reads K through it. The online softmax of the attention then meets the
      largest scores in its last key tiles.
    - A call with valid lengths keeps the plain means and the caller's key order, and ktile is not written.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32

from ...common.expmath import bf16x2, e4m3x4, f2u, pow2_ceil_448, u2f, warp_max
from ...common.mem import gptr, load_invariant, load_vector, sptr, store_vector
from ...constants import KEY_TILE, V_MEAN_HEADROOM
from ..prep.basis import GMAX_PIECE, GMAX_V, GMAX_WORDS
from ..ptx import max_bf16x2, min_bf16x2
from ..valid_len import valid_len

V_BLOCK = KEY_TILE  # keys per mean: one KV tile of the attention
V_THREADS = 256
# CTAs per SM that the launches request (min_blocks_per_mp) and that size their grid
V_CTAS_PER_SM = 4
# Key scores: the CTAs that sum the Q rows of the mean query, the blocks that move to the end and the weight every
# key keeps
SCORE_PARTS = 64
HOT_TILES = 8
V_WEIGHT_FLOOR = 2.0**-20


@cute.jit
def _grid_max(x: Float32, maxima: Int32, gb: Int64, tidx: Int32, lane: Int32, warp: Int32):
    """Fold the CTA's maximum of x into word GMAX_V of gmax (gb): the warp maxima meet in maxima (shared memory), thread
    0 reduces them and adds the result with an atomic maximum."""
    wm = warp_max(x)
    if lane == 0:
        cute.arch.store(sptr(Float32, maxima + warp * 4), wm)
    cute.arch.sync_threads()
    if tidx == 0:
        block_max = cute.arch.load(sptr(Float32, maxima), Float32)
        for w in cutlass.range_constexpr(1, V_THREADS // 32):
            block_max = cute.arch.fmax(
                block_max, cute.arch.load(sptr(Float32, maxima + w * 4), Float32)
            )
        # the maxima are non-negative floats: the unsigned maximum of their bits orders them
        word = gb + Int64(4 * GMAX_V)
        bits = f2u(block_max)
        cute.arch.red(gptr(Uint32, word), bits, op="max", dtype="u32", sem="relaxed", scope="gpu")


@cute.jit
def _take_piece(units: Int32, taken: Int32, gb: Int64, tidx: Int32, pieces: Int32, counted: Int32):
    """Return the next piece of the scan of the CTA, which has taken `taken` pieces; a unit has `pieces` pieces.

    * counted == 0: the pieces of every gdim-th unit from the CTA's index on, in order.
    * Otherwise thread 0 takes the piece from the counter of the call (word GMAX_PIECE of gmax at gb, an atomic add)
      and publishes it in shared memory, which every thread reads after the CTA barrier. units: the shared address
      of two words, used in turn.
    """
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    done = taken // pieces
    piece = (bidx + done * gdim) * pieces + (taken - done * pieces)
    if counted != 0:
        slot = units + (taken & 1) * 4
        if tidx == 0:
            unit = cute.arch.atomic_add(
                gptr(Int32, gb + Int64(4 * GMAX_PIECE)), Int32(1), sem="relaxed", scope="gpu"
            )
            cute.arch.store(sptr(Int32, slot), Int32(unit))
        cute.arch.sync_threads()
        piece = cute.arch.load(sptr(Int32, slot), Int32)
    return piece


@cute.kernel
def q_sum_kernel(
    gmax: cute.Tensor,
    q: cute.Tensor,
    q_sums: cute.Tensor,
    S: Int32,
    QP: Int32,
    rows: Int64,
    nrows: Int32,
    B: Int32,
):
    """The clear launch of a call without valid lengths: zero the per-call words of gmax and sum the sampled rows of
    head 0 of q for the mean query of the key scores.

    * As basis.clear_kernel the launch releases its programmatic dependent at once, here the score launch
      (k_score_kernel), which waits for this grid before it reads the sums.
    * The grid has SCORE_PARTS CTAs of 128 threads. CTA p sums the rows p, p + SCORE_PARTS, ... of the nrows int32
      rows at the global address rows, each held to the sequence, thread t the channel t, and writes its part of the
      sum to q_sums (FP32, row = part of a batch element). QP: the bytes between consecutive tokens of q.
    """
    tidx, _, _ = cute.arch.thread_idx()
    part, b, _ = cute.arch.block_idx()
    if (part == 0) & (b == 0) & (tidx < GMAX_WORDS):
        cute.arch.store(gptr(Uint32, Int64(gmax.iterator.toint()) + Int64(tidx * 4)), Uint32(0))
    cute.arch.griddepcontrol_launch_dependents()
    share = (nrows - part + Int32(SCORE_PARTS - 1)) // Int32(SCORE_PARTS)
    qaddr = (
        Int64(q.iterator.toint()) + Int64(b) * Int64(S) * Int64(QP) + Int64(tidx >> 1) * Int64(4)
    )
    total = Float32(0.0)
    for i in cutlass.range(share, unroll=16):
        row = Int32(load_invariant(Uint32, rows + Int64(part + i * SCORE_PARTS) * Int64(4)))
        row = cutlass.max(cutlass.min(row, S - 1), Int32(0))
        w = load_invariant(Uint32, qaddr + Int64(row) * Int64(QP))
        lo = u2f(w << Uint32(16))
        hi = u2f(w & Uint32(0xFFFF0000))
        total = total + Float32(cutlass.select_((tidx & 1) == 0, lo, hi))
    out = Int64(q_sums.iterator.toint()) + Int64((b * SCORE_PARTS + part) * 128 + tidx) * Int64(4)
    cute.arch.store(gptr(Float32, out), total)


@cute.jit
def _mean_q_row(q_sums, b, nrows, mq, tidx):
    """Write the mean of the nrows sampled rows of head 0 of q, batch element b, to the shared words mq: thread
    t < 128 adds the SCORE_PARTS parts of channel t in q_sums (q_sum_kernel), every thread of the CTA takes part."""
    if tidx < 128:
        parts = Int64(q_sums.iterator.toint()) + Int64(b * SCORE_PARTS * 128 + tidx) * Int64(4)
        total = Float32(0.0)
        for p in cutlass.range_constexpr(SCORE_PARTS):
            total = total + load_invariant(Float32, parts + Int64(p * 512))
        cute.arch.store(sptr(Float32, mq + tidx * 4), total / Float32(nrows))
    cute.arch.sync_threads()


@cute.jit
def _key_weights(kaddr, KP, nvalid, mq, smax, wsm, best_addr, tidx):
    """Score the nvalid keys of a block and write their weights exp(score - best) + V_WEIGHT_FLOOR to the shared
    words wsm; 128 threads. kaddr: the global address of head 0 of the block's first row of k. KP: the bytes between
    consecutive tokens of k. mq: the mean Q row (_mean_q_row). smax: four shared words for the warp maxima.
    best_addr: the global address that takes the best score of the block.

    * Thread t reads the 16 bytes t % 16 (channels 8 (t % 16) to 8 (t % 16) + 7) of keys t // 16, t // 16 + 8, ...,
      so 16 consecutive threads read one row of k; the 16 partial products of a key meet by shuffles and its score
      goes to wsm, which then holds the weight.
    """
    c = tidx & 15
    m = load_vector(sptr(Float32, mq + c * 32, 16), 8)
    for p in cutlass.range_constexpr(V_BLOCK // 8):
        key = (tidx >> 4) + p * 8
        part = Float32(0.0)
        if key < nvalid:
            kw = load_invariant(Uint32, kaddr + Int64(key) * Int64(KP) + Int64(c * 16), 4)
            for e in cutlass.range_constexpr(4):
                part = part + u2f(kw[e] << Uint32(16)) * m[2 * e]
                part = part + u2f(kw[e] & Uint32(0xFFFF0000)) * m[2 * e + 1]
        for o in (8, 4, 2, 1):
            part = part + cute.arch.shuffle_sync_bfly(part, offset=Int32(o))
        if c == 0:
            cute.arch.store(sptr(Float32, wsm + key * 4), part * Float32(1.0 / 128.0**0.5))
    cute.arch.sync_threads()
    score = Float32(-3.0e38)
    if tidx < nvalid:
        score = cute.arch.load(sptr(Float32, wsm + tidx * 4), Float32)
    wm = warp_max(score)
    if (tidx & 31) == 0:
        cute.arch.store(sptr(Float32, smax + (tidx >> 5) * 4), wm)
    cute.arch.sync_threads()
    best = cute.arch.load(sptr(Float32, smax), Float32)
    for w in cutlass.range_constexpr(1, 4):
        best = cute.arch.fmax(best, cute.arch.load(sptr(Float32, smax + w * 4), Float32))
    weight = cute.math.exp2((score - best) * Float32(1.4426950408889634), fastmath=True)
    cute.arch.store(sptr(Float32, wsm + tidx * 4), weight + Float32(V_WEIGHT_FLOOR))
    if tidx == 0:
        cute.arch.store(gptr(Float32, best_addr), best)
    cute.arch.sync_threads()


@cute.jit
def _chunk_sums(addr, row_bytes, nvalid, wsm, sums, minw, maxw, WEIGHTED):
    """Add the 8 channels of the nvalid rows at the global address addr (row_bytes apart) to the FP32 sums and fold
    them into the BF16 pair minima and maxima minw and maxw. With WEIGHTED row r counts with its weight in the
    shared words wsm, and the sum of the weights is returned."""
    total = Float32(0.0)
    for r in cutlass.range(nvalid, unroll=8):
        w = load_invariant(Uint32, addr + Int64(r) * row_bytes, 4)
        if cutlass.const_expr(WEIGHTED):
            wr = cute.arch.load(sptr(Float32, wsm + r * 4), Float32)
            total = total + wr
        for e in cutlass.range_constexpr(4):
            pair = (u2f(w[e] << Uint32(16)), u2f(w[e] & Uint32(0xFFFF0000)))
            if cutlass.const_expr(WEIGHTED):
                pair = cute.arch.mul_packed_f32x2(pair, (wr, wr))
            pair = cute.arch.add_packed_f32x2((sums[2 * e], sums[2 * e + 1]), pair)
            sums[2 * e] = pair[0]
            sums[2 * e + 1] = pair[1]
            minw[e] = min_bf16x2(minw[e], w[e])
            maxw[e] = max_bf16x2(maxw[e], w[e])
    return total


@cute.kernel
def k_score_kernel(
    q_sums: cute.Tensor,
    nrows: Int32,
    k: cute.Tensor,
    KP: Int32,
    S: Int32,
    NB: Int32,
    weights: cute.Tensor,
    best: cute.Tensor,
):
    """Score every key of a call without valid lengths and write its weight exp(score - best score of its block) +
    V_WEIGHT_FLOOR to weights (FP32 [B, S]) and the best score of every block to best (FP32 [B, NB]).

    * The launch follows the clear launch (q_sum_kernel) as its programmatic dependent and is the primary of the
      eigensolver launch, which waits for this grid.
    * A CTA of 128 threads takes every gdim-th block from its index on: the mean Q row of its batch element
      (_mean_q_row) once, then the keys of the block (_key_weights).
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    smem = utils.SmemAllocator()
    mq = Int32(smem.allocate_array(Float32, 128, byte_alignment=16).toint())
    smax = Int32(smem.allocate_array(Float32, 4, byte_alignment=16).toint())
    wsm = Int32(smem.allocate_array(Float32, V_BLOCK, byte_alignment=16).toint())
    B = Int32(q_sums.shape[0])
    nunits = B * NB
    scored = Int32(-1)
    u = bidx
    while u < nunits:
        b = u // NB
        j = u - b * NB
        s0 = j * Int32(V_BLOCK)
        nvalid = cutlass.min(Int32(V_BLOCK), S - s0)
        if b != scored:
            scored = b
            _mean_q_row(q_sums, b, nrows, mq, tidx)
        kaddr = Int64(k.iterator.toint()) + (Int64(b) * Int64(S) + Int64(s0)) * Int64(KP)
        best_addr = Int64(best.iterator.toint()) + Int64(u) * Int64(4)
        _key_weights(kaddr, KP, nvalid, mq, smax, wsm, best_addr, tidx)
        if tidx < nvalid:
            dst = Int64(weights.iterator.toint()) + (
                Int64(b) * Int64(S) + Int64(s0 + tidx)
            ) * Int64(4)
            cute.arch.store(
                gptr(Float32, dst), cute.arch.load(sptr(Float32, wsm + tidx * 4), Float32)
            )
        u = u + gdim


@cute.jit
def _hot_blocks(best, full, nhot, hotb, red, tidx):
    """Write the nhot full blocks of highest best score to the shared words hotb by rank, the highest first, and -1
    to the other words. best: the global address of the best scores of the `full` full blocks of a batch element.
    Of two equal scores the later block ranks first. Round r takes the block of highest (score, index) below the one
    of round r - 1: each thread over the blocks t, t + V_THREADS, ..., then the warps, then warp 0 over the warp
    results (red: 2 * V_THREADS // 32 shared words). Every thread of the CTA takes part."""
    lane = tidx & 31
    warp = tidx >> 5
    if tidx < HOT_TILES:
        cute.arch.store(sptr(Int32, hotb + tidx * 4), Int32(-1))
    last_v = Float32(3.0e38)
    last_i = Int32(full)
    for r in cutlass.range(nhot, unroll=1):
        # the best (score, index) of this thread below (last_v, last_i)
        my_v = Float32(-3.0e38)
        my_i = Int32(-1)
        t = tidx
        while t < full:
            x = load_invariant(Float32, best + Int64(t) * Int64(4))
            below = (x < last_v) | ((x == last_v) & (t < last_i))
            take = below & ((x > my_v) | ((x == my_v) & (t > my_i)))
            my_v = Float32(cutlass.select_(take, x, my_v))
            my_i = Int32(cutlass.select_(take, t, my_i))
            t = t + Int32(V_THREADS)
        wv = warp_max(my_v)
        wi = Int32(warp_max(Float32(cutlass.select_(my_v == wv, Float32(my_i), Float32(-1.0)))))
        if lane == 0:
            cute.arch.store(sptr(Float32, red + warp * 4), wv)
            cute.arch.store(sptr(Int32, red + (V_THREADS // 32 + warp) * 4), wi)
        cute.arch.sync_threads()
        gv = Float32(-3.0e38)
        gi = Int32(-1)
        if lane < V_THREADS // 32:
            gv = cute.arch.load(sptr(Float32, red + lane * 4), Float32)
            gi = cute.arch.load(sptr(Int32, red + (V_THREADS // 32 + lane) * 4), Int32)
        bv = warp_max(gv)
        bi = Int32(warp_max(Float32(cutlass.select_(gv == bv, Float32(gi), Float32(-1.0)))))
        if (tidx == 0) & (bi >= 0):
            cute.arch.store(sptr(Int32, hotb + r * 4), bi)
        last_v = bv
        last_i = bi
        cute.arch.sync_threads()
    cute.arch.sync_threads()


@cute.jit
def _dest_block(hotb, j, full):
    """Return the block of the operands that takes block j of v: a block of rank r in hotb (_hot_blocks) the block
    full - 1 - r, another full block its place among the full blocks outside hotb, a partial last block j."""
    rank = Int32(-1)
    before = Int32(0)
    for i in cutlass.range_constexpr(HOT_TILES):
        hot = cute.arch.load(sptr(Int32, hotb + i * 4), Int32)
        rank = Int32(cutlass.select_(hot == j, Int32(i), rank))
        before = before + Int32(cutlass.select_((hot >= 0) & (hot < j), Int32(1), Int32(0)))
    dest = Int32(cutlass.select_(rank >= 0, full - Int32(1) - rank, j - before))
    return Int32(cutlass.select_(j >= full, j, dest))


@cute.jit
def _v_scan_body(v, means, gmax, S, H, VP, NB, nunits, counted, lens, weights):
    """The scan: per chunk (8 channels of a head) of every block the sum, minimum and maximum over the block's valid
    keys, the BF16 mean mu into means (row = block) and max(max - mu, mu - min) into the grid's maximum (_grid_max).
    VP: the bytes between consecutive tokens of v. lens: None, or the global address of the valid prefix lengths: the
    valid keys of a block are then those below the length of its batch element, and a block without valid keys gets
    a zero mean. A piece of work (_take_piece) is V_THREADS chunks of a unit, one per thread; counted: nonzero when
    the CTAs take their pieces from the counter of the call.

    weights: the weights of the keys (k_score_kernel), read without lens: mu is then the mean weighted by them."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx & 31
    warp = tidx >> 5
    smem = utils.SmemAllocator()
    maxima_p = smem.allocate_array(Float32, V_THREADS // 32, byte_alignment=16)
    maxima = Int32(maxima_p.toint())
    units = Int32(smem.allocate_array(Int32, 2, byte_alignment=8).toint())
    # the weights of the keys of a block
    wsm = Int32(smem.allocate_array(Float32, V_BLOCK, byte_alignment=16).toint())
    wb = Int64(weights.iterator.toint())
    vb = Int64(v.iterator.toint())
    mb = Int64(means.iterator.toint())
    gb = Int64(gmax.iterator.toint())
    nblk = (S + Int32(V_BLOCK - 1)) // Int32(V_BLOCK)
    nchunk = H * Int32(16)
    row_bytes = Int64(VP)
    acc = Float32(0.0)

    pieces = (nchunk + Int32(V_THREADS - 1)) // Int32(V_THREADS)  # of a unit
    # without lengths a CTA takes whole units, so it scores the keys of a block once: steps chunk groups per piece
    taken = Int32(0)
    piece = _take_piece(units, taken, gb, tidx, pieces, counted)
    while piece < nunits * pieces:
        u = piece // pieces
        b = u // nblk
        j = u - b * nblk
        s0 = j * Int32(V_BLOCK)
        nvalid = cutlass.min(Int32(V_BLOCK), S - s0)
        rcp_n = Float32(1.0) / Float32(nvalid)
        if cutlass.const_expr(lens is not None):
            nvalid = cutlass.max(cutlass.min(nvalid, valid_len(lens, b, S) - s0), Int32(0))
            rcp_n = Float32(1.0) / Float32(cutlass.max(nvalid, Int32(1)))
        if cutlass.const_expr(lens is None):
            # the weights of the block's keys (k_score_kernel)
            if tidx < V_BLOCK:
                wgt = Float32(0.0)
                if tidx < nvalid:
                    wgt = load_invariant(
                        Float32, wb + (Int64(b) * Int64(S) + Int64(s0 + tidx)) * Int64(4)
                    )
                cute.arch.store(sptr(Float32, wsm + tidx * 4), wgt)
            cute.arch.sync_threads()
        q = tidx + (piece - u * pieces) * Int32(V_THREADS)
        if q < nchunk:
            hh = q >> 4
            cg = q & 15
            base = (
                (Int64(b) * Int64(S) + Int64(s0)) * row_bytes
                + Int64(hh) * Int64(256)
                + Int64(cg) * Int64(16)
            )
            # the sums as FP32; the minima and maxima as BF16 pairs in the words of the keys, from +inf and -inf
            sums = cute.make_rmem_tensor((8,), Float32)
            minw = cute.make_rmem_tensor((4,), Uint32)
            maxw = cute.make_rmem_tensor((4,), Uint32)
            for e in cutlass.range_constexpr(8):
                sums[e] = Float32(0.0)
            for e in cutlass.range_constexpr(4):
                minw[e] = Uint32(0x7F807F80)
                maxw[e] = Uint32(0xFF80FF80)
            wsum = _chunk_sums(vb + base, row_bytes, nvalid, wsm, sums, minw, maxw, lens is None)
            rcp = rcp_n
            if cutlass.const_expr(lens is None):
                rcp = Float32(1.0) / wsum
            words = []
            for e in cutlass.range_constexpr(4):
                wbits = bf16x2(sums[2 * e] * rcp, sums[2 * e + 1] * rcp)
                words.append(wbits)
                mlo = u2f(wbits << Uint32(16))
                mhi = u2f(wbits & Uint32(0xFFFF0000))
                # the extremes of the valid keys as FP32, within +-3e38 (those of a block without valid keys)
                bound = Float32(3.0e38)
                min_lo = cute.arch.fmin(bound, u2f(minw[e] << Uint32(16)))
                min_hi = cute.arch.fmin(bound, u2f(minw[e] & Uint32(0xFFFF0000)))
                max_lo = cute.arch.fmax(-bound, u2f(maxw[e] << Uint32(16)))
                max_hi = cute.arch.fmax(-bound, u2f(maxw[e] & Uint32(0xFFFF0000)))
                acc = cute.arch.fmax(acc, cute.arch.fmax(max_lo - mlo, mlo - min_lo))
                acc = cute.arch.fmax(acc, cute.arch.fmax(max_hi - mhi, mhi - min_hi))
                # the scaled means stay finite (V_MEAN_HEADROOM)
                acc = cute.arch.fmax(acc, cute.arch.fmax(mlo, -mlo) * Float32(V_MEAN_HEADROOM))
                acc = cute.arch.fmax(acc, cute.arch.fmax(mhi, -mhi) * Float32(V_MEAN_HEADROOM))
            mrow = (Int64(b) * Int64(H) + Int64(hh)) * Int64(NB) + Int64(j)
            store_vector(gptr(Uint32, mb + mrow * Int64(256) + Int64(cg) * Int64(16), 16), words)
        taken = taken + 1
        piece = _take_piece(units, taken, gb, tidx, pieces, counted)

    _grid_max(acc, maxima, gb, tidx, lane, warp)
    # every thread waits before the grid retires, so the next plain launch cannot race the eigensolver grid
    cute.arch.griddepcontrol_wait()


@cute.jit
def _v_encode_body(v, v8, v_mean, gmax, S, H, VP, NB, nunits, lens, order):
    """The encode: v8 = E4M3((V - mu) / s), s the power-of-two scale of the maximum of the scan (the encode launch's
    v8_scale), and v_mean = mu / s (exact). lens: as for _v_scan_body; the keys from the length on get zero codes.

    order: (scan_means, best, ktile). scan_means holds mu of the scan by block of v. Without lens block j of v goes
    to block d of v8 and v_mean (_dest_block on the blocks of highest best score, _hot_blocks), and ktile (int32,
    row = block of the operands) takes j at d. With lens every block keeps its place."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    scan_means, best, ktile = order
    smem = utils.SmemAllocator()
    hotb = Int32(smem.allocate_array(Int32, HOT_TILES, byte_alignment=16).toint())
    red = Int32(smem.allocate_array(Int32, 2 * V_THREADS // 32, byte_alignment=16).toint())
    ranked = Int32(-1)
    vb = Int64(v.iterator.toint())
    ob = Int64(v8.iterator.toint())
    mb = Int64(v_mean.iterator.toint())
    sb = Int64(scan_means.iterator.toint())
    gb = Int64(gmax.iterator.toint())
    full = S // Int32(V_BLOCK)
    nblk = (S + Int32(V_BLOCK - 1)) // Int32(V_BLOCK)
    nchunk = H * Int32(16)
    row_bytes = Int64(VP)
    inv8 = Float32(1.0) / pow2_ceil_448(load_invariant(Float32, gb + Int64(4 * GMAX_V)))

    u = bidx
    while u < nunits:
        b = u // nblk
        j = u - b * nblk
        dest = j
        if cutlass.const_expr(lens is None):
            if b != ranked:
                ranked = b
                scores = Int64(best.iterator.toint()) + Int64(b) * Int64(nblk) * Int64(4)
                _hot_blocks(scores, full, cutlass.min(Int32(HOT_TILES), full), hotb, red, tidx)
            dest = _dest_block(hotb, j, full)
            if tidx == 0:
                cute.arch.store(
                    gptr(Int32, Int64(ktile.iterator.toint()) + Int64(b * nblk + dest) * Int64(4)),
                    j,
                )
        s0 = j * Int32(V_BLOCK)
        nrows = cutlass.min(Int32(V_BLOCK), S - s0)
        nvalid = nrows
        if cutlass.const_expr(lens is not None):
            nvalid = cutlass.max(cutlass.min(nrows, valid_len(lens, b, S) - s0), Int32(0))
        q = tidx
        while q < nchunk:
            hh = q >> 4
            cg = q & 15
            mrow = (Int64(b) * Int64(H) + Int64(hh)) * Int64(NB)
            maddr = mb + (mrow + Int64(dest)) * Int64(256) + Int64(cg) * Int64(16)
            mw = load_vector(
                gptr(Uint32, sb + (mrow + Int64(j)) * Int64(256) + Int64(cg) * Int64(16), 16), 4
            )
            mu = []
            for e in cutlass.range_constexpr(4):
                mu += [u2f(mw[e] << Uint32(16)), u2f(mw[e] & Uint32(0xFFFF0000))]
            base = (
                (Int64(b) * Int64(S) + Int64(s0)) * row_bytes
                + Int64(hh) * Int64(256)
                + Int64(cg) * Int64(16)
            )
            obase = ((Int64(b) * Int64(S) + Int64(dest * V_BLOCK)) * Int64(H) + Int64(hh)) * Int64(
                128
            ) + Int64(cg) * Int64(8)
            for r in cutlass.range(nvalid, unroll=8):
                w = load_invariant(Uint32, vb + base + Int64(r) * row_bytes, 4)
                f = []
                for e in cutlass.range_constexpr(4):
                    pr = cute.arch.mul_packed_f32x2(
                        (
                            u2f(w[e] << Uint32(16)) - mu[2 * e],
                            u2f(w[e] & Uint32(0xFFFF0000)) - mu[2 * e + 1],
                        ),
                        (inv8, inv8),
                    )
                    f += [pr[0], pr[1]]
                dst = ob + obase + Int64(r) * Int64(H) * Int64(128)
                codes = (e4m3x4(*f[0:4]), e4m3x4(*f[4:8]))
                store_vector(gptr(Uint32, dst, 8), codes)
            if cutlass.const_expr(lens is not None):
                for r in cutlass.range(nvalid, nrows, unroll=1):
                    dst = ob + obase + Int64(r) * Int64(H) * Int64(128)
                    store_vector(gptr(Uint32, dst, 8), (Uint32(0), Uint32(0)))
            means = tuple(bf16x2(mu[2 * e] * inv8, mu[2 * e + 1] * inv8) for e in range(4))
            store_vector(gptr(Uint32, maddr, 16), means)
            q = q + Int32(V_THREADS)
        u = u + gdim


@cute.kernel
def v_scan_kernel(
    v: cute.Tensor,
    means: cute.Tensor,
    gmax: cute.Tensor,
    S: Int32,
    H: Int32,
    VP: Int32,
    NB: Int32,
    nunits: Int32,
    counted: Int32,
    lens: Int64,
    weights: cute.Tensor,
    LENS: cutlass.Constexpr,
):
    """The scan (_v_scan_body); counted: nonzero when its CTAs take their work from the counter of the call; with
    LENS the call has valid prefix lengths, int32 [B] at the address lens, and q_sums, nrows, k, KP and best are
    not used."""
    _v_scan_body(
        v,
        means,
        gmax,
        S,
        H,
        VP,
        NB,
        nunits,
        counted,
        lens if LENS else None,
        weights,
    )


@cute.kernel
def v_encode_kernel(
    v: cute.Tensor,
    v8: cute.Tensor,
    v_mean: cute.Tensor,
    gmax: cute.Tensor,
    S: Int32,
    H: Int32,
    VP: Int32,
    NB: Int32,
    nunits: Int32,
    lens: Int64,
    means: cute.Tensor,
    best: cute.Tensor,
    ktile: cute.Tensor,
    LENS: cutlass.Constexpr,
):
    """The encode (_v_encode_body); with LENS the call has valid prefix lengths, int32 [B] at the address lens, and
    best and ktile are not used."""
    _v_encode_body(
        v, v8, v_mean, gmax, S, H, VP, NB, nunits, lens if LENS else None, (means, best, ktile)
    )
