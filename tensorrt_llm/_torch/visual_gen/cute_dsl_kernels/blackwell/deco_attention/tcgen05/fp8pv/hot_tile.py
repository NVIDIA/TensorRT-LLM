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
"""The hot key tile of the tcgen05 FP8-PV preparation, in a call without valid lengths.

A softmax that a few keys dominate stores the weights of the keys read after them below the E4M3 grid of P. The
HOT_KEYS keys of highest score of every head of k therefore go to the last full key tile, which the attention reads
after the other full tiles and before a partial last tile.

* q_sum_kernel and q_mean_kernel: the mean of the sampled rows of Q of every Q head, over sqrt(128).
* k_score_kernel: the score of a key, the maximum over the Q heads of its group of its dot product with their means.
* hot_local_kernel and hot_final_kernel: the HOT_KEYS keys of highest score (of equal scores the lower index first)
  by radix selects, first per span of keys, then over the candidates of the spans. A hot key outside the last full
  tile and a key of that tile that is not hot swap places, in index order; perm maps a position to its key of k,
  moved masks the swapped rows of every tile, pairs lists the swaps.
* v_pass.py reads v through perm; k_swap_kernel swaps the K' rows and scale factors of the pairs after the encode.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32

from ...common.expmath import u2f
from ...common.mem import gptr, load_invariant, load_vector, sptr, store_vector
from ...constants import HEAD_DIM, KEY_TILE

# the keys of the hot tile; the CTAs that sum the Q rows of a head
HOT_KEYS = KEY_TILE
SCORE_PARTS = 64
# the most Q heads of a group whose mean rows the score launch holds in registers, and in shared memory
REG_GROUPS = 8
MAX_GROUPS = 64
# the largest batch of a hot call; the batch is a grid y or z coordinate of the hot launches
MAX_BATCH = 65535
# the threads of the select launch
SELECT_THREADS = 1024
# the CTAs of the K swap launch per (batch element, Q head); each CTA has four warps, and each warp swaps one pair
SWAP_SPLIT = HOT_KEYS // 4
# the threads of a CTA of the candidate launch, the fewest keys of a span and the most spans of a head
LOCAL_THREADS = 512
SPAN_KEYS = 2048
MAX_SPANS = 32
SCORE_CTAS_PER_SM = 16
_RADIX_BITS = 8
_BINS = 1 << _RADIX_BITS
_WARPS = SELECT_THREADS // 32
_LOCAL_WARPS = LOCAL_THREADS // 32


def hot_tile(SK: int) -> bool:
    """Return whether a call of SK keys without valid lengths has a hot tile. It has one with at least two key tiles
    of HOT_KEYS keys."""
    return SK >= 2 * HOT_KEYS


def hot_buffers(B: int, H: int, SK: int) -> dict:
    """Return the scratch buffers of the hot tile as name -> (dtype, shape). They are sized by the Q head count H,
    which is at least the head count of k."""
    return {
        "hot_q_sum": (torch.float32, (B, SCORE_PARTS, H, HEAD_DIM)),
        "hot_score": (torch.float32, (B, H, SK)),
        "hot_perm": (torch.int32, (B, H, -(-SK // 4) * 4)),
        "hot_moved": (torch.int32, (B, H, -(-SK // KEY_TILE), KEY_TILE // 32)),
        "hot_pairs": (torch.int32, (B, H, HOT_KEYS, 2)),
        "hot_npairs": (torch.int32, (B, H)),
        "hot_cands": (torch.int32, (B, H, MAX_SPANS, HOT_KEYS, 2)),
    }


def hot_sizes(B: int, HK: int, SK: int, nsm: int) -> tuple[int, int, int]:
    """Return the launch sizes of the hot tile on nsm SMs: the score CTAs per head of k, the spans of the candidate
    launch and the keys per span. The score launch has SCORE_CTAS_PER_SM CTAs per SM. A span holds at least SPAN_KEYS
    keys, rounded up to a multiple of KEY_TILE, and a head has at most MAX_SPANS spans."""
    chunks = max(1, min(-(-SK // KEY_TILE), (SCORE_CTAS_PER_SM * nsm + B * HK - 1) // (B * HK)))
    span = max(SPAN_KEYS, -(-SK // MAX_SPANS))
    span = -(-span // KEY_TILE) * KEY_TILE
    return chunks, -(-SK // span), span


@cute.kernel
def q_sum_kernel(
    q: cute.Tensor, q_sums: cute.Tensor, SQ: Int32, QP: Int32, rows: Int64, nrows: Int32
):
    """Sum the sampled rows of q per head: grid (SCORE_PARTS, B, H), 128 threads. CTA (p, b, h) sums the rows p,
    p + SCORE_PARTS, ... of the nrows int32 rows at the global address rows (each held to the sequence), thread t
    channel t of head h, into q_sums (FP32 [B, SCORE_PARTS, H, 128]). QP: the bytes between consecutive tokens."""
    tidx, _, _ = cute.arch.thread_idx()
    part, b, h = cute.arch.block_idx()
    _, _, H = cute.arch.grid_dim()
    share = (nrows - part + Int32(SCORE_PARTS - 1)) // Int32(SCORE_PARTS)
    qaddr = (
        Int64(q.iterator.toint())
        + Int64(b) * Int64(SQ) * Int64(QP)
        + Int64(h) * Int64(2 * HEAD_DIM)
        + Int64(tidx >> 1) * Int64(4)
    )
    total = Float32(0.0)
    for i in cutlass.range(share, unroll=8):
        row = Int32(load_invariant(Uint32, rows + Int64(part + i * SCORE_PARTS) * Int64(4)))
        row = cutlass.max(cutlass.min(row, SQ - 1), Int32(0))
        w = load_invariant(Uint32, qaddr + Int64(row) * Int64(QP))
        lo = u2f(w << Uint32(16))
        hi = u2f(w & Uint32(0xFFFF0000))
        total = total + Float32(cutlass.select_((tidx & 1) == 0, lo, hi))
    out = (
        Int64(q_sums.iterator.toint())
        + ((Int64(b) * Int64(SCORE_PARTS) + Int64(part)) * Int64(H) + Int64(h))
        * Int64(HEAD_DIM * 4)
        + Int64(tidx) * Int64(4)
    )
    cute.arch.store(gptr(Float32, out), total)


@cute.jit
def _group_max(parts: list, c: Int32) -> Float32:
    """Return the maximum over the heads of the sums over the 16 lanes c of a row (parts: the lane's partial product
    per head). A power-of-two group up to 16 heads reduce-scatters: each step halves the heads a lane holds, with the
    bits of the butterfly sum."""
    G = len(parts)
    if cutlass.const_expr((G & (G - 1)) != 0 or G > 16):
        best = Float32(-3.0e38)
        for i in cutlass.range_constexpr(G):
            part = parts[i]
            for o in (8, 4, 2, 1):
                part = part + cute.arch.shuffle_sync_bfly(part, offset=Int32(o))
            best = cute.arch.fmax(best, part)
        return best
    vals = list(parts)
    used = []
    for o in (8, 4, 2, 1):
        if cutlass.const_expr(len(vals) > 1):
            half = len(vals) // 2
            up = (c & Int32(o)) != Int32(0)
            nxt = []
            for i in cutlass.range_constexpr(half):
                send = cutlass.select_(up, vals[i], vals[i + half])
                keep = cutlass.select_(up, vals[i + half], vals[i])
                nxt.append(
                    Float32(keep) + cute.arch.shuffle_sync_bfly(Float32(send), offset=Int32(o))
                )
            vals = nxt
            used.append(o)
        else:
            vals[0] = vals[0] + cute.arch.shuffle_sync_bfly(vals[0], offset=Int32(o))
    best = vals[0]
    for t in cutlass.range_constexpr(len(used)):
        best = cute.arch.fmax(best, cute.arch.shuffle_sync_bfly(best, offset=Int32(used[t])))
    return best


@cute.kernel
def q_mean_kernel(q_sums: cute.Tensor, nrows: Int32):
    """Reduce the SCORE_PARTS sums of q_sum_kernel of a (batch element, Q head) to the mean sampled row over
    sqrt(128), in part 0: grid (B, H), thread t channel t."""
    tidx, _, _ = cute.arch.thread_idx()
    b, h, _ = cute.arch.block_idx()
    _, H, _ = cute.arch.grid_dim()
    parts = (
        Int64(q_sums.iterator.toint())
        + (Int64(b) * Int64(SCORE_PARTS) * Int64(H) + Int64(h)) * Int64(HEAD_DIM * 4)
        + Int64(tidx) * Int64(4)
    )
    total = Float32(0.0)
    for p in cutlass.range(SCORE_PARTS, unroll=16):
        total = total + load_invariant(Float32, parts + Int64(p) * Int64(H * HEAD_DIM * 4))
    cute.arch.store(gptr(Float32, parts), total * (Float32(1.0 / HEAD_DIM**0.5) / Float32(nrows)))


@cute.kernel
def k_score_kernel(
    q_sums: cute.Tensor,
    k: cute.Tensor,
    KP: Int32,
    SK: Int32,
    H: Int32,
    scores: cute.Tensor,
    HEAD_GROUPS: cutlass.Constexpr,
):
    """Write the score of every key of every head of k (FP32 [B, HK, SK], HK = H / HEAD_GROUPS): the maximum over the
    Q heads of the group of the key's dot product with the mean sampled row of Q of the head, over sqrt(128).

    * Grid (chunks, HK, B) of 128 threads: CTA (c, g, b) reduces the means of the Q heads of the group of (batch
      element, head of k) bg = b * HK + g (q_sums of q_sum_kernel) to shared memory, then takes the key tiles c,
      c + chunks, ...
    * Thread t reads the 16 bytes t % 16 of keys t // 16, t // 16 + 8, ...: 16 consecutive threads read one row; the
      16 partial products of a key and a Q head meet by shuffles.
    """
    tidx, _, _ = cute.arch.thread_idx()
    chunk, g, b = cute.arch.block_idx()
    chunks, _, _ = cute.arch.grid_dim()
    smem = utils.SmemAllocator()
    mq = Int32(smem.allocate_array(Float32, HEAD_GROUPS * HEAD_DIM, byte_alignment=16).toint())
    HK = H // Int32(HEAD_GROUPS)
    NBK = (SK + Int32(KEY_TILE - 1)) // Int32(KEY_TILE)
    c = tidx & 15
    bg = b * HK + g
    for i in cutlass.range_constexpr(HEAD_GROUPS):
        parts = (
            Int64(q_sums.iterator.toint())
            + (Int64(b) * Int64(SCORE_PARTS) * Int64(H) + Int64(g * HEAD_GROUPS + i))
            * Int64(HEAD_DIM * 4)
            + Int64(tidx) * Int64(4)
        )
        cute.arch.store(
            sptr(Float32, mq + (i * HEAD_DIM + tidx) * 4), load_invariant(Float32, parts)
        )
    cute.arch.sync_threads()
    # the 8 channels of the lane of the means of the group: in registers up to REG_GROUPS heads, else read per key
    mreg = []
    if cutlass.const_expr(HEAD_GROUPS <= REG_GROUPS):
        for i in cutlass.range_constexpr(HEAD_GROUPS):
            mv = load_vector(sptr(Float32, mq + (i * HEAD_DIM + c * 8) * 4, 16), 4)
            mv += load_vector(sptr(Float32, mq + (i * HEAD_DIM + c * 8 + 4) * 4, 16), 4)
            mreg.append(mv)
    j = chunk
    while j < NBK:
        s0 = j * Int32(KEY_TILE)
        nvalid = cutlass.min(Int32(KEY_TILE), SK - s0)
        kaddr = (
            Int64(k.iterator.toint())
            + (Int64(b) * Int64(SK) + Int64(s0)) * Int64(KP)
            + Int64(g) * Int64(2 * HEAD_DIM)
            + Int64(c * 16)
        )
        sbase = Int64(scores.iterator.toint()) + (Int64(bg) * Int64(SK) + Int64(s0)) * Int64(4)
        # the rows of BATCH keys are read first, independent of each other (a key from nvalid on reads the last
        # valid row); fewer with the means in registers
        BATCH = 4 if HEAD_GROUPS > 4 and HEAD_GROUPS <= REG_GROUPS else 8
        for half in cutlass.range_constexpr(KEY_TILE // 8 // BATCH):
            kws = []
            for p in cutlass.range_constexpr(BATCH):
                key = (tidx >> 4) + (half * BATCH + p) * 8
                kws.append(
                    load_invariant(
                        Uint32, kaddr + Int64(cutlass.min(key, nvalid - 1)) * Int64(KP), 4
                    )
                )
            for p in cutlass.range_constexpr(BATCH):
                key = (tidx >> 4) + (half * BATCH + p) * 8
                kv = []
                for e in cutlass.range_constexpr(4):
                    kv += [u2f(kws[p][e] << Uint32(16)), u2f(kws[p][e] & Uint32(0xFFFF0000))]
                dots = []
                for i in cutlass.range_constexpr(HEAD_GROUPS):
                    if cutlass.const_expr(HEAD_GROUPS <= REG_GROUPS):
                        m = mreg[i]
                    else:
                        m = load_vector(sptr(Float32, mq + (i * HEAD_DIM + c * 8) * 4, 16), 4)
                        m += load_vector(sptr(Float32, mq + (i * HEAD_DIM + c * 8 + 4) * 4, 16), 4)
                    part = Float32(0.0)
                    for e in cutlass.range_constexpr(8):
                        part = part + kv[e] * m[e]
                    dots.append(part)
                best = _group_max(dots, c)
                if (c == 0) & (key < nvalid):
                    cute.arch.store(gptr(Float32, sbase + Int64(key) * Int64(4)), best)
        j = j + chunks


def _perm_pitch(SK):
    """Return the entries of a row of perm: SK rounded up to 4, so that every row is 16-byte aligned."""
    return (SK + Int32(3)) // Int32(4) * Int32(4)


@cute.jit
def _key_of(addr: Int64) -> Uint32:
    """Return the order key of the FP32 score at the global address addr: its bits with the sign flipped for a
    non-negative score and all bits flipped for a negative one, so that the unsigned keys order as the scores. The
    padding bits 0xFFFFFFFF of the candidate lists (a NaN, never a score) give key 0, below every score."""
    u = load_invariant(Uint32, addr)
    flip = Uint32(
        cutlass.select_((u >> Uint32(31)) != Uint32(0), Uint32(0xFFFFFFFF), Uint32(0x80000000))
    )
    return u ^ flip


@cute.jit
def _warp_prefix(x: Int32, lane: Int32) -> Int32:
    """Return the inclusive prefix sum of x over the lanes of the warp."""
    s = x
    for o in (1, 2, 4, 8, 16):
        y = cute.arch.shuffle_sync_up(s, offset=o)
        s = s + Int32(cutlass.select_(lane >= o, y, Int32(0)))
    return s


@cute.jit
def _radix_select(
    base: Int64,
    n: Int32,
    hist: Int32,
    tot: Int32,
    words: Int32,
    NT: cutlass.Constexpr,
    STRIDE: cutlass.Constexpr,
):
    """Return (prefix, need) of the n order keys of the scores at base, base + STRIDE, ...: prefix the order key of
    the HOT_KEYS-th highest, need the keys equal to it among the HOT_KEYS highest; with n <= HOT_KEYS (0, HOT_KEYS),
    every key. A radix select of _RADIX_BITS bits a round from the top over a CTA of NT threads, with a histogram per
    warp in shared memory (hist: NT / 32 * _BINS words, tot: _BINS words, words: 2 words)."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx & 31
    warp = tidx >> 5
    WARPS = NT // 32
    prefix = Uint32(0)
    mask = Uint32(0)
    need = Int32(HOT_KEYS)
    if n > Int32(HOT_KEYS):
        for rnd in cutlass.range_constexpr(32 // _RADIX_BITS):
            shift = 32 - _RADIX_BITS * (rnd + 1)
            i = tidx
            while i < WARPS * _BINS:
                cute.arch.store(sptr(Int32, hist + i * 4), Int32(0))
                i = i + Int32(NT)
            cute.arch.sync_threads()
            i = tidx
            while i < n:
                key = _key_of(base + Int64(i) * Int64(STRIDE))
                if (key & mask) == prefix:
                    bin_ = Int32((key >> Uint32(shift)) & Uint32(_BINS - 1))
                    cute.arch.atomic_add(
                        sptr(Int32, hist + (warp * _BINS + bin_) * 4),
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                i = i + Int32(NT)
            cute.arch.sync_threads()
            i = tidx
            while i < _BINS:
                t = Int32(0)
                for w in cutlass.range(WARPS, unroll=8):
                    t = t + cute.arch.load(sptr(Int32, hist + (w * _BINS + i) * 4), Int32)
                cute.arch.store(sptr(Int32, tot + i * 4), t)
                i = i + Int32(NT)
            cute.arch.sync_threads()
            if warp == 0:
                # lane l holds the bins from the top: _BINS - 1 - (l * per) down
                per = _BINS // 32
                own = Int32(0)
                for e in cutlass.range_constexpr(per):
                    own = own + cute.arch.load(
                        sptr(Int32, tot + (_BINS - 1 - (lane * per + e)) * 4), Int32
                    )
                incl = _warp_prefix(own, lane)
                excl = incl - own
                if (excl < need) & (incl >= need):
                    acc = excl
                    found = Int32(-1)
                    left = Int32(0)
                    for e in cutlass.range_constexpr(per):
                        bin_ = Int32(_BINS - 1) - (lane * Int32(per) + Int32(e))
                        cnt = cute.arch.load(sptr(Int32, tot + bin_ * 4), Int32)
                        if (found < 0) & (acc + cnt >= need):
                            found = bin_
                            left = need - acc
                        acc = acc + cnt
                    cute.arch.store(sptr(Int32, words), found)
                    cute.arch.store(sptr(Int32, words + 4), left)
            cute.arch.sync_threads()
            found = cute.arch.load(sptr(Int32, words), Int32)
            need = cute.arch.load(sptr(Int32, words + 4), Int32)
            prefix = prefix | (Uint32(found) << Uint32(shift))
            mask = mask | (Uint32(_BINS - 1) << Uint32(shift))
            cute.arch.sync_threads()
    return prefix, need


@cute.jit
def _block_rank(flag, counts: Int32, slot: Int32, lane: Int32, warp: Int32, NT: cutlass.Constexpr):
    """Return (rank of this thread among the threads of the CTA with flag, in thread order; their count). counts: the
    shared words of slot slot of the per-warp counts (NT / 32 words a slot); the caller syncs before the words are
    written again."""
    WARPS = NT // 32
    bal = Uint32(cute.arch.vote_ballot_sync(flag))
    if lane == 0:
        cute.arch.store(sptr(Int32, counts + (slot * WARPS + warp) * 4), Int32(cute.arch.popc(bal)))
    cute.arch.sync_threads()
    before = Int32(0)
    total = Int32(0)
    for w in cutlass.range(WARPS, unroll=8):
        c = cute.arch.load(sptr(Int32, counts + (slot * WARPS + w) * 4), Int32)
        before = before + Int32(cutlass.select_(w < warp, c, Int32(0)))
        total = total + c
    lt = (Uint32(1) << Uint32(lane)) - Uint32(1)
    return before + Int32(cute.arch.popc(bal & lt)), total


@cute.jit
def _hot_flag(valid, key, prefix, need, ties, counts, lane, warp, NT: cutlass.Constexpr):
    """Return (whether the key is hot, the keys equal to prefix in this pass): above prefix, or equal to it and
    among the first need such keys (ties: those of the earlier passes), in thread order."""
    eq = valid & (key == prefix)
    eq_rank, eq_total = _block_rank(eq, counts, Int32(0), lane, warp, NT)
    return valid & ((key > prefix) | (eq & (ties + eq_rank < need))), eq_total


@cute.kernel
def hot_local_kernel(
    scores: cute.Tensor,
    cands: cute.Tensor,
    perm: cute.Tensor,
    moved: cute.Tensor,
    SK: Int32,
    SPAN: Int32,
):
    """Choose the candidates of a span of keys of a (batch element, head of k): grid (spans, HK, B) of LOCAL_THREADS
    threads, CTA (c, g, b) the keys c * SPAN ... of head bg = b * HK + g (SPAN a multiple of KEY_TILE).

    * The HOT_KEYS keys of highest score of the span (of equal scores the lower index first) go to row (bg, c) of
      cands (int32 [B * HK, spans, HOT_KEYS, 2]: score bits, key) in index order; a span of fewer keys pads its row
      with (0xFFFFFFFF, -1). The hot keys of the head are among the candidates of its spans, in index order.
    * The CTA writes the identity to the perm row of its keys and clears the row masks (moved) of its key tiles;
      hot_final_kernel writes the swaps over them."""
    tidx, _, _ = cute.arch.thread_idx()
    c, g, b = cute.arch.block_idx()
    spans, HK, _ = cute.arch.grid_dim()
    bg = b * HK + g
    lane = tidx & 31
    warp = tidx >> 5
    smem = utils.SmemAllocator()
    hist = Int32(smem.allocate_array(Int32, _LOCAL_WARPS * _BINS, byte_alignment=16).toint())
    tot = Int32(smem.allocate_array(Int32, _BINS, byte_alignment=16).toint())
    words = Int32(smem.allocate_array(Int32, 2 * _LOCAL_WARPS + 8, byte_alignment=16).toint())
    lo = c * SPAN
    n = cutlass.min(SPAN, SK - lo)
    sb = Int64(scores.iterator.toint()) + (Int64(bg) * Int64(SK) + Int64(lo)) * Int64(4)
    pb = Int64(perm.iterator.toint()) + (Int64(bg) * Int64(_perm_pitch(SK)) + Int64(lo)) * Int64(4)
    NBK = (SK + Int32(KEY_TILE - 1)) // Int32(KEY_TILE)
    mb = Int64(moved.iterator.toint()) + (
        Int64(bg) * Int64(NBK) + Int64(lo // Int32(KEY_TILE))
    ) * Int64(16)
    cb = Int64(cands.iterator.toint()) + (Int64(bg) * Int64(spans) + Int64(c)) * Int64(HOT_KEYS * 8)
    i = tidx
    while i < n:
        cute.arch.store(gptr(Int32, pb + Int64(i) * Int64(4)), lo + i)
        i = i + Int32(LOCAL_THREADS)
    i = tidx
    while i < (n + Int32(KEY_TILE - 1)) // Int32(KEY_TILE) * Int32(KEY_TILE // 32):
        cute.arch.store(gptr(Int32, mb + Int64(i) * Int64(4)), Int32(0))
        i = i + Int32(LOCAL_THREADS)
    i = n + tidx
    while i < Int32(HOT_KEYS):
        store_vector(gptr(Int32, cb + Int64(i) * Int64(8), 8), (Int32(-1), Int32(-1)))
        i = i + Int32(LOCAL_THREADS)

    prefix, need = _radix_select(sb, n, hist, tot, words, LOCAL_THREADS, 4)
    counts = words + 8 * 4
    ties = Int32(0)
    taken = Int32(0)
    base = Int32(0)
    while base < n:
        i = base + tidx
        valid = i < n
        key = Uint32(0)
        if valid:
            key = _key_of(sb + Int64(i) * Int64(4))
        hot, eq_total = _hot_flag(valid, key, prefix, need, ties, counts, lane, warp, LOCAL_THREADS)
        rank, total = _block_rank(hot, counts, Int32(1), lane, warp, LOCAL_THREADS)
        if hot:
            u = load_invariant(Uint32, sb + Int64(i) * Int64(4))
            store_vector(gptr(Int32, cb + Int64(taken + rank) * Int64(8), 8), (Int32(u), lo + i))
        ties = ties + eq_total
        taken = taken + total
        cute.arch.sync_threads()
        base = base + Int32(LOCAL_THREADS)


@cute.kernel
def hot_final_kernel(
    cands: cute.Tensor,
    perm: cute.Tensor,
    moved: cute.Tensor,
    pairs: cute.Tensor,
    npairs: cute.Tensor,
    SK: Int32,
    SPANS: Int32,
):
    """Choose the hot keys of a (batch element, head of k) from the candidates of its spans (hot_local_kernel) and
    write the swaps over the identity of its perm row, the row masks of the swapped keys (moved, int32 [B, HK, NBK,
    KEY_TILE / 32]: bit r % 32 of word r // 32 of a tile) and its swap pairs (module docstring); one CTA of
    SELECT_THREADS threads per (batch element, head of k), grid B * HK.

    * The HOT_KEYS-th highest score of the candidates comes from the radix select of _radix_select; the candidates are
      in index order, so of the candidates equal to it the first in order are the lowest indices.
    * A pass over the candidates ranks the hot keys outside tile T by ballots and lists them in shared memory, and
      marks the hot keys of T; a pass over T lists its keys that are not hot."""
    tidx, _, _ = cute.arch.thread_idx()
    bg, _, _ = cute.arch.block_idx()
    lane = tidx & 31
    warp = tidx >> 5
    smem = utils.SmemAllocator()
    hist = Int32(smem.allocate_array(Int32, _WARPS * _BINS, byte_alignment=16).toint())
    tot = Int32(smem.allocate_array(Int32, _BINS, byte_alignment=16).toint())
    words = Int32(smem.allocate_array(Int32, 2 * _WARPS + 8, byte_alignment=16).toint())
    holes = Int32(smem.allocate_array(Int32, HOT_KEYS, byte_alignment=16).toint())
    disp = Int32(smem.allocate_array(Int32, HOT_KEYS, byte_alignment=16).toint())
    in_t = Int32(smem.allocate_array(Int32, HOT_KEYS, byte_alignment=16).toint())
    n = SPANS * Int32(HOT_KEYS)
    cb = Int64(cands.iterator.toint()) + Int64(bg) * Int64(n) * Int64(8)
    pb = Int64(perm.iterator.toint()) + Int64(bg) * Int64(_perm_pitch(SK)) * Int64(4)
    NBK = (SK + Int32(KEY_TILE - 1)) // Int32(KEY_TILE)
    mb = Int64(moved.iterator.toint()) + Int64(bg) * Int64(NBK) * Int64(KEY_TILE // 8)
    if tidx < Int32(HOT_KEYS):
        cute.arch.store(sptr(Int32, in_t + tidx * 4), Int32(0))

    prefix, need = _radix_select(cb, n, hist, tot, words, SELECT_THREADS, 8)
    counts = words + 8 * 4
    T = SK // Int32(KEY_TILE) - Int32(1)
    t0 = T * Int32(KEY_TILE)
    t1 = t0 + Int32(KEY_TILE)
    ties = Int32(0)
    nholes = Int32(0)
    base = Int32(0)
    while base < n:
        i = base + tidx
        valid = i < n
        key = Uint32(0)
        idx = Int32(-1)
        if valid:
            key = _key_of(cb + Int64(i) * Int64(8))
            idx = load_invariant(Int32, cb + Int64(i) * Int64(8) + Int64(4))
        hot, eq_total = _hot_flag(
            valid, key, prefix, need, ties, counts, lane, warp, SELECT_THREADS
        )
        inside = (idx >= t0) & (idx < t1)
        is_hole = hot & ((idx < t0) | (idx >= t1))
        h_rank, h_total = _block_rank(is_hole, counts, Int32(1), lane, warp, SELECT_THREADS)
        if is_hole:
            cute.arch.store(sptr(Int32, holes + (nholes + h_rank) * 4), idx)
        if hot & inside:
            cute.arch.store(sptr(Int32, in_t + (idx - t0) * 4), Int32(1))
        ties = ties + eq_total
        nholes = nholes + h_total
        cute.arch.sync_threads()
        base = base + Int32(SELECT_THREADS)

    # the keys of T that are not hot, in index order (the marks are ordered by the last barrier)
    mark = cute.arch.load(sptr(Int32, in_t + cutlass.min(tidx, Int32(HOT_KEYS - 1)) * 4), Int32)
    cold = (tidx < Int32(HOT_KEYS)) & (mark == Int32(0))
    d_rank, ndisp = _block_rank(cold, counts, Int32(0), lane, warp, SELECT_THREADS)
    if cold:
        cute.arch.store(sptr(Int32, disp + d_rank * 4), t0 + tidx)
    cute.arch.sync_threads()
    np_ = cutlass.min(nholes, ndisp)
    if tidx < np_:
        a = cute.arch.load(sptr(Int32, holes + tidx * 4), Int32)
        d = cute.arch.load(sptr(Int32, disp + tidx * 4), Int32)
        cute.arch.store(gptr(Int32, pb + Int64(a) * Int64(4)), d)
        cute.arch.store(gptr(Int32, pb + Int64(d) * Int64(4)), a)
        # bit r % 32 of word r // 32 of the masks of the head: the masks of a tile are its KEY_TILE / 32 words
        cute.arch.atomic_or(
            gptr(Int32, mb + Int64(a >> 5) * Int64(4)),
            Int32(1) << (a & 31),
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_or(
            gptr(Int32, mb + Int64(d >> 5) * Int64(4)),
            Int32(1) << (d & 31),
            sem="relaxed",
            scope="gpu",
        )
        pa = Int64(pairs.iterator.toint()) + (Int64(bg) * Int64(HOT_KEYS) + Int64(tidx)) * Int64(8)
        store_vector(gptr(Int32, pa, 8), (a, d))
    if tidx == 0:
        cute.arch.store(gptr(Int32, Int64(npairs.iterator.toint()) + Int64(bg) * Int64(4)), np_)


@cute.kernel
def k_swap_kernel(
    k4: cute.Tensor,
    k_sf: cute.Tensor,
    pairs: cute.Tensor,
    npairs: cute.Tensor,
    SK: Int32,
    H: Int32,
    NBK: Int32,
    ROW_BYTES: cutlass.Constexpr,
    ATOMS: cutlass.Constexpr,
    HEAD_GROUPS: cutlass.Constexpr,
):
    """Swap the K' rows (k4, ROW_BYTES bytes) and their UE4M3 / UE8M0 scale words (k_sf, one 32-bit word per row and
    512-byte atom) of the pairs of hot_final_kernel in place: grid (B * H, SWAP_SPLIT) of 128 threads, CTA (bh, y) the
    pairs y * 4 + w, (y + SWAP_SPLIT) * 4 + w, ... of (batch element, Q head) bh of the operands in its warps w;
    lane l < ROW_BYTES / 16 the 16 bytes l of the rows and lane 16 + a the word of atom a. Row r of tile t has its
    word of atom a at byte ((t * ATOMS + a) * 512 + (r % 32) * 16 + (r // 32) * 4) of the scale factors of its head."""
    tidx, _, _ = cute.arch.thread_idx()
    bh, y, _ = cute.arch.block_idx()
    _, ny, _ = cute.arch.grid_dim()
    lane = tidx & 31
    warp = tidx >> 5
    b = bh // H
    h = bh - b * H
    bg = b * (H // Int32(HEAD_GROUPS)) + h // Int32(HEAD_GROUPS)
    n = load_invariant(Int32, Int64(npairs.iterator.toint()) + Int64(bg) * Int64(4))
    kb = Int64(k4.iterator.toint())
    fb = Int64(k_sf.iterator.toint()) + Int64(bh) * Int64(NBK) * Int64(ATOMS * 512)
    p = y * Int32(4) + warp
    while p < n:
        pr = load_vector(
            gptr(
                Int32,
                Int64(pairs.iterator.toint()) + (Int64(bg) * Int64(HOT_KEYS) + Int64(p)) * Int64(8),
                8,
            ),
            2,
        )
        a = pr[0]
        d = pr[1]
        if lane < ROW_BYTES // 16:
            ra = (
                kb
                + ((Int64(b) * Int64(SK) + Int64(a)) * Int64(H) + Int64(h)) * Int64(ROW_BYTES)
                + Int64(lane * 16)
            )
            rd = (
                kb
                + ((Int64(b) * Int64(SK) + Int64(d)) * Int64(H) + Int64(h)) * Int64(ROW_BYTES)
                + Int64(lane * 16)
            )
            xa = load_vector(gptr(Uint32, ra, 16), 4)
            xd = load_vector(gptr(Uint32, rd, 16), 4)
            store_vector(gptr(Uint32, ra, 16), xd)
            store_vector(gptr(Uint32, rd, 16), xa)
        if (lane >= 16) & (lane < 16 + ATOMS):
            at = lane - 16
            ta = a // Int32(KEY_TILE)
            td = d // Int32(KEY_TILE)
            ra_ = a - ta * Int32(KEY_TILE)
            rd_ = d - td * Int32(KEY_TILE)
            wa = (
                fb + (Int64(ta) * ATOMS + Int64(at)) * 512 + Int64((ra_ & 31) * 16 + (ra_ >> 5) * 4)
            )
            wd = (
                fb + (Int64(td) * ATOMS + Int64(at)) * 512 + Int64((rd_ & 31) * 16 + (rd_ >> 5) * 4)
            )
            va = cute.arch.load(gptr(Uint32, wa), Uint32)
            vd = cute.arch.load(gptr(Uint32, wd), Uint32)
            cute.arch.store(gptr(Uint32, wa), vd)
            cute.arch.store(gptr(Uint32, wd), va)
        p = p + ny * Int32(4)
