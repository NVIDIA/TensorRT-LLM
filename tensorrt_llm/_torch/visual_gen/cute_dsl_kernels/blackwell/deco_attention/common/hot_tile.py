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
"""The hot key tile: with FP8 PV, the 128 highest-score keys of each K/V head move to the last full key tile."""

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32

from ..constants import HEAD_DIM, KEY_TILE
from .expmath import bf16_f32, u2f
from .mem import gptr, load_invariant, load_vector, sptr, store_vector

HOT_KEYS = KEY_TILE
# CTAs that sum the sampled Q rows of a head
SCORE_PARTS = 64
# most Q heads per K/V head whose mean rows the score launch keeps in registers, and in all
REG_GROUPS = 8
# unroll of the head-outer loop of the score launch when HEAD_GROUPS > REG_GROUPS and _transposed_max is false
HEAD_UNROLL = 2
MAX_GROUPS = 64
# largest batch: the batch is a grid coordinate of the hot launches
MAX_BATCH = 65535
SELECT_THREADS = 1024
# CTAs of the K swap launch per (batch, Q head); each warp swaps one pair
SWAP_SPLIT = HOT_KEYS // 4
# threads of a candidate CTA, fewest keys of a span, most spans of a head
LOCAL_THREADS = 512
SPAN_KEYS = 2048
MAX_SPANS = 32
# CTAs of the score launch per SM
SCORE_CTAS_PER_SM = 16
_RADIX_BITS = 8
_BINS = 1 << _RADIX_BITS
_WARPS = SELECT_THREADS // 32
_LOCAL_WARPS = LOCAL_THREADS // 32


class Hot(NamedTuple):
    """The buffers of the hot tile: tensors, or their global addresses."""

    q_sum: object
    score: object
    perm: object
    moved: object
    pairs: object
    npairs: object
    cands: object
    vtiles: object


def hot_tile(SK: int) -> bool:
    """Return whether a call of SK keys can have a hot tile: it needs two full key tiles."""
    return SK >= 2 * HOT_KEYS


def hot_call(lens, B: int, H: int, HK: int, SK: int) -> bool:
    """Return whether a call of B batch elements, H Q heads, HK K/V heads and SK keys has a hot tile."""
    return lens is None and hot_tile(SK) and B <= MAX_BATCH and H // HK <= MAX_GROUPS


def perm_pitch(SK):
    """Return the entries of a perm row: SK rounded up to 4."""
    return (SK + 3) // 4 * 4


def _shapes(B, H, SK) -> Hot:
    """Return the shape of each buffer; every entry is 4 bytes."""
    TK = (SK + KEY_TILE - 1) // KEY_TILE
    return Hot(
        q_sum=(B, SCORE_PARTS, H, HEAD_DIM),
        score=(B, H, SK),
        perm=(B, H, perm_pitch(SK)),
        moved=(B, H, TK, KEY_TILE // 32),
        pairs=(B, H, HOT_KEYS, 2),
        npairs=(B, H),
        cands=(B, H, MAX_SPANS, HOT_KEYS, 2),
        vtiles=(B, TK, H, 4),
    )


def _offsets(B, H, SK) -> tuple[list, object]:
    """Return the byte offset of each buffer in the hot scratch, 16-byte aligned, and the scratch bytes."""
    offsets, end = [], 0
    for shape in _shapes(B, H, SK):
        offsets.append(end)
        n = 4
        for d in shape:
            n = n * d
        end = end + (n + 15) // 16 * 16
    return offsets, end


def hot_buffers(B: int, H: int, SK: int) -> dict:
    """Return the workspace buffer of the hot tile, sized by the Q head count H."""
    return {"hot": (torch.uint8, (_offsets(B, H, SK)[1],))}


def hot_views(buf: torch.Tensor, B: int, H: int, SK: int) -> Hot:
    """Return the buffers of the hot tile as views of its workspace buffer."""
    offsets, _ = _offsets(B, H, SK)
    dtypes = Hot(*(torch.int32,) * 8)._replace(
        q_sum=torch.float32, score=torch.float32, vtiles=torch.float32
    )
    views = []
    for off, shape, dtype in zip(offsets, _shapes(B, H, SK), dtypes):
        n = 1
        for d in shape:
            n *= d
        views.append(buf[off : off + 4 * n].view(dtype).view(shape))
    return Hot(*views)


def hot_addrs(base, B, H, SK) -> Hot:
    """Return the global addresses of the buffers of the hot tile at base (Int64) in a host function."""
    offsets, _ = _offsets(Int64(B), Int64(H), Int64(SK))
    return Hot(*(base + off for off in offsets))


def hot_sizes(B: int, HK: int, SK: int, nsm: int) -> tuple[int, int, int]:
    """Return the score CTAs per K/V head, the spans of a head and the keys of a span."""
    chunks = max(1, min(-(-SK // KEY_TILE), (SCORE_CTAS_PER_SM * nsm + B * HK - 1) // (B * HK)))
    span = max(SPAN_KEYS, -(-SK // MAX_SPANS))
    span = -(-span // KEY_TILE) * KEY_TILE
    return chunks, -(-SK // span), span


class HotShape(NamedTuple):
    """The shape of a call with a hot tile: batch size, Q heads, keys and Q heads per K/V head."""

    B: object
    H: object
    SK: object
    head_groups: object


def launch_q_mean(hot: Hot, shape: HotShape, q, SQ, QP, rows, nrows, stream) -> None:
    """Launch the means of the nrows sampled rows of q (at rows) of each Q head."""
    q_sum_kernel(q, hot.q_sum, SQ, QP, rows, nrows).launch(
        grid=(SCORE_PARTS, shape.B, shape.H), block=(128, 1, 1), stream=stream
    )
    q_mean_kernel(hot.q_sum, nrows).launch(
        grid=(shape.B, shape.H, 1), block=(128, 1, 1), stream=stream
    )


def launch_score(hot: Hot, shape: HotShape, k, KP, chunks, stream) -> None:
    """Launch the scores of the keys."""
    B, H, SK, G = shape
    k_score_kernel(hot.q_sum, k, KP, SK, H, hot.score, G).launch(
        grid=(chunks, H // G, B), block=(128, 1, 1), stream=stream
    )


def launch_select(hot: Hot, shape: HotShape, spans, span, stream) -> None:
    """Launch the select of the hot keys from the scores."""
    B, H, SK, G = shape
    hot_local_kernel(hot.score, hot.cands, hot.perm, hot.moved, SK, span).launch(
        grid=(spans, H // G, B), block=(LOCAL_THREADS, 1, 1), stream=stream
    )
    hot_final_kernel(hot.cands, hot.perm, hot.moved, hot.pairs, hot.npairs, SK, spans).launch(
        grid=(B * (H // G), 1, 1), block=(SELECT_THREADS, 1, 1), stream=stream
    )


def launch_k_swap(hot: Hot, shape: HotShape, k4, k_sf, NBK, row_bytes, atoms, stream) -> None:
    """Launch the swap of the K' rows and scale factors of the moved keys."""
    B, H, SK, G = shape
    k_swap_kernel(k4, k_sf, hot.pairs, hot.npairs, SK, H, NBK, row_bytes, atoms, G).launch(
        grid=(B * H, SWAP_SPLIT, 1), block=(128, 1, 1), stream=stream
    )


@cute.kernel
def q_sum_kernel(
    q: cute.Tensor, q_sums: cute.Tensor, SQ: Int32, QP: Int32, rows: Int64, nrows: Int32
):
    """Sum the sampled rows of q per Q head into SCORE_PARTS partial sums; grid (SCORE_PARTS, B, H)."""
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


def _transposed_max(G: int) -> bool:
    """Return True when _group_max sums the G heads by the lane transpose: G a power of two up to 16."""
    return (G & (G - 1)) == 0 and G <= 16


@cute.jit
def _group_max(parts: list, c: Int32) -> Float32:
    """Return the maximum over the Q heads of the 16-lane sums of the partial products parts."""
    G = len(parts)
    if cutlass.const_expr(not _transposed_max(G)):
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
    """Reduce the partial sums of q_sum_kernel to the mean row over sqrt(128); grid (B, H)."""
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
    """Write the score of every key: the maximum over the Q heads of its group of its dot product with their
    mean rows; grid (chunks, HK, B)."""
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
    # the lane's 8 channels of the means, in registers up to REG_GROUPS heads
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
        # load BATCH key rows before the products; a key past nvalid reads the last valid row
        BATCH = 4 if HEAD_GROUPS > 4 and HEAD_GROUPS <= REG_GROUPS else 8
        if cutlass.const_expr(HEAD_GROUPS > REG_GROUPS and not _transposed_max(HEAD_GROUPS)):
            # a loop over the heads outside the keys: the means of one head are live, and each key keeps its max
            for half in cutlass.range_constexpr(KEY_TILE // 8 // BATCH):
                kv = []
                for p in cutlass.range_constexpr(BATCH):
                    key = (tidx >> 4) + (half * BATCH + p) * 8
                    w = load_invariant(
                        Uint32, kaddr + Int64(cutlass.min(key, nvalid - 1)) * Int64(KP), 4
                    )
                    row = []
                    for e in cutlass.range_constexpr(4):
                        row += [bf16_f32(w[e], 0), bf16_f32(w[e], 1)]
                    kv.append(row)
                best = [Float32(-3.0e38) for _ in range(BATCH)]
                for i in cutlass.range(HEAD_GROUPS, unroll=HEAD_UNROLL):
                    m = load_vector(sptr(Float32, mq + (i * HEAD_DIM + c * 8) * 4, 16), 4)
                    m += load_vector(sptr(Float32, mq + (i * HEAD_DIM + c * 8 + 4) * 4, 16), 4)
                    nxt = []
                    for p in cutlass.range_constexpr(BATCH):
                        part = Float32(0.0)
                        for e in cutlass.range_constexpr(8):
                            part = part + kv[p][e] * m[e]
                        for o in (8, 4, 2, 1):
                            part = part + cute.arch.shuffle_sync_bfly(part, offset=Int32(o))
                        nxt.append(cute.arch.fmax(best[p], part))
                    best = nxt
                for p in cutlass.range_constexpr(BATCH):
                    key = (tidx >> 4) + (half * BATCH + p) * 8
                    if (c == 0) & (key < nvalid):
                        cute.arch.store(gptr(Float32, sbase + Int64(key) * Int64(4)), best[p])
        else:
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
                            m += load_vector(
                                sptr(Float32, mq + (i * HEAD_DIM + c * 8 + 4) * 4, 16), 4
                            )
                        part = Float32(0.0)
                        for e in cutlass.range_constexpr(8):
                            part = part + kv[e] * m[e]
                        dots.append(part)
                    best = _group_max(dots, c)
                    if (c == 0) & (key < nvalid):
                        cute.arch.store(gptr(Float32, sbase + Int64(key) * Int64(4)), best)
        j = j + chunks


@cute.jit
def _key_of(addr: Int64) -> Uint32:
    """Return the unsigned order key of the FP32 score at addr; padding gives 0."""
    u = load_invariant(Uint32, addr)
    flip = Uint32(
        cutlass.select_((u >> Uint32(31)) != Uint32(0), Uint32(0xFFFFFFFF), Uint32(0x80000000))
    )
    return u ^ flip


@cute.jit
def _warp_prefix(x: Int32, lane: Int32) -> Int32:
    """Return the inclusive prefix sum of x over the warp."""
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
    """Return (prefix, need): the order key of the HOT_KEYS-th highest of n scores at base (STRIDE bytes apart),
    and how many keys equal to it are hot."""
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
                # lane l holds bins _BINS - 1 - l * per downward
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
    """Return the rank of this thread among the threads of the CTA with flag, and their count."""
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
    """Return whether the key is hot, and the keys equal to prefix in this pass."""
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
    """Write the HOT_KEYS best candidates of a span of keys, the identity perm and clear row masks;
    grid (spans, HK, B)."""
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
    pb = Int64(perm.iterator.toint()) + (Int64(bg) * Int64(perm_pitch(SK)) + Int64(lo)) * Int64(4)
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
    """Pick the hot keys of a K/V head from its candidates and write the swaps into perm, moved and pairs;
    grid B * HK."""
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
    pb = Int64(perm.iterator.toint()) + Int64(bg) * Int64(perm_pitch(SK)) * Int64(4)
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

    # the keys of the last full tile that are not hot, in index order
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
    """Swap the K' rows and scale factor words of the pairs in place; grid (B * H, SWAP_SPLIT)."""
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
