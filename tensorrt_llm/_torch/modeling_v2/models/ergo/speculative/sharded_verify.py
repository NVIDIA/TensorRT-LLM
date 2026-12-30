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
"""Verify temperature-only TP8 blocks on vocabulary shards. Tile peaks, split statistics,
drafted-token probabilities and residual masses decide the acceptance in the replicated verifier's
arithmetic order; one round of tile draws (Gumbel-max) emits the next token."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.random import philox

from tensorrt_llm._torch.speculative import logit_edits

from .linear_block_emission import start_program
from .linear_block_verify import (
    _accept_uniforms,
    _invalid_proposal,
    _positive_residual,
    _select_prefix,
)

_ANY_TOKEN = tl.constexpr(logit_edits._ANY_TOKEN)
_LIMIT = tl.constexpr(3.4028234663852886e38)
_FLOAT_MAX = tl.constexpr(3.4028234663852886e38)
_NEG_FLT_MAX = tl.constexpr(-3.4028234663852886e38)
_LO = tl.constexpr(0xFFFFFFFF)
# Philox counter word 1 of the emission's Gumbel noise (the Markov draft's noise uses 1).
_EMIT_STREAM = tl.constexpr(2)

RANKS = 8
VOCAB = 262144
SHARD = VOCAB // RANKS
EDIT_TILE = 8192
THREADS = 512

# Packets per receive-buffer half of each verification exchange, per request of capacity. The
# emission takes two (noisy maximum, column) per 1024-column tile.
STATS_PACKETS = 9 * RANKS * 8
MASS_PACKETS = 8 * 2 + 256 * 8 * 2
EMIT_PACKETS = 2 * VOCAB // 1024


@triton.jit
def _peer(peers, r):
    """Receive buffer of rank ``r`` from the int64 peer table."""
    return tl.load(peers + r).to(tl.uint64).to(tl.pointer_type(tl.int64))


@triton.jit
def _now():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _trap():
    tl.inline_asm_elementwise("trap; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _next_epoch(epoch):
    """The epoch after ``epoch`` within [0, 2^31): never the 0xFF fill's tag -1, and halves keep alternating."""
    return (epoch + 1) & 0x7FFFFFFF


@triton.jit
def _packet(words, epoch):
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    return (tag | words.to(tl.uint32, bitcast=True).to(tl.uint64)).to(tl.int64, bitcast=True)


@triton.jit
def _store_packet(peers, r, offs, packet, mask):
    """Packets at ``offs`` of rank ``r``'s buffer where ``mask``. A weak 8-byte store is not single-copy atomic, so a
    poll could pair the new epoch with the old word; a relaxed system-scope store is."""
    addr = tl.load(peers + r) + offs.to(tl.int64) * 8
    if offs.numel <= 32:
        # Inline PTX runs in every thread holding an element, and every warp holds all of a short vector: the first
        # warp alone stores it (its lanes' copies of one packet coalesce), as tl.store would.
        tl.inline_asm_elementwise(
            "{\n\t.reg .pred p, q;\n\t.reg .u32 t;\n\tmov.u32 t, %tid.x;\n\tsetp.ne.b32 p, $2, 0;\n\t"
            "setp.lt.u32 q, t, 32;\n\tand.pred p, p, q;\n\t@p st.relaxed.sys.global.b64 [$1], $3;\n\t"
            "mov.b32 $0, 0;\n\t}",
            "=r,l,r,l",
            [addr, mask.to(tl.int32), packet],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        tl.inline_asm_elementwise(
            "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t@p st.relaxed.sys.global.b64 [$1], $3;\n\t"
            "mov.b32 $0, 0;\n\t}",
            "=r,l,r,l",
            [addr, mask.to(tl.int32), packet],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _push(peers, offs, words, epoch, mask, RANKS: tl.constexpr):
    """Store int32 ``words`` as packets at ``offs`` of every rank's buffer."""
    pk = _packet(words, epoch)
    for r in tl.static_range(RANKS):
        _store_packet(peers, r, offs, pk, mask)


@triton.jit
def _poll(rx, offs, epoch, mask, timeout):
    """The int32 words at packet offsets ``offs`` of this rank's buffer once all carry ``epoch``;
    traps after ``timeout`` ns if a peer never writes them."""
    got = tl.load(rx + offs, mask=mask, other=0, volatile=True)
    waiting = tl.sum((((got >> 32).to(tl.int32) != epoch) & mask).to(tl.int32))
    start = _now()
    while waiting > 0:
        got = tl.load(rx + offs, mask=mask, other=0, volatile=True)
        waiting = tl.sum((((got >> 32).to(tl.int32) != epoch) & mask).to(tl.int32))
        if waiting > 0:
            if _now() - start > timeout:
                _trap()
    return (got & _LO).to(tl.uint32).to(tl.int32, bitcast=True)


@triton.jit
def _bits(x):
    return x.to(tl.int32, bitcast=True)


@triton.jit
def _float(x):
    return x.to(tl.float32, bitcast=True)


@triton.jit
def _half(ctl, packets):
    """The epoch and the packet offset of the receive-buffer half it owns."""
    epoch = tl.load(ctl, volatile=True)
    return epoch, (epoch & 1).to(tl.int64) * packets


@triton.jit(do_not_specialize=["col0", "slot_count"])
def _shard_edit_rows(
    logits,
    edited,
    slots,
    drafts,
    counts,
    prompt,
    repetition,
    presence,
    frequency,
    active,
    bias_ids,
    bias_values,
    ban_ids,
    ban_valid,
    prefixes,
    tails,
    shift,
    peaks,
    col0,
    slot_count,
    ctl,
    VOCAB: tl.constexpr,
    NCOL: tl.constexpr,
    DRAFT: tl.constexpr,
    BIASES: tl.constexpr,
    RULES: tl.constexpr,
    TAIL: tl.constexpr,
    HISTORY: tl.constexpr,
    TILE: tl.constexpr,
    PDL: tl.constexpr,
):
    """``fused_logit_edits._edit_rows`` on the vocabulary columns ``[col0, col0 + NCOL)``; it also
    opens the step's exchange epoch for the kernels after it."""
    start_program(PDL)
    row = tl.program_id(0)
    if (row == 0) & (tl.program_id(1) == 0):
        tl.store(ctl, _next_epoch(tl.load(ctl)))
    peak_ptr = peaks + row * tl.num_programs(1) + tl.program_id(1)
    start = col0 + tl.program_id(1) * TILE
    tokens = start + tl.arange(0, TILE)
    valid = tokens < VOCAB
    scores = edited + row * NCOL - col0
    x = tl.load(logits + row * NCOL - col0 + tokens, valid, 0.0).to(tl.float32)
    tl.store(scores + tokens, x, valid)

    request = row // (DRAFT + 1)
    row = row % (DRAFT + 1)
    drafts += request * DRAFT
    slot = tl.load(slots + request)
    slot = tl.where(slot < 0, slot + slot_count, slot)
    if (slot < 0) | (slot >= slot_count):
        tl.store(peak_ptr, -float("inf"))
        return

    # A tile owns all operations on its tokens, as in the replicated editor.
    entries = tl.arange(0, BIASES)
    ids = tl.load(bias_ids + slot * BIASES + entries)
    owned = (ids >= start) & (ids < tl.minimum(start + TILE, VOCAB))
    if tl.max(owned.to(tl.int32), 0) != 0:
        values = tl.load(bias_values + slot * BIASES + entries)
        padding = (ids == 0) & (values == 0.0)
        first = tl.min(tl.where(padding, entries, BIASES), 0)
        tl.debug_barrier()
        tl.atomic_add(
            scores + ids,
            values,
            mask=owned & (~padding | (entries == first)),
            sem="relaxed",
            scope="cta",
        )
        tl.debug_barrier()

    if tl.load(active + slot) != 0:
        x = tl.load(scores + tokens, valid, 0.0)
        count = tl.load(counts + slot * VOCAB + tokens, valid, 0)
        for j in tl.static_range(DRAFT):
            draft = tl.load(drafts + j)
            count += ((j < row) & (tokens == draft)).to(tl.int32)
        words = tl.load(prompt + slot * ((VOCAB + 31) // 32) + (tokens >> 5), valid, 0)
        seen_prompt = ((words >> (tokens & 31)) & 1) != 0
        seen = count > 0
        p = tl.load(repetition + slot)
        delta = tl.load(presence + slot) + tl.load(frequency + slot) * count.to(tl.float32)
        repeated = tl.where(x < 0, x * p, x / p)
        y = tl.where(seen | seen_prompt, repeated, x) - tl.where(seen, delta, 0.0)
        y = tl.maximum(y, -_LIMIT, propagate_nan=tl.PropagateNan.ALL)
        y = tl.minimum(y, _LIMIT, propagate_nan=tl.PropagateNan.ALL)
        finite = (x == x) & (tl.abs(x) != float("inf"))
        tl.store(scores + tokens, tl.where(finite, y, x), valid)

    rules = tl.arange(0, RULES)
    tokens = tl.load(ban_ids + slot * RULES + rules)
    live = tl.load(ban_valid + slot * RULES + rules) != 0
    local = live & (tokens >= start) & (tokens < tl.minimum(start + TILE, VOCAB))
    if tl.max(local.to(tl.int32), 0) != 0:
        pos = tl.arange(0, HISTORY)
        idx = pos + row
        old = tl.load(tails + slot * TAIL + idx, idx < TAIL, 0)
        new = tl.load(drafts + (idx - TAIL), (idx >= TAIL) & (pos < TAIL), 0)
        history = tl.where(idx < TAIL, old, new.to(tl.int32))
        rule = tl.load(
            prefixes + (slot * RULES + rules[:, None]) * TAIL + pos[None, :],
            pos[None, :] < TAIL,
            _ANY_TOKEN,
        )
        matches = (rule == _ANY_TOKEN) | (rule == history[None, :])
        hit = local & (tl.min(matches.to(tl.int32), 1) != 0)
        tl.debug_barrier()
        current = tl.load(scores + tokens, hit, 0.0)
        tl.debug_barrier()
        tl.atomic_xchg(
            (scores + tokens).to(tl.pointer_type(tl.int32)),
            tl.full((RULES,), -float("inf"), tl.float32).to(tl.int32, bitcast=True),
            mask=hit & (current == current),
            sem="relaxed",
            scope="cta",
        )

    peak = -float("inf")
    if tl.load(shift + slot) != 0:
        tl.debug_barrier()
        cols = start + tl.arange(0, TILE)
        x = tl.load(scores + cols, cols < VOCAB, -float("inf"))
        peak = tl.max(tl.where(x == x, x, float("inf")), 0)
    tl.store(peak_ptr, peak)


@triton.jit
def _fast_exp(x):
    """``__expf``: ex2.approx.f32 of the rounded product with log2(e)."""
    return tl.inline_asm_elementwise(
        "{\n\t.reg .f32 t;\n\tmul.rn.f32 t, $1, 0f3FB8AA3B;\n\tex2.approx.f32 $0, t;\n\t}",
        "=r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _rebase(big, small, scale):
    # ``big + small * scale``, contracted to one fma as the native kernels compile it.
    return tl.fma(small, scale, big)


@triton.jit
def _combine(am, a_s, ai, bm, bs, bi):
    """combineOnlineSoftmax: rebase the smaller maximum onto the larger; equal maxima keep ``a``."""
    keep_a = am >= bm
    m = tl.where(keep_a, am, bm)
    e = _fast_exp(tl.where(keep_a, bm - am, am - bm))
    s = tl.where(keep_a, _rebase(a_s, bs, e), _rebase(bs, a_s, e))
    i = tl.where(keep_a, ai, bi)
    return m, s, i


@triton.jit
def _merge(am, a_s, ai, bm, bs, bi):
    """mergeOnlineSoftmax: equal maxima keep the lower index."""
    swap = (am == bm) & (bi < ai)
    return _combine(
        tl.where(swap, bm, am),
        tl.where(swap, bs, a_s),
        tl.where(swap, bi, ai),
        tl.where(swap, am, bm),
        tl.where(swap, a_s, bs),
        tl.where(swap, ai, bi),
    )


@triton.jit
def _pairs(m, s, i, N: tl.constexpr):
    """One cub WarpReduceShfl level: lane 2k merges lane 2k + 1, the only lanes lane 0 reads."""
    m0, m1 = tl.split(tl.reshape(m, (N // 2, 2)))
    s0, s1 = tl.split(tl.reshape(s, (N // 2, 2)))
    i0, i1 = tl.split(tl.reshape(i, (N // 2, 2)))
    return _merge(m0, s0, i0, m1, s1, i1)


@triton.jit
def _pick(v, at, N: tl.constexpr):
    """Element ``at`` of an int32 vector."""
    return tl.sum(tl.where(tl.arange(0, N) == at, v, 0), 0)


@triton.jit
def _fold_column(m, s, i, x, j, shift, peak, pad, t_inv, ones, lanes, col0, THREADS: tl.constexpr):
    """One fold iteration of the split statistics over the lanes' column ``j``."""
    x = tl.where(shift, x - peak, x)
    x = tl.where(pad, 0.0, x)
    return _combine(m, s, i, x * t_inv, ones, j * THREADS + lanes + col0)


# A program waits on the programs of its row on every rank: TP8 plans check at init that the whole grid fits on
# a GPU at once.
@triton.jit(do_not_specialize=["region", "rank", "timeout", "dummy"])
def _shard_stats(
    edited,
    peaks,
    temps,
    slots,
    probs,
    peers,
    ctl,
    region,
    rank,
    timeout,
    dummy,
    greedy_threshold,
    CAP: tl.constexpr,
    NTILES: tl.constexpr,
    NCOL: tl.constexpr,
    THREADS: tl.constexpr,
    RANKS: tl.constexpr,
    PDL: tl.constexpr,
    SPR: tl.constexpr = 1,
    PER_SPLIT: tl.constexpr = False,
):
    """Shift, pad and normalize one target row's shard with the native split statistics.

    ``SPR``: native splits in this rank's ``NCOL`` columns, each folded and sent on its own.
    ``PER_SPLIT``: program (row, split) folds and normalizes only its split (grid [rows, SPR]). The
    merge reads every split's packets in the same order, so each split's probabilities are unchanged.
    """
    start_program(PDL)
    row = tl.program_id(0)
    mine = tl.program_id(1)
    request = row // 9
    rx = _peer(peers, rank)
    epoch, half = _half(ctl, CAP * 9 * RANKS * 8 * SPR)
    base = region + half + row * RANKS * 8 * SPR
    src = tl.arange(0, RANKS)
    one = tl.arange(0, 1)

    # Round 1: the row maximum of the edited logits for rows the editor shifts.
    tiles = tl.arange(0, NTILES)
    local = tl.max(tl.load(peaks + row * NTILES + tiles), 0)
    send = one < 1
    if PER_SPLIT:
        send = send & (mine == 0)
    _push(
        peers,
        base + rank * 8 * SPR + one,
        _bits(tl.zeros((1,), tl.float32) + local),
        epoch,
        send,
        RANKS,
    )
    peak = tl.max(_float(_poll(rx, base + src * 8 * SPR, epoch, src < RANKS, timeout)), 0)
    shift = tl.abs(peak) <= _LIMIT
    pad = tl.load(slots + request) == dummy

    temperature = tl.load(temps + row)
    greedy = temperature <= greedy_threshold
    t_inv = tl.where(
        greedy,
        1.0,
        tl.where(temperature > 0.0, tl.math.div_rn(1.0, temperature), tl.math.div_rn(1.0, 1e-6)),
    )

    # smallBatchSplitStatsKernel: each of 512 threads folds a strided online softmax. The lanes load
    # four of their columns at once and fold them in column order.
    lanes = tl.arange(0, THREADS)
    col0 = rank * NCOL
    SPLIT: tl.constexpr = NCOL // SPR
    W: tl.constexpr = THREADS // 32
    k3 = tl.arange(0, 4)
    quad = tl.arange(0, 4)
    for sp in tl.static_range(SPR if not PER_SPLIT else 1):
        if PER_SPLIT:
            sp = mine
        cbase = col0 + sp * SPLIT
        split_row = edited + row * NCOL + sp * SPLIT
        m = tl.full((THREADS,), _NEG_FLT_MAX, tl.float32)
        s = tl.zeros((THREADS,), tl.float32)
        i = tl.zeros((THREADS,), tl.int32) + cbase
        ones = tl.full((THREADS,), 1.0, tl.float32)
        for j0 in range(0, SPLIT // THREADS, 4):
            tile = tl.load(split_row + (j0 + quad[None, :]) * THREADS + lanes[:, None])
            even, odd = tl.split(tl.reshape(tile, (THREADS, 2, 2)))
            x0, x2 = tl.split(even)
            x1, x3 = tl.split(odd)
            m, s, i = _fold_column(
                m, s, i, x0, j0, shift, peak, pad, t_inv, ones, lanes, cbase, THREADS
            )
            m, s, i = _fold_column(
                m, s, i, x1, j0 + 1, shift, peak, pad, t_inv, ones, lanes, cbase, THREADS
            )
            m, s, i = _fold_column(
                m, s, i, x2, j0 + 2, shift, peak, pad, t_inv, ones, lanes, cbase, THREADS
            )
            m, s, i = _fold_column(
                m, s, i, x3, j0 + 3, shift, peak, pad, t_inv, ones, lanes, cbase, THREADS
            )
        # cub BlockReduce<OnlineSoftmax, 512>: five shuffle levels per warp, then warps in order.
        m, s, i = _pairs(m, s, i, THREADS)
        m, s, i = _pairs(m, s, i, THREADS // 2)
        m, s, i = _pairs(m, s, i, THREADS // 4)
        m, s, i = _pairs(m, s, i, THREADS // 8)
        m, s, i = _pairs(m, s, i, THREADS // 16)
        mb = _bits(m)
        sb = _bits(s)
        am = _float(_pick(mb, 0, W))
        a_s = _float(_pick(sb, 0, W))
        ai = _pick(i, 0, W)
        for w in tl.static_range(1, W):
            am, a_s, ai = _merge(
                am, a_s, ai, _float(_pick(mb, w, W)), _float(_pick(sb, w, W)), _pick(i, w, W)
            )
        words = tl.where(k3 == 0, _bits(am), tl.where(k3 == 1, _bits(a_s), ai))
        _push(peers, base + (rank * SPR + sp) * 8 + 4 + k3, words, epoch, k3 < 3, RANKS)

    # Round 2: all split statistics, merged in split order as smallBatchSplitOutputKernel does.
    NSPLIT: tl.constexpr = RANKS * SPR
    split = tl.arange(0, NSPLIT)
    offs = base + split[:, None] * 8 + 4 + k3[None, :]
    stats = _poll(rx, offs, epoch, (split[:, None] < NSPLIT) & (k3[None, :] < 3), timeout)
    sm = tl.sum(tl.where(k3[None, :] == 0, stats, 0), 1)
    ss = tl.sum(tl.where(k3[None, :] == 1, stats, 0), 1)
    si = tl.sum(tl.where(k3[None, :] == 2, stats, 0), 1)
    rm = _float(_pick(sm, 0, NSPLIT))
    rs = _float(_pick(ss, 0, NSPLIT))
    ri = _pick(si, 0, NSPLIT)
    for r in tl.static_range(1, NSPLIT):
        rm, rs, ri = _combine(
            rm,
            rs,
            ri,
            _float(_pick(sm, r, NSPLIT)),
            _float(_pick(ss, r, NSPLIT)),
            _pick(si, r, NSPLIT),
        )
    scale = tl.math.div_rn(1.0, rs)
    first, last = 0, NCOL // THREADS
    if PER_SPLIT:
        first = mine * (SPLIT // THREADS)
        last = first + SPLIT // THREADS
    for j0 in range(first, last, 4):
        for c in tl.static_range(4):
            cols = (j0 + c) * THREADS + lanes
            x = tl.load(edited + row * NCOL + cols)
            x = tl.where(shift, x - peak, x)
            x = tl.where(pad, 0.0, x)
            p = _fast_exp(x * t_inv - rm) * scale
            p = tl.where(greedy, (cols + col0 == ri).to(tl.float32), p)
            tl.store(probs + row * NCOL + cols, p)


@triton.jit
def _proposal_slot(slots, lengths, capacity, request, HAS_LENGTHS: tl.constexpr):
    """linear_slot_verify._proposal_base without the pointer."""
    slot = tl.load(slots + request).to(tl.int64)
    slot = tl.where((slot >= 0) & (slot < capacity), slot, capacity - 1)
    if HAS_LENGTHS:
        length = tl.load(lengths + request)
    else:
        length = tl.full((), 8, tl.int32)
    length = tl.where(slot == capacity - 1, 0, length)
    return slot, length


@triton.jit
def _proposal_row(
    proposals, slot, r, rank, NCOL: tl.constexpr, VOCAB: tl.constexpr, LOCAL: tl.constexpr
):
    """Proposal row ``r`` of ``slot``, addressed by global column: ``[slot, 8, VOCAB]``, or with
    ``LOCAL`` this rank's ``[slot, 8, NCOL]`` columns only."""
    if LOCAL:
        return proposals + (slot * 8 + r) * NCOL - rank * NCOL
    else:
        return proposals + slot * 8 * VOCAB + r * VOCAB


@triton.jit
def _ratios_from(p, q):
    """linear_slot_verify._ratios after its two loads."""
    positions = tl.arange(0, 8)
    lr = tl.where(q > 0.0, libdevice.log(p) - libdevice.log(q), -float("inf"))
    lr = tl.where(
        lr != lr,
        -float("inf"),
        tl.where(lr == -float("inf"), -_FLOAT_MAX, tl.where(lr == float("inf"), _FLOAT_MAX, lr)),
    )
    running = tl.full((), 0.0, tl.float32)
    weights = tl.full((8,), 0.0, tl.float32)
    for i in tl.static_range(8):
        total = running + tl.max(tl.where(positions == i, lr, -float("inf")), 0)
        running = tl.where(total > 0.0, 0.0, total)
        weights = tl.where(positions == i, libdevice.exp(running), weights)
    return weights


@triton.jit
def _exchanged_ratios(rx, base, epoch, request, timeout):
    """The owners' (p, q) packets of one request's eight drafted tokens."""
    positions = tl.arange(0, 8)
    offs = base + (request * 8 + positions) * 2
    p = _float(_poll(rx, offs, epoch, positions < 8, timeout))
    q = _float(_poll(rx, offs + 1, epoch, positions < 8, timeout))
    return p, q


# A program waits on its request's first tiles on every rank: TP8 plans check at init that the whole grid fits
# on a GPU at once; a larger grid claims its items in order (``CLAIM``).
@triton.jit(do_not_specialize=["capacity", "region", "rank", "timeout"])
def _shard_masses(
    probs,
    proposals,
    tokens,
    slots,
    lengths,
    capacity,
    peers,
    ctl,
    region,
    rank,
    timeout,
    CAP: tl.constexpr,
    NCOL: tl.constexpr,
    VOCAB: tl.constexpr,
    RANKS: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    PDL: tl.constexpr,
    LOCAL_PROPOSALS: tl.constexpr = False,
    CLAIM: tl.constexpr = False,
):
    """_slot_masses on this rank's tiles once the owners share the drafted tokens' p and q.

    ``CLAIM``: programs take (request, tile) items in order from ``ctl`` words 6-7, so a grid larger
    than the GPU holds still makes progress; each item's work is unchanged."""
    start_program(PDL)
    if CLAIM:
        # The tile varies fastest, so each request's first tile is taken before its others.
        item = tl.atomic_add(ctl + 6, 1, sem="relaxed", scope="gpu")
        request = item // tl.num_programs(0)
        tile = item % tl.num_programs(0)
    else:
        request = tl.program_id(1)
        tile = tl.program_id(0)
    rx = _peer(peers, rank)
    epoch, half = _half(ctl, CAP * (8 * 2 + 256 * 8 * 2))
    ratio_base = region + half
    mass_base = ratio_base + CAP * 8 * 2
    slot, length = _proposal_slot(slots, lengths, capacity, request, HAS_LENGTHS)
    positions = tl.arange(0, 8)
    tokens += request * 8
    if tile == 0:
        ids = tl.load(tokens + positions)
        safe = tl.minimum(tl.maximum(ids, 0), VOCAB - 1)
        mine = safe // NCOL == rank
        p_own = tl.load(probs + (request * 9 + positions) * NCOL + (safe - rank * NCOL), mask=mine)
        q_own = tl.load(
            _proposal_row(proposals, slot, positions, rank, NCOL, VOCAB, LOCAL_PROPOSALS) + safe,
            mask=mine & (positions < length),
            other=0.0,
        )
        q_own = tl.where(positions < length, q_own, (ids == safe).to(tl.float32))
        offs = ratio_base + (request * 8 + positions) * 2
        _push(peers, offs, _bits(p_own), epoch, mine, RANKS)
        _push(peers, offs + 1, _bits(q_own), epoch, mine, RANKS)
    p_tok, q_tok = _exchanged_ratios(rx, ratio_base, epoch, request, timeout)
    w = _ratios_from(p_tok, q_tok)

    cols = rank * NCOL + tile * 1024 + tl.arange(0, 1024)
    gtile = rank * (NCOL // 1024) + tile
    k2 = tl.arange(0, 2)
    for r in tl.static_range(8):
        prev = 1.0
        if r > 0:
            prev = tl.max(tl.where(positions == r - 1, w, -float("inf")), 0)
        pv = tl.load(probs + (request * 9 + r) * NCOL + (cols - rank * NCOL))
        q = _proposal_row(proposals, slot, r, rank, NCOL, VOCAB, LOCAL_PROPOSALS)
        proposal = tl.load(q + cols, mask=r < length, other=0.0)
        point = (cols == tl.load(tokens + r)).to(tl.float32)
        proposal = tl.where(r < length, proposal, point)
        residual = _positive_residual(pv, proposal, prev)
        mass = tl.sum(residual, 0)
        bad = _invalid_proposal(proposal)
        words = tl.where(k2 == 0, _bits(tl.zeros((2,), tl.float32) + mass), bad)
        _push(
            peers,
            mass_base + ((request * 256 + gtile) * 8 + r) * 2 + k2,
            words,
            epoch,
            k2 < 2,
            RANKS,
        )
    if CLAIM:
        # Every program has claimed once the last one counts itself done: it rearms the counters.
        done = tl.atomic_add(ctl + 7, 1, sem="relaxed", scope="gpu")
        if done == tl.num_programs(0) * tl.num_programs(1) - 1:
            tl.store(ctl + 6, 0)
            tl.store(ctl + 7, 0)


@triton.jit(do_not_specialize=["region", "rank", "timeout"])
def _shard_decision(
    masses,
    invalid,
    peers,
    ctl,
    region,
    rank,
    timeout,
    seed_ptr,
    offset_ptr,
    count,
    selected_weight,
    use_residual,
    CAP: tl.constexpr,
    PDL: tl.constexpr,
):
    """_slot_decision over every rank's tile masses."""
    start_program(PDL)
    request = tl.program_id(1)
    rx = _peer(peers, rank)
    epoch, half = _half(ctl, CAP * (8 * 2 + 256 * 8 * 2))
    ratio_base = region + half
    mass_base = ratio_base + CAP * 8 * 2
    p_tok, q_tok = _exchanged_ratios(rx, ratio_base, epoch, request, timeout)
    w = _ratios_from(p_tok, q_tok)
    j = tl.arange(0, 8)
    tiles = tl.arange(0, 256)
    index = (request * 256 + tiles[:, None]) * 8 + j[None, :]
    every = tiles[:, None] < 256
    tl.store(masses + index, _float(_poll(rx, mass_base + index * 2, epoch, every, timeout)))
    tl.store(invalid + index, _poll(rx, mass_base + index * 2 + 1, epoch, every, timeout))
    tl.debug_barrier()
    # The replicated reduction over the same [256, 8] layout.
    mass = tl.sum(tl.load(masses + index), 0)
    bad = tl.max(tl.load(invalid + index), 0)
    _, accepted, keep = _select_prefix(
        w, mass, bad, _accept_uniforms(seed_ptr + request, offset_ptr + request)
    )
    selected = tl.max(tl.where(j == accepted - 1, w, 0.0), 0)
    tl.store(count + request, accepted + 1)
    tl.store(selected_weight + request, tl.where(accepted == 0, 1.0, selected))
    tl.store(use_residual + request, keep)


@triton.jit
def _gumbel(x):
    """-log(-log(u)) for u = (x + 1/2) / 2^32 (``x`` uint32), accurate in both tails of u."""
    upper = (x >> 31) != 0
    t = tl.where(upper, ~x, x).to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
    return -libdevice.log(tl.where(upper, -libdevice.log1p(-t), -libdevice.log(t)))


@triton.jit(do_not_specialize=["capacity", "region", "rank"])
def _shard_emission_draw(
    probs,
    proposals,
    tokens,
    slots,
    lengths,
    capacity,
    count,
    selected_weight,
    use_residual,
    seed,
    offset,
    peers,
    ctl,
    region,
    rank,
    CAP: tl.constexpr,
    NCOL: tl.constexpr,
    VOCAB: tl.constexpr,
    RANKS: tl.constexpr,
    TILES: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    PDL: tl.constexpr,
    LOCAL_PROPOSALS: tl.constexpr = False,
):
    """_slot_emission's weights on this rank's tile, drawn by Gumbel-max: the tile sends every rank
    its largest log-weight plus noise and that column (lowest on ties)."""
    start_program(PDL)
    request = tl.program_id(1)
    tile = tl.program_id(0)
    epoch, half = _half(ctl, CAP * 2 * RANKS * TILES)
    base = region + half + request * 2 * RANKS * TILES
    slot, length = _proposal_slot(slots, lengths, capacity, request, HAS_LENGTHS)
    row = tl.load(count + request) - 1
    take = tl.load(use_residual + request) != 0
    cols = rank * NCOL + tile * 1024 + tl.arange(0, 1024)
    p = tl.load(probs + (request * 9 + row) * NCOL + (cols - rank * NCOL))
    src = tl.minimum(row, 7)
    proposal = tl.load(
        _proposal_row(proposals, slot, src, rank, NCOL, VOCAB, LOCAL_PROPOSALS) + cols,
        mask=take & (row < length),
        other=0.0,
    )
    proposal = tl.where(
        row < length, proposal, (cols == tl.load(tokens + request * 8 + src)).to(tl.float32)
    )
    residual = _positive_residual(p, proposal, tl.load(selected_weight + request))
    weight = tl.where(take, residual, p)
    # One Philox block per four columns, keyed by the request's acceptance-slot RNG state.
    groups = (rank * NCOL + tile * 1024) // 4 + tl.arange(0, 256)
    off = tl.load(offset + request)
    zero = tl.zeros((256,), tl.uint32)
    r0, r1, r2, r3 = philox(
        tl.load(seed + request),
        groups.to(tl.uint32),
        zero + _EMIT_STREAM,
        zero + (off & _LO).to(tl.uint32),
        zero + ((off >> 32) & _LO).to(tl.uint32),
    )
    noise = _gumbel(tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (1024,)))
    score = libdevice.log(weight) + noise
    score = tl.where(score == score, score, float("-inf"))
    best = tl.max(score, 0)
    first = tl.min(tl.where(score == best, cols, VOCAB), 0)
    k2 = tl.arange(0, 2)
    words = tl.where(k2 == 0, _bits(best), first)
    _push(peers, base + 2 * (rank * TILES + tile) + k2, words, epoch, k2 < 2, RANKS)


@triton.jit(do_not_specialize=["region", "rank", "timeout"])
def _emission_place(
    tokens,
    count,
    accepted,
    peers,
    ctl,
    region,
    rank,
    timeout,
    CAP: tl.constexpr,
    VOCAB: tl.constexpr,
    RANKS: tl.constexpr,
    TILES: tl.constexpr,
    PDL: tl.constexpr,
):
    """The emitted token, the largest of every rank's tile draws (lowest column on ties), placed
    after the accepted prefix as ``_place`` does."""
    start_program(PDL)
    request = tl.program_id(0)
    rx = _peer(peers, rank)
    epoch, half = _half(ctl, CAP * 2 * RANKS * TILES)
    base = region + half + request * 2 * RANKS * TILES
    n = tl.arange(0, RANKS * TILES)
    every = n < RANKS * TILES
    best = _float(_poll(rx, base + 2 * n, epoch, every, timeout))
    column = _poll(rx, base + 2 * n + 1, epoch, every, timeout)
    best = tl.where(best == best, best, float("-inf"))
    token = tl.min(tl.where(best == tl.max(best, 0), column, VOCAB), 0)
    token = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
    i = tl.arange(0, 16)
    length = tl.load(count + request) - 1
    prefix = tl.load(tokens + request * 8 + i, mask=i < 8, other=-1)
    out = tl.where(i < length, prefix, tl.where(i == length, token, -1))
    tl.store(accepted + request * 9 + i, out, mask=i < 9)
