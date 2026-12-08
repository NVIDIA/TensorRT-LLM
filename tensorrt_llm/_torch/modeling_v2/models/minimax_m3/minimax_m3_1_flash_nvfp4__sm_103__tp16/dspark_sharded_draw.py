# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSpark sampled (ancestral) Markov draw over the vocab-sharded draft logits: no full-vocabulary gather of the base
logits, no replicated bias GEMV.

Same tokens and the same proposal bits as ``markov_sampling.sample_markov_block`` over the gathered logits:

* The draw's unit stays the global 2048-column chunk. Chunk c is drawn by the rank whose shard holds its first
  column (rank r owns chunks [C0, C1)); the columns of its last chunk that sit on rank r + 1 (the halo, < 2048) are
  sent to it once per call, before the chain. The Gumbel noise is keyed by the global column (``_draw_lane`` with the
  global chunk index), so a chunk's key, index, max and sum are the ones the replicated draw computes.
* The bias is computed for this rank's columns only, by a Triton ``tl.dot`` over the same K = 256 row: the same bf16
  values as ``F.linear`` on the drafter's weights; ``ShardedMarkovDraw.self_check`` verifies that at load (the bias, the
  tokens and the proposal bits against ``sample_markov_block``), and the caller declines on every rank if it fails.
* Every chunk's (key, index, max, sum) is posted to every rank (8-byte words carrying the call's tag: no clearing,
  no sentinel); every rank then picks the token from all chunks in chunk order (``tl.argmax``, first maximum) and
  keeps the per-chunk statistics in chunk order, so ``q_k``'s normaliser is reduced exactly as the proposal kernel
  reduces it.
* ``q_k`` is computed on this rank's own shard columns and all-gathered (a copy) into ``draft_probs``.

Launches per call: one halo exchange, K x (pick of the previous token + bias tile, draw), one last pick, the proposal,
the gather and the scatter into the slot rows. Every spin is bounded (trap after ``SPIN_LIMIT`` polls).

Collective: every rank of the TP group builds the workspace at the same point (outside capture) and makes the same
calls in the same order; the call tag is a device counter every rank advances identically.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .ops.markov_sampling import _BLOCK, _PHILOX_TAG, _draw_lane, sample_markov_block

KMAX = 8  # capacity: positions per call
BMAX = 8  # capacity: rows (requests) per call
ENTRY_WORDS = 4  # key, index, max, sum
BIAS_ROWS = 128  # bias tile rows per CTA (the tl.dot shape checked bitwise against cuBLAS)
EMB_ROWS = 16  # the dot's N (rows of emb, zero-padded)
SPIN_LIMIT = int(str(1 << 27))
# One request: one launch per chain position (bias tiles + the chunk draw by each chunk's last tile); more requests keep
# two launches (the last tile would draw every row serially).
FUSED_STEP = True
FUSED_STEP_MAX_ROWS = 1
# q push (``qpush=True`` at create): each position's q is computed once its chunk statistics are final (on a side
# stream, beside the next position's step) and stored straight into every rank's staging rows with release flags;
# one collect kernel copies the staged rows into draft_probs. Replaces the end-of-chain proposal + all-gather +
# scatter. Up to PUSH_ROWS rows (requests x positions) per call: one request at K <= 8.
PUSH_ROWS = KMAX
COLLECT_BLOCK = 2048
# Peers per push CTA: positions 0..K-2 (beside the next step: few CTAs) and the last position (on the tail: wide).
PPC_EARLY = 4
PPC_LAST = 1
QPUSH_EARLY = True
# TAIL_NODE_PDL (set by the worker's prebuild before this draw compiles): the main-stream launches (_halo_kernel, each
# position's _step_kernel, _last_pick_kernel) carry the programmatic stream serialization attribute; each kernel runs
# griddepcontrol.wait before its first global access, then releases its own dependents at once (they still wait for it
# to complete before they read). Same arithmetic and exchanges; only the launch overlap changes.
LAUNCH_PDL = [False]
# CLUSTER (``cluster = True``, set the same on every rank; one request with the fused step and SPLIT4): each position's
# step runs as dspark_draw_cluster's CuTe kernel (one 16-CTA cluster per owned chunk, the hand-offs over distributed
# shared memory) instead of ``_step_kernel``; the same tokens, entries, statistics and biased logits.
# CHAIN (``chain = True``, set the same on every rank; one request with the fused step, SPLIT4 and the q push): every
# chain position in one launch (``_chain_kernel``) instead of K step launches, K - 1 side-stream pushes, the last pick
# and the early collect. Same tile arithmetic, so the same tokens and q bits. Taken only when the whole grid fits on
# the device at once (its tiles wait on each other's posts).


def _pdl_kwargs() -> dict:
    return {"USE_PDL": True, "launch_pdl": True} if LAUNCH_PDL[0] else {}


@triton.jit
def _pdl_prologue(USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _trap_if(cond):
    if cond:
        tl.inline_asm_elementwise("trap; mov.u32 $0, $1;", "=r,r", [cond.to(tl.int32)], dtype=tl.int32,
                                  is_pure=False, pack=1)  # fmt: skip


@triton.jit
def _word(tag, bits):
    """One exchange word: the call tag in the high half, 32 value bits in the low half."""
    return (tag.to(tl.int64) << 32) | (bits.to(tl.int64) & 0xFFFFFFFF)


@triton.jit
def _low_bits(word):
    return (word & 0xFFFFFFFF).to(tl.int32)


@triton.jit
def _halo_kernel(
    shard_ptr, win_ptr, peer_ptr, ctr_ptr, rows,
    S: tl.constexpr, WPAD: tl.constexpr, PREFIX: tl.constexpr, HALO: tl.constexpr, HMAX: tl.constexpr,
    HALO_BASE: tl.constexpr, RANK: tl.constexpr, PB: tl.constexpr, SPIN: tl.constexpr, USE_PDL: tl.constexpr = False,
):  # fmt: skip
    """win[rp, :S] = shard[rp]; the first PREFIX columns go to rank - 1's halo; win[rp, S:S+HALO] = rank + 1's."""
    _pdl_prologue(USE_PDL)
    rp = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    seq = tl.load(ctr_ptr)
    par = (seq & 1).to(tl.int64)
    cols = blk * PB + tl.arange(0, PB)
    if PREFIX > 0:
        if blk * PB < PREFIX:
            pm = cols < PREFIX
            v = tl.load(shard_ptr + rp * S + cols, mask=pm, other=0.0).to(tl.float32)
            left = tl.load(peer_ptr + (RANK - 1)).to(tl.pointer_type(tl.int64))
            dst = left + HALO_BASE + (par * rows + rp) * HMAX + cols
            tl.store(dst, _word(seq, v.to(tl.int32, bitcast=True)), mask=pm)
    m = cols < S
    tl.store(win_ptr + rp * WPAD + cols, tl.load(shard_ptr + rp * S + cols, mask=m), mask=m)
    if HALO > 0:
        if blk == 0:
            hc = tl.arange(0, HMAX)
            hm = hc < HALO
            own = tl.load(peer_ptr + RANK).to(tl.pointer_type(tl.int64))
            src = own + HALO_BASE + (par * rows + rp) * HMAX + hc
            w = tl.zeros([HMAX], dtype=tl.int64)
            done = 0
            spins = 0
            while done == 0:
                w = tl.load(src, mask=hm, other=0, volatile=True)
                ok = (~hm) | ((w >> 32).to(tl.int32) == seq)
                done = tl.min(ok.to(tl.int32), 0)
                spins += 1
                _trap_if(spins > SPIN)
            v = _low_bits(w).to(tl.float32, bitcast=True)
            tl.store(win_ptr + rp * WPAD + S + hc, v.to(win_ptr.dtype.element_ty), mask=hm)


@triton.jit
def _poll_pick(
    ent_ptr, seq, par, b, k, num_rows, NC: tl.constexpr, CHUNKS: tl.constexpr, SPIN: tl.constexpr
):
    """Wait for every chunk's entry of (row b, position k) and return (keys, indices, maxes, sums) in chunk order."""
    chunks = tl.arange(0, CHUNKS)
    cm = chunks < NC
    base = ent_ptr + ((par * 8 + k) * num_rows + b) * (CHUNKS * 4)
    wk = tl.zeros([CHUNKS], dtype=tl.int64)
    wi = wk
    wm = wk
    ws = wk
    done = 0
    spins = 0
    while done == 0:
        wk = tl.load(base + chunks * 4 + 0, mask=cm, other=0, volatile=True)
        wi = tl.load(base + chunks * 4 + 1, mask=cm, other=0, volatile=True)
        wm = tl.load(base + chunks * 4 + 2, mask=cm, other=0, volatile=True)
        ws = tl.load(base + chunks * 4 + 3, mask=cm, other=0, volatile=True)
        ok = (~cm) | (((wk >> 32).to(tl.int32) == seq) & ((wi >> 32).to(tl.int32) == seq)
                      & ((wm >> 32).to(tl.int32) == seq) & ((ws >> 32).to(tl.int32) == seq))  # fmt: skip
        done = tl.min(ok.to(tl.int32), 0)
        spins += 1
        _trap_if(spins > SPIN)
    keys = tl.where(cm, _low_bits(wk).to(tl.float32, bitcast=True), float("-inf"))
    idx = _low_bits(wi)
    return (
        keys,
        idx,
        _low_bits(wm).to(tl.float32, bitcast=True),
        _low_bits(ws).to(tl.float32, bitcast=True),
    )


@triton.jit
def _pick_token(ent_ptr, seq, par, b, k, num_rows, token_ptr, max_ptr, sum_ptr, store,
                NUM_POS: tl.constexpr, NC: tl.constexpr, CHUNKS: tl.constexpr, SPIN: tl.constexpr):  # fmt: skip
    """``_pick_kernel(FROM_DRAW)``'s token from the gathered chunk entries; with ``store``, the token and the chunk
    statistics are written where ``sample_markov_block`` keeps them."""
    keys, idx, mx, sm = _poll_pick(ent_ptr, seq, par, b, k, num_rows, NC, CHUNKS, SPIN)
    chunks = tl.arange(0, CHUNKS)
    best = tl.argmax(keys, 0)
    token = tl.sum(tl.where(chunks == best, idx, 0), 0).to(tl.int64)
    if store:
        tl.store(token_ptr + b * NUM_POS + k, token)
        stat = (b * NUM_POS + k) * NC + chunks
        tl.store(max_ptr + stat, mx, mask=chunks < NC)
        tl.store(sum_ptr + stat, sm, mask=chunks < NC)
    return token


@triton.jit(do_not_specialize=["pos"])
def _pick_bias_kernel(
    anchor_ptr, ent_ptr, ctr_ptr, token_ptr, max_ptr, sum_ptr, w1_ptr, w2_ptr, bias_ptr, pos, num_gens,
    num_rows, vocab, WIN_LO: tl.constexpr, WTOT: tl.constexpr, WPAD: tl.constexpr, NUM_POS: tl.constexpr,
    BMAX: tl.constexpr, NC: tl.constexpr, CHUNKS: tl.constexpr, R: tl.constexpr, BN: tl.constexpr,
    EB: tl.constexpr, SPIN: tl.constexpr,
):  # fmt: skip
    """Position ``pos``'s bias on this rank's columns [WIN_LO, WIN_LO + WTOT): the previous token (the anchor at
    pos 0) picked from the exchanged chunk entries, its markov_w1 row, then bias = bf16(w2_rows . w1[prev])."""
    pid = tl.program_id(0)
    seq = tl.load(ctr_ptr)
    par = (seq & 1).to(tl.int64)
    ranks = tl.arange(0, R)
    erows = tl.arange(0, EB)
    emb = tl.zeros([EB, R], dtype=w1_ptr.dtype.element_ty)
    for b in tl.static_range(BMAX):
        if b < num_gens:
            if pos == 0:
                # The anchor: an out-of-vocab one (rejection pads with -1) contributes no bias.
                token = tl.load(anchor_ptr + b).to(tl.int64)
                valid = (token >= 0) & (token < vocab)
                token = tl.where(valid, token, 0)
            else:
                token = _pick_token(ent_ptr, seq, par, b, pos - 1, num_rows, token_ptr, max_ptr, sum_ptr, pid == 0,
                                    NUM_POS, NC, CHUNKS, SPIN)  # fmt: skip
                valid = token >= 0
            row = tl.load(w1_ptr + token * R + ranks, mask=(ranks < R) & valid, other=0.0)
            emb = tl.where(erows[:, None] == b, row[None, :], emb)
    rows = pid * BN + tl.arange(0, BN)
    rmask = (rows < WTOT) & (WIN_LO + rows < vocab)
    w = tl.load(
        w2_ptr + (WIN_LO + rows.to(tl.int64))[:, None] * R + ranks[None, :],
        mask=rmask[:, None],
        other=0.0,
    )
    acc = tl.dot(w, tl.trans(emb))
    out = bias_ptr + erows[None, :].to(tl.int64) * WPAD + rows[:, None]
    tl.store(
        out, acc.to(bias_ptr.dtype.element_ty), mask=rmask[:, None] & (erows[None, :] < num_gens)
    )


@triton.jit
def _draw_chunk_post(win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, seq, par, row,
                     chunk, pos, num_rows, offset_step, padding_slot, vocab, NUM_POS: tl.constexpr,
                     WIN_LO: tl.constexpr, WPAD: tl.constexpr, CHUNKS: tl.constexpr, WORLD: tl.constexpr,
                     BLOCK: tl.constexpr, TAG: tl.constexpr):  # fmt: skip
    """``_draw_kernel``'s body for (row, global chunk), then the chunk's entry posted to every rank."""
    QUARTER: tl.constexpr = BLOCK // 4
    is_padding = tl.load(slot_ptr + row) == padding_slot
    rp = row * NUM_POS + pos
    # Pointers indexed by the global column.
    win_row = win_ptr + rp * WPAD - WIN_LO
    out_row = out_ptr + rp * WPAD - WIN_LO
    bias_row = bias_ptr + row * WPAD - WIN_LO
    inv_t = 1.0 / tl.load(temp_ptr + row)
    offset = tl.load(offset_ptr + row) + pos * offset_step
    lanes = tl.arange(0, QUARTER)
    counter = (chunk * QUARTER + lanes).to(tl.uint32)
    zero = tl.zeros_like(counter)
    r0, r1, r2, r3 = tl.philox(
        tl.load(seed_ptr + row),
        counter,
        tl.full([QUARTER], TAG, tl.uint32),
        zero + (offset & 0xFFFFFFFF).to(tl.uint32),
        zero + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32),
    )
    cols = chunk * BLOCK + lanes
    best_key = tl.full([], float("-inf"), tl.float32)
    best_index = tl.full([], 0, tl.int32)
    run_max = tl.full([], float("-inf"), tl.float32)
    run_sum = tl.full([], 0.0, tl.float32)
    for q in tl.static_range(4):
        bits = r0 if q == 0 else (r1 if q == 1 else (r2 if q == 2 else r3))
        best_key, best_index, run_max, run_sum = _draw_lane(
            win_row, bias_row, out_row, cols + q * QUARTER, vocab, is_padding, inv_t, bits,
            best_key, best_index, run_max, run_sum,
        )  # fmt: skip
    peers = tl.arange(0, WORLD)
    fields = tl.arange(0, 4)
    bits4 = tl.where(fields == 0, best_key.to(tl.int32, bitcast=True),
                     tl.where(fields == 1, best_index,
                              tl.where(fields == 2, run_max.to(tl.int32, bitcast=True),
                                       run_sum.to(tl.int32, bitcast=True))))  # fmt: skip
    words = _word(seq, bits4)
    dst = tl.load(peer_ptr + peers).to(tl.pointer_type(tl.int64))
    slot = ((par * 8 + pos) * num_rows + row) * (CHUNKS * 4) + chunk * 4
    tl.store(dst[:, None] + slot + fields[None, :], tl.broadcast_to(words[None, :], (WORLD, 4)))


@triton.jit(do_not_specialize=["pos"])
def _draw_sharded_kernel(
    win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, ctr_ptr,
    pos, num_rows, offset_step, padding_slot, vocab,
    NUM_POS: tl.constexpr, WIN_LO: tl.constexpr, WPAD: tl.constexpr, PREFIX: tl.constexpr, PB: tl.constexpr,
    C0: tl.constexpr, N_OWNED: tl.constexpr, CHUNKS: tl.constexpr, WORLD: tl.constexpr,
    BLOCK: tl.constexpr, TAG: tl.constexpr,
):  # fmt: skip
    """``_draw_kernel`` over this rank's chunks (program j >= 1: global chunk C0 + j - 1), each chunk's entry posted
    to every rank; program 0 writes the biased logits of the prefix columns (rank - 1's last chunk) for the proposal."""
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    is_padding = tl.load(slot_ptr + row) == padding_slot
    rp = row * NUM_POS + pos
    # Pointers indexed by the global column.
    win_row = win_ptr + rp * WPAD - WIN_LO
    out_row = out_ptr + rp * WPAD - WIN_LO
    bias_row = bias_ptr + row * WPAD - WIN_LO
    if j == 0:
        if PREFIX > 0:
            pcols = WIN_LO + tl.arange(0, PB)
            pmask = pcols < WIN_LO + PREFIX
            pbase = tl.load(win_row + pcols, mask=pmask, other=0.0).to(tl.float32)
            pbase = tl.where(is_padding, 0.0, pbase)
            pbias = tl.load(bias_row + pcols, mask=pmask, other=0.0)
            tl.store(out_row + pcols, pbase + pbias.to(tl.float32), mask=pmask)
    else:
        seq = tl.load(ctr_ptr)
        par = (seq & 1).to(tl.int64)
        _draw_chunk_post(win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, seq, par,
                         row, C0 + j - 1, pos, num_rows, offset_step, padding_slot, vocab, NUM_POS, WIN_LO, WPAD,
                         CHUNKS, WORLD, BLOCK, TAG)  # fmt: skip


@triton.jit
def _post_entry(peer_ptr, seq, par, row, chunk, pos, num_rows, best_key, best_index, run_max, run_sum,
                CHUNKS: tl.constexpr, WORLD: tl.constexpr):  # fmt: skip
    """The chunk's (key, index, max, sum) entry posted to every rank (``_draw_chunk_post``'s tail)."""
    peers = tl.arange(0, WORLD)
    fields = tl.arange(0, 4)
    bits4 = tl.where(fields == 0, best_key.to(tl.int32, bitcast=True),
                     tl.where(fields == 1, best_index,
                              tl.where(fields == 2, run_max.to(tl.int32, bitcast=True),
                                       run_sum.to(tl.int32, bitcast=True))))  # fmt: skip
    words = _word(seq, bits4)
    dst = tl.load(peer_ptr + peers).to(tl.pointer_type(tl.int64))
    slot = ((par * 8 + pos) * num_rows + row) * (CHUNKS * 4) + chunk * 4
    tl.store(dst[:, None] + slot + fields[None, :], tl.broadcast_to(words[None, :], (WORLD, 4)))


@triton.jit
def _draw_quarter(win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, row, chunk, quarter, pos,
                  offset_step, padding_slot, vocab, NUM_POS: tl.constexpr, WIN_LO: tl.constexpr,
                  WPAD: tl.constexpr, BLOCK: tl.constexpr, TAG: tl.constexpr):  # fmt: skip
    """One ``_draw_lane`` iteration of the chunk draw (quarter ``quarter`` of chunk ``chunk``) from a fresh state:
    the quarter's biased logits are stored, and its (key, index, scaled max) returned; the Philox call is the
    chunk's, so the quarter's uniforms are the ones the serial draw uses."""
    QUARTER: tl.constexpr = BLOCK // 4
    is_padding = tl.load(slot_ptr + row) == padding_slot
    rp = row * NUM_POS + pos
    win_row = win_ptr + rp * WPAD - WIN_LO
    out_row = out_ptr + rp * WPAD - WIN_LO
    bias_row = bias_ptr + row * WPAD - WIN_LO
    inv_t = 1.0 / tl.load(temp_ptr + row)
    offset = tl.load(offset_ptr + row) + pos * offset_step
    lanes = tl.arange(0, QUARTER)
    counter = (chunk * QUARTER + lanes).to(tl.uint32)
    zero = tl.zeros_like(counter)
    r0, r1, r2, r3 = tl.philox(
        tl.load(seed_ptr + row),
        counter,
        tl.full([QUARTER], TAG, tl.uint32),
        zero + (offset & 0xFFFFFFFF).to(tl.uint32),
        zero + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32),
    )
    bits = tl.where(quarter == 0, r0, tl.where(quarter == 1, r1, tl.where(quarter == 2, r2, r3)))
    key, index, qmax, _ = _draw_lane(
        win_row, bias_row, out_row, chunk * BLOCK + quarter * QUARTER + lanes, vocab, is_padding, inv_t, bits,
        tl.full([], float("-inf"), tl.float32), tl.full([], 0, tl.int32), tl.full([], float("-inf"), tl.float32),
        tl.full([], 0.0, tl.float32),
    )  # fmt: skip
    return key, index, qmax


@triton.jit
def _combine_quarters(out_ptr, temp_ptr, scr_ptr, row, chunk, pos, nq, vocab, NUM_POS: tl.constexpr,
                      WIN_LO: tl.constexpr, WPAD: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """The serial draw's running (key, index, max, sum) over the chunk's four quarters in order, from each quarter's
    (key, index) and its stored biased logits: the same comparisons and, per quarter, the same
    ``run_sum * exp(run_max - new_max) + sum(exp(scaled - new_max))`` as ``_draw_lane``. A quarter past the
    vocabulary (q >= nq, never drawn) takes key -inf and all-masked logits, exactly what the serial draw sees."""
    QUARTER: tl.constexpr = BLOCK // 4
    rp = row * NUM_POS + pos
    out_row = out_ptr + rp * WPAD - WIN_LO
    inv_t = 1.0 / tl.load(temp_ptr + row)
    lanes = tl.arange(0, QUARTER)
    c0 = chunk * BLOCK + lanes
    # Every quarter's loads first (independent), then the serial state updates.
    m0 = c0 < vocab
    m1 = c0 + QUARTER < vocab
    m2 = c0 + 2 * QUARTER < vocab
    m3 = c0 + 3 * QUARTER < vocab
    x0 = tl.load(out_row + c0, mask=m0, other=0.0)
    x1 = tl.load(out_row + c0 + QUARTER, mask=m1, other=0.0)
    x2 = tl.load(out_row + c0 + 2 * QUARTER, mask=m2, other=0.0)
    x3 = tl.load(out_row + c0 + 3 * QUARTER, mask=m3, other=0.0)
    k0 = tl.load(scr_ptr + 0)
    k1 = tl.where(nq > 1, tl.load(scr_ptr + 3, mask=nq > 1, other=0.0), float("-inf"))
    k2 = tl.where(nq > 2, tl.load(scr_ptr + 6, mask=nq > 2, other=0.0), float("-inf"))
    k3 = tl.where(nq > 3, tl.load(scr_ptr + 9, mask=nq > 3, other=0.0), float("-inf"))
    i0 = tl.load(scr_ptr + 1).to(tl.int32, bitcast=True)
    i1 = tl.load(scr_ptr + 4, mask=nq > 1, other=0.0).to(tl.int32, bitcast=True)
    i2 = tl.load(scr_ptr + 7, mask=nq > 2, other=0.0).to(tl.int32, bitcast=True)
    i3 = tl.load(scr_ptr + 10, mask=nq > 3, other=0.0).to(tl.int32, bitcast=True)
    best_key = tl.full([], float("-inf"), tl.float32)
    best_index = tl.full([], 0, tl.int32)
    run_max = tl.full([], float("-inf"), tl.float32)
    run_sum = tl.full([], 0.0, tl.float32)
    best_key, best_index, run_max, run_sum = _sum_lane(
        x0, m0, inv_t, k0, i0, best_key, best_index, run_max, run_sum
    )
    best_key, best_index, run_max, run_sum = _sum_lane(
        x1, m1, inv_t, k1, i1, best_key, best_index, run_max, run_sum
    )
    best_key, best_index, run_max, run_sum = _sum_lane(
        x2, m2, inv_t, k2, i2, best_key, best_index, run_max, run_sum
    )
    best_key, best_index, run_max, run_sum = _sum_lane(
        x3, m3, inv_t, k3, i3, best_key, best_index, run_max, run_sum
    )
    return best_key, best_index, run_max, run_sum


@triton.jit
def _sum_lane(logits, mask, inv_t, lane_key, lane_index, best_key, best_index, run_max, run_sum):
    """``_draw_lane``'s state update for one quarter given its (key, index) and its stored biased logits (the same
    fp32 values, the same rounded product, the same ``cols < vocab`` mask)."""
    scaled = tl.where(mask, libdevice.mul_rn(logits, inv_t), float("-inf"))
    best_index = tl.where(lane_key > best_key, lane_index, best_index)
    best_key = tl.maximum(best_key, lane_key)
    new_max = tl.maximum(run_max, tl.max(scaled, 0))
    run_sum = run_sum * tl.exp(run_max - new_max) + tl.sum(tl.exp(scaled - new_max), 0)
    return best_key, best_index, new_max, run_sum


@triton.jit(do_not_specialize=["pos"])
def _step_kernel(
    anchor_ptr, ent_ptr, ctr_ptr, token_ptr, max_ptr, sum_ptr, w1_ptr, w2_ptr, bias_ptr, cnt_ptr, win_ptr, out_ptr,
    temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, pos, num_gens, num_rows, offset_step, padding_slot, vocab,
    cntq_ptr, scr_ptr,
    WIN_LO: tl.constexpr, WTOT: tl.constexpr, WPAD: tl.constexpr, PREFIX: tl.constexpr, NPT: tl.constexpr,
    C0: tl.constexpr, NUM_POS: tl.constexpr, BMAX: tl.constexpr, NC: tl.constexpr, CHUNKS: tl.constexpr,
    R: tl.constexpr, BN: tl.constexpr, EB: tl.constexpr, SPIN: tl.constexpr, WORLD: tl.constexpr,
    BLOCK: tl.constexpr, TAG: tl.constexpr, SPLIT4: tl.constexpr, USE_PDL: tl.constexpr = False,
):  # fmt: skip
    """One chain position in one launch. Tile t < NPT: BN prefix columns (bias, then the biased logits the proposal
    reads). Tile t >= NPT: BN columns of owned chunk j = (t - NPT) // (BLOCK // BN); the last tile of a chunk to
    finish (an acq_rel counter) draws the chunk for every row and posts its entries. Every tile first picks the
    previous token from the exchanged entries (the anchor at pos 0) for its markov_w1 row."""
    _pdl_prologue(USE_PDL)
    pid = tl.program_id(0)
    TPC: tl.constexpr = BLOCK // BN
    if pid < NPT:
        r0 = pid * BN
        rlimit = PREFIX
        j = -1
    else:
        j = (pid - NPT) // TPC
        r0 = PREFIX + j * BLOCK + ((pid - NPT) % TPC) * BN
        rlimit = tl.minimum(PREFIX + (j + 1) * BLOCK, WTOT)
    rlimit = tl.minimum(rlimit, vocab - WIN_LO)
    if r0 < rlimit:
        seq = tl.load(ctr_ptr)
        par = (seq & 1).to(tl.int64)
        ranks = tl.arange(0, R)
        erows = tl.arange(0, EB)
        emb = tl.zeros([EB, R], dtype=w1_ptr.dtype.element_ty)
        for b in tl.static_range(BMAX):
            if b < num_gens:
                if pos == 0:
                    # The anchor: an out-of-vocab one (rejection pads with -1) contributes no bias.
                    token = tl.load(anchor_ptr + b).to(tl.int64)
                    valid = (token >= 0) & (token < vocab)
                    token = tl.where(valid, token, 0)
                else:
                    token = _pick_token(ent_ptr, seq, par, b, pos - 1, num_rows, token_ptr, max_ptr, sum_ptr,
                                        pid == 0, NUM_POS, NC, CHUNKS, SPIN)  # fmt: skip
                    valid = token >= 0
                row = tl.load(w1_ptr + token * R + ranks, mask=(ranks < R) & valid, other=0.0)
                emb = tl.where(erows[:, None] == b, row[None, :], emb)
        rows = r0 + tl.arange(0, BN)
        rmask = rows < rlimit
        w = tl.load(w2_ptr + (WIN_LO + rows.to(tl.int64))[:, None] * R + ranks[None, :], mask=rmask[:, None],
                    other=0.0)  # fmt: skip
        bias = tl.dot(w, tl.trans(emb)).to(bias_ptr.dtype.element_ty)
        smask = rmask[:, None] & (erows[None, :] < num_gens)
        tl.store(bias_ptr + erows[None, :].to(tl.int64) * WPAD + rows[:, None], bias, mask=smask)
        if j < 0:
            # Prefix columns: _draw_lane's biased logits (padding rows draw from the bias alone).
            pad = tl.load(slot_ptr + erows, mask=erows < num_gens, other=0) == padding_slot
            rp = erows[None, :].to(tl.int64) * NUM_POS + pos
            base = tl.load(win_ptr + rp * WPAD + rows[:, None], mask=smask, other=0.0).to(
                tl.float32
            )
            base = tl.where(pad[None, :], 0.0, base)
            tl.store(out_ptr + rp * WPAD + rows[:, None], base + bias.to(tl.float32), mask=smask)
        elif SPLIT4:
            # The chunk's draw split over its quarters: the last tile of each quarter draws the quarter (keys,
            # stored biased logits, scaled max); the last quarter to finish combines them in quarter order.
            chunk = C0 + j
            QUARTER: tl.constexpr = BLOCK // 4
            TPQ: tl.constexpr = QUARTER // BN
            nvalid = tl.minimum(BLOCK, vocab - chunk * BLOCK)
            quarter = ((pid - NPT) % TPC) // TPQ
            nq = tl.cdiv(nvalid, QUARTER)
            qtiles = tl.cdiv(tl.minimum(QUARTER, nvalid - quarter * QUARTER), BN)
            tl.debug_barrier()
            arrived = tl.atomic_add(cntq_ptr + j * 4 + quarter, 1, sem="acq_rel")
            if arrived == qtiles - 1:
                tl.store(cntq_ptr + j * 4 + quarter, 0)
                tl.debug_barrier()
                for b in tl.static_range(BMAX):
                    if b < num_gens:
                        key, index, qmax = _draw_quarter(win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr,
                                                         slot_ptr, b, chunk, quarter, pos, offset_step, padding_slot,
                                                         vocab, NUM_POS, WIN_LO, WPAD, BLOCK, TAG)  # fmt: skip
                        scr = scr_ptr + ((j * BMAX + b) * 4 + quarter) * 3
                        tl.store(scr + 0, key)
                        tl.store(scr + 1, index.to(tl.float32, bitcast=True))
                        tl.store(scr + 2, qmax)
                tl.debug_barrier()
                done = tl.atomic_add(cnt_ptr + j, 1, sem="acq_rel")
                if done == nq - 1:
                    tl.store(cnt_ptr + j, 0)
                    tl.debug_barrier()
                    for b in tl.static_range(BMAX):
                        if b < num_gens:
                            bk, bi, rm, rs = _combine_quarters(out_ptr, temp_ptr, scr_ptr + (j * BMAX + b) * 12, b,
                                                               chunk, pos, nq, vocab, NUM_POS, WIN_LO, WPAD,
                                                               BLOCK)  # fmt: skip
                            _post_entry(
                                peer_ptr,
                                seq,
                                par,
                                b,
                                chunk,
                                pos,
                                num_rows,
                                bk,
                                bi,
                                rm,
                                rs,
                                CHUNKS,
                                WORLD,
                            )
        else:
            chunk = C0 + j
            tiles = tl.cdiv(tl.minimum(BLOCK, vocab - chunk * BLOCK), BN)
            tl.debug_barrier()
            arrived = tl.atomic_add(cnt_ptr + j, 1, sem="acq_rel")
            if arrived == tiles - 1:
                tl.store(cnt_ptr + j, 0)
                tl.debug_barrier()
                for b in tl.static_range(BMAX):
                    if b < num_gens:
                        _draw_chunk_post(win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr,
                                         peer_ptr, seq, par, b, chunk, pos, num_rows, offset_step, padding_slot,
                                         vocab, NUM_POS, WIN_LO, WPAD, CHUNKS, WORLD, BLOCK, TAG)  # fmt: skip


@triton.jit
def _chain_tile(
    anchor_ptr, ent_ptr, token_ptr, max_ptr, sum_ptr, w1_ptr, bias_ptr, cnt_ptr, win_ptr, out_ptr, temp_ptr,
    seed_ptr, offset_ptr, slot_ptr, peer_ptr, qpeer_ptr, cntq_ptr, scr_ptr, w, wptr, seq, par, pid, pos, j, rows,
    rmask, num_chunks, num_rows, offset_step, padding_slot, vocab,
    WIN_LO: tl.constexpr, WPAD: tl.constexpr, S: tl.constexpr, NPT: tl.constexpr, C0: tl.constexpr,
    NUM_POS: tl.constexpr, BMAX: tl.constexpr, NC: tl.constexpr, CHUNKS: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, EB: tl.constexpr, SPIN: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr,
    TAG: tl.constexpr, PRELOADED: tl.constexpr,
):  # fmt: skip
    """One chain position of one tile (one request): ``_step_kernel``'s body (SPLIT4) with arrival counters that only
    grow within the call, then q of position ``pos - 1`` on the tile's shard columns pushed to every rank. ``w``: the
    tile's markov_w2 rows when PRELOADED, else loaded here after the pick (an L2 hit after position 0)."""
    ranks = tl.arange(0, R)
    erows = tl.arange(0, EB)
    if pos == 0:
        token = tl.load(anchor_ptr).to(tl.int64)
        valid = (token >= 0) & (token < vocab)
        token = tl.where(valid, token, 0)
    else:
        # Every tile stores the token and the statistics of position pos - 1 (the same bits on every tile): the
        # proposal below reads them back as _proposal_push_kernel does.
        token = _pick_token(ent_ptr, seq, par, 0, pos - 1, num_rows, token_ptr, max_ptr, sum_ptr, True, NUM_POS, NC,
                            CHUNKS, SPIN)  # fmt: skip
        valid = token >= 0
    row = tl.load(w1_ptr + token * R + ranks, mask=(ranks < R) & valid, other=0.0)
    emb = tl.zeros([EB, R], dtype=w1_ptr.dtype.element_ty)
    emb = tl.where(erows[:, None] == 0, row[None, :], emb)
    if not PRELOADED:
        w = tl.load(wptr, mask=rmask[:, None], other=0.0)
    bias = tl.dot(w, tl.trans(emb)).to(bias_ptr.dtype.element_ty)
    smask = rmask[:, None] & (erows[None, :] < 1)
    tl.store(bias_ptr + erows[None, :].to(tl.int64) * WPAD + rows[:, None], bias, mask=smask)
    if j < 0:
        pad = tl.load(slot_ptr + erows, mask=erows < 1, other=0) == padding_slot
        rp = erows[None, :].to(tl.int64) * NUM_POS + pos
        base = tl.load(win_ptr + rp * WPAD + rows[:, None], mask=smask, other=0.0).to(tl.float32)
        base = tl.where(pad[None, :], 0.0, base)
        tl.store(out_ptr + rp * WPAD + rows[:, None], base + bias.to(tl.float32), mask=smask)
    else:
        chunk = C0 + j
        QUARTER: tl.constexpr = BLOCK // 4
        TPQ: tl.constexpr = QUARTER // BN
        TPC: tl.constexpr = BLOCK // BN
        nvalid = tl.minimum(BLOCK, vocab - chunk * BLOCK)
        quarter = ((pid - NPT) % TPC) // TPQ
        nq = tl.cdiv(nvalid, QUARTER)
        qtiles = tl.cdiv(tl.minimum(QUARTER, nvalid - quarter * QUARTER), BN)
        tl.debug_barrier()
        arrived = tl.atomic_add(cntq_ptr + j * 4 + quarter, 1, sem="acq_rel")
        if arrived == (pos + 1) * qtiles - 1:
            if pos == NUM_POS - 1:
                tl.store(cntq_ptr + j * 4 + quarter, 0)
            tl.debug_barrier()
            key, index, qmax = _draw_quarter(win_ptr, out_ptr, bias_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, 0,
                                             chunk, quarter, pos, offset_step, padding_slot, vocab, NUM_POS, WIN_LO,
                                             WPAD, BLOCK, TAG)  # fmt: skip
            scr = scr_ptr + ((j * BMAX + 0) * 4 + quarter) * 3
            tl.store(scr + 0, key)
            tl.store(scr + 1, index.to(tl.float32, bitcast=True))
            tl.store(scr + 2, qmax)
            tl.debug_barrier()
            done = tl.atomic_add(cnt_ptr + j, 1, sem="acq_rel")
            if done == (pos + 1) * nq - 1:
                if pos == NUM_POS - 1:
                    tl.store(cnt_ptr + j, 0)
                tl.debug_barrier()
                bk, bi, rm, rs = _combine_quarters(out_ptr, temp_ptr, scr_ptr + (j * BMAX + 0) * 12, 0, chunk, pos,
                                                   nq, vocab, NUM_POS, WIN_LO, WPAD, BLOCK)  # fmt: skip
                _post_entry(
                    peer_ptr, seq, par, 0, chunk, pos, num_rows, bk, bi, rm, rs, CHUNKS, WORLD
                )
    if pos > 0:
        _chain_push(out_ptr, temp_ptr, max_ptr, sum_ptr, qpeer_ptr, seq, pos - 1, rows, num_chunks, vocab, WPAD, S,
                    NUM_POS, CHUNKS, WIN_LO, WORLD)  # fmt: skip


@triton.jit
def _chain_push(out_ptr, temp_ptr, max_ptr, sum_ptr, qpeer_ptr, seq, pos, rows, num_chunks, vocab,
                WPAD: tl.constexpr, S: tl.constexpr, NUM_POS: tl.constexpr, CHUNKS: tl.constexpr,
                WIN_LO: tl.constexpr, WORLD: tl.constexpr):  # fmt: skip
    """``_proposal_push_kernel``'s q of (request 0, ``pos``) on this tile's shard columns ``rows`` (``rows < S``),
    stored into every rank's staging row: ``_proposal_values``' loads, chunk-order reductions and rounding."""
    tl.debug_barrier()
    row_pos = tl.full([], 0, tl.int64) + pos
    inv_t = 1.0 / tl.load(temp_ptr)
    chunks = tl.arange(0, CHUNKS)
    run_max = tl.load(
        max_ptr + row_pos * num_chunks + chunks, mask=chunks < num_chunks, other=float("-inf")
    )
    run_sum = tl.load(sum_ptr + row_pos * num_chunks + chunks, mask=chunks < num_chunks, other=0.0)
    row_max = tl.max(run_max, 0)
    total = tl.sum(run_sum * tl.exp(run_max - row_max), 0)
    mask = rows < S
    logits = tl.load(out_ptr + row_pos * WPAD + rows, mask=mask, other=0.0, cache_modifier=".cg")
    probs = tl.exp(libdevice.mul_rn(logits, inv_t) - row_max) / total
    words = _word(seq, probs.to(tl.int32, bitcast=True))
    for i in tl.static_range(WORLD):
        dst = tl.load(qpeer_ptr + i).to(tl.pointer_type(tl.int64))
        tl.store(dst + row_pos * vocab + WIN_LO + rows, words, mask=mask)


@triton.jit
def _chain_kernel(
    anchor_ptr, ent_ptr, ctr_ptr, token_ptr, max_ptr, sum_ptr, w1_ptr, w2_ptr, bias_ptr, cnt_ptr, win_ptr, out_ptr,
    temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, qpeer_ptr, num_chunks, num_rows, offset_step, padding_slot,
    vocab, cntq_ptr, scr_ptr,
    WIN_LO: tl.constexpr, WTOT: tl.constexpr, WPAD: tl.constexpr, S: tl.constexpr, PREFIX: tl.constexpr,
    NPT: tl.constexpr, C0: tl.constexpr, NUM_POS: tl.constexpr, BMAX: tl.constexpr, NC: tl.constexpr,
    CHUNKS: tl.constexpr, R: tl.constexpr, BN: tl.constexpr, EB: tl.constexpr, SPIN: tl.constexpr,
    WORLD: tl.constexpr, BLOCK: tl.constexpr, TAG: tl.constexpr, USE_PDL: tl.constexpr = False,
):  # fmt: skip
    """Every chain position of one request in one launch (CHAIN): the tile CTAs of ``_step_kernel`` (SPLIT4) stay
    resident and walk positions 0..NUM_POS-1; a tile picks the previous token from the exchanged entries as soon as
    they carry the call's tag. The tile's markov_w2 rows are loaded before the PDL wait for position 0, and after
    each later pick as ``_step_kernel`` does (an L2 hit by then). After the last position every tile picks the last
    token and pushes its q. Needs the whole grid resident (checked by the caller)."""
    pid = tl.program_id(0)
    TPC: tl.constexpr = BLOCK // BN
    if pid < NPT:
        r0 = pid * BN
        rlimit = PREFIX
        j = -1
    else:
        j = (pid - NPT) // TPC
        r0 = PREFIX + j * BLOCK + ((pid - NPT) % TPC) * BN
        rlimit = tl.minimum(PREFIX + (j + 1) * BLOCK, WTOT)
    rlimit = tl.minimum(rlimit, vocab - WIN_LO)
    rows = r0 + tl.arange(0, BN)
    rmask = rows < rlimit
    ranks = tl.arange(0, R)
    wptr = w2_ptr + (WIN_LO + rows.to(tl.int64))[:, None] * R + ranks[None, :]
    # Masked: an idle tile (r0 >= rlimit) loads nothing.
    w = tl.load(wptr, mask=rmask[:, None], other=0.0)
    _pdl_prologue(USE_PDL)
    if r0 < rlimit:
        seq = tl.load(ctr_ptr)
        par = (seq & 1).to(tl.int64)
        _chain_tile(anchor_ptr, ent_ptr, token_ptr, max_ptr, sum_ptr, w1_ptr, bias_ptr, cnt_ptr, win_ptr, out_ptr,
                    temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, qpeer_ptr, cntq_ptr, scr_ptr, w, wptr, seq,
                    par, pid, 0, j, rows, rmask, num_chunks, num_rows, offset_step, padding_slot, vocab, WIN_LO, WPAD,
                    S, NPT, C0, NUM_POS, BMAX, NC, CHUNKS, R, BN, EB, SPIN, WORLD, BLOCK, TAG, True)  # fmt: skip
        for pos in range(1, NUM_POS):
            _chain_tile(anchor_ptr, ent_ptr, token_ptr, max_ptr, sum_ptr, w1_ptr, bias_ptr, cnt_ptr, win_ptr,
                        out_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, peer_ptr, qpeer_ptr, cntq_ptr, scr_ptr, 0,
                        wptr, seq, par, pid, pos, j, rows, rmask, num_chunks, num_rows, offset_step, padding_slot,
                        vocab, WIN_LO, WPAD, S, NPT, C0, NUM_POS, BMAX, NC, CHUNKS, R, BN, EB, SPIN, WORLD, BLOCK, TAG,
                        False)  # fmt: skip
        # The last position: its token and statistics (every tile, the same bits), then its q.
        _pick_token(ent_ptr, seq, par, 0, NUM_POS - 1, num_rows, token_ptr, max_ptr, sum_ptr, True, NUM_POS, NC,
                    CHUNKS, SPIN)  # fmt: skip
        _chain_push(out_ptr, temp_ptr, max_ptr, sum_ptr, qpeer_ptr, seq, NUM_POS - 1, rows, num_chunks, vocab, WPAD,
                    S, NUM_POS, CHUNKS, WIN_LO, WORLD)  # fmt: skip


@triton.jit
def _last_pick_kernel(ent_ptr, ctr_ptr, token_ptr, max_ptr, sum_ptr, num_rows, NUM_POS: tl.constexpr,
                      NC: tl.constexpr, CHUNKS: tl.constexpr, SPIN: tl.constexpr,
                      USE_PDL: tl.constexpr = False):  # fmt: skip
    _pdl_prologue(USE_PDL)
    b = tl.program_id(0)
    seq = tl.load(ctr_ptr)
    par = (seq & 1).to(tl.int64)
    _pick_token(ent_ptr, seq, par, b, NUM_POS - 1, num_rows, token_ptr, max_ptr, sum_ptr, True, NUM_POS, NC,
                CHUNKS, SPIN)  # fmt: skip


@triton.jit
def _proposal_values(logits_ptr, temp_ptr, max_ptr, sum_ptr, row_pos, blk, num_chunks, num_pos,
                     WPAD: tl.constexpr, S: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """``_proposal_kernel``'s q on this rank's shard columns [blk * BLOCK, (blk + 1) * BLOCK) of row_pos: the same
    loads, the same chunk-order reductions and the same rounding."""
    row = row_pos // num_pos
    inv_t = 1.0 / tl.load(temp_ptr + row)
    chunks = tl.arange(0, CHUNKS)
    run_max = tl.load(
        max_ptr + row_pos * num_chunks + chunks, mask=chunks < num_chunks, other=float("-inf")
    )
    run_sum = tl.load(sum_ptr + row_pos * num_chunks + chunks, mask=chunks < num_chunks, other=0.0)
    row_max = tl.max(run_max, 0)
    total = tl.sum(run_sum * tl.exp(run_max - row_max), 0)
    local = blk * BLOCK + tl.arange(0, BLOCK)
    mask = local < S
    logits = tl.load(logits_ptr + row_pos * WPAD + local, mask=mask, other=0.0)
    probs = tl.exp(libdevice.mul_rn(logits, inv_t) - row_max) / total
    return probs, local, mask


@triton.jit
def _proposal_shard_kernel(
    logits_ptr, temp_ptr, max_ptr, sum_ptr, q_ptr, ctr_ptr, num_chunks, num_pos,
    WPAD: tl.constexpr, S: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """``_proposal_kernel`` on this rank's shard columns [WIN_LO, WIN_LO + S) into q[row_pos, :S]; program (0, 0)
    then advances the call counter (every tag reader of this call has finished: stream order)."""
    row_pos = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    probs, local, mask = _proposal_values(logits_ptr, temp_ptr, max_ptr, sum_ptr, row_pos, blk, num_chunks, num_pos,
                                          WPAD, S, CHUNKS, BLOCK)  # fmt: skip
    tl.store(q_ptr + row_pos * S + local, probs, mask=mask)
    if (row_pos == 0) & (blk == 0):
        _bump(ctr_ptr)


@triton.jit(do_not_specialize=["pos"])
def _proposal_push_kernel(
    logits_ptr, temp_ptr, max_ptr, sum_ptr, ctr_ptr, qpeer_ptr, pos, num_chunks, num_pos, vocab,
    WPAD: tl.constexpr, S: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, WIN_LO: tl.constexpr,
    PPC: tl.constexpr,
):  # fmt: skip
    """Position ``pos``'s q on this rank's shard columns of block ``blk`` (``_proposal_values``), stored into ranks
    [program 2 * PPC, +PPC)'s staging rows at the global columns as 8-byte words {call tag, q bits} (no fence, no flag:
    a reader
    takes a word once it carries the call's tag). Runs once the position's chunk statistics are final (after the
    next position's pick)."""
    row_pos = (tl.program_id(0) * num_pos + pos).to(tl.int64)
    blk = tl.program_id(1)
    peer = tl.program_id(2)
    probs, local, mask = _proposal_values(logits_ptr, temp_ptr, max_ptr, sum_ptr, row_pos, blk, num_chunks, num_pos,
                                          WPAD, S, CHUNKS, BLOCK)  # fmt: skip
    seq = tl.load(ctr_ptr)
    words = _word(seq, probs.to(tl.int32, bitcast=True))
    for i in tl.static_range(PPC):
        dst = tl.load(qpeer_ptr + peer * PPC + i).to(tl.pointer_type(tl.int64))
        tl.store(dst + row_pos * vocab + WIN_LO + local, words, mask=mask)


@triton.jit
def _collect_scatter_kernel(
    qown_ptr, ctr_ptr, done_ptr, slot_ptr, probs_ptr, probs_slot_stride, probs_pos_stride, vocab, num_pos,
    row_lo, num_ctas, BLOCK: tl.constexpr, SPIN: tl.constexpr,
):  # fmt: skip
    """Columns [cb * BLOCK, +BLOCK) of staged row row_pos = row_lo + program 0: wait until every word carries this
    call's tag, then copy the q bits into ``draft_probs[slot, pos]``; the last of the call's ``num_ctas`` CTAs (over
    every launch) advances the call counter."""
    row_pos = (row_lo + tl.program_id(0)).to(tl.int64)
    cb = tl.program_id(1)
    seq = tl.load(ctr_ptr)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    mask = cols < vocab
    src = qown_ptr + row_pos * vocab + cols
    w = tl.zeros([BLOCK], dtype=tl.int64)
    done = 0
    spins = 0
    while done == 0:
        w = tl.load(src, mask=mask, other=0, volatile=True)
        done = tl.min(((~mask) | ((w >> 32).to(tl.int32) == seq)).to(tl.int32), 0)
        spins += 1
        _trap_if(spins > SPIN)
    row = row_pos // num_pos
    dst = tl.load(slot_ptr + row) * probs_slot_stride + (row_pos % num_pos) * probs_pos_stride
    tl.store(probs_ptr + dst + cols, _low_bits(w).to(tl.float32, bitcast=True), mask=mask)
    tl.debug_barrier()
    arrived = tl.atomic_add(done_ptr, 1, sem="acq_rel")
    if arrived == num_ctas - 1:
        tl.store(done_ptr, 0)
        _bump(ctr_ptr)


@triton.jit
def _bump(ctr_ptr):
    seq = tl.load(ctr_ptr)
    tl.store(ctr_ptr, tl.where(seq >= 0x7FFFFFFE, 1, seq + 1))


@triton.jit
def _bump_kernel(ctr_ptr):
    _bump(ctr_ptr)


@triton.jit
def _scatter_kernel(full_ptr, slot_ptr, probs_ptr, probs_slot_stride, probs_pos_stride, vocab, num_pos,
                    BLOCK: tl.constexpr):  # fmt: skip
    row_pos = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < vocab
    row = row_pos // num_pos
    dst = tl.load(slot_ptr + row) * probs_slot_stride + (row_pos % num_pos) * probs_pos_stride
    tl.store(
        probs_ptr + dst + cols, tl.load(full_ptr + row_pos * vocab + cols, mask=mask), mask=mask
    )


def geometry(vocab: int, world: int, rank: int) -> Dict[str, int]:
    """Rank ``rank``'s columns: shard [WIN_LO, WIN_LO + S); owned chunks [C0, C0 + N_OWNED); prefix [WIN_LO, C0 * BLOCK)
    (rank - 1's last chunk); halo [WIN_LO + S, WIN_LO + S + HALO) (rank + 1's columns of this rank's last chunk)."""
    if vocab % world:
        raise ValueError(f"vocab {vocab} does not split over {world} ranks")
    s = vocab // world
    nc = triton.cdiv(vocab, _BLOCK)
    lo = rank * s
    c0 = min(triton.cdiv(lo, _BLOCK), nc)
    c1 = min(triton.cdiv(lo + s, _BLOCK), nc)
    hi = min(c1 * _BLOCK, vocab)
    prefix = min(c0 * _BLOCK, lo + s) - lo
    halo = max(hi - (lo + s), 0)
    wtot = max(hi, lo + s) - lo
    return dict(S=s, NC=nc, WIN_LO=lo, C0=c0, N_OWNED=c1 - c0, PREFIX=prefix, HALO=halo, WTOT=wtot,
                WPAD=triton.cdiv(s + _BLOCK, BIAS_ROWS) * BIAS_ROWS)  # fmt: skip


def push_words(vocab: int) -> int:
    """int64 words of one rank's q-push buffer: the staging rows [PUSH_ROWS][vocab] of {call tag, q bits} words."""
    return PUSH_ROWS * vocab


def workspace_words(vocab: int, world: int) -> Tuple[int, int, int]:
    """(total int64 words, halo region base, chunks padded) of one rank's exchange buffer."""
    chunks = triton.next_power_of_2(triton.cdiv(vocab, _BLOCK))
    entries = 2 * KMAX * BMAX * chunks * ENTRY_WORDS
    halo = 2 * BMAX * KMAX * _BLOCK
    return entries + halo, entries, chunks


class ShardedMarkovDraw:
    """One TP rank's sharded ancestral Markov draw (buffers, exchange workspace, geometry)."""

    def __init__(self, world: int, rank: int, vocab: int, rank_dim: int, own: torch.Tensor,
                 peer_table: torch.Tensor, q_own: Optional[torch.Tensor] = None,
                 q_table: Optional[torch.Tensor] = None):  # fmt: skip
        """``own``: this rank's zeroed int64 exchange buffer (``workspace_words`` words); ``peer_table``: int64 [world],
        every rank's buffer address as this device sees it (own included). ``create`` builds both on the MNNVL
        fabric."""
        self.world = world
        self.rank = rank
        self.vocab = vocab
        self.rank_dim = rank_dim
        self.device = own.device
        self.geo = geometry(vocab, world, rank)
        _, self.halo_base, self.chunks = workspace_words(vocab, world)
        self.own = own
        self.peer_table = peer_table
        self.ctr = torch.ones(1, dtype=torch.int32, device=self.device)
        # q push: this rank's int64 push buffer (``push_words``) and every rank's buffer address; None: off.
        self.q_own = q_own
        self.q_table = q_table
        self.q_done = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._side: Optional[torch.cuda.Stream] = None
        # Split each chunk's draw over its four quarter tiles (fused step only); set the same on every rank.
        self.split4 = False
        # CHAIN: every position in one launch (one request; needs split4 and the q push); set the same on every rank.
        self.chain = False
        self._chain_fit: Optional[bool] = None
        self.chain_info = "not set up"
        # CLUSTER: each position's step as the CuTe cluster kernel (one request, split4, bf16 / fp32 logits).
        self.cluster = False
        self._cluster = None
        # EARLY_POLL (dspark_draw_cluster): positions after the first poll their predecessor's entries without the grid
        # wait. Set with ``cluster``, before the first call.
        self.early_poll = False
        self.cluster_info = "not set up"
        self._cluster_logged = set()
        self._bufs: Dict[Tuple[int, int, torch.dtype], dict] = {}

    @classmethod
    def create(
        cls, mapping, vocab: int, rank_dim: int, device, qpush: bool = False
    ) -> "ShardedMarkovDraw":
        """The TP group's exchange workspace on a multicast-capable NVLink allocation (and with ``qpush`` the q-push
        buffers). Collective, outside capture: every rank calls it at the same point with the same ``qpush``; raises
        on every rank if it fails on any."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sharded Markov draw: set up outside CUDA-graph capture")
        world, rank = mapping.tp_size, mapping.tp_rank
        words, _, _ = workspace_words(vocab, world)
        comm = _get_mnnvl_workspace_comm(mapping)
        use_fabric = os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1" or mapping.is_multi_node()
        error, draw = None, None
        try:
            handle = _make_mnnvl_mcast_buffer(comm, words * 8, mapping, use_fabric)
            peers = [handle.get_uc_buffer(p, (words,), torch.int64, 0) for p in range(world)]
            table = torch.tensor([t.data_ptr() for t in peers], dtype=torch.int64, device=device)
            with torch.inference_mode():
                peers[rank].zero_()
            torch.cuda.synchronize()
            q_own = q_table = qhandle = None
            if qpush:
                qwords = push_words(vocab)
                qhandle = _make_mnnvl_mcast_buffer(comm, qwords * 8, mapping, use_fabric)
                qpeers = [qhandle.get_uc_buffer(p, (qwords,), torch.int64, 0) for p in range(world)]
                q_table = torch.tensor(
                    [t.data_ptr() for t in qpeers], dtype=torch.int64, device=device
                )
                q_own = qpeers[rank]
                with torch.inference_mode():
                    q_own.zero_()
                torch.cuda.synchronize()
            draw = cls(world, rank, vocab, rank_dim, peers[rank], table, q_own, q_table)
            draw._handle = handle
            draw._qhandle = qhandle
        except Exception as exc:  # noqa: BLE001 -- reported to every rank below, then re-raised
            error = exc
        # Also the barrier that keeps any rank from posting into a peer's buffer before the peer zeroed it.
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            raise RuntimeError(
                "sharded Markov draw workspace failed on at least one rank"
            ) from error
        return draw

    def supports(self, logits: torch.Tensor, num_pos: int) -> bool:
        b = logits.shape[0] if logits.dim() == 3 else 0
        return (
            logits.dim() == 3
            and logits.is_cuda
            and logits.shape[-1] == self.geo["S"]
            and 1 <= b <= BMAX
            and 1 <= num_pos <= KMAX
            and logits.shape[1] == num_pos
            and logits.dtype in (torch.bfloat16, torch.float32)
        )

    def self_check(self, markov_w1: torch.Tensor, markov_w2: torch.Tensor, num_pos: int, offset_step: int,
                   gather_fn: Callable[[torch.Tensor], torch.Tensor]) -> Tuple[bool, str]:  # fmt: skip
        """Load-time bitwise probe against ``sample_markov_block`` on this image's Triton and cuBLAS: the same random
        full-vocabulary logits on every rank (a fixed seed), drawn both ways; tokens and ``q`` bits must match, and the
        last position's Triton bias must equal ``F.linear`` over this rank's columns. Collective (every rank makes the
        same draws); outside capture. Returns (ok, detail) for this rank; the caller agrees across ranks."""
        dev = self.device
        g = self.geo
        lo, hi = g["WIN_LO"], g["WIN_LO"] + g["WTOT"]
        bad = []
        cases = ((1, 1.0, 1.0), (1, 0.6, 4.0), (1, 1.3, 0.5), (2, 1.0, 2.0), (1, 1.0, 8.0))
        for t, (b, temp, scale) in enumerate(cases):
            gen = torch.Generator(device=dev).manual_seed(0x5EED + t)
            full = (torch.randn(b, num_pos, self.vocab, generator=gen, device=dev) * scale).to(
                torch.bfloat16
            )
            anchors = torch.randint(0, self.vocab, (b,), generator=gen, device=dev)
            temps = torch.full((b,), temp, dtype=torch.float32, device=dev)
            seeds = torch.randint(0, 2**62, (b,), generator=gen, device=dev, dtype=torch.int64)
            offs = torch.randint(0, 2**40, (b,), generator=gen, device=dev, dtype=torch.int64)
            # CLUSTER: the served slot ids' dtype (int64), so the check covers the kernel variant the graphs launch.
            slots = torch.arange(
                1, b + 1, dtype=torch.int64 if self.cluster else torch.int32, device=dev
            )
            p_ref = torch.zeros(b + 1, num_pos, self.vocab, dtype=torch.float32, device=dev)
            p_new = torch.zeros_like(p_ref)
            ref = sample_markov_block(full, anchors, markov_w1, markov_w2, temps, seeds, offs, offset_step, p_ref,
                                      slots, -1)  # fmt: skip
            shard = full[:, :, self.rank * g["S"] : (self.rank + 1) * g["S"]].contiguous()
            new = self(shard, anchors, markov_w1, markov_w2, temps, seeds, offs, offset_step, p_new, slots, -1,
                       gather_fn)  # fmt: skip
            if not torch.equal(ref, new):
                bad.append(f"case {t}: tokens")
            if not torch.equal(p_ref.view(torch.int32), p_new.view(torch.int32)):
                bad.append(f"case {t}: q bits")
            # The last position's bias rows (the previous token's markov_w1 row times this rank's markov_w2 rows).
            prev = ref[:, num_pos - 2].long() if num_pos > 1 else anchors.long()
            want = torch.nn.functional.linear(markov_w1[prev], markov_w2)[:, lo:hi]
            got = self._buffers(b, num_pos, shard.dtype)["bias"][:, : hi - lo]
            if not torch.equal(want.view(torch.int16), got.view(torch.int16)):
                bad.append(f"case {t}: bias")
        torch.cuda.synchronize()
        return not bad, ", ".join(bad) or f"{len(cases)} cases bitwise"

    def _buffers(self, b: int, k: int, dtype) -> dict:
        key = (b, k, dtype)
        bufs = self._bufs.get(key)
        if bufs is None:
            g, dev = self.geo, self.device
            nc = g["NC"]
            bufs = self._bufs[key] = dict(
                win=torch.zeros(b, k, g["WPAD"], dtype=dtype, device=dev),
                bias=torch.zeros(b, g["WPAD"], dtype=torch.bfloat16, device=dev),
                biased=torch.zeros(b, k, g["WPAD"], dtype=torch.float32, device=dev),
                run_max=torch.zeros(b, k, nc, dtype=torch.float32, device=dev),
                run_sum=torch.zeros(b, k, nc, dtype=torch.float32, device=dev),
                q=torch.zeros(b, k, g["S"], dtype=torch.float32, device=dev),
                counts=torch.zeros(max(g["N_OWNED"], 1), dtype=torch.int32, device=dev),
                qcounts=torch.zeros(max(g["N_OWNED"], 1) * 4, dtype=torch.int32, device=dev),
                qscratch=torch.zeros(
                    max(g["N_OWNED"], 1) * BMAX * 4 * 3, dtype=torch.float32, device=dev
                ),
            )
        return bufs

    def _push(
        self, bufs: dict, temperatures: torch.Tensor, num_gens: int, num_pos: int, pos: int
    ) -> None:
        g = self.geo
        ppc = PPC_LAST if pos == num_pos - 1 else PPC_EARLY
        ppc = ppc if ppc > 0 and self.world % ppc == 0 else self.world
        _proposal_push_kernel[(num_gens, triton.cdiv(g["S"], _BLOCK), self.world // ppc)](
            bufs["biased"], temperatures, bufs["run_max"], bufs["run_sum"], self.ctr, self.q_table, pos, g["NC"],
            num_pos, self.vocab, WPAD=g["WPAD"], S=g["S"], CHUNKS=self.chunks, BLOCK=_BLOCK, WIN_LO=g["WIN_LO"],
            PPC=ppc,
        )  # fmt: skip

    def _collect(
        self, slot_ids, draft_probs, num_pos: int, row_lo: int, n_rows: int, rows: int
    ) -> None:
        sblock = COLLECT_BLOCK
        n_cb = triton.cdiv(self.vocab, sblock)
        _collect_scatter_kernel[(n_rows, n_cb)](
            self.q_own, self.ctr, self.q_done, slot_ids, draft_probs, draft_probs.stride(0), draft_probs.stride(1),
            self.vocab, num_pos, row_lo, rows * n_cb, BLOCK=sblock, SPIN=SPIN_LIMIT,
        )  # fmt: skip

    def _chain_args(self, bufs, anchors, tokens, markov_w1, markov_w2, temperatures, seeds, offsets, slot_ids,
                    offset_step: int, padding_slot: int, num_pos: int):  # fmt: skip
        g = self.geo
        args = (
            anchors, self.own, self.ctr, tokens, bufs["run_max"], bufs["run_sum"], markov_w1, markov_w2, bufs["bias"],
            bufs["counts"], bufs["win"], bufs["biased"], temperatures, seeds, offsets, slot_ids, self.peer_table,
            self.q_table, g["NC"], BMAX, offset_step, padding_slot, self.vocab, bufs["qcounts"], bufs["qscratch"],
        )  # fmt: skip
        kwargs = dict(
            WIN_LO=g["WIN_LO"], WTOT=g["WTOT"], WPAD=g["WPAD"], S=g["S"], PREFIX=g["PREFIX"],
            NPT=triton.cdiv(g["PREFIX"], BIAS_ROWS), C0=g["C0"], NUM_POS=num_pos, BMAX=BMAX, NC=g["NC"],
            CHUNKS=self.chunks, R=self.rank_dim, BN=BIAS_ROWS, EB=EMB_ROWS, SPIN=SPIN_LIMIT, WORLD=self.world,
            BLOCK=_BLOCK, TAG=_PHILOX_TAG, **_pdl_kwargs(),
        )  # fmt: skip
        return args, kwargs

    def _chain_resident(self, args, kwargs, n_step: int) -> bool:
        """Whether ``_chain_kernel``'s whole grid can be resident at once (compiled, not launched): its tiles spin on
        each other's posts, so a tile that cannot start would stall the chain."""
        kw = {k: v for k, v in kwargs.items() if k != "launch_pdl"}
        try:
            ck = _chain_kernel.warmup(*args, grid=(n_step,), **kw)
            getattr(ck, "_init_handles", lambda: None)()
        except Exception as exc:  # noqa: BLE001 -- not taken; the per-position launches run instead
            self.chain_info = f"compile failed: {exc}"
            return False
        props = torch.cuda.get_device_properties(self.device)
        warps = ck.metadata.num_warps
        regs_warp = -(-max(ck.n_regs, 1) * 32 // 256) * 256
        by_regs = getattr(props, "regs_per_multiprocessor", 65536) // (regs_warp * warps)
        smem_sm = getattr(props, "shared_memory_per_multiprocessor", 228 * 1024)
        by_smem = smem_sm // (ck.metadata.shared + 1024) if ck.metadata.shared else 32
        by_threads = getattr(props, "max_threads_per_multi_processor", 2048) // (32 * warps)
        per_sm = min(by_regs, by_smem, by_threads, 32)
        fit = per_sm * props.multi_processor_count >= n_step
        self.chain_info = (
            f"grid {n_step}, {per_sm} CTAs/SM x {props.multi_processor_count} SMs (regs {ck.n_regs}, shared "
            f"{ck.metadata.shared}, spills {ck.n_spills})"
        )
        return fit

    def _cluster_log(self, cluster, *tensors) -> None:
        """Once per process and kind (taken eagerly, taken under capture, declined): whether CLUSTER ran."""
        capturing = torch.cuda.is_current_stream_capturing()
        kind = "declined" if cluster is None else ("captured" if capturing else "eager")
        if kind in self._cluster_logged:
            return
        self._cluster_logged.add(kind)
        from tensorrt_llm.logger import logger

        if cluster is not None:
            logger.info(
                f"[M3 dispatch] SHARDED_DRAW_CLUSTER taken{' in a CUDA graph' if capturing else ''}: each position's "
                f"step as the 16-CTA cluster kernel ({self.cluster_info}) on rank {self.rank}"
            )
        else:
            logger.warning(
                f"SHARDED_DRAW_CLUSTER declined on rank {self.rank} ({self.cluster_info}; dtypes "
                f"{[str(t.dtype) for t in tensors]}, capturing {capturing}): the Triton step runs"
            )

    def _cluster_step(self):
        """CLUSTER's per-position launcher, built on first use (None if this rank's geometry does not fit it)."""
        if self._cluster is None:
            from .dspark_draw_cluster import ClusterDraw

            try:
                self._cluster = ClusterDraw(
                    self.geo, self.vocab, self.world, self.chunks, BMAX, self.rank_dim
                )
                self._cluster.early_poll = bool(self.early_poll)
                g = self.geo
                n_prefix = 1 if g["PREFIX"] else 0
                self.cluster_info = (
                    f"{g['N_OWNED']} chunk clusters + {n_prefix} prefix cluster of 16 CTAs"
                )
                if self.early_poll:
                    self.cluster_info += ", EARLY_POLL on"
            except ValueError as exc:
                self._cluster = False
                self.cluster_info = f"off ({exc})"
        return self._cluster or None

    def __call__(
        self,
        logits: torch.Tensor,
        anchors: torch.Tensor,
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        offset_step: int,
        draft_probs,
        slot_ids: torch.Tensor,
        padding_slot: int,
        gather_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """``sample_markov_block`` over this rank's [B, K, S] shard of the base logits (read only): the int32 [B, K]
        block, the same on every rank; q_k into ``draft_probs[slot_ids, k, :vocab]`` unless it is None."""
        g = self.geo
        num_gens, num_pos, _ = logits.shape
        logits = logits.contiguous()
        bufs = self._buffers(num_gens, num_pos, logits.dtype)
        # A fresh block per call, as sample_markov_block returns (under capture: the graph pool's).
        tokens = torch.empty(num_gens, num_pos, dtype=torch.int32, device=logits.device)
        rows = num_gens * num_pos
        hmax = _BLOCK
        _halo_kernel[(rows, triton.cdiv(g["S"], _BLOCK))](
            logits, bufs["win"], self.peer_table, self.ctr, rows,
            S=g["S"], WPAD=g["WPAD"], PREFIX=g["PREFIX"], HALO=g["HALO"], HMAX=hmax,
            HALO_BASE=self.halo_base, RANK=self.rank, PB=_BLOCK, SPIN=SPIN_LIMIT, **_pdl_kwargs(),
        )  # fmt: skip
        anchors = anchors.contiguous()
        ent = self.own
        n_bias = triton.cdiv(g["WTOT"], BIAS_ROWS)
        npt = triton.cdiv(g["PREFIX"], BIAS_ROWS)
        n_step = npt + g["N_OWNED"] * (_BLOCK // BIAS_ROWS)
        push = draft_probs is not None and self.q_own is not None and rows <= PUSH_ROWS
        main = torch.cuda.current_stream()
        if push and self._side is None:
            self._side = torch.cuda.Stream(device=self.device)
        if self.chain and push and self.split4 and num_gens == 1:
            args, kwargs = self._chain_args(bufs, anchors, tokens, markov_w1, markov_w2, temperatures, seeds, offsets,
                                            slot_ids, offset_step, padding_slot, num_pos)  # fmt: skip
            if self._chain_fit is None and not torch.cuda.is_current_stream_capturing():
                self._chain_fit = self._chain_resident(args, kwargs, n_step)
            if self._chain_fit:
                _chain_kernel[(n_step,)](*args, **kwargs)
                self._collect(slot_ids, draft_probs, num_pos, 0, rows, rows)
                return tokens
        cluster = None
        if self.cluster and self.split4 and num_gens == 1:
            cluster = self._cluster_step()
            if cluster is not None and not cluster.supports(
                anchors, temperatures, seeds, offsets, slot_ids, logits, LAUNCH_PDL[0]
            ):
                cluster = None
            self._cluster_log(cluster, anchors, temperatures, seeds, offsets, slot_ids, logits)
        for k in range(num_pos):
            if cluster is not None:
                cluster(
                    anchors, ent, self.ctr, tokens, bufs["run_max"], bufs["run_sum"], markov_w1, markov_w2,
                    bufs["bias"], bufs["win"], bufs["biased"], temperatures, seeds, offsets, slot_ids, self.peer_table,
                    k, num_pos, offset_step, padding_slot, k == num_pos - 1, LAUNCH_PDL[0],
                )  # fmt: skip
            elif num_gens <= FUSED_STEP_MAX_ROWS:
                _step_kernel[(n_step,)](
                    anchors, ent, self.ctr, tokens, bufs["run_max"], bufs["run_sum"], markov_w1, markov_w2,
                    bufs["bias"], bufs["counts"], bufs["win"], bufs["biased"], temperatures, seeds, offsets, slot_ids,
                    self.peer_table, k, num_gens, BMAX, offset_step, padding_slot, self.vocab, bufs["qcounts"],
                    bufs["qscratch"],
                    WIN_LO=g["WIN_LO"], WTOT=g["WTOT"], WPAD=g["WPAD"], PREFIX=g["PREFIX"], NPT=npt, C0=g["C0"],
                    NUM_POS=num_pos, BMAX=BMAX, NC=g["NC"], CHUNKS=self.chunks, R=self.rank_dim, BN=BIAS_ROWS,
                    EB=EMB_ROWS, SPIN=SPIN_LIMIT, WORLD=self.world, BLOCK=_BLOCK, TAG=_PHILOX_TAG,
                    SPLIT4=self.split4, **_pdl_kwargs(),
                )  # fmt: skip
            else:
                _pick_bias_kernel[(n_bias,)](
                    anchors, ent, self.ctr, tokens, bufs["run_max"], bufs["run_sum"], markov_w1, markov_w2,
                    bufs["bias"], k, num_gens, BMAX, self.vocab,
                    WIN_LO=g["WIN_LO"], WTOT=g["WTOT"], WPAD=g["WPAD"], NUM_POS=num_pos, BMAX=BMAX, NC=g["NC"],
                    CHUNKS=self.chunks, R=self.rank_dim, BN=BIAS_ROWS, EB=EMB_ROWS, SPIN=SPIN_LIMIT,
                )  # fmt: skip
                _draw_sharded_kernel[(num_gens, g["N_OWNED"] + 1)](
                    bufs["win"], bufs["biased"], bufs["bias"], temperatures, seeds, offsets, slot_ids,
                    self.peer_table, self.ctr, k, BMAX, offset_step, padding_slot, self.vocab,
                    NUM_POS=num_pos, WIN_LO=g["WIN_LO"], WPAD=g["WPAD"], PREFIX=g["PREFIX"],
                    PB=triton.next_power_of_2(max(g["PREFIX"], 1)), C0=g["C0"], N_OWNED=g["N_OWNED"],
                    CHUNKS=self.chunks,
                    WORLD=self.world, BLOCK=_BLOCK, TAG=_PHILOX_TAG,
                )  # fmt: skip
            if push and k >= 1:
                # q of position k - 1: its chunk statistics are final once this step picked its token (stored by
                # the step's program 0); computed and pushed on the side stream beside the next position's step.
                # Every rank's staging is free to write: this rank has seen every peer's entries of this call.
                self._side.wait_stream(main)
                with torch.cuda.stream(self._side):
                    self._push(bufs, temperatures, num_gens, num_pos, k - 1)
        _last_pick_kernel[(num_gens,)](
            ent, self.ctr, tokens, bufs["run_max"], bufs["run_sum"], BMAX,
            NUM_POS=num_pos, NC=g["NC"], CHUNKS=self.chunks, SPIN=SPIN_LIMIT, **_pdl_kwargs(),
        )  # fmt: skip
        if push:
            # Rows of positions 0..K-2 are collected on the side stream (their pushes are done or in flight); only the
            # last position's push and row stay after the last pick.
            early = num_gens == 1 and num_pos > 1
            if early:
                with torch.cuda.stream(self._side):
                    self._collect(slot_ids, draft_probs, num_pos, 0, num_pos - 1, rows)
            self._push(bufs, temperatures, num_gens, num_pos, num_pos - 1)
            if early:
                self._collect(slot_ids, draft_probs, num_pos, num_pos - 1, 1, rows)
            else:
                self._collect(slot_ids, draft_probs, num_pos, 0, rows, rows)
            main.wait_stream(self._side)
            return tokens
        if draft_probs is not None:
            _proposal_shard_kernel[(rows, triton.cdiv(g["S"], _BLOCK))](
                bufs["biased"], temperatures, bufs["run_max"], bufs["run_sum"], bufs["q"], self.ctr, g["NC"],
                num_pos, WPAD=g["WPAD"], S=g["S"], CHUNKS=self.chunks, BLOCK=_BLOCK,
            )  # fmt: skip
        else:
            _bump_kernel[(1,)](self.ctr)
        if draft_probs is not None:
            full = gather_fn(bufs["q"])
            sblock = 4096
            _scatter_kernel[(rows, triton.cdiv(self.vocab, sblock))](
                full, slot_ids, draft_probs, draft_probs.stride(0), draft_probs.stride(1), self.vocab, num_pos,
                BLOCK=sblock,
            )  # fmt: skip
        return tokens
