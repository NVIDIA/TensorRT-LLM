# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark ancestral Markov block vocab-parallel over the drafter head's node-local group: the same tokens and the
same q bits as the single-rank block (`markov.sample_markov_block`).

Under attention DP every rank streams the whole markov_w2 [V, rank] at each of the K block positions for its own few
rows, and the drafter head pulls every rank's full-vocab logits first. Here the TP ranks of the drafter head's
node-local group (`lmhead_tp`) split the vocabulary by the draw's 2048-column chunks and each one draws all TP * R
rows of the group on its chunks:

  * global chunk c belongs to the rank whose head shard holds its first column: rank p owns chunks
    [ceil(p V/TP / 2048), ceil((p + 1) V/TP / 2048)). The columns of its last chunk beyond its head shard (< 2048) are
    read from rank p + 1's staging buffer (the halo).
  * The base logits are the head's own bf16 output in the group's symmetric staging buffers: the head skips its pull
    (`lmhead_tp.keep_shards`); this block is the only reader of the drafter head's output.
  * Position k's bias is `emb @ markov_w2[own columns].T` for the group's rows (cuBLAS), written to a symmetric
    buffer.
  * The draw is the family draw's arithmetic per (row, chunk) on the global column (the same Philox counters), without
    the biased-logits store; it issues the loads of its four lanes before their arithmetic. Each chunk's (key, index,
    max, sum) goes to every rank as 8-byte words tagged with the call's sequence number (no clearing, no flags).
  * Every rank picks every row's token from all chunks in chunk order and gathers its markov_w1 row, so the next
    position's bias rows are the same on every rank. The owner keeps its rows' tokens and chunk statistics.
  * q_k of the owner's rows: one kernel reads the base and bias of each column from the rank holding it, rebuilds the
    biased logits as the draw does and writes q_k into draft_probs with the proposal's arithmetic (its normaliser from
    the chunk statistics).
Row parameters (anchor, temperature, seed, offset, padding) are exchanged once per call.

Deferred q: a captured block writes no q. It keeps the q kernel's inputs (chunk statistics, padding flags,
temperatures, slot ids, row and position counts) in buffers of its own and arms a flag; the next forward launches the
same q arithmetic for every pending (row, chunk, position) at its start (`forward_start`, called at the top of the
ModelCore's forward): a captured generation-only forward on a side stream under the target layers, joined at the DSpark
worker's entry (`join_deferred_q`); an eager forward, or one with context requests, on its own stream first.
`SpecMetadata.draft_probs_flush` (`flush_deferred_q`) writes it before the padding one-hot rows. Every q value is
the block's (the same kernel body on the same operands): a rank rewrites its head staging only after the next drafter
head's first barrier, which every rank reaches only after its join, and its bias only in its next block; every reader
of draft_probs (verification, the drafter's own writes) runs in the worker, after the join. If a forward is captured
without the launch, no block defers in this process; a block that does not defer writes its q on a side stream.

Collective: taken only inside decode CUDA graphs whose drafter head call kept its shards (`ready`: the setup, the row
count, the head's verified row counts and the operands' dtypes and layouts, all rank-uniform; every launch and exchange
here depends only on the row and position counts). Whether a step drafts sampled is agreed over the group before the
CUDA-graph key (`RuntimeHooks.adp_group_sampling_agreement`), so every rank of the group takes the sampled graph
together. Setup (symmetric buffers, pointer tables, geometry) runs once, eagerly and collectively, at the start of the
first CUDA-graph warmup forward of a decode step, which every rank reaches in lockstep, right after the head's own
setup; every graph captured after it carries the deferred q's launch. Every spin is bounded (device trap after
`SPIN_LIMIT` polls).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from . import lmhead_tp

TP = lmhead_tp.TP
#: Block positions the block covers.
KMAX = 8
#: Polls of a spin before its device trap.
SPIN_LIMIT = 1 << 27
#: The family draw's column chunk and Philox key (`markov.BLOCK`, the draw op's tag).
BLOCK = 2048
PHILOX_TAG = 0x9E3779B9
#: The block's one-touch q stores take evict-first cache hints, as the family proposal op does.
EVICT = "evict_first"
_PARAM_WORDS = 8  # anchor, temperature, seed lo / hi, offset lo / hi, padding, (unused)
_TAG = "[M3.1 sm103 DEP]"

_NUM_POS = [0]  # draft positions K of the deployment (install)
_VP = None  # _VPState after setup
_SETUP_DONE = False
_LOGGED = set()
_Q_JOIN = False  # a deferred q was launched on the side stream in the forward being captured, not yet joined
_Q_ISSUED = False  # the current forward launched the deferred q at its start: its block may defer
_Q_UNSAFE = ""  # why no block may defer in this process (a forward was captured without the deferred q's launch)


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
def _low(word):
    return (word & 0xFFFFFFFF).to(tl.int32)


@triton.jit
def _bump_kernel(ctr_ptr):
    seq = tl.load(ctr_ptr)
    tl.store(ctr_ptr, tl.where(seq >= 0x7FFFFFFE, 1, seq + 1))


@triton.jit
def _params_kernel(
    anchor_ptr, temp_ptr, seed_ptr, offset_ptr, slot_ptr, padding_slot, ptab_ptr, pown_ptr, ctr_ptr,
    w1_ptr, w1_stride, emb_ptr, temps_ptr, seeds_ptr, offs_ptr, pad_ptr, num_req, me, vocab, rank,
    TP: tl.constexpr, RANK: tl.constexpr, SPIN: tl.constexpr,
):  # fmt: skip
    """Program g (one of the group's TP * num_req rows): the owner posts the row's parameters to every rank; every
    rank waits for them, keeps them per group row and gathers the anchor's markov_w1 row (as the anchor pick: an
    out-of-vocab anchor contributes no bias)."""
    g = tl.program_id(0).to(tl.int64)
    seq = tl.load(ctr_ptr)
    f = tl.arange(0, 8)
    if g // num_req == me:
        r = g % num_req
        a = tl.load(anchor_ptr + r).to(tl.int64)
        a = tl.where((a >= 0) & (a < vocab), a, -1)
        t = tl.load(temp_ptr + r).to(tl.int32, bitcast=True).to(tl.int64)
        s = tl.load(seed_ptr + r).to(tl.int64)
        o = tl.load(offset_ptr + r).to(tl.int64)
        p = (tl.load(slot_ptr + r) == padding_slot).to(tl.int64)
        bits = tl.where(f == 0, a, tl.where(f == 1, t, tl.where(f == 2, s, tl.where(f == 3, s >> 32, tl.where(
            f == 4, o, tl.where(f == 5, o >> 32, p))))))  # fmt: skip
        words = _word(seq, bits)
        for q in tl.static_range(TP):
            dst = tl.load(ptab_ptr + q).to(tl.pointer_type(tl.int64))
            tl.store(dst + g * 8 + f, words, mask=f < 7)
    w = tl.zeros([8], dtype=tl.int64)
    done = 0
    spins = 0
    while done == 0:
        w = tl.load(pown_ptr + g * 8 + f, mask=f < 7, other=0, volatile=True)
        ok = (f >= 7) | ((w >> 32).to(tl.int32) == seq)
        done = tl.min(ok.to(tl.int32), 0)
        spins += 1
        _trap_if(spins > SPIN)
    lo = w & 0xFFFFFFFF
    token = tl.sum(tl.where(f == 0, _low(w), 0), 0).to(tl.int64)
    temp = tl.sum(tl.where(f == 1, _low(w), 0), 0).to(tl.float32, bitcast=True)
    seed = (tl.sum(tl.where(f == 3, lo, 0), 0) << 32) | tl.sum(tl.where(f == 2, lo, 0), 0)
    off = (tl.sum(tl.where(f == 5, lo, 0), 0) << 32) | tl.sum(tl.where(f == 4, lo, 0), 0)
    tl.store(temps_ptr + g, temp)
    tl.store(seeds_ptr + g, seed)
    tl.store(offs_ptr + g, off)
    tl.store(pad_ptr + g, tl.sum(tl.where(f == 6, _low(w), 0), 0))
    valid = token >= 0
    token = tl.where(valid, token, 0)
    ranks = tl.arange(0, RANK)
    emb = tl.load(w1_ptr + token * w1_stride + ranks, mask=(ranks < rank) & valid, other=0.0)
    tl.store(emb_ptr + g * rank + ranks, emb, mask=ranks < rank)


@triton.jit
def _lane_load(srow, hrow, brow, cols, vocab, split, HALO: tl.constexpr):
    """One lane's loads: the bf16 base (columns >= split from the next rank's shard) and the bf16 bias."""
    mask = cols < vocab
    if HALO:
        near = cols < split
        b0 = tl.load(srow + cols, mask=mask & near, other=0.0)
        b1 = tl.load(hrow + cols, mask=mask & (cols >= split), other=0.0)
        base = tl.where(near, b0, b1)
    else:
        base = tl.load(srow + cols, mask=mask, other=0.0)
    bias = tl.load(brow + cols, mask=mask, other=0.0)
    return base, bias


@triton.jit
def _lane_math(
    base, bias, cols, vocab, is_padding, inv_t, bits, best_key, best_index, run_max, run_sum
):
    """One lane of the family draw on loaded operands, without the biased-logits store: the same operations in the
    same order."""
    mask = cols < vocab
    base = tl.where(is_padding, 0.0, base.to(tl.float32))
    logits = base + bias.to(tl.float32)
    scaled = tl.where(mask, libdevice.mul_rn(logits, inv_t), float("-inf"))
    uniform = tl.minimum((bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10, 0.99999994)
    key = scaled - tl.log(-libdevice.log1p(-uniform))
    lane_key = tl.max(key, 0)
    lane_index = tl.min(cols, 0) + tl.argmax(key, 0)
    best_index = tl.where(lane_key > best_key, lane_index, best_index)
    best_key = tl.maximum(best_key, lane_key)
    new_max = tl.maximum(run_max, tl.max(scaled, 0))
    run_sum = run_sum * tl.exp(run_max - new_max) + tl.sum(tl.exp(scaled - new_max), 0)
    return best_key, best_index, new_max, run_sum


@triton.jit(do_not_specialize=["pos"])
def _draw_kernel(
    st_ptr, stab_ptr, bias_ptr, temps_ptr, seeds_ptr, offs_ptr, pad_ptr, etab_ptr, ctr_ptr,
    pos, num_pos, rows, offset_step, vocab, vs, split, lo, own, c0,
    ME: tl.constexpr, HALO: tl.constexpr, CHUNKS: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr,
    TAG: tl.constexpr,
):  # fmt: skip
    """Program (g, j): the family draw for group row g and global chunk c0 + j of this rank, the four lanes' loads
    issued before their arithmetic; the chunk's (key, index, max, sum) posted to every rank."""
    g = tl.program_id(0).to(tl.int64)
    chunk = c0 + tl.program_id(1)
    QUARTER: tl.constexpr = BLOCK // 4
    inv_t = 1.0 / tl.load(temps_ptr + g)
    is_padding = tl.load(pad_ptr + g) != 0
    offset = tl.load(offs_ptr + g) + pos * offset_step
    lanes = tl.arange(0, QUARTER)
    counter = (chunk * QUARTER + lanes).to(tl.uint32)
    zero = tl.zeros_like(counter)
    r0, r1, r2, r3 = tl.philox(
        tl.load(seeds_ptr + g),
        counter,
        tl.full([QUARTER], TAG, tl.uint32),
        zero + (offset & 0xFFFFFFFF).to(tl.uint32),
        zero + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32),
    )
    srow_off = (g * num_pos + pos) * vs
    # Pointers indexed by the global column.
    srow = st_ptr + srow_off - ME * vs
    if HALO:
        hrow = tl.load(stab_ptr + ME + 1).to(tl.pointer_type(tl.bfloat16)) + srow_off - split
    else:
        hrow = srow
    brow = bias_ptr + (pos * rows + g) * own - lo
    cols = chunk * BLOCK + lanes
    best_key = tl.full([], float("-inf"), tl.float32)
    best_index = tl.full([], 0, tl.int32)
    run_max = tl.full([], float("-inf"), tl.float32)
    run_sum = tl.full([], 0.0, tl.float32)
    x0, y0 = _lane_load(srow, hrow, brow, cols, vocab, split, HALO)
    x1, y1 = _lane_load(srow, hrow, brow, cols + QUARTER, vocab, split, HALO)
    x2, y2 = _lane_load(srow, hrow, brow, cols + 2 * QUARTER, vocab, split, HALO)
    x3, y3 = _lane_load(srow, hrow, brow, cols + 3 * QUARTER, vocab, split, HALO)
    best_key, best_index, run_max, run_sum = _lane_math(
        x0, y0, cols, vocab, is_padding, inv_t, r0, best_key, best_index, run_max, run_sum
    )
    best_key, best_index, run_max, run_sum = _lane_math(
        x1, y1, cols + QUARTER, vocab, is_padding, inv_t, r1, best_key, best_index, run_max, run_sum
    )
    best_key, best_index, run_max, run_sum = _lane_math(
        x2,
        y2,
        cols + 2 * QUARTER,
        vocab,
        is_padding,
        inv_t,
        r2,
        best_key,
        best_index,
        run_max,
        run_sum,
    )
    best_key, best_index, run_max, run_sum = _lane_math(
        x3,
        y3,
        cols + 3 * QUARTER,
        vocab,
        is_padding,
        inv_t,
        r3,
        best_key,
        best_index,
        run_max,
        run_sum,
    )
    seq = tl.load(ctr_ptr)
    fields = tl.arange(0, 4)
    bits4 = tl.where(fields == 0, best_key.to(tl.int32, bitcast=True),
                     tl.where(fields == 1, best_index,
                              tl.where(fields == 2, run_max.to(tl.int32, bitcast=True),
                                       run_sum.to(tl.int32, bitcast=True))))  # fmt: skip
    words = _word(seq, bits4)
    peers = tl.arange(0, TP)
    dst = tl.load(etab_ptr + peers).to(tl.pointer_type(tl.int64))
    slot = ((pos * rows + g) * CHUNKS + chunk) * 4
    tl.store(dst[:, None] + slot + fields[None, :], tl.broadcast_to(words[None, :], (TP, 4)))


@triton.jit(do_not_specialize=["pos"])
def _pick_kernel(
    eown_ptr, ctr_ptr, pos, num_pos, rows, num_req, w1_ptr, w1_stride, emb_ptr, rank, token_ptr, max_ptr, sum_ptr,
    num_chunks, ME: tl.constexpr, CHUNKS: tl.constexpr, RANK: tl.constexpr, SPIN: tl.constexpr,
):  # fmt: skip
    """Program g: wait for every chunk's entry of (row g, position pos), pick the token as the family pick does
    (`tl.argmax` over the chunk keys in chunk order), gather its markov_w1 row; this rank's rows also keep the token
    and the chunk statistics ([pos, row, chunk], the layout the q kernels read)."""
    g = tl.program_id(0).to(tl.int64)
    seq = tl.load(ctr_ptr)
    chunks = tl.arange(0, CHUNKS)
    cm = chunks < num_chunks
    base = eown_ptr + ((pos * rows + g) * CHUNKS) * 4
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
    keys = tl.where(cm, _low(wk).to(tl.float32, bitcast=True), float("-inf"))
    best = tl.argmax(keys, 0)
    token = tl.sum(tl.where(chunks == best, _low(wi), 0), 0).to(tl.int64)
    valid = token >= 0
    ranks = tl.arange(0, RANK)
    emb = tl.load(w1_ptr + token * w1_stride + ranks, mask=(ranks < rank) & valid, other=0.0)
    tl.store(emb_ptr + g * rank + ranks, emb, mask=ranks < rank)
    if g // num_req == ME:
        r = g % num_req
        tl.store(token_ptr + r * num_pos + pos, token)
        stat = (pos * num_req + r) * num_chunks + chunks
        tl.store(max_ptr + stat, _low(wm).to(tl.float32, bitcast=True), mask=cm)
        tl.store(sum_ptr + stat, _low(ws).to(tl.float32, bitcast=True), mask=cm)


@triton.jit
def _q_tile(
    stab_ptr, btab_ptr, pad_ptr, temp_ptr, max_ptr, sum_ptr, slot_ptr, probs_ptr, probs_slot_stride, r, chunk,
    pos, num_pos, rows, num_req, vocab, vs, num_chunks,
    ME: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr, CHUNKS: tl.constexpr, EVICT: tl.constexpr,
):  # fmt: skip
    """q of this rank's row r, position pos, global chunk `chunk` into draft_probs[slot, pos] (probs_ptr is that
    position's view): the proposal's normaliser from the chunk statistics and its q on the biased logits the draw
    computed, rebuilt from base (the head staging of the rank holding each column) + bias (the chunk owner's bias
    row)."""
    inv_t = 1.0 / tl.load(temp_ptr + r)
    chunks = tl.arange(0, CHUNKS)
    run_max = tl.load(
        max_ptr + r * num_chunks + chunks, mask=chunks < num_chunks, other=float("-inf")
    )
    run_sum = tl.load(sum_ptr + r * num_chunks + chunks, mask=chunks < num_chunks, other=0.0)
    row_max = tl.max(run_max, 0)
    total = tl.sum(run_sum * tl.exp(run_max - row_max), 0)
    g = ME * num_req + r
    p0 = (chunk * BLOCK) // vs
    lo0 = ((p0 * vs + BLOCK - 1) // BLOCK) * BLOCK
    hi0 = tl.minimum((((p0 + 1) * vs + BLOCK - 1) // BLOCK) * BLOCK, vocab)
    own0 = hi0 - lo0
    split = (p0 + 1) * vs
    p1 = tl.minimum(p0 + 1, TP - 1)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < vocab
    srow = (g * num_pos + pos) * vs
    s0 = tl.load(stab_ptr + p0).to(tl.pointer_type(tl.bfloat16))
    s1 = tl.load(stab_ptr + p1).to(tl.pointer_type(tl.bfloat16))
    near = cols < split
    b0 = tl.load(s0 + srow + cols - p0 * vs, mask=mask & near, other=0.0)
    b1 = tl.load(s1 + srow + cols - split, mask=mask & (cols >= split), other=0.0)
    base = tl.where(near, b0, b1).to(tl.float32)
    base = tl.where(tl.load(pad_ptr + g) != 0, 0.0, base)
    bsrc = tl.load(btab_ptr + p0).to(tl.pointer_type(tl.bfloat16))
    bias = tl.load(bsrc + (pos * rows + g) * own0 + cols - lo0, mask=mask, other=0.0)
    logits = base + bias.to(tl.float32)
    probs = tl.exp(libdevice.mul_rn(logits, inv_t) - row_max) / total
    dst = tl.load(slot_ptr + r) * probs_slot_stride
    tl.store(probs_ptr + dst + cols, probs, mask=mask, eviction_policy=EVICT)


@triton.jit(do_not_specialize=["pos"])
def _gather_q_kernel(
    stab_ptr, btab_ptr, pad_ptr, temp_ptr, max_ptr, sum_ptr, slot_ptr, probs_ptr, probs_slot_stride,
    pos, num_pos, rows, num_req, vocab, vs, num_chunks,
    ME: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr, CHUNKS: tl.constexpr, EVICT: tl.constexpr,
):  # fmt: skip
    """Program r * num_chunks + c: `_q_tile` of this rank's row r, global chunk c, position pos."""
    tile = tl.program_id(0)
    _q_tile(
        stab_ptr, btab_ptr, pad_ptr, temp_ptr, max_ptr, sum_ptr, slot_ptr, probs_ptr, probs_slot_stride,
        (tile // num_chunks).to(tl.int64), tile % num_chunks, pos, num_pos, rows, num_req, vocab, vs, num_chunks,
        ME=ME, TP=TP, BLOCK=BLOCK, CHUNKS=CHUNKS, EVICT=EVICT,
    )  # fmt: skip


@triton.jit(do_not_specialize=["num_req", "num_pos"])
def _q_arm_kernel(
    temp_ptr, slot_ptr, qtemp_ptr, qslot_ptr, meta_ptr, num_req, num_pos, RB: tl.constexpr
):
    """At the end of a deferring block: keep this rank's temperatures and slot ids, then the pending call's row and
    position counts and its flag (meta = [pending, num_req, num_pos, 0])."""
    i = tl.arange(0, RB)
    m = i < num_req
    tl.store(qtemp_ptr + i, tl.load(temp_ptr + i, mask=m), mask=m)
    tl.store(qslot_ptr + i, tl.load(slot_ptr + i, mask=m), mask=m)
    tl.store(meta_ptr + 1, num_req)
    tl.store(meta_ptr + 2, num_pos)
    tl.store(meta_ptr, 1)


@triton.jit
def _q_deferred_kernel(
    meta_ptr, stab_ptr, btab_ptr, pad_ptr, temp_ptr, max_ptr, sum_ptr, slot_ptr, probs_ptr, probs_slot_stride,
    probs_pos_stride, vocab, vs, num_chunks,
    ME: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr, CHUNKS: tl.constexpr, EVICT: tl.constexpr,
):  # fmt: skip
    """Program (r * num_chunks + c, pos): `_q_tile` of the pending call's row r, chunk c, position pos, on the
    inputs its block kept; every program beyond the pending call's rows and positions, or with nothing pending,
    returns at once."""
    tile = tl.program_id(0)
    pos = tl.program_id(1)
    pending = tl.load(meta_ptr)
    num_req = tl.load(meta_ptr + 1)
    num_pos = tl.load(meta_ptr + 2)
    r = (tile // num_chunks).to(tl.int64)
    if (pending != 0) & (r < num_req) & (pos < num_pos):
        _q_tile(
            stab_ptr, btab_ptr, pad_ptr, temp_ptr, max_ptr + pos * num_req * num_chunks,
            sum_ptr + pos * num_req * num_chunks, slot_ptr, probs_ptr + pos * probs_pos_stride, probs_slot_stride,
            r, tile % num_chunks, pos, num_pos, TP * num_req, num_req, vocab, vs, num_chunks,
            ME=ME, TP=TP, BLOCK=BLOCK, CHUNKS=CHUNKS, EVICT=EVICT,
        )  # fmt: skip


@triton.jit
def _q_clear_kernel(meta_ptr):
    tl.store(meta_ptr, 0)


class _VPState:
    pass


def install(model) -> int:
    """Fix the block's position count K at load (the DSpark worker's draft length); returns 1 when the block can be
    taken (1 <= K <= KMAX), else 0 (the single-rank block always runs)."""
    num_pos = int(getattr(model.spec_worker, "max_draft_len", 0) or 0)
    _NUM_POS[0] = num_pos if 1 <= num_pos <= KMAX else 0
    return int(_NUM_POS[0] > 0)


def _geometry(vocab: int, me: int) -> dict:
    """Chunk ownership: rank p owns global chunks [c0[p], c0[p + 1]), the chunks whose first column is in its head
    shard [p V/TP, (p + 1) V/TP)."""
    vs = vocab // TP
    nc = triton.cdiv(vocab, BLOCK)
    c0 = [(p * vs + BLOCK - 1) // BLOCK for p in range(TP)] + [nc]
    lo = [c0[p] * BLOCK for p in range(TP)]
    hi = [min(c0[p + 1] * BLOCK, vocab) for p in range(TP)]
    return {
        "vs": vs,
        "nc": nc,
        "chunks": triton.next_power_of_2(nc),
        "c0": c0[me],
        "n_own": c0[me + 1] - c0[me],
        "lo": lo[me],
        "own": hi[me] - lo[me],
        "own_max": max(h - lv for h, lv in zip(hi, lo)),
        "split": (me + 1) * vs,
        "halo": hi[me] > (me + 1) * vs,
    }


def _state(me: int, vocab: int, mcap: int, markov_w2: torch.Tensor, num_pos: int) -> _VPState:
    """The rank-local state: geometry, this rank's markov_w2 rows, the call counter, the side stream and the deferred
    q's buffers (chunk statistics [pos, row, chunk], group padding flags, this rank's temperatures and slot ids,
    meta = [pending, num_req, num_pos, 0]). The exchange buffers and pointer tables come from `_attach`."""
    dev = markov_w2.device
    vp = _VPState()
    vp.me, vp.vocab, vp.mcap = me, vocab, mcap
    vp.rank_dim = int(markov_w2.shape[1])
    vp.w2_ptr = markov_w2.data_ptr()
    geo = vp.geo = _geometry(vocab, me)
    vp.w2_own = markov_w2[geo["lo"] : geo["lo"] + geo["own"]]
    vp.ctr = torch.ones(1, dtype=torch.int32, device=dev)
    vp.side = torch.cuda.Stream(device=dev)
    vp.qmeta = torch.zeros(4, dtype=torch.int32, device=dev)
    vp.qmax = torch.empty(mcap * geo["nc"], dtype=torch.float32, device=dev)
    vp.qsum = torch.empty_like(vp.qmax)
    vp.qpad = torch.empty(TP * mcap, dtype=torch.int32, device=dev)
    vp.qtemp = torch.empty(mcap, dtype=torch.float32, device=dev)
    vp.qslot = torch.empty(mcap, dtype=torch.int64, device=dev)
    vp.qpos = num_pos
    vp.qrmax = mcap // num_pos
    vp.qprobs = None
    return vp


def _buffer_shapes(vp: _VPState) -> tuple:
    """The exchange buffers' (numel, dtype): row parameters, chunk words and bias rows, for TP * MCAP group rows x
    positions per call."""
    max_rows = TP * vp.mcap
    return (
        (max_rows * _PARAM_WORDS, torch.int64),
        (max_rows * vp.geo["chunks"] * 4, torch.int64),
        (max_rows * vp.geo["own_max"], torch.bfloat16),
    )


def _attach(vp: _VPState, buffers, peer_ptrs, staging: torch.Tensor, staging_ptrs) -> None:
    """This rank's exchange buffers (params, chunk words, bias), every group rank's addresses of them (indexed by group
    rank), this rank's head staging buffer and every group rank's staging address."""
    dev = staging.device
    vp.pw, vp.ew, vp.bias = buffers
    vp.ptab, vp.etab, vp.btab = (torch.tensor(p, dtype=torch.int64, device=dev) for p in peer_ptrs)
    vp.st = staging
    vp.stab = torch.tensor(staging_ptrs, dtype=torch.int64, device=dev)


def _q_launch(vp: _VPState, draft_probs: torch.Tensor) -> None:
    geo = vp.geo
    _q_deferred_kernel[(vp.qrmax * geo["nc"], vp.qpos)](
        vp.qmeta, vp.stab, vp.btab, vp.qpad, vp.qtemp, vp.qmax, vp.qsum, vp.qslot, draft_probs,
        draft_probs.stride(0), draft_probs.stride(1), vp.vocab, geo["vs"], geo["nc"],
        ME=vp.me, TP=TP, BLOCK=BLOCK, CHUNKS=geo["chunks"], EVICT=EVICT,
    )  # fmt: skip
    _q_clear_kernel[(1,)](vp.qmeta, num_warps=1)


def _precompile_q(vp: _VPState) -> None:
    """Compile the deferred q's kernels eagerly, outside any capture (nothing pending: the q kernel writes nothing)."""
    _q_arm_kernel[(1,)](
        vp.qtemp,
        vp.qslot,
        vp.qtemp,
        vp.qslot,
        vp.qmeta,
        1,
        vp.qpos,
        RB=triton.next_power_of_2(vp.mcap),
        num_warps=1,
    )
    vp.qmeta.zero_()
    _q_launch(vp, torch.empty(1, vp.qpos, vp.vocab, dtype=torch.float32, device=vp.qmeta.device))


def _local_reason(s, markov_w1, markov_w2, num_pos: int) -> str:
    """'' when the block can be set up; otherwise why not (shapes, dtypes and the head's all-reduced state, the same
    on every rank)."""
    if s is None:
        return "the vocab-parallel head is not set up"
    if not any(s.ok[1:]):
        return "the vocab-parallel head serves no row count"
    if not 1 <= num_pos <= KMAX:
        return f"{num_pos} draft positions (supported 1..{KMAX})"
    if s.V // TP < BLOCK:
        return f"vocab shard {s.V // TP} columns (needs at least one {BLOCK}-column chunk per rank)"
    for name, w in (("markov_w1", markov_w1), ("markov_w2", markov_w2)):
        if (
            not isinstance(w, torch.Tensor)
            or not w.is_cuda
            or w.dim() != 2
            or w.dtype != torch.bfloat16
        ):
            return f"{name} {getattr(w, 'dtype', None)} {tuple(getattr(w, 'shape', ()))} (needs 2-D CUDA bf16)"
        if not w.is_contiguous() or w.shape[0] != s.V:
            return f"{name} shape {tuple(w.shape)} strides {tuple(w.stride())} (needs contiguous [{s.V}, rank])"
    if markov_w1.shape[1] != markov_w2.shape[1]:
        return f"Markov ranks differ ({markov_w1.shape[1]} vs {markov_w2.shape[1]})"
    return ""


def _all_ranks_ok(err: str, dev) -> bool:
    """Collective (every rank of WORLD): True when no rank reports an error; otherwise logs the decline (rank 0 and
    each failing rank) and returns False on every rank."""
    import torch.distributed as dist

    flags = torch.tensor([int(not err)], dtype=torch.int64, device=dev)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if int(flags.item()):
        return True
    if dist.get_rank() == 0 or err:
        logger.warning(
            f"{_TAG} vocab-parallel Markov block not taken on any rank: its setup failed on a rank"
            + (f" (here: {err})" if err else "")
            + "; single-rank block"
        )
    return False


def setup(markov_w1: torch.Tensor, markov_w2: torch.Tensor) -> None:
    """Collective (every rank of WORLD, in lockstep, eagerly, after the head's setup): symmetric buffers in the head's
    node-local group and their pointer tables. Sets _VP, or declines on every rank alike."""
    global _SETUP_DONE, _VP
    if _SETUP_DONE:
        return
    _SETUP_DONE = True
    s = lmhead_tp.node_state()
    reason = _local_reason(s, markov_w1, markov_w2, _NUM_POS[0])
    if reason:
        logger.warning(
            f"{_TAG} vocab-parallel Markov block not taken ({reason}): single-rank block"
        )
        return
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    dev = markov_w2.device
    # The reason above is the same on every rank. A failure of a rank's local preparation, allocation or rendezvous is
    # agreed over WORLD before the next collective step, so every rank keeps the single-rank block together.
    err = ""
    try:
        vp = _state(s.me, s.V, lmhead_tp.MCAP, markov_w2, _NUM_POS[0])
        buffers = [symm_mem.empty((n,), dtype=dt, device=dev) for n, dt in _buffer_shapes(vp)]
        for t in buffers:
            t.zero_()
    except RuntimeError as exc:
        err = f"symmetric allocation failed ({exc!r})"
    if not _all_ranks_ok(err, dev):
        return
    handles, peer_ptrs = [], []
    for t in buffers:
        try:
            h = symm_mem.rendezvous(t, s.gname)
            peer_ptrs.append([h.get_buffer(j, t.shape, t.dtype).data_ptr() for j in range(TP)])
            handles.append(h)
        except RuntimeError as exc:
            err = f"symmetric rendezvous failed ({exc!r})"
        if not _all_ranks_ok(err, dev):
            return
    try:
        _attach(vp, buffers, peer_ptrs, s.st, [t.data_ptr() for t in s.ps])
        vp.handles = handles
        _precompile_q(vp)
    except RuntimeError as exc:
        err = f"local preparation failed ({exc!r})"
    if not _all_ranks_ok(err, dev):
        return
    torch.cuda.synchronize()
    dist.barrier()  # every buffer zeroed before any rank posts into it
    _VP = vp
    geo = vp.geo
    logger.info(
        f"{_TAG} vocab-parallel Markov block set up: group index {vp.me}, global chunks [{geo['c0']}, "
        f"{geo['c0'] + geo['n_own']}) of {geo['nc']}, markov_w2 rows [{geo['lo']}, {geo['lo'] + geo['own']}) of "
        f"{vp.vocab}, {vp.qpos} positions; symmetric buffers "
        f"{sum(t.numel() * t.element_size() for t in buffers) / 2**20:.1f} MiB"
    )


def ready(draft_model, inputs, spec_metadata, num_gens: int, num_pos: int) -> bool:
    """Whether a drafter head call of num_gens x num_pos rows may keep its shards for this block: the setup, the row
    count, the head serving it, and the block's operands (dtypes and layouts only, so every rank and every capture and
    replay decide alike)."""
    vp = _VP
    if vp is None or not 1 <= num_pos <= KMAX or num_gens < 1 or num_gens * num_pos > vp.mcap:
        return False
    if not lmhead_tp.node_state().ok[num_gens * num_pos]:
        return False
    w1, w2 = getattr(draft_model, "markov_w1", None), getattr(draft_model, "markov_w2", None)
    if (
        not isinstance(w2, torch.Tensor)
        or w2.data_ptr() != vp.w2_ptr
        or not isinstance(w1, torch.Tensor)
    ):
        return False
    if (
        w1.dtype != torch.bfloat16
        or tuple(w1.shape) != (vp.vocab, vp.rank_dim)
        or w1.stride(1) != 1
    ):
        return False
    anchors = inputs.get("first_prev_tokens")
    temperatures = spec_metadata.request_temperatures
    slots = spec_metadata.batch_slot_ids
    draft_probs = spec_metadata.draft_probs
    return (
        isinstance(anchors, torch.Tensor)
        and anchors.dtype in (torch.int32, torch.int64)
        and anchors.dim() == 1
        and anchors.stride(0) == 1
        and anchors.numel() == num_gens
        and isinstance(temperatures, torch.Tensor)
        and temperatures.dtype == torch.float32
        and temperatures.dim() == 1
        and temperatures.stride(0) == 1
        and isinstance(slots, torch.Tensor)
        and slots.dtype == torch.int64
        and slots.dim() == 1
        and slots.stride(0) == 1
        and (
            draft_probs is None
            or (
                isinstance(draft_probs, torch.Tensor)
                and draft_probs.dtype == torch.float32
                and draft_probs.dim() == 3
                and draft_probs.stride(2) == 1
                and draft_probs.shape[1] >= num_pos
                and draft_probs.shape[2] >= vp.vocab
            )
        )
    )


def _sample(
    vp: _VPState,
    shards,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    offset_step: int,
    draft_probs,
    slot_ids: torch.Tensor,
    padding_slot: int,
    defer: bool,
) -> torch.Tensor:
    """The block on state `vp` (see `sample_block`); `defer`: leave q to the deferred launch."""
    _, m, num_pos = shards
    num_req = m // num_pos
    rows = TP * num_req
    dev = anchors.device
    geo = vp.geo
    rank = vp.rank_dim
    tokens = torch.empty(num_req, num_pos, dtype=torch.int32, device=dev)
    emb = torch.empty(rows, rank, dtype=markov_w1.dtype, device=dev)
    temps = torch.empty(rows, dtype=torch.float32, device=dev)
    seeds_g = torch.empty(rows, dtype=torch.int64, device=dev)
    offs_g = torch.empty(rows, dtype=torch.int64, device=dev)
    with_q = draft_probs is not None
    if defer:
        # The q inputs this call writes stay for the next forward's deferred q (_q_deferred_kernel).
        pad = vp.qpad[:rows]
        run_max = vp.qmax[: num_pos * num_req * geo["nc"]].view(num_pos, num_req, geo["nc"])
        run_sum = vp.qsum[: num_pos * num_req * geo["nc"]].view(num_pos, num_req, geo["nc"])
    else:
        pad = torch.empty(rows, dtype=torch.int32, device=dev)
        run_max = torch.empty(num_pos, num_req, geo["nc"], dtype=torch.float32, device=dev)
        run_sum = torch.empty_like(run_max)
    rank_block = triton.next_power_of_2(rank)
    _params_kernel[(rows,)](
        anchors, temperatures, seeds, offsets, slot_ids, padding_slot, vp.ptab, vp.pw, vp.ctr,
        markov_w1, markov_w1.stride(0), emb, temps, seeds_g, offs_g, pad, num_req, vp.me, vp.vocab, rank,
        TP=TP, RANK=rank_block, SPIN=SPIN_LIMIT,
    )  # fmt: skip
    cur = torch.cuda.current_stream()
    side = vp.side
    if defer:
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            _q_arm_kernel[(1,)](
                temperatures, slot_ids, vp.qtemp, vp.qslot, vp.qmeta, num_req, num_pos,
                RB=triton.next_power_of_2(vp.mcap), num_warps=1,
            )  # fmt: skip
    slab = rows * geo["own"]
    for k in range(num_pos):
        bias_k = vp.bias[k * slab : (k + 1) * slab].view(rows, geo["own"])
        torch.matmul(emb, vp.w2_own.t(), out=bias_k)
        _draw_kernel[(rows, geo["n_own"])](
            vp.st, vp.stab, vp.bias, temps, seeds_g, offs_g, pad, vp.etab, vp.ctr,
            k, num_pos, rows, offset_step, vp.vocab, geo["vs"], geo["split"], geo["lo"], geo["own"], geo["c0"],
            ME=vp.me, HALO=geo["halo"], CHUNKS=geo["chunks"], TP=TP, BLOCK=BLOCK, TAG=PHILOX_TAG,
        )  # fmt: skip
        _pick_kernel[(rows,)](
            vp.ew, vp.ctr, k, num_pos, rows, num_req, markov_w1, markov_w1.stride(0), emb, rank, tokens,
            run_max, run_sum, geo["nc"],
            ME=vp.me, CHUNKS=geo["chunks"], RANK=rank_block, SPIN=SPIN_LIMIT,
        )  # fmt: skip
        if with_q and not defer:
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                _gather_q_kernel[(num_req * geo["nc"],)](
                    vp.stab, vp.btab, pad, temperatures, run_max[k], run_sum[k], slot_ids, draft_probs[:, k],
                    draft_probs.stride(0), k, num_pos, rows, num_req, vp.vocab, geo["vs"], geo["nc"],
                    ME=vp.me, TP=TP, BLOCK=BLOCK, CHUNKS=geo["chunks"], EVICT=EVICT,
                )  # fmt: skip
    if with_q:
        cur.wait_stream(side)
    # Every reader of this call's tag has run (stream order, the side stream joined): the next call's tag.
    _bump_kernel[(1,)](vp.ctr)
    return tokens


def _q_defer_ok(vp: _VPState, draft_probs, num_req: int, num_pos: int) -> bool:
    """Whether this block may leave its q to the next forward: a captured block, in a process where every captured
    forward has launched the deferred q at its start (so whichever graph or eager forward follows, it writes the
    pending q before anything reads or rewrites draft_probs, the head staging or the bias), with operands that match
    the kept buffers."""
    if not torch.cuda.is_current_stream_capturing():
        return False
    why = ""
    if _Q_UNSAFE:
        why = _Q_UNSAFE
    elif not _Q_ISSUED or vp.qprobs is None:
        why = "this forward launched no deferred q"
    elif (
        draft_probs.data_ptr() != vp.qprobs.data_ptr() or draft_probs.stride() != vp.qprobs.stride()
    ):
        why = "draft_probs is not the buffer the deferred q writes"
    elif num_pos != vp.qpos or num_req > vp.qrmax:
        why = f"{num_req} rows x {num_pos} positions (kept: {vp.qrmax} x {vp.qpos})"
    if why and why not in _LOGGED:
        _LOGGED.add(why)
        logger.warning(f"{_TAG} vocab-parallel Markov block: q written in the block ({why})")
    return not why


def sample_block(
    shards,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    offset_step: int,
    draft_probs,
    slot_ids: torch.Tensor,
    padding_slot: int,
) -> torch.Tensor:
    """`markov.sample_markov_block` for this rank's rows of a drafter head call that kept its shards
    (`lmhead_tp.take_shards`): the [num_gens, K] int32 tokens; q_k into `draft_probs[slot_ids, k, :vocab]` unless
    `draft_probs` is None (now, or by the next forward's deferred launch). Every rank of the group makes the same
    call. No host synchronization."""
    vp = _VP
    _, m, num_pos = shards
    num_req = m // num_pos
    defer = draft_probs is not None and _q_defer_ok(vp, draft_probs, num_req, num_pos)
    if (num_req, num_pos) not in _LOGGED and torch.cuda.is_current_stream_capturing():
        _LOGGED.add((num_req, num_pos))
        q = (
            "off"
            if draft_probs is None
            else ("deferred to the next forward" if defer else "in the block")
        )
        logger.info(
            f"{_TAG} vocab-parallel Markov block captured: {num_req} rows x {num_pos} positions per rank, "
            f"{TP * num_req} group rows, q {q}"
        )
    return _sample(
        vp, shards, anchors, markov_w1, temperatures, seeds, offsets, offset_step, draft_probs, slot_ids,
        padding_slot, defer,
    )  # fmt: skip


def _q_target(vp: _VPState, draft_probs):
    """The buffer a deferred q writes: the first draft_probs seen (the graphs' metadata copies share it)."""
    if vp.qprobs is None and draft_probs is not None and draft_probs.dim() == 3:
        vp.qprobs = draft_probs
    return vp.qprobs


def issue_deferred_q(draft_probs, overlap: bool) -> None:
    """At a forward's start: the previous captured block's q, if one is pending. Captured with `overlap` (a
    generation-only forward that reaches the DSpark worker): on the side stream, joined by `join_deferred_q`. Eager,
    or a captured forward with context requests (a prefill graph may be captured in pieces, which a side-stream fork
    must not span): on the current stream, before anything else of the forward."""
    global _Q_JOIN, _Q_ISSUED, _Q_UNSAFE
    _Q_ISSUED = False
    vp = _VP
    capturing = torch.cuda.is_current_stream_capturing()
    target = _q_target(vp, draft_probs) if vp is not None else None
    if target is None:
        if capturing and not _Q_UNSAFE:
            # A graph without the launch could follow a deferring block and run before its q is written.
            _Q_UNSAFE = (
                "a forward was captured before the block's setup"
                if vp is None
                else "a forward was captured without a draft_probs buffer"
            )
        return
    if capturing and overlap:
        vp.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(vp.side):
            _q_launch(vp, target)
        _Q_JOIN = True
    else:
        _q_launch(vp, target)
    _Q_ISSUED = True


def join_deferred_q() -> None:
    """The forward being captured waits for its deferred q (at the DSpark worker's entry)."""
    global _Q_JOIN
    if _Q_JOIN:
        _Q_JOIN = False
        torch.cuda.current_stream().wait_stream(_VP.side)


def flush_deferred_q(draft_probs) -> None:
    """`SpecMetadata.draft_probs_flush`: a pending q first, on the current stream, before a draft_probs write
    outside a forward, so the write lands after it as it would after its block."""
    vp = _VP
    if vp is None or torch.cuda.is_current_stream_capturing():
        return
    target = _q_target(vp, draft_probs)
    if target is not None:
        _q_launch(vp, target)


def forward_start(model, attn_metadata, spec_metadata) -> None:
    """At the top of the ModelCore's forward: the flush hook on the step's metadata, the collective setup in the first
    CUDA-graph warmup forward of a decode step (the head's setup first), and the pending deferred q."""
    if is_torch_compiling():
        return
    if spec_metadata is not None and spec_metadata.draft_probs_flush[0] is None:
        spec_metadata.draft_probs_flush[0] = flush_deferred_q
    num_contexts = getattr(attn_metadata, "num_contexts", 0)
    if (
        not _SETUP_DONE
        and _NUM_POS[0]
        and getattr(attn_metadata, "is_cuda_graph", False)
        and num_contexts == 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        draft = model.draft_model
        lmhead_tp.setup(draft.lm_head)
        setup(draft.markov_w1, draft.markov_w2)
    issue_deferred_q(
        getattr(spec_metadata, "draft_probs", None),
        overlap=num_contexts == 0
        and getattr(attn_metadata, "csa2_remote_tail_mode", None) != "source",
    )
