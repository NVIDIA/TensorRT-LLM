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
"""CTM DSpark Markov chain, batched variant: the general kernel's draft tokens, next_new_tokens and KV-length rewind
in one launch, with the position loop treating the batch's B requests together.

Matches dspark_markov_chain_kernel (same arguments, geometry, workspace, Lamport exchange protocol, buffer rotation
and flags) except in the position loop:

- Every request's base logits are loaded before the position's W1 wait (one exposed global-load latency per position).
- Each 8-row block of markov_w2 is read from shared memory once for up to BN_CHUNK requests, its words feeding one FMA
  chain per request (`_block_dot_multi`). Each chain is the general kernel's `_block_dot`, operation for operation, so
  every request's per-row sum has the same bits.
- The per-request running best of a lane is kept with selects (no branch), in the same keepBetter order.
- The exchange poll splits the 8 warps into B groups of WARPS // B warps; group b polls request b's W x G entries, all
  groups at once.

The argmax order (larger value, then lower vocabulary index; NaN never wins; pushed values carry -0.0 as +0.0) is
total, so any split of the row and entry reductions gives the same token: the tokens are bitwise the general kernel's
and the in-tree chain's. Takes 1 <= B <= WARPS requests (each group needs at least one warp).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims

from .dspark_markov_chain_kernel import (  # noqa: F401  (re-exported geometry: the op reads it from this module)
    BLOCK_ROWS,
    BUFFERS,
    COPY_ROWS,
    EMPTY_WORD,
    FLAG_WORDS,
    INT_MAX,
    MARKOV_RANK,
    MAX_BLOCK,
    MAX_ROWS_PER_CTA,
    NEG_INF_BITS,
    ROW_BYTES,
    ROW_WORDS,
    SMEM_BLOCKS,
    SMEM_BYTES,
    SMEM_ROW_BUDGET,
    THREADS,
    WARPS,
    _add_rn,
    _atomic_add_acq_rel,
    _better,
    _fetch_w1_row,
    _fma_rn,
    _hi_f32,
    _keep_better,
    _lo_f32,
    _pack_bf16x2,
    _warp_best,
    buffer_words,
    fits,
    rows_per_cta,
    smem_bytes,
    smem_rows,
)
from .dspark_markov_chain_kernel import supports as _general_supports

MAX_BATCH = WARPS  # one poll group (>= 1 warp) per request
BN_CHUNK = (
    4  # requests per shared-memory pass over a markov_w2 block (bounds the per-thread partial sums)
)


def supports(shard: int, grid: int, block: int, batch: int) -> bool:
    """The general kernel's shapes, at most WARPS requests."""
    return _general_supports(shard, grid, block, batch) and 0 < batch <= MAX_BATCH


def _block_dot_multi(src, first_row, lane, w1fs):
    """`_block_dot` of the general kernel for several requests at once: the block's 8 rows of markov_w2 are loaded
    once (from `src`: shared memory, or global memory for a streamed block) and each request's dot runs the general
    kernel's chain on them (same operands, same fma.rn / add.rn order, same reduce-scatter xor tree). Returns row
    (lane >> 2)'s sum for each request, in `w1fs` order."""
    nreq = len(w1fs)
    parts = [[] for _ in range(nreq)]
    for r in range(BLOCK_ROWS):
        w2v = src.load(idx=(first_row + cutlass.Int32(r)) * cutlass.Int32(ROW_WORDS) + lane * cutlass.Int32(4),
                       vector_size=4, alignment=16)  # fmt: skip
        lo = []
        hi = []
        for q in range(4):
            word = cutlass.Int32(w2v[q])
            lo.append(_lo_f32(word))
            hi.append(_hi_f32(word))
        for b in range(nreq):
            w1f = w1fs[b]
            acc = cutlass.Float32(0.0)
            for q in range(4):
                acc = _fma_rn(w1f[2 * q], lo[q], acc)
                acc = _fma_rn(w1f[2 * q + 1], hi[q], acc)
            parts[b].append(acc)
    dots = []
    for b in range(nreq):
        p = parts[b]
        for offset in [16, 8, 4]:
            upper = (lane & cutlass.Int32(offset)) != cutlass.Int32(0)
            half = len(p) // 2
            kept = []
            for i in range(half):
                send = cutlass.Float32(cutlass.select_(upper, p[i], p[half + i]))
                keep = cutlass.Float32(cutlass.select_(upper, p[half + i], p[i]))
                kept.append(
                    _add_rn(
                        keep,
                        cute.arch.shuffle_sync_bfly(
                            send, offset=offset, mask=-1, mask_and_clamp=31
                        ),
                    )
                )
            p = kept
        dot = p[0]
        for offset in [2, 1]:
            dot = _add_rn(
                dot, cute.arch.shuffle_sync_bfly(dot, offset=offset, mask=-1, mask_and_clamp=31)
            )
        dots.append(dot)
    return dots


def _bn_chunks(batch: int):
    """The requests [0, batch) in groups of at most BN_CHUNK (one shared-memory pass over a block per group)."""
    return [list(range(c, min(batch, c + BN_CHUNK))) for c in range(0, batch, BN_CHUNK)]


def _reduce_slots_n(slots_arr, first_word, n: int):
    """The best of `n` (value bits, index) pairs from first_word on (n a compile-time count)."""
    value = cutlass.Int32(NEG_INF_BITS).bitcast(cutlass.Float32)
    index = cutlass.Int32(INT_MAX)
    for w in range(n):
        pair = slots_arr.load(idx=first_word + cutlass.Int32(w * 2), vector_size=2, alignment=8)
        value, index = _keep_better(
            value, index, cutlass.Int32(pair[0]).bitcast(cutlass.Float32), cutlass.Int32(pair[1])
        )
    return value, index


@cute.kernel
def k3_markov_kernel(
    base: cutlass.Array,  # fp32 [B * K * S] (or its int16 bf16 view with base_bf16): the draft head's shard logits
    first_prev: cutlass.Array,  # int64 [B]: the anchor token of each request
    w1: cutlass.Array,  # int32 words of bf16 markov_w1 [V, 256]
    w2: cutlass.Array,  # int32 words of bf16 markov_w2[shard rows] [S, 256]
    corrected: cutlass.Array,  # unused (kept for the launch signature)
    tokens: cutlass.Array,  # int32 [B * K], out
    next_new: cutlass.Array,  # int32 [B * (K + 1)], out
    accepted: cutlass.Array,  # int32 [*, accepted_stride]: accepted tokens
    num_accepted: cutlass.Array,  # int32 [B]
    accepted_rows: cutlass.Array,  # int32 [B]: the row of accepted of each request
    kv_lens: cutlass.Array,  # int32: the target's KV lengths, rewound here after the draft forward
    rewind: cutlass.Array,  # int32 [rewind_count]: subtracted from kv_lens[rewind_first ...], clamped at 0
    buf_uc: cutlass.Array,  # int32 words: this rank's Lamport buffers
    buf_mc: cutlass.Array,  # int32 words: their multicast mapping
    flags: cutlass.Array,  # int32 [4]
    vocab: cutlass.Int32,  # rows of markov_w1: a prev outside [0, vocab) gets a zero bias
    vocab_offset: cutlass.Int32,  # first vocabulary index of this rank's shard
    rank: cutlass.Int32,
    accepted_stride: cutlass.Int32,
    rewind_first: cutlass.Int32,
    rewind_count: cutlass.Int32,  # 0: no rewind
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],  # RC
    shard: cutlass.Constexpr[int],  # S
    block: cutlass.Constexpr[int],  # K
    batch: cutlass.Constexpr[int],  # B
    slots: cutlass.Constexpr[int],  # rank slots per (k, b): world x push_copies
    push_copies: cutlass.Constexpr[
        int
    ],  # test only: each rank's entry goes into push_copies consecutive slots
    buf_words: cutlass.Constexpr[int],
    base_bf16: cutlass.Constexpr[bool],
    fp32_sum: cutlass.Constexpr[bool],
):
    rows_per_warp = rows // WARPS
    blocks_per_warp = rows_per_warp // BLOCK_ROWS
    # S4STREAM: the warp's first smem_blocks blocks are in shared memory, the rest are read from global memory.
    smem_blocks = smem_rows(rows) // (WARPS * BLOCK_ROWS)
    streamed = smem_blocks < blocks_per_warp
    entries = slots * grid  # (value, index) entries per (k, b)
    vectors = entries // 2  # 16-byte loads per (k, b)
    used_words = block * batch * entries * 2
    # Poll groups: warps [b G, b G + G) poll request b (G = WARPS // B); the warps past B G idle in the poll.
    group_warps = WARPS // batch
    group_threads = group_warps * 32
    vec_per_group_thread = (vectors + group_threads - 1) // group_threads

    tx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tx % cutlass.Int32(32)

    s_w2 = cutlass.Array(
        cutlass.Int32, smem_rows(rows) * ROW_WORDS, space=cutlass.AddressSpace.smem, alignment=128
    )
    # [b]: markov_w1[prev] of the position (one bulk copy per request, issued by the thread that learns prev).
    s_w1 = cutlass.Array(
        cutlass.Int32, batch * ROW_WORDS, space=cutlass.AddressSpace.smem, alignment=128
    )
    s_mbar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    s_mbar_w1 = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    # [b][warp] (value bits, index): the CTA reduction of the rows, then of the polled entries.
    s_row_best = cutlass.Array(
        cutlass.Int32, batch * WARPS * 2, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_poll_best = cutlass.Array(
        cutlass.Int32, batch * WARPS * 2, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_flags = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_valid = cutlass.Array(cutlass.Int32, MAX_BATCH, space=cutlass.AddressSpace.smem, alignment=16)

    if warp == 0:
        if prims.elect_sync():
            prims.mbarrier_init(s_mbar, 1)
            prims.mbarrier_init(s_mbar_w1, batch)
    prims.fence_mbarrier_init()
    prims.barrier_cta_sync(0)

    # The CTA's markov_w2 rows: a weight, loaded before the grid dependency.
    if warp == 0:
        if prims.elect_sync():
            if cutlass.const_expr(not streamed):
                prims.mbarrier_arrive_expect_tx(s_mbar, rows * ROW_BYTES)
                for c in cutlass.range_constexpr((rows + COPY_ROWS - 1) // COPY_ROWS):
                    n = min(COPY_ROWS, rows - c * COPY_ROWS)
                    prims.cp_async_bulk_shared_cluster_global(
                        s_w2.subview(c * COPY_ROWS * ROW_WORDS),
                        w2.subview(
                            cta * cutlass.Int32(rows * ROW_WORDS)
                            + cutlass.Int32(c * COPY_ROWS * ROW_WORDS)
                        ),
                        s_mbar,
                        n * ROW_BYTES,
                    )
            else:
                # S4STREAM: each warp's first smem_blocks blocks (its rows [w RPW, w RPW + smem_blocks 8)) land at
                # [w smem_blocks 8, ...) of shared memory.
                per_warp = smem_blocks * BLOCK_ROWS
                prims.mbarrier_arrive_expect_tx(s_mbar, WARPS * per_warp * ROW_BYTES)
                for w in cutlass.range_constexpr(WARPS):
                    for c in cutlass.range_constexpr((per_warp + COPY_ROWS - 1) // COPY_ROWS):
                        n = min(COPY_ROWS, per_warp - c * COPY_ROWS)
                        prims.cp_async_bulk_shared_cluster_global(
                            s_w2.subview((w * per_warp + c * COPY_ROWS) * ROW_WORDS),
                            w2.subview(
                                cta * cutlass.Int32(rows * ROW_WORDS)
                                + cutlass.Int32((w * rows_per_warp + c * COPY_ROWS) * ROW_WORDS)
                            ),
                            s_mbar,
                            n * ROW_BYTES,
                        )
        # Dependents wait for this whole grid before reading its outputs.
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)

    prims.griddepcontrol(prims.GridDepAction.WAIT)
    if tx == 0:
        s_flags.store(flags.load(idx=0, is_volatile=True), idx=0)
        s_flags.store(flags.load(idx=2, is_volatile=True), idx=2)
    if tx < cutlass.Int32(batch):
        _fetch_w1_row(
            s_w1, s_valid, w1, s_mbar_w1, tx, cutlass.Int32(first_prev.load(idx=tx)), vocab
        )
    prims.barrier_cta_sync(0)
    cur = s_flags.load(idx=0)
    cur_base = cur * cutlass.Int32(buf_words)

    # Re-arm the previous call's buffer (this CTA's 16-byte chunks of the words it used).
    dirty_base = ((cur + cutlass.Int32(2)) % cutlass.Int32(BUFFERS)) * cutlass.Int32(buf_words)
    dirty_words = s_flags.load(idx=2)
    empty = cutlass.Int32(EMPTY_WORD)
    w_clear = (cta * cutlass.Int32(THREADS) + tx) * cutlass.Int32(4)
    while w_clear < dirty_words:
        buf_uc.store((empty, empty, empty, empty), idx=dirty_base + w_clear, alignment=16)
        w_clear += cutlass.Int32(grid * THREADS * 4)

    # next_new_tokens[b] = [accepted[row_b, num_accepted[b] - 1], tokens[b, :]] (-1 wraps, as torch indexing).
    if cta == 0:
        if tx < cutlass.Int32(batch):
            col = num_accepted.load(idx=tx) - cutlass.Int32(1)
            col = cutlass.Int32(cutlass.select_(col < cutlass.Int32(0), col + accepted_stride, col))
            row = accepted_rows.load(idx=tx)
            next_new.store(
                accepted.load(idx=row * accepted_stride + col), idx=tx * cutlass.Int32(block + 1)
            )
        # The KV-length rewind after the draft forward (whose kernels, the readers of kv_lens, all finished before
        # this grid's wait): kv_lens[first + b] = max(kv_lens[first + b] - rewind[b], 0).
        if tx < rewind_count:
            left = kv_lens.load(idx=rewind_first + tx) - rewind.load(idx=tx)
            kv_lens.store(cutlass.Int32(cutlass.select_(left < cutlass.Int32(0), cutlass.Int32(0), left)),
                          idx=rewind_first + tx)  # fmt: skip

    # The weights have landed (issued before the wait).
    while not cute.arch.mbarrier_test_wait(s_mbar.data_ptr(), 0):
        pass

    row0 = warp * cutlass.Int32(rows_per_warp)  # first row of the warp within the CTA
    shard_row0 = cta * cutlass.Int32(rows) + row0  # ... within the shard
    # Lane 4j finishes row j of each 8-row block (the reduce-scatter leaves row j's sum on lanes 4j .. 4j+3).
    has_row = (lane & cutlass.Int32(3)) == cutlass.Int32(0)
    lane_row = shard_row0 + (lane >> cutlass.Int32(2))
    # This warp's poll group (request) and its thread index inside the group; warps past batch x group_warps idle.
    poll_active = warp < cutlass.Int32(batch * group_warps)
    poll_b = cutlass.Int32(
        cutlass.select_(poll_active, warp // cutlass.Int32(group_warps), cutlass.Int32(0))
    )
    poll_sub = warp % cutlass.Int32(group_warps)
    poll_tx = poll_sub * cutlass.Int32(32) + lane
    for k in cutlass.range(block, unroll=1):
        # Every request's base logits, in flight during the W1 wait below.
        base_all = []
        for b in cutlass.range_constexpr(batch):
            base_row = (cutlass.Int32(b * block) + k) * cutlass.Int32(shard)
            base_vals = []
            for g in cutlass.range_constexpr(blocks_per_warp):
                if cutlass.const_expr(base_bf16):
                    base_vals.append(
                        cutlass.Int32(
                            cutlass.Int32(
                                base.load(idx=base_row + lane_row + cutlass.Int32(g * BLOCK_ROWS))
                            )
                            << cutlass.Int32(16)
                        ).bitcast(cutlass.Float32)
                    )
                else:
                    base_vals.append(
                        base.load(idx=base_row + lane_row + cutlass.Int32(g * BLOCK_ROWS))
                    )
            base_all.append(base_vals)
        # markov_w1[prev] landed for every request (the position's phase of the W1 barrier).
        while not cute.arch.mbarrier_test_wait(s_mbar_w1.data_ptr(), k & cutlass.Int32(1)):
            pass
        # markov_w1[prev], columns 8 lane .. 8 lane + 7, as fp32 (zeros for an invalid prev), per request.
        w1f_all = []
        for b in cutlass.range_constexpr(batch):
            valid = s_valid.load(idx=b) != cutlass.Int32(0)
            w1v = s_w1.load(
                idx=cutlass.Int32(b * ROW_WORDS) + lane * 4, vector_size=4, alignment=16
            )
            w1f = []
            for q in cutlass.range_constexpr(4):
                word = cutlass.Int32(
                    cutlass.select_(valid, cutlass.Int32(w1v[q]), cutlass.Int32(0))
                )
                w1f.append(_lo_f32(word))
                w1f.append(_hi_f32(word))
            w1f_all.append(w1f)
        best_values = []
        best_indices = []
        for b in cutlass.range_constexpr(batch):
            best_values.append(cutlass.Int32(NEG_INF_BITS).bitcast(cutlass.Float32))
            best_indices.append(cutlass.Int32(INT_MAX))
        for g in cutlass.range_constexpr(blocks_per_warp):
            my_index = vocab_offset + lane_row + cutlass.Int32(g * BLOCK_ROWS)
            for chunk in _bn_chunks(batch):
                w1f_chunk = []
                for b in chunk:
                    w1f_chunk.append(w1f_all[b])
                if cutlass.const_expr(not streamed):
                    dots = _block_dot_multi(
                        s_w2, row0 + cutlass.Int32(g * BLOCK_ROWS), lane, w1f_chunk
                    )
                elif cutlass.const_expr(g < smem_blocks):
                    dots = _block_dot_multi(
                        s_w2,
                        warp * cutlass.Int32(smem_blocks * BLOCK_ROWS)
                        + cutlass.Int32(g * BLOCK_ROWS),
                        lane,
                        w1f_chunk,
                    )
                else:  # S4STREAM: a streamed block, its rows read from global memory by the same chains
                    dots = _block_dot_multi(
                        w2, shard_row0 + cutlass.Int32(g * BLOCK_ROWS), lane, w1f_chunk
                    )
                for j in cutlass.range_constexpr(len(chunk)):
                    b = chunk[j]
                    dot = dots[j]
                    bias = _lo_f32(_pack_bf16x2(dot, dot))
                    # fp32_sum (default): the in-tree chain's arithmetic (fp32 logits from LogitsProcessor's .float()
                    # plus the widened bf16 bias): compare the unrounded fp32 sum. Without fp32_sum: a bf16 reference
                    # rounds that sum once.
                    if cutlass.const_expr(fp32_sum):
                        value = _add_rn(base_all[b][g], bias)
                    else:
                        value = _lo_f32(
                            _pack_bf16x2(
                                _add_rn(base_all[b][g], bias), _add_rn(base_all[b][g], bias)
                            )
                        )
                    # The general kernel's `if has_row: keep_better(...)`, as selects.
                    take = has_row & _better(value, my_index, best_values[b], best_indices[b])
                    best_values[b] = cutlass.Float32(cutlass.select_(take, value, best_values[b]))
                    best_indices[b] = cutlass.Int32(
                        cutlass.select_(take, my_index, best_indices[b])
                    )
        for b in cutlass.range_constexpr(batch):
            bv, bi = _warp_best(best_values[b], best_indices[b])
            if lane == 0:
                s_row_best.store((bv.bitcast(cutlass.Int32), bi),
                                 idx=cutlass.Int32(b * WARPS * 2) + warp * cutlass.Int32(2), alignment=8)  # fmt: skip
        prims.barrier_cta_sync(0)
        # Thread b pushes request b's CTA maximum into every rank's buffer.
        if tx < cutlass.Int32(batch):
            cta_value, cta_index = _reduce_slots_n(s_row_best, tx * cutlass.Int32(WARPS * 2), WARPS)
            bits = cta_value.bitcast(cutlass.Int32)
            bits = cutlass.Int32(
                cutlass.select_(bits == cutlass.Int32(EMPTY_WORD), cutlass.Int32(0), bits)
            )
            for c in cutlass.range_constexpr(push_copies):
                s_idx = rank * cutlass.Int32(push_copies) + cutlass.Int32(c)
                word = cur_base + (((k * cutlass.Int32(batch) + tx) * cutlass.Int32(slots) + s_idx)
                                   * cutlass.Int32(grid) + cta) * cutlass.Int32(2)  # fmt: skip
                buf_mc.store((bits, cta_index), idx=word, alignment=8)
            # Drain the posted multicast store now (the polls below issue no release that would).
            prims.fence_acq_rel(prims.MemScope.CLUSTER)
        # Group b polls every rank's entries of [k][b] (its threads' 16-byte vectors, all loads in flight
        # together) until none is empty; the pass that finds them all complete also reduces them. All groups at once.
        region = cur_base + (k * cutlass.Int32(batch) + poll_b) * cutlass.Int32(entries * 2)
        best_value = cutlass.Int32(NEG_INF_BITS).bitcast(cutlass.Float32)
        best_index = cutlass.Int32(INT_MAX)
        pending = poll_active
        while pending:
            pass_value = cutlass.Int32(NEG_INF_BITS).bitcast(cutlass.Float32)
            pass_index = cutlass.Int32(INT_MAX)
            pass_pending = cutlass.Boolean(False)
            for i in cutlass.range_constexpr(vec_per_group_thread):
                v_idx = poll_tx + cutlass.Int32(i * group_threads)
                live = v_idx < cutlass.Int32(vectors)
                got = buf_uc.load(
                    idx=region
                    + cutlass.Int32(cutlass.select_(live, v_idx, cutlass.Int32(0)))
                    * cutlass.Int32(4),
                    vector_size=4,
                    alignment=16,
                    is_volatile=True,
                )
                for e in cutlass.range_constexpr(2):
                    vw = cutlass.Int32(got[2 * e])
                    iw = cutlass.Int32(got[2 * e + 1])
                    pass_pending = pass_pending | (live & ((vw == empty) | (iw == empty)))
                    take = live & _better(vw.bitcast(cutlass.Float32), iw, pass_value, pass_index)
                    pass_value = cutlass.Float32(
                        cutlass.select_(take, vw.bitcast(cutlass.Float32), pass_value)
                    )
                    pass_index = cutlass.Int32(cutlass.select_(take, iw, pass_index))
            best_value = pass_value
            best_index = pass_index
            pending = pass_pending
        best_value, best_index = _warp_best(best_value, best_index)
        if lane == 0:
            if poll_active:
                s_poll_best.store((best_value.bitcast(cutlass.Int32), best_index),
                                  idx=(poll_b * cutlass.Int32(WARPS) + poll_sub) * cutlass.Int32(2),
                                  alignment=8)  # fmt: skip
        prims.barrier_cta_sync(0)
        if tx < cutlass.Int32(batch):
            g_value, g_index = _reduce_slots_n(
                s_poll_best, tx * cutlass.Int32(WARPS * 2), group_warps
            )
            # The next position's markov_w1 row, requested as soon as prev is known: every reader of s_w1 and
            # s_valid for this position passed the barrier before the push. No barrier follows: the other threads
            # go on to the next position's base logits and wait for the row's phase. s_poll_best is next written
            # after the next push barrier, which this thread reaches only after these reads.
            if k + cutlass.Int32(1) < cutlass.Int32(block):
                _fetch_w1_row(s_w1, s_valid, w1, s_mbar_w1, tx, g_index, vocab)
            if cta == 0:
                tokens.store(g_index, idx=tx * cutlass.Int32(block) + k)
                next_new.store(g_index, idx=tx * cutlass.Int32(block + 1) + k + cutlass.Int32(1))

    # Every CTA read the flags before arriving; the last one advances them for the next call.
    if tx == 0:
        arrived = _atomic_add_acq_rel(flags.data_ptr(1).toint(), cutlass.Int32(1))
        if arrived == cutlass.Int32(grid - 1):
            flags.store(cutlass.Int32(0), idx=1)
            flags.store(cutlass.Int32(used_words), idx=2)
            flags.store((cur + cutlass.Int32(1)) % cutlass.Int32(BUFFERS), idx=0)


@cute.jit
def k3_markov(
    base: cute.Tensor,
    first_prev: cute.Tensor,
    w1: cute.Tensor,
    w2: cute.Tensor,
    corrected: cute.Tensor,
    tokens: cute.Tensor,
    next_new: cute.Tensor,
    accepted: cute.Tensor,
    num_accepted: cute.Tensor,
    accepted_rows: cute.Tensor,
    kv_lens: cute.Tensor,
    rewind: cute.Tensor,
    buf_uc: cute.Tensor,
    buf_mc: cute.Tensor,
    flags: cute.Tensor,
    vocab: cutlass.Int32,
    vocab_offset: cutlass.Int32,
    rank: cutlass.Int32,
    accepted_stride: cutlass.Int32,
    rewind_first: cutlass.Int32,
    rewind_count: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    shard: cutlass.Constexpr[int],
    block: cutlass.Constexpr[int],
    batch: cutlass.Constexpr[int],
    slots: cutlass.Constexpr[int],
    push_copies: cutlass.Constexpr[int],
    buf_words: cutlass.Constexpr[int],
    base_bf16: cutlass.Constexpr[bool],
    fp32_sum: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    k3_markov_kernel(
        base, first_prev, w1, w2, corrected, tokens, next_new, accepted, num_accepted, accepted_rows, kv_lens,
        rewind, buf_uc, buf_mc, flags, vocab, vocab_offset, rank, accepted_stride, rewind_first, rewind_count,
        grid, rows, shard, block, batch, slots, push_copies, buf_words, base_bf16, fp32_sum,
    ).launch(
        grid=[grid, 1, 1],
        block=[THREADS, 1, 1],
        stream=stream,
        use_pdl=use_pdl,
    )  # fmt: skip
