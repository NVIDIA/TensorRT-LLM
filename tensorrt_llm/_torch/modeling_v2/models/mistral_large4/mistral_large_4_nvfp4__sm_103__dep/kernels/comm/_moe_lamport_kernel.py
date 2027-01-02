# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Triton kernels of the attention-DP expert path's one-shot and tiled Lamport collectives.

``dispatch_kernel`` is ``lamport_moe_dispatch``'s gather of every rank's routed-expert inputs,
``combine_kernel`` is ``lamport_moe_combine``'s reduce-scatter of expert partials, and
``sparse_combine_kernel`` is ``lamport_moe_combine_sparse``'s fused sparse finalize +
reduce-scatter with the add of the shared expert (and, on request, of the residual and the next
layer's RMSNorm). All three move rows through a ``MoeCommWorkspace`` (``_moe_workspace.py``):
``[3, world, region]`` 16-bit words of symmetric memory per rank, region ``p`` of a slot holding
what rank ``p`` sent this rank (plus an 8-word aligned in-band ack slot at ``ack_off``).

Lamport readiness, in band: every word of a slot holds bf16 -0.0 (0x8000) until a peer's row
lands on it, a sender never stores that pattern (it stores +0.0 in its place), and a receiver
polls each row until none of its words is the sentinel, reads it, and stores the sentinel back.
A 16-bit store is never torn, so a word that is not the sentinel holds the sender's value.

Slots rotate on the device: every launch reads the current slot from ``state[0]`` and its last
program to finish advances it (``state[1]`` counts the arrivals), so a captured graph replays
onto whichever slot is current. Multi-round tiled calls (and rounds where any rank holds 0 rows)
enable ``SYNC_ACK`` so program 0 exchanges a 1-word in-band ack per peer on the active slot,
preserving strict 3-slot causal ordering across consecutive rounds regardless of routing skew
or ragged rank counts.

Each kernel runs in two phases per program: every send first, then every receive. With no more
programs than SMs every program is resident, so a program polling for a peer's row never holds
back a program of its own rank that still has to send.
"""

from __future__ import annotations

import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (
    quantize_k128_ue8m0_exponents,
)

#: bf16 -0.0 as int16: a word whose row has not landed.
SENTINEL = tl.constexpr(-32768)
#: Slots the device counter rotates over.
SLOTS = tl.constexpr(3)


@triton.jit
def _count(
    q, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD: tl.constexpr
):
    """Rank ``q``'s row count."""
    n = (
        tl.where(q == 0, c0, 0)
        + tl.where(q == 1, c1, 0)
        + tl.where(q == 2, c2, 0)
        + tl.where(q == 3, c3, 0)
    )
    if WORLD > 4:
        n += (
            tl.where(q == 4, c4, 0)
            + tl.where(q == 5, c5, 0)
            + tl.where(q == 6, c6, 0)
            + tl.where(q == 7, c7, 0)
        )
    if WORLD > 8:
        n += (
            tl.where(q == 8, c8, 0)
            + tl.where(q == 9, c9, 0)
            + tl.where(q == 10, c10, 0)
            + tl.where(q == 11, c11, 0)
            + tl.where(q == 12, c12, 0)
            + tl.where(q == 13, c13, 0)
            + tl.where(q == 14, c14, 0)
            + tl.where(q == 15, c15, 0)
        )
    return n


@triton.jit
def _rcount(
    q,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    c9,
    c10,
    c11,
    c12,
    c13,
    c14,
    c15,
    row_off,
    tile_rows,
    WORLD: tl.constexpr,
):
    """Rank ``q``'s active row count in the tile ``[row_off, row_off + tile_rows)``."""
    rem = (
        _count(q, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD)
        - row_off
    )
    return tl.maximum(0, tl.minimum(tile_rows, rem))


@triton.jit
def _offset(
    q, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD: tl.constexpr
):
    """Rank ``q``'s first gathered row: the counts of the ranks before it."""
    n = tl.where(q > 0, c0, 0) + tl.where(q > 1, c1, 0) + tl.where(q > 2, c2, 0)
    if WORLD > 4:
        n += (
            tl.where(q > 3, c3, 0)
            + tl.where(q > 4, c4, 0)
            + tl.where(q > 5, c5, 0)
            + tl.where(q > 6, c6, 0)
        )
    if WORLD > 8:
        n += (
            tl.where(q > 7, c7, 0)
            + tl.where(q > 8, c8, 0)
            + tl.where(q > 9, c9, 0)
            + tl.where(q > 10, c10, 0)
            + tl.where(q > 11, c11, 0)
            + tl.where(q > 12, c12, 0)
            + tl.where(q > 13, c13, 0)
            + tl.where(q > 14, c14, 0)
        )
    return n


@triton.jit
def _widest(
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD: tl.constexpr
):
    """The largest rank's row count."""
    m = tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3))
    if WORLD > 4:
        m = tl.maximum(m, tl.maximum(tl.maximum(c4, c5), tl.maximum(c6, c7)))
    if WORLD > 8:
        m8 = tl.maximum(tl.maximum(c8, c9), tl.maximum(c10, c11))
        m12 = tl.maximum(tl.maximum(c12, c13), tl.maximum(c14, c15))
        m = tl.maximum(m, tl.maximum(m8, m12))
    return m


@triton.jit
def _rwidest(
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    c9,
    c10,
    c11,
    c12,
    c13,
    c14,
    c15,
    row_off,
    tile_rows,
    WORLD: tl.constexpr,
):
    """The largest rank's active row count in the tile ``[row_off, row_off + tile_rows)``."""
    rem = (
        _widest(c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD)
        - row_off
    )
    return tl.maximum(0, tl.minimum(tile_rows, rem))


@triton.jit
def _fence_acq_rel_sys():
    """System-scope acquire-release memory fence ordering peer stores and sentinel clears."""
    tl.inline_asm_elementwise(
        "fence.acq_rel.sys; mov.u32 $0, 0;",
        "=r,~{memory}",
        [],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _advance(state, programs):
    """The last program to arrive moves the workspace to its next slot. Every program read the
    slot before it arrived, so none reads the advanced one."""
    arrived = tl.atomic_add(state + 1, 1, sem="acq_rel", scope="gpu")
    if arrived == programs - 1:
        slot = tl.load(state, volatile=True)
        tl.store(state + 1, 0)
        tl.store(state, (slot + 1) % SLOTS)


@triton.jit
def _store_remote(
    step,
    off,
    vals,
    mask,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    WORLD: tl.constexpr,
):
    """Store ``vals`` to remote peer ``(rank + step + 1) % WORLD`` via a direct 16B-aligned ptr."""
    if WORLD > 1:
        if step == 0:
            tl.store(r0 + off, vals, mask=mask)
    if WORLD > 2:
        if step == 1:
            tl.store(r1 + off, vals, mask=mask)
    if WORLD > 3:
        if step == 2:
            tl.store(r2 + off, vals, mask=mask)
    if WORLD > 4:
        if step == 3:
            tl.store(r3 + off, vals, mask=mask)
    if WORLD > 5:
        if step == 4:
            tl.store(r4 + off, vals, mask=mask)
    if WORLD > 6:
        if step == 5:
            tl.store(r5 + off, vals, mask=mask)
    if WORLD > 7:
        if step == 6:
            tl.store(r6 + off, vals, mask=mask)
    if WORLD > 8:
        if step == 7:
            tl.store(r7 + off, vals, mask=mask)
    if WORLD > 9:
        if step == 8:
            tl.store(r8 + off, vals, mask=mask)
    if WORLD > 10:
        if step == 9:
            tl.store(r9 + off, vals, mask=mask)
    if WORLD > 11:
        if step == 10:
            tl.store(r10 + off, vals, mask=mask)
    if WORLD > 12:
        if step == 11:
            tl.store(r11 + off, vals, mask=mask)
    if WORLD > 13:
        if step == 12:
            tl.store(r12 + off, vals, mask=mask)
    if WORLD > 14:
        if step == 13:
            tl.store(r13 + off, vals, mask=mask)
    if WORLD > 15:
        if step == 14:
            tl.store(r14 + off, vals, mask=mask)


@triton.jit
def _store_remote_all(
    off,
    vals,
    mask,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    WORLD: tl.constexpr,
):
    """Store ``vals`` to every remote peer via direct 16B-aligned peer buffer pointers."""
    if WORLD > 1:
        tl.store(r0 + off, vals, mask=mask)
    if WORLD > 2:
        tl.store(r1 + off, vals, mask=mask)
    if WORLD > 3:
        tl.store(r2 + off, vals, mask=mask)
    if WORLD > 4:
        tl.store(r3 + off, vals, mask=mask)
    if WORLD > 5:
        tl.store(r4 + off, vals, mask=mask)
    if WORLD > 6:
        tl.store(r5 + off, vals, mask=mask)
    if WORLD > 7:
        tl.store(r6 + off, vals, mask=mask)
    if WORLD > 8:
        tl.store(r7 + off, vals, mask=mask)
    if WORLD > 9:
        tl.store(r8 + off, vals, mask=mask)
    if WORLD > 10:
        tl.store(r9 + off, vals, mask=mask)
    if WORLD > 11:
        tl.store(r10 + off, vals, mask=mask)
    if WORLD > 12:
        tl.store(r11 + off, vals, mask=mask)
    if WORLD > 13:
        tl.store(r12 + off, vals, mask=mask)
    if WORLD > 14:
        tl.store(r13 + off, vals, mask=mask)
    if WORLD > 15:
        tl.store(r14 + off, vals, mask=mask)


@triton.jit
def _ack_send(
    slot_base,
    rank,
    region,
    ack_off,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    WORLD: tl.constexpr,
):
    """Program 0 sends a 1-word non-sentinel ack to every remote peer in the active slot."""
    zero = tl.zeros((), dtype=tl.int16)
    off = slot_base + tl.cast(rank, tl.int64) * region + tl.cast(ack_off, tl.int64)
    if WORLD > 1:
        tl.store(r0 + off, zero)
    if WORLD > 2:
        tl.store(r1 + off, zero)
    if WORLD > 3:
        tl.store(r2 + off, zero)
    if WORLD > 4:
        tl.store(r3 + off, zero)
    if WORLD > 5:
        tl.store(r4 + off, zero)
    if WORLD > 6:
        tl.store(r5 + off, zero)
    if WORLD > 7:
        tl.store(r6 + off, zero)
    if WORLD > 8:
        tl.store(r7 + off, zero)
    if WORLD > 9:
        tl.store(r8 + off, zero)
    if WORLD > 10:
        tl.store(r9 + off, zero)
    if WORLD > 11:
        tl.store(r10 + off, zero)
    if WORLD > 12:
        tl.store(r11 + off, zero)
    if WORLD > 13:
        tl.store(r12 + off, zero)
    if WORLD > 14:
        tl.store(r13 + off, zero)
    if WORLD > 15:
        tl.store(r14 + off, zero)


@triton.jit
def _ack_recv(buf, slot_base, rank, region, ack_off, WORLD: tl.constexpr):
    """Program 0 polls every remote peer's ack word in the active slot and clears it."""
    sentinel = tl.full((), SENTINEL, tl.int16)
    ack_i64 = tl.cast(ack_off, tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            src = buf + slot_base + tl.cast(q, tl.int64) * region + ack_i64
            v = tl.load(src, volatile=True)
            while v == SENTINEL:
                v = tl.load(src, volatile=True)
    tl.debug_barrier()
    for q in tl.static_range(WORLD):
        if q != rank:
            src = buf + slot_base + tl.cast(q, tl.int64) * region + ack_i64
            tl.store(src, sentinel, cache_modifier=".cs")


@triton.jit
def _or_combine(a, b):
    """Bitwise-OR reduction combinator for single-barrier multi-peer sentinel checks."""
    return a | b


@triton.jit
def _cvt_f32_to_bf16(x):
    """Round fp32 to bf16 (RN) without letting the compiler elide a subsequent widen."""
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )


@triton.jit
def _round_bf16_f32(x):
    """Round fp32 to bf16 (RN) and widen back without letting the compiler elide the round."""
    r = _cvt_f32_to_bf16(x)
    return r.to(tl.float32)


@triton.jit
def _poll_sparse4(
    buf,
    slot_base,
    region,
    row_off,
    live,
    rank,
    p0,
    p1,
    p2,
    p3,
    has_own,
    own_v,
    BLOCK_H: tl.constexpr,
    MAX_REM: tl.constexpr = 4,
):
    """Poll up to ``MAX_REM`` (3 or 4) strictly ascending remote peers in a single wave
    and accumulate remote + local partials into fp32 in strict ascending rank order.
    """
    r0 = p0 >= 0
    r1 = p1 >= 0
    r2 = p2 >= 0
    r3 = (p3 >= 0) if MAX_REM > 3 else False

    src0 = buf + slot_base + tl.where(r0, p0, 0).to(tl.int64) * region + row_off
    src1 = buf + slot_base + tl.where(r1, p1, 0).to(tl.int64) * region + row_off
    src2 = buf + slot_base + tl.where(r2, p2, 0).to(tl.int64) * region + row_off
    if MAX_REM > 3:
        src3 = buf + slot_base + tl.where(r3, p3, 0).to(tl.int64) * region + row_off

    w0 = tl.zeros([BLOCK_H], dtype=tl.int16)
    w1 = tl.zeros([BLOCK_H], dtype=tl.int16)
    w2 = tl.zeros([BLOCK_H], dtype=tl.int16)
    if MAX_REM > 3:
        w3 = tl.zeros([BLOCK_H], dtype=tl.int16)

    if r0:
        w0 = tl.load(src0, mask=live, other=0, volatile=True)
    if r1:
        w1 = tl.load(src1, mask=live, other=0, volatile=True)
    if r2:
        w2 = tl.load(src2, mask=live, other=0, volatile=True)
    if MAX_REM > 3:
        if r3:
            w3 = tl.load(src3, mask=live, other=0, volatile=True)

    if r0:
        bits = tl.where(w0 == SENTINEL, 1, 0)
        if r1:
            bits = bits | tl.where(w1 == SENTINEL, 2, 0)
        if r2:
            bits = bits | tl.where(w2 == SENTINEL, 4, 0)
        if MAX_REM > 3:
            if r3:
                bits = bits | tl.where(w3 == SENTINEL, 8, 0)
        pending = tl.reduce(bits, axis=0, combine_fn=_or_combine)

        while pending != 0:
            next_bits = tl.zeros([BLOCK_H], dtype=tl.int32)
            if (pending & 1) != 0:
                w0 = tl.load(src0, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w0 == SENTINEL, 1, 0)
            if (pending & 2) != 0:
                w1 = tl.load(src1, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w1 == SENTINEL, 2, 0)
            if (pending & 4) != 0:
                w2 = tl.load(src2, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w2 == SENTINEL, 4, 0)
            if MAX_REM > 3:
                if (pending & 8) != 0:
                    w3 = tl.load(src3, mask=live, other=0, volatile=True)
                    next_bits = next_bits | tl.where(w3 == SENTINEL, 8, 0)
            pending = tl.reduce(next_bits, axis=0, combine_fn=_or_combine)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    if r0 & (p0 < rank):
        acc += w0.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if r1 & (p1 < rank):
        acc += w1.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if r2 & (p2 < rank):
        acc += w2.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if MAX_REM > 3:
        if r3 & (p3 < rank):
            acc += w3.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if has_own:
        acc += own_v
    if r0 & (p0 > rank):
        acc += w0.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if r1 & (p1 > rank):
        acc += w1.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if r2 & (p2 > rank):
        acc += w2.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if MAX_REM > 3:
        if r3 & (p3 > rank):
            acc += w3.to(tl.bfloat16, bitcast=True).to(tl.float32)
    return acc


@triton.jit
def _poll(src, mask):
    """``src``'s words once none of them is the sentinel."""
    words = tl.load(src, mask=mask, other=0, volatile=True)
    while tl.max(tl.where(words == SENTINEL, 1, 0), axis=0) > 0:
        words = tl.load(src, mask=mask, other=0, volatile=True)
    return words


@triton.jit
def _poll_wave4(
    buf,
    slot_base,
    region,
    row_off,
    live,
    rank,
    own_v,
    acc,
    P0: tl.constexpr,
    WORLD: tl.constexpr,
):
    """Poll up to four consecutive ranks ``[P0, P0 + 4)`` in parallel and accumulate into
    ``acc`` in strict ascending rank order.

    Issues straight-line vectorized volatile loads for every active remote peer in the wave
    so NVLink read latencies overlap, packs all four peers' sentinel status bits into a single
    CTA-wide bitwise-OR reduction (one ``bar.sync`` per wave instead of one per peer), reloads
    only peers whose bit remains set, and folds ``own_v`` at ``p == rank`` for bit-identical
    FP32 rank-order summation. Sentinel clearing is deferred until after the output stores.
    """
    HAS0: tl.constexpr = P0 < WORLD
    HAS1: tl.constexpr = (P0 + 1) < WORLD
    HAS2: tl.constexpr = (P0 + 2) < WORLD
    HAS3: tl.constexpr = (P0 + 3) < WORLD

    rem0 = (P0 != rank) if HAS0 else False
    rem1 = ((P0 + 1) != rank) if HAS1 else False
    rem2 = ((P0 + 2) != rank) if HAS2 else False
    rem3 = ((P0 + 3) != rank) if HAS3 else False

    src0 = buf + slot_base + P0 * region + row_off
    src1 = buf + slot_base + (P0 + 1) * region + row_off
    src2 = buf + slot_base + (P0 + 2) * region + row_off
    src3 = buf + slot_base + (P0 + 3) * region + row_off

    if HAS0:
        w0 = tl.load(src0, mask=live & rem0, other=0, volatile=True)
    if HAS1:
        w1 = tl.load(src1, mask=live & rem1, other=0, volatile=True)
    if HAS2:
        w2 = tl.load(src2, mask=live & rem2, other=0, volatile=True)
    if HAS3:
        w3 = tl.load(src3, mask=live & rem3, other=0, volatile=True)

    bits = tl.zeros(live.shape, dtype=tl.int32)
    if HAS0:
        bits = bits | tl.where((w0 == SENTINEL) & rem0, 1, 0)
    if HAS1:
        bits = bits | tl.where((w1 == SENTINEL) & rem1, 2, 0)
    if HAS2:
        bits = bits | tl.where((w2 == SENTINEL) & rem2, 4, 0)
    if HAS3:
        bits = bits | tl.where((w3 == SENTINEL) & rem3, 8, 0)
    pending = tl.reduce(bits, axis=0, combine_fn=_or_combine)

    while pending != 0:
        next_bits = tl.zeros(live.shape, dtype=tl.int32)
        if HAS0:
            if (pending & 1) != 0:
                w0 = tl.load(src0, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w0 == SENTINEL, 1, 0)
        if HAS1:
            if (pending & 2) != 0:
                w1 = tl.load(src1, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w1 == SENTINEL, 2, 0)
        if HAS2:
            if (pending & 4) != 0:
                w2 = tl.load(src2, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w2 == SENTINEL, 4, 0)
        if HAS3:
            if (pending & 8) != 0:
                w3 = tl.load(src3, mask=live, other=0, volatile=True)
                next_bits = next_bits | tl.where(w3 == SENTINEL, 8, 0)
        pending = tl.reduce(next_bits, axis=0, combine_fn=_or_combine)

    if HAS0:
        acc += tl.where(rem0, w0.to(tl.bfloat16, bitcast=True).to(tl.float32), own_v.to(tl.float32))
    if HAS1:
        acc += tl.where(rem1, w1.to(tl.bfloat16, bitcast=True).to(tl.float32), own_v.to(tl.float32))
    if HAS2:
        acc += tl.where(rem2, w2.to(tl.bfloat16, bitcast=True).to(tl.float32), own_v.to(tl.float32))
    if HAS3:
        acc += tl.where(rem3, w3.to(tl.bfloat16, bitcast=True).to(tl.float32), own_v.to(tl.float32))
    return acc


@triton.jit
def _dispatch_row(codes, scales, ids, weights, j, lanes, CODES, SCALES, IDS, WEIGHTS):
    """Row ``j`` of the four inputs as one row of words: codes, scales, ids, weights."""
    j = tl.cast(j, tl.int64)
    s0 = CODES
    s1 = s0 + SCALES
    s2 = s1 + IDS
    s3 = s2 + WEIGHTS
    row = tl.load(codes + j * CODES + lanes, mask=lanes < s0, other=0)
    row += tl.load(scales + j * SCALES + (lanes - s0), mask=(lanes >= s0) & (lanes < s1), other=0)
    row += tl.load(ids + j * IDS + (lanes - s1), mask=(lanes >= s1) & (lanes < s2), other=0)
    row += tl.load(weights + j * WEIGHTS + (lanes - s2), mask=(lanes >= s2) & (lanes < s3), other=0)
    return row


@triton.jit
def _dispatch_store(codes, scales, ids, weights, r, row, lanes, CODES, SCALES, IDS, WEIGHTS):
    """One row of words into gathered row ``r`` of the four outputs."""
    r = tl.cast(r, tl.int64)
    s0 = CODES
    s1 = s0 + SCALES
    s2 = s1 + IDS
    s3 = s2 + WEIGHTS
    tl.store(codes + r * CODES + lanes, row, mask=lanes < s0)
    tl.store(scales + r * SCALES + (lanes - s0), row, mask=(lanes >= s0) & (lanes < s1))
    tl.store(ids + r * IDS + (lanes - s1), row, mask=(lanes >= s1) & (lanes < s2))
    tl.store(weights + r * WEIGHTS + (lanes - s2), row, mask=(lanes >= s2) & (lanes < s3))


@triton.jit(
    do_not_specialize=[
        "rank",
        "c0",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "c6",
        "c7",
        "c8",
        "c9",
        "c10",
        "c11",
        "c12",
        "c13",
        "c14",
        "c15",
        "row_off",
        "tile_rows",
        "ack_off",
    ]
)
def dispatch_kernel(
    codes,
    scales,
    ids,
    weights,
    out_codes,
    out_scales,
    out_ids,
    out_weights,
    buf,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    state,
    rank,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    c9,
    c10,
    c11,
    c12,
    c13,
    c14,
    c15,
    region,
    row_off,
    tile_rows,
    ack_off,
    CODES: tl.constexpr,
    SCALES: tl.constexpr,
    IDS: tl.constexpr,
    WEIGHTS: tl.constexpr,
    ROW: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    SYNC_ACK: tl.constexpr = False,
    MULTI_PEER_SEND: tl.constexpr = False,
):
    """Every rank's rows of the four inputs for tile ``[row_off, row_off + tile_rows)``,
    gathered in rank order.

    All operands are 16-bit words: ``codes [n, CODES]``, ``scales [n, SCALES]``, ``ids [n, IDS]``
    and ``weights [n, WEIGHTS]`` this rank's ``n = c<rank>`` rows, the four outputs the same
    widths over ``sum(c)`` rows. A row travels as ``ROW`` words (the four widths, zero-padded to
    16 B) at stride ``ROW`` in the slot region. The sentinel pattern is stored as +0 in every
    gathered row, this rank's own included, so every rank's outputs hold the same bits.
    """
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    slot = tl.load(state, volatile=True)
    region = region.to(tl.int64)
    slot_base = slot.to(tl.int64) * WORLD * region
    if SYNC_ACK:
        if pid == 0:
            _ack_send(
                slot_base,
                rank,
                region,
                ack_off,
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                WORLD,
            )
    lanes = tl.arange(0, BLOCK)
    in_row = lanes < ROW
    n_own = _rcount(
        rank,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        row_off,
        tile_rows,
        WORLD,
    )
    own = _offset(rank, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD)
    widest = _rwidest(
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        row_off,
        tile_rows,
        WORLD,
    )
    # Send: this rank's row row_off + j to rank q's slot region `rank`, or to its own outputs.
    # Direct rotated peer pointers (r0..r14) preserve 16-byte store vectorization over NVLink.
    if MULTI_PEER_SEND:
        for j in range(pid, n_own, programs):
            row = _dispatch_row(
                codes, scales, ids, weights, row_off + j, lanes, CODES, SCALES, IDS, WEIGHTS
            )
            row = tl.where(row == SENTINEL, 0, row).to(tl.int16)
            _dispatch_store(
                out_codes,
                out_scales,
                out_ids,
                out_weights,
                own + row_off + j,
                row,
                lanes,
                CODES,
                SCALES,
                IDS,
                WEIGHTS,
            )
            dst_off = (
                slot_base + tl.cast(rank, tl.int64) * region + tl.cast(j, tl.int64) * ROW + lanes
            )
            _store_remote_all(
                dst_off,
                row,
                in_row,
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                WORLD,
            )
    else:
        for i in range(pid, n_own * WORLD, programs):
            j = i // WORLD
            k = i % WORLD
            row = _dispatch_row(
                codes, scales, ids, weights, row_off + j, lanes, CODES, SCALES, IDS, WEIGHTS
            )
            row = tl.where(row == SENTINEL, 0, row).to(tl.int16)
            if k == 0:
                _dispatch_store(
                    out_codes,
                    out_scales,
                    out_ids,
                    out_weights,
                    own + row_off + j,
                    row,
                    lanes,
                    CODES,
                    SCALES,
                    IDS,
                    WEIGHTS,
                )
            else:
                dst_off = (
                    slot_base
                    + tl.cast(rank, tl.int64) * region
                    + tl.cast(j, tl.int64) * ROW
                    + lanes
                )
                _store_remote(
                    k - 1,
                    dst_off,
                    row,
                    in_row,
                    r0,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                    r6,
                    r7,
                    r8,
                    r9,
                    r10,
                    r11,
                    r12,
                    r13,
                    r14,
                    WORLD,
                )
    # Receive: rank q's row j out of this rank's slot region q, clearing sentinels with
    # non-polluting streaming stores after the output writes.
    if WORLD > 1:
        sentinel = tl.full([BLOCK], SENTINEL, tl.int16)
        rem_peers: tl.constexpr = WORLD - 1
        for i in range(pid, rem_peers * widest, programs):
            q = (i % rem_peers + 1 + rank) % WORLD
            j = i // rem_peers
            if j < _rcount(
                q,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
                c8,
                c9,
                c10,
                c11,
                c12,
                c13,
                c14,
                c15,
                row_off,
                tile_rows,
                WORLD,
            ):
                src = (
                    buf
                    + slot_base
                    + tl.cast(q, tl.int64) * region
                    + tl.cast(j, tl.int64) * ROW
                    + lanes
                )
                row = _poll(src, in_row)
                _dispatch_store(
                    out_codes,
                    out_scales,
                    out_ids,
                    out_weights,
                    _offset(
                        q,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        c6,
                        c7,
                        c8,
                        c9,
                        c10,
                        c11,
                        c12,
                        c13,
                        c14,
                        c15,
                        WORLD,
                    )
                    + row_off
                    + j,
                    row,
                    lanes,
                    CODES,
                    SCALES,
                    IDS,
                    WEIGHTS,
                )
                tl.store(src, sentinel, mask=in_row, cache_modifier=".cs")
    if SYNC_ACK:
        if pid == 0:
            _ack_recv(buf, slot_base, rank, region, ack_off, WORLD)
    tl.debug_barrier()
    _fence_acq_rel_sys()
    _advance(state, programs)


@triton.jit(
    do_not_specialize=[
        "rank",
        "c0",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "c6",
        "c7",
        "c8",
        "c9",
        "c10",
        "c11",
        "c12",
        "c13",
        "c14",
        "c15",
        "eps",
        "row_off",
        "tile_rows",
        "ack_off",
    ]
)
def combine_kernel(
    partial,
    shared,
    residual,
    residual_out,
    weight,
    out,
    buf,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    state,
    rank,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    c9,
    c10,
    c11,
    c12,
    c13,
    c14,
    c15,
    region,
    eps,
    row_off,
    tile_rows,
    ack_off,
    H: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    NORM: tl.constexpr,
    SYNC_ACK: tl.constexpr = False,
):
    """This rank's rows of the sum of every rank's ``partial``, plus ``shared``, for tile
    ``[row_off, row_off + tile_rows)``.

    ``partial`` is ``[sum(c), H]`` bf16, every rank's rows in rank order; this rank's are rows
    ``[offset, offset + c<rank>)`` of the result. The sum is fp32 in rank order and rounds once
    to bf16 (``routed``), and ``mlp = bf16(routed + shared)``. Without ``NORM``, ``out = mlp``.
    With it, ``residual_out = bf16(residual + mlp)`` (it may be ``residual`` itself) and
    ``out = bf16(residual_out * rsqrt(mean(residual_out^2) + eps) * weight)``, fp32 throughout.
    A sender stores +0.0 for -0.0, which changes no sum but an all -0.0 one.
    """
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    slot = tl.load(state, volatile=True)
    region = region.to(tl.int64)
    slot_base = slot.to(tl.int64) * WORLD * region
    if SYNC_ACK:
        if pid == 0:
            _ack_send(
                slot_base,
                rank,
                region,
                ack_off,
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                WORLD,
            )
    cols = tl.arange(0, BLOCK)
    live = cols < H
    widest = _rwidest(
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        row_off,
        tile_rows,
        WORLD,
    )
    if WORLD > 1:
        rem_peers: tl.constexpr = WORLD - 1
        for i in range(pid, rem_peers * widest, programs):
            step = i % rem_peers
            q = (step + 1 + rank) % WORLD
            j = i // rem_peers
            if j < _rcount(
                q,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
                c8,
                c9,
                c10,
                c11,
                c12,
                c13,
                c14,
                c15,
                row_off,
                tile_rows,
                WORLD,
            ):
                r = tl.cast(
                    _offset(
                        q,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        c6,
                        c7,
                        c8,
                        c9,
                        c10,
                        c11,
                        c12,
                        c13,
                        c14,
                        c15,
                        WORLD,
                    )
                    + row_off
                    + j,
                    tl.int64,
                )
                words = tl.load(partial + r * H + cols, mask=live, other=0.0).to(
                    tl.int16, bitcast=True
                )
                words = tl.where(words == SENTINEL, 0, words).to(tl.int16)
                dst_off = (
                    slot_base + tl.cast(rank, tl.int64) * region + tl.cast(j, tl.int64) * H + cols
                )
                _store_remote(
                    step,
                    dst_off,
                    words,
                    live,
                    r0,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                    r6,
                    r7,
                    r8,
                    r9,
                    r10,
                    r11,
                    r12,
                    r13,
                    r14,
                    WORLD,
                )
    n_own = _rcount(
        rank,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        row_off,
        tile_rows,
        WORLD,
    )
    own = _offset(rank, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD)
    sentinel = tl.full([BLOCK], SENTINEL, tl.int16)
    for j in range(pid, n_own, programs):
        slot_row = tl.cast(j, tl.int64) * H + cols
        io_row = tl.cast(row_off + j, tl.int64) * H + cols
        own_v = tl.load(
            partial + tl.cast(own + row_off + j, tl.int64) * H + cols, mask=live, other=0.0
        )
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for wave_base in tl.static_range(0, WORLD, 4):
            acc = _poll_wave4(
                buf, slot_base, region, slot_row, live, rank, own_v, acc, wave_base, WORLD
            )
        s = tl.load(shared + io_row, mask=live, other=0.0).to(tl.float32)
        mlp = (acc.to(tl.bfloat16).to(tl.float32) + s).to(tl.bfloat16)
        if NORM:
            r = tl.load(residual + io_row, mask=live, other=0.0).to(tl.float32)
            h = (r + mlp.to(tl.float32)).to(tl.bfloat16)
            tl.store(residual_out + io_row, h, mask=live)
            hf = h.to(tl.float32)
            inv = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / H + eps)
            w = tl.load(weight + cols, mask=live, other=0.0).to(tl.float32)
            tl.store(out + io_row, (hf * inv * w).to(tl.bfloat16), mask=live)
        else:
            tl.store(out + io_row, mlp, mask=live)
        for p in tl.static_range(WORLD):
            if p != rank:
                tl.store(
                    buf + slot_base + p * region + slot_row,
                    sentinel,
                    mask=live,
                    cache_modifier=".cs",
                )
    if SYNC_ACK:
        if pid == 0:
            _ack_recv(buf, slot_base, rank, region, ack_off, WORLD)
    tl.debug_barrier()
    _fence_acq_rel_sys()
    _advance(state, programs)


@triton.jit(
    do_not_specialize=[
        "rank",
        "c0",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "c6",
        "c7",
        "c8",
        "c9",
        "c10",
        "c11",
        "c12",
        "c13",
        "c14",
        "c15",
        "eps",
        "row_off",
        "tile_rows",
        "ack_off",
    ]
)
def sparse_combine_kernel(
    perm_ptr,
    perm_st,
    idx_ptr,
    wts_ptr,
    ids_own_ptr,
    shared,
    residual,
    residual_out,
    weight,
    out,
    buf,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    state,
    rank,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    c9,
    c10,
    c11,
    c12,
    c13,
    c14,
    c15,
    region,
    eps,
    row_off,
    tile_rows,
    ack_off,
    fp8_ptr,
    fp8_scale_ptr,
    scale_ld,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TILES: tl.constexpr,
    NORM: tl.constexpr,
    SYNC_ACK: tl.constexpr = False,
    EMIT_FP8: tl.constexpr = False,
):
    """Fused sparse MoE finalize + Lamport reduce-scatter with ``ids``-bitmask skipping for tile
    ``[row_off, row_off + tile_rows)``.

    Sender phase tiles ``(remote_peer, row, h_tile)`` across all active CTAs, checks
    ``idx[r, 0..TOPK-1] >= 0``, skips zero-hit rows without touching ``perm_ptr`` or peer slots,
    and otherwise gathers weighted ``perm_ptr`` rows in fp32 (k-order), rounds once to bf16,
    scrubs ``0x8000 -> 0x0000``, and stores directly into peer ``q``'s Lamport slot.

    Receiver phase computes ``peer_mask`` deterministically from ``ids_own[row_off + j, 0..TOPK-1]``,
    polls only the active remote peers in a single wave, folds the finalized local partial at
    ``p == rank`` in strict ascending rank order, adds ``shared`` (and optional residual + RMSNorm
    over ``TILES x BLOCK_H``), and ``.cs``-clears only the active remote peers' slots.
    """
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    slot = tl.load(state, volatile=True)
    region = region.to(tl.int64)
    slot_base = slot.to(tl.int64) * WORLD * region
    if SYNC_ACK:
        if pid == 0:
            _ack_send(
                slot_base,
                rank,
                region,
                ack_off,
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                WORLD,
            )
    perm_st = tl.cast(perm_st, tl.int64)
    widest = _rwidest(
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        row_off,
        tile_rows,
        WORLD,
    )
    tile_offs = tl.arange(0, BLOCK_H)

    if WORLD > 1:
        rem_peers: tl.constexpr = WORLD - 1
        total_send = rem_peers * widest * TILES
        for task in range(pid, total_send, programs):
            t = task % TILES
            row_task = task // TILES
            step = row_task % rem_peers
            q = (step + 1 + rank) % WORLD
            j = row_task // rem_peers
            if j < _rcount(
                q,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
                c8,
                c9,
                c10,
                c11,
                c12,
                c13,
                c14,
                c15,
                row_off,
                tile_rows,
                WORLD,
            ):
                r = tl.cast(
                    _offset(
                        q,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        c6,
                        c7,
                        c8,
                        c9,
                        c10,
                        c11,
                        c12,
                        c13,
                        c14,
                        c15,
                        WORLD,
                    )
                    + row_off
                    + j,
                    tl.int64,
                )
                idx_base = idx_ptr + r * TOPK
                p_k0 = tl.load(idx_base + 0)
                p_k1 = tl.load(idx_base + 1) if TOPK > 1 else -1
                p_k2 = tl.load(idx_base + 2) if TOPK > 2 else -1
                p_k3 = tl.load(idx_base + 3) if TOPK > 3 else -1
                if (p_k0 >= 0) | (p_k1 >= 0) | (p_k2 >= 0) | (p_k3 >= 0):
                    cols = t * BLOCK_H + tile_offs
                    live = cols < H
                    wts_base = wts_ptr + r * TOPK
                    send_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
                    if p_k0 >= 0:
                        w0 = tl.load(wts_base + 0).to(tl.float32)
                        x0 = tl.load(
                            perm_ptr + tl.cast(p_k0, tl.int64) * perm_st + cols,
                            mask=live,
                            other=0.0,
                        )
                        send_acc += w0 * x0.to(tl.float32)
                    if TOPK > 1:
                        if p_k1 >= 0:
                            w1 = tl.load(wts_base + 1).to(tl.float32)
                            x1 = tl.load(
                                perm_ptr + tl.cast(p_k1, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            send_acc += w1 * x1.to(tl.float32)
                    if TOPK > 2:
                        if p_k2 >= 0:
                            w2 = tl.load(wts_base + 2).to(tl.float32)
                            x2 = tl.load(
                                perm_ptr + tl.cast(p_k2, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            send_acc += w2 * x2.to(tl.float32)
                    if TOPK > 3:
                        if p_k3 >= 0:
                            w3 = tl.load(wts_base + 3).to(tl.float32)
                            x3 = tl.load(
                                perm_ptr + tl.cast(p_k3, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            send_acc += w3 * x3.to(tl.float32)
                    words = send_acc.to(tl.bfloat16).to(tl.int16, bitcast=True)
                    words = tl.where(words == SENTINEL, 0, words).to(tl.int16)
                    dst_off = (
                        slot_base
                        + tl.cast(rank, tl.int64) * region
                        + tl.cast(j, tl.int64) * H
                        + cols
                    )
                    _store_remote(
                        step,
                        dst_off,
                        words,
                        live,
                        r0,
                        r1,
                        r2,
                        r3,
                        r4,
                        r5,
                        r6,
                        r7,
                        r8,
                        r9,
                        r10,
                        r11,
                        r12,
                        r13,
                        r14,
                        WORLD,
                    )

    n_own = _rcount(
        rank,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        row_off,
        tile_rows,
        WORLD,
    )
    own = _offset(rank, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, WORLD)
    sentinel = tl.full([BLOCK_H], SENTINEL, tl.int16)
    num_experts: tl.constexpr = WORLD * LOCAL_EXPERTS
    max_rem: tl.constexpr = 3 if WORLD <= 4 else 4

    if NORM:
        for j in range(pid, n_own, programs):
            own_j = tl.cast(row_off + j, tl.int64)
            ids_base = ids_own_ptr + own_j * TOPK
            peer_mask = tl.zeros((), dtype=tl.int32)
            for k in tl.static_range(TOPK):
                e = tl.load(ids_base + k)
                valid_e = (e >= 0) & (e < num_experts)
                p_e = tl.where(valid_e, e // LOCAL_EXPERTS, 0)
                peer_mask = peer_mask | tl.where(valid_e, 1 << p_e, 0)
            has_own = ((peer_mask >> rank) & 1) != 0
            rem_mask = peer_mask & ~(1 << rank)
            p0 = tl.full((), -1, tl.int32)
            p1 = tl.full((), -1, tl.int32)
            p2 = tl.full((), -1, tl.int32)
            p3 = tl.full((), -1, tl.int32)
            cnt = tl.zeros((), dtype=tl.int32)
            for p in tl.static_range(WORLD):
                if ((rem_mask >> p) & 1) != 0:
                    p0 = tl.where(cnt == 0, p, p0)
                    p1 = tl.where(cnt == 1, p, p1)
                    p2 = tl.where(cnt == 2, p, p2)
                    p3 = tl.where(cnt == 3, p, p3)
                    cnt += 1

            own_p0 = tl.full((), -1, tl.int32)
            own_p1 = tl.full((), -1, tl.int32)
            own_p2 = tl.full((), -1, tl.int32)
            own_p3 = tl.full((), -1, tl.int32)
            own_w0 = tl.zeros((), dtype=tl.float32)
            own_w1 = tl.zeros((), dtype=tl.float32)
            own_w2 = tl.zeros((), dtype=tl.float32)
            own_w3 = tl.zeros((), dtype=tl.float32)
            if has_own:
                own_r = tl.cast(own, tl.int64) + own_j
                own_idx_base = idx_ptr + own_r * TOPK
                own_wts_base = wts_ptr + own_r * TOPK
                own_p0 = tl.load(own_idx_base + 0)
                if own_p0 >= 0:
                    own_w0 = tl.load(own_wts_base + 0).to(tl.float32)
                if TOPK > 1:
                    own_p1 = tl.load(own_idx_base + 1)
                    if own_p1 >= 0:
                        own_w1 = tl.load(own_wts_base + 1).to(tl.float32)
                if TOPK > 2:
                    own_p2 = tl.load(own_idx_base + 2)
                    if own_p2 >= 0:
                        own_w2 = tl.load(own_wts_base + 2).to(tl.float32)
                if TOPK > 3:
                    own_p3 = tl.load(own_idx_base + 3)
                    if own_p3 >= 0:
                        own_w3 = tl.load(own_wts_base + 3).to(tl.float32)

            slot_row_base = tl.cast(j, tl.int64) * H
            io_row_base = own_j * H
            if TILES == 1:
                cols = tile_offs
                live = cols < H
                slot_row_off = slot_row_base + cols
                io_row_off = io_row_base + cols
                own_v = tl.zeros([BLOCK_H], dtype=tl.float32)
                if has_own:
                    if own_p0 >= 0:
                        x0 = tl.load(
                            perm_ptr + tl.cast(own_p0, tl.int64) * perm_st + cols,
                            mask=live,
                            other=0.0,
                        )
                        own_v += own_w0 * x0.to(tl.float32)
                    if TOPK > 1:
                        if own_p1 >= 0:
                            x1 = tl.load(
                                perm_ptr + tl.cast(own_p1, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            own_v += own_w1 * x1.to(tl.float32)
                    if TOPK > 2:
                        if own_p2 >= 0:
                            x2 = tl.load(
                                perm_ptr + tl.cast(own_p2, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            own_v += own_w2 * x2.to(tl.float32)
                    if TOPK > 3:
                        if own_p3 >= 0:
                            x3 = tl.load(
                                perm_ptr + tl.cast(own_p3, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            own_v += own_w3 * x3.to(tl.float32)
                    own_v = _round_bf16_f32(own_v)
                acc = _poll_sparse4(
                    buf,
                    slot_base,
                    region,
                    slot_row_off,
                    live,
                    rank,
                    p0,
                    p1,
                    p2,
                    p3,
                    has_own,
                    own_v,
                    BLOCK_H,
                    max_rem,
                )
                s = tl.load(shared + io_row_off, mask=live, other=0.0).to(tl.float32)
                mlp = (acc.to(tl.bfloat16).to(tl.float32) + s).to(tl.bfloat16)
                r_val = tl.load(residual + io_row_off, mask=live, other=0.0).to(tl.float32)
                h = (r_val + mlp.to(tl.float32)).to(tl.bfloat16)
                tl.store(residual_out + io_row_off, h, mask=live)
                if p0 >= 0:
                    tl.store(
                        buf + slot_base + tl.cast(p0, tl.int64) * region + slot_row_off,
                        sentinel,
                        mask=live,
                        cache_modifier=".cs",
                    )
                if p1 >= 0:
                    tl.store(
                        buf + slot_base + tl.cast(p1, tl.int64) * region + slot_row_off,
                        sentinel,
                        mask=live,
                        cache_modifier=".cs",
                    )
                if p2 >= 0:
                    tl.store(
                        buf + slot_base + tl.cast(p2, tl.int64) * region + slot_row_off,
                        sentinel,
                        mask=live,
                        cache_modifier=".cs",
                    )
                if max_rem > 3:
                    if p3 >= 0:
                        tl.store(
                            buf + slot_base + tl.cast(p3, tl.int64) * region + slot_row_off,
                            sentinel,
                            mask=live,
                            cache_modifier=".cs",
                        )
                hf = h.to(tl.float32)
                inv = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / H + eps)
                w = tl.load(weight + cols, mask=live, other=0.0).to(tl.float32)
                if EMIT_FP8:
                    y_bf16 = _cvt_f32_to_bf16(hf * inv * w)
                    tl.store(out + io_row_off, y_bf16, mask=live)
                    BLOCKS_FP8: tl.constexpr = BLOCK_H // 128
                    WORDS_FP8: tl.constexpr = BLOCKS_FP8 // 4
                    num_blocks = H // 128
                    num_words = (num_blocks + 3) // 4
                    y_f32 = tl.where(live, y_bf16.to(tl.float32), 0.0)
                    y128 = tl.reshape(y_f32, [BLOCKS_FP8, 128])
                    fp8_codes, exponent = quantize_k128_ue8m0_exponents(y128, BLOCKS_FP8)
                    cols2 = tl.reshape(cols, [BLOCKS_FP8, 128])
                    tl.store(fp8_ptr + own_j * H + cols2, fp8_codes, mask=cols2 < H)
                    kb = tl.arange(0, BLOCKS_FP8)
                    valid_exp = tl.where(kb < num_blocks, exponent, 0).to(tl.uint32)
                    exp4 = tl.reshape(valid_exp, [WORDS_FP8, 4])
                    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
                    scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
                    wc = tl.arange(0, WORDS_FP8)
                    tl.store(
                        fp8_scale_ptr + wc.to(tl.int64) * scale_ld + own_j,
                        scale_word,
                        mask=wc < num_words,
                    )
                else:
                    tl.store(out + io_row_off, (hf * inv * w).to(tl.bfloat16), mask=live)
            else:
                sum_sq = tl.zeros((), dtype=tl.float32)
                for t in range(TILES):
                    cols = t * BLOCK_H + tile_offs
                    live = cols < H
                    slot_row_off = slot_row_base + cols
                    io_row_off = io_row_base + cols
                    own_v = tl.zeros([BLOCK_H], dtype=tl.float32)
                    if has_own:
                        if own_p0 >= 0:
                            x0 = tl.load(
                                perm_ptr + tl.cast(own_p0, tl.int64) * perm_st + cols,
                                mask=live,
                                other=0.0,
                            )
                            own_v += own_w0 * x0.to(tl.float32)
                        if TOPK > 1:
                            if own_p1 >= 0:
                                x1 = tl.load(
                                    perm_ptr + tl.cast(own_p1, tl.int64) * perm_st + cols,
                                    mask=live,
                                    other=0.0,
                                )
                                own_v += own_w1 * x1.to(tl.float32)
                        if TOPK > 2:
                            if own_p2 >= 0:
                                x2 = tl.load(
                                    perm_ptr + tl.cast(own_p2, tl.int64) * perm_st + cols,
                                    mask=live,
                                    other=0.0,
                                )
                                own_v += own_w2 * x2.to(tl.float32)
                        if TOPK > 3:
                            if own_p3 >= 0:
                                x3 = tl.load(
                                    perm_ptr + tl.cast(own_p3, tl.int64) * perm_st + cols,
                                    mask=live,
                                    other=0.0,
                                )
                                own_v += own_w3 * x3.to(tl.float32)
                        own_v = _round_bf16_f32(own_v)
                    acc = _poll_sparse4(
                        buf,
                        slot_base,
                        region,
                        slot_row_off,
                        live,
                        rank,
                        p0,
                        p1,
                        p2,
                        p3,
                        has_own,
                        own_v,
                        BLOCK_H,
                        max_rem,
                    )
                    s = tl.load(shared + io_row_off, mask=live, other=0.0).to(tl.float32)
                    mlp = (acc.to(tl.bfloat16).to(tl.float32) + s).to(tl.bfloat16)
                    r_val = tl.load(residual + io_row_off, mask=live, other=0.0).to(tl.float32)
                    h = (r_val + mlp.to(tl.float32)).to(tl.bfloat16)
                    tl.store(residual_out + io_row_off, h, mask=live)
                    hf = h.to(tl.float32)
                    sum_sq += tl.sum(hf * hf, axis=0)
                    if p0 >= 0:
                        tl.store(
                            buf + slot_base + tl.cast(p0, tl.int64) * region + slot_row_off,
                            sentinel,
                            mask=live,
                            cache_modifier=".cs",
                        )
                    if p1 >= 0:
                        tl.store(
                            buf + slot_base + tl.cast(p1, tl.int64) * region + slot_row_off,
                            sentinel,
                            mask=live,
                            cache_modifier=".cs",
                        )
                    if p2 >= 0:
                        tl.store(
                            buf + slot_base + tl.cast(p2, tl.int64) * region + slot_row_off,
                            sentinel,
                            mask=live,
                            cache_modifier=".cs",
                        )
                    if max_rem > 3:
                        if p3 >= 0:
                            tl.store(
                                buf + slot_base + tl.cast(p3, tl.int64) * region + slot_row_off,
                                sentinel,
                                mask=live,
                                cache_modifier=".cs",
                            )
                inv = tl.math.rsqrt(sum_sq / H + eps)
                for t in range(TILES):
                    cols = t * BLOCK_H + tile_offs
                    live = cols < H
                    io_row_off = io_row_base + cols
                    hf = tl.load(residual_out + io_row_off, mask=live, other=0.0).to(tl.float32)
                    w = tl.load(weight + cols, mask=live, other=0.0).to(tl.float32)
                    if EMIT_FP8:
                        y_bf16 = _cvt_f32_to_bf16(hf * inv * w)
                        tl.store(out + io_row_off, y_bf16, mask=live)
                        BLOCKS_FP8: tl.constexpr = BLOCK_H // 128
                        WORDS_FP8: tl.constexpr = BLOCKS_FP8 // 4
                        num_blocks = H // 128
                        num_words = (num_blocks + 3) // 4
                        y_f32 = tl.where(live, y_bf16.to(tl.float32), 0.0)
                        y128 = tl.reshape(y_f32, [BLOCKS_FP8, 128])
                        fp8_codes, exponent = quantize_k128_ue8m0_exponents(y128, BLOCKS_FP8)
                        cols2 = tl.reshape(cols, [BLOCKS_FP8, 128])
                        tl.store(fp8_ptr + own_j * H + cols2, fp8_codes, mask=cols2 < H)
                        kb = t * BLOCKS_FP8 + tl.arange(0, BLOCKS_FP8)
                        valid_exp = tl.where(kb < num_blocks, exponent, 0).to(tl.uint32)
                        exp4 = tl.reshape(valid_exp, [WORDS_FP8, 4])
                        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
                        scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(
                            tl.int32, bitcast=True
                        )
                        wc = t * WORDS_FP8 + tl.arange(0, WORDS_FP8)
                        tl.store(
                            fp8_scale_ptr + wc.to(tl.int64) * scale_ld + own_j,
                            scale_word,
                            mask=wc < num_words,
                        )
                    else:
                        tl.store(out + io_row_off, (hf * inv * w).to(tl.bfloat16), mask=live)
        if EMIT_FP8:
            if pid == 0 and row_off == 0:
                n_own_total = _count(
                    rank,
                    c0,
                    c1,
                    c2,
                    c3,
                    c4,
                    c5,
                    c6,
                    c7,
                    c8,
                    c9,
                    c10,
                    c11,
                    c12,
                    c13,
                    c14,
                    c15,
                    WORLD,
                )
                WORDS_P: tl.constexpr = BLOCK_H // 512
                num_words = ((H // 128) + 3) // 4
                for pr in range(n_own_total, scale_ld):
                    pr_i64 = tl.cast(pr, tl.int64)
                    for t in range(TILES):
                        wc = t * WORDS_P + tl.arange(0, WORDS_P)
                        tl.store(
                            fp8_scale_ptr + wc.to(tl.int64) * scale_ld + pr_i64,
                            tl.zeros([WORDS_P], tl.int32),
                            mask=wc < num_words,
                        )
    else:
        for task in range(pid, n_own * TILES, programs):
            t = task % TILES
            j = task // TILES
            own_j = tl.cast(row_off + j, tl.int64)
            ids_base = ids_own_ptr + own_j * TOPK
            peer_mask = tl.zeros((), dtype=tl.int32)
            for k in tl.static_range(TOPK):
                e = tl.load(ids_base + k)
                valid_e = (e >= 0) & (e < num_experts)
                p_e = tl.where(valid_e, e // LOCAL_EXPERTS, 0)
                peer_mask = peer_mask | tl.where(valid_e, 1 << p_e, 0)
            has_own = ((peer_mask >> rank) & 1) != 0
            rem_mask = peer_mask & ~(1 << rank)
            p0 = tl.full((), -1, tl.int32)
            p1 = tl.full((), -1, tl.int32)
            p2 = tl.full((), -1, tl.int32)
            p3 = tl.full((), -1, tl.int32)
            cnt = tl.zeros((), dtype=tl.int32)
            for p in tl.static_range(WORLD):
                if ((rem_mask >> p) & 1) != 0:
                    p0 = tl.where(cnt == 0, p, p0)
                    p1 = tl.where(cnt == 1, p, p1)
                    p2 = tl.where(cnt == 2, p, p2)
                    p3 = tl.where(cnt == 3, p, p3)
                    cnt += 1

            cols = t * BLOCK_H + tile_offs
            live = cols < H
            slot_row_off = tl.cast(j, tl.int64) * H + cols
            io_row_off = own_j * H + cols
            own_v = tl.zeros([BLOCK_H], dtype=tl.float32)
            if has_own:
                own_r = tl.cast(own, tl.int64) + own_j
                own_idx_base = idx_ptr + own_r * TOPK
                own_wts_base = wts_ptr + own_r * TOPK
                own_p0 = tl.load(own_idx_base + 0)
                if own_p0 >= 0:
                    w0 = tl.load(own_wts_base + 0).to(tl.float32)
                    x0 = tl.load(
                        perm_ptr + tl.cast(own_p0, tl.int64) * perm_st + cols,
                        mask=live,
                        other=0.0,
                    )
                    own_v += w0 * x0.to(tl.float32)
                if TOPK > 1:
                    own_p1 = tl.load(own_idx_base + 1)
                    if own_p1 >= 0:
                        w1 = tl.load(own_wts_base + 1).to(tl.float32)
                        x1 = tl.load(
                            perm_ptr + tl.cast(own_p1, tl.int64) * perm_st + cols,
                            mask=live,
                            other=0.0,
                        )
                        own_v += w1 * x1.to(tl.float32)
                if TOPK > 2:
                    own_p2 = tl.load(own_idx_base + 2)
                    if own_p2 >= 0:
                        w2 = tl.load(own_wts_base + 2).to(tl.float32)
                        x2 = tl.load(
                            perm_ptr + tl.cast(own_p2, tl.int64) * perm_st + cols,
                            mask=live,
                            other=0.0,
                        )
                        own_v += w2 * x2.to(tl.float32)
                if TOPK > 3:
                    own_p3 = tl.load(own_idx_base + 3)
                    if own_p3 >= 0:
                        w3 = tl.load(own_wts_base + 3).to(tl.float32)
                        x3 = tl.load(
                            perm_ptr + tl.cast(own_p3, tl.int64) * perm_st + cols,
                            mask=live,
                            other=0.0,
                        )
                        own_v += w3 * x3.to(tl.float32)
                own_v = _round_bf16_f32(own_v)
            acc = _poll_sparse4(
                buf,
                slot_base,
                region,
                slot_row_off,
                live,
                rank,
                p0,
                p1,
                p2,
                p3,
                has_own,
                own_v,
                BLOCK_H,
                max_rem,
            )
            s = tl.load(shared + io_row_off, mask=live, other=0.0).to(tl.float32)
            mlp = (acc.to(tl.bfloat16).to(tl.float32) + s).to(tl.bfloat16)
            tl.store(out + io_row_off, mlp, mask=live)
            if p0 >= 0:
                tl.store(
                    buf + slot_base + tl.cast(p0, tl.int64) * region + slot_row_off,
                    sentinel,
                    mask=live,
                    cache_modifier=".cs",
                )
            if p1 >= 0:
                tl.store(
                    buf + slot_base + tl.cast(p1, tl.int64) * region + slot_row_off,
                    sentinel,
                    mask=live,
                    cache_modifier=".cs",
                )
            if p2 >= 0:
                tl.store(
                    buf + slot_base + tl.cast(p2, tl.int64) * region + slot_row_off,
                    sentinel,
                    mask=live,
                    cache_modifier=".cs",
                )
            if max_rem > 3:
                if p3 >= 0:
                    tl.store(
                        buf + slot_base + tl.cast(p3, tl.int64) * region + slot_row_off,
                        sentinel,
                        mask=live,
                        cache_modifier=".cs",
                    )

    if SYNC_ACK:
        if pid == 0:
            _ack_recv(buf, slot_base, rank, region, ack_off, WORLD)
    tl.debug_barrier()
    _fence_acq_rel_sys()
    _advance(state, programs)
