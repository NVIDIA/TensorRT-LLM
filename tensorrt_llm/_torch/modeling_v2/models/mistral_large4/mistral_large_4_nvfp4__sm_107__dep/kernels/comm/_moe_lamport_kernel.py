# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Triton kernels of the attention-DP expert path's one-shot collectives.

``dispatch_kernel`` is ``lamport_moe_dispatch``'s gather of every rank's routed-expert inputs, and
``combine_kernel`` is ``lamport_moe_combine``'s reduce-scatter of the expert partials with the
add of the shared expert (and, on request, of the residual and the next layer's RMSNorm).
Both move rows through a ``MoeCommWorkspace`` (``_moe_workspace.py``): ``[3, world, region]``
16-bit words of symmetric memory per rank, region ``p`` of a slot holding what rank ``p`` sent
this rank.

Lamport readiness, in band: every word of a slot holds bf16 -0.0 (0x8000) until a peer's row
lands on it, a sender never stores that pattern (it stores +0.0 in its place), and a receiver
polls each row until none of its words is the sentinel, reads it, and stores the sentinel back.
A 16-bit store is never torn, so a word that is not the sentinel holds the sender's value.

Slots rotate on the device: every launch reads the current slot from ``state[0]`` and its last
program to finish advances it (``state[1]`` counts the arrivals), so a captured graph replays
onto whichever slot is current. A peer writes slot ``s`` again only three collectives later,
after it has received this rank's rows of the two in between, which this rank sends only after
its earlier launch -- the one that read slot ``s`` and stored the sentinel back -- completed.

Each kernel runs in two phases per program: every send first, then every receive. With no more
programs than SMs every program is resident, so a program polling for a peer's row never holds
back a program of its own rank that still has to send.
"""

from __future__ import annotations

import triton
import triton.language as tl

#: bf16 -0.0 as int16: a word whose row has not landed.
SENTINEL = tl.constexpr(-32768)
#: Slots the device counter rotates over.
SLOTS = tl.constexpr(3)


@triton.jit
def _count(q, c0, c1, c2, c3, c4, c5, c6, c7):
    """Rank ``q``'s row count."""
    n = tl.where(q == 0, c0, 0) + tl.where(q == 1, c1, 0) + tl.where(q == 2, c2, 0)
    n += tl.where(q == 3, c3, 0) + tl.where(q == 4, c4, 0) + tl.where(q == 5, c5, 0)
    return n + tl.where(q == 6, c6, 0) + tl.where(q == 7, c7, 0)


@triton.jit
def _rcount(q, c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows):
    """Rank ``q``'s active row count in the tile ``[row_off, row_off + tile_rows)``."""
    rem = _count(q, c0, c1, c2, c3, c4, c5, c6, c7) - row_off
    return tl.maximum(0, tl.minimum(tile_rows, rem))


@triton.jit
def _offset(q, c0, c1, c2, c3, c4, c5, c6, c7):
    """Rank ``q``'s first gathered row: the counts of the ranks before it."""
    n = tl.where(q > 0, c0, 0) + tl.where(q > 1, c1, 0) + tl.where(q > 2, c2, 0)
    n += tl.where(q > 3, c3, 0) + tl.where(q > 4, c4, 0) + tl.where(q > 5, c5, 0)
    return n + tl.where(q > 6, c6, 0)


@triton.jit
def _widest(c0, c1, c2, c3, c4, c5, c6, c7):
    """The largest rank's row count."""
    return tl.maximum(
        tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3)),
        tl.maximum(tl.maximum(c4, c5), tl.maximum(c6, c7)),
    )


@triton.jit
def _rwidest(c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows):
    """The largest rank's active row count in the tile ``[row_off, row_off + tile_rows)``."""
    rem = _widest(c0, c1, c2, c3, c4, c5, c6, c7) - row_off
    return tl.maximum(0, tl.minimum(tile_rows, rem))


@triton.jit
def _fence_acq_rel_sys():
    """System-scope acquire-release memory fence ordering peer stores and sentinel clears."""
    tl.inline_asm_elementwise(
        "fence.acq_rel.sys;",
        "=r",
        [],
        dtype=tl.int32,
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
def _peer(peers, q):
    """Rank ``q``'s buffer, mapped into this rank. Symmetric buffers are page-aligned; saying so
    lets the stores through it vectorize to 16 B."""
    return tl.multiple_of(tl.load(peers + q), 16).to(tl.pointer_type(tl.int16))


@triton.jit
def _ack_send(peers, slot_base, rank, region, ack_off, WORLD: tl.constexpr):
    """Program 0 sends a 1-word non-sentinel ack to every remote peer in the active slot."""
    zero = tl.zeros((), dtype=tl.int16)
    off = slot_base + tl.cast(rank, tl.int64) * region + tl.cast(ack_off, tl.int64)
    for step in tl.static_range(1, WORLD):
        q = (rank + step) % WORLD
        tl.store(_peer(peers, q) + off, zero)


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
    peer_mask,
    P0: tl.constexpr,
    WORLD: tl.constexpr,
):
    """Poll up to four consecutive ranks ``[P0, P0 + 4)`` in parallel and accumulate into
    ``acc`` in strict ascending rank order.

    ``peer_mask`` is a bitmask of ranks contributing a non-zero partial for this row (all 1s in
    dense mode; active routed-expert ranks in sparse mode). Inactive remote peers are neither
    polled nor accumulated (equivalent to adding +0.0 in FP32, bit-identical to dense mode).
    """
    HAS0: tl.constexpr = P0 < WORLD
    HAS1: tl.constexpr = (P0 + 1) < WORLD
    HAS2: tl.constexpr = (P0 + 2) < WORLD
    HAS3: tl.constexpr = (P0 + 3) < WORLD

    act0 = (((peer_mask >> P0) & 1) != 0) if HAS0 else False
    act1 = (((peer_mask >> (P0 + 1)) & 1) != 0) if HAS1 else False
    act2 = (((peer_mask >> (P0 + 2)) & 1) != 0) if HAS2 else False
    act3 = (((peer_mask >> (P0 + 3)) & 1) != 0) if HAS3 else False

    rem0 = (P0 != rank) & act0 if HAS0 else False
    rem1 = ((P0 + 1) != rank) & act1 if HAS1 else False
    rem2 = ((P0 + 2) != rank) & act2 if HAS2 else False
    rem3 = ((P0 + 3) != rank) & act3 if HAS3 else False

    own0 = (P0 == rank) & act0 if HAS0 else False
    own1 = ((P0 + 1) == rank) & act1 if HAS1 else False
    own2 = ((P0 + 2) == rank) & act2 if HAS2 else False
    own3 = ((P0 + 3) == rank) & act3 if HAS3 else False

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
        acc += tl.where(
            rem0,
            w0.to(tl.bfloat16, bitcast=True).to(tl.float32),
            tl.where(own0, own_v.to(tl.float32), 0.0),
        )
    if HAS1:
        acc += tl.where(
            rem1,
            w1.to(tl.bfloat16, bitcast=True).to(tl.float32),
            tl.where(own1, own_v.to(tl.float32), 0.0),
        )
    if HAS2:
        acc += tl.where(
            rem2,
            w2.to(tl.bfloat16, bitcast=True).to(tl.float32),
            tl.where(own2, own_v.to(tl.float32), 0.0),
        )
    if HAS3:
        acc += tl.where(
            rem3,
            w3.to(tl.bfloat16, bitcast=True).to(tl.float32),
            tl.where(own3, own_v.to(tl.float32), 0.0),
        )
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
    peers,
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
    MULTICAST: tl.constexpr = False,
    SYNC_ACK: tl.constexpr = False,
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
            _ack_send(peers, slot_base, rank, region, ack_off, WORLD)
    lanes = tl.arange(0, BLOCK)
    in_row = lanes < ROW
    n_own = _rcount(rank, c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows)
    own = _offset(rank, c0, c1, c2, c3, c4, c5, c6, c7)
    widest = _rwidest(c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows)
    # Send: when MULTICAST is enabled (high-B decode), load each owned row from HBM ONCE,
    # sanitize SENTINEL once, write locally, and multicast rotated across all remote peers.
    if MULTICAST:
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
            for step in tl.static_range(1, WORLD):
                q = (rank + step) % WORLD
                dst = _peer(peers, q) + slot_base + rank * region + tl.cast(j, tl.int64) * ROW
                tl.store(dst + lanes, row, mask=in_row)
    else:
        for i in range(pid, n_own * WORLD, programs):
            j = i // WORLD
            q = (i % WORLD + rank) % WORLD
            row = _dispatch_row(
                codes, scales, ids, weights, row_off + j, lanes, CODES, SCALES, IDS, WEIGHTS
            )
            row = tl.where(row == SENTINEL, 0, row).to(tl.int16)
            if q == rank:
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
                dst = _peer(peers, q) + slot_base + rank * region + tl.cast(j, tl.int64) * ROW
                tl.store(dst + lanes, row, mask=in_row)
    # Receive: rank q's row j out of this rank's slot region q, clearing sentinels with
    # non-polluting streaming stores after the output writes.
    sentinel = tl.full([BLOCK], SENTINEL, tl.int16)
    for i in range(pid, WORLD * widest, programs):
        q = (i // widest + rank) % WORLD
        j = i % widest
        if (q != rank) & (j < _rcount(q, c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows)):
            src = (
                buf + slot_base + tl.cast(q, tl.int64) * region + tl.cast(j, tl.int64) * ROW + lanes
            )
            row = _poll(src, in_row)
            _dispatch_store(
                out_codes,
                out_scales,
                out_ids,
                out_weights,
                _offset(q, c0, c1, c2, c3, c4, c5, c6, c7) + row_off + j,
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
    peers,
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
    region,
    eps,
    sparse_ids,
    row_off,
    tile_rows,
    ack_off,
    H: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    NORM: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr = 0,
    TOPK: tl.constexpr = 0,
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

    When ``LOCAL_EXPERTS > 0`` and ``TOPK > 0``, ``sparse_ids`` (``[sum(c), TOPK]`` int32 global
    expert IDs already replicated by ``dispatch_kernel``) skips sending, polling, reducing, and
    sentinel-clearing all zero-hit peer rows (58.3% of traffic at DEP8 top-4) while preserving
    bit-identical FP32 rank-order summation.
    """
    USE_SPARSE: tl.constexpr = (LOCAL_EXPERTS > 0) & (TOPK > 0)
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    slot = tl.load(state, volatile=True)
    region = region.to(tl.int64)
    slot_base = slot.to(tl.int64) * WORLD * region
    if SYNC_ACK:
        if pid == 0:
            _ack_send(peers, slot_base, rank, region, ack_off, WORLD)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    widest = _rwidest(c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows)
    lo_e = rank * LOCAL_EXPERTS
    hi_e = lo_e + LOCAL_EXPERTS
    for i in range(pid, WORLD * widest, programs):
        q = (i % WORLD + rank) % WORLD
        j = i // WORLD
        if (q != rank) & (j < _rcount(q, c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows)):
            r = tl.cast(_offset(q, c0, c1, c2, c3, c4, c5, c6, c7) + row_off + j, tl.int64)
            send_row = True
            if USE_SPARSE:
                hit = False
                for k in tl.static_range(TOPK):
                    eid = tl.load(sparse_ids + r * TOPK + k)
                    hit = hit | ((eid >= lo_e) & (eid < hi_e))
                send_row = hit
            if send_row:
                words = tl.load(partial + r * H + cols, mask=live, other=0.0).to(
                    tl.int16, bitcast=True
                )
                words = tl.where(words == SENTINEL, 0, words).to(tl.int16)
                dst = _peer(peers, q) + slot_base + rank * region + tl.cast(j, tl.int64) * H
                tl.store(dst + cols, words, mask=live)
    n_own = _rcount(rank, c0, c1, c2, c3, c4, c5, c6, c7, row_off, tile_rows)
    own = _offset(rank, c0, c1, c2, c3, c4, c5, c6, c7)
    sentinel = tl.full([BLOCK], SENTINEL, tl.int16)
    all_peers: tl.constexpr = (1 << WORLD) - 1
    total_experts: tl.constexpr = WORLD * LOCAL_EXPERTS
    for j in range(pid, n_own, programs):
        slot_row = tl.cast(j, tl.int64) * H + cols
        io_row = tl.cast(row_off + j, tl.int64) * H + cols
        r_own = tl.cast(own + row_off + j, tl.int64)
        if USE_SPARSE:
            peer_mask = tl.full((), 0, tl.int32)
            for k in tl.static_range(TOPK):
                eid = tl.load(sparse_ids + r_own * TOPK + k)
                valid_e = (eid >= 0) & (eid < total_experts)
                owner_p = tl.where(valid_e, eid // LOCAL_EXPERTS, 0)
                peer_mask = peer_mask | tl.where(valid_e, 1 << owner_p, 0)
            own_active = ((peer_mask >> rank) & 1) != 0
        else:
            peer_mask = tl.full((), all_peers, tl.int32)
            own_active = True
        own_v = tl.load(partial + r_own * H + cols, mask=live & own_active, other=0.0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for wave_base in tl.static_range(0, WORLD, 4):
            acc = _poll_wave4(
                buf,
                slot_base,
                region,
                slot_row,
                live,
                rank,
                own_v,
                acc,
                peer_mask,
                wave_base,
                WORLD,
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
            if (p != rank) & (((peer_mask >> p) & 1) != 0):
                tl.store(
                    buf + slot_base + tl.cast(p, tl.int64) * region + slot_row,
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
