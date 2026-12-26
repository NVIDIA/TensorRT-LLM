# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton Lamport all-gather kernel for TP-split decode index selection."""

from __future__ import annotations

import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

SLOTS = 3
SENTINEL = -(2**31)
BLOCK = 1024
PROGRAMS = 256


@triton.jit
def _dst_words(dst_rows, g, m, width, ROW_MAP: tl.constexpr):
    if ROW_MAP:
        g32 = g.to(tl.int32)
        row = g32 // width
        to = tl.load(dst_rows + row, mask=m, other=0).to(tl.int64)
        return to * width + (g32 - row * width)
    return g


@triton.jit(do_not_specialize=["share", "rank", "slot_words", "width"])
def _lamport_allgather_kernel(
    src,
    dst,
    args,
    state,
    share,
    rank,
    slot_words,
    dst_rows,
    width,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_MAP: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    # Ensure every warp reads the current slot/prev_share before any warp can rotate state.
    tl.debug_barrier()
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    own0 = rank.to(tl.int64) * share
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        m = w < share
        out = dst + _dst_words(dst_rows, own0 + w, m, width, ROW_MAP)
        v = tl.load(src + w, mask=m, other=0)
        tl.store(out, v, mask=m)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, v, mask=m)
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], -2147483648, tl.int32),
                    mask=w < prev_share,
                )
    # Synchronize all warps in the CTA before advancing the global completion counter.
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * share.to(tl.int64)
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                out = dst + _dst_words(dst_rows, q0 + w, m, width, ROW_MAP)
                v = tl.load(local + slot_off + q0 + w, mask=m, other=0, volatile=True)
                pending = tl.sum(((v == -2147483648) & m).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(local + slot_off + q0 + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == -2147483648) & m).to(tl.int32), axis=0)
                tl.store(out, v, mask=m)
