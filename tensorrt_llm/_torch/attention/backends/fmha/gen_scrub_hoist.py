# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLM_FP8_GEN_SCRUB_HOIST`` (default on; ``0`` turns it off): the generation V-tail zeroing and window-start scrub
of every layer of a decode step in ONE launch, at the step's first layer, instead of one to three launches per layer.

With ``TRTLLM_FP8_GEN_ZERO_V_TAIL=1`` (and the window-start scrub it turns on) every layer's ``run_generation`` of
``flashinfer_trtllm_gen`` runs, between its generation preprocess and its decode FMHA, ``zero_v_tails`` (V rows at
and past each sequence's KV length in its last page set to 0) and, on a sliding-window layer, ``scrub_window_start``
on its V pages (audited) and K pages (the non-finite bytes of the rows before the window start, in the page holding
the first in-window key, set to 0). On the Muse Spark DEP16 gen step that is 62 + 2 x 46 = 154 launches of
~4.4 us (grid sequences x KV heads, <= 2 KiB each): ~0.67 ms per step of launch-bound kernels.

What each of them writes depends only on the step's block tables, KV lengths, query length and window -- all final
before the step's first layer -- and is disjoint from what the step itself writes into the layer's pages: the
step's K/V append (built-in preprocess or ``prep_append_fold``) writes rows ``[n - q, n)``, the tail zeroing rows
``>= n`` of the last page, the scrub rows ``< n - q + 1 - window`` (``window >= 2``). Nothing else writes a layer's
pages between the step's first layer and that layer's FMHA. So running every layer's zeroing and scrub at the first
layer, before the other layers' appends, writes the same bytes: the KV pool is bitwise the per-layer result (on every
page a live request owns; a page several sequences share -- the CUDA-graph padding dummy's -- sees the same zeroing
too, but there the padding rows' appends race in the per-layer path as well).

The one launch (``_hoist_kernel``): grid (sequence, KV head, layer); the program of layer l does what layer l's
three per-layer programs of that (sequence, head) did, in their order (V tail, V scrub, K scrub), with their
arithmetic copied (``flashinfer_trtllm_gen._zero_v_tail_kernel`` / ``_scrub_ws_kernel``), reading layer l's pool
address, its cache pool index, its cyclic window and its flags from a device descriptor table (written eagerly,
outside any capture). The window is decided on the device from the layer's cyclic window and the step's
``max_past_kv_length`` (``computeWindowLeft``). ``TRTLLM_GEN_V_TAIL_AUDIT`` keeps its counters: the same slots
(``target``, ``target_ws``), the same per-(sequence, head) increments, mirrored to the host after the launch.
``TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE=<K>`` (``flashinfer_trtllm_gen``; K >= 2): the slots are host-mapped (no mirroring
copy) and a launch runs the audit's reads only on the layers with (layer + step) % K == 0 (``step``: this device's
hoisted launches so far, ``rotation`` / ``rotation_step``), the unaudited code on the others: the same bytes written,
every layer audited once every K steps.

Engagement (host side, ``ScrubHoist.layer_call`` from ``run_generation``; never a device sync):

* the first EAGER generation forward registers its layers (one entry per attention module in call order, with its
  static facts) and runs the per-layer kernels; the next call of the first registered module seals the registry if
  every entry saw the same step facts (KV lengths tensor, block-offset tensor, batch, sequence offset, query length,
  ``max_past_kv_length``) as the first one -- otherwise the hoist stays off (one WARNING);
* afterwards, on every forward, the first registered layer's call launches the one kernel (it needs a uniform query
  length, or, on a multi-token-generation (DFlash verify) step, the ``cu_seqlens`` every layer reads -- the same
  address on every layer, checked at the seal and per step) and records the step facts, and every
  other registered layer whose facts match skips its per-layer calls; a registered layer whose facts differ from
  the recorded ones after the hoisted launch raises (its tail would have been zeroed at the wrong lengths);
* a layer skips at most once per launch (a second call in one forward, or a step whose first layer was not called,
  runs per layer);
* audit caveat: the V scrub's IN-WINDOW count reads the whole window-start page; with a window no wider than about
  one page plus the query length that page can hold the rows the step appends, which the hoisted launch reads before
  the append (counters ``target_ws[2:4]`` may then differ; bytes written never do). Muse Spark: window 2048, page 32;
* the descriptor table is rebuilt eagerly when a layer's pool address changes (the KV-cache re-creation after the
  estimation); a capture that finds it stale runs the per-layer kernels (one WARNING).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

_FP8_GEN_SCRUB_HOIST = os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST", "1").strip() == "1"
#: The kernel shape: one program per (sequence, layer) over all heads (default), or ``=1``: one per (sequence, head,
#: layer) (``_hoist_kernel``, the first version); warps of the per-(sequence, layer) program.
_HOIST_PER_HEAD = int(os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST_PER_HEAD", "0") or 0)
_HOIST_WARPS = int(os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST_WARPS", "4") or 4)
#: KV heads per program: B300 sweep (26 sequences x 16 heads x 62 layers, verify step) best 4 unaudited (33.8 us),
#: 2 audited (85.2 us; the audit reads every window-start page whole); env overrides both.
_HOIST_HEADS_PER_PROGRAM = int(os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST_HEADS", "0") or 0)
_HOIST_CHUNK = int(os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST_CHUNK", "512") or 512)
#: Diagnostic (bench A/B only): the audited tail adds unconditionally, as the per-layer kernel does.
_DIAG_UNMASKED_TAIL_ATOMICS = os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST_DIAG_UNMASKED", "0") == "1"

#: Descriptor columns: pool address, cache pool index, cyclic window, flags (bit 0 zero the V tail, bit 1 scrub).
DESC_COLS = 4
FLAG_ZERO = 1
FLAG_SCRUB = 2
#: Rows of the process's descriptor buffer (layers); more layers reallocate it (one WARNING).
DESC_CAPACITY = 128


def enabled() -> bool:
    return _FP8_GEN_SCRUB_HOIST


@triton.jit
def _scrub_one(
    pool,
    trow,
    n,
    q,
    window,
    h,
    page_stride,
    head_stride,
    counts,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    AUDIT: tl.constexpr,
    MASK: tl.constexpr,
):
    # flashinfer_trtllm_gen._scrub_ws_kernel, one (sequence, head), its table row ``trow``
    ws = n - q + 1 - window
    ok = (ws > 0) & (q > 0)
    wsb = tl.maximum(ws, 0) // PAGE
    lead = ws - wsb * PAGE
    page = tl.load(trow + wsb, mask=ok, other=-1).to(tl.int64)
    ok = ok & (page >= 0)
    base = pool + tl.maximum(page, 0) * page_stride + h * head_stride
    lead_n = tl.where(ok, lead * ROW, 0)
    all_n = tl.where(ok, PAGE * ROW, 0)
    if AUDIT:
        span = all_n
    else:
        span = lead_n
    fixed = tl.zeros([BLOCK], dtype=tl.int32)
    inwin = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, PAGE * ROW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < span
        x = tl.load(base + offs, mask=m, other=0)
        nonfinite = ((x & MASK) == MASK) & m
        fix = nonfinite & (offs < lead_n)
        tl.store(base + offs, tl.zeros([BLOCK], dtype=tl.uint8), mask=fix)
        fixed += fix.to(tl.int32)
        if AUDIT:
            inwin += (nonfinite & (offs >= lead_n)).to(tl.int32)
    if AUDIT:
        f = tl.sum(fixed, axis=0).to(tl.int64)
        w = tl.sum(inwin, axis=0).to(tl.int64)
        tl.atomic_add(counts, f, mask=f > 0)
        tl.atomic_add(counts + 1, (f > 0).to(tl.int64), mask=f > 0)
        tl.atomic_add(counts + 2, w, mask=w > 0)
        tl.atomic_add(counts + 3, (w > 0).to(tl.int64), mask=w > 0)


@triton.jit
def _hoist_kernel(
    desc,
    table,
    lens,
    cu,
    counts_t,
    counts_ws,
    t_pool_stride,
    t_seq_stride,
    t_kv_stride,
    page_stride,
    head_stride,
    seq_offset,
    q_const,
    max_past,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    AUDIT_T: tl.constexpr,
    AUDIT_WS: tl.constexpr,
    MASK: tl.constexpr,
    USE_CU: tl.constexpr,
    UNMASKED_TAIL_ATOMICS: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)
    # pool bases are block-aligned (``buildFlashinferTrtllmGenPagedKvCacheBuffers``: pool + layer x 2 x block bytes),
    # checked at registration: the hint lets the 16-byte vectorized accesses through the int -> pointer cast
    addr = tl.multiple_of(tl.load(desc + layer * 4), 256)
    pidx = tl.load(desc + layer * 4 + 1)
    cyclic = tl.load(desc + layer * 4 + 2)
    flags = tl.load(desc + layer * 4 + 3)
    pool = addr.to(tl.pointer_type(tl.uint8))
    n = tl.load(lens + b).to(tl.int64)
    row = table + pidx * t_pool_stride + (seq_offset + b).to(tl.int64) * t_seq_stride
    if (flags & 1) != 0:
        # flashinfer_trtllm_gen._zero_v_tail_kernel, one (sequence, head), the V row of the table
        rem = n % PAGE
        valid = (n > 0) & (rem > 0)
        last = tl.maximum(n - 1, 0) // PAGE
        page = tl.load(row + t_kv_stride + last, mask=valid, other=0).to(tl.int64)
        base = pool + page * page_stride + h * head_stride + rem * ROW
        count = tl.where(valid, (PAGE - rem) * ROW, 0)
        hits = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(0, PAGE * ROW, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < count
            if AUDIT_T:
                x = tl.load(base + offs, mask=m, other=0)
                hits += (((x & MASK) == MASK) & m).to(tl.int32)
            tl.store(base + offs, tl.zeros([BLOCK], dtype=tl.uint8), mask=m)
        if AUDIT_T:
            total = tl.sum(hits, axis=0).to(tl.int64)
            # Only a (sequence, head) that held a non-finite value adds (adding 0 changes nothing): the per-layer
            # kernel adds unconditionally, which for 154 launches of 416 programs is spread over the step, but one
            # launch of 62 x 416 programs all hitting these two words serializes on them.
            if UNMASKED_TAIL_ATOMICS:
                tl.atomic_add(counts_t, total)
                tl.atomic_add(counts_t + 1, (total > 0).to(tl.int64))
            else:
                tl.atomic_add(counts_t, total, mask=total > 0)
                tl.atomic_add(counts_t + 1, (total > 0).to(tl.int64), mask=total > 0)
    if (flags & 2) != 0:
        window_left = tl.where((cyclic > 0) & (cyclic < max_past), cyclic - 1, -1)
        if window_left >= 0:
            if USE_CU:
                # the multi-token verify step: this sequence's query rows from the cumulative query lengths
                q = (tl.load(cu + b + 1) - tl.load(cu + b)).to(tl.int64)
            else:
                q = n * 0 + q_const
            # V pages (audited), then K pages: the per-layer call order
            _scrub_one(
                pool,
                row + t_kv_stride,
                n,
                q,
                window_left + 1,
                h,
                page_stride,
                head_stride,
                counts_ws,
                PAGE,
                ROW,
                BLOCK,
                AUDIT_WS,
                MASK,
            )
            _scrub_one(
                pool,
                row,
                n,
                q,
                window_left + 1,
                h,
                page_stride,
                head_stride,
                counts_ws,
                PAGE,
                ROW,
                BLOCK,
                False,
                MASK,
            )


@triton.jit
def _scrub_heads(
    pool,
    trow,
    n,
    q,
    window,
    h0,
    page_stride,
    head_stride,
    counts,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    CHUNK: tl.constexpr,
    AUDIT: tl.constexpr,
    MASK: tl.constexpr,
):
    # _scrub_one for a block of HEADS KV heads of the (sequence, layer): [HEADS, CHUNK] tiles over the page
    ws = n - q + 1 - window
    ok = (ws > 0) & (q > 0)
    wsb = tl.maximum(ws, 0) // PAGE
    lead = ws - wsb * PAGE
    page = tl.load(trow + wsb, mask=ok, other=-1).to(tl.int64)
    ok = ok & (page >= 0)
    hh = h0 + tl.arange(0, HEADS)
    base = pool + tl.maximum(page, 0) * page_stride + hh[:, None] * head_stride
    lead_n = tl.where(ok, lead * ROW, 0)
    all_n = tl.where(ok, PAGE * ROW, 0)
    if AUDIT:
        span = all_n
    else:
        span = lead_n
    f = tl.zeros([HEADS], dtype=tl.int32)
    w = tl.zeros([HEADS], dtype=tl.int32)
    for c in range(0, PAGE * ROW, CHUNK):
        ww = c + tl.arange(0, CHUNK)
        m = (ww < span)[None, :] & (hh >= 0)[:, None]
        x = tl.load(base + ww[None, :], mask=m, other=0)
        nonfinite = ((x & MASK) == MASK) & m
        fix = nonfinite & (ww < lead_n)[None, :]
        tl.store(base + ww[None, :], tl.zeros([HEADS, CHUNK], dtype=tl.uint8), mask=fix)
        if AUDIT:
            f += tl.sum(fix.to(tl.int32), axis=1)
            w += tl.sum((nonfinite & (ww >= lead_n)[None, :]).to(tl.int32), axis=1)
    if AUDIT:
        fs = tl.sum(f, axis=0).to(tl.int64)
        fc = tl.sum((f > 0).to(tl.int64), axis=0)
        wsum = tl.sum(w, axis=0).to(tl.int64)
        wc = tl.sum((w > 0).to(tl.int64), axis=0)
        tl.atomic_add(counts, fs, mask=fs > 0)
        tl.atomic_add(counts + 1, fc, mask=fc > 0)
        tl.atomic_add(counts + 2, wsum, mask=wsum > 0)
        tl.atomic_add(counts + 3, wc, mask=wc > 0)


@triton.jit
def _tail_heads(
    pool,
    row,
    n,
    hh,
    t_kv_stride,
    page_stride,
    head_stride,
    counts_t,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    CHUNK: tl.constexpr,
    AUDIT: tl.constexpr,
    MASK: tl.constexpr,
):
    # flashinfer_trtllm_gen._zero_v_tail_kernel for a block of HEADS KV heads of the (sequence, layer)
    rem = n % PAGE
    valid = (n > 0) & (rem > 0)
    last = tl.maximum(n - 1, 0) // PAGE
    page = tl.load(row + t_kv_stride + last, mask=valid, other=0).to(tl.int64)
    # the tail of each head: bytes [rem x ROW, PAGE x ROW) of its rows
    start = tl.where(valid, rem * ROW, PAGE * ROW)
    base = pool + page * page_stride + hh[:, None] * head_stride
    hits = tl.zeros([HEADS], dtype=tl.int32)
    for c in range(0, PAGE * ROW, CHUNK):
        ww = c + tl.arange(0, CHUNK)
        m = (ww >= start)[None, :] & (hh >= 0)[:, None]
        if AUDIT:
            x = tl.load(base + ww[None, :], mask=m, other=0)
            hits += tl.sum((((x & MASK) == MASK) & m).to(tl.int32), axis=1)
        tl.store(base + ww[None, :], tl.zeros([HEADS, CHUNK], dtype=tl.uint8), mask=m)
    if AUDIT:
        total = tl.sum(hits, axis=0).to(tl.int64)
        heads_hit = tl.sum((hits > 0).to(tl.int64), axis=0)
        tl.atomic_add(counts_t, total, mask=total > 0)
        tl.atomic_add(counts_t + 1, heads_hit, mask=heads_hit > 0)


@triton.jit
def _hoist_heads_kernel(
    desc,
    table,
    lens,
    cu,
    counts_t,
    counts_ws,
    rot,
    t_pool_stride,
    t_seq_stride,
    t_kv_stride,
    page_stride,
    head_stride,
    seq_offset,
    q_const,
    max_past,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    CHUNK: tl.constexpr,
    AUDIT_T: tl.constexpr,
    AUDIT_WS: tl.constexpr,
    MASK: tl.constexpr,
    USE_CU: tl.constexpr,
    SAMPLE: tl.constexpr,
):
    """``_hoist_kernel`` with one program per (sequence, block of HEADS KV heads, layer): the page lookups
    (descriptor, length, table) once per block instead of once per head, [HEADS, CHUNK] tiles over the page.
    Same bytes, same audit totals. ``SAMPLE`` (>= 2, ``TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE``): the audited code only on the
    layers with (layer + rot[0]) % SAMPLE == 0, the unaudited code on the others (the same bytes)."""
    b = tl.program_id(0)
    h0 = tl.program_id(1) * HEADS
    layer = tl.program_id(2).to(tl.int64)
    full = layer >= 0
    if SAMPLE > 0:
        # rot[0] changes only between launches (rotation_step); L2 read: no stale L1 line of an earlier launch
        full = ((layer + tl.load(rot, cache_modifier=".cg")) % SAMPLE) == 0
    addr = tl.multiple_of(tl.load(desc + layer * 4), 256)
    pidx = tl.load(desc + layer * 4 + 1)
    cyclic = tl.load(desc + layer * 4 + 2)
    flags = tl.load(desc + layer * 4 + 3)
    pool = addr.to(tl.pointer_type(tl.uint8))
    n = tl.load(lens + b).to(tl.int64)
    row = table + pidx * t_pool_stride + (seq_offset + b).to(tl.int64) * t_seq_stride
    hh = h0 + tl.arange(0, HEADS)
    if (flags & 1) != 0:
        if SAMPLE > 0:
            if full:
                _tail_heads(
                    pool,
                    row,
                    n,
                    hh,
                    t_kv_stride,
                    page_stride,
                    head_stride,
                    counts_t,
                    HEADS,
                    PAGE,
                    ROW,
                    CHUNK,
                    AUDIT_T,
                    MASK,
                )
            else:
                _tail_heads(
                    pool,
                    row,
                    n,
                    hh,
                    t_kv_stride,
                    page_stride,
                    head_stride,
                    counts_t,
                    HEADS,
                    PAGE,
                    ROW,
                    CHUNK,
                    False,
                    MASK,
                )
        else:
            _tail_heads(
                pool,
                row,
                n,
                hh,
                t_kv_stride,
                page_stride,
                head_stride,
                counts_t,
                HEADS,
                PAGE,
                ROW,
                CHUNK,
                AUDIT_T,
                MASK,
            )
    if (flags & 2) != 0:
        window_left = tl.where((cyclic > 0) & (cyclic < max_past), cyclic - 1, -1)
        if window_left >= 0:
            if USE_CU:
                q = (tl.load(cu + b + 1) - tl.load(cu + b)).to(tl.int64)
            else:
                q = n * 0 + q_const
            if SAMPLE > 0:
                if full:
                    _scrub_heads(
                        pool,
                        row + t_kv_stride,
                        n,
                        q,
                        window_left + 1,
                        h0,
                        page_stride,
                        head_stride,
                        counts_ws,
                        HEADS,
                        PAGE,
                        ROW,
                        CHUNK,
                        AUDIT_WS,
                        MASK,
                    )
                else:
                    _scrub_heads(
                        pool,
                        row + t_kv_stride,
                        n,
                        q,
                        window_left + 1,
                        h0,
                        page_stride,
                        head_stride,
                        counts_ws,
                        HEADS,
                        PAGE,
                        ROW,
                        CHUNK,
                        False,
                        MASK,
                    )
            else:
                _scrub_heads(
                    pool,
                    row + t_kv_stride,
                    n,
                    q,
                    window_left + 1,
                    h0,
                    page_stride,
                    head_stride,
                    counts_ws,
                    HEADS,
                    PAGE,
                    ROW,
                    CHUNK,
                    AUDIT_WS,
                    MASK,
                )
            _scrub_heads(
                pool,
                row,
                n,
                q,
                window_left + 1,
                h0,
                page_stride,
                head_stride,
                counts_ws,
                HEADS,
                PAGE,
                ROW,
                CHUNK,
                False,
                MASK,
            )


@triton.jit
def _rotation_step_kernel(rot, mirror):
    # one thread: the next launch's step, and its host-mapped mirror (the audit thread's step count)
    s = tl.load(rot) + 1
    tl.store(rot, s)
    tl.store(mirror, s)


#: ``TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE``: per device, (step counter [1] int64 on the device, its host-mapped mirror).
_ROTATION: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


def rotation(device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The sampled audit's ``(step counter, host-mapped mirror)`` of ``device``: created on an eager call (None inside
    a capture until then: that graph audits every layer)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    state = _ROTATION.get(index)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        state = (
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int64, pin_memory=prefer_pinned()),
        )
        _ROTATION[index] = state
    return state


def rotation_step(state: Tuple[torch.Tensor, torch.Tensor]) -> None:
    """Advance the step counter after a hoisted launch (one 1-thread kernel on the current stream)."""
    _rotation_step_kernel[(1,)](state[0], state[1], num_warps=1)


def _pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


def window_left_of(cyclic: int, max_past: int, chunk: int) -> int:
    """``computeWindowLeft`` (trtllmGenQKVProcessOp.cpp) of a non-cross layer."""
    if chunk != 0 and cyclic < max_past:
        raise ValueError("chunked attention and sliding-window attention together")
    return cyclic - 1 if 0 < cyclic < max_past else -1


def launch(
    desc: torch.Tensor,
    block_offsets: torch.Tensor,
    kv_lens: torch.Tensor,
    batch: int,
    seq_offset: int,
    q_len: Optional[int],
    max_past: int,
    heads: int,
    page: int,
    dim: int,
    page_stride: int,
    head_stride: int,
    counts_t: Optional[torch.Tensor] = None,
    counts_ws: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    sample: int = 0,
    rot: Optional[torch.Tensor] = None,
) -> None:
    """The one launch over ``desc``'s layers (``[layers, 4]`` int64: pool address, pool index, cyclic window, flags)
    on 8-bit pools ``[blocks, heads, page, dim]`` (byte strides ``page_stride`` / ``head_stride``); ``block_offsets``
    ``[pools, sequences, 2 (K, V), max pages]`` int32 (unit last stride), rows ``seq_offset .. + batch``. ``sample``
    >= 2 with ``rot`` (``rotation``'s step counter) and the audit on: the audited code only on the layers with
    (layer + step) % sample == 0 (the per-(sequence, head, layer) kernel shape audits every layer)."""
    if batch <= 0 or desc.shape[0] == 0:
        return
    if (q_len is None) == (cu_seqlens is None):
        raise ValueError("scrub hoist: exactly one of a uniform q_len and cu_seqlens")
    if block_offsets.stride(-1) != 1 or block_offsets.dim() != 4:
        raise ValueError(
            "scrub hoist: block offsets [pools, sequences, 2, pages] with a unit last stride"
        )
    from .flashinfer_trtllm_gen import _NONFINITE_MASK, triton_next_pow2

    dummy = kv_lens
    audited = counts_t is not None or counts_ws is not None
    sampled = audited and rot is not None and sample >= 2
    hb = min(_HOIST_HEADS_PER_PROGRAM or (2 if audited else 4), heads)
    if (
        _HOIST_PER_HEAD != 1
        and not _DIAG_UNMASKED_TAIL_ATOMICS
        and _pow2(hb)
        and heads % hb == 0
        and _pow2(page * dim)
        and _pow2(_HOIST_CHUNK)
    ):
        _hoist_heads_kernel[(batch, heads // hb, desc.shape[0])](
            desc,
            block_offsets,
            kv_lens,
            cu_seqlens if cu_seqlens is not None else dummy,
            counts_t if counts_t is not None else dummy,
            counts_ws if counts_ws is not None else dummy,
            rot if sampled else dummy,
            block_offsets.stride(0),
            block_offsets.stride(1),
            block_offsets.stride(2),
            int(page_stride),
            int(head_stride),
            int(seq_offset),
            int(q_len) if q_len is not None else 0,
            int(max_past),
            HEADS=hb,
            PAGE=page,
            ROW=dim,
            CHUNK=min(_HOIST_CHUNK, page * dim),
            AUDIT_T=counts_t is not None,
            AUDIT_WS=counts_ws is not None,
            MASK=_NONFINITE_MASK[1],
            USE_CU=cu_seqlens is not None,
            SAMPLE=int(sample) if sampled else 0,
            num_warps=_HOIST_WARPS,
        )
        return
    _hoist_kernel[(batch, heads, desc.shape[0])](
        desc,
        block_offsets,
        kv_lens,
        cu_seqlens if cu_seqlens is not None else dummy,
        counts_t if counts_t is not None else dummy,
        counts_ws if counts_ws is not None else dummy,
        block_offsets.stride(0),
        block_offsets.stride(1),
        block_offsets.stride(2),
        int(page_stride),
        int(head_stride),
        int(seq_offset),
        int(q_len) if q_len is not None else 0,
        int(max_past),
        PAGE=page,
        ROW=dim,
        BLOCK=min(triton_next_pow2(page * dim), 4096),
        AUDIT_T=counts_t is not None,
        AUDIT_WS=counts_ws is not None,
        MASK=_NONFINITE_MASK[1],
        USE_CU=cu_seqlens is not None,
        UNMASKED_TAIL_ATOMICS=_DIAG_UNMASKED_TAIL_ATOMICS,
    )


@dataclass(frozen=True)
class LayerFacts:
    """What a layer's per-layer calls are fixed by, apart from the step (static over the run)."""

    layer_idx: int
    heads: int
    dim: int
    page: int
    kv_factor: int
    total_num_blocks: int
    quant_mode: int
    dtype: Any
    cyclic: int
    chunk: int
    zero: bool
    scrub: bool


@dataclass(frozen=True)
class StepFacts:
    """What a layer's per-layer calls of one step read besides its pool: the same for every layer of a step."""

    lens_ptr: int
    offsets_ptr: int
    batch: int
    seq_offset: int
    q_len: Optional[int]
    max_past: int
    #: the multi-token verify step's cumulative query lengths (``cu_seqlens``) address, or None (uniform ``q_len``)
    cu_ptr: Optional[int] = None


class ScrubHoist:
    """The process's registry of the generation layers and the per-step engagement (module docstring)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.entries: List[
            Tuple[int, LayerFacts, StepFacts]
        ] = []  # (id(attn), facts, step facts seen)
        self.index: Dict[int, int] = {}
        self.sealed = False
        self.disabled: Optional[str] = None
        self.desc: Optional[torch.Tensor] = None
        self.desc_rows: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
        self.epoch: Optional[StepFacts] = None
        self.pending: set = set()
        self.launches = 0
        self.skips = 0
        self._warned: set = set()

    # ---------------------------------------------------------------- host
    def _warn_once(self, key: str, text: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(text)

    def _seal(self) -> None:
        first = self.entries[0][2]
        differ = [f.layer_idx for _, f, s in self.entries if s != first]
        geometry = {(f.heads, f.dim, f.page) for _, f, _ in self.entries}
        if differ:
            self.disabled = (
                f"layers {differ} read other step tensors than layer {self.entries[0][1].layer_idx}"
            )
        elif len(geometry) != 1:
            self.disabled = f"layers of different KV geometries {sorted(geometry)}"
        elif any(f.chunk != 0 for _, f, _ in self.entries):
            self.disabled = "a layer with chunked attention"
        elif not any(f.zero or f.scrub for _, f, _ in self.entries):
            self.disabled = "no layer zeroes or scrubs"
        if self.disabled is not None:
            self._warn_once(
                "disabled", f"TRTLLM_FP8_GEN_SCRUB_HOIST: off ({self.disabled}); per-layer zeroing"
            )
        self.index = {key: i for i, (key, _, _) in enumerate(self.entries)}
        self.sealed = True
        logger.info(
            f"TRTLLM_FP8_GEN_SCRUB_HOIST: {len(self.entries)} generation layers registered "
            f"({sum(f.zero for _, f, _ in self.entries)} zero the V tail, "
            f"{sum(f.scrub for _, f, _ in self.entries)} may scrub the window start)"
            + ("" if self.disabled is None else f"; OFF: {self.disabled}")
        )

    def _pool_rows(self, meta: Any) -> Tuple[Tuple[int, int, int, int], ...]:
        """``(pool address, pool index, cyclic, flags)`` of every entry, from the step's pool pointers (host only)."""
        from tensorrt_llm.bindings.internal import thop

        offsets = meta.kv_cache_block_offsets
        rows = []
        for _, f, _ in self.entries:
            pool, tables, _scales = thop.build_trtllm_gen_kv_cache_metadata(
                meta.host_kv_cache_pool_pointers,
                meta.host_kv_cache_pool_mapping,
                meta.kv_cache_block_offsets,
                f.layer_idx,
                f.heads,
                f.page,
                f.dim,
                f.kv_factor,
                f.total_num_blocks,
                f.quant_mode,
                0,
                1,
                f.dtype,
            )
            # the pool index the per-layer call selects (``kv_cache_block_offsets.select(0, poolIndex)``)
            pool_index, rest = divmod(
                int(tables.data_ptr()) - int(offsets.data_ptr()),
                offsets.stride(0) * offsets.element_size(),
            )
            if rest:
                raise RuntimeError(
                    "TRTLLM_FP8_GEN_SCRUB_HOIST: a layer's block table is not a pool row of the offsets"
                )
            if int(pool.data_ptr()) % 256:
                raise RuntimeError(
                    f"TRTLLM_FP8_GEN_SCRUB_HOIST: layer {f.layer_idx}'s pool base "
                    f"is not 256-byte aligned"
                )
            rows.append(
                (
                    int(pool.data_ptr()),
                    pool_index,
                    int(f.cyclic),
                    (FLAG_ZERO if f.zero else 0) | (FLAG_SCRUB if f.scrub else 0),
                )
            )
        return tuple(rows)

    def _descriptors(
        self, meta: Any, device: torch.device, capturing: bool
    ) -> Optional[torch.Tensor]:
        rows = self._pool_rows(meta)
        if rows == self.desc_rows and self.desc is not None:
            return self.desc
        if capturing:
            self._warn_once(
                "stale",
                "TRTLLM_FP8_GEN_SCRUB_HOIST: the pool addresses changed and a CUDA-graph capture "
                "cannot rewrite the descriptors; this graph zeroes per layer",
            )
            return None
        host = torch.tensor(rows, dtype=torch.int64).reshape(-1, DESC_COLS)
        buf = getattr(self, "desc_buf", None)
        if buf is None or buf.shape[0] < host.shape[0] or buf.device != device:
            # One buffer for the process (capacity >= every registration): a graph captured earlier keeps reading
            # the current addresses through it, never a freed tensor.
            buf = torch.zeros(
                (max(host.shape[0], DESC_CAPACITY), DESC_COLS), dtype=torch.int64, device=device
            )
            if getattr(self, "desc_buf", None) is not None:
                logger.warning(
                    "TRTLLM_FP8_GEN_SCRUB_HOIST: descriptor buffer reallocated (more layers than before)"
                )
            self.desc_buf = buf
        buf[: host.shape[0]].copy_(host)  # in place (eager only)
        self.desc = buf[: host.shape[0]]
        self.desc_rows = rows
        return self.desc

    def layer_call(
        self,
        attn: Any,
        layer: LayerFacts,
        step: StepFacts,
        kv_pool: torch.Tensor,
        meta: Any,
        kv_lens: torch.Tensor,
        window_left: int,
        audit: Tuple[Any, Any] = (None, None),
        cu_seqlens: Optional[torch.Tensor] = None,
        sample: int = 0,
        rot: Optional[torch.Tensor] = None,
    ) -> bool:
        """``run_generation``'s question for one layer call: True when this call's V-tail zeroing and window-start
        scrub are done (by the hoisted launch this step: the first layer launches it), False to run them per layer.

        Raises:
            RuntimeError: a layer the hoisted launch covered this step whose call reads other step facts.
        """
        key = id(attn)
        capturing = torch.cuda.is_current_stream_capturing()
        if not self.sealed:
            if self.disabled is not None:
                return False
            if self.entries and self.entries[0][0] == key:
                self._seal()  # host only: also at the first layer of a capture right after the registration forward
            else:
                if capturing:
                    return False
                if key in {
                    k for k, _, _ in self.entries
                }:  # not the first module: restart the registration
                    self.entries = []
                self.entries.append((key, layer, step))
                if kv_pool.is_cuda:
                    # keep the descriptors current while registering (eager): a capture that seals the registry
                    # (the engine's single eager warm-up of a batch size was the registration forward) finds them
                    self._descriptors(meta, kv_pool.device, False)
                return False
        if self.disabled is not None:
            return False
        index = self.index.get(key)
        if index is None:
            return False
        if index == 0:
            self.epoch = None
            if layer != self.entries[0][1]:
                # A layer's static facts changed (e.g. the registration forward ran on the KV-cache
                # estimation's pools; the served cache has another total_num_blocks). Register again from this forward
                # (eager); a capture meanwhile records the per-layer calls.
                old = self.entries[0][1]
                changed = [
                    f
                    for f in LayerFacts.__dataclass_fields__
                    if getattr(old, f) != getattr(layer, f)
                ]
                if capturing:
                    self._warn_once(
                        "static_capture",
                        f"TRTLLM_FP8_GEN_SCRUB_HOIST: layer facts changed ({changed}) "
                        "inside a capture: this graph zeroes per layer",
                    )
                    return False
                logger.info(
                    f"TRTLLM_FP8_GEN_SCRUB_HOIST: layer facts changed ({changed}); registering again"
                )
                self.entries = [(key, layer, step)]
                self.index = {}
                self.sealed = False
                self.desc_rows = None
                if kv_pool.is_cuda:
                    self._descriptors(meta, kv_pool.device, False)
                return False
            if (
                (step.q_len is None) == (cu_seqlens is None)
                or not kv_pool.is_cuda
                or kv_pool.element_size() != 1
            ):
                return False
            desc = self._descriptors(meta, kv_pool.device, capturing)
            if desc is None:
                return False
            if int(kv_pool.data_ptr()) != self.desc_rows[0][0]:
                raise RuntimeError(
                    "TRTLLM_FP8_GEN_SCRUB_HOIST: the first layer's pool is not its descriptor's"
                )
            heads, page, dim = kv_pool.shape[1:]
            counts_t, counts_ws = audit
            launch(
                desc,
                meta.kv_cache_block_offsets,
                kv_lens,
                step.batch,
                step.seq_offset,
                step.q_len,
                step.max_past,
                heads,
                page,
                dim,
                kv_pool.stride(0),
                kv_pool.stride(1),
                counts_t,
                counts_ws,
                cu_seqlens if step.q_len is None else None,
                sample=sample,
                rot=rot,
            )
            self.epoch = step
            self.pending = set(range(1, len(self.entries)))
            self.launches += 1
            return True
        epoch = self.epoch
        if epoch is None or index not in self.pending:
            # no launch this step, or this layer already took this launch (a second call in one forward, or the
            # first layer bypassed this step): the per-layer calls (idempotent after a launch)
            return False
        self.pending.discard(index)
        facts = self.entries[index][1]
        expected_left = window_left_of(facts.cyclic, epoch.max_past, facts.chunk)
        if (
            step != epoch
            or layer != facts
            or int(kv_pool.data_ptr()) != self.desc_rows[index][0]
            or (facts.scrub and window_left != expected_left)
        ):
            raise RuntimeError(
                f"TRTLLM_FP8_GEN_SCRUB_HOIST: layer {layer.layer_idx} was zeroed by this step's hoisted launch with "
                f"{epoch} / pool {self.desc_rows[index][0]:#x} / window_left {expected_left}, but "
                f"its call reads {step} "
                f"/ pool {int(kv_pool.data_ptr()):#x} / window_left {window_left}"
            )
        self.skips += 1
        return True


#: The process's registry (``flashinfer_trtllm_gen.run_generation``).
HOIST = ScrubHoist()
