# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-step GDP replay bookkeeping: stage the trackers of the decode rows, then commit acceptance.

A tracker is four int32 words per recurrent-state slot: the conv-ring base, the history length,
the ring bank and a phase (0 after prefill, 1 once a decode step was committed).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 128
_HAND_OFF_BLOCK = 1024
_HAND_OFF_STATE_BLOCK = 4096
_TL_DTYPES = {torch.float32: tl.float32, torch.float16: tl.float16}


@triton.jit(do_not_specialize=["tracker_stride", "first", "live_rows", "capacity"])
def _stage(
    trackers,
    slots,
    dummy,
    out_slots,
    out_base,
    out_hist,
    out_bank,
    out_len,
    out_len_one,
    tracker_stride,
    first,
    live_rows,
    capacity,
    TOKENS: tl.constexpr,
    MODULUS: tl.constexpr,
    MAX_HIST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    stored = row < capacity
    generation = row < live_rows
    slot = tl.load(slots + first + row, mask=generation, other=-1)
    padding = tl.load(dummy + first + row, mask=generation, other=1)
    live = generation & (slot >= 0) & (padding == 0)
    tracker = trackers + slot.to(tl.int64) * tracker_stride
    base = tl.load(tracker, mask=live, other=0)
    hist = tl.load(tracker + 1, mask=live, other=0)
    bank = tl.load(tracker + 2, mask=live, other=0)
    phase = tl.load(tracker + 3, mask=live, other=0)
    # Anything but a committed decode step starts from the prefill checkpoint and conv rows 0..2.
    committed = (
        live
        & (phase == 1)
        & (base >= 0)
        & (base < MODULUS)
        & (hist >= 0)
        & (hist <= MAX_HIST)
        & ((bank == 0) | (bank == 1))
    )
    tl.store(out_slots + row, tl.where(live, slot, -1), mask=stored)
    tl.store(out_base + row, tl.where(committed, base, 0), mask=stored)
    tl.store(out_hist + row, tl.where(committed, hist, 0), mask=stored)
    tl.store(out_bank + row, tl.where(committed, bank, 0), mask=stored)
    tl.store(out_len + row, tl.where(live, TOKENS, 0), mask=stored)
    tl.store(out_len_one + row, tl.where(live, 1, 0), mask=stored)


@triton.jit(do_not_specialize=["tracker_stride", "count"])
def _advance(
    trackers,
    slots,
    base,
    hist,
    bank,
    accepted,
    tracker_stride,
    count,
    TOKENS: tl.constexpr,
    MODULUS: tl.constexpr,
    FLUSH_MIN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_batch = row < count
    slot = tl.load(slots + row, mask=in_batch, other=-1)
    live = in_batch & (slot >= 0)
    # Accepted tokens include the golden one, so every live row commits 1..T tokens.
    taken = tl.load(accepted + row, mask=live, other=1).to(tl.int32)
    taken = tl.minimum(tl.maximum(taken, 1), TOKENS)
    b = tl.load(base + row, mask=live, other=0)
    h = tl.load(hist + row, mask=live, other=0)
    k = tl.load(bank + row, mask=live, other=0)
    flush = h >= FLUSH_MIN
    tracker = trackers + slot.to(tl.int64) * tracker_stride
    tl.store(tracker, tl.where(flush, (b + h) % MODULUS, b), mask=live)
    tl.store(tracker + 1, tl.where(flush, 0, h) + taken, mask=live)
    tl.store(tracker + 2, tl.where(flush, 1 - k, k), mask=live)
    tl.store(tracker + 3, tl.full([BLOCK], 1, tl.int32), mask=live)


@triton.jit
def _hand_off(
    table,
    sources,
    targets,
    trackers,
    tracker_stride,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    STATE: tl.constexpr,
    SOURCE_DTYPE: tl.constexpr,
    TARGET_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
):
    layer, row, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    source = tl.load(sources + row).to(tl.int64)
    target = tl.load(targets + row).to(tl.int64)
    live = (source >= 0) & (target >= 0)
    entry = table + layer * 8
    window = tl.load(entry).to(tl.pointer_type(tl.bfloat16))
    ring = tl.load(entry + 1).to(tl.pointer_type(tl.bfloat16))
    offset = tile * BLOCK + tl.arange(0, BLOCK)
    inside = (offset < TAPS * CHANNELS) & live
    tap, channel = offset // CHANNELS, offset % CHANNELS
    # The window is channel-major [C, TAPS]; ring rows 0..TAPS-1 are token-major, oldest first.
    value = tl.load(window + source * tl.load(entry + 2) + channel * TAPS + tap, mask=inside)
    tl.store(ring + target * tl.load(entry + 3) + offset, value, mask=inside)
    if STATE > 0:
        state = tl.load(entry + 4).to(tl.pointer_type(SOURCE_DTYPE))
        checkpoint = tl.load(entry + 5).to(tl.pointer_type(TARGET_DTYPE))
        element = tile * STATE_BLOCK + tl.arange(0, STATE_BLOCK)
        copied = (element < STATE) & live
        value = tl.load(state + source * tl.load(entry + 6) + element, mask=copied)
        # An FP32 state goes to an FP16 checkpoint rounded to nearest, once per request.
        tl.store(
            checkpoint + target * tl.load(entry + 7) + element,
            value.to(TARGET_DTYPE),
            mask=copied,
        )
    if (layer == 0) & (tile == 0):
        words = tl.arange(0, 4)
        tl.store(
            trackers + target * tracker_stride + words,
            tl.zeros([4], dtype=tl.int32),
            mask=(words < 4) & live,
        )


@triton.jit(do_not_specialize=["tracker_stride", "slots_stride", "count"])
def _reset_trackers(
    trackers,
    slots,
    tracker_stride,
    slots_stride,
    count,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_batch = row < count
    slot = tl.load(slots + row.to(tl.int64) * slots_stride, mask=in_batch, other=-1).to(tl.int64)
    live = in_batch & (slot >= 0)
    tracker = trackers + slot * tracker_stride
    zero = tl.zeros([BLOCK], dtype=tl.int32)
    tl.store(tracker, zero, mask=live)
    tl.store(tracker + 1, zero, mask=live)
    tl.store(tracker + 2, zero, mask=live)
    tl.store(tracker + 3, zero, mask=live)


def reset_slots(state, slots: torch.Tensor) -> None:
    """Zero tracker rows for non-negative entries in ``slots`` without host synchronization."""
    if slots.ndim != 1:
        raise ValueError(f"GDP replay reset slots must be 1-D, got shape {tuple(slots.shape)}")
    count = slots.numel()
    if count == 0:
        return
    _reset_trackers[(triton.cdiv(count, _BLOCK),)](
        state.trackers,
        slots,
        state.trackers.stride(0),
        slots.stride(0),
        count,
        _BLOCK,
    )


def hand_off(state, sources, targets):
    """Start each request from the native state and conv window of its slot in ``sources``."""
    channels = state.spec.conv_channels
    taps = state.conv_taps
    elements = state.checkpoint_elements
    tiles = max(
        triton.cdiv(taps * channels, _HAND_OFF_BLOCK),
        triton.cdiv(elements, _HAND_OFF_STATE_BLOCK),
    )
    _hand_off[(len(state.layers), sources.numel(), tiles)](
        state.conv_table,
        sources,
        targets,
        state.trackers,
        state.trackers.stride(0),
        channels,
        taps,
        elements,
        _TL_DTYPES[state.state_dtype],
        _TL_DTYPES[state.spec.checkpoint_dtype],
        _HAND_OFF_BLOCK,
        _HAND_OFF_STATE_BLOCK,
    )


def stage(state, slots, dummy, first, live_rows):
    """Write the op's per-row metadata for the ``live_rows`` decode rows after ``first`` contexts."""
    spec = state.spec
    capacity = state.slots.numel()
    _stage[(triton.cdiv(capacity, _BLOCK),)](
        state.trackers,
        slots,
        dummy,
        state.slots,
        state.base,
        state.hist_len,
        state.ring_bank,
        state.valid_len,
        state.valid_len_one,
        state.trackers.stride(0),
        first,
        live_rows,
        capacity,
        spec.tokens,
        spec.base_modulus,
        spec.flush_min - 1 + spec.tokens,
        _BLOCK,
    )


def advance(state, count, accepted):
    """Commit the accepted tokens of the first ``count`` staged decode rows."""
    if count == 0:
        return
    spec = state.spec
    _advance[(triton.cdiv(count, _BLOCK),)](
        state.trackers,
        state.slots,
        state.base,
        state.hist_len,
        state.ring_bank,
        accepted,
        state.trackers.stride(0),
        count,
        spec.tokens,
        spec.base_modulus,
        spec.flush_min,
        _BLOCK,
    )
