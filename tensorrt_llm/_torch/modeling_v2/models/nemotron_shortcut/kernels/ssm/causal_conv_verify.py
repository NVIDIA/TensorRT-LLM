# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convolve every candidate token of an MTP verify step in one launch.

Each step of a request computes what one `causal_conv1d_update` call computes on its fast path
(one token, a history of `TAPS - 1` tokens, SiLU, no bias; `causal_conv1d_update_kernel_sl1` in
`cpp/tensorrt_llm/kernels/causalConv1d/causalConv1d.cu`), with the same instructions in the same
order: the FP32 FMA chain over the taps from the oldest history token to the candidate, starting
at +0.0, then `acc * rcp.rn(1 + ex2.approx(-acc * log2(e)))`, rounded once to the input dtype.
Launch it with `enable_fp_fusion=False`; the chain is written with explicit FMAs.
"""

import triton
import triton.language as tl


@triton.jit
def _rcp_rn(x):
    """The IEEE reciprocal that `__frcp_rn` compiles to."""
    return tl.inline_asm_elementwise(
        "rcp.rn.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _convolve(w0, w1, w2, w3, h0, h1, h2, x, TAPS: tl.constexpr):
    """SiLU of the taps' FMA chain, oldest history token first and the candidate `x` last."""
    acc = tl.fma(w0, h0.to(tl.float32), 0.0)
    if TAPS == 2:
        acc = tl.fma(w1, x.to(tl.float32), acc)
    elif TAPS == 3:
        acc = tl.fma(w1, h1.to(tl.float32), acc)
        acc = tl.fma(w2, x.to(tl.float32), acc)
    else:
        acc = tl.fma(w1, h1.to(tl.float32), acc)
        acc = tl.fma(w2, h2.to(tl.float32), acc)
        acc = tl.fma(w3, x.to(tl.float32), acc)
    # FP32 `tl.exp` is `ex2.approx.f32` of the product with log2(e), as `__expf` compiles without
    # fast math; `-acc` lowers to `0 - acc`, which gives that product the same bits.
    return acc * _rcp_rn(1.0 + tl.exp(-acc))


@triton.jit
def verify_conv(
    RAW,
    WEIGHT,
    STATE,
    SLOTS,
    ROWS,
    OUT,
    WINDOWS,
    channels,
    raw_row_stride,
    raw_channel_stride,
    weight_channel_stride,
    weight_tap_stride,
    state_slot_stride,
    state_channel_stride,
    state_tap_stride,
    window_row_stride,
    window_step_stride,
    window_channel_stride,
    window_tap_stride,
    slot_stride,
    row_stride,
    out_row_stride,
    STEPS: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per request and block of channels; the request's steps run in order.

    A request with a negative slot is padding: it reads the history of slot 0, leaves its
    candidates unconvolved and its history unchanged, and still writes its windows, as the
    per-step path does. Each window goes to `WINDOWS[row, step]`.
    """
    request = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = channel < channels
    slot = tl.load(SLOTS + request * slot_stride).to(tl.int64)
    live = slot >= 0
    row = tl.load(ROWS + request * row_stride).to(tl.int64)
    weight = WEIGHT + channel * weight_channel_stride
    w0 = tl.load(weight, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(weight + weight_tap_stride, mask=mask, other=0.0).to(tl.float32)
    w2 = w1
    w3 = w1
    if TAPS >= 3:
        w2 = tl.load(weight + 2 * weight_tap_stride, mask=mask, other=0.0).to(tl.float32)
    if TAPS >= 4:
        w3 = tl.load(weight + 3 * weight_tap_stride, mask=mask, other=0.0).to(tl.float32)
    # The committed history, oldest token first; padding reads slot 0, as `clamp_min(0)` does.
    state = STATE + tl.maximum(slot, 0) * state_slot_stride + channel * state_channel_stride
    h0 = tl.load(state, mask=mask, other=0.0)
    h1 = h0
    h2 = h0
    if TAPS >= 3:
        h1 = tl.load(state + state_tap_stride, mask=mask, other=0.0)
    if TAPS >= 4:
        h2 = tl.load(state + 2 * state_tap_stride, mask=mask, other=0.0)
    window = WINDOWS + row * window_row_stride + channel * window_channel_stride
    for step in tl.static_range(STEPS):
        token = request * STEPS + step
        x = tl.load(RAW + token * raw_row_stride + channel * raw_channel_stride, mask=mask)
        y = _convolve(w0, w1, w2, w3, h0, h1, h2, x, TAPS).to(x.dtype)
        tl.store(OUT + token * out_row_stride + channel, tl.where(live, y, x), mask=mask)
        # Shift the history by the candidate; it keeps the input's bits.
        if TAPS == 2:
            h0 = tl.where(live, x, h0)
        elif TAPS == 3:
            h0, h1 = tl.where(live, h1, h0), tl.where(live, x, h1)
        else:
            h0, h1, h2 = tl.where(live, h1, h0), tl.where(live, h2, h1), tl.where(live, x, h2)
        snapshot = window + step * window_step_stride
        tl.store(snapshot, h0, mask=mask)
        if TAPS >= 3:
            tl.store(snapshot + window_tap_stride, h1, mask=mask)
        if TAPS >= 4:
            tl.store(snapshot + 2 * window_tap_stride, h2, mask=mask)
