# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 arithmetic and fused residual reduction for Kimi block verification."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_FLT_MAX = tl.constexpr(3.4028234663852886e38)
_MASK32 = tl.constexpr(0xFFFFFFFF)
_UNIFORM_DOMAIN = tl.constexpr(0x5BD1E995)
_INV_2POW32 = tl.constexpr(2.3283064365386963e-10)


@triton.jit
def _mix_u32(values):
    """lowbias32 hash over uint32 values (matches ``block_verification._lowbias32``)."""
    x = values ^ (values >> 16)
    x = x * tl.constexpr(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * tl.constexpr(0x846CA68B)
    return x ^ (x >> 16)


@triton.jit
def _counter_uniform_f64(seed_i64, offset_i64, draw_u32):
    """Exact bit-for-bit match of ``block_verification.counter_uniforms`` for one draw index."""
    s_lo = (seed_i64 & _MASK32).to(tl.uint32)
    s_hi = ((seed_i64 >> 32) & _MASK32).to(tl.uint32)
    o_lo = (offset_i64 & _MASK32).to(tl.uint32)
    o_hi = ((offset_i64 >> 32) & _MASK32).to(tl.uint32)
    key = _mix_u32((s_lo.to(tl.uint64) ^ _UNIFORM_DOMAIN).to(tl.uint32))
    key = _mix_u32(key ^ s_hi)
    key = _mix_u32(key ^ o_lo)
    key = _mix_u32(key ^ o_hi)
    bits = _mix_u32(_mix_u32(key ^ draw_u32.to(tl.uint32)))
    return (bits.to(tl.float64) + 0.5) * _INV_2POW32


@triton.jit
def _clamp_max0(x):
    """``torch.clamp(x, max=0.0)``: NaN passes through, else ``min(x, 0)``."""
    return tl.where(x != x, x, tl.minimum(x, 0.0))


@triton.jit
def _clamp_min0(x):
    """``Tensor.clamp_min(0.0)``: NaN passes through, else ``max(x, 0)``."""
    return tl.where(x != x, x, tl.maximum(x, 0.0))


@triton.jit
def _log_ratio(tp_b, dp_b, dt_b, stp_j, sdp_j, V, j):
    """``log_ratio[b, j]`` of ``block_acceptance_thresholds`` (after its ``nan_to_num``)."""
    tok = tl.load(dt_b + j).to(tl.int64)
    tok = tl.minimum(tl.maximum(tok, 0), V - 1)
    p_x = tl.load(tp_b + j * stp_j + tok)
    q_x = tl.load(dp_b + j * sdp_j + tok)
    lr = libdevice.log(p_x) - libdevice.log(q_x)
    lr = tl.where(q_x > 0.0, lr, float("-inf"))
    # torch.nan_to_num(nan=-inf): NaN -> -inf, +inf -> FLT_MAX, -inf -> -FLT_MAX.
    return tl.where(
        lr != lr,
        float("-inf"),
        tl.where(lr == float("inf"), _FLT_MAX, tl.where(lr == float("-inf"), -_FLT_MAX, lr)),
    )


@triton.jit
def _flags_or(a, b):
    return a | b


@triton.jit
def _add_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    low, high = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH // 2)), (0, 2, 1)))
    return low + high


@triton.jit
def _sum8(values, ROWS: tl.constexpr):
    """ATen's descending shuffle offsets across eight reduction rows."""
    width4 = _add_halves(values, ROWS, 8)
    width2 = _add_halves(width4, ROWS, 4)
    return tl.reshape(_add_halves(width2, ROWS, 2), (ROWS,))


@triton.jit
def _sum16(values, ROWS: tl.constexpr):
    """ATen's descending shuffle offsets. FP32 addition order affects the RNG threshold."""
    width8 = _add_halves(values, ROWS, 16)
    width4 = _add_halves(width8, ROWS, 8)
    width2 = _add_halves(width4, ROWS, 4)
    return tl.reshape(_add_halves(width2, ROWS, 2), (ROWS,))


@triton.jit
def _sum32(values, ROWS: tl.constexpr):
    return _sum16(_add_halves(values, ROWS, 32), ROWS)


@triton.jit
def prefix_weights(
    tp, dp, dt, weights, stp_b, stp_j, sdp_b, sdp_j, sdt_b, V: tl.constexpr, K: tl.constexpr
):
    b = tl.program_id(0).to(tl.int64)
    running = tl.full((), 0.0, tl.float32)
    for j in tl.static_range(K):
        ratio = _log_ratio(tp + b * stp_b, dp + b * sdp_b, dt + b * sdt_b, stp_j, sdp_j, V, j)
        running = _clamp_max0(running + ratio)
        tl.store(weights + b * K + j, libdevice.exp(running))


@triton.jit
def residual_partials(
    tp,
    dp,
    weights,
    partials,
    flags,
    stp_b,
    stp_j,
    sdp_b,
    sdp_j,
    V: tl.constexpr,
    K: tl.constexpr,
    SLICES: tl.constexpr,
    PARTS: tl.constexpr,
    REDUCE_ROWS: tl.constexpr,
):
    """Split a native float4 reduction CTA into independent groups of reduction rows."""
    pid = tl.program_id(0)
    native_cta = pid // PARTS
    part = pid % PARTS
    j = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    tile: tl.constexpr = 2048 // PARTS
    rows_per_part: tl.constexpr = REDUCE_ROWS // PARTS
    first = native_cta * 2048 + part * tile + tl.arange(0, tile)
    prev = tl.load(weights + b * K + j - 1, mask=j > 0, other=1.0)
    sums = tl.full((tile,), 0.0, tl.float32)
    validity = tl.full((tile,), 0, tl.uint8)
    for chunk in tl.static_range(triton.cdiv(V, 2048 * SLICES)):
        col = first + chunk * SLICES * 2048
        p = tl.load(tp + b * stp_b + j * stp_j + col, col < V, 0.0)
        q = tl.load(dp + b * sdp_b + j * sdp_j + col, col < V, 0.0)
        residual = _clamp_min0(prev * p - q)
        sums += residual
        bad = ((q < 0.0) | (q > 1.0) | (q != q)).to(tl.uint8)
        positive = (residual > 0.0).to(tl.uint8)
        nan = (residual != residual).to(tl.uint8)
        validity |= (bad | (positive << 1) | (nan << 2)).to(tl.uint8)
    index = (b * K + j) * SLICES + native_cta
    tl.store(flags + index * PARTS + part, tl.reduce(validity, 0, _flags_or))
    if j > 0:
        # ATen sums each float4 lane independently, then combines the four components in order.
        even, odd = tl.split(tl.reshape(sums, (tile // 4, 2, 2)))
        lane0, lane2 = tl.split(even)
        lane1, lane3 = tl.split(odd)
        thread_sums = ((lane0 + lane1) + lane2) + lane3
        if REDUCE_ROWS == 4:
            # A native row spans four warps. ATen folds the upper half before each shuffle.
            width64 = _add_halves(tl.reshape(thread_sums, (1, 128)), 1, 128)
            width32 = _add_halves(width64, 1, 64)
            row_sum = tl.sum(_sum32(width32, 1), 0)
            tl.store(partials + index * REDUCE_ROWS + part, row_sum)
        elif REDUCE_ROWS == 8:
            # A native row spans two warps (64 threads). Fold upper 32 into lower 32, then _sum32.
            width32 = _add_halves(tl.reshape(thread_sums, (rows_per_part, 64)), rows_per_part, 64)
            row_sums = _sum32(width32, rows_per_part)
            tl.store(
                partials + index * REDUCE_ROWS + part * rows_per_part + tl.arange(0, rows_per_part),
                row_sums,
            )
        else:
            row_sums = _sum32(tl.reshape(thread_sums, (rows_per_part, 32)), rows_per_part)
            tl.store(
                partials + index * REDUCE_ROWS + part * rows_per_part + tl.arange(0, rows_per_part),
                row_sums,
            )


@triton.jit
def accept_partials(
    partials,
    flags,
    weights,
    seeds,
    offsets,
    lengths,
    prev_weights,
    usable,
    thresholds,
    K: tl.constexpr,
    SLICES: tl.constexpr,
    PARTS: tl.constexpr,
    REDUCE_ROWS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    seed = tl.load(seeds + b).to(tl.int64)
    offset = tl.load(offsets + b).to(tl.int64)
    ctas = tl.arange(0, 32)
    rows = tl.arange(0, REDUCE_ROWS)
    parts = tl.arange(0, 32 * PARTS)
    length = tl.full((), 0, tl.int32)
    for j in tl.static_range(K):
        weight = tl.load(weights + b * K + j)
        if j < K - 1:
            index = (b * K + j + 1) * SLICES
            row_sums = tl.load(
                partials + (index + ctas[:, None]) * REDUCE_ROWS + rows[None, :],
                ctas[:, None] < SLICES,
                0.0,
            )
            if REDUCE_ROWS == 4:
                pair_sums = _add_halves(row_sums, 32, 4)
                cta_sums = tl.reshape(_add_halves(pair_sums, 32, 2), (32,))
            elif REDUCE_ROWS == 8:
                cta_sums = _sum8(row_sums, 32)
            else:
                cta_sums = _sum16(row_sums, 32)
            mass = tl.sum(_sum32(cta_sums, 1), 0)
            validity = tl.reduce(
                tl.load(flags + index * PARTS + parts, parts < SLICES * PARTS, 0), 0, _flags_or
            )
            valid = (validity & 1) == 0
            denom = (mass + 1.0) - weight
            h = tl.where(
                valid & (denom > 0.0),
                libdevice.div_rn(mass, denom),
                tl.where(valid & (denom == 0.0), 1.0, 0.0),
            )
        else:
            h = weight
        tl.store(thresholds + b * K + j, h)
        uniform = _counter_uniform_f64(seed, offset, tl.full((), j, tl.uint32))
        length = tl.where(uniform <= h.to(tl.float64), j + 1, length)
    index = (b * K + tl.minimum(length, K - 1)) * SLICES
    final_flags = tl.reduce(
        tl.load(flags + index * PARTS + parts, parts < SLICES * PARTS, 0), 0, _flags_or
    )
    tl.store(lengths + b, length)
    tl.store(prev_weights + b, tl.load(weights + b * K + length - 1, length > 0, 1.0))
    # A usable residual has a positive entry, no NaN, and a valid proposal.
    tl.store(usable + b, ((length == K) | (final_flags == 2)).to(tl.uint8))


@triton.jit
def emit_log_weights(
    tp,
    dp,
    lengths,
    prev_weights,
    usable,
    out,
    stp_b,
    stp_j,
    sdp_b,
    sdp_j,
    V: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1).to(tl.int64)
    length = tl.load(lengths + b).to(tl.int64)
    p = tl.load(tp + b * stp_b + length * stp_j + col, col < V, 0.0)
    if (length < K) & (tl.load(usable + b) != 0):
        q = tl.load(dp + b * sdp_b + length * sdp_j + col, col < V, 0.0)
        p = _clamp_min0(tl.load(prev_weights + b) * p - q)
    tl.store(out + b * V + col, libdevice.log(p), col < V)
