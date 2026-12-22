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
"""Operands of the FP6 and FP8 PLP attention kernels from raw BF16 Q, K and V: key centers,
extents of K and V, rotated queries and centered keys, values per key tile.

The kernels take `fp6` at compile time:

* FP8 rotates Q and K in 16-channel groups and stores them as E4M3.
* FP6 rotates Q and K over all 128 channels and stores them as E2M3. It also takes a center of
  the values, `v_center`, which the FP8 kernels get as None.
"""

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64

from ..constants import E4M3_MAX, HEAD_DIM, SCORE_STEPS, VALUE_ROWS
from .common import select_ternary
from .kernel_plp_fp6_fp8 import BlackwellRotatedFp6Attention, BlackwellRotatedFp8Attention

SCAN_ROWS = 256
DIM = HEAD_DIM
LOG2_SCORE_STEPS = math.log2(math.e) * SCORE_STEPS / math.sqrt(DIM)


def _format(fp6: bool) -> type:
    """The attention kernel class of the format: the sizes of its key tile and of its packed
    K/V slot, and the gains and normalizations of its queries and keys."""
    return BlackwellRotatedFp6Attention if fp6 else BlackwellRotatedFp8Attention


def vector(ptr, length):
    return cute.make_tensor(ptr, cute.make_layout(length))


def round_fp8_word(a, b, c, d):
    return cute.arch.inline_ptx(
        "{ .reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\n"
        "mov.b32 {$w0}, {lo, hi}; }",
        write_only_types=[Int32],
        read_only_args=[a, b, c, d],
    )


ROTATION = BlackwellRotatedFp8Attention.rotation
ROW_THREADS = DIM // ROTATION


def thread_hadamard16_r2r(row):
    """Unnormalized Walsh-Hadamard transform of the 16 values that one thread holds in registers."""
    values = []
    for quad in range(0, ROTATION, 4):
        a, b, c, d = (row[quad + j] for j in range(4))
        sums = cute.arch.add_packed_f32x2((a, c), (b, d))
        diffs = cute.arch.add_packed_f32x2((a, c), (-b, -d))
        lo = cute.arch.add_packed_f32x2((sums[0], diffs[0]), (sums[1], diffs[1]))
        hi = cute.arch.add_packed_f32x2((sums[0], diffs[0]), (-sums[1], -diffs[1]))
        values.extend([lo[0], lo[1], hi[0], hi[1]])
    for span in (4, 8):
        next_values = []
        for start in range(0, ROTATION, span * 2):
            low, high = [], []
            for i in range(start, start + span, 2):
                a = (values[i], values[i + 1])
                b = (values[i + span], values[i + span + 1])
                low.extend(cute.arch.add_packed_f32x2(a, b))
                high.extend(cute.arch.add_packed_f32x2(a, (-b[0], -b[1])))
            next_values.extend(low)
            next_values.extend(high)
        values = next_values
    return values


def store_group_e4m3_r2g(dst, values, gain):
    """Multiply the 16 values of one group in registers by `gain`, round them to E4M3 and store
    the 16 bytes at `dst` in global memory."""
    words = cute.make_rmem_tensor(ROTATION // 4, Int32)
    for word in range(ROTATION // 4):
        i = 4 * word
        low = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (gain, gain))
        high = cute.arch.mul_packed_f32x2((values[i + 2], values[i + 3]), (gain, gain))
        words[word] = round_fp8_word(low[0], low[1], high[0], high[1])
    vector(dst, ROTATION // 4).store(words.load())


def round_fp6_word(a, b, c, d, fmt="e2m3"):
    """Four FP32 values rounded to a 6-bit format, one per byte (two zero MSBs), first value in
    the low byte."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 lo, hi;\n"
        f"cvt.rn.satfinite.{fmt}x2.f32 lo, {{$r1}}, {{$r0}};\n"
        f"cvt.rn.satfinite.{fmt}x2.f32 hi, {{$r3}}, {{$r2}};\n"
        "mov.b32 {$w0}, {lo, hi}; }",
        write_only_types=[Int32],
        read_only_args=[a, b, c, d],
    )


def _compact_fp6(w0, w1, w2, w3):
    """Sixteen byte-padded 6-bit codes packed contiguously into 96 bits, first code in the low bits."""
    body = ""
    for i in range(4):
        body += (
            f"and.b32 c{i}, {{$r{i}}}, 63; shr.b32 t, {{$r{i}}}, 2; and.b32 t, t, 4032; or.b32 c{i}, c{i}, t;\n"
            f"shr.b32 t, {{$r{i}}}, 4; and.b32 t, t, 258048; or.b32 c{i}, c{i}, t;\n"
            f"shr.b32 t, {{$r{i}}}, 6; and.b32 t, t, 16515072; or.b32 c{i}, c{i}, t;\n"
        )
    return cute.arch.inline_ptx(
        "{ .reg .b32 c0, c1, c2, c3, t;\n" + body + "shl.b32 t, c1, 24; or.b32 {$w0}, c0, t;\n"
        "shr.b32 c1, c1, 8; shl.b32 t, c2, 16; or.b32 {$w1}, c1, t;\n"
        "shr.b32 c2, c2, 16; shl.b32 t, c3, 8; or.b32 {$w2}, c2, t; }",
        write_only_types=[Int32] * 3,
        read_only_args=[w0, w1, w2, w3],
    )


def store_group_e2m3_r2g(dst, values, gain, fmt):
    """Multiply the 16 values of one group in registers by `gain`, round them to the 6-bit format
    `fmt` and store them at `dst` in global memory. The 16 bytes are the tensor-core 6-bit
    layout: 12 packed bytes, then 4 zero bytes."""
    padded = []
    for word in range(ROTATION // 4):
        i = 4 * word
        low = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (gain, gain))
        high = cute.arch.mul_packed_f32x2((values[i + 2], values[i + 3]), (gain, gain))
        padded.append(round_fp6_word(low[0], low[1], high[0], high[1], fmt))
    words = cute.make_rmem_tensor(ROTATION // 4, Int32)
    words[0], words[1], words[2] = _compact_fp6(*padded)
    words[3] = Int32(0)
    vector(dst, ROTATION // 4).store(words.load())


def group_hadamard_r2r(values, group):
    """The last three stages of a 128-channel Walsh-Hadamard transform, between the 8 threads of
    a row (consecutive lanes). Each thread holds one 16-channel group, which `thread_hadamard16_r2r`
    transformed already."""
    return _lane_butterflies(values, group, 3)


def _lane_butterflies(values, lane, stages):
    """Walsh butterflies across `stages` lane bits: the lower lane of each pair keeps own +
    partner, the upper lane partner - own, as one packed FMA with a per-lane sign."""
    for shift in range(stages):
        partner = [cute.arch.shuffle_sync_bfly(v, offset=1 << shift) for v in values]
        sign = Float32(1.0) - Float32(2.0) * Float32((lane >> shift) & 1)
        nxt = []
        for i in range(0, len(values), 2):
            nxt.extend(
                cute.arch.fma_packed_f32x2(
                    (values[i], values[i + 1]), (sign, sign), (partner[i], partner[i + 1])
                )
            )
        values = nxt
    return values


@cute.jit
def fragment_max(values):
    maxima = [abs(v) for v in values]
    for stride in cutlass.range_constexpr(4):
        maxima = [cute.arch.fmax(maxima[j], maxima[j + 1]) for j in range(0, len(maxima), 2)]
    return maxima[0]


@cute.kernel
def compute_centers(
    k,
    v,
    k_center,
    v_center,
    k_extent,
    v_extent,
    peaks_out,
    key_rows: Int32,
    kv_heads: cutlass.Constexpr[int],
):
    head, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    channel = tid % DIM
    index = head * DIM + channel
    first_sample = tid // DIM * 16
    key = Float32(0.0)
    if cutlass.const_expr(v_center is not None):
        value = Float32(0.0)
    k_low, k_high = Float32.inf, -Float32.inf
    v_low, v_high = Float32.inf, -Float32.inf
    for j in cutlass.range_constexpr(16):
        row = (first_sample + j) * key_rows // 64
        offset = Int64(row) * (kv_heads * DIM) + index
        k_item, v_item = Float32(k[offset]), Float32(v[offset])
        key = key + k_item * Float32(1.0 / 64.0)
        if cutlass.const_expr(v_center is not None):
            value = value + v_item * Float32(1.0 / 64.0)
        k_low, k_high = cute.arch.fmin(k_low, k_item), cute.arch.fmax(k_high, k_item)
        v_low, v_high = cute.arch.fmin(v_low, v_item), cute.arch.fmax(v_high, v_item)
    smem = utils.SmemAllocator()
    # A thread's partial results: the key sum, the value sum when there is a value center, then
    # the lowest and the highest key and value.
    extra = 0 if v_center is None else 1
    scratch = smem.allocate_tensor(
        Float32, cute.make_layout((4 * DIM, 5 + extra)), byte_alignment=16
    )
    peaks = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
    scratch[tid, 0] = key
    if cutlass.const_expr(v_center is not None):
        scratch[tid, 1] = value
    scratch[tid, 1 + extra], scratch[tid, 2 + extra] = k_low, k_high
    scratch[tid, 3 + extra], scratch[tid, 4 + extra] = v_low, v_high
    cute.arch.sync_threads()
    if tid < DIM:
        key = scratch[tid, 0]
        if cutlass.const_expr(v_center is not None):
            value = scratch[tid, 1]
        k_low, k_high = scratch[tid, 1 + extra], scratch[tid, 2 + extra]
        v_low, v_high = scratch[tid, 3 + extra], scratch[tid, 4 + extra]
        for group in cutlass.range_constexpr(1, 4):
            peer = tid + group * DIM
            key = key + scratch[peer, 0]
            if cutlass.const_expr(v_center is not None):
                value = value + scratch[peer, 1]
            k_low = cute.arch.fmin(k_low, scratch[peer, 1 + extra])
            k_high = cute.arch.fmax(k_high, scratch[peer, 2 + extra])
            v_low = cute.arch.fmin(v_low, scratch[peer, 3 + extra])
            v_high = cute.arch.fmax(v_high, scratch[peer, 4 + extra])
        if cutlass.const_expr(v_center is None):
            k_center[index] = key
        else:
            # Values are not centered: an attention-sink key with a near-zero value keeps it.
            k_center[index], v_center[index] = key, Float32(0.0)
        v_peak = cute.arch.fmax(v_high, Float32(0.0) - v_low)
        k_peak = cute.arch.fmax(k_high - key, key - k_low)
        warp_peak = cute.arch.warp_redux_sync(k_peak, "fmax")
        warp_value_peak = cute.arch.warp_redux_sync(v_peak, "fmax")
        if tid % 32 == 0:
            peaks[tid // 32] = warp_peak
            peaks[4 + tid // 32] = warp_value_peak
    cute.arch.sync_threads()
    if tid == 0:
        v_peak = cute.arch.fmax(
            cute.arch.fmax(peaks[4], peaks[5]), cute.arch.fmax(peaks[6], peaks[7])
        )
        v_extent[head] = cute.arch.fmax(v_peak * Float32(4.0), Float32(1e-30))
        peak = cute.arch.fmax(
            cute.arch.fmax(peaks[0], peaks[1]), cute.arch.fmax(peaks[2], peaks[3])
        )
        k_extent[head] = cute.arch.fmax(peak * Float32(8.0), Float32(1e-30))
        peaks_out[2 * head] = Int32(0)
        peaks_out[2 * head + 1] = Int32(0)


def two_group_hadamard_r2r(values, lane):
    """Unnormalized 128-channel Walsh-Hadamard transform of a row that 16 lanes hold as 8 channels
    each: three stages in the thread, then four stages between the lanes."""
    for span in (1, 2, 4):
        nxt = list(values)
        for start in range(0, 8, 2 * span):
            for i in range(start, start + span):
                nxt[i], nxt[i + span] = values[i] + values[i + span], values[i] - values[i + span]
        values = nxt
    return _lane_butterflies(values, lane, 4)


@cute.kernel
def scan_peaks(
    k,
    v,
    k_center,
    v_center,
    peaks_out,
    rows: Int32,
    kv_heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    """Largest centered key magnitude and largest value magnitude of each K/V head, over every
    row. With `fp6` the keys are rotated first and the values are centered."""
    block, head, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    channel = (tid % 16) * 8
    index = head * DIM + channel
    kc = cute.make_rmem_tensor(8, Float32)
    if cutlass.const_expr(fp6):
        vc = cute.make_rmem_tensor(8, Float32)
    kc.store(vector(k_center.iterator + cute.assume(index, divby=8), 8).load())
    if cutlass.const_expr(fp6):
        vc.store(vector(v_center.iterator + cute.assume(index, divby=8), 8).load())
    key_peak, value_peak = Float32(0.0), Float32(0.0)
    for step in cutlass.range_constexpr(SCAN_ROWS // 16):
        row = block * SCAN_ROWS + step * 16 + tid // 16
        if cutlass.const_expr(fp6):
            valid = row < rows
            at = Int64(cutlass.min(row, rows - 1)) * (kv_heads * DIM) + index
            keys = vector(k.iterator + cute.assume(at, divby=8), 8).load().to(Float32)
            values = vector(v.iterator + cute.assume(at, divby=8), 8).load().to(Float32)
            # The keys are scaled by their largest element after the same 128-channel Walsh
            # transform the packing applies (8 channels per lane, 16 lanes per row).
            rotated = two_group_hadamard_r2r([keys[c] - kc[c] for c in range(8)], tid % 16)
            top = Float32(0.0)
            for c in cutlass.range_constexpr(8):
                top = cute.arch.fmax(top, abs(rotated[c]))
                value_peak = cute.arch.fmax(
                    value_peak, select_ternary(valid, abs(values[c] - vc[c]), Float32(0.0), Float32)
                )
            key_peak = cute.arch.fmax(key_peak, select_ternary(valid, top, Float32(0.0), Float32))
        else:
            if row < rows:
                at = Int64(row) * (kv_heads * DIM) + index
                keys = vector(k.iterator + cute.assume(at, divby=8), 8).load().to(Float32)
                values = vector(v.iterator + cute.assume(at, divby=8), 8).load().to(Float32)
                for c in cutlass.range_constexpr(8):
                    key_peak = cute.arch.fmax(key_peak, abs(keys[c] - kc[c]))
                    value_peak = cute.arch.fmax(value_peak, abs(values[c]))
    key_peak = cute.arch.warp_redux_sync(key_peak, "fmax")
    value_peak = cute.arch.warp_redux_sync(value_peak, "fmax")
    if tid % 32 == 0:
        # Non-negative FP32 values order like their bit patterns.
        cute.arch.inline_ptx(
            "red.global.max.s32 [{$r0}], {$r1};",
            read_only_args=[
                Int64((peaks_out.iterator + 2 * head).toint()),
                key_peak.bitcast(Int32),
            ],
        )
        cute.arch.inline_ptx(
            "red.global.max.s32 [{$r0}], {$r1};",
            read_only_args=[
                Int64((peaks_out.iterator + 2 * head + 1).toint()),
                value_peak.bitcast(Int32),
            ],
        )


@cute.kernel
def widen_extents(k_extent, v_extent, peaks_out, fp6: cutlass.Constexpr[bool]):
    head, _, _ = cute.arch.thread_idx()
    if cutlass.const_expr(fp6):
        # Keys are packed against their largest rotated element (scanned), not a bound.
        k_extent[head] = cute.arch.fmax(Int32(peaks_out[2 * head]).bitcast(Float32), Float32(1e-30))
    else:
        k_extent[head] = cute.arch.fmax(k_extent[head], Int32(peaks_out[2 * head]).bitcast(Float32))
    v_extent[head] = cute.arch.fmax(v_extent[head], Int32(peaks_out[2 * head + 1]).bitcast(Float32))


@cute.jit
def launch_centers(
    k,
    v,
    k_center,
    v_center,
    k_extent,
    v_extent,
    peaks_out,
    rows: Int32,
    stream: CUstream,
    kv_heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    compute_centers(k, v, k_center, v_center, k_extent, v_extent, peaks_out, rows, kv_heads).launch(
        grid=[kv_heads, 1, 1], block=[4 * DIM, 1, 1], stream=stream
    )
    scan_peaks(k, v, k_center, v_center, peaks_out, rows, kv_heads, fp6).launch(
        grid=[cute.ceil_div(rows, SCAN_ROWS), kv_heads, 1], block=[256, 1, 1], stream=stream
    )
    widen_extents(k_extent, v_extent, peaks_out, fp6).launch(
        grid=[1, 1, 1], block=[kv_heads, 1, 1], stream=stream
    )


@cute.kernel
def pack_query(
    q,
    codes,
    scales,
    rows: Int32,
    heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    fmt = _format(fp6)
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    row_head = Int64(block) * (256 // ROW_THREADS) + thread // ROW_THREADS
    group = thread % ROW_THREADS
    if row_head < Int64(rows) * heads:
        offset = row_head * DIM + group * ROTATION
        vals = vector(q.iterator + cute.assume(offset, divby=8), ROTATION).load().to(Float32)
        if cutlass.const_expr(fp6):
            rotated = group_hadamard_r2r(thread_hadamard16_r2r(vals), group)
        else:
            rotated = thread_hadamard16_r2r(vals)
        top = fragment_max(rotated)
        for shift in cutlass.range_constexpr(3):
            top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=1 << shift))
        top = cute.arch.fmax(top, Float32(4e-30))
        to_code = Float32(fmt.q_max) / top
        if cutlass.const_expr(fp6):
            store_group_e2m3_r2g(
                codes.iterator + cute.assume(offset // 4, divby=4), rotated, to_code, fmt.q_format
            )
        else:
            store_group_e4m3_r2g(
                codes.iterator + cute.assume(offset // 4, divby=4), rotated, to_code
            )
        if group == 0:
            scales[row_head] = top * Float32(LOG2_SCORE_STEPS / (fmt.q_max * fmt.q_norm))


@cute.jit
def launch_query(
    q,
    codes,
    scales,
    rows: Int32,
    stream: CUstream,
    heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    pack_query(q, codes, scales, rows, heads, fp6).launch(
        grid=[cute.ceil_div(rows * heads, 256 // ROW_THREADS), 1, 1],
        block=[256, 1, 1],
        stream=stream,
    )


def store_value_word(panel, bits, channel, sector, word):
    swizzled = (sector & 1) ^ ((channel >> 2) & 1)
    panel[channel * 8 + 4 * swizzled + word] = bits


@cute.jit
def _flag_out_of_range(out_of_range, repairs, head):
    if cute.arch.vote_ballot_sync(out_of_range) != 0:
        with cute.arch.elect_one():
            cute.arch.inline_ptx(
                "red.global.max.s32 [{$r0}], {$r1};",
                read_only_args=[Int64((repairs.iterator + head).toint()), Int32(1)],
            )


@cute.jit
def prefetch_value_rows(v, staging, first, rows, head, thread, kv_heads: cutlass.Constexpr[int]):
    """Start asynchronous copies of this thread's 8-channel BF16 slices of 4 keys of a 32-key
    value fragment into shared memory (zero past the last key), so that the value reads are in
    flight during the key work without holding registers."""
    lane = thread % 32
    warp = thread // 32
    channel = warp * 32 + (lane % 4) * 8
    for iteration in cutlass.range_constexpr(4):
        row = first + lane // 4 + 8 * iteration
        start = Int64(cutlass.min(row, rows - 1)) * (kv_heads * DIM) + head * DIM + channel
        size = select_ternary(row < rows, 16, 0, Int32)
        cute.arch.inline_ptx(
            "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
            read_only_args=[
                Int32((staging.iterator + (iteration * DIM + thread) * 4).toint()),
                Int64((v.iterator + start).toint()),
                size,
            ],
        )
    cute.arch.inline_ptx("cp.async.commit_group;")


@cute.jit
def staged_value_rows(staging, thread):
    """This thread's prefetched value slices, after its copies complete."""
    cute.arch.inline_ptx("cp.async.wait_group 0;")
    words = cute.make_rmem_tensor(16, Int32)
    for iteration in cutlass.range_constexpr(4):
        cute.make_tensor(words.iterator + 4 * iteration, cute.make_layout(4)).store(
            vector(
                staging.iterator + cute.assume((iteration * DIM + thread) * 4, divby=4), 4
            ).load()
        )
    return cute.recast_tensor(words, dtype=cutlass.BFloat16)


@cute.jit
def pack_value_tile(
    raw,
    dst,
    v_center,
    v_extent,
    first,
    segment,
    rows,
    head,
    thread,
    repairs,
    check_range: cutlass.Constexpr,
    fp6: cutlass.Constexpr[bool],
):
    """Quantize a 32-key value fragment and transpose it in warp-local shared memory."""
    lane = thread % 32
    warp = thread // 32
    smem = utils.SmemAllocator()
    packed = smem.allocate_tensor(Int32, cute.make_layout(4 * 256), byte_alignment=128)
    output_panel = smem.allocate_tensor(Int32, cute.make_layout(VALUE_ROWS * 8), byte_alignment=128)
    raw = staged_value_rows(raw, thread)
    if cutlass.const_expr(v_center is not None):
        head_offset = head * DIM
    gain = Float32(E4M3_MAX) / cute.arch.fmax(v_extent[head], Float32(1e-30))

    sector = lane % 4
    if cutlass.const_expr(v_center is not None):
        channel = warp * 32 + sector * 8
        centers = cute.make_rmem_tensor(8, Float32)
        centers.store(
            vector(v_center.iterator + cute.assume(head_offset + channel, divby=8), 8).load()
        )
    value_overflow = cutlass.Boolean(False)
    for iteration in cutlass.range_constexpr(4):
        local_key = lane // 4 + 8 * iteration
        row = first + local_key
        p0, p1 = Int32(0), Int32(0)
        if row < rows:
            value = (
                cute.make_tensor(raw.iterator + 8 * iteration, cute.make_layout(8))
                .load()
                .to(Float32)
            )
            normalized = []
            for c in cutlass.range_constexpr(0, 8, 2):
                pair = (value[c], value[c + 1])
                if cutlass.const_expr(v_center is not None):
                    pair = cute.arch.add_packed_f32x2(pair, (-centers[c], -centers[c + 1]))
                normalized.extend(cute.arch.mul_packed_f32x2(pair, (gain, gain)))
            p0, p1 = round_fp8_word(*normalized[:4]), round_fp8_word(*normalized[4:])
            if cutlass.const_expr(check_range):
                peak0 = cute.arch.fmax(
                    cute.arch.fmax(abs(normalized[0]), abs(normalized[1])),
                    cute.arch.fmax(abs(normalized[2]), abs(normalized[3])),
                )
                peak1 = cute.arch.fmax(
                    cute.arch.fmax(abs(normalized[4]), abs(normalized[5])),
                    cute.arch.fmax(abs(normalized[6]), abs(normalized[7])),
                )
                value_overflow = value_overflow | (cute.arch.fmax(peak0, peak1) > Float32(E4M3_MAX))
        swizzled = sector ^ (((local_key >> 2) & 1) * 2)
        position = warp * 256 + local_key * 8 + swizzled * 2
        packed[position], packed[position + 1] = p0, p1
    if cutlass.const_expr(check_range):
        _flag_out_of_range(value_overflow, repairs, head)
    cute.arch.sync_warp()

    for panel in cutlass.range_constexpr(2):
        packed_panel = Int32(panel) ^ ((lane >> 2) & 1)
        source = packed.iterator + warp * 256 + lane * 8 + packed_panel * 4
        a, b, c, d = cute.arch.inline_ptx(
            "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 "
            "{ {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Int32] * 4,
            read_only_args=[Int32(source.toint())],
        )
        column = warp * 32 + 16 * panel + lane // 4
        word = lane % 4
        first_sector = segment * 2
        store_value_word(output_panel, a, column, first_sector, word)
        store_value_word(output_panel, b, column + 8, first_sector, word)
        store_value_word(output_panel, c, column, first_sector + 1, word)
        store_value_word(output_panel, d, column + 8, first_sector + 1, word)

    if thread < (VALUE_ROWS - DIM) * 8:
        extra = thread // 8
        key_word = thread % 8
        word = Int32(0)
        if extra == 0:
            for byte in cutlass.range_constexpr(4):
                code = cutlass.select_(first + 4 * key_word + byte < rows, Int32(0x7E), Int32(0))
                word = word | (code << (8 * byte))
        store_value_word(output_panel, word, DIM + extra, segment * 2 + key_word // 4, key_word % 4)

    # Each CTA owns one complete SW32 panel and publishes it in one bulk store.
    cute.arch.fence_view_async_shared()
    cute.arch.sync_threads()
    if thread == 0:
        dest = dst + (_format(fp6).packed_v_offset // 4 + segment * VALUE_ROWS * 8)
        cute.arch.inline_ptx(
            "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
            read_only_args=[
                Int64(dest.toint()),
                Int32(output_panel.iterator.toint()),
                Int32(VALUE_ROWS * 32),
            ],
        )
        cute.arch.cp_async_bulk_commit_group()
        # Only the shared-memory source must outlive the copy; kernel completion orders the writes.
        cute.arch.cp_async_bulk_wait_group(0, read=True)


def _rotated_key_group(raw_keys, band, k_zero):
    """One 16-channel group of a centered key row, rotated in place."""
    x = (
        cute.make_tensor(raw_keys.iterator + ROTATION * band, cute.make_layout(ROTATION))
        .load()
        .to(Float32)
    )
    return thread_hadamard16_r2r([x[i] - k_zero[i] for i in range(ROTATION)])


@cute.jit
def _pack_key_value(
    k,
    v,
    packed,
    k_center,
    v_center,
    k_extent,
    v_extent,
    repairs,
    rows: Int32,
    part: Int32,
    head: Int32,
    check_range: cutlass.Constexpr,
    kv_heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    fmt = _format(fp6)
    thread, _, _ = cute.arch.thread_idx()
    tile, group = part // (fmt.key_tile // 32), part % (fmt.key_tile // 32)
    tiles = cute.ceil_div(rows, fmt.key_tile)
    dst = packed.iterator + (Int64(head) * tiles + tile) * (fmt.packed_kv_slot // 4)
    first = part * 32
    smem = utils.SmemAllocator()
    value_staging = smem.allocate_tensor(Int32, cute.make_layout(4 * DIM * 4), byte_alignment=128)
    prefetch_value_rows(v, value_staging, first, rows, head, thread, kv_heads)
    k_channel = (thread % ROW_THREADS) * ROTATION
    k_offset = head * DIM + k_channel
    raw_keys = cute.make_rmem_tensor(2 * ROTATION, cutlass.BFloat16)
    raw_keys.fill(0.0)
    for band in cutlass.range_constexpr(2):
        row = first + band * (DIM // ROW_THREADS) + thread // ROW_THREADS
        if row < rows:
            off = Int64(row) * (kv_heads * DIM) + k_offset
            cute.make_tensor(raw_keys.iterator + ROTATION * band, cute.make_layout(ROTATION)).store(
                vector(k.iterator + cute.assume(off, divby=8), ROTATION).load()
            )
    k_zero = cute.make_rmem_tensor(ROTATION, Float32)
    k_zero.store(vector(k_center.iterator + k_offset, ROTATION).load())
    k_gain = Float32(fmt.key_gain) / cute.arch.fmax(k_extent[head], Float32(1e-30))
    key_overflow = cutlass.Boolean(False)
    for band in cutlass.range_constexpr(2):
        in_group = band * (DIM // ROW_THREADS) + thread // ROW_THREADS
        row = first + in_group
        local = group * 32 + in_group
        # One contiguous 16-byte sector per thread, with the consumer's K_SW32 swizzle.
        sector = ((k_channel >> 4) & 1) ^ ((local >> 2) & 1)
        word = (k_channel // 32) * (fmt.key_tile * 8) + local * 8 + sector * 4
        target = dst + cute.assume(word, divby=4)
        if cutlass.const_expr(fp6):
            # Every lane takes part in the cross-thread butterflies; rows past the end are not
            # stored.
            across = group_hadamard_r2r(
                _rotated_key_group(raw_keys, band, k_zero), thread % ROW_THREADS
            )
        if row < rows:
            if cutlass.const_expr(fp6):
                values = across
            else:
                values = _rotated_key_group(raw_keys, band, k_zero)
            if cutlass.const_expr(check_range):
                key_overflow = key_overflow | (fragment_max(values) * k_gain > Float32(E4M3_MAX))
            if cutlass.const_expr(fp6):
                store_group_e2m3_r2g(target, values, k_gain, fmt.k_format)
            else:
                store_group_e4m3_r2g(target, values, k_gain)
        else:
            for w in cutlass.range_constexpr(ROTATION // 4):
                target[w] = Int32(0)

    if cutlass.const_expr(check_range):
        _flag_out_of_range(key_overflow, repairs, head)
    pack_value_tile(
        value_staging,
        dst,
        v_center,
        v_extent,
        first,
        group,
        rows,
        head,
        thread,
        repairs,
        check_range,
        fp6,
    )


@cute.kernel
def pack_key_value(
    k,
    v,
    packed,
    k_center,
    v_center,
    k_extent,
    v_extent,
    repairs,
    rows: Int32,
    kv_heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    part, head, _ = cute.arch.block_idx()
    _pack_key_value(
        k,
        v,
        packed,
        k_center,
        v_center,
        k_extent,
        v_extent,
        repairs,
        rows,
        part,
        head,
        False,
        kv_heads,
        fp6,
    )


@cute.jit
def launch_key_value(
    k,
    v,
    packed,
    k_center,
    v_center,
    k_extent,
    v_extent,
    repairs,
    rows: Int32,
    stream: CUstream,
    kv_heads: cutlass.Constexpr[int],
    fp6: cutlass.Constexpr[bool],
):
    key_tile = _format(fp6).key_tile
    pack_key_value(
        k, v, packed, k_center, v_center, k_extent, v_extent, repairs, rows, kv_heads, fp6
    ).launch(
        grid=[cute.ceil_div(rows, key_tile) * (key_tile // 32), kv_heads, 1],
        block=[DIM, 1, 1],
        stream=stream,
    )
