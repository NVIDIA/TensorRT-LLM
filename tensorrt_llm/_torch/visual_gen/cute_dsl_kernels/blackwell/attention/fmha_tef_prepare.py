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

# ruff: noqa: E501, E741

"""Operands of the paired TEF attention kernel with FP8 P and V and unit scores, from BF16 q, k, v.

One thread packs one token row of one head: it centers the row with the head's mean, rotates
it with the Hadamard transform and rounds it to two NVFP4 blocks,

    left operand (Q):   x0 = NVFP4(3/4 x),  x1 = NVFP4(x - x0)
    right operand (K):  y0 = NVFP4(y),      y1 = NVFP4(y + g (y - y0))

A query row also gets its integer score multiplier and the seed of the bias product; a key
row gets its bias for every query head that shares it.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.typing import Float32, Int32

HEAD_DIM = 128
SF_VEC = 16
SF_UNIT = 2688.0
PAIR_FIRST_SHARE = 0.75
PAIR_HEADROOM = 2.0
SCORE_STEPS = 1024.0
ROW_MULT_BITS = 9
ROWS_PER_CTA = 128
# Query heads of one KV head whose statistics one CTA combines: with HEAD_DIM threads each,
# the largest thread block.
GROUP_THREADS = 8
# Rows per slot of the per-channel sums: one thread adds one channel of that many rows.
CHUNK_ROWS = 64


def _bits(x: Float32) -> Int32:
    """Bit pattern of an FP32 value."""
    return cute.arch.inline_ptx(
        "mov.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def _float(bits: Int32) -> Float32:
    """FP32 value of a bit pattern."""
    return cute.arch.inline_ptx(
        "mov.b32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[Int32(bits)]
    )


def _sqrt(x: Float32) -> Float32:
    return cute.arch.inline_ptx(
        "sqrt.rn.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x]
    )


def _round_even(x: Float32) -> Float32:
    """x rounded to the nearest integer, ties to even."""
    return cute.arch.inline_ptx(
        "cvt.rni.f32.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x]
    )


def _abs(x: Float32) -> Float32:
    return cute.arch.inline_ptx(
        "abs.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x]
    )


def _max_abs(values) -> Float32:
    """Largest magnitude of a list of FP32 values, as a balanced tree."""
    if len(values) == 1:
        return _abs(values[0])
    half = len(values) // 2
    return cute.arch.fmax(_max_abs(values[:half]), _max_abs(values[half:]))


def _sum_tree(values) -> Float32:
    if len(values) == 1:
        return values[0]
    half = len(values) // 2
    return _sum_tree(values[:half]) + _sum_tree(values[half:])


def _reduce_tree(values, combine) -> Float32:
    if len(values) == 1:
        return values[0]
    half = len(values) // 2
    return combine(_reduce_tree(values[:half], combine), _reduce_tree(values[half:], combine))


def _scale_of(magnitude: Float32):
    """Stored E4M3 scale of an NVFP4 block whose largest magnitude is `magnitude`: its byte
    and its value."""
    clamped = cute.arch.fmin(cute.arch.fmax(magnitude * 448.0, Float32(2.0**-9)), Float32(448.0))
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 a, lo, hi;\n"
        "  .reg .b32 h;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 a, {$r0}, {$r0};\n"
        "  cvt.u32.u16 {$w0}, a;\n"
        "  and.b32 {$w0}, {$w0}, 255;\n"
        "  cvt.rn.f16x2.e4m3x2 h, a;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 {$w1}, lo;\n"
        "}",
        write_only_types=[Int32, Float32],
        read_only_args=[clamped],
    )


def _e2m1_word(values):
    """E2M1 codes of eight values (round to nearest even, saturating): the 32-bit word that
    holds them, value i in bits [4i, 4i + 4), and the eight decoded values."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a0, a1, a2, a3;\n"
        "  .reg .b16 l0, u0, l1, u1, l2, u2, l3, u3;\n"
        "  .reg .b32 h0, h1, h2, h3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a0, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a1, {$r3}, {$r2};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a2, {$r5}, {$r4};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a3, {$r7}, {$r6};\n"
        "  mov.b32 {$w0}, {a0, a1, a2, a3};\n"
        "  cvt.rn.f16x2.e2m1x2 h0, a0;\n"
        "  cvt.rn.f16x2.e2m1x2 h1, a1;\n"
        "  cvt.rn.f16x2.e2m1x2 h2, a2;\n"
        "  cvt.rn.f16x2.e2m1x2 h3, a3;\n"
        "  mov.b32 {l0, u0}, h0;\n"
        "  mov.b32 {l1, u1}, h1;\n"
        "  mov.b32 {l2, u2}, h2;\n"
        "  mov.b32 {l3, u3}, h3;\n"
        "  cvt.f32.f16 {$w1}, l0;\n"
        "  cvt.f32.f16 {$w2}, u0;\n"
        "  cvt.f32.f16 {$w3}, l1;\n"
        "  cvt.f32.f16 {$w4}, u1;\n"
        "  cvt.f32.f16 {$w5}, l2;\n"
        "  cvt.f32.f16 {$w6}, u2;\n"
        "  cvt.f32.f16 {$w7}, l3;\n"
        "  cvt.f32.f16 {$w8}, u3;\n"
        "}",
        write_only_types=[Int32] + [Float32] * 8,
        read_only_args=list(values),
    )


def _pairs(values):
    """Consecutive values as pairs, the operands of the packed FP32 instructions."""
    return [(values[i], values[i + 1]) for i in range(0, len(values), 2)]


def _flat(pairs):
    return [pair[lane] for pair in pairs for lane in range(2)]


def _times(values, factor: Float32):
    """Every value times `factor`."""
    return _flat([cute.arch.mul_packed_f32x2(pair, (factor, factor)) for pair in _pairs(values)])


def _plus_times(values, others, factor: Float32):
    """value + other * factor for every pair of the two lists."""
    return _flat(
        [
            cute.arch.fma_packed_f32x2(other, (factor, factor), value)
            for value, other in zip(_pairs(values), _pairs(others))
        ]
    )


def _sum_squares(values) -> Float32:
    total = (Float32(0.0), Float32(0.0))
    for pair in _pairs(values):
        total = cute.arch.fma_packed_f32x2(pair, pair, total)
    return total[0] + total[1]


def _sum_pairwise(values) -> Float32:
    """Sum of an even number of values, two at a time."""
    pairs = _pairs(values)
    while len(pairs) > 1:
        halved = [
            cute.arch.add_packed_f32x2(pairs[i], pairs[i + 1]) for i in range(0, len(pairs) - 1, 2)
        ]
        pairs = halved + pairs[len(halved) * 2 :]
    return pairs[0][0] + pairs[0][1]


def _dot(values, others) -> Float32:
    """Sum of the products of two lists of values, accumulated along four chains."""
    chains = [(Float32(0.0), Float32(0.0))] * 4
    for i, (value, other) in enumerate(zip(_pairs(values), _pairs(others))):
        chains[i % 4] = cute.arch.fma_packed_f32x2(value, other, chains[i % 4])
    total = cute.arch.add_packed_f32x2(
        cute.arch.add_packed_f32x2(chains[0], chains[1]),
        cute.arch.add_packed_f32x2(chains[2], chains[3]),
    )
    return total[0] + total[1]


def _bf16_bits(x: Float32) -> Int32:
    """BF16 encoding of an FP32 value (round to nearest even), in the low 16 bits."""
    bits = _bits(x)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _hadamard(values):
    """Orthonormal Walsh-Hadamard transform of 128 FP32 values."""
    # Neighbours first, one value at a time; from then on a pair of values meets another pair.
    pairs = [(a + b, a - b) for a, b in _pairs(values)]
    minus = (Float32(-1.0), Float32(-1.0))
    stride = 1
    while stride < len(pairs):
        out = list(pairs)
        for base in range(0, len(pairs), 2 * stride):
            for j in range(stride):
                a, b = pairs[base + j], pairs[base + j + stride]
                out[base + j] = cute.arch.add_packed_f32x2(a, b)
                out[base + j + stride] = cute.arch.fma_packed_f32x2(b, minus, a)
        pairs = out
        stride *= 2
    return _times(_flat(pairs), Float32(1.0 / math.sqrt(HEAD_DIM)))


def _pack_block(values, first_share, second_gain):
    """Two NVFP4 blocks of 16 values.

    The first block rounds first_share * value. With second_gain None the second block
    rounds what the first left of the value (a left operand); otherwise it rounds
    value + second_gain * (value - first block) (a right operand).

    Returns the two code words of each block (value i in bits [4i, 4i + 4) of the words),
    their scales (byte, value) and the 16 values the two blocks stand for as a left operand
    (first + second).
    """
    scaled = _times(values, Float32(first_share)) if first_share != 1.0 else list(values)
    byte0, scale0 = _scale_of(_max_abs(scaled))
    in_codes = _times(scaled, Float32(SF_UNIT) / scale0)
    words0, firsts = [], []
    for j in range(0, SF_VEC, 8):
        word, *decoded = _e2m1_word(in_codes[j : j + 8])
        words0.append(word)
        firsts += decoded
    firsts = _times(firsts, scale0 * Float32(1.0 / SF_UNIT))
    # What the first block left of the values.
    rests = _plus_times(values, firsts, Float32(-1.0))
    if second_gain is not None:
        rests = _plus_times(values, rests, Float32(second_gain))
    byte1, scale1 = _scale_of(_max_abs(rests))
    in_codes = _times(rests, Float32(SF_UNIT) / scale1)
    words1, seconds = [], []
    for j in range(0, SF_VEC, 8):
        word, *decoded = _e2m1_word(in_codes[j : j + 8])
        words1.append(word)
        seconds += decoded
    totals = _plus_times(firsts, seconds, scale1 * Float32(1.0 / SF_UNIT))
    return words0, words1, (byte0, scale0), (byte1, scale1), totals


def _words(bytes_):
    """Bytes (Int32 values below 256) as little-endian 32-bit words."""
    return [
        bytes_[i] | (bytes_[i + 1] << 8) | (bytes_[i + 2] << 16) | (bytes_[i + 3] << 24)
        for i in range(0, len(bytes_), 4)
    ]


def _gmem(pointer, dtype, size: int) -> cute.Tensor:
    """`size` elements at a global-memory address that is a multiple of 16 bytes."""
    aligned = cute.make_ptr(dtype, pointer.toint(), cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(aligned, cute.make_layout(size))


class _HeadStatistics:
    """What the packing kernels read of the statistics kernels' output.

    Sums (or largest magnitudes) per channel come as one slot per chunk of CHUNK_ROWS rows,
    indexed (head, chunk, channel); the largest magnitude of a head's rotated, centered rows
    as one value per head."""

    # Steps of the weight's exponent per unit of the product of the stored operands, before
    # the query's and the keys' factors.
    steps_unit = SCORE_STEPS * math.log2(math.e) * PAIR_HEADROOM * HEAD_DIM**-0.5 / SF_UNIT**2

    @cute.jit
    def channel_sum(self, slots: cute.Tensor, head: Int32, chunks: Int32, channel: Int32):
        total = Float32(0.0)
        for j in cutlass.range(0, chunks, 1, unroll=16):
            total = total + slots[(head * chunks + j) * HEAD_DIM + channel]
        return total

    @cute.jit
    def channel_max(self, slots: cute.Tensor, head: Int32, chunks: Int32, channel: Int32):
        largest = Float32(0.0)
        for j in cutlass.range(0, chunks, 1, unroll=16):
            largest = cute.arch.fmax(largest, slots[(head * chunks + j) * HEAD_DIM + channel])
        return largest

    def keys_take(self, query_max: cute.Tensor, key_factor: Float32, kv_head: Int32, group: int):
        """The power of two the keys of a KV head take of the score unit: half of the
        smallest one any query row of its query heads needs."""
        largest = query_max[kv_head * group]
        for g in range(1, group):
            largest = cute.arch.fmax(largest, query_max[kv_head * group + g])
        steps = Float32(self.steps_unit) * cute.arch.fmax(largest, Float32(1e-30)) * key_factor
        out = ROW_MULT_BITS - (((_bits(steps) >> 23) & 0xFF) - 127)
        out = cutlass.select_(out < 0, Int32(0), out)
        out = cutlass.select_(out > 60, Int32(60), out)
        return out >> 1


class TefPrepareSums:
    """Per head and channel, the sum of a BF16 tensor (S, H, 128) over each chunk of
    CHUNK_ROWS rows, or with `largest` the largest magnitude. One thread per channel."""

    def __init__(self, largest: bool):
        self.largest = largest

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        slots: cute.Tensor,
        row_max: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """slots: FP32 (H, chunks, 128); row_max: FP32 (H), cleared here for the kernel that
        accumulates the largest row magnitude of each head."""
        num_rows, num_heads = problem_size
        chunks = (num_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        self.kernel(x, slots, row_max, num_rows, num_heads).launch(
            grid=[chunks, num_heads, 1], block=[HEAD_DIM, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        slots: cute.Tensor,
        row_max: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        channel, _, _ = cute.arch.thread_idx()
        chunk, head, _ = cute.arch.block_idx()
        chunks = (num_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        first = chunk * CHUNK_ROWS
        last = first + CHUNK_ROWS
        last = cutlass.select_(last > num_rows, num_rows, last)
        total = Float32(0.0)
        for row in cutlass.range(first, last, 1, unroll=4):
            value = Float32(x[(row * num_heads + head) * HEAD_DIM + channel])
            if cutlass.const_expr(self.largest):
                total = cute.arch.fmax(total, _abs(value))
            else:
                total = total + value
        slots[(head * chunks + chunk) * HEAD_DIM + channel] = total
        if chunk == 0 and channel == 0:
            row_max[head] = Float32(0.0)


class TefPrepareMeans(_HeadStatistics):
    """Per head and channel: the mean of the queries, the mean of the keys and the largest
    magnitude of the values, from the slots of their chunks. One CTA per head of each tensor,
    one thread per channel."""

    @cute.jit
    def __call__(
        self,
        q_sums: cute.Tensor,
        k_sums: cute.Tensor,
        v_max: cute.Tensor,
        q_mean: cute.Tensor,
        k_mean: cute.Tensor,
        v_scale: cute.Tensor,
        problem_size: tuple[Int32, Int32, Int32, Int32],
        stream: cuda.CUstream,
    ):
        query_rows, query_heads, key_rows, key_heads = problem_size
        self.kernel(
            q_sums,
            k_sums,
            v_max,
            q_mean,
            k_mean,
            v_scale,
            query_rows,
            query_heads,
            key_rows,
            key_heads,
        ).launch(grid=[query_heads + 2 * key_heads, 1, 1], block=[HEAD_DIM, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_sums: cute.Tensor,
        k_sums: cute.Tensor,
        v_max: cute.Tensor,
        q_mean: cute.Tensor,
        k_mean: cute.Tensor,
        v_scale: cute.Tensor,
        query_rows: Int32,
        query_heads: Int32,
        key_rows: Int32,
        key_heads: Int32,
    ):
        channel, _, _ = cute.arch.thread_idx()
        index, _, _ = cute.arch.block_idx()
        query_chunks = (query_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        key_chunks = (key_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        if index < query_heads:
            q_mean[index * HEAD_DIM + channel] = self.channel_sum(
                q_sums, index, query_chunks, channel
            ) / Float32(query_rows)
        elif index < query_heads + key_heads:
            head = index - query_heads
            k_mean[head * HEAD_DIM + channel] = self.channel_sum(
                k_sums, head, key_chunks, channel
            ) / Float32(key_rows)
        else:
            head = index - query_heads - key_heads
            v_scale[head * HEAD_DIM + channel] = cute.arch.fmax(
                self.channel_max(v_max, head, key_chunks, channel), Float32(1e-30)
            )


class TefPrepareRowMax(_HeadStatistics):
    """Per head, the largest magnitude of the rows of a BF16 tensor (S, H, 128) after
    centering with the head's mean and rotating. One thread per row."""

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        mean: cute.Tensor,
        row_max: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(x, mean, row_max, num_rows, num_heads).launch(
            grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        mean: cute.Tensor,
        row_max: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        row = tile * ROWS_PER_CTA + lane
        smem = utils.SmemAllocator()
        s_mean = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_mean[lane] = mean[head * HEAD_DIM + lane]
        cute.arch.sync_threads()
        source_row = cutlass.select_(row < num_rows, row, num_rows - 1)
        values = _load_row(x.iterator + (source_row * num_heads + head) * HEAD_DIM)
        rotated = _hadamard([values[c] - s_mean[c] for c in range(HEAD_DIM)])
        largest = cute.arch.warp_redux_sync(_max_abs(rotated), "fmax")
        if lane % 32 == 0:
            cute.arch.atomic_fmax(row_max.iterator + head, largest)


class TefPrepareQueries(_HeadStatistics):
    """Packs the query rows: codes, scales, score multiplier and bias seed per row."""

    def __init__(self, group: int, seed: bool = True):
        """seed: write the seed rows of the bias product."""
        self.group = group
        self.seed = seed

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        q4: cute.Tensor,
        q_sf: cute.Tensor,
        q_mult: cute.Tensor,
        q_seed: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """q: BF16 (S, H, 128); q4: codes as 32-bit words (S, H, 32); q_sf: scale bytes as
        words (H, padded S * 4); q_mult: FP32 (S, H); q_seed: BF16 pairs as words (S, H, 8);
        q_mean: FP32 (H, 128); q_max and k_max: the largest row magnitudes of the query heads
        and of the KV heads."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(q, q4, q_sf, q_mult, q_seed, q_mean, q_max, k_max, num_rows, num_heads).launch(
            grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        q4: cute.Tensor,
        q_sf: cute.Tensor,
        q_mult: cute.Tensor,
        q_seed: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        row = tile * ROWS_PER_CTA + lane
        valid = row < num_rows
        smem = utils.SmemAllocator()
        s_mean = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_mean[lane] = q_mean[head * HEAD_DIM + lane]
        cute.arch.sync_threads()
        # The key factor of the head's KV head: the largest magnitude of its rotated key rows
        # rounded up to a power of two.
        kv_head = head // self.group
        key_factor = _float(
            (127 + _pow2_ceil_exponent(cute.arch.fmax(k_max[kv_head], Float32(1e-30)))) << 23
        )
        keys_take = self.keys_take(q_max, key_factor, kv_head, self.group)

        # Scale words of the row: scale k of a row sits at byte (row % 32) * 16 +
        # (row % 128 // 32) * 4 + k % 4 of the 512-byte atom k // 4 of the row's 128-row tile.
        sf_word = (
            head * ((num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA) * (ROWS_PER_CTA * 4)
            + tile * (ROWS_PER_CTA * 4)
            + (lane % 32) * 4
            + lane // 32
        )
        # A thread past the last row packs the last row and stores only zero scales.
        source_row = cutlass.select_(valid, row, num_rows - 1)
        src = q.iterator + (source_row * num_heads + head) * HEAD_DIM
        values = _load_row(src)
        centered = [values[c] - s_mean[c] for c in range(HEAD_DIM)]
        rotated = _hadamard(centered)
        factor = cute.arch.fmax(_max_abs(rotated), Float32(1e-30))
        # Powers of two that leave the stored scales: `out` in all so that the row's
        # multiplier has ROW_MULT_BITS bits, `keys_take` of them through the keys.
        steps = Float32(self.steps_unit) * factor * key_factor
        exponent = ((_bits(steps) >> 23) & 0xFF) - 127
        out = ROW_MULT_BITS - exponent
        out = cutlass.select_(out < 0, Int32(0), out)
        out = cutlass.select_(out > 60, Int32(60), out)
        fold = _float((127 + keys_take - out) << 23)
        steps = steps * _float((127 + out) << 23)
        to_operand = fold / factor
        # Squared lengths of the row and of what its codes stand for, block by block, so that
        # a block's values are dead once it is packed.
        norm_in = Float32(0.0)
        norm_out = Float32(0.0)
        codes0, codes1, scales0, scales1 = [], [], [], []
        for blk in cutlass.range_constexpr(HEAD_DIM // SF_VEC):
            block = rotated[blk * SF_VEC : (blk + 1) * SF_VEC]
            norm_in = norm_in + _sum_squares(block)
            c0, c1, sf0, sf1, totals = _pack_block(
                _times(block, to_operand), PAIR_FIRST_SHARE, None
            )
            norm_out = norm_out + _sum_squares(totals)
            codes0 += c0
            codes1 += c1
            scales0.append(sf0[0])
            scales1.append(sf1[0])
        # The multiplier restores the length the row lost to rounding.
        from_operand = factor / fold
        gain = _sqrt(
            norm_in / cute.arch.fmax(norm_out * from_operand * from_operand, Float32(1e-30))
        )
        mult = cute.arch.fmax(_round_even(steps * gain), Float32(1.0))

        words = codes0 + codes1
        r_out = cute.make_rmem_tensor(HEAD_DIM // 4, Int32)
        for i in cutlass.range_constexpr(HEAD_DIM // 4):
            r_out[i] = words[i]
        sf_words = _words(scales0 + scales1)
        # The seed of the bias product: SCORE_STEPS * log2(e) / mult as BF16 high and low
        # parts in slots (high, high, low, low).
        seed = Float32(SCORE_STEPS * math.log2(math.e)) / mult
        high = _bf16_bits(seed)
        low = _bf16_bits(seed - _float(high << 16))
        r_seed = cute.make_rmem_tensor(8, Int32)
        r_seed[0] = high | (high << 16)
        r_seed[1] = low | (low << 16)
        for i in cutlass.range_constexpr(2, 8):
            r_seed[i] = Int32(0)
        if valid:
            dst = q4.iterator + (row * num_heads + head) * (HEAD_DIM // 4)
            for i in cutlass.range_constexpr(0, HEAD_DIM // 4, 4):
                _gmem(dst + i, Int32, 4).store(
                    cute.make_tensor(r_out.iterator + i, cute.make_layout(4)).load()
                )
            q_mult[row * num_heads + head] = mult
        if valid and cutlass.const_expr(self.seed):
            seed_dst = q_seed.iterator + (row * num_heads + head) * 8
            for i in cutlass.range_constexpr(0, 8, 4):
                _gmem(seed_dst + i, Int32, 4).store(
                    cute.make_tensor(r_seed.iterator + i, cute.make_layout(4)).load()
                )
        for atom in cutlass.range_constexpr(4):
            q_sf[sf_word + atom * ROWS_PER_CTA] = cutlass.select_(valid, sf_words[atom], Int32(0))


def _e4m3_byte(x: Float32) -> Int32:
    """E4M3 encoding of x (round to nearest even, saturating)."""
    packed = cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 a;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 a, {$r0}, {$r0};\n"
        "  cvt.u32.u16 {$w0}, a;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[x],
    )
    return packed & 0xFF


def _e4m3_word(v0: Float32, v1: Float32, v2: Float32, v3: Float32) -> Int32:
    """E4M3 encodings (round to nearest even, saturating) of four values, v0 in the low byte."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\n"
        "  mov.b32 {$w0}, {lo, hi};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[v0, v1, v2, v3],
    )


def _load_row(pointer):
    """128 BF16 values at a global-memory address, as FP32."""
    r_in = cute.make_rmem_tensor(HEAD_DIM, cutlass.BFloat16)
    for c in range(0, HEAD_DIM, 8):
        cute.make_tensor(r_in.iterator + c, cute.make_layout(8)).store(
            _gmem(pointer + c, cutlass.BFloat16, 8).load()
        )
    return [Float32(r_in[c]) for c in range(HEAD_DIM)]


def _store_words(pointer, words):
    """32-bit words to a global-memory address, 16 bytes at a time."""
    r_out = cute.make_rmem_tensor(len(words), Int32)
    for i in range(len(words)):
        r_out[i] = words[i]
    for i in range(0, len(words), 4):
        _gmem(pointer + i, Int32, 4).store(
            cute.make_tensor(r_out.iterator + i, cute.make_layout(4)).load()
        )


def _pow2_ceil_exponent(x: Float32) -> Int32:
    """Exponent of the smallest power of two that is not below the positive value x."""
    bits = _bits(x)
    exponent = ((bits >> 23) & 0xFF) - 127
    return exponent + cutlass.select_((bits & 0x7FFFFF) != 0, Int32(1), Int32(0))


class TefPrepareKeys(_HeadStatistics):
    """Packs the key rows: codes and scales per row, and the row's bias for each of the
    `group` query heads that share its KV head."""

    def __init__(self, group: int, key_gain: float, padded_bias: tuple[int, int]):
        """padded_bias: BF16 bit patterns of the high and low parts of the bias of the keys
        that pad the last tile."""
        self.group = group
        self.key_gain = key_gain
        self.padded_bias = padded_bias

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        k4: cute.Tensor,
        k_sf: cute.Tensor,
        k_bias16: cute.Tensor,
        k_mean: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """k: BF16 (S, H, 128); k4: codes as words (S, H, 32); k_sf: scale bytes as words
        (H, padded S * 4); k_bias16: BF16 pairs as words (H * group, padded S, 8); k_mean: FP32
        (H, 128); q_mean: FP32 (H * group, 128); q_max and k_max: the largest row magnitudes of
        the query heads and of the KV heads."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(
            k, k4, k_sf, k_bias16, k_mean, q_mean, q_max, k_max, num_rows, num_heads, scale
        ).launch(grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        k: cute.Tensor,
        k4: cute.Tensor,
        k_sf: cute.Tensor,
        k_bias16: cute.Tensor,
        k_mean: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        scale: Float32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        row = tile * ROWS_PER_CTA + lane
        valid = row < num_rows
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        smem = utils.SmemAllocator()
        s_mean = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_query = smem.allocate_tensor(
            Float32, cute.make_layout(self.group * HEAD_DIM), byte_alignment=16
        )
        s_mean[lane] = k_mean[head * HEAD_DIM + lane]
        for g in cutlass.range_constexpr(self.group):
            s_query[g * HEAD_DIM + lane] = q_mean[(head * self.group + g) * HEAD_DIM + lane]
        cute.arch.sync_threads()
        factor_exponent = _pow2_ceil_exponent(cute.arch.fmax(k_max[head], Float32(1e-30)))
        keys_take = self.keys_take(q_max, _float((127 + factor_exponent) << 23), head, self.group)

        source_row = cutlass.select_(valid, row, num_rows - 1)
        values = _load_row(k.iterator + (source_row * num_heads + head) * HEAD_DIM)
        centered = [values[c] - s_mean[c] for c in range(HEAD_DIM)]
        # The bias of the row for each query head: the head's mean query times the centered key.
        bias_words = []
        for g in cutlass.range_constexpr(self.group):
            bias = _sum_tree([centered[c] * s_query[g * HEAD_DIM + c] for c in range(HEAD_DIM)])
            bias = bias * scale
            high = _bf16_bits(bias)
            low = _bf16_bits(bias - _float(high << 16))
            high = cutlass.select_(valid, high, Int32(self.padded_bias[0]))
            low = cutlass.select_(valid, low, Int32(self.padded_bias[1]))
            bias_words.append(high | (low << 16))
        rotated = _hadamard(centered)
        # The row is packed relative to its largest magnitude rounded up to a power of two;
        # that power of two, relative to the head's, goes into the stored scales.
        row_exponent = _pow2_ceil_exponent(cute.arch.fmax(_max_abs(rotated), Float32(1e-30)))
        to_operand = _float((127 - row_exponent - keys_take - 1) << 23)
        to_stored = _float((127 + row_exponent - factor_exponent) << 23)
        codes0, codes1, scales0, scales1 = [], [], [], []
        for blk in cutlass.range_constexpr(HEAD_DIM // SF_VEC):
            c0, c1, sf0, sf1, _ = _pack_block(
                _times(rotated[blk * SF_VEC : (blk + 1) * SF_VEC], to_operand),
                1.0,
                self.key_gain,
            )
            codes0 += c0
            codes1 += c1
            scales0.append(_e4m3_byte(sf0[1] * to_stored))
            scales1.append(_e4m3_byte(sf1[1] * to_stored))
        sf_words = _words(scales0 + scales1)
        if valid:
            _store_words(
                k4.iterator + (row * num_heads + head) * (HEAD_DIM // 4),
                codes0 + codes1,
            )
        sf_word = (
            head * tiles * (ROWS_PER_CTA * 4)
            + tile * (ROWS_PER_CTA * 4)
            + (lane % 32) * 4
            + lane // 32
        )
        for atom in cutlass.range_constexpr(4):
            k_sf[sf_word + atom * ROWS_PER_CTA] = cutlass.select_(valid, sf_words[atom], Int32(0))
        # Slots (high, low, high, low) of the bias product's key operand, zeros behind them.
        for g in cutlass.range_constexpr(self.group):
            dst = k_bias16.iterator + ((head * self.group + g) * tiles * ROWS_PER_CTA + row) * 8
            _store_words(dst, [bias_words[g], bias_words[g]] + [Int32(0)] * 6)


class TefPrepareValues(_HeadStatistics):
    """Casts the value rows to E4M3 of v / v_scale * 448, v_scale the largest magnitude of a
    channel over the keys of a KV head."""

    @cute.jit
    def __call__(
        self,
        v: cute.Tensor,
        v8: cute.Tensor,
        v_scale: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """v: BF16 (S, H, 128); v8: E4M3 bytes as words (S, H, 32); v_scale: FP32 (H, 128)."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(v, v8, v_scale, num_rows, num_heads).launch(
            grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Tensor,
        v8: cute.Tensor,
        v_scale: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        row = tile * ROWS_PER_CTA + lane
        smem = utils.SmemAllocator()
        s_scale = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_scale[lane] = v_scale[head * HEAD_DIM + lane]
        cute.arch.sync_threads()
        if row < num_rows:
            values = _load_row(v.iterator + (row * num_heads + head) * HEAD_DIM)
            units = [values[c] / s_scale[c] * Float32(448.0) for c in range(HEAD_DIM)]
            words = [
                _e4m3_word(units[c], units[c + 1], units[c + 2], units[c + 3])
                for c in range(0, HEAD_DIM, 4)
            ]
            _store_words(v8.iterator + (row * num_heads + head) * (HEAD_DIM // 4), words)


SUM_ROWS = 16
V8_SCALE = 448.0


def _e4m3_digit(x: Float32):
    """E4M3 encoding of x (round to nearest even, saturating): its byte and its value."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 a, lo, hi;\n"
        "  .reg .b32 h;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 a, {$r0}, {$r0};\n"
        "  cvt.u32.u16 {$w0}, a;\n"
        "  and.b32 {$w0}, {$w0}, 255;\n"
        "  cvt.rn.f16x2.e4m3x2 h, a;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 {$w1}, lo;\n"
        "}",
        write_only_types=[Int32, Float32],
        read_only_args=[x],
    )


def _fit_block(values, fits):
    """One NVFP4 block of 16 values whose stored scale is the block's largest magnitude times
    the factor of `fits` that leaves the least squared rounding error (the first of equally
    good ones). Returns the two code words, the scale (byte, value) and the decoded values."""
    largest = _max_abs(values)
    best = None
    for fit in fits:
        byte, scale = _scale_of(largest * Float32(fit) if fit != 1.0 else largest)
        in_codes = _times(values, Float32(SF_UNIT) / scale)
        words, decoded = [], []
        for j in range(0, SF_VEC, 8):
            word, *eight = _e2m1_word(in_codes[j : j + 8])
            words.append(word)
            decoded += eight
        decoded = _times(decoded, scale * Float32(1.0 / SF_UNIT))
        error = _sum_squares(_plus_times(values, decoded, Float32(-1.0)))
        if best is None:
            best = (words, byte, scale, decoded, error)
        else:
            better = error < best[4]
            best = (
                [cutlass.select_(better, new, old) for new, old in zip(words, best[0])],
                cutlass.select_(better, byte, best[1]),
                cutlass.select_(better, scale, best[2]),
                [cutlass.select_(better, new, old) for new, old in zip(decoded, best[3])],
                cutlass.select_(better, error, best[4]),
            )
    return best[0], best[1], best[2], best[3]


class TefPrepareRotatedStatistics:
    """Per head, tile of ROWS_PER_CTA rows and rotated channel: the sum, the smallest and the
    largest value of the rotated rows of a BF16 tensor (S, H, 128). One thread per row, which
    then reduces one channel over the tile's rows."""

    # A row's values sit ROWS_PER_CTA + 1 words apart from the next row's, so that neither the
    # rows' stores nor the channels' loads share a bank within a warp.
    pitch = ROWS_PER_CTA + 1

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        stats: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """stats: FP32 (H, tiles, 3, 128): sum, smallest, largest."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(x, stats, num_rows, num_heads).launch(
            grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, stats: cute.Tensor, num_rows: Int32, num_heads: Int32):
        self.reduce(utils.SmemAllocator(), x, stats, num_rows, num_heads)

    def reduce(self, smem, x, stats, num_rows: Int32, num_heads: Int32, s_vector=None):
        """Writes the statistics of this CTA's tile; returns the product of the thread's
        rotated row with the 128 values of `s_vector` in shared memory, if given."""
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        s_rows = smem.allocate_tensor(
            Float32, cute.make_layout(self.pitch * ROWS_PER_CTA), byte_alignment=16
        )
        row = tile * ROWS_PER_CTA + lane
        source_row = cutlass.select_(row < num_rows, row, num_rows - 1)
        rotated = _hadamard(_load_row(x.iterator + (source_row * num_heads + head) * HEAD_DIM))
        product = None
        if s_vector is not None:
            product = _dot(rotated, [s_vector[c] for c in range(HEAD_DIM)])
        for c in range(HEAD_DIM):
            s_rows[lane * self.pitch + c] = rotated[c]
        cute.arch.sync_threads()
        # A row behind the last one repeats the last one (no effect on the extremes): the sum
        # gives up the last row once for each of them.
        values = [s_rows[r * self.pitch + lane] for r in range(ROWS_PER_CTA)]
        behind = (tile + 1) * ROWS_PER_CTA - num_rows
        repeats = cutlass.select_(behind > 0, Float32(behind), Float32(0.0))
        total = _sum_pairwise(values) - repeats * values[ROWS_PER_CTA - 1]
        smallest = _reduce_tree(values, cute.arch.fmin)
        largest = _reduce_tree(values, cute.arch.fmax)
        out = (head * tiles + tile) * (3 * HEAD_DIM) + lane
        stats[out] = total
        stats[out + HEAD_DIM] = smallest
        stats[out + 2 * HEAD_DIM] = largest
        return product


class TefPrepareKeyStatistics(TefPrepareRotatedStatistics):
    """The rotated statistics of the keys and, per KV head, the two ends of the products of
    its keys with `share` of the mean query of its group of `group` query heads."""

    def __init__(self, group: int, share: float):
        self.group = group
        self.share = share

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        stats: cute.Tensor,
        q_head_stats: cute.Tensor,
        ends: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        query_rows: Int32,
        stream: cuda.CUstream,
    ):
        """q_head_stats: FP32 (H * group, 3, 128), the sums first; ends: FP32 (H, 2), raised to
        the largest product and to the largest negated product."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.key_kernel(k, stats, q_head_stats, ends, num_rows, num_heads, query_rows).launch(
            grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def key_kernel(
        self,
        k: cute.Tensor,
        stats: cute.Tensor,
        q_head_stats: cute.Tensor,
        ends: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        query_rows: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        group_sum = Float32(0.0)
        for g in cutlass.range_constexpr(self.group):
            group_sum = group_sum + q_head_stats[(head * self.group + g) * (3 * HEAD_DIM) + lane]
        s_center[lane] = group_sum * (Float32(self.share / self.group) / Float32(query_rows))
        cute.arch.sync_threads()
        product = self.reduce(smem, k, stats, num_rows, num_heads, s_center)
        valid = tile * ROWS_PER_CTA + lane < num_rows
        high = cute.arch.warp_redux_sync(
            cutlass.select_(valid, product, Float32(-math.inf)), "fmax"
        )
        low = cute.arch.warp_redux_sync(
            cutlass.select_(valid, Float32(0.0) - product, Float32(-math.inf)), "fmax"
        )
        if lane % 32 == 0:
            cute.arch.atomic_fmax(ends.iterator + head * 2, high)
            cute.arch.atomic_fmax(ends.iterator + head * 2 + 1, low)


class TefPrepareQueryHeadStatistics:
    """From the rotated statistics of the queries: per query head and rotated channel the sum,
    the smallest and the largest value over its rows. One CTA per head; a thread per channel
    and per share of the tiles. Also resets the ends of the key products of every KV head,
    each serving `group` query heads."""

    def __init__(self, group: int):
        self.group = group

    @cute.jit
    def __call__(
        self,
        q_stats: cute.Tensor,
        head_stats: cute.Tensor,
        ends: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """q_stats: FP32 (H, tiles, 3, 128); head_stats: FP32 (H, 3, 128); ends: FP32
        (H / group, 2)."""
        num_rows, num_heads = problem_size
        self.kernel(q_stats, head_stats, ends, num_rows).launch(
            grid=[num_heads, 1, 1], block=[HEAD_DIM, GROUP_THREADS, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self, q_stats: cute.Tensor, head_stats: cute.Tensor, ends: cute.Tensor, num_rows: Int32
    ):
        channel, part, _ = cute.arch.thread_idx()
        head, _, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        size = GROUP_THREADS * HEAD_DIM
        s_sum = smem.allocate_tensor(Float32, cute.make_layout(size), byte_alignment=16)
        s_low = smem.allocate_tensor(Float32, cute.make_layout(size), byte_alignment=16)
        s_high = smem.allocate_tensor(Float32, cute.make_layout(size), byte_alignment=16)
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        total = Float32(0.0)
        smallest = Float32(math.inf)
        largest = Float32(-math.inf)
        for j in cutlass.range(part, tiles, GROUP_THREADS, unroll=8):
            at = (head * tiles + j) * (3 * HEAD_DIM) + channel
            total = total + q_stats[at]
            smallest = cute.arch.fmin(smallest, q_stats[at + HEAD_DIM])
            largest = cute.arch.fmax(largest, q_stats[at + 2 * HEAD_DIM])
        slot = part * HEAD_DIM + channel
        s_sum[slot] = total
        s_low[slot] = smallest
        s_high[slot] = largest
        cute.arch.sync_threads()
        if part == 0:
            for g in cutlass.range_constexpr(1, GROUP_THREADS):
                total = total + s_sum[g * HEAD_DIM + channel]
                smallest = cute.arch.fmin(smallest, s_low[g * HEAD_DIM + channel])
                largest = cute.arch.fmax(largest, s_high[g * HEAD_DIM + channel])
            out = head * (3 * HEAD_DIM) + channel
            head_stats[out] = total
            head_stats[out + HEAD_DIM] = smallest
            head_stats[out + 2 * HEAD_DIM] = largest
            if channel < 2 and head % self.group == 0:
                ends[head // self.group * 2 + channel] = Float32(-math.inf)


class TefPrepareCenters:
    """From the statistics of the query heads and the rotated statistics of the keys: per
    query head `share` of the mean query of the head's group of `group` query heads, per KV
    head the mean key, and per head the largest magnitude of its rows once centered with that
    vector and rotated. The share of a KV head shrinks until the bias of its keys, `scale`
    times their products with the center, spans at most `bias_span`. One CTA per KV head for
    its query heads, a row of threads per head, and one for its keys, a row of threads per
    share of the tiles. Also resets the largest key bias of every KV head."""

    def __init__(self, group: int, share: float, bias_span: float):
        if group > GROUP_THREADS:
            raise ValueError(f"A KV head serves at most {GROUP_THREADS} query heads")
        self.group = group
        self.share = share
        self.bias_span = bias_span

    @cute.jit
    def __call__(
        self,
        q_stats: cute.Tensor,
        k_stats: cute.Tensor,
        ends: cute.Tensor,
        q_center: cute.Tensor,
        k_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        bias_max: cute.Tensor,
        problem_size: tuple[Int32, Int32, Int32, Int32],
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """q_stats: FP32 (H * group, 3, 128), per query head; k_stats: FP32 (H, tiles, 3, 128);
        ends: FP32 (H, 2), the largest product and the largest negated product of a KV head's
        keys with `share` of its group's mean query."""
        query_rows, _, key_rows, key_heads = problem_size
        self.kernel(
            q_stats,
            k_stats,
            ends,
            q_center,
            k_mean,
            q_max,
            k_max,
            bias_max,
            query_rows,
            key_rows,
            key_heads,
            scale,
        ).launch(grid=[2 * key_heads, 1, 1], block=[HEAD_DIM, GROUP_THREADS, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_stats: cute.Tensor,
        k_stats: cute.Tensor,
        ends: cute.Tensor,
        q_center: cute.Tensor,
        k_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        bias_max: cute.Tensor,
        query_rows: Int32,
        key_rows: Int32,
        key_heads: Int32,
        scale: Float32,
    ):
        channel, member, _ = cute.arch.thread_idx()
        index, _, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        size = GROUP_THREADS * HEAD_DIM
        s_sum = smem.allocate_tensor(Float32, cute.make_layout(size), byte_alignment=16)
        s_low = smem.allocate_tensor(Float32, cute.make_layout(size), byte_alignment=16)
        s_high = smem.allocate_tensor(Float32, cute.make_layout(size), byte_alignment=16)
        s_top = smem.allocate_tensor(
            Float32, cute.make_layout(GROUP_THREADS * (HEAD_DIM // 32)), byte_alignment=16
        )
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_plain = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        of_queries = index < key_heads
        kv_head = cutlass.select_(of_queries, index, index - key_heads)
        tiles = (key_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        head = kv_head * self.group + member
        slot = member * HEAD_DIM + channel
        # A row of threads holds a query head's statistics, or those of its share of the
        # tiles of the keys; rows without a query head hold nothing.
        total = Float32(0.0)
        smallest = Float32(math.inf)
        largest = Float32(-math.inf)
        if of_queries:
            if member < self.group:
                at = head * (3 * HEAD_DIM) + channel
                total = q_stats[at]
                smallest = q_stats[at + HEAD_DIM]
                largest = q_stats[at + 2 * HEAD_DIM]
        else:
            for j in cutlass.range(member, tiles, GROUP_THREADS, unroll=8):
                at = (kv_head * tiles + j) * (3 * HEAD_DIM) + channel
                total = total + k_stats[at]
                smallest = cute.arch.fmin(smallest, k_stats[at + HEAD_DIM])
                largest = cute.arch.fmax(largest, k_stats[at + 2 * HEAD_DIM])
        s_sum[slot] = total
        s_low[slot] = smallest
        s_high[slot] = largest
        cute.arch.sync_threads()
        # The rotated center: the share of the mean over the rows of all the heads. The keys
        # of a KV head are one head: its rows of threads combine.
        center = Float32(0.0)
        key_low = Float32(math.inf)
        key_high = Float32(-math.inf)
        for g in cutlass.range_constexpr(GROUP_THREADS):
            center = center + s_sum[g * HEAD_DIM + channel]
            key_low = cute.arch.fmin(key_low, s_low[g * HEAD_DIM + channel])
            key_high = cute.arch.fmax(key_high, s_high[g * HEAD_DIM + channel])
        span = cute.arch.fmax((ends[kv_head * 2] + ends[kv_head * 2 + 1]) * scale, Float32(1e-30))
        fit = cute.arch.fmin(Float32(self.bias_span) / span, Float32(1.0))
        center = center * cutlass.select_(
            of_queries,
            Float32(self.share / self.group) * fit / Float32(query_rows),
            Float32(1.0) / Float32(key_rows),
        )
        smallest = cutlass.select_(of_queries, smallest, key_low)
        largest = cutlass.select_(of_queries, largest, key_high)
        if member == 0:
            s_center[channel] = center
        # The largest magnitude of this head's centered, rotated rows: over each warp's
        # channels, then over the warps of the row of threads.
        warp_top = cute.arch.warp_redux_sync(
            cute.arch.fmax(largest - center, center - smallest), "fmax"
        )
        if channel % 32 == 0:
            s_top[member * (HEAD_DIM // 32) + channel // 32] = warp_top
        cute.arch.sync_threads()
        if channel == 0:
            top = Float32(0.0)
            for w in cutlass.range_constexpr(HEAD_DIM // 32):
                top = cute.arch.fmax(top, s_top[member * (HEAD_DIM // 32) + w])
            if of_queries:
                if member < self.group:
                    q_max[head] = top
            elif member == 0:
                k_max[kv_head] = top
                bias_max[kv_head] = Float32(-math.inf)
        # Back from the rotated channels: the transform is its own inverse. The first row of
        # threads runs its stages, a thread per channel, between the two copies of the center.
        for stage in cutlass.range_constexpr(HEAD_DIM.bit_length() - 1):
            stride = 1 << stage
            source, target = (s_center, s_plain) if stage % 2 == 0 else (s_plain, s_center)
            if member == 0:
                first = source[channel & (HEAD_DIM - 1 - stride)]
                second = source[channel | stride]
                target[channel] = cutlass.select_(
                    (channel & stride) == 0, first + second, first - second
                )
            cute.arch.sync_threads()
        plain = s_plain[channel] * Float32(1.0 / math.sqrt(HEAD_DIM))
        if of_queries:
            if member < self.group:
                q_center[head * HEAD_DIM + channel] = plain
        elif member == 0:
            k_mean[kv_head * HEAD_DIM + channel] = plain


class TefPrepareFittedKeys(_HeadStatistics):
    """Packs the key rows for the kernel that takes the key bias in the values: codes and
    scales per row, every block with the best of `fits` scales, and the row's bias, the
    product of the centered key and the center of the KV head's query heads."""

    def __init__(self, group: int, key_gain: float, fits: tuple[float, ...]):
        self.group = group
        self.key_gain = key_gain
        self.fits = fits

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        k4: cute.Tensor,
        k_sf: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        k_mean: cute.Tensor,
        q_center: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """k: BF16 (S, H, 128); k4: codes as words (S, H, 32); k_sf: scale bytes as words
        (H, padded S * 4); key_bias: FP32 (S, H), written; bias_max: FP32 (H), raised to the
        largest bias of each KV head; k_mean: FP32 (H, 128); q_center: FP32 (H * group, 128);
        q_max and k_max: the largest row magnitudes of the query heads and of the KV heads."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(
            k,
            k4,
            k_sf,
            key_bias,
            bias_max,
            k_mean,
            q_center,
            q_max,
            k_max,
            num_rows,
            num_heads,
            scale,
        ).launch(grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        k: cute.Tensor,
        k4: cute.Tensor,
        k_sf: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        k_mean: cute.Tensor,
        q_center: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        scale: Float32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        row = tile * ROWS_PER_CTA + lane
        valid = row < num_rows
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        smem = utils.SmemAllocator()
        s_mean = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_row = smem.allocate_tensor(
            Float32, cute.make_layout(HEAD_DIM * ROWS_PER_CTA), byte_alignment=16
        )
        s_mean[lane] = k_mean[head * HEAD_DIM + lane]
        s_center[lane] = q_center[head * self.group * HEAD_DIM + lane]
        cute.arch.sync_threads()
        factor_exponent = _pow2_ceil_exponent(cute.arch.fmax(k_max[head], Float32(1e-30)))
        keys_take = self.keys_take(q_max, _float((127 + factor_exponent) << 23), head, self.group)

        source_row = cutlass.select_(valid, row, num_rows - 1)
        values = _load_row(k.iterator + (source_row * num_heads + head) * HEAD_DIM)
        centered = [values[c] - s_mean[c] for c in range(HEAD_DIM)]
        bias = _sum_tree([centered[c] * s_center[c] for c in range(HEAD_DIM)]) * scale
        if valid:
            key_bias[row * num_heads + head] = bias
        largest = cute.arch.warp_redux_sync(
            cutlass.select_(valid, bias, Float32(-math.inf)), "fmax"
        )
        if lane % 32 == 0:
            cute.arch.atomic_fmax(bias_max.iterator + head, largest)
        rotated = _hadamard(centered)
        row_exponent = _pow2_ceil_exponent(cute.arch.fmax(_max_abs(rotated), Float32(1e-30)))
        to_operand = _float((127 - row_exponent - keys_take - 1) << 23)
        to_stored = _float((127 + row_exponent - factor_exponent) << 23)
        # The blocks go through one copy of the fitting code: the row waits in shared memory.
        operand = _times(rotated, to_operand)
        for c in cutlass.range_constexpr(HEAD_DIM):
            s_row[c * ROWS_PER_CTA + lane] = operand[c]
        code_word = (row * num_heads + head) * (HEAD_DIM // 4)
        half = HEAD_DIM // SF_VEC // 2
        low0, high0, low1, high1 = Int32(0), Int32(0), Int32(0), Int32(0)
        for blk in cutlass.range(0, HEAD_DIM // SF_VEC, 1, unroll=1):
            block = [s_row[(blk * SF_VEC + j) * ROWS_PER_CTA + lane] for j in range(SF_VEC)]
            words0, _, scale0, first = _fit_block(block, self.fits)
            rest = _plus_times(block, first, Float32(-1.0))
            words1, _, scale1, _ = _fit_block(
                _plus_times(block, rest, Float32(self.key_gain)), self.fits
            )
            shift = (blk % half) * 8
            byte0 = _e4m3_byte(scale0 * to_stored) << shift
            byte1 = _e4m3_byte(scale1 * to_stored) << shift
            low0 = low0 | cutlass.select_(blk < half, byte0, Int32(0))
            high0 = high0 | cutlass.select_(blk < half, Int32(0), byte0)
            low1 = low1 | cutlass.select_(blk < half, byte1, Int32(0))
            high1 = high1 | cutlass.select_(blk < half, Int32(0), byte1)
            if valid:
                for j in cutlass.range_constexpr(SF_VEC // 8):
                    k4[code_word + blk * (SF_VEC // 8) + j] = words0[j]
                    k4[code_word + HEAD_DIM // 8 + blk * (SF_VEC // 8) + j] = words1[j]
        sf_words = [low0, high0, low1, high1]
        sf_word = (
            head * tiles * (ROWS_PER_CTA * 4)
            + tile * (ROWS_PER_CTA * 4)
            + (lane % 32) * 4
            + lane // 32
        )
        for atom in cutlass.range_constexpr(4):
            k_sf[sf_word + atom * ROWS_PER_CTA] = cutlass.select_(valid, sf_words[atom], Int32(0))


class TefPrepareWeightedLargest:
    """Per KV head and channel, the largest magnitude of the values times their key's weight
    factor exp(bias - largest bias) over each chunk of CHUNK_ROWS keys. One thread per
    channel; the first CHUNK_ROWS threads also compute the chunk's weight factors."""

    @cute.jit
    def __call__(
        self,
        v: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        slots: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        num_rows, num_heads = problem_size
        chunks = (num_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        self.kernel(v, key_bias, bias_max, slots, num_rows, num_heads).launch(
            grid=[chunks, num_heads, 1], block=[HEAD_DIM, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        slots: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        channel, _, _ = cute.arch.thread_idx()
        chunk, head, _ = cute.arch.block_idx()
        chunks = (num_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        first = chunk * CHUNK_ROWS
        last = first + CHUNK_ROWS
        last = cutlass.select_(last > num_rows, num_rows, last)
        smem = utils.SmemAllocator()
        s_weight = smem.allocate_tensor(Float32, cute.make_layout(CHUNK_ROWS), byte_alignment=16)
        if channel < CHUNK_ROWS and first + channel < last:
            s_weight[channel] = cute.math.exp(
                key_bias[(first + channel) * num_heads + head] - bias_max[head]
            )
        cute.arch.sync_threads()
        largest = Float32(0.0)
        for row in cutlass.range(first, last, 1, unroll=4):
            value = Float32(v[(row * num_heads + head) * HEAD_DIM + channel])
            largest = cute.arch.fmax(largest, _abs(value * s_weight[row - first]))
        slots[(head * chunks + chunk) * HEAD_DIM + channel] = largest


class TefPrepareValueScale(_HeadStatistics):
    """Per KV head and channel the largest of the chunk maxima: the scale of the values."""

    @cute.jit
    def __call__(
        self,
        slots: cute.Tensor,
        v_scale: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        num_rows, num_heads = problem_size
        self.kernel(slots, v_scale, num_rows).launch(
            grid=[num_heads, 1, 1], block=[HEAD_DIM, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, slots: cute.Tensor, v_scale: cute.Tensor, num_rows: Int32):
        channel, _, _ = cute.arch.thread_idx()
        head, _, _ = cute.arch.block_idx()
        chunks = (num_rows + CHUNK_ROWS - 1) // CHUNK_ROWS
        v_scale[head * HEAD_DIM + channel] = cute.arch.fmax(
            self.channel_max(slots, head, chunks, channel), Float32(1e-30)
        )


class TefPrepareValueTiles:
    """Value tiles of the kernel that takes the key bias in the values: per KV head and
    128-key tile, HEAD_DIM + SUM_ROWS rows of 128 E4M3 bytes. Row c < HEAD_DIM is channel c of
    the tile's keys, each times its key's weight factor, as v * factor / v_scale * 448; rows
    HEAD_DIM and HEAD_DIM + 1 are the two digits of 448 * factor; the others are zero. Keys
    behind the last one are zero in every row. One thread per row."""

    threads = 160

    @cute.jit
    def __call__(
        self,
        v: cute.Tensor,
        v8: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """v: BF16 (S, H, 128); v8: bytes as words (H, HEAD_DIM + SUM_ROWS, padded S / 4)."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(v, v8, key_bias, bias_max, v_scale, num_rows, num_heads).launch(
            grid=[tiles, num_heads, 1], block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Tensor,
        v8: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        smem = utils.SmemAllocator()
        s_gain = smem.allocate_tensor(Float32, cute.make_layout(ROWS_PER_CTA), byte_alignment=16)
        if lane < ROWS_PER_CTA:
            key = tile * ROWS_PER_CTA + lane
            source = cutlass.select_(key < num_rows, key, num_rows - 1)
            gain = cute.math.exp(key_bias[source * num_heads + head] - bias_max[head])
            s_gain[lane] = cutlass.select_(key < num_rows, gain, Float32(0.0))
        cute.arch.sync_threads()
        rows = HEAD_DIM + SUM_ROWS
        dst = v8.iterator + ((head * rows + lane) * tiles + tile) * (ROWS_PER_CTA // 4)
        if lane < HEAD_DIM:
            to_units = Float32(V8_SCALE) / v_scale[head * HEAD_DIM + lane]
            units = []
            for j in cutlass.range_constexpr(ROWS_PER_CTA):
                key = tile * ROWS_PER_CTA + j
                source = cutlass.select_(key < num_rows, key, num_rows - 1)
                value = Float32(v[(source * num_heads + head) * HEAD_DIM + lane])
                # A key behind the last one is a positive zero whatever the sign of the value.
                value = cutlass.select_(key < num_rows, value, Float32(0.0))
                units.append(value * s_gain[j] * to_units)
            _store_words(
                dst,
                [
                    _e4m3_word(units[j], units[j + 1], units[j + 2], units[j + 3])
                    for j in range(0, ROWS_PER_CTA, 4)
                ],
            )
        elif lane < rows:
            second = lane == HEAD_DIM + 1
            digits = lane < HEAD_DIM + 2
            bytes_ = []
            for j in cutlass.range_constexpr(ROWS_PER_CTA):
                target = s_gain[j] * Float32(V8_SCALE)
                byte0, value0 = _e4m3_digit(target)
                byte1, _ = _e4m3_digit(target - value0)
                byte = cutlass.select_(second, byte1, byte0)
                bytes_.append(cutlass.select_(digits, byte, Int32(0)))
            _store_words(dst, _words(bytes_))
