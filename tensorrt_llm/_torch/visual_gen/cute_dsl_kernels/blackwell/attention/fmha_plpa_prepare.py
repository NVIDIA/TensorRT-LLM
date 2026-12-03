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

"""Operands of the paired PLPA attention kernel with FP8 P and V and unit scores, from BF16 q, k, v.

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
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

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
# PlpaPrepareWeightedLargest: keys and channels per thread.
LARGEST_ROWS = 16
LARGEST_CHANNELS = 8
# Balanced operands (see fmha_plpa.py): rows sampled per head for the pair statistics, the ridge
# added to their covariances, the order of the rotated channels in a packed row and the scale
# factors the query blocks choose from.
BALANCE_TOKENS = 64
BALANCE_RIDGE = 0.04
BALANCE_ORDER = tuple((c % 16) * 8 + c // 16 for c in range(HEAD_DIM))
QUERY_SCALE_FITS = (0.9375, 1.0625)
# The slot of a (KV head, 128-key tile) that the third version of the attention kernel loads
# (fmha_plpa_v3.PACKED_KV_SLOT): the key codes, the key scales, then PACKED_V_ROWS value rows of
# ROWS_PER_CTA bytes. Offsets and size in bytes.
PACKED_K_SCALES = 16384
PACKED_V_OFFSET = PACKED_K_SCALES + 2048
PACKED_V_ROWS = 136
PACKED_KV_SLOT = PACKED_V_OFFSET + PACKED_V_ROWS * ROWS_PER_CTA
# Per (KV head, tile), words of (largest scale byte << 16) | sum of the scale bytes, one per
# warp of the key packing: the key bound of the tile is reduced from them.
KEY_PARTIALS = 16


@dsl_user_op
def _sync_warps(barrier, *, loc=None, ip=None):
    """Arrive at a named barrier and wait for its threads, from code the threads of a warp may
    reach on different paths (the barrier instruction without the aligned requirement)."""
    nvvm.barrier_cta_sync(
        Int32(barrier.barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(barrier.num_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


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


def _max_abs_three(a: Float32, b: Float32, c: Float32) -> Float32:
    """Largest magnitude of three FP32 values in one instruction."""
    return cute.arch.inline_ptx(
        "max.abs.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Float32],
        read_only_args=[a, b, c],
    )


def _max_abs(values) -> Float32:
    """Largest magnitude of a list of FP32 values (a NaN loses against a number), three per
    instruction."""
    if len(values) == 1:
        return _abs(values[0])
    leaves = list(values)
    while len(leaves) > 2:
        grouped = len(leaves) // 3 * 3
        leaves = [
            _max_abs_three(leaves[i], leaves[i + 1], leaves[i + 2]) for i in range(0, grouped, 3)
        ] + leaves[grouped:]
    return leaves[0] if len(leaves) == 1 else _max_abs_three(leaves[0], leaves[1], leaves[1])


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


class PlpaPrepareSums:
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
            value = Float32(x[(Int64(row) * num_heads + head) * HEAD_DIM + channel])
            if cutlass.const_expr(self.largest):
                total = cute.arch.fmax(total, _abs(value))
            else:
                total = total + value
        slots[(head * chunks + chunk) * HEAD_DIM + channel] = total
        if chunk == 0 and channel == 0:
            row_max[head] = Float32(0.0)


class PlpaPrepareMeans(_HeadStatistics):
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


class PlpaPrepareRowMax(_HeadStatistics):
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
        values = _load_row(x.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM)
        rotated = _hadamard([values[c] - s_mean[c] for c in range(HEAD_DIM)])
        largest = cute.arch.warp_redux_sync(_max_abs(rotated), "fmax")
        if lane % 32 == 0:
            cute.arch.atomic_fmax(row_max.iterator + head, largest)


class PlpaPrepareQueries(_HeadStatistics):
    """Packs the query rows: codes, scales, score multiplier and bias seed per row."""

    def __init__(self, group: int, seed: bool = True, balanced: bool = False):
        """seed: write the seed rows of the bias product. balanced: balanced operands (pair
        transform, channel order, fitted scales)."""
        self.group = group
        self.seed = seed
        self.balanced = balanced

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
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """q: BF16 (S, H, 128); q4: codes as 32-bit words (S, H, 32); q_sf: scale bytes as
        words (H, padded S * 4); q_mult: FP32 (S, H); q_seed: BF16 pairs as words (S, H, 8);
        q_mean: FP32 (H, 128); q_max and k_max: the largest row magnitudes of the query heads
        and of the KV heads; basis: the pair transforms (H_k, 4, 128) of balanced operands
        (read only then)."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(
            q, q4, q_sf, q_mult, q_seed, q_mean, q_max, k_max, basis, num_rows, num_heads
        ).launch(grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream)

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
        basis: cute.Tensor,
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
        kv_head = head // self.group
        pair_rows = None
        if cutlass.const_expr(self.balanced):
            pair_rows = _pair_rows(smem, basis, kv_head, 0)
        cute.arch.sync_threads()
        # The key factor of the head's KV head: the largest magnitude of its rotated key rows
        # rounded up to a power of two.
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
        src = q.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM
        values = _load_row(src)
        if cutlass.const_expr(self.balanced):
            values = _pair_transformed(values, pair_rows)
        centered = [values[c] - s_mean[c] for c in range(HEAD_DIM)]
        rotated = _hadamard(centered)
        if cutlass.const_expr(self.balanced):
            rotated = _balanced_order(rotated)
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
            if cutlass.const_expr(self.balanced):
                c0, c1, sf0, sf1, totals = _fit_left_block(_times(block, to_operand))
            else:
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


# Threads that pack one query row of balanced operands. Thread t of a row holds the channels c
# with (c >> 1) % 4 == t: the pair transform (c, c ^ 1) stays within the thread, two of the
# seven Hadamard stages cross threads, and after the balanced reordering the thread holds the
# two whole blocks 2t and 2t + 1.
ROW_THREADS = 4
ROW_VALUES = HEAD_DIM // ROW_THREADS


def _row_channel(part: int, slot: int):
    """Channel of value `slot` of the row part `part` (a thread's index within its row)."""
    return (slot >> 1) * 8 + part * 2 + (slot & 1)


def _load_row_part(pointer, part: Int32):
    """The ROW_VALUES BF16 values of a row part at a global-memory row address, as FP32."""
    r_in = cute.make_rmem_tensor(ROW_VALUES, cutlass.BFloat16)
    for m in range(ROW_VALUES // 2):
        at = cute.make_ptr(
            cutlass.BFloat16,
            (pointer + m * 8 + part * 2).toint(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        cute.make_tensor(r_in.iterator + 2 * m, cute.make_layout(2)).store(
            cute.make_tensor(at, cute.make_layout(2)).load()
        )
    return [Float32(r_in[i]) for i in range(ROW_VALUES)]


def _hadamard_row_part(values, part: Int32):
    """The row part's values of the orthonormal Walsh-Hadamard transform of the row, with the
    stages in the order of `_hadamard` (channel bit 0 first) and the same rounding."""
    # Channel bit 0: neighbouring slots.
    pairs = [(a + b, a - b) for a, b in _pairs(values)]
    values = _flat(pairs)
    # Channel bits 1 and 2: the parts part ^ 1 and part ^ 2 hold the partners. x + other in the
    # lower part and other - x in the upper one, as one fused multiply-add of x and a sign.
    for bit in range(2):
        lower = (part & (1 << bit)) == 0
        sign = cutlass.select_(lower, Float32(1.0), Float32(-1.0))
        values = _flat(
            [
                cute.arch.fma_packed_f32x2(
                    pair,
                    (sign, sign),
                    tuple(cute.arch.shuffle_sync_bfly(x, offset=1 << bit) for x in pair),
                )
                for pair in _pairs(values)
            ]
        )
    # Channel bits 3 to 6: slot bits 1 to 4.
    pairs = _pairs(values)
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


def _row_max(x: Float32) -> Float32:
    """Largest of x over the threads of a row."""
    for bit in range(ROW_THREADS.bit_length() - 1):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=1 << bit))
    return x


class PlpaPrepareBalancedQueries(_HeadStatistics):
    """Packs the query rows of balanced operands: codes, scales and score multiplier per row,
    ROW_THREADS threads per row. Writes what `PlpaPrepareQueries(group, seed=False,
    balanced=True)` writes, bit for bit."""

    rows_per_cta = ROWS_PER_CTA // ROW_THREADS

    def __init__(self, group: int):
        self.group = group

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
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        """The arguments of `PlpaPrepareQueries`; q_seed is not read."""
        num_rows, num_heads = problem_size
        # Every row of the last 128-row tile gets its scales (zero past the last row).
        blocks = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA * ROW_THREADS
        self.kernel(q, q4, q_sf, q_mult, q_mean, q_max, k_max, basis, num_rows, num_heads).launch(
            grid=[blocks, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        q4: cute.Tensor,
        q_sf: cute.Tensor,
        q_mult: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        basis: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        block, head, _ = cute.arch.block_idx()
        part = lane % ROW_THREADS
        row = block * self.rows_per_cta + lane // ROW_THREADS
        valid = row < num_rows
        smem = utils.SmemAllocator()
        s_mean = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_mean[lane] = q_mean[head * HEAD_DIM + lane]
        kv_head = head // self.group
        first, second = _pair_rows(smem, basis, kv_head, 0)
        cute.arch.sync_threads()
        key_factor = _float(
            (127 + _pow2_ceil_exponent(cute.arch.fmax(k_max[kv_head], Float32(1e-30)))) << 23
        )
        keys_take = self.keys_take(q_max, key_factor, kv_head, self.group)

        # A row past the last one packs the last row and stores only zero scales.
        source_row = cutlass.select_(valid, row, num_rows - 1)
        values = _load_row_part(
            q.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM, part
        )
        # The pair transform and the centering, channel c = _row_channel(part, i).
        centered = []
        for i in cutlass.range_constexpr(ROW_VALUES):
            c = _row_channel(part, i)
            centered.append(values[i] * first[c] + values[i ^ 1] * second[c] - s_mean[c])
        rotated = _hadamard_row_part(centered, part)
        factor = cute.arch.fmax(_row_max(_max_abs(rotated)), Float32(1e-30))
        steps = Float32(self.steps_unit) * factor * key_factor
        exponent = ((_bits(steps) >> 23) & 0xFF) - 127
        out = ROW_MULT_BITS - exponent
        out = cutlass.select_(out < 0, Int32(0), out)
        out = cutlass.select_(out > 60, Int32(60), out)
        fold = _float((127 + keys_take - out) << 23)
        steps = steps * _float((127 + out) << 23)
        to_operand = fold / factor
        # After the balanced reordering block 2 * part + k holds slots k, k + 2, ..., k + 30.
        codes0, codes1, scales0, scales1, norms_in, norms_out = [], [], [], [], [], []
        for k in cutlass.range_constexpr(2):
            block_values = [rotated[2 * j + k] for j in range(SF_VEC)]
            norms_in.append(_sum_squares(block_values))
            c0, c1, sf0, sf1, totals = _fit_left_block(_times(block_values, to_operand))
            norms_out.append(_sum_squares(totals))
            codes0 += c0
            codes1 += c1
            scales0.append(sf0[0])
            scales1.append(sf1[0])
        # The row's squared lengths, added block by block in block order.
        base_lane = lane % 32 - part
        norm_in = Float32(0.0)
        norm_out = Float32(0.0)
        for blk in cutlass.range_constexpr(HEAD_DIM // SF_VEC):
            source = base_lane + blk // 2
            norm_in = norm_in + cute.arch.shuffle_sync(norms_in[blk % 2], source)
            norm_out = norm_out + cute.arch.shuffle_sync(norms_out[blk % 2], source)
        from_operand = factor / fold
        gain = _sqrt(
            norm_in / cute.arch.fmax(norm_out * from_operand * from_operand, Float32(1e-30))
        )
        mult = cute.arch.fmax(_round_even(steps * gain), Float32(1.0))

        if valid:
            dst = q4.iterator + (Int64(row) * num_heads + head) * (HEAD_DIM // 4)
            _store_words(dst + part * 4, codes0)
            _store_words(dst + HEAD_DIM // 8 + part * 4, codes1)
            if part == 0:
                q_mult[Int64(row) * num_heads + head] = mult
        # Scale word w of a row holds the bytes of blocks 4 * (w % 2) .. + 3 of the first
        # (w < 2) or second NVFP4 block of each pair; the even part of each two writes a word
        # of the first, the odd part one of the second.
        mine0 = scales0[0] | (scales0[1] << 8)
        mine1 = scales1[0] | (scales1[1] << 8)
        other0 = cute.arch.shuffle_sync_bfly(mine0, offset=1)
        other1 = cute.arch.shuffle_sync_bfly(mine1, offset=1)
        odd = (part & 1) == 1
        word = cutlass.select_(odd, other1 | (mine1 << 16), mine0 | (other0 << 16))
        atom = cutlass.select_(odd, 2 + part // 2, part // 2)
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        in_tile = row % ROWS_PER_CTA
        sf_word = (
            Int64(head) * tiles * (ROWS_PER_CTA * 4)
            + (row // ROWS_PER_CTA) * (ROWS_PER_CTA * 4)
            + (in_tile % 32) * 4
            + in_tile // 32
        )
        q_sf[sf_word + atom * ROWS_PER_CTA] = cutlass.select_(valid, word, Int32(0))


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


def _pair_rows(smem, basis, kv_head, side: int):
    """Shared-memory copies of the two rows of a KV head's pair transform (side 0 for the
    queries, 1 for the keys), one element per thread of a CTA of at least 128 threads (the
    threads past 128 store the same values again). Callers synchronize the CTA before reading
    them."""
    lane, _, _ = cute.arch.thread_idx()
    channel = lane % HEAD_DIM
    first = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
    second = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
    base = (kv_head * 4 + 2 * side) * HEAD_DIM
    first[channel] = basis[base + channel]
    second[channel] = basis[base + HEAD_DIM + channel]
    return first, second


def _pair_transformed(values, rows):
    """values[c] * first[c] + values[c ^ 1] * second[c] with rows = (first, second)."""
    first, second = rows
    return [values[c] * first[c] + values[c ^ 1] * second[c] for c in range(HEAD_DIM)]


def _balanced_order(values):
    return [values[c] for c in BALANCE_ORDER]


def _fit_left_block(values):
    """The two NVFP4 blocks of 16 values of a left operand, each with the best scale of
    QUERY_SCALE_FITS; returned like `_pack_block`."""
    words0, byte0, scale0, firsts = _fit_block(
        _times(values, Float32(PAIR_FIRST_SHARE)), QUERY_SCALE_FITS
    )
    words1, byte1, scale1, seconds = _fit_block(
        _plus_times(values, firsts, Float32(-1.0)), QUERY_SCALE_FITS
    )
    totals = [x + y for x, y in zip(firsts, seconds)]
    return words0, words1, (byte0, scale0), (byte1, scale1), totals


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


class PlpaPrepareKeys(_HeadStatistics):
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
        values = _load_row(k.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM)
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


class PlpaPrepareValues(_HeadStatistics):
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
            values = _load_row(v.iterator + (Int64(row) * num_heads + head) * HEAD_DIM)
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


class PlpaPreparePairMoments:
    """Second moments of each pair of adjacent channels over up to BALANCE_TOKENS equally
    spaced rows, for each query head of a KV head's group and for the KV head's keys. One CTA
    per (KV head, member) with a thread per sampled row, which then takes one channel pair.
    The last CTA of a KV head to finish computes its pair transforms (`_pair_basis`)."""

    # Sampled rows sit HEAD_DIM + 1 words apart in shared memory (no bank shared by the rows'
    # stores or by the pairs' loads within a warp).
    pitch = HEAD_DIM + 1

    def __init__(self, group: int):
        self.group = group

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        moments: cute.Tensor,
        basis: cute.Tensor,
        counters: cute.Tensor,
        problem_size: tuple[Int32, Int32, Int32, Int32],
        stream: cuda.CUstream,
    ):
        """q, k: BF16 (S, H, 128); moments: FP32 (H_k, group + 1, 3, 64): per member (the query
        heads of the group, then the keys) aa, ab, bb of each channel pair; basis as in
        `_pair_basis`; counters: Int32 (H_k), zero."""
        q_rows, q_heads, k_rows, k_heads = problem_size
        self.kernel(q, k, moments, basis, counters, q_rows, q_heads, k_rows, k_heads).launch(
            grid=[k_heads, self.group + 1, 1], block=[BALANCE_TOKENS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        moments: cute.Tensor,
        basis: cute.Tensor,
        counters: cute.Tensor,
        q_rows: Int32,
        q_heads: Int32,
        k_rows: Int32,
        k_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        kv_head, member, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        s_rows = smem.allocate_tensor(
            Float32, cute.make_layout(self.pitch * BALANCE_TOKENS), byte_alignment=16
        )
        s_flag = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
        is_key = member == self.group
        rows = cutlass.select_(is_key, k_rows, q_rows)
        heads = cutlass.select_(is_key, k_heads, q_heads)
        head = cutlass.select_(is_key, kv_head, kv_head * self.group + member)
        n = Int32(cutlass.select_(rows < BALANCE_TOKENS, rows, Int32(BALANCE_TOKENS)))
        row = cutlass.select_(lane < n, lane * rows // n, Int32(0))
        source = (k.iterator + (Int64(row) * heads + head) * HEAD_DIM).toint()
        source = cutlass.select_(
            is_key, source, (q.iterator + (Int64(row) * heads + head) * HEAD_DIM).toint()
        )
        values = _load_row(
            cute.make_ptr(cutlass.BFloat16, source, cute.AddressSpace.gmem, assumed_align=16)
        )
        for c in cutlass.range_constexpr(HEAD_DIM):
            s_rows[lane * self.pitch + c] = values[c]
        cute.arch.sync_threads()
        inv = Float32(1.0) / Float32(n)
        weights = [
            cutlass.select_(Int32(r) < n, Float32(1.0), Float32(0.0)) for r in range(BALANCE_TOKENS)
        ]
        firsts = [s_rows[r * self.pitch + 2 * lane] for r in range(BALANCE_TOKENS)]
        seconds = [s_rows[r * self.pitch + 2 * lane + 1] for r in range(BALANCE_TOKENS)]
        mean_a = _sum_tree([w * x for w, x in zip(weights, firsts)]) * inv
        mean_b = _sum_tree([w * x for w, x in zip(weights, seconds)]) * inv
        centered_a = [w * (x - mean_a) for w, x in zip(weights, firsts)]
        centered_b = [w * (x - mean_b) for w, x in zip(weights, seconds)]
        out = (kv_head * (self.group + 1) + member) * (3 * BALANCE_TOKENS) + lane
        moments[out] = _sum_tree([x * x for x in centered_a]) * inv
        moments[out + BALANCE_TOKENS] = (
            _sum_tree([x * y for x, y in zip(centered_a, centered_b)]) * inv
        )
        moments[out + 2 * BALANCE_TOKENS] = _sum_tree([y * y for y in centered_b]) * inv
        if _last_arrival(lane, counters, kv_head, Int32(self.group + 1), s_flag):
            _pair_basis(self.group, lane, kv_head, moments, basis)


@cute.jit
def _pair_basis(
    group: cutlass.Constexpr, pair: Int32, kv_head: Int32, moments: cute.Tensor, basis: cute.Tensor
):
    """Pair `pair` of the pair transforms of balanced operands of KV head `kv_head`
    (fmha_plpa.plpa_pair_basis) from the moments of `PlpaPreparePairMoments`: a symmetric 2 x 2
    transform for the queries, from the query moments averaged over the group of `group`
    query heads, and its inverse for the keys. basis: FP32 (H_k, 4, 128): the query
    transform's two rows, then the key transform's."""
    pairs = HEAD_DIM // 2
    first = kv_head * (group + 1) * (3 * pairs) + pair
    qa = Float32(0.0)
    qb = Float32(0.0)
    qc = Float32(0.0)
    share = Float32(1.0 / group)
    for g in cutlass.range_constexpr(group):
        qa = qa + moments[first + g * 3 * pairs] * share
        qb = qb + moments[first + g * 3 * pairs + pairs] * share
        qc = qc + moments[first + g * 3 * pairs + 2 * pairs] * share
    key = first + group * 3 * pairs
    ka = moments[key]
    kb = moments[key + pairs]
    kc = moments[key + 2 * pairs]
    extra = Float32(BALANCE_RIDGE) * cute.arch.fmax((qa + qc) * Float32(0.5), Float32(1e-8))
    qa = qa + extra
    qc = qc + extra
    extra = Float32(BALANCE_RIDGE) * cute.arch.fmax((ka + kc) * Float32(0.5), Float32(1e-8))
    ka = ka + extra
    kc = kc + extra
    dq = cute.arch.fmax(qa * qc - qb * qb, Float32(1e-30))
    dk = cute.arch.fmax(ka * kc - kb * kb, Float32(1e-30))
    geo = _sqrt(dk / dq)
    norm = _sqrt(
        cute.arch.fmax(
            qa * ka + Float32(2.0) * qb * kb + qc * kc + Float32(2.0) * _sqrt(dk * dq),
            Float32(1e-30),
        )
    )
    aa = (ka + geo * qc) / norm
    ac = (kc + geo * qa) / norm
    ab = (kb - geo * qb) / norm
    root = _sqrt(geo)
    sn = _sqrt(aa + ac + Float32(2.0) * root)
    d0 = (aa + root) / sn
    d2 = (ac + root) / sn
    d1 = ab / sn
    base = kv_head * (4 * HEAD_DIM) + 2 * pair
    basis[base] = d0
    basis[base + 1] = d2
    basis[base + HEAD_DIM] = d1
    basis[base + HEAD_DIM + 1] = d1
    basis[base + 2 * HEAD_DIM] = d2 / root
    basis[base + 2 * HEAD_DIM + 1] = d0 / root
    basis[base + 3 * HEAD_DIM] = Float32(0.0) - d1 / root
    basis[base + 3 * HEAD_DIM + 1] = Float32(0.0) - d1 / root


@cute.jit
def _last_arrival(tid: Int32, counters: cute.Tensor, index: Int32, arrivals: Int32, s_flag):
    """Whether this CTA is the last of `arrivals` CTAs to reach this point (counters[index]
    counts them; the last one returns it to zero). Every thread's earlier global writes are
    visible to the last CTA once it returns True."""
    # The barrier orders every thread's writes before thread 0's release (as CUTLASS's
    # semaphores do).
    cute.arch.sync_threads()
    if tid == 0:
        before = cute.arch.atomic_add(
            (counters.iterator + index).llvm_ptr, Int32(1), sem="acq_rel", scope="gpu"
        )
        last = before == arrivals - 1
        if last:
            counters[index] = Int32(0)
        s_flag[0] = cutlass.select_(last, Int32(1), Int32(0))
    cute.arch.sync_threads()
    return s_flag[0] != 0


def _hadamard_warp(values, lane: Int32):
    """The lane's 4 values (channels 4 lane .. 4 lane + 3) of the orthonormal Walsh-Hadamard
    transform of a row held by a warp, with the operations of `_hadamard` in its order."""
    # Channel bit 0, then bit 1: within the lane.
    a0, a1 = values[0] + values[1], values[0] - values[1]
    a2, a3 = values[2] + values[3], values[2] - values[3]
    minus = (Float32(-1.0), Float32(-1.0))
    low = cute.arch.add_packed_f32x2((a0, a1), (a2, a3))
    high = cute.arch.fma_packed_f32x2((a2, a3), minus, (a0, a1))
    values = [low[0], low[1], high[0], high[1]]
    # Channel bits 2 to 6: lane bits 0 to 4.
    for bit in range(5):
        lower = (lane & (1 << bit)) == 0
        out = []
        for x in values:
            other = cute.arch.shuffle_sync_bfly(x, offset=1 << bit)
            out.append(cutlass.select_(lower, x + other, other - x))
        values = out
    return _times(values, Float32(1.0 / math.sqrt(HEAD_DIM)))


class PlpaPrepareRotatedStatistics:
    """Per head, tile of ROWS_PER_CTA rows and rotated channel: the sum, the smallest and the
    largest value of the rotated rows of a BF16 tensor (S, H, 128). One thread per row, which
    then reduces one channel over the tile's rows."""

    # A row's values sit ROWS_PER_CTA + 1 words apart from the next row's, so that neither the
    # rows' stores nor the channels' loads share a bank within a warp.
    pitch = ROWS_PER_CTA + 1

    def __init__(self, group: int = 1, balanced: bool = False):
        """With `balanced` the rows go through the pair transform of their KV head (head //
        group) first; the statistics stay in the natural order of the rotated channels."""
        self.group = group
        self.balanced = balanced

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        stats: cute.Tensor,
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        row_step: Int32,
        stream: cuda.CUstream,
    ):
        """stats: FP32 (H, tiles, 3, 128): sum, smallest, largest of rows 0, row_step,
        2 row_step, ... (problem_size counts those rows); basis: the pair transforms
        (H_k, 4, 128) of balanced operands."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(x, stats, basis, num_rows, num_heads, row_step).launch(
            grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        stats: cute.Tensor,
        basis: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        row_step: Int32,
    ):
        self.reduce(utils.SmemAllocator(), x, stats, basis, num_rows, num_heads, row_step)

    def reduce(
        self,
        smem,
        x,
        stats,
        basis,
        num_rows: Int32,
        num_heads: Int32,
        row_step: Int32,
        s_vector=None,
        side: int = 0,
    ):
        """Writes the statistics of this CTA's tile; returns the product of the thread's
        rotated row with the 128 values of `s_vector` in shared memory, if given. `side`
        selects the query (0) or key (1) transform of balanced operands."""
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        s_rows = smem.allocate_tensor(
            Float32, cute.make_layout(self.pitch * ROWS_PER_CTA), byte_alignment=16
        )
        pair_rows = None
        if cutlass.const_expr(self.balanced):
            pair_rows = _pair_rows(smem, basis, head // self.group, side)
            cute.arch.sync_threads()
        row = tile * ROWS_PER_CTA + lane
        source_row = cutlass.select_(row < num_rows, row, num_rows - 1) * row_step
        values = _load_row(x.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM)
        if cutlass.const_expr(self.balanced):
            values = _pair_transformed(values, pair_rows)
        rotated = _hadamard(values)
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


# Rotated statistics on the tensor cores. The rotation of balanced operands (the pair transform
# of a KV head, then the normalized Hadamard transform) is a 128 x 128 matrix M, the sum of
# `splits` BF16 matrices each rounding what the previous ones leave, held in tensor memory. A
# tile of MMA_ROWS rows X gives M X^T in tensor memory: a TMEM lane (an epilogue thread) per
# rotated channel and a column per row, so that a thread keeps the sum and the extremes of its
# channel.
MMA_ROWS = 128
STATS = 3 * HEAD_DIM


def _packed_sum(values) -> Float32:
    """Sum of an even number of values, as pairs."""
    pairs = [(values[i], values[i + 1]) for i in range(0, len(values), 2)]
    while len(pairs) > 1:
        pairs = [
            cute.arch.add_packed_f32x2(pairs[i], pairs[i + 1]) if i + 1 < len(pairs) else pairs[i]
            for i in range(0, len(pairs), 2)
        ]
    return pairs[0][0] + pairs[0][1]


def _reduce3(values, combine) -> Float32:
    """Reduction of values with an associative `combine` (min or max), three at a time."""
    while len(values) > 1:
        values = [
            combine(combine(values[i], values[i + 1]), values[i + 2])
            if i + 2 < len(values)
            else (combine(values[i], values[i + 1]) if i + 1 < len(values) else values[i])
            for i in range(0, len(values), 3)
        ]
    return values[0]


def _bf16x2(high: Float32, low: Float32) -> Int32:
    """The BF16 roundings (to nearest even) of two FP32 values in one word, `low` in the low
    half."""
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[high, low],
    )


def _split_words(v0: Float32, v1: Float32, splits: int):
    """Per split, the word of BF16 values (v0 low, v1 high) whose sums over the splits
    approximate v0 and v1, each split rounding what the previous ones leave."""
    words = []
    for _ in range(splits):
        word = _bf16x2(v1, v0)
        words.append(word)
        v0 = v0 - _float(word << 16)
        v1 = v1 - _float(word & Int32(-65536))
    return words


class _RotatedStatisticsMMA:
    """Rotated statistics of the rows of the heads of a BF16 tensor (S, H, 128) on the tensor
    cores: a grid of (CTAs per head, heads); CTA c of a head takes the tiles of MMA_ROWS rows c,
    c + CTAs, ... and writes their statistics; the last CTA of a head to finish combines them.
    Warps 0-7 keep the statistics (a thread per rotated channel and half of a tile's rows), warp
    8 issues the products, warp 9 loads the tiles; for the keys, warps 10-13 take the product of
    each row of a tile with the center (a thread per row) from shared memory."""

    epilogue_threads = 256
    mma_warp = 8
    load_warp = 9
    product_warp = 10
    product_warps = 4
    acc_stages = 2

    # Tensor memory columns of M (64 per split), behind the two accumulator stages.
    m_offset = 384

    def __init__(self, keys: bool, splits: int, stages: int):
        if splits > 2:
            raise ValueError("At most two splits of the rotation fit in tensor memory")
        self.keys = keys
        self.splits = splits
        self.stages = stages

    @property
    def warps(self):
        return self.product_warp + (self.product_warps if self.keys else 0)

    @property
    def threads(self):
        return 32 * self.warps

    def setup(self):
        bf16 = cutlass.BFloat16
        major = OperandMajorMode.K
        group = tcgen05.CtaGroup.ONE
        self.rot_tiler = (HEAD_DIM, MMA_ROWS, HEAD_DIM)
        self.rot_mma = sm100_utils.make_trivial_tiled_mma(
            bf16,
            major,
            major,
            Float32,
            group,
            self.rot_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        self.m_layout = sm100_utils.make_smem_layout_a(self.rot_mma, self.rot_tiler, bf16, 1)
        self.x_layout = sm100_utils.make_smem_layout_b(
            self.rot_mma, self.rot_tiler, bf16, self.stages
        )
        self.tile_bytes = MMA_ROWS * HEAD_DIM * 2

    def make_tma(self, x: cute.Tensor, num_rows: Int32, num_heads: Int32, row_step: Int32):
        """TMA of the tiles of rows 0, row_step, 2 row_step, ... of x (S, H, 128), per head."""
        view = cute.make_tensor(
            x.iterator,
            cute.make_layout(
                (num_rows, HEAD_DIM, num_heads),
                stride=(row_step * num_heads * HEAD_DIM, 1, HEAD_DIM),
            ),
        )
        return cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            view,
            cute.slice_(self.x_layout, (None, None, None, 0)),
            self.rot_tiler,
            self.rot_mma,
        )

    @cute.jit
    def build_operands(
        self,
        tid: Int32,
        basis: cute.Tensor,
        kv_head: Int32,
        side: cutlass.Constexpr,
        s_coef: cute.Tensor,
        s_center: cute.Tensor,
        s_even: cute.Tensor,
        s_u: cute.Tensor,
        m_view: cute.Tensor,
        barrier: pipeline.NamedBarrier,
    ):
        """The splits of M in tensor memory (m_view) and, for the keys, u = M^T s_center in
        s_u, by the threads of `barrier` (at least 256). For the keys, s_center must be complete
        before the call."""
        # M[r][c] = H[r][c0] (P[c0][c] + (-1)^r P[c1][c]) / sqrt(128), c0 and c1 = c0 + 1 the
        # pair of c, P the pair transform: P[c'][c'] = first[c'], P[c'][c' ^ 1] = second[c'].
        warp = tid // 32
        lane = tid % 32
        first = (kv_head * 4 + 2 * side) * HEAD_DIM
        if tid < HEAD_DIM:
            c = tid
            c0 = c - c % 2
            even = c % 2 == 0
            same = cutlass.select_(even, basis[first + c0], basis[first + HEAD_DIM + c0])
            other = cutlass.select_(even, basis[first + HEAD_DIM + c0 + 1], basis[first + c0 + 1])
            scale = Float32(1.0 / math.sqrt(HEAD_DIM))
            s_coef[c] = (same + other) * scale
            s_coef[HEAD_DIM + c] = (same - other) * scale
        if cutlass.const_expr(self.keys):
            # u[c] = s_coef[c] E[c0] + s_coef[128 + c] O[c0], E and O the Hadamard transforms
            # (unnormalized) of the center's even and odd entries.
            if warp < 2:
                values = [
                    cutlass.select_(
                        (4 * lane + j) % 2 == warp, s_center[4 * lane + j], Float32(0.0)
                    )
                    for j in range(4)
                ]
                rotated = _hadamard_warp(values, lane)
                for j in cutlass.range_constexpr(4):
                    s_even[warp * HEAD_DIM + 4 * lane + j] = rotated[j] * Float32(
                        math.sqrt(HEAD_DIM)
                    )
        barrier.arrive_and_wait()
        if tid < 2 * HEAD_DIM:
            # Thread r + 128 h: row r, columns 64 h .. 64 h + 63 of every split into TMEM lane r,
            # as BF16 pairs (32 columns per half and split).
            r = tid % HEAD_DIM
            h = tid // HEAD_DIM
            quarters = cute.flat_divide(m_view, (HEAD_DIM, HEAD_DIM // 4))
            st_atom = cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(HEAD_DIM // 4)), Float32
            )
            st_copy = tcgen05.make_tmem_copy(st_atom, quarters[(None, None, 0, 0)])
            st_thr = st_copy.get_slice(r)
            dst = st_thr.partition_D(quarters)
            words = st_thr.partition_S(
                cute.flat_divide(
                    cute.make_identity_tensor((HEAD_DIM, HEAD_DIM)), (HEAD_DIM, HEAD_DIM // 4)
                )
            )
            coef = s_coef.iterator + (r % 2) * HEAD_DIM + 64 * h
            base = cute.arch.popc(r & (64 * h))
            frags = [
                cute.make_rmem_tensor(words[(None, None, None, 0, 0)].shape, Float32)
                for _ in range(self.splits)
            ]
            for w in cutlass.range_constexpr(32):
                # Columns 2 w and 2 w + 1 share their pair, hence their sign.
                flip = ((cute.arch.popc(r & (2 * w)) + base) & 1) == 1
                sign = cutlass.select_(flip, Float32(-1.0), Float32(1.0))
                parts = _split_words(sign * coef[2 * w], sign * coef[2 * w + 1], self.splits)
                for sp in cutlass.range_constexpr(self.splits):
                    frags[sp][w] = _float(parts[sp])
            for sp in cutlass.range_constexpr(self.splits):
                cute.copy(st_copy, frags[sp], dst[(None, None, None, 0, 2 * sp + h)])
            cute.arch.fence_view_async_tmem_store()
        if tid < HEAD_DIM:
            if cutlass.const_expr(self.keys):
                c = tid
                c0 = c - c % 2
                s_u[c] = s_coef[c] * s_even[c0] + s_coef[HEAD_DIM + c] * s_even[HEAD_DIM + c0]
        cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")
        barrier.arrive_and_wait()
        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")

    @cute.jit
    def combine(self, partials: cute.Tensor, first: Int32, count: Int32, index: Int32):
        """Statistic `index` (of 3 x 128) over partials[first .. first + count)."""
        total = partials[first * STATS + index]
        if index < HEAD_DIM:
            for c in cutlass.range(1, count, unroll=32):
                total = total + partials[(first + c) * STATS + index]
        elif index < 2 * HEAD_DIM:
            for c in cutlass.range(1, count, unroll=32):
                total = cute.arch.fmin(total, partials[(first + c) * STATS + index])
        else:
            for c in cutlass.range(1, count, unroll=32):
                total = cute.arch.fmax(total, partials[(first + c) * STATS + index])
        return total

    @cute.kernel
    def kernel(
        self,
        rot_mma: cute.TiledMma,
        m_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
        tma_atom: cute.CopyAtom,
        tma_x: cute.Tensor,
        basis: cute.Tensor,
        partials: cute.Tensor,
        ends: cute.Tensor,
        counters: cute.Tensor,
        q_stats: cute.Tensor,
        q_center: cute.Tensor,
        k_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        kv_bound: cute.Tensor,
        num_rows: Int32,
        query_rows: Int32,
        scale: Float32,
        bound_offset: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, head, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid % 32
        tiles = (num_rows + MMA_ROWS - 1) // MMA_ROWS
        kv_head = head if self.keys else head // self.group
        slot = head * ctas + cta

        @cute.struct
        class Storage:
            x_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_holding: Int32
            flag: Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sX = smem.allocate_tensor(
            cutlass.BFloat16, x_layout.outer, byte_alignment=1024, swizzle=x_layout.inner
        )
        s_coef = smem.allocate_tensor(Float32, cute.make_layout(2 * HEAD_DIM), byte_alignment=16)
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_query = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_keys = smem.allocate_tensor(Float32, cute.make_layout(STATS), byte_alignment=16)
        s_ends = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
        s_even = smem.allocate_tensor(Float32, cute.make_layout(2 * HEAD_DIM), byte_alignment=16)
        s_u = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_flag = cute.make_tensor(storage.flag.ptr, cute.make_layout(1))

        if warp == self.load_warp:
            cpasync.prefetch_descriptor(tma_atom)
        # A tile's slot is free once the products and, for the keys, every product warp are done.
        x_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 1 + (self.product_warps if self.keys else 0)
            ),
            tx_count=self.tile_bytes,
            barrier_storage=storage.x_mbar.data_ptr(),
            defer_sync=True,
        )
        x_producer, x_consumer = x_pipe.make_participants()
        x_reader = x_pipe.make_consumer()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.epilogue_threads),
            barrier_storage=storage.acc_mbar.data_ptr(),
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=1, num_threads=self.epilogue_threads + 32
            ),
            allocator_warp_id=0,
            arch="sm_100",
        )
        pipeline_init_arrive(is_relaxed=True)
        pipeline_init_wait()
        build_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.epilogue_threads + 32)
        # For the keys, the product warps wait at it for u.
        u_barrier = pipeline.NamedBarrier(
            barrier_id=4, num_threads=self.epilogue_threads + 32 + 32 * self.product_warps
        )
        rot_thr = rot_mma.get_slice(0)
        acc_shape = rot_mma.partition_shape_C(self.rot_tiler[:2])
        rot_acc_fake = rot_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        tmem.allocate(cute.arch.get_max_tmem_alloc_cols("sm_100"))
        if warp <= self.mma_warp:
            tmem.wait_for_alloc()
        # The keys' center: `share` of the mean query of the group, rotated.
        group_sum = Float32(0.0)
        if cutlass.const_expr(self.keys):
            if tid < HEAD_DIM:
                for g in cutlass.range_constexpr(self.group):
                    group_sum = group_sum + q_stats[(kv_head * self.group + g) * STATS + tid]
                s_center[tid] = group_sum * (Float32(self.share / self.group) / Float32(query_rows))
        if warp <= self.mma_warp:
            if cutlass.const_expr(self.keys):
                build_barrier.arrive_and_wait()
            m_view = cute.make_tensor(
                tmem.retrieve_ptr(Float32) + self.m_offset, rot_acc_fake.layout
            )[((None, None), 0, 0, 0)]
            self.build_operands(
                tid,
                basis,
                kv_head,
                1 if self.keys else 0,
                s_coef,
                s_center,
                s_even,
                s_u,
                m_view,
                build_barrier,
            )
            if cutlass.const_expr(self.keys):
                u_barrier.arrive_and_wait()

        if warp == self.load_warp:
            gX = cute.local_tile(
                tma_x, cute.slice_(self.rot_tiler, (0, None, None)), (None, None, None)
            )
            tXsX, tXgX = cpasync.tma_partition(
                tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sX, 0, 3),
                cute.group_modes(rot_thr.partition_B(gX), 0, 3),
            )
            for t in cutlass.range(cta, tiles, ctas, unroll=1):
                handle = x_producer.acquire_and_advance()
                cute.copy(
                    tma_atom,
                    tXgX[(None, t, 0, head)],
                    tXsX[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            x_producer.tail()

        if warp == self.mma_warp:
            tmem_ptr = tmem.retrieve_ptr(Float32)
            rot_acc = cute.make_tensor(tmem_ptr, rot_acc_fake.layout)
            m_frag = rot_mma.make_fragment_A(cute.make_tensor(rot_acc.iterator, m_layout.outer))[
                None, None, None, 0
            ]
            rotations = [
                cute.make_tensor(
                    cute.recast_ptr(
                        tmem_ptr + self.m_offset + sp * (HEAD_DIM // 2), dtype=m_frag.dtype
                    ),
                    m_frag.layout,
                )
                for sp in range(self.splits)
            ]
            tCrX = rot_mma.make_fragment_B(sX)
            for t in cutlass.range(cta, tiles, ctas, unroll=1):
                x_handle = x_consumer.wait_and_advance()
                acc_handle = acc_producer.acquire_and_advance()
                acc = rot_acc[(None, None, None, acc_handle.index)]
                rot_mma.set(tcgen05.Field.ACCUMULATE, False)
                for s in cutlass.range_constexpr(self.splits):
                    for kb in cutlass.range_constexpr(HEAD_DIM // 16):
                        cute.gemm(
                            rot_mma,
                            acc,
                            rotations[s][(None, None, kb)],
                            tCrX[(None, None, kb, x_handle.index)],
                            acc,
                        )
                        rot_mma.set(tcgen05.Field.ACCUMULATE, True)
                x_handle.release()
                acc_handle.commit()
            acc_producer.tail()

        if warp < self.mma_warp:
            tmem_ptr = tmem.retrieve_ptr(Float32)
            rot_acc = cute.make_tensor(tmem_ptr, rot_acc_fake.layout)
            # Warps w and w + 4 read the same TMEM lanes (channels), each half of the columns.
            half = warp // 4
            quad_tid = tid % 128
            sub = MMA_ROWS // 2
            load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(sub)), Float32
            )
            rot_tiles = cute.flat_divide(rot_acc[((None, None), 0, 0, None)], (HEAD_DIM, sub))
            rot_copy = tcgen05.make_tmem_copy(load_atom, rot_tiles[(None, None, 0, 0, 0)])
            rot_thr_copy = rot_copy.get_slice(quad_tid)
            tTR_rot = rot_thr_copy.partition_S(rot_tiles)
            tTR_ident = rot_thr_copy.partition_D(
                cute.flat_divide(cute.make_identity_tensor((HEAD_DIM, MMA_ROWS)), (HEAD_DIM, sub))
            )
            frag = cute.make_rmem_tensor(tTR_ident[(None, None, None, 0, 0)].shape, Float32)
            channel = tTR_ident[(None, None, None, 0, 0)][0][0]
            total = Float32(0.0)
            smallest = Float32(math.inf)
            largest = Float32(-math.inf)
            high = Float32(-math.inf)
            low = Float32(-math.inf)
            for t in cutlass.range(cta, tiles, ctas, unroll=1):
                acc_handle = acc_consumer.wait_and_advance()
                rows_left = num_rows - t * MMA_ROWS
                cute.copy(rot_copy, tTR_rot[(None, None, None, 0, half, acc_handle.index)], frag)
                values = [frag[i] for i in range(sub)]
                # Rows past the last one hold zeros: they add nothing to the sum, and they take
                # no part in the extremes.
                total = total + _packed_sum(values)
                if rows_left >= MMA_ROWS:
                    smallest = _reduce3([smallest] + values, cute.arch.fmin)
                    largest = _reduce3([largest] + values, cute.arch.fmax)
                else:
                    rows = [
                        tTR_ident[(None, None, None, 0, 0)][i][1] + half * sub for i in range(sub)
                    ]
                    smallest = _reduce3(
                        [smallest]
                        + [
                            cutlass.select_(row < rows_left, v, Float32(math.inf))
                            for row, v in zip(rows, values)
                        ],
                        cute.arch.fmin,
                    )
                    largest = _reduce3(
                        [largest]
                        + [
                            cutlass.select_(row < rows_left, v, Float32(-math.inf))
                            for row, v in zip(rows, values)
                        ],
                        cute.arch.fmax,
                    )
                cute.arch.fence_view_async_tmem_load()
                acc_handle.release()
            if half == 1:
                s_keys[channel] = total
                s_keys[HEAD_DIM + channel] = smallest
                s_keys[2 * HEAD_DIM + channel] = largest
            pipeline.NamedBarrier(barrier_id=3, num_threads=self.epilogue_threads).arrive_and_wait()
            if half == 0:
                base = slot * STATS + channel
                partials[base] = total + s_keys[channel]
                partials[base + HEAD_DIM] = cute.arch.fmin(smallest, s_keys[HEAD_DIM + channel])
                partials[base + 2 * HEAD_DIM] = cute.arch.fmax(
                    largest, s_keys[2 * HEAD_DIM + channel]
                )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        if cutlass.const_expr(self.keys):
            if warp >= self.product_warp:
                u_barrier.arrive_and_wait()
                row = tid - 32 * self.product_warp
                high = Float32(-math.inf)
                low = Float32(-math.inf)
                for t in cutlass.range(cta, tiles, ctas, unroll=1):
                    handle = x_reader.wait_and_advance()
                    product = Float32(0.0)
                    for kb in cutlass.range_constexpr(HEAD_DIM // 16):
                        r_x = cute.make_rmem_tensor(16, cutlass.BFloat16)
                        r_x.store(sX[((row, None), 0, kb, handle.index)].load())
                        for e in cutlass.range_constexpr(16):
                            product = product + Float32(r_x[e]) * s_u[16 * kb + e]
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(
                            storage.x_mbar.data_ptr() + self.stages + handle.index
                        )
                    valid = t * MMA_ROWS + row < num_rows
                    if cutlass.const_expr(self.zero_bound):
                        if valid:
                            ends[
                                cute.arch.grid_dim()[1] * ctas * 2
                                + Int64(head) * num_rows
                                + t * MMA_ROWS
                                + row
                            ] = product
                    high = cute.arch.fmax(high, cutlass.select_(valid, product, Float32(-math.inf)))
                    low = cute.arch.fmax(
                        low, cutlass.select_(valid, Float32(0.0) - product, Float32(-math.inf))
                    )
                high = cute.arch.warp_redux_sync(high, "fmax")
                low = cute.arch.warp_redux_sync(low, "fmax")
                if lane == 0:
                    s_ends[2 * (warp - self.product_warp)] = high
                    s_ends[2 * (warp - self.product_warp) + 1] = low
            cute.arch.sync_threads()
            if tid < 2:
                top = s_ends[tid]
                for w in cutlass.range_constexpr(1, self.product_warps):
                    top = cute.arch.fmax(top, s_ends[2 * w + tid])
                ends[slot * 2 + tid] = top
        if _last_arrival(tid, counters, head, ctas, s_flag):
            if cutlass.const_expr(self.keys):
                self.centers(
                    tid,
                    kv_head,
                    ctas,
                    group_sum,
                    partials,
                    ends,
                    q_stats,
                    q_center,
                    k_mean,
                    q_max,
                    k_max,
                    bias_max,
                    v_scale,
                    kv_bound,
                    bound_offset,
                    s_keys,
                    s_query,
                    s_ends,
                    num_rows,
                    query_rows,
                    scale,
                )
            else:
                for i in cutlass.range_constexpr(0, STATS, self.threads):
                    index = i + tid
                    if index < STATS:
                        q_stats[head * STATS + index] = self.combine(
                            partials, head * ctas, ctas, index
                        )

    @cute.jit
    def centers(
        self,
        tid: Int32,
        kv_head: Int32,
        ctas: Int32,
        group_sum: Float32,
        partials: cute.Tensor,
        ends: cute.Tensor,
        q_stats: cute.Tensor,
        q_center: cute.Tensor,
        k_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        kv_bound: cute.Tensor,
        bound_offset: Int32,
        s_keys: cute.Tensor,
        s_query: cute.Tensor,
        s_ends: cute.Tensor,
        key_rows: Int32,
        query_rows: Int32,
        scale: Float32,
    ):
        """What PlpaPrepareCenters computes for KV head `kv_head`, from its CTAs' statistics and
        ends; group_sum: thread c < 128 holds the sum over the group's query heads of q_stats
        sums of channel c."""
        warp = tid // 32
        lane = tid % 32
        for i in cutlass.range_constexpr(0, STATS, self.threads):
            index = i + tid
            if index < STATS:
                s_keys[index] = self.combine(partials, kv_head * ctas, ctas, index)
        if tid < 2:
            top = ends[kv_head * ctas * 2 + tid]
            for c in cutlass.range(1, ctas, unroll=8):
                top = cute.arch.fmax(top, ends[(kv_head * ctas + c) * 2 + tid])
            s_ends[tid] = top
        cute.arch.sync_threads()
        # The rotated centers: the keys' mean; `share` of the mean query of the group, shrunk
        # until the bias of the keys, `scale` times their products with it, spans at most
        # `bias_span`.
        span = cute.arch.fmax((s_ends[0] + s_ends[1]) * scale, Float32(1e-30))
        fit = cute.arch.fmin(Float32(self.bias_span) / span, Float32(1.0))
        if tid < HEAD_DIM:
            s_query[tid] = group_sum * (
                Float32(self.share / self.group) * fit / Float32(query_rows)
            )
            s_keys[tid] = s_keys[tid] * (Float32(1.0) / Float32(key_rows))
        cute.arch.sync_threads()
        # A warp per member (the query heads, then the keys): the largest magnitude of its rows
        # once centered and rotated.
        for member in cutlass.range_constexpr(self.group + 1):
            if warp == member % self.warps:
                top = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    channel = 4 * lane + j
                    if cutlass.const_expr(member < self.group):
                        at = (kv_head * self.group + member) * STATS + channel
                        center = s_query[channel]
                        smallest = q_stats[at + HEAD_DIM]
                        largest = q_stats[at + 2 * HEAD_DIM]
                    else:
                        center = s_keys[channel]
                        smallest = s_keys[HEAD_DIM + channel]
                        largest = s_keys[2 * HEAD_DIM + channel]
                    top = cute.arch.fmax(top, cute.arch.fmax(largest - center, center - smallest))
                top = cute.arch.warp_redux_sync(top, "fmax")
                if lane == 0:
                    if cutlass.const_expr(member < self.group):
                        q_max[kv_head * self.group + member] = top
                    else:
                        k_max[kv_head] = top
                        bias_max[kv_head] = Float32(-math.inf)
        # Back from the rotated channels: the transform is its own inverse.
        if warp == 0:
            plain = _hadamard_warp([s_keys[4 * lane + j] for j in range(4)], lane)
            for j in cutlass.range_constexpr(4):
                k_mean[kv_head * HEAD_DIM + 4 * lane + j] = plain[j]
                v_scale[kv_head * HEAD_DIM + 4 * lane + j] = Float32(1e-30)
        if warp == 1:
            plain = _hadamard_warp([s_query[4 * lane + j] for j in range(4)], lane)
            for g in cutlass.range_constexpr(self.group):
                for j in cutlass.range_constexpr(4):
                    q_center[(kv_head * self.group + g) * HEAD_DIM + 4 * lane + j] = plain[j]

        if cutlass.const_expr(self.zero_bound):
            top = s_ends[0]
            channels = cute.arch.grid_dim()[1]
            first_raw = Int64(2 * channels * ctas) + Int64(kv_head) * key_rows
            gains_base = ((Int64(channels) * (2 * ctas + key_rows) + 3) // 4) * 4
            groups = (key_rows + 31) // 32
            first_group = groups * warp // self.warps
            last_group = groups * (warp + 1) // self.warps
            if tid == 0:
                ends[kv_head * ctas * 2] = top
                ends[kv_head * ctas * 2 + 1] = fit * scale
            if cutlass.const_expr(not self.partition):
                for group_index in cutlass.range(first_group, last_group, unroll=1):
                    row = group_index * 32 + lane
                    if row < key_rows:
                        projection = ends[first_raw + row]
                        gain = cute.math.exp((projection - top) * (fit * scale))
                        ends[gains_base + Int64(row) * channels + kv_head] = gain


class PlpaPrepareQueryStatistics(_RotatedStatisticsMMA):
    """Per query head and rotated channel: the sum, the smallest and the largest value of the
    (sampled) query rows of balanced operands, once through the pair transform of their KV head
    and rotated (`_RotatedStatisticsMMA`)."""

    def __init__(self, group: int, splits: int = 2, stages: int = 4):
        super().__init__(False, splits, stages)
        self.group = group

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        partials: cute.Tensor,
        basis: cute.Tensor,
        head_stats: cute.Tensor,
        counters: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        row_step: Int32,
        ctas_per_head: Int32,
        stream: cuda.CUstream,
    ):
        """q: BF16 (S, H, 128), rows 0, row_step, 2 row_step, ... (problem_size counts those
        rows); partials: FP32 (H, ctas_per_head, 3, 128); basis: (H_k, 4, 128);
        head_stats: FP32 (H, 3, 128), the sums first; counters: Int32 (H), zero."""
        num_rows, num_heads = problem_size
        self.setup()
        tma_atom, tma_x = self.make_tma(q, num_rows, num_heads, row_step)
        self.kernel(
            self.rot_mma,
            self.m_layout,
            self.x_layout,
            tma_atom,
            tma_x,
            basis,
            partials,
            partials,
            counters,
            head_stats,
            basis,
            basis,
            basis,
            basis,
            basis,
            basis,
            counters,
            num_rows,
            num_rows,
            Float32(1.0),
            Int32(0),
        ).launch(grid=[ctas_per_head, num_heads, 1], block=[self.threads, 1, 1], stream=stream)


class PlpaPrepareKeyCenters(_RotatedStatisticsMMA):
    """The rotated statistics of the keys of balanced operands and, per KV head, the two ends of
    the products of its keys with `share` of the mean query of its group of `group` query heads
    (`_RotatedStatisticsMMA`); the last CTA of a KV head to finish then computes what
    PlpaPrepareCenters computes for it.

    With `zero_bound`, `ends` also takes, behind the ends of every CTA, the product of every key
    (KV head by KV head) and, in the first two words of a KV head, its largest product and the
    factor that turns a distance from it into the logarithm of the key's weight factor. Without
    `partition` the last CTA writes the weight factors themselves behind them, (keys, KV heads);
    with it PlpaPartitionCounts does."""

    def __init__(
        self,
        group: int,
        share: float,
        bias_span: float,
        zero_bound: bool = False,
        partition: bool = False,
        splits: int = 2,
        stages: int = 4,
    ):
        super().__init__(True, splits, stages)
        self.group = group
        self.share = share
        self.bias_span = bias_span
        self.zero_bound = zero_bound
        self.partition = partition

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        partials: cute.Tensor,
        ends: cute.Tensor,
        q_stats: cute.Tensor,
        basis: cute.Tensor,
        counters: cute.Tensor,
        q_center: cute.Tensor,
        k_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        kv_bound: cute.Tensor,
        problem_size: tuple[Int32, Int32, Int32, Int32],
        scale: Float32,
        bound_offset: Int32,
        ctas_per_head: Int32,
        stream: cuda.CUstream,
    ):
        """k: BF16 (S, H, 128); partials: FP32 (H, ctas_per_head, 3, 128); ends: FP32
        (H, ctas_per_head, 2); q_stats: FP32 (H * group, 3, 128) as PlpaPrepareQueryStatistics
        writes them; counters: Int32 (H), zero; kv_bound: zeroed at bound_offset + KV head;
        the rest as in PlpaPrepareCenters. problem_size: (query rows the statistics count, query
        heads, key rows, key heads)."""
        query_rows, _, key_rows, key_heads = problem_size
        self.setup()
        tma_atom, tma_x = self.make_tma(k, key_rows, key_heads, Int32(1))
        self.kernel(
            self.rot_mma,
            self.m_layout,
            self.x_layout,
            tma_atom,
            tma_x,
            basis,
            partials,
            ends,
            counters,
            q_stats,
            q_center,
            k_mean,
            q_max,
            k_max,
            bias_max,
            v_scale,
            kv_bound,
            key_rows,
            query_rows,
            scale,
            bound_offset,
        ).launch(grid=[ctas_per_head, key_heads, 1], block=[self.threads, 1, 1], stream=stream)


def _fit_query_values(values, largest, encoders, decoders):
    """One NVFP4 block of 16 values with the better of the QUERY_SCALE_FITS scales (the first
    of equal ones): (two code words, the stored scale byte, the decoded values). `largest` is
    the largest magnitude of `values`; `encoders` and `decoders` hold, per E4M3 scale byte,
    SF_UNIT / scale and scale / SF_UNIT."""
    lo, hi = _key_scale_pair(largest, *QUERY_SCALE_FITS)
    bytes_pair = _e4m3_word(lo, hi, lo, hi)
    choices = (bytes_pair & 255, (bytes_pair >> 8) & 255)
    best = None
    for byte in choices:
        scaled = _times(values, encoders[byte])
        low_word, *low_values = _e2m1_word(scaled[:8])
        high_word, *high_values = _e2m1_word(scaled[8:])
        decoded = _times(low_values + high_values, decoders[byte])
        error = _sum_squares(_plus_times(values, decoded, Float32(-1.0)))
        if best is None:
            best = ([low_word, high_word], byte, decoded, error)
        else:
            better = error < best[3]
            best = (
                [
                    cutlass.select_(better, word, previous)
                    for word, previous in zip((low_word, high_word), best[0])
                ],
                cutlass.select_(better, byte, best[1]),
                [
                    cutlass.select_(better, value, previous)
                    for value, previous in zip(decoded, best[2])
                ],
                cutlass.select_(better, error, best[3]),
            )
    return best[0], best[1], best[2]


def _fit_query_with_tables(values, largest, encoders, decoders):
    """What `_fit_left_block` returns, with the scale bytes as integers, from the largest
    magnitude of `values` and the tables of `_fit_query_values`."""
    first_values = _times(values, Float32(PAIR_FIRST_SHARE))
    first_max = largest * Float32(PAIR_FIRST_SHARE)
    words0, byte0, decoded0 = _fit_query_values(first_values, first_max, encoders, decoders)
    remainder = _plus_times(values, decoded0, Float32(-1.0))
    words1, byte1, decoded1 = _fit_query_values(remainder, _max_abs(remainder), encoders, decoders)
    return words0, words1, byte0, byte1, [a + b for a, b in zip(decoded0, decoded1)]


def _store_query_smem(pointer, words):
    """Four words to a 16-byte aligned shared-memory address in one store."""
    fragment = cute.make_rmem_tensor(4, Int32)
    for index, word in enumerate(words):
        fragment[index] = word
    aligned = cute.make_ptr(Int32, pointer.toint(), cute.AddressSpace.smem, assumed_align=16)
    cute.make_tensor(aligned, cute.make_layout(4)).store(fragment.load())


class PlpaPrepareQueriesMMA(_HeadStatistics):
    """Packs the query rows of balanced operands (codes, scales and score multiplier per row,
    as PlpaPrepareBalancedQueries up to the rounding of the rotation) with the rotation on the
    tensor cores: per 128-row tile X of a query head, X M^T in tensor memory, a TMEM lane per
    row and the rotated channels in packed order (16 columns per NVFP4 block). M is the
    rotation of the head's KV head (pair transform, then normalized Hadamard) with its rows in
    packed order, the sum of `splits` BF16 matrices.

    A grid of (CTAs per KV head, KV heads): the CTAs of a KV head share the tiles of its query
    heads. `packers` groups of 4 warps pack the tiles of the CTA in turn (a thread per row),
    the next warp issues the products, the last one loads the tiles. A group builds the codes
    of its tile (128-byte swizzled rows) and its scales in shared memory and stores each in
    bulk."""

    group_threads = 128
    # Groups of packing warps: as many accumulators in tensor memory.
    packers = 4
    mma_warp = 4 * packers
    load_warp = mma_warp + 1
    threads = 32 * (load_warp + 1)

    def __init__(self, group: int, splits: int = 2, stages: int = 2):
        self.group = group
        self.splits = splits
        self.stages = stages

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        q4: cute.Tensor,
        q_sf: cute.Tensor,
        q_mult: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        ctas_per_head: Int32,
        stream: cuda.CUstream,
    ):
        """The arguments of `PlpaPrepareBalancedQueries` (q4 and q_sf as 32-bit words); q_mean
        holds the same center for the query heads of a KV head."""
        num_rows, num_heads = problem_size
        bf16 = cutlass.BFloat16
        tiler = (ROWS_PER_CTA, HEAD_DIM, HEAD_DIM)
        mma = sm100_utils.make_trivial_tiled_mma(
            bf16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            tiler[:2],
        )
        x_layout = sm100_utils.make_smem_layout_a(mma, tiler, bf16, self.stages)
        m_layout = sm100_utils.make_smem_layout_b(mma, tiler, bf16, self.splits)
        view = cute.make_tensor(
            q.iterator,
            cute.make_layout(
                (num_rows, HEAD_DIM, num_heads), stride=(num_heads * HEAD_DIM, 1, HEAD_DIM)
            ),
        )
        tma_atom, tma_x = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            view,
            cute.slice_(x_layout, (None, None, None, 0)),
            tiler,
            mma,
        )
        out_layout = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, cutlass.Uint8),
            (ROWS_PER_CTA, HEAD_DIM),
            (0, 1),
        )
        q_destination = cute.make_tensor(
            cute.recast_ptr(q4.iterator, dtype=cutlass.Uint8),
            cute.make_layout(
                (num_rows, HEAD_DIM, num_heads), stride=(num_heads * HEAD_DIM, 1, HEAD_DIM)
            ),
        )
        out_atom, tiled_destination = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), q_destination, out_layout, (ROWS_PER_CTA, HEAD_DIM)
        )
        self.tiler = tiler
        self.kernel(
            mma,
            x_layout,
            m_layout,
            tma_atom,
            tma_x,
            out_atom,
            tiled_destination,
            out_layout,
            q_sf,
            q_mult,
            q_mean,
            q_max,
            k_max,
            basis,
            num_rows,
            num_heads,
        ).launch(
            grid=[ctas_per_head, num_heads // self.group, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    def tmem_chunks(self, accs, tid, columns: int):
        """The copy of `columns` columns of a row of an accumulator to registers, by the
        thread of the row: the copy, its source (indexed (..., 0, chunk, accumulator)), the
        shape of its fragment and the thread's row in the tile."""
        atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(columns)), Float32
        )
        chunks = cute.flat_divide(accs[((None, None), 0, 0, None)], (ROWS_PER_CTA, columns))
        copy = tcgen05.make_tmem_copy(atom, chunks[(None, None, 0, 0, 0)])
        thr_copy = copy.get_slice(tid % self.group_threads)
        coords = thr_copy.partition_D(
            cute.flat_divide(
                cute.make_identity_tensor((ROWS_PER_CTA, HEAD_DIM)), (ROWS_PER_CTA, columns)
            )
        )
        first = coords[(None, None, None, 0, 0)]
        return copy, thr_copy.partition_S(chunks), first.shape, first[0][0]

    def block_values(self, copy, source, shape, s_packed, block: int, packer):
        """The 16 centered, rotated values of NVFP4 block `block` of the thread's row."""
        frag = cute.make_rmem_tensor(shape, Float32)
        cute.copy(copy, source[(None, None, None, 0, block, packer)], frag)
        center = cute.make_rmem_tensor(SF_VEC, Float32)
        center.store(
            cute.make_tensor(s_packed.iterator + block * SF_VEC, cute.make_layout(SF_VEC)).load()
        )
        return [frag[j] - center[j] for j in range(SF_VEC)]

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        x_layout: cute.ComposedLayout,
        m_layout: cute.ComposedLayout,
        tma_atom: cute.CopyAtom,
        tma_x: cute.Tensor,
        out_atom: cute.CopyAtom,
        tiled_destination: cute.Tensor,
        out_layout: cute.ComposedLayout,
        q_sf: cute.Tensor,
        q_mult: cute.Tensor,
        q_mean: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        basis: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, kv_head, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid % 32
        group = self.group
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        items = group * tiles
        # This CTA takes the work items cta, cta + ctas, ...: tile item % tiles of query head
        # item // tiles of the KV head.
        count = (items - cta + ctas - 1) // ctas

        @cute.struct
        class Storage:
            x_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.packers]
            tmem_holding: Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sX = smem.allocate_tensor(
            cutlass.BFloat16, x_layout.outer, byte_alignment=1024, swizzle=x_layout.inner
        )
        sM = smem.allocate_tensor(
            cutlass.BFloat16, m_layout.outer, byte_alignment=1024, swizzle=m_layout.inner
        )
        s_coef = smem.allocate_tensor(Float32, cute.make_layout(2 * HEAD_DIM), byte_alignment=16)
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_packed = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        q_words_per_tile = ROWS_PER_CTA * (HEAD_DIM // 4)
        q_scales_per_tile = ROWS_PER_CTA * 4
        packed_tiles = smem.allocate_tensor(
            Int32, cute.make_layout(q_words_per_tile * self.packers), byte_alignment=1024
        )
        scale_tiles = smem.allocate_tensor(
            Int32, cute.make_layout(q_scales_per_tile * self.packers), byte_alignment=16
        )

        encoders = smem.allocate_tensor(Float32, cute.make_layout(128), byte_alignment=16)
        decoders = smem.allocate_tensor(Float32, cute.make_layout(128), byte_alignment=16)
        if warp == self.load_warp:
            cpasync.prefetch_descriptor(tma_atom)
        x_producer, x_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=ROWS_PER_CTA * HEAD_DIM * 2,
            barrier_storage=storage.x_mbar.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # An accumulator per group of packing warps: the groups take the tiles in turn.
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.packers,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.group_threads),
            barrier_storage=storage.acc_mbar.data_ptr(),
            defer_sync=True,
        ).make_participants()
        build_threads = self.packers * self.group_threads + 32
        alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=build_threads)
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=alloc_barrier,
            allocator_warp_id=0,
            arch="sm_100",
        )
        pipeline_init_arrive(is_relaxed=True)
        pipeline_init_wait()
        build_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=build_threads)
        thr_mma = mma.get_slice(0)
        acc_shape = mma.partition_shape_C(self.tiler[:2])
        acc_fake = mma.make_fragment_C(cute.append(acc_shape, self.packers))

        if warp == self.load_warp:
            gX = cute.local_tile(
                tma_x, cute.slice_(self.tiler, (None, 0, None)), (None, None, None)
            )
            tXsX, tXgX = cpasync.tma_partition(
                tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sX, 0, 3),
                cute.group_modes(thr_mma.partition_A(gX), 0, 3),
            )
            for n in cutlass.range(count, unroll=1):
                item = cta + n * ctas
                member = item // tiles
                handle = x_producer.acquire_and_advance()
                cute.copy(
                    tma_atom,
                    tXgX[(None, item - member * tiles, 0, kv_head * group + member)],
                    tXsX[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            x_producer.tail()

        tmem.allocate(cute.arch.get_max_tmem_alloc_cols("sm_100"))
        if warp <= self.mma_warp:
            # The factors of the even and the odd rows of the rotation: M[r][c] =
            # H[r][c0] (P[c0][c] + (-1)^r P[c1][c]) / sqrt(128), c0 and c1 = c0 + 1 the pair of
            # c, P the pair transform: P[c'][c'] = first[c'], P[c'][c' ^ 1] = second[c'].
            first = kv_head * 4 * HEAD_DIM
            if tid < HEAD_DIM:
                c = tid
                byte = cutlass.select_((c > 0) & (c < 127), c, Int32(1))
                scale = _e4m3_scale_value(byte)
                encoders[c] = Float32(SF_UNIT) / scale
                decoders[c] = scale * Float32(1.0 / SF_UNIT)
                c0 = c - c % 2
                even = c % 2 == 0
                same = cutlass.select_(even, basis[first + c0], basis[first + HEAD_DIM + c0])
                other = cutlass.select_(
                    even, basis[first + HEAD_DIM + c0 + 1], basis[first + c0 + 1]
                )
                norm = Float32(1.0 / math.sqrt(HEAD_DIM))
                s_coef[c] = (same + other) * norm
                s_coef[HEAD_DIM + c] = (same - other) * norm
            # The rotated center of the KV head's query heads.
            if warp == 1:
                rotated = _hadamard_warp(
                    [q_mean[kv_head * group * HEAD_DIM + 4 * lane + j] for j in range(4)], lane
                )
                for j in cutlass.range_constexpr(4):
                    s_center[4 * lane + j] = rotated[j]
            _sync_warps(alloc_barrier)
            _sync_warps(build_barrier)
            if tid < HEAD_DIM:
                # Packed position n holds rotated channel 8 (n % 16) + n // 16.
                channel = 8 * (tid % SF_VEC) + tid // SF_VEC
                s_packed[tid] = s_center[channel]
                factors = s_coef.iterator + (channel % 2) * HEAD_DIM
                for kb in cutlass.range(HEAD_DIM // 16, unroll=1):
                    base = cute.arch.popc(channel & (16 * kb))
                    words = [cute.make_rmem_tensor(8, Int32) for _ in range(self.splits)]
                    for w in cutlass.range_constexpr(8):
                        flip = ((cute.arch.popc(channel & (2 * w)) + base) & 1) == 1
                        sign = cutlass.select_(flip, Float32(-1.0), Float32(1.0))
                        parts = _split_words(
                            sign * factors[16 * kb + 2 * w],
                            sign * factors[16 * kb + 2 * w + 1],
                            self.splits,
                        )
                        for s in cutlass.range_constexpr(self.splits):
                            words[s][w] = parts[s]
                    for s in cutlass.range_constexpr(self.splits):
                        sM[((tid, None), 0, kb, s)].store(
                            cute.make_tensor(
                                cute.recast_ptr(words[s].iterator, dtype=cutlass.BFloat16),
                                cute.make_layout(16),
                            ).load()
                        )
            cute.arch.fence_proxy("async.shared", space="cta")
            _sync_warps(build_barrier)

        if warp == self.mma_warp:
            accs = cute.make_tensor(tmem.retrieve_ptr(Float32), acc_fake.layout)
            tCrX = mma.make_fragment_A(sX)
            tCrM = mma.make_fragment_B(sM)
            for n in cutlass.range(count, unroll=1):
                x_handle = x_consumer.wait_and_advance()
                acc_handle = acc_producer.acquire_and_advance()
                acc = accs[(None, None, None, acc_handle.index)]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for s in cutlass.range_constexpr(self.splits):
                    for kb in cutlass.range_constexpr(HEAD_DIM // 16):
                        cute.gemm(
                            mma,
                            acc,
                            tCrX[(None, None, kb, x_handle.index)],
                            tCrM[(None, None, kb, s)],
                            acc,
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                x_handle.release()
                acc_handle.commit()
            acc_producer.tail()

        if warp < self.mma_warp:
            tmem_ptr = tmem.retrieve_ptr(Float32)
            accs = cute.make_tensor(tmem_ptr, acc_fake.layout)
            packer = warp // 4
            destination_word = packed_tiles.iterator + q_words_per_tile * packer
            output_tile = cute.make_tensor(
                cute.recast_ptr(destination_word, out_layout.inner, dtype=cutlass.Uint8),
                out_layout.outer,
            )
            output_scales = scale_tiles.iterator + q_scales_per_tile * packer
            scales_tile = cute.make_tensor(output_scales, cute.make_layout(q_scales_per_tile))
            destination = cute.flat_divide(tiled_destination, (ROWS_PER_CTA, HEAD_DIM))
            src_out, dst_out = cpasync.tma_partition(
                out_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(output_tile, 0, 2),
                cute.group_modes(destination, 0, 2),
            )
            output_barrier = pipeline.NamedBarrier(
                barrier_id=4 + packer, num_threads=self.group_threads
            )
            # Loads of one NVFP4 block: wider ones cost more in registers than they save.
            block_copy, block_src, block_shape, in_tile = self.tmem_chunks(accs, tid, SF_VEC)
            key_factor = _float(
                (127 + _pow2_ceil_exponent(cute.arch.fmax(k_max[kv_head], Float32(1e-30)))) << 23
            )
            keys_take = self.keys_take(q_max, key_factor, kv_head, group)
            for skipped in cutlass.range_constexpr(1, self.packers):
                if packer >= skipped:
                    acc_consumer.advance()
            for n in cutlass.range(packer, count, self.packers, unroll=1):
                item = cta + n * ctas
                member = item // tiles
                tile = item - member * tiles
                head = kv_head * group + member
                row = tile * ROWS_PER_CTA + in_tile
                valid = row < num_rows
                acc_handle = acc_consumer.wait()
                # The largest magnitude of the centered, rotated row.
                top = Float32(0.0)
                block_peaks = []
                for b in cutlass.range_constexpr(HEAD_DIM // SF_VEC):
                    block = self.block_values(
                        block_copy, block_src, block_shape, s_packed, b, packer
                    )
                    peak = _max_abs(block)
                    block_peaks.append(peak)
                    top = cute.arch.fmax(top, peak)
                factor = cute.arch.fmax(top, Float32(1e-30))
                steps = Float32(self.steps_unit) * factor * key_factor
                exponent = ((_bits(steps) >> 23) & 0xFF) - 127
                out = ROW_MULT_BITS - exponent
                out = cutlass.select_(out < 0, Int32(0), out)
                out = cutlass.select_(out > 60, Int32(60), out)
                fold = _float((127 + keys_take - out) << 23)
                steps = steps * _float((127 + out) << 23)
                to_operand = fold / factor
                out_row = destination_word + in_tile * (HEAD_DIM // 4)
                norm_in = Float32(0.0)
                norm_out = Float32(0.0)
                scales0 = Int32(0)
                scales1 = Int32(0)
                tile_words = Int64(head) * tiles * (ROWS_PER_CTA * 4) + tile * (ROWS_PER_CTA * 4)
                sf_word = (in_tile % 32) * 4 + in_tile // 32
                for half in cutlass.range_constexpr(2):
                    for pair in cutlass.range_constexpr(2):
                        codes0 = []
                        codes1 = []
                        for k in cutlass.range_constexpr(2):
                            values = self.block_values(
                                block_copy,
                                block_src,
                                block_shape,
                                s_packed,
                                4 * half + 2 * pair + k,
                                packer,
                            )
                            norm_in = norm_in + _sum_squares(values)
                            block_peak = _abs(block_peaks[4 * half + 2 * pair + k] * to_operand)
                            c0, c1, sf0, sf1, totals = _fit_query_with_tables(
                                _times(values, to_operand),
                                block_peak,
                                encoders,
                                decoders,
                            )
                            norm_out = norm_out + _sum_squares(totals)
                            codes0 += c0
                            codes1 += c1
                            scales0 = scales0 | (sf0 << (8 * (2 * pair + k)))
                            scales1 = scales1 | (sf1 << (8 * (2 * pair + k)))
                        vector = 2 * half + pair
                        swizzle = in_tile & 7
                        first_word = out_row + cute.assume((vector ^ swizzle) * 4, divby=4)
                        second_word = out_row + cute.assume(((vector + 4) ^ swizzle) * 4, divby=4)
                        _store_query_smem(first_word, codes0)
                        _store_query_smem(second_word, codes1)
                    # Scale word w of a row holds the bytes of blocks 4 * (w % 2) .. + 3 of the
                    # first (w < 2) or second NVFP4 block of each pair.
                    scales_tile[sf_word + half * ROWS_PER_CTA] = cutlass.select_(
                        valid, scales0, Int32(0)
                    )
                    scales_tile[sf_word + (2 + half) * ROWS_PER_CTA] = cutlass.select_(
                        valid, scales1, Int32(0)
                    )
                    scales0 = Int32(0)
                    scales1 = Int32(0)
                from_operand = factor / fold
                gain = _sqrt(
                    norm_in / cute.arch.fmax(norm_out * from_operand * from_operand, Float32(1e-30))
                )
                mult = cute.arch.fmax(_round_even(steps * gain), Float32(1.0))
                if valid:
                    q_mult[Int64(row) * num_heads + head] = mult
                cute.arch.fence_view_async_tmem_load()
                acc_handle.release()
                cute.arch.fence_view_async_shared()
                _sync_warps(output_barrier)
                if warp % 4 == 0:
                    cute.copy(out_atom, src_out, dst_out[(None, tile, 0, head)])
                    with cute.arch.elect_one():
                        scale_addr = q_sf.iterator + cute.assume(tile_words, divby=4)
                        cute.arch.inline_ptx(
                            "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
                            read_only_args=[
                                Int64(scale_addr.toint()),
                                Int32(output_scales.toint()),
                                Int32(q_scales_per_tile * 4),
                            ],
                        )
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                _sync_warps(output_barrier)
                for _ in cutlass.range_constexpr(self.packers):
                    acc_consumer.advance()
            # Both groups are done with tensor memory before it is freed.
            _sync_warps(
                pipeline.NamedBarrier(barrier_id=3, num_threads=self.packers * self.group_threads)
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


class PlpaPrepareKeyStatistics(PlpaPrepareRotatedStatistics):
    """The rotated statistics of the keys and, per KV head, the two ends of the products of
    its keys with `share` of the mean query of its group of `group` query heads."""

    def __init__(self, group: int, share: float, balanced: bool = False):
        # The keys are their own KV heads: the pair transform of head // 1.
        super().__init__(1, balanced)
        self.query_group = group
        self.share = share

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        stats: cute.Tensor,
        q_head_stats: cute.Tensor,
        ends: cute.Tensor,
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        query_rows: Int32,
        stream: cuda.CUstream,
    ):
        """q_head_stats: FP32 (H * group, 3, 128), the sums first; ends: FP32 (H, 2), raised to
        the largest product and to the largest negated product."""
        num_rows, num_heads = problem_size
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.key_kernel(
            k, stats, q_head_stats, ends, basis, num_rows, num_heads, query_rows
        ).launch(grid=[tiles, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def key_kernel(
        self,
        k: cute.Tensor,
        stats: cute.Tensor,
        q_head_stats: cute.Tensor,
        ends: cute.Tensor,
        basis: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        query_rows: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        group_sum = Float32(0.0)
        for g in cutlass.range_constexpr(self.query_group):
            group_sum = (
                group_sum + q_head_stats[(head * self.query_group + g) * (3 * HEAD_DIM) + lane]
            )
        s_center[lane] = group_sum * (Float32(self.share / self.query_group) / Float32(query_rows))
        cute.arch.sync_threads()
        product = self.reduce(
            smem, k, stats, basis, num_rows, num_heads, Int32(1), s_center, side=1
        )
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


class PlpaPrepareQueryHeadStatistics:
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


class PlpaPrepareCenters:
    """From the statistics of the query heads and the rotated statistics of the keys: per
    query head `share` of the mean query of the head's group of `group` query heads, per KV
    head the mean key, and per head the largest magnitude of its rows once centered with that
    vector and rotated. The share of a KV head shrinks until the bias of its keys, `scale`
    times their products with the center, spans at most `bias_span`. One CTA per KV head for
    its query heads, a row of threads per head, and one for its keys, a row of threads per
    share of the tiles. Also resets the largest key bias of every KV head and sets its value
    scales to 1e-30, the floor PlpaPrepareWeightedLargest raises; with `zero_bound`, also
    zeroes its entry of `kv_bound` (the key bound the third version's repacking raises)."""

    def __init__(self, group: int, share: float, bias_span: float, zero_bound: bool = False):
        if group > GROUP_THREADS:
            raise ValueError(f"A KV head serves at most {GROUP_THREADS} query heads")
        self.group = group
        self.share = share
        self.bias_span = bias_span
        self.zero_bound = zero_bound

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
        v_scale: cute.Tensor,
        kv_bound: cute.Tensor,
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
            v_scale,
            kv_bound,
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
        v_scale: cute.Tensor,
        kv_bound: cute.Tensor,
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
                if cutlass.const_expr(self.zero_bound):
                    kv_bound[kv_head] = Int32(0)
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
            v_scale[kv_head * HEAD_DIM + channel] = Float32(1e-30)


class PlpaPrepareFittedKeys(_HeadStatistics):
    """Packs the key rows for the kernel that takes the key bias in the values: codes and
    scales per row, every block with the best of `fits` scales, and the row's bias, the
    product of the centered key and the center of the KV head's query heads."""

    def __init__(
        self, group: int, key_gain: float, fits: tuple[float, ...], balanced: bool = False
    ):
        """balanced: balanced operands (pair transform, channel order)."""
        self.group = group
        self.key_gain = key_gain
        self.fits = fits
        self.balanced = balanced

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
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """k: BF16 (S, H, 128); k4: codes as words (S, H, 32); k_sf: scale bytes as words
        (H, padded S * 4); key_bias: FP32 (S, H), written; bias_max: FP32 (H), raised to the
        largest bias of each KV head; k_mean: FP32 (H, 128); q_center: FP32 (H * group, 128);
        q_max and k_max: the largest row magnitudes of the query heads and of the KV heads;
        basis: the pair transforms (H, 4, 128) of balanced operands (read only then)."""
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
            basis,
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
        basis: cute.Tensor,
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
        pair_rows = None
        if cutlass.const_expr(self.balanced):
            pair_rows = _pair_rows(smem, basis, head, 1)
        cute.arch.sync_threads()
        factor_exponent = _pow2_ceil_exponent(cute.arch.fmax(k_max[head], Float32(1e-30)))
        keys_take = self.keys_take(q_max, _float((127 + factor_exponent) << 23), head, self.group)

        source_row = cutlass.select_(valid, row, num_rows - 1)
        values = _load_row(k.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM)
        if cutlass.const_expr(self.balanced):
            values = _pair_transformed(values, pair_rows)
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
        if cutlass.const_expr(self.balanced):
            rotated = _balanced_order(rotated)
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


def _row_sum_tree(values, part: Int32) -> Float32:
    """`_sum_tree` of the 128 values of a row whose parts hold `values` (slot i of part p being
    channel `_row_channel(p, i)`), on every thread of the row, with the same additions."""
    # Channel bit 0, then bits 1 and 2 across the parts, then bits 3 to 6 within the slots.
    sums = [a + b for a, b in _pairs(values)]
    for bit in range(2):
        lower = (part & (1 << bit)) == 0
        sums = [
            cutlass.select_(lower, x + other, other + x)
            for x, other in ((x, cute.arch.shuffle_sync_bfly(x, offset=1 << bit)) for x in sums)
        ]
    return _sum_tree(sums)


def _e4m3_scale_value(byte: Int32) -> Float32:
    """The value of an E4M3 byte."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 packed, lo, hi;\n"
        "  .reg .b32 decoded;\n"
        "  cvt.u16.u32 packed, {$r0};\n"
        "  cvt.rn.f16x2.e4m3x2 decoded, packed;\n"
        "  mov.b32 {lo, hi}, decoded;\n"
        "  cvt.f32.f16 {$w0}, lo;\n"
        "}",
        write_only_types=[Float32],
        read_only_args=[byte],
    )


def _as_fp32_pair(low: Float32, high: Float32):
    """Two FP32 values as one 64-bit operand of the packed FP32 instructions."""
    return cute.arch.inline_ptx(
        "mov.b64 {$w0}, {{$r0}, {$r1}};",
        write_only_types=[cutlass.Uint64],
        read_only_args=[low, high],
    )


def _packed_error_program():
    """PTX that rounds 16 values (operands 0 to 7, packed pairs) to E2M1 under a block scale
    (operand 8: SF_UNIT / scale, operand 9: scale / SF_UNIT) and returns the squared error of
    the decoded values, two values per instruction. The error of every value is rounded as in
    `_sum_squares` of the differences; the sum runs over the even and the odd values
    separately."""
    instructions = [
        "{",
        "  .reg .b8 code;",
        "  .reg .b32 halves;",
        "  .reg .f32 a, b;",
        "  .reg .b64 scaled, quantized, delta, encoder, decoder, total;",
        "  mov.b64 encoder, {{$r8}, {$r8}};",
        "  mov.b64 decoder, {{$r9}, {$r9}};",
        "  mov.b64 total, 0;",
    ]
    for pair in range(8):
        x = "{$r" + str(pair) + "}"
        instructions.extend(
            [
                f"  mul.rn.f32x2 scaled, {x}, encoder;",
                "  mov.b64 {a, b}, scaled;",
                "  cvt.rn.satfinite.e2m1x2.f32 code, b, a;",
                "  cvt.rn.bf16x2.e2m1x2 halves, code;",
                "  shl.b32 a, halves, 16;",
                "  and.b32 b, halves, 0xFFFF0000;",
                "  mov.b64 quantized, {a, b};",
                "  mul.rn.f32x2 quantized, quantized, decoder;",
                f"  sub.rn.f32x2 delta, {x}, quantized;",
                "  fma.rn.f32x2 total, delta, delta, total;",
            ]
        )
    return "\n".join(
        instructions
        + [
            "  mov.b64 {a, b}, total;",
            "  add.rn.f32 {$w0}, a, b;",
            "}",
        ]
    )


_PACKED_ERROR_PTX = _packed_error_program()


def _score_block_pairs(pairs, encoder: Float32, decoder: Float32):
    """Squared rounding error of the 16 values in `pairs` under a block scale."""
    return cute.arch.inline_ptx(
        _PACKED_ERROR_PTX,
        write_only_types=[Float32],
        read_only_args=[*pairs, encoder, decoder],
    )


def _key_scale_pair(largest: Float32, first: float, second: float):
    """448 times the block maximum times each of two scale factors, at least 2**-9: the values
    whose E4M3 rounding gives the stored scale bytes."""
    magnitudes = cute.arch.mul_packed_f32x2((largest, largest), (Float32(first), Float32(second)))
    scaled = cute.arch.mul_packed_f32x2(magnitudes, (Float32(448.0), Float32(448.0)))
    floor = Float32(2.0**-9)
    return cute.arch.fmax(scaled[0], floor), cute.arch.fmax(scaled[1], floor)


def _key_scale_candidates(largest: Float32, fits):
    """The E4M3 scale bytes of the five factors `fits` of a block with largest magnitude
    `largest`: (byte of the first, word of the other four)."""
    first = largest if fits[0] == 1.0 else largest * Float32(fits[0])
    first = cute.arch.fmax(first * Float32(448.0), Float32(2.0**-9))
    lo0, lo1 = _key_scale_pair(largest, fits[1], fits[2])
    hi0, hi1 = _key_scale_pair(largest, fits[3], fits[4])
    # The E4M3 conversion saturates at 448, the upper bound of `_scale_of`; the lower bound
    # also replaces a NaN.
    return _e4m3_byte(first), _e4m3_word(lo0, lo1, hi0, hi1)


def _e2m1_word_code(values):
    """The code word of `_e2m1_word` alone."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a0, a1, a2, a3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a0, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a1, {$r3}, {$r2};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a2, {$r5}, {$r4};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a3, {$r7}, {$r6};\n"
        "  mov.b32 {$w0}, {a0, a1, a2, a3};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=list(values),
    )


@cute.jit
def _fit_block_codes(values, fits, scale_table, largest, decode: cutlass.Constexpr):
    """The code words and the scale value that `_fit_block` chooses for 16 values with largest
    magnitude `largest`, the factors tried in a loop: (low word, high word, scale, the decoded
    values with `decode`, else None). `scale_table` (2, 128) holds, per E4M3 scale byte,
    SF_UNIT / scale and scale / SF_UNIT."""
    first, others = _key_scale_candidates(largest, fits)
    candidates = (cutlass.Uint64(Uint32(others)) << 8) | cutlass.Uint64(first)
    input_pairs = tuple(_as_fp32_pair(a, b) for a, b in _pairs(values))
    best_byte = first
    best_error = Float32(math.inf)
    for _ in cutlass.range(len(fits), unroll=1):
        byte = Int32(candidates & cutlass.Uint64(255))
        coefficients = scale_table[(None, byte)].load()
        error = _score_block_pairs(input_pairs, coefficients[0], coefficients[1])
        better = error < best_error
        best_byte = cutlass.select_(better, byte, best_byte)
        best_error = cutlass.select_(better, error, best_error)
        candidates = candidates >> 8
    # With a NaN among the values no error compares smaller: the first factor stays.
    scale = _e4m3_scale_value(best_byte)
    winner = scale_table[(None, best_byte)].load()
    numbers = _times(values, winner[0])
    decoded = None
    if cutlass.const_expr(decode):
        low, *left = _e2m1_word(numbers[:8])
        high, *right = _e2m1_word(numbers[8:])
        decoded = _times(left + right, winner[1])
    else:
        low = _e2m1_word_code(numbers[:8])
        high = _e2m1_word_code(numbers[8:])
    return low, high, scale, decoded


def _e4m3_pair(low: Float32, high: Float32) -> Int32:
    """Two values as E4M3 bytes (`_e4m3_byte` of each), the first in the low byte."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 packed;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 packed, {$r1}, {$r0};\n"
        "  cvt.u32.u16 {$w0}, packed;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[low, high],
    )


def _scale_magnitude(byte: Int32) -> Int32:
    """The magnitude of a stored E4M3 scale byte; zero for a NaN."""
    magnitude = byte & 127
    return cutlass.select_(magnitude == 127, Int32(0), magnitude)


def _fold_scale_sign(byte: Int32) -> Int32:
    """The sign bits that move the sign of a stored E4M3 scale byte (not a NaN) into the eight
    E2M1 codes of a word of its block."""
    negative = cutlass.select_((byte & 127) == 127, Int32(0), byte >> 7)
    return Int32(Uint32(negative) * Uint32(0x88888888))


class PlpaPrepareBalancedKeys(_HeadStatistics):
    """Packs the key rows of balanced operands for the kernel that takes the key bias in the
    values, ROW_THREADS threads per row. Writes what `PlpaPrepareFittedKeys(group, key_gain,
    fits, balanced=True)` writes, bit for bit.

    With `packed`, the codes and scales go to the slots of the third version of the attention
    kernel instead (what its repacking makes of them, bit for bit): `codes` is the slots as
    words, (H, tiles, PACKED_KV_SLOT / 4), and `scales` gets, per (H, tile), KEY_PARTIALS words
    of (largest scale byte << 16) | sum of the scale bytes. With `wide_qk` as well, the codes
    of a tile are 128-byte swizzled rows (the slots of the attention kernel built with wide_qk)
    instead of 32-byte swizzled panels. Slot t of a KV head holds the keys order[128 t ...] of
    that head (`order`: (H, keys) int32, from PlpaPartitionOrder)."""

    rows_per_cta = ROWS_PER_CTA // ROW_THREADS

    def __init__(
        self,
        group: int,
        key_gain: float,
        fits: tuple[float, ...],
        packed: bool = False,
        wide_qk: bool = False,
    ):
        if wide_qk and not packed:
            raise ValueError("wide_qk requires packed")
        self.group = group
        self.key_gain = key_gain
        self.fits = fits
        self.packed = packed
        self.wide_qk = wide_qk

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        codes: cute.Tensor,
        scales: cute.Tensor,
        order: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        k_mean: cute.Tensor,
        q_center: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        basis: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """The arguments of `PlpaPrepareFittedKeys`."""
        num_rows, num_heads = problem_size
        # Every row of the last 128-row tile gets its scales (zero past the last row).
        blocks = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA * ROW_THREADS
        self.kernel(
            k,
            codes,
            scales,
            order,
            key_bias,
            bias_max,
            k_mean,
            q_center,
            q_max,
            k_max,
            basis,
            num_rows,
            num_heads,
            scale,
        ).launch(grid=[blocks, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        k: cute.Tensor,
        codes: cute.Tensor,
        scales: cute.Tensor,
        order: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        k_mean: cute.Tensor,
        q_center: cute.Tensor,
        q_max: cute.Tensor,
        k_max: cute.Tensor,
        basis: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        scale: Float32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        block, head, _ = cute.arch.block_idx()
        part = lane % ROW_THREADS
        row = block * self.rows_per_cta + lane // ROW_THREADS
        valid = row < num_rows
        smem = utils.SmemAllocator()
        s_mean = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_center = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), byte_alignment=16)
        s_mean[lane] = k_mean[head * HEAD_DIM + lane]
        s_center[lane] = q_center[head * self.group * HEAD_DIM + lane]
        first, second = _pair_rows(smem, basis, head, 1)
        scale_table = smem.allocate_tensor(
            Float32, cute.make_layout((2, 128), stride=(1, 2)), byte_alignment=16
        )
        table_byte = cutlass.select_((lane > 0) & (lane < 127), lane, Int32(1))
        table_scale = _e4m3_scale_value(table_byte)
        scale_table[(0, lane)] = Float32(SF_UNIT) / table_scale
        scale_table[(1, lane)] = table_scale * Float32(1.0 / SF_UNIT)
        cute.arch.sync_threads()
        factor_exponent = _pow2_ceil_exponent(cute.arch.fmax(k_max[head], Float32(1e-30)))
        keys_take = self.keys_take(q_max, _float((127 + factor_exponent) << 23), head, self.group)

        source_row = cutlass.select_(valid, row, num_rows - 1)
        if cutlass.const_expr(self.packed):
            source_row = order[Int64(head) * num_rows + source_row]
        values = _load_row_part(
            k.iterator + (Int64(source_row) * num_heads + head) * HEAD_DIM, part
        )
        centered_pairs = []
        for i in cutlass.range_constexpr(0, ROW_VALUES, 2):
            c = _row_channel(part, i)
            current = (values[i], values[i + 1])
            cross = cute.arch.mul_packed_f32x2((current[1], current[0]), (second[c], second[c + 1]))
            transformed = cute.arch.fma_packed_f32x2(current, (first[c], first[c + 1]), cross)
            centered = cute.arch.add_packed_f32x2(transformed, (-s_mean[c], -s_mean[c + 1]))
            centered_pairs.append(centered)
        centered = _flat(centered_pairs)
        rotated = _hadamard_row_part(centered, part)
        first_peaks = tuple(_max_abs(rotated[j::2]) for j in range(2))
        row_peak = _row_max(cute.arch.fmax(first_peaks[0], first_peaks[1]))
        row_exponent = _pow2_ceil_exponent(cute.arch.fmax(row_peak, Float32(1e-30)))
        to_operand = _float((127 - row_exponent - keys_take - 1) << 23)
        to_stored = _float((127 + row_exponent - factor_exponent) << 23)
        operand = _times(rotated, to_operand)
        codes0, codes1, bytes0, bytes1 = [], [], [], []
        # After the balanced reordering block 2 * part + j holds slots j, j + 2, ..., j + 30.
        for j in cutlass.range_constexpr(2):
            block_values = [operand[2 * m + j] for m in range(SF_VEC)]
            low0, high0, scale0, decoded = _fit_block_codes(
                block_values,
                self.fits,
                scale_table,
                _abs(first_peaks[j] * to_operand),
                True,
            )
            rest = _plus_times(block_values, decoded, Float32(-1.0))
            second_values = _plus_times(block_values, rest, Float32(self.key_gain))
            low1, high1, scale1, _ = _fit_block_codes(
                second_values,
                self.fits,
                scale_table,
                _max_abs(second_values),
                False,
            )
            codes0 += [low0, high0]
            codes1 += [low1, high1]
            stored_scales = _e4m3_pair(scale0 * to_stored, scale1 * to_stored)
            bytes0.append(stored_scales & 255)
            bytes1.append(stored_scales >> 8)
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        in_tile = row % ROWS_PER_CTA
        tile = row // ROWS_PER_CTA
        slot = Int64(head) * tiles + tile
        # Scale words as in PlpaPrepareBalancedQueries.
        odd = (part & 1) == 1
        atom = cutlass.select_(odd, 2 + part // 2, part // 2)
        sf_word = (in_tile % 32) * 4 + in_tile // 32 + atom * ROWS_PER_CTA
        if cutlass.const_expr(self.packed):
            # The codes of a row go to its tile's 32-byte swizzled panels, or with wide_qk to
            # its 128-byte swizzled row; the sign of each scale goes into its block's codes and
            # rows past the last one are zero.
            base = slot * (PACKED_KV_SLOT // 4)
            if cutlass.const_expr(self.wide_qk):
                row_base = base + in_tile * (HEAD_DIM // 4)
                swizzle = in_tile & 7
                offset0 = row_base + (part ^ swizzle) * 4
                offset1 = row_base + ((part + 4) ^ swizzle) * 4
            else:
                offset0 = (
                    base
                    + (part // 2) * 1024
                    + in_tile * 8
                    + ((part & 1) ^ ((in_tile >> 2) & 1)) * 4
                )
                offset1 = offset0 + 2048
            for j in cutlass.range_constexpr(4):
                code0 = codes0[j] ^ _fold_scale_sign(bytes0[j // 2])
                code1 = codes1[j] ^ _fold_scale_sign(bytes1[j // 2])
                codes0[j] = cutlass.select_(valid, code0, Int32(0))
                codes1[j] = cutlass.select_(valid, code1, Int32(0))
            _store_words(codes.iterator + offset0, codes0)
            _store_words(codes.iterator + offset1, codes1)
            for j in cutlass.range_constexpr(2):
                bytes0[j] = cutlass.select_(valid, _scale_magnitude(bytes0[j]), Int32(0))
                bytes1[j] = cutlass.select_(valid, _scale_magnitude(bytes1[j]), Int32(0))
        else:
            if valid:
                dst = codes.iterator + (Int64(row) * num_heads + head) * (HEAD_DIM // 4)
                _store_words(dst + part * 4, codes0)
                _store_words(dst + HEAD_DIM // 8 + part * 4, codes1)
        mine0 = bytes0[0] | (bytes0[1] << 8)
        mine1 = bytes1[0] | (bytes1[1] << 8)
        other0 = cute.arch.shuffle_sync_bfly(mine0, offset=1)
        other1 = cute.arch.shuffle_sync_bfly(mine1, offset=1)
        word = cutlass.select_(odd, other1 | (mine1 << 16), mine0 | (other0 << 16))
        if cutlass.const_expr(self.packed):
            codes[base + PACKED_K_SCALES // 4 + sf_word] = word
            local_peak = max(max(bytes0[0], bytes0[1]), max(bytes1[0], bytes1[1]))
            local_sum = bytes0[0] + bytes0[1] + bytes1[0] + bytes1[1]
            peak = cute.arch.warp_redux_sync(local_peak, "max")
            total = cute.arch.warp_redux_sync(local_sum, "add")
            if lane % 32 == 0:
                scales[slot * KEY_PARTIALS + in_tile // (ROWS_PER_CTA // KEY_PARTIALS)] = (
                    peak << 16
                ) | total
        else:
            scales[slot * (ROWS_PER_CTA * 4) + sf_word] = cutlass.select_(valid, word, Int32(0))


# Octaves below a K/V head's strongest weight factor at which its keys are split into groups: the
# kernel visits the groups in this order, the strongest first, and the keys of a group in order.
KEY_GROUP_OCTAVES = (0.03, 6.0, 12.0)
PARTITION_ROWS = 256
PARTITION_WARPS = PARTITION_ROWS // 32


class PlpaPartitionCounts:
    """Stable partition of the keys of every KV head into KEY_GROUP_OCTAVES + 1 groups by the
    distance of their projection from the strongest one (first pass). One CTA per
    PARTITION_ROWS keys: every key's group, its rank among the keys of its group inside the
    CTA (`ranks`: group << 16 | rank), its weight factor (`gains`, (keys, KV heads)) and the
    CTA's group sizes (`counts`: three sizes in nine bits each, the last group is the rest).
    `ends` holds the strongest projection and the factor of the weights per KV head and, behind
    the per-CTA ends, the projections."""

    @cute.jit
    def __call__(
        self,
        ends: cute.Tensor,
        counts: cute.Tensor,
        ranks: cute.Tensor,
        gains: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        ctas: Int32,
        blocks: Int32,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(ends, counts, ranks, gains, num_rows, num_heads, ctas, blocks, scale).launch(
            grid=[blocks, num_heads, 1], block=[PARTITION_ROWS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        ends: cute.Tensor,
        counts: cute.Tensor,
        ranks: cute.Tensor,
        gains: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        ctas: Int32,
        blocks: Int32,
        scale: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, head, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = tid // 32
        row = block * PARTITION_ROWS + tid
        inside = row < num_rows
        source = cutlass.select_(inside, row, Int32(0))
        top = ends[Int64(head) * ctas * 2]
        fit_scale = ends[Int64(head) * ctas * 2 + 1]
        raw = ends[Int64(num_heads) * ctas * 2 + Int64(head) * num_rows + source]
        diff = cutlass.select_(inside, top - raw, Float32(math.inf))
        gap = diff * scale
        edges = [Float32(octaves * math.log(2.0)) for octaves in KEY_GROUP_OCTAVES]
        group = Int32(0)
        for c in cutlass.range_constexpr(len(edges)):
            group = group + cutlass.select_(gap >= edges[c], Int32(1), Int32(0))
        if inside:
            gains[Int64(row) * num_heads + head] = cute.math.exp(-diff * fit_scale)
        smem = utils.SmemAllocator()
        s_sizes = smem.allocate_tensor(
            Int32, cute.make_layout(len(edges) * PARTITION_WARPS), byte_alignment=16
        )
        lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
        earlier = []
        for c in cutlass.range_constexpr(len(edges)):
            members = cute.arch.vote_ballot_sync(group == c)
            earlier.append(Int32(cute.arch.popc(members & lane_mask)))
            if lane == 0:
                s_sizes[c * PARTITION_WARPS + warp] = Int32(cute.arch.popc(members))
        cute.arch.sync_threads()
        sizes = []
        for c in cutlass.range_constexpr(len(edges)):
            total = Int32(0)
            for w in cutlass.range_constexpr(PARTITION_WARPS):
                size = s_sizes[c * PARTITION_WARPS + w]
                earlier[c] = earlier[c] + cutlass.select_(w < warp, size, Int32(0))
                total = total + size
            sizes.append(total)
        rank = tid - earlier[0] - earlier[1] - earlier[2]
        for c in cutlass.range_constexpr(len(edges) - 1, -1, -1):
            rank = cutlass.select_(group == c, earlier[c], rank)
        if inside:
            ranks[Int64(head) * num_rows + row] = (group << 16) + rank
        if tid == 0:
            counts[Int64(head) * blocks + block] = sizes[0] + (sizes[1] << 9) + (sizes[2] << 18)


class PlpaPartitionOrder:
    """Second pass of the partition of PlpaPartitionCounts: `order[head][position] = key`, the
    keys of the first group, then those of the second, and so on, each in key order."""

    @cute.jit
    def __call__(
        self,
        counts: cute.Tensor,
        ranks: cute.Tensor,
        order: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(counts, ranks, order, num_rows, blocks).launch(
            grid=[blocks, num_heads, 1], block=[PARTITION_ROWS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        counts: cute.Tensor,
        ranks: cute.Tensor,
        order: cute.Tensor,
        num_rows: Int32,
        blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, head, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = tid // 32
        smem = utils.SmemAllocator()
        s_sums = smem.allocate_tensor(
            Int32, cute.make_layout(6 * PARTITION_WARPS), byte_alignment=16
        )
        # Per group: its size over all CTAs and over the CTAs before this one.
        totals = [Int32(0), Int32(0), Int32(0)]
        before = [Int32(0), Int32(0), Int32(0)]
        for first in cutlass.range(0, blocks, PARTITION_ROWS, unroll=1):
            index = first + tid
            sizes = counts[Int64(head) * blocks + cutlass.select_(index < blocks, index, Int32(0))]
            sizes = cutlass.select_(index < blocks, sizes, Int32(0))
            for c in cutlass.range_constexpr(3):
                size = (sizes >> (9 * c)) & 511
                totals[c] = totals[c] + size
                before[c] = before[c] + cutlass.select_(index < block, size, Int32(0))
        for c in cutlass.range_constexpr(3):
            totals[c] = cute.arch.warp_redux_sync(totals[c], "add")
            before[c] = cute.arch.warp_redux_sync(before[c], "add")
            if lane == 0:
                s_sums[(2 * c) * PARTITION_WARPS + warp] = totals[c]
                s_sums[(2 * c + 1) * PARTITION_WARPS + warp] = before[c]
        cute.arch.sync_threads()
        for c in cutlass.range_constexpr(3):
            totals[c] = Int32(0)
            before[c] = Int32(0)
            for w in cutlass.range_constexpr(PARTITION_WARPS):
                totals[c] = totals[c] + s_sums[(2 * c) * PARTITION_WARPS + w]
                before[c] = before[c] + s_sums[(2 * c + 1) * PARTITION_WARPS + w]
        row = block * PARTITION_ROWS + tid
        if row < num_rows:
            descriptor = ranks[Int64(head) * num_rows + row]
            group = descriptor >> 16
            start = totals[0] + totals[1] + totals[2] + block * PARTITION_ROWS
            start = start - before[0] - before[1] - before[2]
            start = cutlass.select_(group == 2, totals[0] + totals[1] + before[2], start)
            start = cutlass.select_(group == 1, totals[0] + before[1], start)
            start = cutlass.select_(group == 0, before[0], start)
            order[Int64(head) * num_rows + start + (descriptor & 65535)] = row


class PlpaPrepareWeightedLargest:
    """Per KV head and channel, raises the value scale (FP32 (H, 128), set to its floor
    beforehand) to the largest magnitude of the values times their key's weight factor
    exp(bias - largest bias). One CTA per ROWS_PER_CTA keys: thread t reads the
    LARGEST_CHANNELS channels from (t % 16) * LARGEST_CHANNELS on of LARGEST_ROWS keys, and
    every thread computes one key's weight factor. With `gains_ready`, `key_bias` holds the
    weight factors themselves."""

    def __init__(self, gains_ready=False):
        self.gains_ready = gains_ready

    @cute.jit
    def __call__(
        self,
        v: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        stream: cuda.CUstream,
    ):
        num_rows, num_heads = problem_size
        chunks = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(v, key_bias, bias_max, v_scale, num_rows, num_heads).launch(
            grid=[chunks, num_heads, 1], block=[ROWS_PER_CTA, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        chunk, head, _ = cute.arch.block_idx()
        groups = HEAD_DIM // LARGEST_CHANNELS
        group = lane % groups
        first = chunk * ROWS_PER_CTA
        last = first + ROWS_PER_CTA
        last = cutlass.select_(last > num_rows, num_rows, last)
        smem = utils.SmemAllocator()
        s_weight = smem.allocate_tensor(Float32, cute.make_layout(ROWS_PER_CTA), byte_alignment=16)
        s_largest = smem.allocate_tensor(
            Float32, cute.make_layout(ROWS_PER_CTA // 32 * HEAD_DIM), byte_alignment=16
        )
        # Rows past the last one weigh nothing (their values are those of the last row).
        row = cutlass.select_(first + lane < last, first + lane, last - 1)
        weight = key_bias[Int64(row) * num_heads + head]
        if cutlass.const_expr(not self.gains_ready):
            weight = cute.math.exp(weight - bias_max[head])
        s_weight[lane] = cutlass.select_(first + lane < last, weight, Float32(0.0))
        cute.arch.sync_threads()
        # Every load of the thread in flight at once.
        own = lane // groups * LARGEST_ROWS
        loaded = []
        for j in cutlass.range_constexpr(LARGEST_ROWS):
            row = cutlass.select_(first + own + j < last, first + own + j, last - 1)
            r_in = cute.make_rmem_tensor(LARGEST_CHANNELS, cutlass.BFloat16)
            r_in.store(
                _gmem(
                    v.iterator
                    + (Int64(row) * num_heads + head) * HEAD_DIM
                    + group * LARGEST_CHANNELS,
                    cutlass.BFloat16,
                    LARGEST_CHANNELS,
                ).load()
            )
            loaded.append(r_in)
        largest = [Float32(0.0)] * LARGEST_CHANNELS
        for j in cutlass.range_constexpr(LARGEST_ROWS):
            weight = s_weight[own + j]
            for c in cutlass.range_constexpr(LARGEST_CHANNELS):
                largest[c] = cute.arch.fmax(largest[c], _abs(Float32(loaded[j][c]) * weight))
        # The two threads of a warp with the same channels, then the warps.
        for c in cutlass.range_constexpr(LARGEST_CHANNELS):
            largest[c] = cute.arch.fmax(
                largest[c], cute.arch.shuffle_sync_bfly(largest[c], offset=groups)
            )
        if lane % 32 < groups:
            for c in cutlass.range_constexpr(LARGEST_CHANNELS):
                s_largest[lane // 32 * HEAD_DIM + group * LARGEST_CHANNELS + c] = largest[c]
        cute.arch.sync_threads()
        total = Float32(0.0)
        for warp in cutlass.range_constexpr(ROWS_PER_CTA // 32):
            total = cute.arch.fmax(total, s_largest[warp * HEAD_DIM + lane])
        cute.arch.atomic_fmax(v_scale.iterator + head * HEAD_DIM + lane, total)


class PlpaPrepareValueTiles:
    """Value tiles of the kernel that takes the key bias in the values: per KV head and
    128-key tile, HEAD_DIM + SUM_ROWS rows of 128 E4M3 bytes. Row c < HEAD_DIM is channel c of
    the tile's keys, each times its key's weight factor, as v * factor / v_scale * 448; rows
    HEAD_DIM and HEAD_DIM + 1 are the two digits of 448 * factor; the others are zero. Keys
    behind the last one are zero in every row. One thread per row. With `gains_ready`,
    `key_bias` holds the weight factors themselves."""

    threads = 160
    # Each CTA writes the keys of one of `parts` equal shares of a tile.
    parts = 4

    def __init__(self, gains_ready=False):
        self.gains_ready = gains_ready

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
            grid=[tiles * self.parts, num_heads, 1], block=[self.threads, 1, 1], stream=stream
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
        block, head, _ = cute.arch.block_idx()
        tile = block // self.parts
        share = ROWS_PER_CTA // self.parts
        first_key = tile * ROWS_PER_CTA + block % self.parts * share
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        smem = utils.SmemAllocator()
        s_gain = smem.allocate_tensor(Float32, cute.make_layout(share), byte_alignment=16)
        if lane < share:
            key = first_key + lane
            source = cutlass.select_(key < num_rows, key, num_rows - 1)
            gain = key_bias[source * num_heads + head]
            if cutlass.const_expr(not self.gains_ready):
                gain = cute.math.exp(gain - bias_max[head])
            s_gain[lane] = cutlass.select_(key < num_rows, gain, Float32(0.0))
        cute.arch.sync_threads()
        rows = HEAD_DIM + SUM_ROWS
        dst = v8.iterator + (
            ((head * rows + lane) * tiles + tile) * (ROWS_PER_CTA // 4)
            + block % self.parts * (share // 4)
        )
        if lane < HEAD_DIM:
            to_units = Float32(V8_SCALE) / v_scale[head * HEAD_DIM + lane]
            units = []
            for j in cutlass.range_constexpr(share):
                key = first_key + j
                source = cutlass.select_(key < num_rows, key, num_rows - 1)
                value = Float32(v[(source * num_heads + head) * HEAD_DIM + lane])
                # A key behind the last one is a positive zero whatever the sign of the value.
                value = cutlass.select_(key < num_rows, value, Float32(0.0))
                units.append(value * s_gain[j] * to_units)
            _store_words(
                dst,
                [
                    _e4m3_word(units[j], units[j + 1], units[j + 2], units[j + 3])
                    for j in range(0, share, 4)
                ],
            )
        elif lane < rows:
            second = lane == HEAD_DIM + 1
            digits = lane < HEAD_DIM + 2
            bytes_ = []
            for j in cutlass.range_constexpr(share):
                target = s_gain[j] * Float32(V8_SCALE)
                byte0, value0 = _e4m3_digit(target)
                byte1, _ = _e4m3_digit(target - value0)
                byte = cutlass.select_(second, byte1, byte0)
                bytes_.append(cutlass.select_(digits, byte, Int32(0)))
            _store_words(dst, _words(bytes_))


@cute.struct
class _ValueTileStorage:
    ready: cutlass.Int64
    gain: cute.struct.MemRange[Float32, ROWS_PER_CTA]
    to_units: cute.struct.MemRange[Float32, HEAD_DIM]
    data: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, ROWS_PER_CTA * HEAD_DIM], 1024]
    encoded: cute.struct.Align[
        cute.struct.MemRange[cutlass.Uint8, PACKED_V_ROWS * ROWS_PER_CTA], 16
    ]


def _bf16_pair_values(packed):
    """The two BF16 values of a 32-bit word as FP32, the low one first."""
    return (_float(Int32(packed << 16)), _float(Int32(packed & Uint32(0xFFFF0000))))


def _zero_e4m3_nans(word):
    """A word of four E4M3 bytes with its NaNs (0x7F and 0xFF) replaced by zero."""
    word = Uint32(word)
    invalid = ((word & Uint32(0x7F7F7F7F)) + Uint32(0x01010101)) & Uint32(0x80808080)
    return word & ~((invalid >> 7) * Uint32(0xFF))


def _value_fragment(low_rows, high_rows, gain0, gain1, scale0, scale1):
    """Four E4M3 bytes of the value tiles: two channels (to-unit factors `scale0`, `scale1`) of
    two keys (weight factors `gain0`, `gain1`), each key's two BF16 values in one word."""
    low = cute.arch.mul_packed_f32x2(_bf16_pair_values(low_rows), (gain0, gain0))
    high = cute.arch.mul_packed_f32x2(_bf16_pair_values(high_rows), (gain1, gain1))
    first = cute.arch.mul_packed_f32x2(low, (scale0, scale1))
    second = cute.arch.mul_packed_f32x2(high, (scale0, scale1))
    return _zero_e4m3_nans(_e4m3_word(first[0], first[1], second[0], second[1]))


class PlpaPreparePackedValueTiles:
    """The value rows of the slots of the third version of the attention kernel, and the key
    bound word of every slot: what its repacking makes of the tiles of `PlpaPrepareValueTiles`
    and of the key scales, bit for bit. Slot t of a KV head holds the keys order[128 t ...] of
    that head (`order`: (H, keys) int32, from PlpaPartitionOrder), and `key_bias` their weight
    factors. One CTA per (KV head, 128-key tile) gathers the tile's BF16 value rows into shared
    memory, encodes them from there and stores its PACKED_V_ROWS rows of 128 bytes (128-byte
    swizzled) in bulk."""

    threads = 256

    @cute.jit
    def __call__(
        self,
        v: cute.Tensor,
        packed: cute.Tensor,
        key_partials: cute.Tensor,
        order: cute.Tensor,
        bound: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        problem_size: tuple[Int32, Int32],
        first_bound: Int32,
        stream: cuda.CUstream,
    ):
        """v: BF16 (S, H, 128); packed: the slots as words (H, tiles, PACKED_KV_SLOT / 4);
        key_partials: (H, tiles, KEY_PARTIALS) words of `PlpaPrepareBalancedKeys(packed=True)`;
        bound: Int32, the words of the (H, tiles) slots from index `first_bound` on."""
        num_rows, num_heads = problem_size
        tile_shape = (ROWS_PER_CTA, HEAD_DIM)
        smem_layout = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16),
            tile_shape,
            (0, 1),
        )
        gmem = cute.make_tensor(
            v.iterator,
            cute.make_layout(
                (num_rows, HEAD_DIM, num_heads), stride=(num_heads * HEAD_DIM, 1, HEAD_DIM)
            ),
        )
        atom, tiled = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gmem, smem_layout, tile_shape
        )
        tiles = (num_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(
            v,
            atom,
            tiled,
            smem_layout,
            packed,
            key_partials,
            order,
            bound,
            key_bias,
            bias_max,
            v_scale,
            num_rows,
            num_heads,
            tiles,
            first_bound,
        ).launch(grid=[tiles, num_heads, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        v: cute.Tensor,
        load_atom: cute.CopyAtom,
        tiled: cute.Tensor,
        smem_layout: cute.ComposedLayout,
        packed: cute.Tensor,
        key_partials: cute.Tensor,
        order: cute.Tensor,
        bound: cute.Tensor,
        key_bias: cute.Tensor,
        bias_max: cute.Tensor,
        v_scale: cute.Tensor,
        num_rows: Int32,
        num_heads: Int32,
        tiles: Int32,
        first_bound: Int32,
    ):
        tile, head, _ = cute.arch.block_idx()
        slot = Int64(head) * tiles + tile
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = tid % 32
        storage = utils.SmemAllocator().allocate(_ValueTileStorage)
        data = storage.data.data_ptr()
        encoded = storage.encoded.data_ptr()
        gain = storage.gain.get_tensor(cute.make_layout(ROWS_PER_CTA))
        to_units = storage.to_units.get_tensor(cute.make_layout(HEAD_DIM))
        out_bytes = storage.encoded.get_tensor(cute.make_layout(PACKED_V_ROWS * ROWS_PER_CTA))
        # Gather each BF16 key row in aligned 16-byte vectors into its destination tile.
        for j in cutlass.range_constexpr(ROWS_PER_CTA * HEAD_DIM // (8 * self.threads)):
            vec = tid + j * self.threads
            r = vec // (HEAD_DIM // 8)
            c = (vec % (HEAD_DIM // 8)) * 8
            row = tile * ROWS_PER_CTA + r
            source = order[Int64(head) * num_rows + min(row, num_rows - 1)]
            at = cute.crd2idx((r, c), smem_layout.outer) * 2
            at = at ^ (((at >> 7) & 7) << 4)
            dst = cute.make_ptr(
                cutlass.BFloat16, Int32(data.toint()) + at, cute.AddressSpace.smem, assumed_align=16
            )
            vector = _gmem(
                v.iterator + (Int64(source) * num_heads + head) * HEAD_DIM + c, cutlass.BFloat16, 8
            )
            value_segment = cute.make_tensor(dst, cute.make_layout(8))
            if row < num_rows:
                value_segment.store(vector.load())
            else:
                value_segment.fill(cutlass.BFloat16(0.0))
        if warp == 0:
            # The key bound of the tile: its largest scale byte above a rank among the tiles
            # of its head (the quantized sum of its scale bytes for these tile counts).
            partial = Int32(0)
            if lane < KEY_PARTIALS:
                partial = key_partials[slot * KEY_PARTIALS + lane]
            peak = cute.arch.warp_redux_sync(partial >> 16, "max")
            total = cute.arch.warp_redux_sync(partial & 0xFFFF, "add")
            if lane == 0:
                lower = Int32(0xFFFFFF) - tile
                if 16 <= tiles and tiles <= 128:
                    lower = ((total >> 2) << 8) | (255 - tile)
                bound[first_bound + slot] = (peak << 24) | lower
        if tid < ROWS_PER_CTA:
            row = tile * ROWS_PER_CTA + tid
            weight = Float32(0.0)
            if row < num_rows:
                source = order[Int64(head) * num_rows + row]
                weight = key_bias[Int64(source) * num_heads + head]
            gain[tid] = weight
            to_units[tid] = Float32(V8_SCALE) / v_scale[head * HEAD_DIM + tid]
            # Rows HEAD_DIM and HEAD_DIM + 1: the two digits of the key's weight factor.
            target = weight * Float32(V8_SCALE)
            first, decoded = _e4m3_digit(target)
            second, _ = _e4m3_digit(target - decoded)
            vec = tid // 16
            byte = tid % 16
            first_offset = HEAD_DIM * ROWS_PER_CTA + 16 * vec + byte
            second_offset = (HEAD_DIM + 1) * ROWS_PER_CTA + 16 * (vec ^ 1) + byte
            out_bytes[first_offset] = cutlass.Uint8(_zero_e4m3_nans(first))
            out_bytes[second_offset] = cutlass.Uint8(_zero_e4m3_nans(second))
        # The rows behind the digits are zero (a swizzle only permutes them): a word each.
        if tid < (PACKED_V_ROWS - HEAD_DIM - 2) * ROWS_PER_CTA // 4:
            zero_words = cute.make_tensor(
                cute.recast_ptr(encoded, dtype=Uint32),
                cute.make_layout(PACKED_V_ROWS * ROWS_PER_CTA // 4),
            )
            zero_words[(HEAD_DIM + 2) * ROWS_PER_CTA // 4 + tid] = Uint32(0)

        cute.arch.sync_threads()
        # Warp w encodes channels 16 w .. 16 w + 15, 16 keys at a time: a matrix load gives
        # each thread two channels of two keys for each of two 8-channel segments, a matrix
        # store transposes them to 16 keys of 16 channel rows.
        pair_channel = warp * 16 + (lane % 4) * 2
        units0, units1 = to_units[pair_channel], to_units[pair_channel + 1]
        units2, units3 = to_units[pair_channel + 8], to_units[pair_channel + 9]
        # Lanes 0 to 15 give the row addresses of the first segment, lanes 16 to 31 those of
        # the second one.
        address_column = warp * 16 + (lane // 16) * 8
        store_channel = warp * 16 + lane % 16
        for vec in cutlass.range_constexpr(ROWS_PER_CTA // 16):
            address_row = vec * 16 + lane % 16
            input_index = cute.crd2idx((address_row, address_column), smem_layout.outer)
            input_byte = Int32(input_index) * 2
            input_byte = input_byte ^ (((input_byte >> 7) & 7) << 4)
            source = Int32(data.toint()) + input_byte
            low0, high0, low1, high1 = cute.arch.inline_ptx(
                "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 "
                "{{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                write_only_types=[Uint32] * 4,
                read_only_args=[source],
            )
            row0 = vec * 16 + lane // 4
            row1 = row0 + 8
            gain0, gain1 = gain[row0], gain[row1]
            fp8_0 = _value_fragment(low0, high0, gain0, gain1, units0, units1)
            fp8_1 = _value_fragment(low1, high1, gain0, gain1, units2, units3)
            # Lanes 0 to 7 give the addresses of the first eight channel rows, lanes 8 to 15
            # those of the next eight.
            target = (
                Int32(encoded.toint())
                + store_channel * ROWS_PER_CTA
                + 16 * (vec ^ (store_channel % 8))
            )
            cute.arch.inline_ptx(
                "stmatrix.sync.aligned.m16n8.x2.trans.shared::cta.b8 [{$r0}], {{$r1}, {$r2}};",
                read_only_args=[target, fp8_0, fp8_1],
            )
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()
        if tid == 0:
            offset = slot * (PACKED_KV_SLOT // 4) + PACKED_V_OFFSET // 4
            out = packed.iterator + cute.assume(offset, divby=4)
            cute.arch.inline_ptx(
                "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
                read_only_args=[
                    Int64(out.toint()),
                    Int32(encoded.toint()),
                    Int32(PACKED_V_ROWS * ROWS_PER_CTA),
                ],
            )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=False)
