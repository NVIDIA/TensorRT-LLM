# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# ruff: noqa: I001, E501, F841, E712, E741

"""Third version of the PLPA attention kernel (Blackwell). It computes what the second version
(fmha_plpa_v2.py) computes for paired inputs with P and V in E4M3 and the key bias in the values;
the other variants described below are carried over from the second version and are not
launched in this one.

What differs from the second version for those inputs:

- K and V come from per (batch, KV head, 128-key tile) slots that `launch_pack_kv` (end of
  this file) fills before the launch: the key codes with the sign of each scale folded in, the
  scale magnitudes, and the first 136 value rows. V uses 128-byte swizzled rows; K uses 32-byte
  swizzled panels, or 128-byte swizzled rows with wide_qk. One bulk copy
  loads a slot; K and V tiles share one ring of slots.
- With `kv_multicast`, the two CTAs of a cluster work on consecutive work tiles of the same KV
  head and the first CTA loads every slot into both.
- The Q scale factors and row multipliers must be non-negative and finite (as the producers
  in fmha_plpa.py make them): the kernel applies them as they are.
- A warp whose rows have bounded scores (from the Q scale sums, the largest K scale of the KV
  head and |q_mult|) keeps its row reference in E4M3-code units and forms each weight code as
  an affine function of the score, rounded to nearest; other warps take the general path.
  Weights whose codes fall below the E4M3 subnormal range may be truncated on both paths.

The rest of this docstring describes the second version.

Full attention for head_dim 128 with both products on NVFP4 tensor cores.

Per query row r of query head h and key j, over consecutive 128-key tiles:

    score[r, j] = mma(q4, k4)[r, j] * q_mult[r] + k_bias[h, j]
    exact[r, j] = dot(q[r], k[j]) * scale - q_shift[r]        (the n largest scores of the tile)
    p[r, j]     = exp(score[r, j] - m[r]),  m = running maximum of the scores left in P
    w[r, j]     = exp(min(exact[r, j] - m[r], 60)), rounded to BF16
    out[r]      = sum_j P4[r, j] * V4[:, j] + sum_exact w[r, j] * v_unit[j]
    answer[r]   = out[r] / den[r] * v_scale

Q4, K4 and V4 arrive packed (E2M1 codes, one E4M3 scale per 16 elements, scales stored times
2688). P4 is the tile's probabilities packed the same way inside the kernel, with the n exact
keys removed. v_unit is v / v_scale as BF16 rows. n is fixed at compile time.

The paired variant (compile time, n = 0) carries every operand as two NVFP4 blocks that sit
side by side along the contracted dimension, so that one product of twice the width computes
x0 * y0 + x1 * y1:

    left operands (Q, P):   x0 = NVFP4(3/4 x),  x1 = NVFP4(x - x0)
    right operands (K, V):  y0 = NVFP4(y),      y1 = NVFP4(y + g (y - y0))

with g = 3 for V and g = 2.75 for K.

Q4 and K4 are then 256 codes per row and V4 is 256 codes per channel per 128-key tile
(y0 of the tile's keys, then y1); the kernel packs both blocks of P.

The paired variant with P and V in E4M3 forms its weights without an exponential: with
u = log2(256 p), the weight is 2^floor(u) * (1 + frac(u)) rounded to E4M3, and den is the sum
of those E4M3 weights, so the answer is an exact weighted mean of the stored value rows. Its q_mult is an integer: mma(q4, k4)[r, j] * q_mult[r]
is the score (before the bias) in steps of 1 / 1024 of a factor of two of the weight, so one
multiply-add per score gives u.

Warp roles: two softmax warpgroups (one per 128-row half of the 256-row CTA tile) turn scores
into packed P; the correction warpgroup rescales the PV accumulators and the row sums when a
row's reference moves, and normalizes and stores the result of a work tile; one warp issues every tensor-core product; one warp drives the TMA loads of the packed
operands and one those of the k_bias tiles and of the original K and V tiles. In this
version each softmax stage has its own product warp, which issues that stage's QK and PV
products and copies its Q and K scale factors to tensor memory; the bias tile is loaded with
its K tile. The two stages share one score tile in tensor memory, written by their QK products
in turn, and one set of scale-factor columns; P of a stage has columns of its own. The PV
product is 144 columns wide: behind the 128 value channels its B operand reads a block of
ones, so the 16 columns behind a stage's accumulator take the row sums of P (den).

Shared memory besides the packed operand stages: the CTA's 256 original query rows (each copied
by the correction thread that owns the row), the current tiles of original K rows and of
v_unit rows, and a few k_bias tiles.

Tensor memory (512 columns): QK accumulators S0 [0, 128) and S1 [128, 256), PV accumulators
O0 [256, 384) and O1 [384, 512). Everything else lives inside the S region of the other
stage, which that stage has already copied to registers:

    stage 0 (inside S1)   stage 1 (inside S0)   contents
    [160, 176)            [32, 48)              P codes, 128 FP4 per row
    [176, 184)            [48, 56)              P scale factors
    [184, 192)            [56, 64)              V scale factors
    [224, 240)            [96, 112)             Q and K scale factors
    paired variant:
    [160, 192)            [32, 64)              P codes, 256 FP4 per row
    [192, 208)            [64, 80)              P scale factors
    [208, 224)            [80, 96)              V scale factors
    [224, 256)            [96, 128)             Q and K scale factors
    row vector of stage 0 at [0, 4), of stage 1 at [128, 132): previous and new row maximum
    and the in-tile indices of the exact keys (row sum and maximum after the last tile)

The paired variant with FP8 P and V keeps the P bytes of a stage inside that stage's own S
region instead (stage 0 at [32, 64), stage 1 at [160, 192)): a softmax warpgroup stores the P
of a tile right after it has copied the scores of the next tile to registers. The QK products
of a stage then wait for nothing of the other stage but its scale-factor columns.
"""

import math
from dataclasses import replace
from typing import Tuple

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.typing import Int32, Int64, Float32

from ...helpers import fmha_helpers as fmha_utils

LOG2_E = 1.4426950408889634
# Stored scale factor = true scale factor * 2688, so each NVFP4 product carries 2688^2.
SF_UNIT = 2688.0
MMA_UNIT = SF_UNIT * SF_UNIT
# FP8 PV: P is stored as E4M3 of p * P8_SCALE (p <= 1, and 256 is the largest power of two
# inside the E4M3 range) and V as E4M3 of v / v_scale * V8_SCALE.
P8_SCALE = 256.0
LOG2_P8_SCALE = 8.0
# Weights without an exponential: a row's tensor-core score times its integer multiplier is the
# score in steps of 1 / SCORE_STEPS of a factor of two of the weight. STEP is one step as an
# FP32 subnormal, where a number of steps is its own bit pattern.
# Columns behind a PV accumulator that take the row sums of P.
SUM_COLS = 16
SCORE_STEPS = 1024.0
STEP = 2.0**-149
# Steps of the weight P8_SCALE as FP16 bits (exponent bias 15), plus half of the 128 steps
# between E4M3 values so that dropping the low seven bits rounds to nearest.
STEPS_OF_P8_SCALE = (LOG2_P8_SCALE + 15.0) * SCORE_STEPS + 64.0
# A number of steps times these two factors, one after the other, is the same quantity in
# the units of the scores (their product is beyond FP32).
STEPS_TO_NORMAL = 2.0**100
NORMAL_TO_SCORE = 1.0 / (LOG2_E * SCORE_STEPS * STEP * STEPS_TO_NORMAL)
V8_SCALE = 448.0
# FP8 P: which key pairs of every 16 take exp2 as a polynomial on the FP pipe (within 1e-4)
# instead of the exp2 instruction. Measured choices: the time depends on the positions,
# not only on their number.
EXP2_POLY_PAIRS = (0, 1, 2, 8, 9, 10)
EXP2_POLY_PAIRS_SCORE_ONLY = (1, 2, 5, 10, 12)
# Width of the BF16 product that adds the bias to the scores.
SEED_WIDTH = 16
SF_VEC = 16
TILE = 128
PARTIAL_ROW_PITCH = 136
PACKED_QUERY_ROWS_PER_HEAD = 32
PACKED_K_BYTES = 16384
PACKED_V_OFFSET = PACKED_K_BYTES + 2048
PACKED_KV_SLOT = PACKED_V_OFFSET + 136 * TILE
# The row maximum tracks the scores that stay in P, so an exact score may exceed it. Its
# weight exp(exact - maximum) is capped at exp(EXACT_LOGIT_CAP) so that the PV accumulator,
# which also carries MMA_UNIT, stays finite in FP32.
EXACT_LOGIT_CAP = 60.0
# Distance (in units of the scores) from a row's largest score to the reference its
# probabilities are taken against, at the time the reference moves.
ROW_REFERENCE_MARGIN = 2.0
# The same with FP8 P: two octaves, so that the probability of the score that moved the
# reference is exactly 1/4, which E4M3 stores without rounding.
ROW_REFERENCE_MARGIN_FP8 = 2.0 * 0.6931471805599453
ROW_HEADROOM_OCTAVES = 2.75
# An E4M3 weight code is affine in the score: the weight is exact where the score falls on an
# octave edge of the row's reference and up to 6% high in between. The rows of a tile put their
# references at this many places inside an octave, so that this error is not the same function
# of the score in every row: one E4M3 code (an eighth of an octave) apart, which keeps the code
# of a row's peak exact, from 3/8 of an octave below ROW_HEADROOM_OCTAVES upwards.
ROW_REFERENCE_PHASES = 8
ROW_REFERENCE_MARGIN_SPLIT = ROW_HEADROOM_OCTAVES * 0.6931471805599453
LOG2_P8_SCALE_SPLIT = 8.75
# Added (negated) to a score to take it out of P; exp2 of it is 0 and it cannot be reached by
# a finite score of the kernel's inputs.
REMOVED_SCORE = 1.0e30
# Row pitch (BF16 elements) of the original K, V and Q rows in shared memory. Threads of a
# warp read the same columns of different rows; 272 B puts consecutive rows 4 banks apart,
# where 256 B would put every row on the same bank.
ORIG_PITCH = 136
# Paired variant: the first block of a left operand holds this share of the value.
PAIR_FIRST_SHARE = 0.75
LOG2_PAIR_FIRST_SHARE = math.log2(PAIR_FIRST_SHARE)
# Largest magnitude of a factor that is applied in FP16.
F16_FACTOR_CAP = 3.0e4
# Keys per step of the P packing pipeline: the multiply-add and FP16 packing of a group run one
# step ahead of its exp2, its conversion to codes and its sums one step behind.
PACK_GROUP = 8
# TMEM columns of a scale-factor tile per 64 contracted elements, and the 32-bit words of one
# such group in shared memory (128 rows of 4 scales).
SF_COLS_PER_GROUP = 4
SF_WORDS_PER_GROUP = 128
# Rows of the scale-factor table the kernel uses: the non-negative E4M3 bytes.
SF_TABLE_ROWS = 128
# k_bias tiles in shared memory at a time; the softmax threads free them tile by tile.
KB_STAGES = 4
# Sleep (ns) between polls of the correction warps' wait for the end of a work tile.
EPILOG_POLL_NS = 256
# The same for the warp that loads the K and V tiles, which runs a few tiles ahead.
LOAD_POLL_NS = 128


def make_thread_cooperative_group(size: int):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, size)


def offset_pipeline(pipe, offset):
    full = pipe.sync_object_full
    empty = pipe.sync_object_empty
    return replace(
        pipe,
        sync_object_full=full.__new_from_mlir_values__([full.barrier_storage + offset]),
        sync_object_empty=empty.__new_from_mlir_values__([empty.barrier_storage + offset]),
    )


def subgroup_sync(barrier):
    cute.arch.inline_ptx(f"barrier.cta.sync {barrier.barrier_id}, {barrier.num_threads};")


def _tmem_acquire():
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")


def _tmem_release():
    cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")


@cute.jit
def _copy_packed_kv(dst, src, barrier):
    with cute.arch.elect_one():
        cute.arch.inline_ptx(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
            "[{$r0}], [{$r1}], {$r2}, [{$r3}];",
            read_only_args=[
                Int32(dst.toint()),
                Int64(src.toint()),
                Int32(PACKED_KV_SLOT),
                Int32(barrier.toint()),
            ],
        )


def _follower_ready(barrier, phase):
    waited = cute.arch.inline_ptx(
        "{ .reg .pred ready; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "ready, [{$r0}], {$r1}; selp.u32 {$w0}, 1, 0, ready; }",
        write_only_types=[Int32],
        read_only_args=[Int32(barrier.toint()), phase],
    )
    return waited != Int32(0)


@cute.jit
def _multicast_packed_kv(dst, src, full_barrier, arrival, phase, lead):
    if lead:
        while not _follower_ready(arrival, phase):
            cute.arch.inline_ptx(f"nanosleep.u32 {LOAD_POLL_NS};")
        with cute.arch.elect_one():
            cute.arch.inline_ptx(
                "{ .reg .b16 mask; mov.b16 mask, 3; "
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
                "[{$r0}], [{$r1}], {$r2}, [{$r3}], mask; }",
                read_only_args=[
                    Int32(dst.toint()),
                    Int64(src.toint()),
                    Int32(PACKED_KV_SLOT),
                    Int32(full_barrier.toint()),
                ],
            )
    else:
        with cute.arch.elect_one():
            cute.arch.inline_ptx(
                "{ .reg .b32 leader; mapa.shared::cluster.u32 leader, {$r0}, 0; "
                "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [leader]; }",
                read_only_args=[Int32(arrival.toint())],
            )


def _reference_top(raw_headroom, code_mult) -> Float32:
    """Landed bits of a weight at a row's reference (its peak plus `raw_headroom`, in the units
    of the raw scores); `code_mult` is the landed bits of one raw unit."""
    peak_top = Float32(((LOG2_P8_SCALE_SPLIT + 7.0) * 2048.0 + 128.0) * STEP)
    return cute.arch.fma_packed_f32x2(
        (-raw_headroom, -raw_headroom), (code_mult, code_mult), (peak_top, peak_top)
    )[0]


def _select_f32(cond, if_value, else_value) -> Float32:
    if isinstance(cond, bool):
        return Float32(if_value if cond else else_value)
    return Float32(cutlass.select_(cond, Float32(if_value), Float32(else_value)))


def _select_i32(cond, if_value, else_value) -> Int32:
    if isinstance(cond, bool):
        return Int32(if_value if cond else else_value)
    return Int32(cutlass.select_(cond, Int32(if_value), Int32(else_value)))


def _sum_tree(values) -> Float32:
    """Sum of FP32 values as a balanced tree."""
    if len(values) == 1:
        return values[0]
    half = len(values) // 2
    return _sum_tree(values[:half]) + _sum_tree(values[half:])


def _max_tree(values) -> Float32:
    """Maximum of FP32 values as a balanced tree."""
    if len(values) == 1:
        return values[0]
    half = len(values) // 2
    return cute.arch.fmax(_max_tree(values[:half]), _max_tree(values[half:]))


def _tile_max_f32x3(values) -> Float32:
    while len(values) > 2:
        groups = len(values) // 3
        values = [
            cute.arch.inline_ptx(
                "max.f32 {$w0}, {$r0}, {$r1}, {$r2};",
                write_only_types=[Float32],
                read_only_args=values[group * 3 : group * 3 + 3],
            )
            for group in range(groups)
        ] + values[groups * 3 :]
    return cute.arch.fmax(*values) if len(values) == 2 else values[0]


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


def _f16_pair_of_code(z0: Float32, z1: Float32) -> Int32:
    """Two FP16 values in one word, z0 in the low half. z0 and z1 are FP32 subnormals whose
    bit pattern is the FP16 value; its mantissa is cut to the top three bits (the E4M3 grid)
    and a negative one gives zero."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b32 a0, a1, w;\n"
        "  mov.b32 a0, {$r0};\n"
        "  mov.b32 a1, {$r1};\n"
        "  cvt.pack.sat.u16.s32 w, a1, a0;\n"
        "  and.b32 {$w0}, w, 0xff80ff80;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[z0, z1],
    )


def _score_units(steps0: Float32, steps1: Float32):
    """Two numbers of steps (FP32 subnormals) in the units of the scores."""
    normal = cute.arch.mul_packed_f32x2(
        (steps0, steps1), (Float32(STEPS_TO_NORMAL), Float32(STEPS_TO_NORMAL))
    )
    return cute.arch.mul_packed_f32x2(normal, (Float32(NORMAL_TO_SCORE), Float32(NORMAL_TO_SCORE)))


def _carry_octaves(old_steps: Float32, new_steps: Float32):
    old_normal, new_normal = cute.arch.mul_packed_f32x2(
        (old_steps, new_steps), (Float32(STEPS_TO_NORMAL), Float32(STEPS_TO_NORMAL))
    )
    return (old_normal - new_normal) * Float32(2.0**39)


def _scale_word_sum(word):
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b32 mag, bad, lower, upper;\n"
        "  .reg .b16 lo, hi, a, b, c, d;\n"
        "  .reg .f32 u, v, x, y;\n"
        "  and.b32 mag, {$r0}, 0x7f7f7f7f;\n"
        "  add.u32 bad, mag, 0x01010101;\n"
        "  and.b32 bad, bad, 0x80808080;\n"
        "  shr.u32 bad, bad, 7;\n"
        "  mul.lo.u32 bad, bad, 255;\n"
        "  not.b32 bad, bad;\n"
        "  and.b32 mag, mag, bad;\n"
        "  mov.b32 {lo, hi}, mag;\n"
        "  cvt.rn.f16x2.e4m3x2 lower, lo;\n"
        "  cvt.rn.f16x2.e4m3x2 upper, hi;\n"
        "  mov.b32 {a, b}, lower;\n"
        "  mov.b32 {c, d}, upper;\n"
        "  cvt.f32.f16 u, a;\n"
        "  cvt.f32.f16 v, b;\n"
        "  cvt.f32.f16 x, c;\n"
        "  cvt.f32.f16 y, d;\n"
        "  add.f32 u, u, v;\n"
        "  add.f32 x, x, y;\n"
        "  add.f32 {$w0}, u, x;\n"
        "}",
        write_only_types=[Float32],
        read_only_args=[word],
    )


@cute.jit
def _bounded_logits(q_sf, ksf_bounds, query_head, kv_head, row, num_queries, row_mult):
    atoms = (num_queries + TILE - 1) // TILE
    first_word = (
        (Int64(query_head) * atoms + row // TILE) * 2048 + (row & 31) * 16 + ((row >> 5) & 3) * 4
    )
    byte_ptr = cute.recast_ptr(q_sf.iterator, dtype=cutlass.Uint8)
    words = cute.make_tensor(
        cute.recast_ptr(byte_ptr + cute.assume(first_word, divby=4), dtype=cutlass.Uint32),
        cute.make_layout(4, stride=128),
    )
    q_sum = Float32(0.0)
    for group_index in cutlass.range_constexpr(4):
        q_sum = q_sum + _scale_word_sum(words[group_index])
    k_max = _scale_word_sum(cutlass.Uint32(ksf_bounds[kv_head]) >> 24)
    score_bound = (q_sum * k_max) * (row_mult * Float32(576.0 / SCORE_STEPS))
    return cute.arch.vote_ballot_sync(score_bound <= Float32(4000.0)) == cutlass.Uint32(0xFFFFFFFF)


def _f16_pair_raw(z0: Float32, z1: Float32) -> Int32:
    """Two FP16 values in one word, z0 in the low half. z0 and z1 are FP32 subnormals whose
    bit pattern is the FP16 value; a negative one gives zero."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b32 a0, a1;\n"
        "  mov.b32 a0, {$r0};\n"
        "  mov.b32 a1, {$r1};\n"
        "  cvt.pack.sat.u16.s32 {$w0}, a1, a0;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[z0, z1],
    )


def _pack_fp8_high_bytes(first: Int32, second: Int32) -> Int32:
    return cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r1}, 0x7531;",
        write_only_types=[Int32],
        read_only_args=[first, second],
    )


def _pack_fp8_linear_codes(low, high) -> Int32:
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .s32 a, b, c, d;\n"
        "  .reg .b32 tail;\n"
        "  cvt.rni.s32.f32 a, {$r0}; cvt.rni.s32.f32 b, {$r1};\n"
        "  cvt.rni.s32.f32 c, {$r2}; cvt.rni.s32.f32 d, {$r3};\n"
        "  cvt.pack.sat.u8.s32.b32 tail, d, c, 0;\n"
        "  cvt.pack.sat.u8.s32.b32 {$w0}, b, a, tail;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[*low, *high],
    )


def _pv_with_sums(
    o_addr: Int32, p_addr: Int32, v_addr: Int32, ones_addr: Int32, accumulate: Int32, idesc: int
) -> None:
    """One K phase of the FP8 PV product, issued by one thread of the calling warp.

    The accumulator at tensor-memory address o_addr takes P (K-major E4M3 at tensor-memory
    address p_addr) times a B operand of more than 128 columns: channels 0..127 are the
    MN-major, 128-byte-swizzled value rows at shared-memory address v_addr, the columns from
    128 on are read from ones_addr, a block in which every byte is the E4M3 code of 1. Those
    columns therefore take the sums of P over the phase's keys. idesc is the instruction
    descriptor; accumulate != 0 adds to the accumulator instead of overwriting it.
    """
    # Shared-memory descriptor, high word: 1 KB between groups of 8 keys, version 1,
    # 128-byte swizzle. Low word: the address and, as the offset of the second 128-column
    # atom, the distance to the ones block (both in units of 16 bytes).
    high = (1024 >> 4) | (1 << 14) | (2 << 29)
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred e, acc;\n"
        "  .reg .b32 lo, lbo, hi, id;\n"
        "  .reg .b64 desc;\n"
        "  sub.u32 lbo, {$r3}, {$r2};\n"
        "  shr.u32 lbo, lbo, 4;\n"
        "  and.b32 lbo, lbo, 16383;\n"
        "  shl.b32 lbo, lbo, 16;\n"
        "  shr.u32 lo, {$r2}, 4;\n"
        "  and.b32 lo, lo, 16383;\n"
        "  or.b32 lo, lo, lbo;\n"
        f"  mov.b32 hi, {high};\n"
        "  mov.b64 desc, {lo, hi};\n"
        f"  mov.b32 id, {idesc};\n"
        "  setp.ne.b32 acc, {$r4}, 0;\n"
        "  elect.sync _|e, -1;\n"
        "  @e tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
        " [{$r0}], [{$r1}], desc, id, acc;\n"
        "}",
        read_only_args=[o_addr, p_addr, v_addr, ones_addr, accumulate],
    )


def _pv_sw128_with_sums(
    o_addr: Int32, p_addr: Int32, v_addr: Int32, accumulate: Int32, idesc: int
) -> None:
    """Build the descriptor for a 32-key slice of a K-major SW128 value tile."""
    high = (1024 >> 4) | (1 << 14) | (2 << 29)
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred e, acc;\n"
        "  .reg .b32 lo, hi, id;\n"
        "  .reg .b64 desc;\n"
        "  shr.u32 lo, {$r2}, 4;\n"
        "  and.b32 lo, lo, 16383;\n"
        "  or.b32 lo, lo, 65536;\n"
        f"  mov.b32 hi, {high};\n"
        "  mov.b64 desc, {lo, hi};\n"
        f"  mov.b32 id, {idesc};\n"
        "  setp.ne.b32 acc, {$r3}, 0;\n"
        "  elect.sync _|e, -1;\n"
        "  @e tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
        " [{$r0}], [{$r1}], desc, id, acc;\n"
        "}",
        read_only_args=[o_addr, p_addr, v_addr, accumulate],
    )


def _pv_smem_sw128_with_sums(
    o_addr: Int32, p_addr: Int32, v_addr: Int32, accumulate: Int32, idesc: int
) -> None:
    """Multiply shared-memory probability and value tiles in SW128 layout."""
    high = (1024 >> 4) | (1 << 14) | (2 << 29)
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred e, acc;\n"
        "  .reg .b32 lo, hi, id, a_lo;\n"
        "  .reg .b64 desc, a_desc;\n"
        "  shr.u32 lo, {$r2}, 4;\n"
        "  and.b32 lo, lo, 16383;\n"
        "  or.b32 lo, lo, 65536;\n"
        "  shr.u32 a_lo, {$r1}, 4;\n"
        "  and.b32 a_lo, a_lo, 16383;\n"
        "  or.b32 a_lo, a_lo, 65536;\n"
        f"  mov.b32 hi, {high};\n"
        "  mov.b64 a_desc, {a_lo, hi};\n"
        "  mov.b64 desc, {lo, hi};\n"
        f"  mov.b32 id, {idesc};\n"
        "  setp.ne.b32 acc, {$r3}, 0;\n"
        "  elect.sync _|e, -1;\n"
        "  @e tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
        " [{$r0}], a_desc, desc, id, acc;\n"
        "}",
        read_only_args=[o_addr, p_addr, v_addr, accumulate],
    )


def _pv_sw128_four_phases(
    o_addr: Int32, p_addr: Int32, v_addr: Int32, accumulate: Int32, idesc: int
) -> None:
    """Issue four 32-key PV phases from the same SW128 probability and value tiles."""
    high = (1024 >> 4) | (1 << 14) | (2 << 29)
    assembly = [
        "{",
        "  .reg .pred issuer, acc;",
        "  .reg .b32 a_lo, b_lo, hi, id;",
        "  .reg .b64 a_desc, b_desc;",
        "  shr.u32 a_lo, {$r1}, 4;",
        "  and.b32 a_lo, a_lo, 16383;",
        "  or.b32 a_lo, a_lo, 65536;",
        "  shr.u32 b_lo, {$r2}, 4;",
        "  and.b32 b_lo, b_lo, 16383;",
        "  or.b32 b_lo, b_lo, 65536;",
        f"  mov.b32 hi, {high};",
        f"  mov.b32 id, {idesc};",
        "  setp.ne.b32 acc, {$r3}, 0;",
        "  elect.sync _|issuer, -1;",
    ]
    for phase in range(4):
        if phase == 1:
            assembly.append("  setp.eq.b32 acc, 0, 0;")
        if phase > 0:
            assembly.extend(("  add.u32 a_lo, a_lo, 2;", "  add.u32 b_lo, b_lo, 2;"))
        assembly.extend(
            (
                "  mov.b64 a_desc, {a_lo, hi};",
                "  mov.b64 b_desc, {b_lo, hi};",
                "  @issuer tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
                " [{$r0}], a_desc, b_desc, id, acc;",
            )
        )
    assembly.append("}")
    cute.arch.inline_ptx("\n".join(assembly), read_only_args=[o_addr, p_addr, v_addr, accumulate])


def _qk_sw128_ultra(score: Int32, q_addr: Int32, k_addr: Int32, q_sf: Int32, k_sf: Int32) -> None:
    """Accumulate K=96, K=96 and K=64 from TMEM queries and SW128 keys."""
    # Each SW128 row fits the 48B, 48B and 32B phases in the same swizzle box.
    # The Ultra descriptors use absolute LBO pointing back to the aligned row-box base.
    descriptor_hi = (1024 >> 4) | (1 << 14) | (2 << 29)
    ultra_descriptor_hi = descriptor_hi | (1 << 20)
    # E2M1 operands, UE4M3 scales, M=N=128, K-major. IDs select SF bytes in each word.
    idesc = (1 << 7) | (1 << 10) | ((TILE >> 3) << 17) | ((TILE >> 7) << 27)
    ultra_idesc = idesc | (1 << 31)
    shifted_sf_idesc = ultra_idesc | (2 << 4) | (2 << 29)
    final_phase = (1 << 16) | (96 >> 4)
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred elected, overwrite, accumulate;\n"
        "  .reg .b32 k_base, k_wrap, k_lo, hi, id, sf_a, sf_b, q_phase;\n"
        "  .reg .b64 k_desc;\n"
        "  shr.u32 k_base, {$r2}, 4;\n"
        "  and.b32 k_base, k_base, 16383;\n"
        "  shl.b32 k_wrap, k_base, 16;\n"
        "  or.b32 k_lo, k_base, k_wrap;\n"
        f"  mov.b32 hi, 0x{ultra_descriptor_hi:08x};\n"
        "  mov.b64 k_desc, {k_lo, hi};\n"
        f"  mov.b32 id, 0x{ultra_idesc:08x};\n"
        "  setp.ne.u32 overwrite, 0, 0;\n"
        "  setp.eq.u32 accumulate, 0, 0;\n"
        "  elect.sync _|elected, -1;\n"
        "  @elected tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
        " [{$r0}], [{$r1}], k_desc, id, [{$r3}], [{$r4}], overwrite;\n"
        "  add.u32 k_lo, k_lo, 3;\n"
        "  mov.b64 k_desc, {k_lo, hi};\n"
        f"  mov.b32 id, 0x{shifted_sf_idesc:08x};\n"
        "  add.u32 q_phase, {$r1}, 12;\n"
        "  add.u32 sf_a, {$r3}, 4;\n"
        "  add.u32 sf_b, {$r4}, 4;\n"
        "  @elected tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
        " [{$r0}], [q_phase], k_desc, id, [sf_a], [sf_b], accumulate;\n"
        f"  add.u32 k_lo, k_base, {final_phase};\n"
        f"  mov.b32 hi, 0x{descriptor_hi:08x};\n"
        "  mov.b64 k_desc, {k_lo, hi};\n"
        f"  mov.b32 id, 0x{idesc:08x};\n"
        "  add.u32 q_phase, {$r1}, 24;\n"
        "  add.u32 sf_a, {$r3}, 12;\n"
        "  add.u32 sf_b, {$r4}, 12;\n"
        "  @elected tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
        " [{$r0}], [q_phase], k_desc, id, [sf_a], [sf_b], accumulate;\n"
        "}",
        read_only_args=[score, q_addr, k_addr, q_sf, k_sf],
    )


def _stage_queries_in_tmem(destination: Int32, source: Int32) -> None:
    """Retain a 128-row FP4 query tile in TMEM across all key tiles."""
    descriptor_high = (1024 >> 4) | (1 << 14) | (2 << 29)
    assembly = [
        "{",
        "  .reg .pred elected;",
        "  .reg .b32 lo, hi, tmem;",
        "  .reg .b64 desc;",
        "  shr.u32 lo, {$r1}, 4;",
        "  and.b32 lo, lo, 16383;",
        "  or.b32 lo, lo, 65536;",
        f"  mov.b32 hi, {descriptor_high};",
        "  mov.b32 tmem, {$r0};",
        "  elect.sync _|elected, -1;",
    ]
    for part in range(4):
        if part > 0:
            assembly.extend(("  add.u32 lo, lo, 2;", "  add.u32 tmem, tmem, 8;"))
        assembly.extend(
            (
                "  mov.b64 desc, {lo, hi};",
                "  @elected tcgen05.cp.cta_group::1.128x256b [tmem], desc;",
            )
        )
    assembly.append("}")
    cute.arch.inline_ptx("\n".join(assembly), read_only_args=[destination, source])


@cute.jit
def _store_probabilities_smem(base, row, packed):
    """Write eight per-row vectors to a K-major SW128 tile."""
    row_start = Int32(base.toint()) + row * TILE
    for vector in cutlass.range_constexpr(8):
        address = row_start + (vector ^ (row & 7)) * 16
        cute.arch.inline_ptx(
            "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
            read_only_args=[address, *(packed[vector * 4 + i] for i in range(4))],
        )


def _add_f16_pairs(a: Int32, b: Int32) -> Int32:
    """Element-wise sum of two words of two FP16 values."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b32 a, b;\n"
        "  mov.b32 a, {$r0};\n"
        "  mov.b32 b, {$r1};\n"
        "  add.rn.f16x2 {$w0}, a, b;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


def _f32_of_f16_low(pair: Int32) -> Float32:
    """The FP16 value in the low half of `pair` as FP32."""
    return cute.arch.inline_ptx(
        "{\n  .reg .b16 h;\n  cvt.u16.u32 h, {$r0};\n  cvt.f32.f16 {$w0}, h;\n}",
        write_only_types=[Float32],
        read_only_args=[pair],
    )


def _f32_of_f16_high(pair: Int32) -> Float32:
    """The FP16 value in the high half of `pair` as FP32."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 h;\n"
        "  .reg .b32 t;\n"
        "  shr.u32 t, {$r0}, 16;\n"
        "  cvt.u16.u32 h, t;\n"
        "  cvt.f32.f16 {$w0}, h;\n"
        "}",
        write_only_types=[Float32],
        read_only_args=[pair],
    )


def _e4m3_word_of_f16(low: Int32, high: Int32) -> Int32:
    """E4M3 encodings (round to nearest even, saturating) of four FP16 values given as two
    words of two; the low half of `low` goes to the low byte."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 lo, {$r0};\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 hi, {$r1};\n"
        "  mov.b32 {$w0}, {lo, hi};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[low, high],
    )


def _smem_vector(pointer, size: int) -> cute.Tensor:
    """`size` BF16 elements at a shared-memory address that is a multiple of 16 bytes."""
    aligned = cute.make_ptr(
        cutlass.BFloat16, pointer.toint(), cute.AddressSpace.smem, assumed_align=16
    )
    return cute.make_tensor(aligned, cute.make_layout(size))


def _vector_view(pointer, dtype, size: int) -> cute.Tensor:
    """`size` elements at a global-memory address that is a multiple of 16 bytes, typed so
    that they are loaded and stored 128 bits at a time."""
    aligned = cute.make_ptr(dtype, pointer.toint(), cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(aligned, cute.make_layout(size))


def _scale_byte(magnitude: Float32) -> Int32:
    """Stored E4M3 scale of an NVFP4 block whose largest magnitude is `magnitude`."""
    return _e4m3_byte(
        cute.arch.fmin(cute.arch.fmax(magnitude * 448.0, Float32(2.0**-9)), Float32(448.0))
    )


def _f16_pair_of(low: Float32, high: Float32) -> Int32:
    """Two FP32 values as an FP16 pair."""
    return cute.arch.inline_ptx(
        "cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[low, high],
    )


def _f16_pair_exp2(pair) -> Int32:
    """2^x of both lanes of an FP16 pair."""
    return cute.arch.inline_ptx(
        "ex2.approx.f16x2 {$w0}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[Int32(pair)],
    )


def _pair_first_codes(values):
    """First NVFP4 block of 16 values, given as eight FP16 pairs in units of the block's
    code step.

    Returns its two code words (element i in bits [4i, 4i+4)), then as FP16 pairs: eight
    pairs of what the codes leave of value / PAIR_FIRST_SHARE, negated; the sum of the
    values per lane; the smallest negated rest per lane. The instructions are ordered stage
    by stage over the eight pairs, so that none waits on the one before it.
    """
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a0, a1, a2, a3, a4, a5, a6, a7;\n"
        "  .reg .b32 k, d0, d1, d2, d3, d4, d5, d6, d7, s0, s1, s2, s3;\n"
        "  mov.b32 k, 0xbd55bd55;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a0, {$r0};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a1, {$r1};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a2, {$r2};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a3, {$r3};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a4, {$r4};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a5, {$r5};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a6, {$r6};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a7, {$r7};\n"
        "  mov.b32 {$w0}, {a0, a1, a2, a3};\n"
        "  mov.b32 {$w1}, {a4, a5, a6, a7};\n"
        "  cvt.rn.f16x2.e2m1x2 d0, a0;\n"
        "  cvt.rn.f16x2.e2m1x2 d1, a1;\n"
        "  cvt.rn.f16x2.e2m1x2 d2, a2;\n"
        "  cvt.rn.f16x2.e2m1x2 d3, a3;\n"
        "  cvt.rn.f16x2.e2m1x2 d4, a4;\n"
        "  cvt.rn.f16x2.e2m1x2 d5, a5;\n"
        "  cvt.rn.f16x2.e2m1x2 d6, a6;\n"
        "  cvt.rn.f16x2.e2m1x2 d7, a7;\n"
        "  fma.rn.f16x2 {$w2}, {$r0}, k, d0;\n"
        "  fma.rn.f16x2 {$w3}, {$r1}, k, d1;\n"
        "  fma.rn.f16x2 {$w4}, {$r2}, k, d2;\n"
        "  fma.rn.f16x2 {$w5}, {$r3}, k, d3;\n"
        "  fma.rn.f16x2 {$w6}, {$r4}, k, d4;\n"
        "  fma.rn.f16x2 {$w7}, {$r5}, k, d5;\n"
        "  fma.rn.f16x2 {$w8}, {$r6}, k, d6;\n"
        "  fma.rn.f16x2 {$w9}, {$r7}, k, d7;\n"
        "  add.rn.f16x2 s0, {$r0}, {$r1};\n"
        "  add.rn.f16x2 s1, {$r2}, {$r3};\n"
        "  add.rn.f16x2 s2, {$r4}, {$r5};\n"
        "  add.rn.f16x2 s3, {$r6}, {$r7};\n"
        "  add.rn.f16x2 s0, s0, s1;\n"
        "  add.rn.f16x2 s2, s2, s3;\n"
        "  add.rn.f16x2 {$w10}, s0, s2;\n"
        "  min.f16x2 s0, {$w2}, {$w3};\n"
        "  min.f16x2 s1, {$w4}, {$w5};\n"
        "  min.f16x2 s2, {$w6}, {$w7};\n"
        "  min.f16x2 s3, {$w8}, {$w9};\n"
        "  min.f16x2 s0, s0, s1;\n"
        "  min.f16x2 s2, s2, s3;\n"
        "  min.f16x2 {$w11}, s0, s2;\n"
        "}",
        write_only_types=[Int32] * 12,
        read_only_args=[Int32(v) for v in values],
    )


def _pair_second_codes(rests, factor):
    """The two code words of eight FP16 pairs times the FP16 pair `factor`."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a0, a1, a2, a3, a4, a5, a6, a7;\n"
        "  .reg .b32 v0, v1, v2, v3, v4, v5, v6, v7;\n"
        "  mul.rn.f16x2 v0, {$r0}, {$r8};\n"
        "  mul.rn.f16x2 v1, {$r1}, {$r8};\n"
        "  mul.rn.f16x2 v2, {$r2}, {$r8};\n"
        "  mul.rn.f16x2 v3, {$r3}, {$r8};\n"
        "  mul.rn.f16x2 v4, {$r4}, {$r8};\n"
        "  mul.rn.f16x2 v5, {$r5}, {$r8};\n"
        "  mul.rn.f16x2 v6, {$r6}, {$r8};\n"
        "  mul.rn.f16x2 v7, {$r7}, {$r8};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a0, v0;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a1, v1;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a2, v2;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a3, v3;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a4, v4;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a5, v5;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a6, v6;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a7, v7;\n"
        "  mov.b32 {$w0}, {a0, a1, a2, a3};\n"
        "  mov.b32 {$w1}, {a4, a5, a6, a7};\n"
        "}",
        write_only_types=[Int32, Int32],
        read_only_args=[Int32(r) for r in rests] + [Int32(factor)],
    )


def _pair_block_stats(sums, minima):
    """FP32 sum of the two lanes of an FP16 pair, and FP32 minimum of the two lanes of
    another."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  .reg .f32 x, y;\n"
        "  mov.b32 {lo, hi}, {$r0};\n"
        "  cvt.f32.f16 x, lo;\n"
        "  cvt.f32.f16 y, hi;\n"
        "  add.f32 {$w0}, x, y;\n"
        "  mov.b32 {lo, hi}, {$r1};\n"
        "  cvt.f32.f16 x, lo;\n"
        "  cvt.f32.f16 y, hi;\n"
        "  min.f32 {$w1}, x, y;\n"
        "}",
        write_only_types=[Float32, Float32],
        read_only_args=[Int32(sums), Int32(minima)],
    )


def _f16_pair(x: Float32) -> Int32:
    """x as both lanes of an FP16 pair."""
    return cute.arch.inline_ptx(
        "cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[x],
    )


def _f16_codes_and_sum(values):
    """Four FP16 pairs (eight values in units of a code step) to their E2M1 code word (element
    i in bits [4i, 4i+4)) and their sum per lane as an FP16 pair."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a0, a1, a2, a3;\n"
        "  .reg .b32 s, t;\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a0, {$r0};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a1, {$r1};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a2, {$r2};\n"
        "  cvt.rn.satfinite.e2m1x2.f16x2 a3, {$r3};\n"
        "  mov.b32 {$w0}, {a0, a1, a2, a3};\n"
        "  add.rn.f16x2 s, {$r0}, {$r1};\n"
        "  add.rn.f16x2 t, {$r2}, {$r3};\n"
        "  add.rn.f16x2 {$w1}, s, t;\n"
        "}",
        write_only_types=[Int32, Int32],
        read_only_args=[Int32(v) for v in values],
    )


def _f16_lanes_sum(first, second) -> Float32:
    """FP32 sum of all four lanes of two FP16 pairs."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b32 s;\n"
        "  .reg .b16 lo, hi;\n"
        "  .reg .f32 x, y;\n"
        "  add.rn.f16x2 s, {$r0}, {$r1};\n"
        "  mov.b32 {lo, hi}, s;\n"
        "  cvt.f32.f16 x, lo;\n"
        "  cvt.f32.f16 y, hi;\n"
        "  add.f32 {$w0}, x, y;\n"
        "}",
        write_only_types=[Float32],
        read_only_args=[Int32(first), Int32(second)],
    )


class BlackwellPlpaAttentionForwardV3:
    arch_str: str = "sm_100"

    def __init__(
        self,
        exact_keys: int,
        is_persistent: bool,
        pair: bool = False,
        pv_fp8: bool = False,
        tc_bias: bool = False,
        exact_score_only: bool = False,
        bias_in_values: bool = False,
        kv_multicast: bool = True,
        tail_config=None,
        pack_query_tail: bool = False,
        wide_qk: bool = False,
        *,
        problem_size: Tuple[int, int, int, int, int],
    ):
        """
        :param kv_multicast: with persistent CTAs, the two CTAs of a cluster share every K/V
            tile: the first loads it into both. Requires that the number of 256-row query tiles
            per head times the number of query heads per KV head be even, so that the two CTAs
            always work on the same KV head and the number of work tiles is even.
        :param exact_keys: keys per query row per 128-key tile whose score and value product
            are recomputed in FP32 from the original rows.
        :param is_persistent: one CTA per SM walking the work tiles, instead of one CTA per tile.
        :param bias_in_values: the scores take no bias. The value tile of a KV head is
            (head_dim + SUM_COLS) rows over its keys: the value channels, each key's row
            already times the key's weight factor, then two rows whose sum is V8_SCALE times
            that factor. The PV product then leaves the weighted row sums of P behind the
            accumulator, and no product adds a bias to the scores.
        :param pair: every operand is two NVFP4 blocks along the contracted dimension
            (requires exact_keys = 0).
        :param pv_fp8: P and V are FP8 (E4M3) and the PV product is a dense FP8 product.
        :param exact_score_only: with exact_keys = 1 and pv_fp8, the exact key keeps its exact
            score in P and its value row goes through the PV product like every other key.
        :param wide_qk: for sm_103. The packed K codes are 128-byte swizzled rows
            (`launch_pack_kv(wide_qk=True)`), the query codes of a stage stay in tensor memory
            for all its key tiles, the score product is two 96-channel and one 64-channel
            block-scaled FP4 products, and P goes to the PV product through shared memory.
        :param tc_bias: the tensor core adds k_bias to the scores (as the BF16 product of
            q_seed and k_bias16) instead of the softmax threads.
        """
        self.bias_in_values = bias_in_values
        self.tail_config = tail_config
        self.problem_size = problem_size
        self.last_pv_phases = ((problem_size[2] - 1) % TILE) // 32 + 1
        self.full_range_probability = False
        self.priority_tiles = 4 if 15 * TILE < problem_size[2] <= 128 * TILE else 1
        self.pack_query_tail = pack_query_tail
        remainder = problem_size[1] % (2 * TILE)
        self.full_query_tiles = remainder == 0 or (
            pack_query_tail and remainder == PACKED_QUERY_ROWS_PER_HEAD
        )
        if exact_keys < 0 or exact_keys > 6:
            raise ValueError(f"exact_keys must be in [0, 6], got {exact_keys}")
        if pair and exact_keys != 0:
            raise ValueError("The paired variant has no exact keys")
        if exact_score_only and (exact_keys != 1 or not pv_fp8):
            raise ValueError("exact_score_only needs exact_keys = 1 and pv_fp8")
        self.exact_keys = exact_keys
        self.lite = exact_score_only
        # Exact keys whose value rows the correction warps add to the accumulator.
        self.value_keys = 0 if exact_score_only else exact_keys
        # Tiles of original key rows in shared memory at a time.
        self.orig_stages = 2 if exact_score_only else 1
        self.pair = pair
        # Each product warp copies its own stage's Q and K scale factors to tensor memory.
        self.own_sf = True
        if not (pair and pv_fp8 and exact_keys == 0):
            raise ValueError("This kernel is the paired kernel with FP8 P and V only.")
        self.pv_fp8 = pv_fp8
        # Paired with FP8 P: weights without an exponential, see pack_fp8.
        self.exp_free_p = pair and pv_fp8
        # With exact value rows the correction warps keep the FP pipe busy: no polynomial.
        self.exp2_poly_pairs = () if exact_keys > 0 else EXP2_POLY_PAIRS
        if exact_score_only:
            self.exp2_poly_pairs = EXP2_POLY_PAIRS_SCORE_ONLY
        self.tc_bias = tc_bias
        # The tensor core adds the bias to the scores with a product of its own, whose operands
        # are loaded with Q and K.
        self.bias_product = tc_bias and not bias_in_values
        self.bias_tiler = (TILE, TILE, SEED_WIDTH)
        self.is_persistent = is_persistent
        self.head_dim = 128
        self.acc_dtype = Float32
        self.fp4_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.cta_tiler = (2 * TILE, TILE, self.head_dim)
        # NVFP4 blocks per operand along the contracted dimension.
        self.blocks = 2 if pair else 1
        self.qk_width = self.blocks * self.head_dim
        self.pv_width = TILE if pv_fp8 else self.blocks * TILE
        self.p_dtype = cutlass.Float8E4M3FN if pv_fp8 else self.fp4_dtype
        # Units of the PV accumulator per unit of p * (v / v_scale).
        self.pv_unit = P8_SCALE * V8_SCALE if pv_fp8 else MMA_UNIT
        self.row_reference_margin = (
            ROW_REFERENCE_MARGIN_SPLIT
            if pair and pv_fp8 and bias_in_values
            else ROW_REFERENCE_MARGIN_FP8
            if pv_fp8
            else ROW_REFERENCE_MARGIN
        )
        # (rows, keys, contracted head_dim) and (rows, channels, contracted keys)
        self.qk_mma_tiler = (TILE, TILE, self.qk_width)
        self.pv_mma_tiler = (TILE, self.head_dim, self.pv_width)
        # Rows of a value tile: the value channels and, with the key bias in the values, the
        # rows that give the weighted row sums of P.
        self.v_rows = self.head_dim + (8 if bias_in_values else 0)
        self.pv_cols = self.v_rows
        self.cluster_shape_mn = (1, 1)

        self.softmax0_warp_ids = (0, 1, 2, 3)
        self.softmax1_warp_ids = (4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.orig_load_warp_id = 14
        self.sf_warp_id = 15
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.arch_str)

        # A warp of its own copies the scale factors of the QK products to tensor memory, so
        # the MMA warp issues each product while the next chunk is on its way.
        self.sf_warp = pair and pv_fp8
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * 16
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_cta,
        )
        self.softmax0_barrier = pipeline.NamedBarrier(
            barrier_id=5, num_threads=self.threads_per_warp * len(self.softmax0_warp_ids)
        )
        self.softmax1_barrier = pipeline.NamedBarrier(
            barrier_id=6, num_threads=self.threads_per_warp * len(self.softmax1_warp_ids)
        )
        self.correction_barrier = pipeline.NamedBarrier(
            barrier_id=3, num_threads=self.threads_per_warp * len(self.correction_warp_ids)
        )
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=7,
            num_threads=self.threads_per_warp * len(self.correction_warp_ids),
        )

        self.tmem_s0_offset = 0
        self.tmem_s1_offset = 128
        self.tmem_o0_offset = 256
        self.tmem_o1_offset = 384
        self.tmem_p0_offset = 160
        self.tmem_p1_offset = 32
        # P of a stage inside that stage's own score columns: the softmax warpgroup stores
        # the P of a tile right after it has read the scores of the next one.
        self.own_p = self.sf_warp
        if self.own_p:
            self.tmem_p0_offset = 32
            self.tmem_p1_offset = 160
        # One score tile and one set of Q/K scale-factor columns for both stages, whose QK
        # products alternate; P of each stage has columns of its own.
        self.shared_s = pair and pv_fp8
        if self.shared_s:
            self.own_p = False
            self.tmem_s1_offset = 0
            self.tmem_p0_offset = 128
            self.tmem_p1_offset = 160
            # After S, both P and the scale factors (shared by the stages): per stage the
            # accumulator and, right behind it, the columns in which the PV product leaves
            # the row sums of P.
            self.tmem_o0_offset = 240 if self.bias_in_values else 224
            self.tmem_sum0_offset = self.tmem_o0_offset + self.head_dim
            self.tmem_o1_offset = self.tmem_o0_offset + (
                self.pv_cols if self.bias_in_values else self.head_dim + SUM_COLS
            )
            self.tmem_sum1_offset = self.tmem_o1_offset + self.head_dim
        # A stage's P waits for the other stage's softmax to have read the scores it replaces.
        self.inplace_p = not self.own_p and not self.shared_s
        self.tmem_p_code_cols = self.pv_width * self.p_dtype.width // 32
        self.affine_p = self.shared_s and self.exp_free_p and self.bias_in_values
        self.split_p = False
        self.local_pv_carry = self.affine_p and self.value_keys == 0 and not self.split_p
        self.direct_p_bytes = self.local_pv_carry
        self.tmem_pv_sf_cols = SF_COLS_PER_GROUP * (self.pv_width // 64)
        self.tmem_qk_sf_cols = SF_COLS_PER_GROUP * (self.qk_width // 64)
        self.tmem_qk0_sf_offset = 224
        # Shared-memory to tensor-memory copies per scale-factor operand of a QK product.
        self.qk_sf_chunks = self.qk_width // 64
        self.tmem_qk1_sf_offset = 96
        if self.shared_s:
            self.tmem_qk0_sf_offset = 192
            self.tmem_qk1_sf_offset = 208 if self.bias_in_values else 192
        self.tmem_ksf_offset = (
            224 if self.bias_in_values else self.tmem_qk0_sf_offset + self.tmem_qk_sf_cols
        )
        if not self.shared_s and (
            self.tmem_p_code_cols + 2 * self.tmem_pv_sf_cols
            > self.tmem_qk1_sf_offset - min(self.tmem_p0_offset, self.tmem_p1_offset)
            or 2 * self.tmem_qk_sf_cols > TILE - self.tmem_qk1_sf_offset
        ):
            raise RuntimeError("P and the scale factors do not fit inside one S accumulator")
        self.tmem_vec0_offset = 0
        self.tmem_vec1_offset = 128
        vec_cols = 2
        while vec_cols < 2 + self.value_keys:
            vec_cols *= 2
        self.vec_cols = vec_cols

        # Registers per thread by role; every warp starts with 128 and the softmax warps
        # wait for what the others give up. The correction and the MMA warps share 128
        # between them (other sums hang the kernel): the correction warps need most with
        # value rows and least without exact keys, and the MMA warp takes the rest to keep
        # its operand descriptors out of local memory.
        self.num_regs_softmax = 192
        self.num_regs_mma = 48 if self.value_keys > 0 else 56
        if exact_keys == 0:
            self.num_regs_mma = 80
        self.num_regs_correction = 128 - self.num_regs_mma
        # Measured: the two product warps run with 72 registers; with 80 or more the kernel
        # does not start.
        self.num_regs_mma = 72
        self.num_regs_correction = 56
        self.buffer_align_bytes = 1024

        self.q_stage = 2
        self.kv_paired = self.local_pv_carry
        if wide_qk and not self.kv_paired:
            raise ValueError("wide_qk requires the packed K/V slots")
        self.wide_qk = wide_qk
        self.kv_multicast = self.kv_paired and self.is_persistent and kv_multicast
        # K and V tiles alternate in one ring and a slot is free once both product warps have
        # released it: with four slots the V tile of a PV product is in flight before the
        # other stage has issued the QK product of the K tile ahead of it.
        self.kv_stage = 2 if tc_bias and exact_keys > 0 else 4
        # The bias tile of the tensor-core product is loaded with its K tile, which leaves the
        # warp that loads the original rows nothing else to fetch.
        self.bias_with_k = self.bias_product and (exact_keys > 0 or (pair and pv_fp8))

    @cute.jit
    def __call__(
        self,
        q4_tensor: cute.Tensor,
        k4_tensor: cute.Tensor,
        q_sf_tensor: cute.Tensor,
        k_sf_tensor: cute.Tensor,
        v4_tensor: cute.Tensor,
        v_sf_tensor: cute.Tensor,
        q_tensor: cute.Tensor,
        k_tensor: cute.Tensor,
        v_tensor: cute.Tensor,
        q_mult_tensor: cute.Tensor,
        q_shift_tensor: cute.Tensor,
        k_bias_tensor: cute.Tensor,
        q_seed_tensor: cute.Tensor,
        k_bias16_tensor: cute.Tensor,
        v_scale_tensor: cute.Tensor,
        sf_table_tensor: cute.Tensor,
        o_tensor: cute.Tensor,
        packed_kv: cute.Tensor,
        ksf_bounds: cute.Tensor,
        partials: cute.Tensor,
        packed_q4: cute.Tensor,
        packed_qsf: cute.Tensor,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        """Launch the kernel. Only the base pointers of the tensors are used.

        With s_kp = s_k rounded up to 128, h_q = h_k * h_r (query head index = h_k index * h_r
        + h_r index), every tensor contiguous, 16-byte aligned and not aliasing the output:

        With w = 128 codes per row (256 in the paired variant, second block after the first):

        :param q4_tensor: (b, s_q, h_q, w / 2) bytes, FP4 codes, element 2i in the low nibble of
            byte i
        :param k4_tensor: (b, s_k, h_k, w / 2) bytes, same packing
        :param q_sf_tensor: E4M3 scales of Q in the tcgen05 block layout over (rows, w),
            rows padded to 128, one block sequence per (b, h_q)
        :param k_sf_tensor: same for K per (b, h_k)
        :param v4_tensor: (b, h_k, 128, s_kp * w / 256) bytes, FP4 codes per channel, w codes
            per 128-key tile
        :param v_sf_tensor: E4M3 scales of V in the block layout over (channels, codes) per
            (b, h_k)
        :param q_tensor: (b, s_q, h_q, 128) BF16 original queries
        :param k_tensor: (b, s_k, h_k, 136) BF16 original keys, columns >= 128 unused
        :param v_tensor: (b, s_k, h_k, 136) BF16 values divided by v_scale, columns >= 128
            unused
        :param q_mult_tensor: (b, s_q, h_q) FP32, integers
        :param q_shift_tensor: (b, s_q, h_q) FP32
        :param k_bias_tensor: (b, h_q, s_kp) FP32, -inf for keys >= s_k
        :param q_seed_tensor: (b, s_q, h_q, 16) BF16 and k_bias16_tensor: (b, h_q, s_kp, 16) BF16,
            whose product over the last axis is k_bias[h, j] * 1024 * log2(e) / q_mult[r]
        :param v_scale_tensor: (b, h_k, 128) FP32
        :param sf_table_tensor: (256, 4) FP32, per E4M3 byte with value s: log2(2688 / s),
            s / 2688, 2688 / s and an unused column; only the non-negative bytes are read
        :param o_tensor: (b, s_q, h_q, 128) BF16 output
        :param scale: softmax scale of the exact scores
        """
        b, s_q, s_k, h_q, h_k = self.problem_size
        if cutlass.const_expr(s_q == 1):
            # A static extent of 1 would drop out of the layouts of the TMA descriptors.
            s_q = Int32(s_q)
        h_r = h_q // h_k
        d = self.head_dim
        s_kp = (s_k + TILE - 1) // TILE * TILE
        self.o_dtype = o_tensor.element_type
        self.tma_output = (
            self.full_query_tiles and self.bias_in_values and self.o_dtype == cutlass.BFloat16
        )
        if cutlass.const_expr(q4_tensor.element_type != self.fp4_dtype):
            raise TypeError("Q codes must be Float4E2M1FN")
        if cutlass.const_expr(q_sf_tensor.element_type != self.sf_dtype):
            raise TypeError("scale factors must be Float8E4M3FN")

        heads = ((h_r, h_k), b)
        w = self.qk_width
        q4 = cute.make_tensor(
            q4_tensor.iterator,
            cute.make_layout((s_q, w, heads), stride=(w * h_q, 1, ((w, w * h_r), w * h_q * s_q))),
        )
        k4 = cute.make_tensor(
            k4_tensor.iterator,
            cute.make_layout((s_k, w, heads), stride=(w * h_k, 1, ((0, w), w * h_k * s_k))),
        )
        q_sf = cute.make_tensor(
            q_sf_tensor.iterator, blockscaled_utils.tile_atom_to_shape_SF(q4.shape, SF_VEC)
        )
        k_sf = cute.make_tensor(
            k_sf_tensor.iterator,
            blockscaled_utils.tile_atom_to_shape_SF((s_k, w, (h_k, b)), SF_VEC),
        )
        # Codes per value channel: pv_width per 128-key tile.
        s_v = s_kp * self.blocks
        v4 = cute.make_tensor(
            v4_tensor.iterator,
            cute.make_layout((d, s_v, heads), stride=(s_v, 1, ((0, d * s_v), d * s_v * h_k))),
        )
        if cutlass.const_expr(self.pv_fp8):
            # FP8 values in their natural (key, KV head, channel) order.
            v4 = cute.make_tensor(
                v4_tensor.iterator,
                cute.make_layout((d, s_k, heads), stride=(1, d * h_k, ((0, d), d * h_k * s_k))),
            )
        if cutlass.const_expr(self.bias_in_values):
            # Per KV head the value channels and the sum rows, each over the padded keys.
            rows = d + SUM_COLS
            v4 = cute.make_tensor(
                v4_tensor.iterator,
                cute.make_layout(
                    (rows, s_k, heads), stride=(s_kp, 1, ((0, rows * s_kp), rows * s_kp * h_k))
                ),
            )
        v_sf = cute.make_tensor(
            v_sf_tensor.iterator,
            blockscaled_utils.tile_atom_to_shape_SF((d, s_v, (h_k, b)), SF_VEC),
        )
        o = cute.make_tensor(
            o_tensor.iterator,
            cute.make_layout((s_q, d, heads), stride=(d * h_q, 1, ((d, d * h_r), d * h_q * s_q))),
        )
        mQ = cute.make_tensor(q_tensor.iterator, o.layout)
        output_tma = None
        if cutlass.const_expr(self.tma_output):
            tile = (32, 64)
            tiled_layout = sm100_utils.make_smem_layout_epi(
                self.o_dtype, utils.LayoutEnum.ROW_MAJOR, tile, 1
            )
            layout = cute.slice_(tiled_layout, (None, None, 0))
            atom, tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), o, layout, tile
            )
            output_tma = (tensor, atom, layout)
        pitch = ORIG_PITCH
        mK = cute.make_tensor(
            k_tensor.iterator,
            cute.make_layout(
                (s_k, pitch, heads), stride=(pitch * h_k, 1, ((0, pitch), pitch * h_k * s_k))
            ),
        )
        mV = cute.make_tensor(v_tensor.iterator, mK.layout)
        per_query = cute.make_layout((s_q, heads), stride=(h_q, ((1, h_r), h_q * s_q)))
        mQMult = cute.make_tensor(q_mult_tensor.iterator, per_query)
        mQShift = cute.make_tensor(q_shift_tensor.iterator, per_query)
        mKBias = cute.make_tensor(
            k_bias_tensor.iterator,
            cute.make_layout((s_kp, heads), stride=(1, ((s_kp, s_kp * h_r), s_kp * h_q))),
        )
        sw_ = SEED_WIDTH
        mQSeed = cute.make_tensor(
            q_seed_tensor.iterator,
            cute.make_layout(
                (s_q, sw_, heads), stride=(sw_ * h_q, 1, ((sw_, sw_ * h_r), sw_ * h_q * s_q))
            ),
        )
        mKBias16 = cute.make_tensor(
            k_bias16_tensor.iterator,
            cute.make_layout(
                (s_kp, sw_, heads),
                stride=(sw_, 1, ((sw_ * s_kp, sw_ * s_kp * h_r), sw_ * s_kp * h_q)),
            ),
        )
        per_channel = cute.make_layout((d, heads), stride=(1, ((0, d), d * h_k)))
        mVScale = cute.make_tensor(v_scale_tensor.iterator, per_channel)
        mSfTable = cute.make_tensor(
            sf_table_tensor.iterator, cute.make_layout((4, 256), stride=(1, 4))
        )

        scheduled_queries = s_q
        if cutlass.const_expr(self.pack_query_tail):
            scheduled_queries = (s_q // (2 * TILE)) * (2 * TILE)
        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((scheduled_queries, d, heads)), self.cta_tiler, self.is_persistent
        )
        if cutlass.const_expr(self.pack_query_tail):
            self.tile_sched_params.packed_tail = (8, 8)
        if cutlass.const_expr(self.kv_multicast):
            grid = ((grid[0] // 2) * 2, 1, 1)
        if cutlass.const_expr(self.tail_config is not None):
            self.tile_sched_params.tail_config = self.tail_config
            self.tile_sched_params.tail_cluster = 2
            grid = (self.tail_config[0], 1, 1)

        cta_group = tcgen05.CtaGroup.ONE
        qk_tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.fp4_dtype,
            self.fp4_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC,
            cta_group,
            self.qk_mma_tiler[:2],
        )
        pv_sf_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.fp4_dtype,
            self.fp4_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC,
            cta_group,
            self.pv_mma_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        pv_tiled_mma = pv_sf_mma
        if cutlass.const_expr(self.pv_fp8):
            v_major_mode = (
                OperandMajorMode.K
                if self.bias_in_values
                else utils.LayoutEnum.from_tensor(v4).mma_major_mode()
            )
            pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.p_dtype,
                self.p_dtype,
                OperandMajorMode.K,
                v_major_mode,
                self.acc_dtype,
                cta_group,
                self.pv_mma_tiler[:2],
                tcgen05.OperandSource.TMEM,
            )

        # The block of ones that the PV product reads as its columns behind the value channels:
        # at least as many bytes as the value rows of one K phase of the product (32 or 64
        # keys).
        self.ones_elems = (
            TILE * self.head_dim // 2 if self.shared_s and not self.bias_in_values else 128
        )
        ones_elems = self.ones_elems

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (qk_tiled_mma.thr_id.shape,)
        )

        if cutlass.const_expr(self.kv_paired):
            qk_swizzle = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128
                if self.wide_qk
                else tcgen05.SmemLayoutAtomKind.K_SW32,
                self.fp4_dtype,
            )
            qk_m, qk_n, qk_k = self.qk_mma_tiler
            q_shape = qk_tiled_mma.partition_shape_A((qk_m, qk_k))
            k_shape = qk_tiled_mma.partition_shape_B((qk_n, qk_k))
            q_smem_layout_staged = tcgen05.tile_to_mma_shape(
                qk_swizzle, cute.append(q_shape, self.q_stage), order=(1, 2, 3)
            )
            k_smem_layout_staged = tcgen05.tile_to_mma_shape(
                qk_swizzle, cute.append(k_shape, self.kv_stage), order=(1, 2, 3)
            )
        else:
            q_smem_layout_staged = sm100_utils.make_smem_layout_a(
                qk_tiled_mma, self.qk_mma_tiler, self.fp4_dtype, self.q_stage
            )
            k_smem_layout_staged = sm100_utils.make_smem_layout_b(
                qk_tiled_mma, self.qk_mma_tiler, self.fp4_dtype, self.kv_stage
            )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.p_dtype, self.kv_stage
        )
        if cutlass.const_expr(self.bias_in_values):
            # Rows of 128 keys, 128-byte swizzled in groups of eight rows: the B operand of a
            # product that is wider than the helpers above build.
            v_smem_layout_staged = cute.tile_to_shape(
                tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.p_dtype),
                (self.v_rows, TILE, 1, self.kv_stage),
                (0, 1, 2, 3),
            )
        q_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            qk_tiled_mma, self.qk_mma_tiler, SF_VEC, self.q_stage
        )
        k_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            qk_tiled_mma, self.qk_mma_tiler, SF_VEC, self.kv_stage
        )
        v_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            pv_sf_mma, self.pv_mma_tiler, SF_VEC, self.kv_stage
        )
        # One stage per softmax warpgroup.
        p_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            pv_sf_mma, self.pv_mma_tiler, SF_VEC, 2
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, self.p_dtype, 1
        )
        # K and V tiles alternate in the same staged buffers. With FP8 values and one NVFP4
        # block per key the V tile is the larger one, and the K stages sit at its pitch.
        k_buffer_size = cute.cosize(k_smem_layout_staged)
        if cutlass.const_expr(self.kv_paired):
            k_smem_layout_staged = cute.append(
                cute.select(k_smem_layout_staged, mode=[0, 1, 2]),
                cute.make_layout(self.kv_stage, stride=PACKED_KV_SLOT * 2),
            )
            v_smem_layout_staged = cute.append(
                cute.select(v_smem_layout_staged, mode=[0, 1, 2]),
                cute.make_layout(self.kv_stage, stride=PACKED_KV_SLOT),
            )
            k_sf_smem_layout_staged = cute.append(
                cute.select(k_sf_smem_layout_staged, mode=[0, 1, 2]),
                cute.make_layout(self.kv_stage, stride=PACKED_KV_SLOT),
            )
            k_buffer_size = 0
        if cutlass.const_expr(
            not self.kv_paired and ((self.pv_fp8 and not self.pair) or self.bias_in_values)
        ):
            v_tile_bytes = cute.size_in_bytes(
                self.p_dtype, cute.select(v_smem_layout_staged, mode=[0, 1, 2])
            )
            k_stage_stride = v_tile_bytes * 8 // self.fp4_dtype.width
            k_smem_layout_staged = cute.append(
                cute.select(k_smem_layout_staged, mode=[0, 1, 2]),
                cute.make_layout(self.kv_stage, stride=k_stage_stride),
            )
            k_buffer_size = self.kv_stage * k_stage_stride
        if cutlass.const_expr(
            (
                not self.kv_paired
                and k_buffer_size * self.fp4_dtype.width
                != cute.cosize(v_smem_layout_staged) * self.p_dtype.width
            )
            or (
                not self.pv_fp8
                and cute.cosize(k_sf_smem_layout_staged) != cute.cosize(v_sf_smem_layout_staged)
            )
        ):
            raise RuntimeError("K and V tiles must have the same shared-memory footprint")

        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        cluster_shape = self.cluster_layout_vmnk.shape

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q4, q_smem_layout, self.qk_mma_tiler, qk_tiled_mma, cluster_shape
        )
        q_sf_smem_layout = cute.slice_(q_sf_smem_layout_staged, (None, None, None, 0))
        tma_atom_q_sf, tma_tensor_q_sf = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q_sf,
            q_sf_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            cluster_shape,
            internal_type=cutlass.Int16,
        )
        query_tail_atoms = None
        if cutlass.const_expr(self.pack_query_tail):
            tail_q_len = 2 * TILE
            tail_heads = ((1, h_k), 1)
            tail_q = cute.make_tensor(
                packed_q4.iterator,
                cute.make_layout(
                    (tail_q_len, w, tail_heads),
                    stride=(w * h_k, 1, ((0, w), w * h_k * tail_q_len)),
                ),
            )
            tail_sf = cute.make_tensor(
                packed_qsf.iterator,
                blockscaled_utils.tile_atom_to_shape_SF(tail_q.shape, SF_VEC),
            )
            tail_atom_q, tail_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op, tail_q, q_smem_layout, self.qk_mma_tiler, qk_tiled_mma, cluster_shape
            )
            tail_atom_sf, tail_tensor_sf = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                tail_sf,
                q_sf_smem_layout,
                self.qk_mma_tiler,
                qk_tiled_mma,
                cluster_shape,
                internal_type=cutlass.Int16,
            )
            query_tail_atoms = (tail_atom_q, tail_tensor_q, tail_atom_sf, tail_tensor_sf)
        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, k4, k_smem_layout, self.qk_mma_tiler, qk_tiled_mma, cluster_shape
        )
        k_sf_smem_layout = cute.slice_(k_sf_smem_layout_staged, (None, None, None, 0))
        tma_atom_k_sf, tma_tensor_k_sf = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            k_sf,
            k_sf_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            cluster_shape,
            internal_type=cutlass.Int16,
        )
        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        if cutlass.const_expr(self.bias_in_values):
            tma_atom_v, tma_tensor_v = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), v4, v_smem_layout, (self.v_rows, TILE)
            )
        else:
            tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, v4, v_smem_layout, self.pv_mma_tiler, pv_tiled_mma, cluster_shape
            )
        v_sf_smem_layout = cute.slice_(v_sf_smem_layout_staged, (None, None, None, 0))
        tma_atom_v_sf, tma_tensor_v_sf = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            v_sf,
            v_sf_smem_layout,
            self.pv_mma_tiler,
            pv_sf_mma,
            cluster_shape,
            internal_type=cutlass.Int16,
        )
        # Original BF16 K and V tiles for the exact keys: rows contiguous, one stage.
        orig_tile = (TILE, pitch)
        orig_smem_layout = cute.make_layout(orig_tile, stride=(pitch, 1))
        tma_atom_ko, tma_tensor_ko = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mK, orig_smem_layout, orig_tile
        )
        tma_atom_vo, tma_tensor_vo = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mV, orig_smem_layout, orig_tile
        )
        self.tma_copy_orig_bytes = cute.size_in_bytes(cutlass.BFloat16, orig_smem_layout)
        kb_smem_layout = cute.make_layout(TILE)
        tma_atom_kb, tma_tensor_kb = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mKBias, kb_smem_layout, (TILE,)
        )
        self.tma_copy_kb_bytes = cute.size_in_bytes(Float32, kb_smem_layout)
        # The BF16 product that adds the bias: per-row seeds (A) times the bias tile (B).
        bf16 = cutlass.BFloat16
        bias_mma = sm100_utils.make_trivial_tiled_mma(
            bf16,
            bf16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.acc_dtype,
            cta_group,
            self.bias_tiler[:2],
            tcgen05.OperandSource.SMEM,
        )
        seed_smem_layout_staged = sm100_utils.make_smem_layout_a(
            bias_mma, self.bias_tiler, bf16, self.q_stage
        )
        kb16_smem_layout_staged = sm100_utils.make_smem_layout_b(
            bias_mma, self.bias_tiler, bf16, self.kv_stage if self.bias_with_k else KB_STAGES
        )
        seed_smem_layout = cute.select(seed_smem_layout_staged, mode=[0, 1, 2])
        kb16_smem_layout = cute.select(kb16_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_seed, tma_tensor_seed = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, mQSeed, seed_smem_layout, self.bias_tiler, bias_mma, cluster_shape
        )
        tma_atom_kb16, tma_tensor_kb16 = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, mKBias16, kb16_smem_layout, self.bias_tiler, bias_mma, cluster_shape
        )
        seed_elems = SEED_WIDTH
        kb16_elems = SEED_WIDTH
        seed_tile_bytes = cute.size_in_bytes(bf16, seed_smem_layout)
        if cutlass.const_expr(self.bias_product):
            self.tma_copy_kb_bytes = cute.size_in_bytes(bf16, kb16_smem_layout)
            seed_elems = cute.cosize(seed_smem_layout_staged)
            kb16_elems = cute.cosize(kb16_smem_layout_staged)
        orig_rows = TILE if self.exact_keys > 0 else 1
        vo_rows = TILE if self.value_keys > 0 else 1

        self.tma_copy_q_bytes = cute.size_in_bytes(
            self.fp4_dtype, q_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, q_sf_smem_layout)
        if cutlass.const_expr(self.bias_product):
            self.tma_copy_q_bytes += seed_tile_bytes
        self.tma_copy_k_bytes = cute.size_in_bytes(
            self.fp4_dtype, k_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, k_sf_smem_layout)
        if cutlass.const_expr(self.bias_with_k):
            self.tma_copy_k_bytes += cute.size_in_bytes(bf16, kb16_smem_layout)
        self.tma_copy_v_bytes = cute.size_in_bytes(self.p_dtype, v_smem_layout)
        if cutlass.const_expr(not self.pv_fp8):
            self.tma_copy_v_bytes += cute.size_in_bytes(self.sf_dtype, v_sf_smem_layout)

        # The value scales of every (batch, KV head) are kept in shared memory when they fit there;
        # otherwise each correction warp keeps those of the work tile at hand.
        def make_shared_storage(scale_count):
            @cute.struct
            class SharedStorage:
                load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
                load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
                kv_peer_ready: cute.struct.MemRange[
                    Int64, self.kv_stage if self.kv_multicast else 0
                ]
                mma_s0_mbar_ptr: cute.struct.MemRange[Int64, 2]
                mma_s1_mbar_ptr: cute.struct.MemRange[Int64, 2]
                p0_mma_mbar_ptr: cute.struct.MemRange[Int64, 2]
                p1_mma_mbar_ptr: cute.struct.MemRange[Int64, 2]
                p_tail_mbar_ptr: cute.struct.MemRange[Int64, 2 if self.split_p else 0]
                s0_corr_mbar_ptr: cute.struct.MemRange[Int64, 2]
                s1_corr_mbar_ptr: cute.struct.MemRange[Int64, 2]
                o0_ready_mbar_ptr: cute.struct.MemRange[Int64, 2]
                o1_ready_mbar_ptr: cute.struct.MemRange[Int64, 2]
                load_orig_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.orig_stages]
                load_vorig_mbar_ptr: cute.struct.MemRange[Int64, 2]
                load_kb_mbar_ptr: cute.struct.MemRange[Int64, KB_STAGES * 2]
                mma_corr_mbar_ptr: cute.struct.MemRange[Int64, 2 * 2]
                s0_p1_inplace_barrier_ptr: cute.struct.MemRange[Int64, 2]
                s1_p0_inplace_barrier_ptr: cute.struct.MemRange[Int64, 2]
                qk_sf_inplace_0_barrier_ptr: cute.struct.MemRange[Int64, 2]
                qk_sf_inplace_1_barrier_ptr: cute.struct.MemRange[Int64, 2]
                sf_ready_0_mbar_ptr: cute.struct.MemRange[
                    Int64, 2 * self.qk_sf_chunks if self.sf_warp else 0
                ]
                sf_ready_1_mbar_ptr: cute.struct.MemRange[
                    Int64, 2 * self.qk_sf_chunks if self.sf_warp else 0
                ]
                tmem_holding_buf: Int32
                key_rank: cute.struct.MemRange[Int32, b * h_k]
                key_priority: cute.struct.MemRange[Int32, b * h_k * self.priority_tiles]
                sVec: cute.struct.MemRange[Int32, 2 * TILE * self.vec_cols]
                sVScale: cute.struct.Align[cute.struct.MemRange[Float32, scale_count], 16]
                # Per correction warp, its 32 output rows x 64 channels on the way to global memory.
                sOStage: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16, 4 * 32 * 64 if self.bias_in_values else 0
                    ],
                    1024 if self.tma_output else 128,
                ]
                sKBias: cute.struct.Align[
                    cute.struct.MemRange[Float32, KB_STAGES * TILE], self.buffer_align_bytes
                ]
                sSeed: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, seed_elems], self.buffer_align_bytes
                ]
                sKBias16: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, kb16_elems], self.buffer_align_bytes
                ]
                # The scale-factor table, one copy per softmax warpgroup.
                sSfTable: cute.struct.Align[
                    cute.struct.MemRange[Float32, 2 * 4 * SF_TABLE_ROWS], self.buffer_align_bytes
                ]
                # Original rows: the CTA's 256 queries, and the current K and V tiles.
                sQO: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, 2 * orig_rows * pitch],
                    self.buffer_align_bytes,
                ]
                sKO: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, self.orig_stages * orig_rows * pitch],
                    self.buffer_align_bytes,
                ]
                sVO: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, vo_rows * pitch], self.buffer_align_bytes
                ]
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.fp4_dtype, cute.cosize(q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sQSF: cute.struct.Align[
                    cute.struct.MemRange[self.sf_dtype, cute.cosize(q_sf_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.fp4_dtype, k_buffer_size],
                    self.buffer_align_bytes,
                ]
                sPackedKV: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Uint8, self.kv_stage * PACKED_KV_SLOT if self.kv_paired else 0
                    ],
                    self.buffer_align_bytes,
                ]
                sKSF: cute.struct.Align[
                    cute.struct.MemRange[
                        self.sf_dtype, 0 if self.kv_paired else cute.cosize(k_sf_smem_layout_staged)
                    ],
                    self.buffer_align_bytes,
                ]
                # Behind the K and V stages: the PV product reaches it as an offset from a V stage.
                sOnes: cute.struct.Align[
                    cute.struct.MemRange[self.p_dtype, ones_elems], self.buffer_align_bytes
                ]
                sPSF: cute.struct.Align[
                    cute.struct.MemRange[self.sf_dtype, cute.cosize(p_sf_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            return SharedStorage

        SharedStorage = make_shared_storage(b * h_k * self.head_dim)
        self.scales_in_smem = SharedStorage.size_in_bytes() <= utils.get_smem_capacity_in_bytes(
            "sm_100"
        )
        warp_scales = len(self.correction_warp_ids) * self.head_dim
        SharedStorage = SharedStorage if self.scales_in_smem else make_shared_storage(warp_scales)

        self.shared_storage = SharedStorage

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            pv_sf_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_q_sf,
            tma_tensor_q_sf,
            query_tail_atoms,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_k_sf,
            tma_tensor_k_sf,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_v_sf,
            tma_tensor_v_sf,
            tma_atom_kb,
            tma_tensor_kb,
            tma_atom_seed,
            tma_tensor_seed,
            tma_atom_kb16,
            tma_tensor_kb16,
            bias_mma,
            seed_smem_layout_staged,
            kb16_smem_layout_staged,
            tma_atom_ko,
            tma_tensor_ko,
            tma_atom_vo,
            tma_tensor_vo,
            o,
            output_tma,
            mQ,
            mQMult,
            mQShift,
            mVScale,
            mSfTable,
            packed_kv,
            q_sf_tensor,
            ksf_bounds,
            partials,
            self.problem_size[1],
            self.problem_size[2],
            scale,
            q_smem_layout_staged,
            k_smem_layout_staged,
            v_smem_layout_staged,
            q_sf_smem_layout_staged,
            k_sf_smem_layout_staged,
            v_sf_smem_layout_staged,
            p_sf_smem_layout_staged,
            p_tmem_layout_staged,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(2, 1, 1) if self.kv_multicast else self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        pv_sf_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ4: cute.Tensor,
        tma_atom_q_sf: cute.CopyAtom,
        mQSF: cute.Tensor,
        query_tail_atoms: Tuple,
        tma_atom_k: cute.CopyAtom,
        mK4: cute.Tensor,
        tma_atom_k_sf: cute.CopyAtom,
        mKSF: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mV4: cute.Tensor,
        tma_atom_v_sf: cute.CopyAtom,
        mVSF: cute.Tensor,
        tma_atom_kb: cute.CopyAtom,
        mKBias: cute.Tensor,
        tma_atom_seed: cute.CopyAtom,
        mQSeed: cute.Tensor,
        tma_atom_kb16: cute.CopyAtom,
        mKBias16: cute.Tensor,
        bias_tiled_mma: cute.TiledMma,
        seed_smem_layout_staged: cute.ComposedLayout,
        kb16_smem_layout_staged: cute.ComposedLayout,
        tma_atom_ko: cute.CopyAtom,
        mKO: cute.Tensor,
        tma_atom_vo: cute.CopyAtom,
        mVO: cute.Tensor,
        mO: cute.Tensor,
        output_tma,
        mQ: cute.Tensor,
        mQMult: cute.Tensor,
        mQShift: cute.Tensor,
        mVScale: cute.Tensor,
        mSfTable: cute.Tensor,
        packed_kv: cute.Tensor,
        q_sf_tensor: cute.Tensor,
        ksf_bounds: cute.Tensor,
        partials: cute.Tensor,
        seqlen_q: cutlass.Constexpr[int],
        seqlen_k: cutlass.Constexpr[int],
        scale: Float32,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        q_sf_smem_layout_staged: cute.Layout,
        k_sf_smem_layout_staged: cute.Layout,
        v_sf_smem_layout_staged: cute.Layout,
        p_sf_smem_layout_staged: cute.Layout,
        p_tmem_layout_staged: cute.ComposedLayout,
        tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_q_sf)
            if cutlass.const_expr(self.pack_query_tail):
                cute.nvgpu.cpasync.prefetch_descriptor(query_tail_atoms[0])
                cute.nvgpu.cpasync.prefetch_descriptor(query_tail_atoms[2])
            if cutlass.const_expr(not self.kv_paired):
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k_sf)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v_sf)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        cluster_layout = None
        kv_peer_ready = None
        cluster_lead = None
        if cutlass.const_expr(self.kv_multicast):
            cluster_layout = cute.make_layout((2, 1))
            kv_peer_ready = storage.kv_peer_ready.data_ptr()
            cluster_lead = (cute.arch.block_idx()[0] & Int32(1)) == Int32(0)
            if tidx == 0:
                for slot in cutlass.range_constexpr(self.kv_stage):
                    cute.arch.mbarrier_init(kv_peer_ready + slot, 1)

        warp_threads = self.threads_per_warp
        softmax_threads = warp_threads * len(self.softmax0_warp_ids)
        p_tail_base = None
        if cutlass.const_expr(self.split_p):
            p_tail_base = storage.p_tail_mbar_ptr.data_ptr()
            if tidx == 0:
                cute.arch.mbarrier_init(p_tail_base, softmax_threads)
                cute.arch.mbarrier_init(p_tail_base + 1, softmax_threads)
        corr_threads = warp_threads * len(self.correction_warp_ids)
        mma_group = make_thread_cooperative_group(1)

        load_q_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=mma_group,
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        load_q_producer, load_q_consumer = load_q_pipe.make_participants()
        # Both product warps take every K and V tile: a slot is free once both released it.
        load_kv_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(2),
            tx_count=PACKED_KV_SLOT if self.kv_paired else self.tma_copy_k_bytes,
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        load_kv_producer, load_kv_consumer = load_kv_pipe.make_participants()
        _, load_q_consumer_b = load_q_pipe.make_participants()
        _, load_kv_consumer_b = load_kv_pipe.make_participants()
        if cutlass.const_expr(self.sf_warp):
            # The scale-factor warp follows the Q and K tiles without releasing them.
            _, sf_q_consumer = load_q_pipe.make_participants()
            _, sf_kv_consumer = load_kv_pipe.make_participants()
            # Scale factors of a QK product in tensor memory: copied by the scale-factor warp,
            # read by the MMA warp's product.
            sf_ready_0_producer, sf_ready_0_consumer = pipeline.PipelineUmmaAsync.create(
                num_stages=self.qk_sf_chunks,
                producer_group=mma_group,
                consumer_group=mma_group,
                barrier_storage=storage.sf_ready_0_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
            sf_ready_1_producer, sf_ready_1_consumer = pipeline.PipelineUmmaAsync.create(
                num_stages=self.qk_sf_chunks,
                producer_group=mma_group,
                consumer_group=mma_group,
                barrier_storage=storage.sf_ready_1_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        load_kv_full_mbar_ptr = storage.load_kv_mbar_ptr.data_ptr()
        load_kv_empty_mbar_ptr = load_kv_full_mbar_ptr + self.kv_stage
        mma_s0_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.mma_s0_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        mma_s0_producer, mma_s0_consumer = mma_s0_pipe.make_participants()
        # The other stage's product warp only waits for this product to be complete.
        _, s0_done = mma_s0_pipe.make_participants()
        mma_s1_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.mma_s1_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        mma_s1_producer, mma_s1_consumer = mma_s1_pipe.make_participants()
        # The other stage's product warp only waits for this product to be complete.
        _, s1_done = mma_s1_pipe.make_participants()
        p0_mma_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.p0_mma_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        _, p0_mma_consumer = p0_mma_pipe.make_participants()
        p1_mma_producer, p1_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.p1_mma_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # Row vectors of a tile: written to shared memory by the softmax threads, read by the
        # correction thread of the same row.
        s0_corr_pipe = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.s0_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        _, s0_corr_consumer = s0_corr_pipe.make_participants()
        s1_corr_producer, s1_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.s1_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        o0_ready_producer = None
        o0_ready_consumer = None
        o1_ready_producer = None
        o1_ready_consumer = None
        if cutlass.const_expr(self.value_keys > 0):
            # The correction warps hand each PV accumulator to the MMA warp once the tile's exact
            # keys are in it.
            o0_ready_producer, o0_ready_consumer = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=make_thread_cooperative_group(corr_threads),
                consumer_group=mma_group,
                barrier_storage=storage.o0_ready_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
            o1_ready_producer, o1_ready_consumer = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=make_thread_cooperative_group(corr_threads),
                consumer_group=mma_group,
                barrier_storage=storage.o1_ready_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        load_orig_producer = None
        load_orig_consumer = None
        if cutlass.const_expr(self.exact_keys > 0):
            load_orig_producer, load_orig_consumer = pipeline.PipelineAsync.create(
                num_stages=self.orig_stages,
                producer_group=make_thread_cooperative_group(1),
                consumer_group=make_thread_cooperative_group(
                    2 * softmax_threads if self.lite else corr_threads
                ),
                barrier_storage=storage.load_orig_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        load_orig_full_mbar_ptr = storage.load_orig_mbar_ptr.data_ptr()
        load_orig_empty_mbar_ptr = load_orig_full_mbar_ptr + self.orig_stages
        if cutlass.const_expr(self.value_keys > 0):
            # The original value rows complete a barrier of their own, so the exact dot starts
            # as soon as the key rows are in; both buffers are handed back through load_orig.
            pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=make_thread_cooperative_group(1),
                consumer_group=make_thread_cooperative_group(corr_threads),
                barrier_storage=storage.load_vorig_mbar_ptr.data_ptr(),
                defer_sync=True,
            )
        load_vorig_full_mbar_ptr = storage.load_vorig_mbar_ptr.data_ptr()
        load_kb_producer = None
        load_kb_consumer = None
        if cutlass.const_expr(not self.tc_bias):
            # k_bias tiles: loaded by one warp, read by every softmax thread.
            load_kb_producer, load_kb_consumer = pipeline.PipelineAsync.create(
                num_stages=KB_STAGES,
                producer_group=make_thread_cooperative_group(1),
                consumer_group=make_thread_cooperative_group(2 * softmax_threads),
                barrier_storage=storage.load_kb_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        if cutlass.const_expr(self.tc_bias and not self.bias_with_k):
            # The bias tiles are an operand of the MMA warp's products.
            load_kb_producer, load_kb_consumer = pipeline.PipelineTmaUmma.create(
                num_stages=KB_STAGES,
                producer_group=make_thread_cooperative_group(1),
                consumer_group=mma_group,
                tx_count=self.tma_copy_kb_bytes,
                barrier_storage=storage.load_kb_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        load_kb_full_mbar_ptr = storage.load_kb_mbar_ptr.data_ptr()
        load_kb_empty_mbar_ptr = load_kb_full_mbar_ptr + KB_STAGES
        mma_corr_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        mma_corr_producer, mma_corr_consumer = mma_corr_pipe.make_participants()
        # One slot per stage: each product warp keeps to its own.
        mma_corr_producer_b, _ = mma_corr_pipe.make_participants()
        if cutlass.const_expr(self.inplace_p):
            # Softmax0 signals after copying S0 to registers (P1 and its scale factors may then
            # overwrite S0 columns), and the other way around.
            s0_p1_inplace_pipe = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=make_thread_cooperative_group(softmax_threads),
                consumer_group=make_thread_cooperative_group(softmax_threads),
                barrier_storage=storage.s0_p1_inplace_barrier_ptr.data_ptr(),
                defer_sync=True,
            )
            s1_p0_inplace_producer, s1_p0_inplace_consumer = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=make_thread_cooperative_group(softmax_threads),
                consumer_group=make_thread_cooperative_group(softmax_threads),
                barrier_storage=storage.s1_p0_inplace_barrier_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        # Same for the Q/K scale factors of stage j, copied into S(1-j) by the MMA warp.
        qk_sf_inplace_0_pipe = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.qk_sf_inplace_0_barrier_ptr.data_ptr(),
            defer_sync=True,
        )
        _, qk_sf_inplace_0_consumer = qk_sf_inplace_0_pipe.make_participants()
        qk_sf_inplace_1_producer, qk_sf_inplace_1_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.qk_sf_inplace_1_barrier_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # Both softmax warpgroups run the same instructions; these are their ends of the
        # pipelines above, addressed by the warpgroup's stage. Only the softmax warps use
        # them; the barriers of the two stages of a kind are adjacent in the storage.
        softmax_stage = warp_idx // len(self.softmax0_warp_ids)
        other_stage = 1 - softmax_stage
        _, mma_si_consumer = offset_pipeline(mma_s0_pipe, softmax_stage * 2).make_participants()
        pi_mma_producer, _ = offset_pipeline(p0_mma_pipe, softmax_stage * 2).make_participants()
        si_corr_producer, _ = offset_pipeline(s0_corr_pipe, softmax_stage * 2).make_participants()
        si_inplace_producer = None
        si_inplace_consumer = None
        if cutlass.const_expr(self.inplace_p):
            si_inplace_producer, _ = offset_pipeline(
                s0_p1_inplace_pipe, softmax_stage * 2
            ).make_participants()
            _, si_inplace_consumer = offset_pipeline(
                s0_p1_inplace_pipe, other_stage * 2
            ).make_participants()
        si_qk_sf_inplace_producer, _ = offset_pipeline(
            qk_sf_inplace_0_pipe, other_stage * 2
        ).make_participants()
        qk_gate_0 = qk_sf_inplace_0_consumer
        qk_gate_1 = qk_sf_inplace_1_consumer
        if cutlass.const_expr(self.sf_warp):
            qk_gate_0 = sf_ready_0_consumer
            qk_gate_1 = sf_ready_1_consumer
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.correction_warp_ids[0],
            arch=self.arch_str,
        )
        pipeline_init_arrive(cluster_layout, is_relaxed=True)

        sQ = storage.sQ.get_tensor(q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner)
        sQSF = storage.sQSF.get_tensor(q_sf_smem_layout_staged)
        if cutlass.const_expr(self.kv_paired):
            kv_base = storage.sPackedKV.data_ptr()
            sK = cute.make_tensor(
                cute.recast_ptr(kv_base, k_smem_layout_staged.inner, dtype=self.fp4_dtype),
                k_smem_layout_staged.outer,
            )
            sKSF = cute.make_tensor(
                cute.recast_ptr(kv_base + PACKED_K_BYTES, dtype=self.sf_dtype),
                k_sf_smem_layout_staged,
            )
            sV = cute.make_tensor(
                cute.recast_ptr(
                    kv_base + PACKED_V_OFFSET, v_smem_layout_staged.inner, dtype=self.p_dtype
                ),
                v_smem_layout_staged.outer,
            )
            sVSF = cute.make_tensor(
                cute.recast_ptr(kv_base, dtype=self.sf_dtype), v_sf_smem_layout_staged
            )
        else:
            sK = storage.sK.get_tensor(
                k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner
            )
            sKSF = storage.sKSF.get_tensor(k_sf_smem_layout_staged)
            sV = storage.sK.get_tensor(
                v_smem_layout_staged.outer, swizzle=v_smem_layout_staged.inner
            )
            if cutlass.const_expr(self.pv_fp8):
                sV = cute.make_tensor(
                    cute.recast_ptr(
                        storage.sK.data_ptr(), v_smem_layout_staged.inner, dtype=self.p_dtype
                    ),
                    v_smem_layout_staged.outer,
                )
            sVSF = storage.sKSF.get_tensor(v_sf_smem_layout_staged)
        sPSF = storage.sPSF.get_tensor(p_sf_smem_layout_staged)
        d = self.head_dim
        orig_rows = TILE if self.exact_keys > 0 else 1
        vo_rows = TILE if self.value_keys > 0 else 1
        pitch = ORIG_PITCH
        orig_layout = cute.make_layout((orig_rows, pitch, 1), stride=(pitch, 1, orig_rows * pitch))
        sKO = storage.sKO.get_tensor(
            cute.make_layout(
                (orig_rows, pitch, self.orig_stages), stride=(pitch, 1, orig_rows * pitch)
            )
        )
        sVO = storage.sVO.get_tensor(orig_layout)
        sQO = storage.sQO.get_tensor(cute.make_layout(2 * orig_rows * pitch))
        sKBias = storage.sKBias.get_tensor(cute.make_layout((TILE, KB_STAGES), stride=(1, TILE)))
        # Row vectors of both stages, one slot of vec_cols words per row.
        sVec = storage.sVec.get_tensor(cute.make_layout(2 * TILE * self.vec_cols))
        # The value-scale rows are shared by every work tile in the CTA.
        batch, _, _, query_heads, heads_k = self.problem_size
        all_scales_layout = cute.make_layout(batch * heads_k * self.head_dim)
        sVScale = cute.make_tensor(mVScale.iterator, all_scales_layout)
        if cutlass.const_expr(self.scales_in_smem):
            gVScale = sVScale
            sVScale = storage.sVScale.get_tensor(all_scales_layout)
            for index in cutlass.range(tidx, cute.size(all_scales_layout), self.threads_per_cta):
                sVScale[index] = gVScale[index]
        bias_thr_mma = bias_tiled_mma.get_slice(0)
        tSrSeed = None
        tSrBias = None
        if cutlass.const_expr(self.bias_product):
            sSeed = storage.sSeed.get_tensor(
                seed_smem_layout_staged.outer, swizzle=seed_smem_layout_staged.inner
            )
            sKBias16 = storage.sKBias16.get_tensor(
                kb16_smem_layout_staged.outer, swizzle=kb16_smem_layout_staged.inner
            )
            tSrSeed = bias_thr_mma.make_fragment_A(sSeed)
            tSrBias = bias_thr_mma.make_fragment_B(sKBias16)
        sSfTable = storage.sSfTable.get_tensor(cute.make_layout(2 * 4 * SF_TABLE_ROWS))
        # Word view of the P scale factors: stage, group of 64 codes, row % 32, row // 32.
        psf_groups = self.pv_width // 64
        sPSF_words = cute.make_tensor(
            cute.recast_ptr(sPSF.iterator, dtype=Int32),
            cute.make_layout(
                (4, 32, psf_groups, 2),
                stride=(1, 4, SF_WORDS_PER_GROUP, SF_WORDS_PER_GROUP * psf_groups),
            ),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        tSrQ, tSrK, qk_code_bases = None, None, None
        if cutlass.const_expr(self.wide_qk):
            q_codes = cute.recast_ptr(storage.sQ.data_ptr(), dtype=cutlass.Uint8)
            qk_code_bases = (Int32(q_codes.toint()), Int32(kv_base.toint()))
        else:
            tSrQ = qk_thr_mma.make_fragment_A(sQ)
            tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = None
        if cutlass.const_expr(not self.bias_in_values):
            tOrV = pv_thr_mma.make_fragment_B(sV)
        # The block of ones as words: every byte is the E4M3 code of 1.
        ones_words = cute.make_tensor(
            cute.recast_ptr(storage.sOnes.data_ptr(), dtype=Int32),
            cute.make_layout(self.ones_elems // 4),
        )

        def make_tmem_tensors(self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr):
            qk_acc_shape = qk_thr_mma.partition_shape_C(self.qk_mma_tiler[:2])
            tStS_fake = qk_thr_mma.make_fragment_C(qk_acc_shape)
            tStS = cute.make_tensor(tmem_ptr + self.tmem_s0_offset, tStS_fake.layout)
            pv_acc_shape = pv_thr_mma.partition_shape_C(self.pv_mma_tiler[:2])
            tOtO = pv_thr_mma.make_fragment_C(pv_acc_shape)
            tStS0 = cute.make_tensor(tmem_ptr + self.tmem_s0_offset, tStS.layout)
            tStS1 = cute.make_tensor(tmem_ptr + self.tmem_s1_offset, tStS.layout)
            tOtO0 = cute.make_tensor(tmem_ptr + self.tmem_o0_offset, tOtO.layout)
            tOtO1 = cute.make_tensor(tmem_ptr + self.tmem_o1_offset, tOtO.layout)
            tP = cute.make_tensor(tStS.iterator, p_tmem_layout_staged.outer)
            tOrP = pv_thr_mma.make_fragment_A(tP)[None, None, None, 0]
            tOrP0 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.tmem_p0_offset, dtype=tOrP.dtype), tOrP.layout
            )
            tOrP1 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.tmem_p1_offset, dtype=tOrP.dtype), tOrP.layout
            )
            return tStS, tStS0, tStS1, tOtO0, tOtO1, tOrP0, tOrP1

        tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        pipeline_init_wait(cluster_layout)
        all_kv_tiles = (seqlen_k + TILE - 1) // TILE
        tmem.allocate(self.num_tmem_alloc_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        cute.arch.inline_ptx("griddepcontrol.wait;")
        heads_k = self.problem_size[4]
        # Per (batch, KV head): the largest key scale and the tiles to take first; the warps
        # share the KV heads.
        all_heads = self.problem_size[0] * heads_k
        head_bounds = storage.key_rank.get_tensor(cute.make_layout(all_heads))
        key_priority = storage.key_priority.get_tensor(
            cute.make_layout((self.priority_tiles, all_heads))
        )
        for ranked in cutlass.range(warp_idx, all_heads, self.threads_per_cta // 32, unroll=1):
            if cutlass.const_expr(self.priority_tiles == 4):
                self.select_priority_tiles(ksf_bounds, head_bounds, key_priority, ranked)
            else:
                rank = Int32(0)
                for tile in cutlass.range(cute.arch.lane_idx(), all_kv_tiles, 32):
                    rank = max(rank, ksf_bounds[ranked * all_kv_tiles + tile])
                rank = cute.arch.warp_redux_sync(rank, "max")
                if cute.arch.lane_idx() == 0:
                    head_bounds[ranked] = rank
        cute.arch.sync_threads()
        if warp_idx >= self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.load_warp_id:
            tail_stages = None
            if cutlass.const_expr(self.pack_query_tail):
                tail_stages = self.packed_query_partitions(query_tail_atoms, qk_thr_mma, sQ, sQSF)
            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                partial_slot, packed_query_head = curr_block_coord[1]
                first_kv, kv_tiles = self.key_tile_range(partial_slot, all_kv_tiles)
                gQ = cute.flat_divide(mQ4, cute.select(self.qk_mma_tiler, mode=[0, 2]))
                tQsQ, tQgQ_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQ, 0, 3),
                    cute.group_modes(qk_thr_mma.partition_A(gQ), 0, 3),
                )
                tQgQ = tQgQ_all[None, None, 0, curr_block_coord[2]]
                if cutlass.const_expr(self.bias_product):
                    gSeed = cute.flat_divide(mQSeed, cute.select(self.bias_tiler, mode=[0, 2]))
                    tSDsSD, tSDgSD_all = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_seed,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sSeed, 0, 3),
                        cute.group_modes(bias_thr_mma.partition_A(gSeed), 0, 3),
                    )
                    tSDgSD = tSDgSD_all[None, None, 0, curr_block_coord[2]]
                gQSF = cute.local_tile(
                    mQSF, cute.select(self.qk_mma_tiler, mode=[0, 2]), (None, None, None)
                )
                tQsQSF, tQgQSF_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_q_sf,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQSF, 0, 3),
                    cute.group_modes(qk_thr_mma.partition_A(gQSF), 0, 3),
                )
                tQsQSF = cute.filter_zeros(tQsQSF)
                tQgQSF_all = cute.filter_zeros(tQgQSF_all)
                # The scale-factor layouts flatten the head and batch modes; rebuild the
                # linear index (h_r, h_k, b for Q; h_k, b for K and V).
                sf_l_q = cute.make_layout(
                    mQ4.shape[2],
                    stride=((1, mQ4.shape[2][0][0]), cute.size(mQ4.shape[2][0])),
                )(curr_block_coord[2])
                sf_l_k = cute.make_layout(mK4.shape[2], stride=((0, 1), mK4.shape[2][0][1]))(
                    curr_block_coord[2]
                )
                tQgQSF = tQgQSF_all[None, None, 0, sf_l_q]
                packed_head = packed_kv.iterator + Int64(sf_l_k) * all_kv_tiles * PACKED_KV_SLOT
                if cutlass.const_expr(self.priority_tiles == 4):
                    prime = [key_priority[i, sf_l_k] for i in range(self.priority_tiles)]
                else:
                    best = Int32(0xFFFFFF) - (head_bounds[sf_l_k] & Int32(0xFFFFFF))
                    prime = (_select_i32(best < seqlen_k // TILE, best, 0),)
                first_slot = self.key_tile_slot(first_kv, prime)

                q0_coord = 2 * curr_block_coord[0]
                q0_handle = load_q_producer.acquire_and_advance()
                query_stages = (tma_atom_q, tQgQ, tQsQ, tma_atom_q_sf, tQgQSF, tQsQSF)
                self.load_query_stage(
                    query_stages, tail_stages, packed_query_head, q0_coord, q0_handle
                )
                if cutlass.const_expr(self.bias_product):
                    cute.copy(
                        tma_atom_seed,
                        tSDgSD[None, q0_coord],
                        tSDsSD[None, q0_handle.index],
                        tma_bar_ptr=q0_handle.barrier,
                    )
                k_handle = load_kv_producer.acquire_and_advance()
                self.load_packed_slot(
                    kv_base,
                    packed_head + Int64(first_slot) * PACKED_KV_SLOT,
                    k_handle,
                    kv_peer_ready,
                    cluster_lead,
                    packed_query_head == 0,
                )
                q1_coord = q0_coord + 1
                q1_handle = load_q_producer.acquire_and_advance()
                self.load_query_stage(
                    query_stages, tail_stages, packed_query_head, q1_coord, q1_handle
                )
                if cutlass.const_expr(self.bias_product):
                    cute.copy(
                        tma_atom_seed,
                        tSDgSD[None, q1_coord],
                        tSDsSD[None, q1_handle.index],
                        tma_bar_ptr=q1_handle.barrier,
                    )
                for kv_coord in cutlass.range(1, kv_tiles, 1, unroll=1):
                    # The ring runs a few tiles ahead of the products: poll for a free slot
                    # with a short sleep instead of waking on every barrier event.
                    slot_free = load_kv_producer.try_acquire()
                    while not slot_free:
                        cute.arch.inline_ptx(f"nanosleep.u32 {LOAD_POLL_NS};")
                        slot_free = load_kv_producer.try_acquire()
                    k_handle = load_kv_producer.acquire_and_advance(slot_free)
                    src_slot = self.key_tile_slot(first_kv + kv_coord, prime)
                    self.load_packed_slot(
                        kv_base,
                        packed_head + Int64(src_slot) * PACKED_KV_SLOT,
                        k_handle,
                        kv_peer_ready,
                        cluster_lead,
                        packed_query_head == 0,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            tStS, tStS0, tStS1, tOtO0, tOtO1, tOrP0, tOrP1 = make_tmem_tensors(
                self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            q_sf_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
                qk_tiled_mma,
                self.qk_mma_tiler,
                SF_VEC,
                cute.slice_(q_sf_smem_layout_staged, (None, None, None, 0)),
            )
            k_sf_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
                qk_tiled_mma,
                self.qk_mma_tiler,
                SF_VEC,
                cute.slice_(k_sf_smem_layout_staged, (None, None, None, 0)),
            )
            tCtQSF0 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.tmem_qk0_sf_offset, dtype=self.sf_dtype),
                q_sf_tmem_layout,
            )
            tCtKSF0 = cute.make_tensor(
                cute.recast_ptr(
                    tmem_ptr + self.tmem_ksf_offset,
                    dtype=self.sf_dtype,
                ),
                k_sf_tmem_layout,
            )
            own_copy_q, own_sq, own_dq = self.s2t_copy_and_partition(sQSF, tCtQSF0)
            own_copy_k, own_sk, own_dk = self.s2t_copy_and_partition(sKSF, tCtKSF0)
            if cutlass.const_expr(self.own_sf):
                qk_gate_0 = qk_sf_inplace_0_consumer
            pv_addrs0 = None
            if cutlass.const_expr(self.bias_in_values):
                tmem_base = Int32(tmem_ptr.toint())
                pv_addrs0 = (
                    tmem_base + self.tmem_o0_offset,
                    qk_code_bases[0] if self.wide_qk else tmem_base + self.tmem_p0_offset,
                    Int32((kv_base + PACKED_V_OFFSET).toint()),
                    p_tail_base,
                    Int32(10),
                )
            if cutlass.const_expr(self.shared_s and not self.bias_in_values):
                ones_lane = cute.arch.thread_idx()[0] % self.threads_per_warp
                for w in cutlass.range_constexpr(self.ones_elems // 4 // self.threads_per_warp):
                    ones_words[w * self.threads_per_warp + ones_lane] = Int32(0x38383838)
                cute.arch.fence_view_async_shared()
                tmem_base = Int32(tmem_ptr.toint())
                pv_addrs0 = (
                    tmem_base + self.tmem_o0_offset,
                    tmem_base + self.tmem_p0_offset,
                    Int32(storage.sK.data_ptr().toint()),
                    Int32(storage.sOnes.data_ptr().toint()),
                )
            self.issue_stage(
                0,
                (
                    qk_tiled_mma,
                    pv_tiled_mma,
                    bias_tiled_mma,
                    pv_addrs0,
                    qk_code_bases,
                ),
                (
                    tSrQ,
                    tSrK,
                    tSrSeed,
                    tSrBias,
                    tOrV,
                    (tCtQSF0, own_copy_q, own_sq, own_dq),
                    (tCtKSF0, own_copy_k, own_sk, own_dk),
                    tStS0,
                    tOtO0,
                    tOrP0,
                ),
                (
                    load_q_consumer,
                    load_kv_consumer,
                    qk_gate_0,
                    s1_done,
                    mma_s0_producer,
                    p0_mma_consumer,
                    mma_corr_producer,
                ),
                all_kv_tiles,
                (tile_sched, work_tile),
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Products of the second softmax stage
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.orig_load_warp_id:
            tStS, tStS0, tStS1, tOtO0, tOtO1, tOrP0, tOrP1 = make_tmem_tensors(
                self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            q_sf_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
                qk_tiled_mma,
                self.qk_mma_tiler,
                SF_VEC,
                cute.slice_(q_sf_smem_layout_staged, (None, None, None, 0)),
            )
            k_sf_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
                qk_tiled_mma,
                self.qk_mma_tiler,
                SF_VEC,
                cute.slice_(k_sf_smem_layout_staged, (None, None, None, 0)),
            )
            tCtQSF1 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.tmem_qk1_sf_offset, dtype=self.sf_dtype),
                q_sf_tmem_layout,
            )
            tCtKSF1 = cute.make_tensor(
                cute.recast_ptr(
                    tmem_ptr
                    + (
                        self.tmem_ksf_offset
                        if self.bias_in_values
                        else self.tmem_qk1_sf_offset + self.tmem_qk_sf_cols
                    ),
                    dtype=self.sf_dtype,
                ),
                k_sf_tmem_layout,
            )
            own_copy_q, own_sq, own_dq = self.s2t_copy_and_partition(sQSF, tCtQSF1)
            own_copy_k, own_sk, own_dk = self.s2t_copy_and_partition(sKSF, tCtKSF1)
            if cutlass.const_expr(self.own_sf):
                qk_gate_1 = qk_sf_inplace_1_consumer
            pv_addrs1 = None
            if cutlass.const_expr(self.bias_in_values):
                tmem_base = Int32(tmem_ptr.toint())
                pv_addrs1 = (
                    tmem_base + self.tmem_o1_offset,
                    qk_code_bases[0] + PACKED_K_BYTES
                    if self.wide_qk
                    else tmem_base + self.tmem_p1_offset,
                    Int32((kv_base + PACKED_V_OFFSET).toint()),
                    p_tail_base + 1 if self.split_p else None,
                    Int32(11),
                )
            if cutlass.const_expr(self.shared_s and not self.bias_in_values):
                ones_lane = cute.arch.thread_idx()[0] % self.threads_per_warp
                for w in cutlass.range_constexpr(self.ones_elems // 4 // self.threads_per_warp):
                    ones_words[w * self.threads_per_warp + ones_lane] = Int32(0x38383838)
                cute.arch.fence_view_async_shared()
                tmem_base = Int32(tmem_ptr.toint())
                pv_addrs1 = (
                    tmem_base + self.tmem_o1_offset,
                    tmem_base + self.tmem_p1_offset,
                    Int32(storage.sK.data_ptr().toint()),
                    Int32(storage.sOnes.data_ptr().toint()),
                )
            self.issue_stage(
                1,
                (
                    qk_tiled_mma,
                    pv_tiled_mma,
                    bias_tiled_mma,
                    pv_addrs1,
                    qk_code_bases,
                ),
                (
                    tSrQ,
                    tSrK,
                    tSrSeed,
                    tSrBias,
                    tOrV,
                    (tCtQSF1, own_copy_q, own_sq, own_dq),
                    (tCtKSF1, own_copy_k, own_sk, own_dk),
                    tStS1,
                    tOtO1,
                    tOrP1,
                ),
                (
                    load_q_consumer_b,
                    load_kv_consumer_b,
                    qk_gate_1,
                    s0_done,
                    mma_s1_producer,
                    p1_mma_consumer,
                    mma_corr_producer_b,
                ),
                all_kv_tiles,
                (tile_sched, work_tile),
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Softmax, both warpgroups
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx < self.correction_warp_ids[0]:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            tStS, tStS0, tStS1, tOtO0, tOtO1, tOrP0, tOrP1 = make_tmem_tensors(
                self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            self.softmax(
                softmax_stage,
                p_tail_base + softmax_stage if self.split_p else None,
                qk_thr_mma,
                (
                    tStS,
                    sPSF_words,
                    mQMult,
                    sKBias,
                    mSfTable,
                    sSfTable,
                    sVec,
                    mQ,
                    mQShift,
                    sQO,
                    sKO,
                    pv_thr_mma,
                    tOtO0,
                    q_sf_tensor,
                    head_bounds,
                    cute.recast_ptr(storage.sQ.data_ptr(), dtype=cutlass.Uint8),
                ),
                (mma_si_consumer, si_corr_producer, pi_mma_producer, load_kb_consumer),
                (si_inplace_producer, si_inplace_consumer),
                si_qk_sf_inplace_producer,
                (
                    seqlen_q,
                    seqlen_k,
                    all_kv_tiles,
                    scale,
                    load_orig_full_mbar_ptr,
                    load_orig_empty_mbar_ptr,
                ),
                (tile_sched, work_tile),
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_correction)
            tStS, tStS0, tStS1, tOtO0, tOtO1, tOrP0, tOrP1 = make_tmem_tensors(
                self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            cS = cute.make_identity_tensor(self.qk_mma_tiler[:2])
            tScS = qk_thr_mma.partition_C(cS)
            vec_shape = cute.make_layout((TILE, self.vec_cols))
            tStS_vec_layout = cute.composition(tStS.layout, vec_shape)
            tStS_vec0 = cute.make_tensor(tStS.iterator + self.tmem_vec0_offset, tStS_vec_layout)
            tStS_vec1 = cute.make_tensor(tStS.iterator + self.tmem_vec1_offset, tStS_vec_layout)
            tScS_vec = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, vec_shape))
            tmem_load_vec_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.vec_cols)), self.acc_dtype
            )
            tiled_tmem_load_vec = tcgen05.make_tmem_copy(tmem_load_vec_atom, tStS_vec0)
            thread_idx = tidx % corr_threads
            thr_tmem_load_vec = tiled_tmem_load_vec.get_slice(thread_idx)
            tTMEM_LOAD_VECtS0 = thr_tmem_load_vec.partition_S(tStS_vec0)
            tTMEM_LOAD_VECtS1 = thr_tmem_load_vec.partition_S(tStS_vec1)
            tTMEM_LOAD_VECcS = thr_tmem_load_vec.partition_D(tScS_vec)
            lane = tTMEM_LOAD_VECcS[0][0]
            smem_args = (sQO, sKO, sVO)
            sVecRow0 = cute.make_tensor(
                sVec.iterator + lane * self.vec_cols, cute.make_layout(self.vec_cols)
            )
            sVecRow1 = cute.make_tensor(
                sVec.iterator + (TILE + lane) * self.vec_cols, cute.make_layout(self.vec_cols)
            )
            n_exact = self.value_keys
            stage_rows = None
            o_row_stride = None
            if cutlass.const_expr(self.bias_in_values and self.o_dtype == cutlass.BFloat16):
                stage_rows = storage.sOStage.data_ptr() + (thread_idx // 32) * (32 * 64)
                o_row_stride = mO.stride[0]
            # Each stage's sum columns, addressed like 16 columns of its accumulator.
            tSumO0 = None
            tSumO1 = None
            if cutlass.const_expr(self.shared_s):
                tSumO0 = cute.make_tensor(tmem_ptr + self.tmem_sum0_offset, tOtO0.layout)
                tSumO1 = cute.make_tensor(tmem_ptr + self.tmem_sum1_offset, tOtO0.layout)
            # Parity of the value-row barrier's phase for the tile at hand.
            orig_phase = Int32(0)
            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                head_coord = curr_block_coord[2]
                row0, head0 = self.scheduled_query_row(curr_block_coord, 0, lane, seqlen_q)
                row1, head1 = self.scheduled_query_row(curr_block_coord, 1, lane, seqlen_q)
                tma_info = None
                if cutlass.const_expr(self.tma_output):
                    row_in_warp = lane % 32
                    tma_info = (
                        output_tma,
                        (row0 - row_in_warp, head0),
                        (row1 - row_in_warp, head1),
                    )
                valid0 = True
                valid1 = True
                clamp0 = Int32(0)
                clamp1 = Int32(0)
                if cutlass.const_expr(not self.full_query_tiles):
                    valid0 = row0 < seqlen_q
                    valid1 = row1 < seqlen_q
                    clamp0 = _select_i32(valid0, 0, row0 - seqlen_q + 1)
                    clamp1 = _select_i32(valid1, 0, row1 - seqlen_q + 1)
                    row0 = _select_i32(valid0, row0, seqlen_q - 1)
                    row1 = _select_i32(valid1, row1, seqlen_q - 1)
                q_shift0 = Float32(0.0)
                q_shift1 = Float32(0.0)
                scale_head = head_coord[1] * heads_k + head_coord[0] // (query_heads // heads_k)
                work_scales = cute.make_tensor(
                    sVScale.iterator + scale_head * self.head_dim,
                    cute.make_layout(self.head_dim),
                )
                if cutlass.const_expr(not self.scales_in_smem):
                    # The warp copies the head's scales (four per thread) to its own slot.
                    work_scales = cute.make_tensor(
                        storage.sVScale.data_ptr() + thread_idx // 32 * self.head_dim,
                        cute.make_layout(self.head_dim),
                    )
                    for i in cutlass.range_constexpr(4):
                        work_scales[thread_idx % 32 * 4 + i] = sVScale[
                            scale_head * self.head_dim + thread_idx % 32 * 4 + i
                        ]
                if cutlass.const_expr(n_exact > 0):
                    q_shift0 = mQShift[row0, head_coord]
                    q_shift1 = mQShift[row1, head_coord]
                    self.stage_query_row(sQO, mQ[row0, None, head_coord], lane)
                    self.stage_query_row(sQO, mQ[row1, None, head_coord], TILE + lane)
                    subgroup_sync(self.correction_barrier)
                if cutlass.const_expr(n_exact > 0):
                    orig_handle = load_orig_consumer.wait_and_advance()
                s0_corr_consumer, mma_corr_consumer, o0_ready_producer, den0 = self.correction_step(
                    0,
                    True,
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (tOtO0, sVecRow0, tTMEM_LOAD_VECcS, tSumO0),
                    smem_args,
                    (s0_corr_consumer, mma_corr_consumer, o0_ready_producer),
                    (
                        lane,
                        q_shift0,
                        scale,
                        (load_vorig_full_mbar_ptr, orig_phase) if n_exact > 0 else None,
                    ),
                    Float32(0.0),
                )
                s1_corr_consumer, mma_corr_consumer, o1_ready_producer, den1 = self.correction_step(
                    1,
                    True,
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (tOtO1, sVecRow1, tTMEM_LOAD_VECcS, tSumO1),
                    smem_args,
                    (s1_corr_consumer, mma_corr_consumer, o1_ready_producer),
                    (lane, q_shift1, scale, None),
                    Float32(0.0),
                )
                if cutlass.const_expr(n_exact > 0):
                    orig_handle.release()
                    orig_phase = orig_phase ^ 1
                for i in cutlass.range(1, 1 if self.local_pv_carry else all_kv_tiles, 1, unroll=1):
                    if cutlass.const_expr(n_exact > 0):
                        orig_handle = load_orig_consumer.wait_and_advance()
                    (
                        s0_corr_consumer,
                        mma_corr_consumer,
                        o0_ready_producer,
                        den0,
                    ) = self.correction_step(
                        0,
                        False,
                        pv_thr_mma,
                        tiled_tmem_load_vec,
                        (tOtO0, sVecRow0, tTMEM_LOAD_VECcS, tSumO0),
                        smem_args,
                        (s0_corr_consumer, mma_corr_consumer, o0_ready_producer),
                        (
                            lane,
                            q_shift0,
                            scale,
                            (load_vorig_full_mbar_ptr, orig_phase) if n_exact > 0 else None,
                        ),
                        den0,
                    )
                    (
                        s1_corr_consumer,
                        mma_corr_consumer,
                        o1_ready_producer,
                        den1,
                    ) = self.correction_step(
                        1,
                        False,
                        pv_thr_mma,
                        tiled_tmem_load_vec,
                        (tOtO1, sVecRow1, tTMEM_LOAD_VECcS, tSumO1),
                        smem_args,
                        (s1_corr_consumer, mma_corr_consumer, o1_ready_producer),
                        (lane, q_shift1, scale, None),
                        den1,
                    )
                    if cutlass.const_expr(n_exact > 0):
                        orig_handle.release()
                        orig_phase = orig_phase ^ 1
                s0_corr_consumer, s1_corr_consumer, mma_corr_consumer = self.finish_tile(
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (tOtO0, tOtO1, tSumO0, tSumO1),
                    (sVecRow0, sVecRow1, tTMEM_LOAD_VECcS, work_scales, stage_rows),
                    (s0_corr_consumer, s1_corr_consumer, mma_corr_consumer),
                    (
                        self.query_output_row(mO, row0, head0),
                        self.query_output_row(mO, row1, head1),
                        o_row_stride,
                    ),
                    (valid0, valid1, den0, den1, clamp0, clamp1),
                    (partials, curr_block_coord[1][0], lane),
                    tma_info,
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            if cutlass.const_expr(self.tma_output):
                # Each issuer waits for its pending global writes before the role exits.
                if cute.arch.lane_idx() == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
            tmem.relinquish_alloc_permit()
            subgroup_sync(self.tmem_dealloc_barrier)
            tmem.free(tmem_ptr)
        return

    @cute.jit
    def key_tile_range(self, slot: Int32, all_kv_tiles: Int32):
        first = Int32(0)
        end = all_kv_tiles
        if cutlass.const_expr(self.tail_config is not None):
            _, _, tail_ctas, splits, span, key_tiles, _, _, single_helpers = self.tail_config
            if slot > 0:
                if cutlass.const_expr(span != 0):
                    fragment = slot - 1
                    first = fragment % key_tiles
                    end = min(first + span - fragment % span, key_tiles)
                elif cutlass.const_expr(single_helpers < 0):
                    split = (slot - 1) // tail_ctas
                    first = split * all_kv_tiles // splits
                    end = (split + 1) * all_kv_tiles // splits
                else:
                    split = (slot - 1) // tail_ctas
                    output_cluster = ((slot - 1) % tail_ctas) // 2
                    middle = _select_i32(
                        output_cluster < single_helpers,
                        (all_kv_tiles + 1) // 2,
                        (2 * all_kv_tiles + 2) // 3,
                    )
                    first = _select_i32(split == 0, 0, middle)
                    end = _select_i32(split == 0, middle, all_kv_tiles)
        return first, end - first

    @cute.jit
    def select_priority_tiles(self, ksf_bounds, head_bounds, priority, head):
        """Select four distinct complete tiles by the sum of their scale bytes."""
        length = self.problem_size[2]
        tiles = (length + TILE - 1) // TILE
        rank = Int32(0)
        lane = cute.arch.lane_idx()
        groups = (tiles + 31) // 32
        candidates = [Int32(0) for _ in range(groups)]
        for group in cutlass.range_constexpr(groups):
            index = lane + 32 * group
            local = Int32(0)
            if index < tiles:
                local = ksf_bounds[head * tiles + index]
            rank = max(rank, local)
            candidates[group] = _select_i32(index < length // TILE, local & Int32(0xFFFFFF), 0)
        rank = cute.arch.warp_redux_sync(rank, "max")
        if lane == 0:
            head_bounds[head] = rank

        positions = []
        for selected in cutlass.range_constexpr(self.priority_tiles):
            best = Int32(0)
            for group in cutlass.range_constexpr(groups):
                best = max(best, candidates[group])
            best = cute.arch.warp_redux_sync(best, "max")
            position = Int32(255) - (best & Int32(255))
            for prior in cutlass.range_constexpr(selected):
                position = self.swap_key_tile(position, prior, positions[prior])
            positions.append(position)
            if lane == 0:
                priority[selected, head] = position
            for group in cutlass.range_constexpr(groups):
                candidates[group] = _select_i32(candidates[group] == best, 0, candidates[group])

    @cute.jit
    def swap_key_tile(self, logical, first, second):
        moved = _select_i32(logical == second, first, logical)
        return _select_i32(logical == first, second, moved)

    @cute.jit
    def key_tile_slot(self, logical_tile, prime):
        # The key tiles are taken in slot order: the slots hold the keys of a KV head in groups
        # of decreasing weight factor, which the row references that only move up rely on.
        return logical_tile

    @cute.jit
    def scheduled_query_row(self, coordinate, stage, lane, seqlen_q):
        tile, (_, packed_head), head = coordinate
        row = tile * self.cta_tiler[0] + stage * TILE + lane
        if cutlass.const_expr(self.pack_query_tail):
            packed = packed_head > 0
            tail_row = seqlen_q // (2 * TILE) * (2 * TILE) + lane % PACKED_QUERY_ROWS_PER_HEAD
            tail_head = head[0] + (stage * TILE + lane) // PACKED_QUERY_ROWS_PER_HEAD
            row = _select_i32(packed, tail_row, row)
            head = (_select_i32(packed, tail_head, head[0]), head[1])
        return row, head

    @cute.jit
    def query_output_row(self, output, row, head):
        batch, queries, _, heads_q, _ = self.problem_size
        if cutlass.const_expr(batch * queries * heads_q * self.head_dim * 2 >= 2**31):
            query_head, batch_index = head
            output_row = Int64(batch_index) * queries + Int64(row)
            offset = (output_row * heads_q + Int64(query_head)) * self.head_dim
            return cute.make_tensor(
                output.iterator + cute.assume(offset, divby=self.head_dim),
                cute.make_layout(self.head_dim),
            )
        else:
            return output[row, None, head]

    @cute.jit
    def packed_query_partitions(self, query_tail_atoms, qk_thr_mma, sQ, sQSF):
        atom_q, mQ4, atom_sf, mQSF = query_tail_atoms
        tile_shape = cute.select(self.qk_mma_tiler, mode=[0, 2])
        gQ = cute.flat_divide(mQ4, tile_shape)
        sQ_tiles, gQ_tiles = cute.nvgpu.cpasync.tma_partition(
            atom_q,
            0,
            cute.make_layout(1),
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(qk_thr_mma.partition_A(gQ), 0, 3),
        )
        gSF = cute.local_tile(mQSF, tile_shape, (None, None, None))
        sSF_tiles, gSF_tiles = cute.nvgpu.cpasync.tma_partition(
            atom_sf,
            0,
            cute.make_layout(1),
            cute.group_modes(sQSF, 0, 3),
            cute.group_modes(qk_thr_mma.partition_A(gSF), 0, 3),
        )
        return (
            atom_q,
            gQ_tiles,
            sQ_tiles,
            atom_sf,
            cute.filter_zeros(gSF_tiles),
            cute.filter_zeros(sSF_tiles),
        )

    @cute.jit
    def load_query_stage(self, regular, compacted, packed_head, coordinate, handle):
        if cutlass.const_expr(self.pack_query_tail):
            if packed_head > 0:
                atom_q, gQ, sQ, atom_sf, gSF, sSF = compacted
                kv_head = packed_head - 1
                cute.copy(
                    atom_q,
                    gQ[None, coordinate, 0, (kv_head, 0)],
                    sQ[None, handle.index],
                    tma_bar_ptr=handle.barrier,
                )
                cute.copy(
                    atom_sf,
                    gSF[None, coordinate, 0, kv_head],
                    sSF[None, handle.index],
                    tma_bar_ptr=handle.barrier,
                )
            else:
                self.copy_regular_query_stage(regular, coordinate, handle)
        else:
            self.copy_regular_query_stage(regular, coordinate, handle)

    @cute.jit
    def copy_regular_query_stage(self, regular, coordinate, handle):
        atom_q, gQ, sQ, atom_sf, gSF, sSF = regular
        cute.copy(atom_q, gQ[None, coordinate], sQ[None, handle.index], tma_bar_ptr=handle.barrier)
        cute.copy(
            atom_sf, gSF[None, coordinate], sSF[None, handle.index], tma_bar_ptr=handle.barrier
        )

    @cute.jit
    def load_packed_slot(self, kv_base, src, handle, peer_ready, lead, shared_cluster):
        index = handle.index
        dest = kv_base + index * PACKED_KV_SLOT
        if cutlass.const_expr(self.kv_multicast):
            phase = (handle.count // self.kv_stage) & Int32(1)
            if cutlass.const_expr(self.pack_query_tail):
                # Compacted work is scheduled last and adjacent CTAs use distinct KV heads.
                if shared_cluster:
                    _multicast_packed_kv(dest, src, handle.barrier, peer_ready + index, phase, lead)
                else:
                    _copy_packed_kv(dest, src, handle.barrier)
            else:
                _multicast_packed_kv(dest, src, handle.barrier, peer_ready + index, phase, lead)
        else:
            _copy_packed_kv(dest, src, handle.barrier)

    def s2t_copy_and_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        """Partition a scale-factor tensor for the shared-memory to tensor-memory copy."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), self.sf_dtype
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def kv_producer_acquire_and_advance(
        self, tma_producer, empty_mbar_ptr, full_mbar_ptr, tx_bytes
    ):
        """acquire_and_advance with an explicit transaction size for the V tile."""
        state = tma_producer._PipelineProducer__state.clone()
        cute.arch.mbarrier_wait(empty_mbar_ptr + state.index, state.phase)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr + state.index, tx_bytes)
        tma_producer.advance()
        return state, tma_producer

    @cute.jit
    def issue_stage(
        self,
        stage: int,
        mma_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        all_kv_tiles: Int32,
        sched_args: Tuple,
    ):
        """Every tensor-core product of one softmax stage, issued by that stage's product warp.

        Per work tile, with n key tiles: QK(0), QK(1), then PV(i - 1) and QK(i + 1) for i from 1
        to n - 2, then PV(n - 2) and PV(n - 1). P of tile i is in tensor memory once the
        stage's softmax warpgroup has read the scores of tile i + 1, so PV(i - 1) precedes
        QK(i + 1), whose scores go where that P is. Both product warps walk the K and V tiles
        in the order they are loaded and each releases every tile."""
        (
            qk_tiled_mma,
            pv_tiled_mma,
            bias_tiled_mma,
            pv_addrs,
            qk_code_bases,
        ) = mma_args
        tSrQ, tSrK, tSrSeed, tSrBias, tOrV, tCtQSF, tCtKSF, tStSi, tOtOi, tOrPi = tensor_args
        (
            load_q_consumer,
            load_kv_consumer,
            qk_gate,
            other_done,
            mma_s_producer,
            p_mma_consumer,
            mma_corr_producer,
        ) = pipeline_args
        tile_sched, work_tile = sched_args
        if cutlass.const_expr(stage == 0):
            # Stage 0's first product has no product of stage 1 to follow.
            other_done.advance()
        else:
            # Stage 1 owns the second slot of the hand-off to the correction warps.
            mma_corr_producer.advance()
        while work_tile.is_valid_tile:
            first_kv, kv_tiles = self.key_tile_range(work_tile.tile_idx[1][0], all_kv_tiles)
            more = _select_i32(kv_tiles > 1, 1, 0)
            # The two query stages of a work tile: each product warp takes its own.
            if cutlass.const_expr(stage == 0):
                q_handle = load_q_consumer.wait_and_advance()
                load_q_consumer.advance()
            else:
                load_q_consumer.advance()
                q_handle = load_q_consumer.wait_and_advance()
            tSrQi = tSrQ[None, None, None, q_handle.index] if not self.wide_qk else None
            tSrSeedi = tSrSeed[None, None, None, q_handle.index] if self.bias_product else None
            k_handle = load_kv_consumer.wait_and_advance()
            mma_s_producer, qk_gate, other_done = self.mma_qk_stage(
                stage,
                True,
                qk_tiled_mma,
                (
                    tSrQi,
                    tSrK[None, None, None, k_handle.index] if not self.wide_qk else None,
                    tStSi,
                    tSrSeedi,
                    tSrBias[None, None, None, k_handle.index] if self.bias_product else None,
                    bias_tiled_mma,
                ),
                (tCtQSF, tCtKSF, q_handle.index, k_handle.index),
                (mma_s_producer, qk_gate, other_done),
                qk_code_bases,
            )
            previous_k_handle = k_handle
            if cutlass.const_expr(not self.kv_paired):
                k_handle.release()
            for _ in cutlass.range(0, more, 1, unroll=1):
                k_handle = load_kv_consumer.wait_and_advance()
                mma_s_producer, qk_gate, other_done = self.mma_qk_stage(
                    stage,
                    False,
                    qk_tiled_mma,
                    (
                        tSrQi,
                        tSrK[None, None, None, k_handle.index] if not self.wide_qk else None,
                        tStSi,
                        tSrSeedi,
                        tSrBias[None, None, None, k_handle.index] if self.bias_product else None,
                        bias_tiled_mma,
                    ),
                    (tCtQSF, tCtKSF, q_handle.index, k_handle.index),
                    (mma_s_producer, qk_gate, other_done),
                    qk_code_bases,
                )
                if cutlass.const_expr(not self.shared_s):
                    k_handle.release()
            if cutlass.const_expr(self.local_pv_carry):
                epilogue_handle = mma_corr_producer.acquire_and_advance()
                mma_corr_producer.advance()
            for i in cutlass.range(1, kv_tiles - 1, 1, unroll=1):
                if cutlass.const_expr(self.kv_paired):
                    v_handle = previous_k_handle
                    previous_k_handle = k_handle
                else:
                    v_handle = load_kv_consumer.wait_and_advance()
                mma_corr_producer, p_mma_consumer = self.mma_pv_stage(
                    pv_tiled_mma,
                    i > 1,
                    (
                        tOrPi,
                        None if self.bias_in_values else tOrV[None, None, None, v_handle.index],
                        tOtOi,
                    ),
                    (mma_corr_producer, p_mma_consumer),
                    (pv_addrs, v_handle.index),
                )
                if cutlass.const_expr(self.shared_s and not self.kv_paired):
                    # The K tile of the QK product issued before this PV product.
                    k_handle.release()
                v_handle.release()
                k_handle = load_kv_consumer.wait_and_advance()
                mma_s_producer, qk_gate, other_done = self.mma_qk_stage(
                    stage,
                    False,
                    qk_tiled_mma,
                    (
                        tSrQi,
                        tSrK[None, None, None, k_handle.index] if not self.wide_qk else None,
                        tStSi,
                        tSrSeedi,
                        tSrBias[None, None, None, k_handle.index] if self.bias_product else None,
                        bias_tiled_mma,
                    ),
                    (tCtQSF, tCtKSF, q_handle.index, k_handle.index),
                    (mma_s_producer, qk_gate, other_done),
                    qk_code_bases,
                )
                if cutlass.const_expr(not self.shared_s):
                    k_handle.release()
            if cutlass.const_expr(not self.wide_qk):
                q_handle.release()
            for _ in cutlass.range(0, more, 1, unroll=1):
                if cutlass.const_expr(self.kv_paired):
                    v_handle = previous_k_handle
                else:
                    v_handle = load_kv_consumer.wait_and_advance()
                mma_corr_producer, p_mma_consumer = self.mma_pv_stage(
                    pv_tiled_mma,
                    kv_tiles > 2,
                    (
                        tOrPi,
                        None if self.bias_in_values else tOrV[None, None, None, v_handle.index],
                        tOtOi,
                    ),
                    (mma_corr_producer, p_mma_consumer),
                    (pv_addrs, v_handle.index),
                )
                if cutlass.const_expr(self.shared_s and not self.kv_paired):
                    k_handle.release()
                v_handle.release()
            if cutlass.const_expr(self.kv_paired):
                v_handle = k_handle
            else:
                v_handle = load_kv_consumer.wait_and_advance()
            terminal_phases = None
            if cutlass.const_expr(self.kv_paired and self.last_pv_phases < 4):
                terminal_phases = _select_i32(
                    first_kv + kv_tiles == all_kv_tiles, self.last_pv_phases, 4
                )
            mma_corr_producer, p_mma_consumer = self.mma_pv_stage(
                pv_tiled_mma,
                kv_tiles > 1,
                (
                    tOrPi,
                    None if self.bias_in_values else tOrV[None, None, None, v_handle.index],
                    tOtOi,
                ),
                (mma_corr_producer, p_mma_consumer),
                (pv_addrs, v_handle.index),
                terminal_phases,
            )
            if cutlass.const_expr(self.local_pv_carry):
                epilogue_handle.commit()
            v_handle.release()
            if cutlass.const_expr(self.wide_qk):
                # The stage's P tile lives in the smem of its query codes until the last PV product.
                q_handle.release()
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        if cutlass.const_expr(self.wide_qk and stage == 0):
            # Softmax stage 1 primes this barrier and publishes a final score-drained signal.
            cute.arch.inline_ptx("barrier.cta.sync 8, 160;")

    @cute.jit
    def mma_qk_stage(
        self,
        stage: int,
        first_k_tile: bool,
        tiled_mma: cute.TiledMma,
        tensor_args: Tuple,
        scale_args: Tuple,
        pipeline_args: Tuple,
        qk_code_bases,
    ):
        """The QK product of one key tile of one stage: the bias product, which opens the
        accumulator, then one product per scale-factor chunk as its chunk arrives."""
        tSrQi, tSrK, tStSi, tSrSeedi, tSrBias, bias_tiled_mma = tensor_args
        (tCtQSF, copy_q, sq, dq), (tCtKSF, copy_k, sk, dk), q_index, k_index = scale_args
        mma_si_producer, qk_gate, other_done = pipeline_args
        qk_tiled_mma = cutlass.new_from_mlir_values(
            tiled_mma, cutlass.extract_mlir_values(tiled_mma)
        )
        bias_mma = cutlass.new_from_mlir_values(
            bias_tiled_mma, cutlass.extract_mlir_values(bias_tiled_mma)
        )
        bias_mma.set(tcgen05.Field.ACCUMULATE, False)
        if cutlass.const_expr(self.shared_s):
            # The scale-factor columns are free once the other stage's product is complete,
            # the score tile once that stage's softmax warpgroup has read its scores.
            if cutlass.const_expr(self.bias_in_values and first_k_tile):
                cute.copy(copy_q, sq[(None, None, None, None, q_index)], dq)
            if cutlass.const_expr(not self.bias_in_values or stage == 0):
                other_done.wait_and_advance()
                if cutlass.const_expr(self.bias_in_values):
                    _tmem_acquire()
            if cutlass.const_expr(not self.bias_in_values):
                cute.copy(copy_q, sq[(None, None, None, None, q_index)], dq)
            if cutlass.const_expr(not self.bias_in_values or stage == 0):
                cute.copy(copy_k, sk[(None, None, None, None, k_index)], dk)
            if cutlass.const_expr(self.wide_qk):
                cute.arch.inline_ptx(f"barrier.cta.sync {8 + stage}, 160;")
            else:
                qk_gate.wait_and_advance()
            if cutlass.const_expr(self.bias_in_values):
                _tmem_acquire()
            if cutlass.const_expr(not self.bias_in_values):
                cute.gemm(bias_mma, tStSi, tSrSeedi, tSrBias, tStSi)
        else:
            other_done.wait_and_advance()
            cute.gemm(bias_mma, tStSi, tSrSeedi, tSrBias, tStSi)
        if cutlass.const_expr(self.own_sf and not self.shared_s):
            # The scale factors go where the other stage's softmax warpgroup has just read
            # its scores from.
            qk_gate.wait_and_advance()
            cute.copy(copy_q, sq[(None, None, None, None, q_index)], dq)
            cute.copy(copy_k, sk[(None, None, None, None, k_index)], dk)
        if cutlass.const_expr(self.wide_qk):
            q_base, k_base = qk_code_bases
            score_addr = Int32(tStSi.iterator.toint())
            q_addr = score_addr + (self.tmem_p0_offset if stage == 0 else self.tmem_p1_offset)
            if cutlass.const_expr(first_k_tile):
                _stage_queries_in_tmem(q_addr, q_base + q_index * PACKED_K_BYTES)
            _qk_sw128_ultra(
                score_addr,
                q_addr,
                k_base + k_index * PACKED_KV_SLOT,
                Int32(tCtQSF.iterator.toint()),
                Int32(tCtKSF.iterator.toint()),
            )
        else:
            for c in cutlass.range_constexpr(self.qk_sf_chunks):
                if cutlass.const_expr(not self.own_sf):
                    qk_gate.wait_and_advance()
                kphase = (None, None, c)
                # Without a bias product the first chunk opens the accumulator.
                qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, not self.bias_in_values or c != 0)
                cute.gemm(
                    qk_tiled_mma,
                    tStSi,
                    [tSrQi[kphase], tCtQSF[kphase]],
                    [tSrK[kphase], tCtKSF[kphase]],
                    tStSi,
                )
        mma_si_producer.commit()
        mma_si_producer.advance()
        return mma_si_producer, qk_gate, other_done

    @cute.jit
    def mma_pv_stage(
        self,
        tiled_mma: cute.TiledMma,
        whether_acc: bool,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        raw_args: Tuple,
        terminal_phases=None,
    ):
        """The PV product of one key tile of one stage, on the stage's own slot of the hand-off
        to the correction warps. With one score tile the product is wider than the value
        channels: its last columns multiply P by ones and leave the row sums of P in the
        columns behind the stage's accumulator."""
        tOrPi, tOrVi, tOtOi = tensor_args
        mma_corr_producer, pi_mma_consumer = pipeline_args
        pv_tiled_mma = cutlass.new_from_mlir_values(
            tiled_mma, cutlass.extract_mlir_values(tiled_mma)
        )
        if cutlass.const_expr(not self.local_pv_carry):
            oi_handle = mma_corr_producer.acquire_and_advance()
            mma_corr_producer.advance()
        if cutlass.const_expr(self.wide_qk):
            cute.arch.inline_ptx("barrier.cta.sync {$r0}, 160;", read_only_args=[raw_args[0][4]])
            pi_handle = pi_mma_consumer.wait_and_advance(cutlass.Boolean(True))
        else:
            pi_handle = pi_mma_consumer.wait_and_advance()
        if cutlass.const_expr(self.bias_in_values):
            _tmem_acquire()
        num_kphases = cute.size(tOrPi, mode=[2])
        if cutlass.const_expr(self.bias_in_values):
            (o_addr, p_addr, stages_addr, p_tail_barrier, _), v_index = raw_args
            keys = TILE // num_kphases
            if cutlass.const_expr(self.split_p and (TILE != 128 or num_kphases != 4)):
                raise ValueError("Split P requires four 32-key PV phases")
            # FP32 accumulator, E4M3 operands, both K-major, N, M.
            idesc = (
                (1 << 4)
                | ((self.pv_cols >> 3) << 17)
                | ((TILE >> 4) << 24)
                | ((1 << 29) if keys == 64 else 0)
            )
            v_addr = stages_addr + v_index * (
                PACKED_KV_SLOT if self.kv_paired else self.v_rows * TILE
            )
            first = _select_i32(whether_acc, 1, 0)
            if cutlass.const_expr(self.kv_paired and (keys != 32 or num_kphases != 4)):
                raise ValueError("Packed V requires four 32-key PV phases")
            if cutlass.const_expr(self.wide_qk and not self.split_p and terminal_phases is None):
                _pv_sw128_four_phases(o_addr, p_addr, v_addr, first, idesc)
            else:
                for kphase_idx in cutlass.range_constexpr(num_kphases):
                    issue_phase = True
                    if cutlass.const_expr(
                        terminal_phases is not None and kphase_idx >= self.last_pv_phases
                    ):
                        issue_phase = kphase_idx < terminal_phases
                    if issue_phase:
                        if cutlass.const_expr(self.split_p and kphase_idx == 2):
                            cute.arch.mbarrier_wait(p_tail_barrier, pi_handle.count & Int32(1))
                            _tmem_acquire()
                        phase_p = p_addr + kphase_idx * (keys if self.wide_qk else keys // 4)
                        phase_acc = first if kphase_idx == 0 else Int32(1)
                        if cutlass.const_expr(self.wide_qk):
                            phase_v = v_addr + kphase_idx * keys
                            _pv_smem_sw128_with_sums(o_addr, phase_p, phase_v, phase_acc, idesc)
                        elif cutlass.const_expr(self.kv_paired):
                            phase_v = v_addr + kphase_idx * keys
                            _pv_sw128_with_sums(o_addr, phase_p, phase_v, phase_acc, idesc)
                        else:
                            phase_v = v_addr + kphase_idx * keys
                            _pv_with_sums(o_addr, phase_p, phase_v, phase_v + 16, phase_acc, idesc)
        elif cutlass.const_expr(self.shared_s):
            (o_addr, p_addr, stages_addr, ones_addr), v_index = raw_args
            keys = TILE // num_kphases
            # Four E4M3 codes of P per tensor-memory column; a value row is head_dim bytes.
            p_cols = keys // 4
            v_bytes = keys * self.head_dim
            if cutlass.const_expr(v_bytes > self.ones_elems):
                raise RuntimeError("The block of ones is smaller than one K phase of V")
            # FP32 accumulator, E4M3 operands, K-major A, MN-major B, N, M.
            idesc = (
                (1 << 4)
                | (1 << 16)
                | (((self.head_dim + SUM_COLS) >> 3) << 17)
                | ((TILE >> 4) << 24)
                | ((1 << 29) if keys == 64 else 0)
            )
            v_addr = stages_addr + v_index * (TILE * self.head_dim)
            first = _select_i32(whether_acc, 1, 0)
            for kphase_idx in cutlass.range_constexpr(num_kphases):
                _pv_with_sums(
                    o_addr,
                    p_addr + kphase_idx * p_cols,
                    v_addr + kphase_idx * v_bytes,
                    ones_addr,
                    first if kphase_idx == 0 else Int32(1),
                    idesc,
                )
        else:
            for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                kphase_coord = (None, None, kphase_idx)
                pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, whether_acc or kphase_idx != 0)
                cute.gemm(pv_tiled_mma, tOtOi, tOrPi[kphase_coord], tOrVi[kphase_coord], tOtOi)
        pi_handle.release()
        if cutlass.const_expr(not self.local_pv_carry):
            oi_handle.commit()
        return mma_corr_producer, pi_mma_consumer

    @cute.jit
    def mma_qk(
        self,
        tiled_mma: cute.TiledMma,
        tensor_args: Tuple,
        scale_args: Tuple,
        pipeline_args: Tuple,
        qk_sf_inplace_consumer: pipeline.PipelineConsumer,
    ):
        tSrQi, tSrK, tStSi, tSrSeedi, tSrBias, bias_tiled_mma = tensor_args
        (
            copy_qsf,
            tCsQSF_stage,
            tCtQSF_s2t,
            tCtQSF,
            copy_ksf,
            tCsKSF_stage,
            tCtKSF_s2t,
            tCtKSF,
        ) = scale_args
        mma_si_producer, si_corr_producer = pipeline_args
        qk_tiled_mma = cutlass.new_from_mlir_values(
            tiled_mma, cutlass.extract_mlir_values(tiled_mma)
        )
        # The accumulator is free once its softmax warpgroup has copied the previous tile to
        # registers. The warp already waited for that copy: it is the scale-factor signal of
        # the other stage's product, issued before this one.
        if cutlass.const_expr(self.tc_bias):
            # The bias product needs no scale factors: it opens the accumulator before the
            # wait for the scale-factor columns.
            bias_mma = cutlass.new_from_mlir_values(
                bias_tiled_mma, cutlass.extract_mlir_values(bias_tiled_mma)
            )
            bias_mma.set(tcgen05.Field.ACCUMULATE, False)
            cute.gemm(bias_mma, tStSi, tSrSeedi, tSrBias, tStSi)
        if cutlass.const_expr(self.sf_warp):
            # One product per scale-factor chunk, each as soon as its chunk is in tensor
            # memory.
            for c in cutlass.range_constexpr(self.qk_sf_chunks):
                qk_sf_inplace_consumer.wait_and_advance()
                kphase = (None, None, c)
                qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, self.tc_bias or c != 0)
                cute.gemm(
                    qk_tiled_mma,
                    tStSi,
                    [tSrQi[kphase], tCtQSF[kphase]],
                    [tSrK[kphase], tCtKSF[kphase]],
                    tStSi,
                )
        else:
            qk_sf_inplace_consumer.wait_and_advance()
            cute.copy(copy_qsf, tCsQSF_stage, tCtQSF_s2t)
            cute.copy(copy_ksf, tCsKSF_stage, tCtKSF_s2t)
            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, self.tc_bias)
            cute.gemm(qk_tiled_mma, tStSi, [tSrQi, tCtQSF], [tSrK, tCtKSF], tStSi)
        mma_si_producer.commit()
        mma_si_producer.advance()
        return mma_si_producer, si_corr_producer, qk_sf_inplace_consumer

    @cute.jit
    def mma_pv(
        self,
        tiled_mma: cute.TiledMma,
        whether_acc: bool,
        tensor_args: Tuple,
        scale_args: Tuple,
        pipeline_args: Tuple,
    ):
        tOrPi, tOrVi, tOtOi = tensor_args
        (
            copy_psf,
            tCsPSF_stage,
            tCtPSF_s2t,
            tCtPSF,
            copy_vsf,
            tCsVSF_stage,
            tCtVSF_s2t,
            tCtVSF,
        ) = scale_args
        mma_corr_producer, pi_mma_consumer, o_ready_consumer = pipeline_args
        pv_tiled_mma = cutlass.new_from_mlir_values(
            tiled_mma, cutlass.extract_mlir_values(tiled_mma)
        )
        oi_handle = mma_corr_producer.acquire_and_advance()
        pi_handle = pi_mma_consumer.wait_and_advance()
        # With exact keys the correction warps seed and update the accumulator first.
        exact = self.value_keys > 0
        if cutlass.const_expr(exact):
            ready_handle = o_ready_consumer.wait_and_advance()
        if cutlass.const_expr(not self.pv_fp8):
            cute.copy(copy_psf, tCsPSF_stage, tCtPSF_s2t)
            cute.copy(copy_vsf, tCsVSF_stage, tCtVSF_s2t)
        num_kphases = cute.size(tOrPi, mode=[2])
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            kphase_coord = (None, None, kphase_idx)
            pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, exact or whether_acc or kphase_idx != 0)
            if cutlass.const_expr(self.pv_fp8):
                cute.gemm(pv_tiled_mma, tOtOi, tOrPi[kphase_coord], tOrVi[kphase_coord], tOtOi)
            else:
                cute.gemm(
                    pv_tiled_mma,
                    tOtOi,
                    [tOrPi[kphase_coord], tCtPSF[kphase_coord]],
                    [tOrVi[kphase_coord], tCtVSF[kphase_coord]],
                    tOtOi,
                )
        pi_handle.release()
        if cutlass.const_expr(exact):
            ready_handle.release()
        oi_handle.commit()
        return mma_corr_producer, pi_mma_consumer, o_ready_consumer

    @cute.jit
    def signal_score_read(self, stage, producer):
        """The softmax warps of `stage` have their scores in registers."""
        if cutlass.const_expr(self.wide_qk):
            # Four softmax warps release their scores to the next product warp.
            cute.arch.inline_ptx(
                "barrier.cta.arrive {$r0}, 160;", read_only_args=[Int32(9 - stage)]
            )
        else:
            producer.commit()

    @cute.jit
    def softmax_step(
        self,
        stage: int,
        iter_args: Tuple,
        stats_args: Tuple,
        pipeline_args: Tuple,
        value_args: Tuple,
        atom_args: Tuple,
        tensor_args: Tuple,
        store_prev: bool = False,
        prepared_step: int = -1,
        range_path: bool = True,
    ):
        """One 128-key tile of one softmax warpgroup: scores to packed P."""
        row_sum, row_max, row_code_offset, row_peak = stats_args
        kv_tile, is_last_iter, last_valid_keys = iter_args
        q_mult, octave_mult, raw_headroom, code_mult, reverse_score, lane, lite_args = value_args
        (
            si_peek_status,
            mma_si_consumer,
            si_corr_producer,
            pi_mma_producer,
            inplace_producer,
            inplace_consumer,
            load_kb_consumer,
            qk_sf_inplace_producer,
        ) = pipeline_args
        (
            tiled_tmem_load,
            tiled_tmem_store,
            tiled_tmem_store_vec,
            s_shape,
            vec_shape,
            p_shape,
            carry_copies,
        ) = atom_args
        (
            tTMEM_LOADtS,
            sVecRow,
            tTMEM_STOREtP,
            sKBias,
            sf_table,
            sPSF_words,
            rP_kept,
            p_tail_barrier,
            p_smem,
        ) = tensor_args
        n = self.exact_keys
        neg_inf = -Float32.inf

        mma_si_consumer.wait_and_advance(si_peek_status)
        if cutlass.const_expr(self.bias_in_values):
            _tmem_acquire()
        rS = cute.make_rmem_tensor(s_shape, self.acc_dtype)
        reduced_score_max = Float32(0.0)
        # From the second key tile on, the other stage's product warp is let go as soon as
        # the 32 columns its scale factors go to are in registers. This stage's next product
        # still follows the full load: it comes after the PV product of the P stored below.
        # The first tile has no such P, so it signals after the whole load.
        if cutlass.const_expr(store_prev):
            load_tail, tLoadTail, tail_shape, load_head, tLoadHead, head_shape = lite_args
            rTail = cute.make_rmem_tensor(tail_shape, self.acc_dtype)
            cute.copy(load_tail, tLoadTail, rTail)
            cute.arch.fence_view_async_tmem_load()
            # The columns the other stage's scale factors go to are in registers.
            self.signal_score_read(stage, qk_sf_inplace_producer)
            qk_sf_inplace_producer.advance()
            rHead = cute.make_rmem_tensor(head_shape, self.acc_dtype)
            cute.copy(load_head, tLoadHead, rHead)
            cute.arch.fence_view_async_tmem_load()
            for e in cutlass.range_constexpr(96):
                rS[e] = rHead[e]
            for e in cutlass.range_constexpr(32):
                rS[96 + e] = rTail[e]
        elif cutlass.const_expr(self.local_pv_carry and prepared_step == 1):
            half_load, lo_score, hi_score, half_shape = lite_args
            rLo = cute.make_rmem_tensor(half_shape, self.acc_dtype)
            rHi = cute.make_rmem_tensor(half_shape, self.acc_dtype)
            if cutlass.const_expr(self.wide_qk):
                reduction_layout = cute.make_layout((1, half_shape[1], half_shape[2]))
                lo_max = cute.make_rmem_tensor(reduction_layout, self.acc_dtype)
                hi_max = cute.make_rmem_tensor(reduction_layout, self.acc_dtype)
                cute.copy(half_load, lo_score, (rLo, lo_max))
                cute.copy(half_load, hi_score, (rHi, hi_max))
            else:
                cute.copy(half_load, lo_score, rLo)
                cute.copy(half_load, hi_score, rHi)
            cute.arch.fence_view_async_tmem_load()
            _tmem_release()
            self.signal_score_read(stage, qk_sf_inplace_producer)
            qk_sf_inplace_producer.advance()
            if cutlass.const_expr(self.wide_qk):
                reduced_score_max = cute.arch.fmax(lo_max[0], hi_max[0])
            for index in cutlass.range_constexpr(64):
                rS[index] = rLo[index]
                rS[64 + index] = rHi[index]
        else:
            cute.copy(tiled_tmem_load, tTMEM_LOADtS, rS)
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(self.bias_in_values):
                _tmem_release()
            # S is in registers: its columns may now take the other stage's scale factors and
            # the P of this or of the other stage.
            self.signal_score_read(stage, qk_sf_inplace_producer)
            qk_sf_inplace_producer.advance()
        if cutlass.const_expr(self.bias_in_values and prepared_step not in (0, 1)):
            if (cutlass.const_expr(prepared_step == 2) or is_last_iter) and last_valid_keys < TILE:
                for idx in cutlass.range_constexpr(TILE):
                    rS[idx] = _select_f32(idx < last_valid_keys, rS[idx], Float32(-3.402823466e38))
        if cutlass.const_expr(self.inplace_p):
            inplace_producer.commit()
            inplace_producer.advance()
        if cutlass.const_expr(store_prev):
            # P of the previous tile goes into the score columns just read.
            prev_handle = pi_mma_producer.acquire_and_advance()
            cute.copy(tiled_tmem_store, rP_kept, tTMEM_STOREtP)
            cute.arch.fence_view_async_tmem_store()
            prev_handle.commit()

        # With the bias in the accumulator already and no key pushed out of P, its values
        # stay as they are: the maxima are scaled afterwards and q_mult goes into the
        # exponents.
        raw = self.tc_bias and (n == 0 or self.lite)
        mult = Float32(LOG2_E)
        if cutlass.const_expr(raw):
            mult = q_mult * Float32(LOG2_E)
        if cutlass.const_expr(self.tc_bias and not raw):
            for e in cutlass.range_constexpr(0, TILE, 2):
                rS[e], rS[e + 1] = cute.arch.mul_packed_f32x2((rS[e], rS[e + 1]), (q_mult, q_mult))
        if cutlass.const_expr(not self.tc_bias):
            kb_handle = load_kb_consumer.wait_and_advance()
            for base in cutlass.range_constexpr(0, TILE, SF_VEC):
                rBias = cute.make_rmem_tensor(SF_VEC, Float32)
                rBias.store(
                    cute.make_tensor(
                        sKBias.iterator + kb_handle.index * TILE + base, cute.make_layout(SF_VEC)
                    ).load()
                )
                for j in cutlass.range_constexpr(0, SF_VEC, 2):
                    rS[base + j], rS[base + j + 1] = cute.arch.fma_packed_f32x2(
                        (rS[base + j], rS[base + j + 1]), (q_mult, q_mult), (rBias[j], rBias[j + 1])
                    )
            kb_handle.release()

        # The n largest scores, lowest index first on ties; -1 when the tile runs out of keys.
        rVec = cute.make_rmem_tensor(vec_shape, self.acc_dtype)
        rVec_i32 = cute.recast_tensor(rVec, dtype=Int32)
        for c in cutlass.range_constexpr(self.vec_cols):
            rVec_i32[c] = Int32(0)
        lite_max = neg_inf
        if cutlass.const_expr(n == 1):
            # The largest score sits in the first 16-key block whose maximum equals the tile
            # maximum. Its position there comes from the column maxima (same position in
            # every block) or, with exact value rows, from the 16 scores of that block
            # picked with selects, which is cheaper there than the column maxima.
            blocks = TILE // SF_VEC
            first_max = []
            for blk in cutlass.range_constexpr(blocks):
                base = blk * SF_VEC
                max_a = rS[base]
                max_b = rS[base + 1]
                for j in cutlass.range_constexpr(2, SF_VEC, 2):
                    max_a = cute.arch.fmax(max_a, rS[base + j])
                    max_b = cute.arch.fmax(max_b, rS[base + j + 1])
                first_max.append(cute.arch.fmax(max_a, max_b))
            column_max = []
            if cutlass.const_expr(self.lite):
                for pos in cutlass.range_constexpr(SF_VEC):
                    max_a = rS[pos]
                    for blk in cutlass.range_constexpr(1, blocks):
                        max_a = cute.arch.fmax(max_a, rS[blk * SF_VEC + pos])
                    column_max.append(max_a)
            best = first_max[0]
            for blk in cutlass.range_constexpr(1, blocks):
                best = cute.arch.fmax(best, first_max[blk])
            best_blk = Int32(0)
            for blk in cutlass.range_constexpr(blocks - 1, -1, -1):
                best_blk = _select_i32(first_max[blk] == best, blk, best_blk)
            if cutlass.const_expr(not self.lite):
                for pos in cutlass.range_constexpr(SF_VEC):
                    column_max.append(rS[pos])
                for blk in cutlass.range_constexpr(1, blocks):
                    here = best_blk == blk
                    for pos in cutlass.range_constexpr(SF_VEC):
                        column_max[pos] = _select_f32(here, rS[blk * SF_VEC + pos], column_max[pos])
            best_pos = Int32(0)
            for pos in cutlass.range_constexpr(SF_VEC - 1, -1, -1):
                best_pos = _select_i32(column_max[pos] == best, pos, best_pos)
            # That one score is pushed out of P or, with exact_score_only, replaced by its
            # exact value: block indicator times the change at its position.
            change = Float32(-REMOVED_SCORE)
            if cutlass.const_expr(self.lite):
                key = best_blk * SF_VEC + best_pos
                # The largest of the other scores: every other key is outside the best
                # key's block or outside its column, so the block and column maxima
                # without those two cover exactly the others.
                others = _max_tree(
                    [_select_f32(best_blk == blk, neg_inf, first_max[blk]) for blk in range(blocks)]
                    + [
                        _select_f32(best_pos == pos, neg_inf, column_max[pos])
                        for pos in range(SF_VEC)
                    ]
                )
                change = self.exact_score(stage, lane, kv_tile, key, lite_args) - best
                lite_max = cute.arch.fmax(others, best + change)
            else:
                rVec_i32[2] = best_blk * SF_VEC + best_pos
            penalty = []
            for pos in cutlass.range_constexpr(SF_VEC):
                penalty.append(_select_f32(best_pos == pos, change, 0.0))
            for blk in cutlass.range_constexpr(blocks):
                in_blk = _select_f32(best_blk == blk, 1.0, 0.0)
                for pos in cutlass.range_constexpr(0, SF_VEC, 2):
                    e = blk * SF_VEC + pos
                    rS[e], rS[e + 1] = cute.arch.fma_packed_f32x2(
                        (in_blk, in_blk), (penalty[pos], penalty[pos + 1]), (rS[e], rS[e + 1])
                    )
        else:
            for k in cutlass.range_constexpr(n):
                best = neg_inf
                best_idx = Int32(-1)
                for j in cutlass.range_constexpr(TILE):
                    better = rS[j] > best
                    best_idx = _select_i32(better, j, best_idx)
                    best = cute.arch.fmax(best, rS[j])
                for j in cutlass.range_constexpr(TILE):
                    rS[j] = _select_f32(best_idx == j, neg_inf, rS[j])
                rVec_i32[2 + k] = best_idx

        # Maxima per 16 keys of the scores that stay in P: the row maximum (0 with no score
        # so far) and, through exp, the block scales. With exact_score_only the tile
        # maximum is the larger of the other scores and the exact one.
        block_max = []
        tile_max = lite_max * q_mult if raw else lite_max
        if cutlass.const_expr(self.wide_qk and prepared_step == 1):
            tile_max = reduced_score_max
        elif cutlass.const_expr(self.local_pv_carry):
            tile_max = _tile_max_f32x3([rS[index] for index in range(TILE)])
        elif cutlass.const_expr(not self.lite):
            for blk in cutlass.range_constexpr(TILE // SF_VEC):
                base = blk * SF_VEC
                max_a = rS[base]
                max_b = rS[base + 1]
                for j in cutlass.range_constexpr(2, SF_VEC, 2):
                    max_a = cute.arch.fmax(max_a, rS[base + j])
                    max_b = cute.arch.fmax(max_b, rS[base + j + 1])
                block_max.append(cute.arch.fmax(max_a, max_b))
            if cutlass.const_expr(raw and not self.exp_free_p):
                block_max = [m * q_mult for m in block_max]
            tile_max_a = cute.arch.fmax(
                cute.arch.fmax(block_max[0], block_max[1]),
                cute.arch.fmax(block_max[2], block_max[3]),
            )
            tile_max_b = cute.arch.fmax(
                cute.arch.fmax(block_max[4], block_max[5]),
                cute.arch.fmax(block_max[6], block_max[7]),
            )
            tile_max = cute.arch.fmax(tile_max_a, tile_max_b)
        if cutlass.const_expr(n == 1 and not self.lite):
            # A tile whose only key was removed has no score left.
            tile_max = _select_f32(tile_max < -0.5 * REMOVED_SCORE, neg_inf, tile_max)
        row_peak = cute.arch.fmax(row_peak, tile_max)
        # When one row exceeds its reference, the whole warp rescales. Update
        # eligible references in the same step to reduce later rescaling.
        old_row_max = row_max
        offset = None
        row_advanced = False
        any_row_advanced = True
        if cutlass.const_expr(self.full_range_probability):
            row_max = row_peak
            any_row_advanced = cute.arch.vote_ballot_sync(row_max > old_row_max) != 0
            new_row_max = Float32(0.0)
        elif cutlass.const_expr(self.direct_p_bytes and not range_path):
            # The reference is the row's peak plus its headroom, in the units of the raw scores.
            direct_mult = octave_mult * Float32(8.0)
            if cutlass.const_expr(prepared_step == 0):
                row_max = row_peak + raw_headroom
            else:
                any_row_advanced = cute.arch.vote_ballot_sync(tile_max > row_max) != 0
                if any_row_advanced:
                    row_max = cute.arch.fmax(row_max, row_peak + raw_headroom)
            offset = Float32((LOG2_P8_SCALE_SPLIT + 7.0) * 8.0) - row_max * direct_mult
            new_row_max = Float32(0.0)
        elif cutlass.const_expr(self.local_pv_carry and self.affine_p and range_path):
            delta_raw = row_peak - row_max
            if cutlass.const_expr(prepared_step == 0):
                row_advanced = True
                row_max = tile_max
                top = _reference_top(raw_headroom, code_mult)
                row_code_offset = cute.arch.fma_packed_f32x2(
                    (-row_max, -row_max), (code_mult, code_mult), (top, top)
                )[0]
            else:
                row_advanced = delta_raw > raw_headroom
                if cutlass.const_expr(prepared_step != 1):
                    row_advanced = row_advanced | (row_max == neg_inf)
                any_row_advanced = cute.arch.vote_ballot_sync(row_advanced) != 0
                if any_row_advanced:
                    row_advanced = row_peak > row_max
                    row_max = _select_f32(row_advanced, row_peak, row_max)
                    top = _reference_top(raw_headroom, code_mult)
                    candidate_offset = cute.arch.fma_packed_f32x2(
                        (-row_max, -row_max), (code_mult, code_mult), (top, top)
                    )[0]
                    row_code_offset = _select_f32(row_advanced, candidate_offset, row_code_offset)
            offset = row_code_offset
            relative = abs(offset) >= Float32(2.0**-126)
            if cute.arch.vote_ballot_sync(relative) != 0:
                shift = _select_f32(relative, -row_max, Float32(0.0))
                for index in cutlass.range_constexpr(0, TILE, 2):
                    rS[index], rS[index + 1] = cute.arch.add_packed_f32x2(
                        (rS[index], rS[index + 1]), (shift, shift)
                    )
                offset = _select_f32(relative, _reference_top(raw_headroom, code_mult), offset)
            new_row_max = Float32(0.0)
        elif cutlass.const_expr(self.exp_free_p):
            # The reference is kept in steps (subnormals, so every operation on it is a packed
            # one, which keeps them) and handed on in the units of the scores.
            margin = Float32(self.row_reference_margin * LOG2_E * SCORE_STEPS * STEP)
            tile_steps, moved_max = cute.arch.fma_packed_f32x2(
                (tile_max, tile_max), (q_mult, q_mult), (Float32(0.0), margin)
            )
            if cutlass.const_expr(prepared_step == 0):
                row_max = moved_max
            else:
                row_advanced = tile_steps > row_max
                row_max = _select_f32(row_advanced, moved_max, row_max)
                if cutlass.const_expr(prepared_step != 1):
                    row_max = _select_f32(row_max == neg_inf, 0.0, row_max)
            # The E4M3 convert rounds the weights when the tensor core sums them.
            top = Float32(
                (
                    (LOG2_P8_SCALE_SPLIT + 7.0) * 2048.0 + 128.0
                    if self.affine_p
                    else STEPS_OF_P8_SCALE - (64.0 if self.shared_s else 0.0)
                )
                * STEP
            )
            reference_factor = Float32(-2.0 if self.affine_p else -1.0)
            offset = cute.arch.fma_packed_f32x2(
                (row_max, row_max), (reference_factor, reference_factor), (top, top)
            )[0]
            if cutlass.const_expr(self.bias_in_values):
                if cutlass.const_expr(not self.local_pv_carry):
                    carry_delta = _carry_octaves(old_row_max, row_max)
                    old_row_max = Float32(0.0)
                new_row_max = Float32(0.0)
            else:
                old_row_max, new_row_max = _score_units(old_row_max, row_max)
        else:
            moved_max = tile_max + Float32(self.row_reference_margin)
            row_max = _select_f32(tile_max > row_max, moved_max, row_max)
            row_max = _select_f32(row_max == neg_inf, 0.0, row_max)
            new_row_max = row_max
        if cutlass.const_expr(not self.local_pv_carry):
            vec_i_handle = si_corr_producer.acquire_and_advance()
            if cutlass.const_expr(self.bias_in_values):
                rVec[0] = carry_delta
                sVecRow[0] = rVec_i32[0]
            else:
                rVec[0] = old_row_max
                rVec[1] = new_row_max
                for c in cutlass.range_constexpr(self.vec_cols):
                    sVecRow[c] = rVec_i32[c]
            vec_i_handle.commit()

        if cutlass.const_expr(not self.shared_s):
            row_sum = row_sum * cute.math.exp2((old_row_max - new_row_max) * LOG2_E, fastmath=True)
        minus_max = (0.0 - new_row_max) * LOG2_E

        # NVFP4: per 16 keys an E4M3 scale 448 * max (stored times 2688) and E2M1 codes of
        # p * 2688 / scale, computed as exp2(log2 p + log2(2688 / scale)).
        rP = rP_kept
        if cutlass.const_expr(not self.own_p):
            rP = cute.make_rmem_tensor(p_shape, self.acc_dtype)
        rP_i32 = cute.recast_tensor(rP, dtype=Int32)
        num_blocks = TILE // SF_VEC
        words_per_block = SF_VEC // 8
        # One scale byte per block, block 0 lowest; `sf2_bytes` belongs to the second NVFP4
        # block of P (paired variant).
        sf_bytes = Int64(0)
        sf2_bytes = Int64(0)
        shifts = []
        units = []
        if cutlass.const_expr(self.split_p):
            code_mult = cute.arch.mul_packed_f32x2((q_mult, q_mult), (Float32(2.0), Float32(2.0)))[
                0
            ]
            self.pack_fp8_half(rS, rP_i32, code_mult, offset, 0)
            pi_handle = pi_mma_producer.acquire_and_advance()
            cute.copy(tiled_tmem_store, rP, tTMEM_STOREtP)
            cute.arch.fence_view_async_tmem_store()
            pi_handle.commit()

            self.pack_fp8_half(rS, rP_i32, code_mult, offset, TILE // 2)
            tP_tail = cute.make_tensor(
                tTMEM_STOREtP.iterator + self.tmem_p_code_cols // 2, tTMEM_STOREtP.layout
            )
            cute.copy(tiled_tmem_store, rP, tP_tail)
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(p_tail_barrier)
        elif cutlass.const_expr(self.pv_fp8):
            if cutlass.const_expr(self.full_range_probability):
                scale = Float32(448.0)
                for index in cutlass.range_constexpr(0, TILE, 4):
                    w0 = cute.math.exp2((rS[index] - row_max) * octave_mult, fastmath=True) * scale
                    w1 = (
                        cute.math.exp2((rS[index + 1] - row_max) * octave_mult, fastmath=True)
                        * scale
                    )
                    w2 = (
                        cute.math.exp2((rS[index + 2] - row_max) * octave_mult, fastmath=True)
                        * scale
                    )
                    w3 = (
                        cute.math.exp2((rS[index + 3] - row_max) * octave_mult, fastmath=True)
                        * scale
                    )
                    rP_i32[index // 4] = _e4m3_word(w0, w1, w2, w3)
            elif cutlass.const_expr(self.direct_p_bytes and not range_path):
                for index in range(0, TILE, 4):
                    low = cute.arch.fma_packed_f32x2(
                        (rS[index], rS[index + 1]),
                        (direct_mult, direct_mult),
                        (offset, offset),
                    )
                    high = cute.arch.fma_packed_f32x2(
                        (rS[index + 2], rS[index + 3]),
                        (direct_mult, direct_mult),
                        (offset, offset),
                    )
                    rP_i32[index // 4] = _pack_fp8_linear_codes(low, high)
            elif cutlass.const_expr(self.local_pv_carry and self.affine_p and range_path):
                row_sum = self.pack_fp8(rS, minus_max, rP_i32, row_sum, code_mult, offset, True)
            else:
                row_sum = self.pack_fp8(
                    rS, minus_max, rP_i32, row_sum, q_mult if self.exp_free_p else mult, offset
                )
        if cutlass.const_expr(self.pair and not self.pv_fp8):
            # The first block of P holds PAIR_FIRST_SHARE of p. exp2 of
            # score * LOG2_E + shift is share * p * 2688 / scale: p in units of the first
            # block's code step.
            for blk in cutlass.range_constexpr(num_blocks):
                # The row maximum has p = 1 exactly, which puts its scale on an E4M3 rounding
                # tie; the difference is taken first so that p is exactly 1.
                p_max = cute.math.exp2((block_max[blk] - row_max) * LOG2_E, fastmath=True)
                sf_byte = _scale_byte(p_max * PAIR_FIRST_SHARE)
                rRow = cute.make_rmem_tensor(4, Float32)
                rRow.store(
                    cute.make_tensor(sf_table.iterator + 4 * sf_byte, cute.make_layout(4)).load()
                )
                shifts.append(minus_max + Float32(LOG2_PAIR_FIRST_SHARE) + rRow[0])
                units.append(rRow[1])
                sf_bytes = sf_bytes | (Int64(sf_byte) << Int64(8 * blk))
            row_sum, sf2_bytes = self.pack_pair(rS, shifts, units, sf_table, rP_i32, row_sum, mult)
        if cutlass.const_expr(not self.pair and not self.pv_fp8):
            for blk in cutlass.range_constexpr(num_blocks):
                p_max = cute.math.exp2(block_max[blk] * LOG2_E + minus_max, fastmath=True)
                sf_byte = _scale_byte(p_max)
                rRow = cute.make_rmem_tensor(4, Float32)
                rRow.store(
                    cute.make_tensor(sf_table.iterator + 4 * sf_byte, cute.make_layout(4)).load()
                )
                shifts.append(minus_max + rRow[0])
                units.append(rRow[1])
                sf_bytes = sf_bytes | (Int64(sf_byte) << Int64(8 * blk))
            row_sum = self.pack_single(rS, shifts, units, rP_i32, row_sum, mult)

        if cutlass.const_expr(not self.own_p and not self.split_p):
            if cutlass.const_expr(self.inplace_p):
                inplace_consumer.wait_and_advance()
            pi_handle = pi_mma_producer.acquire_and_advance()
            if cutlass.const_expr(self.bias_in_values):
                _tmem_acquire()
            if cutlass.const_expr(self.wide_qk):
                _store_probabilities_smem(p_smem, lane, rP_i32)
            else:
                cute.copy(tiled_tmem_store, rP, tTMEM_STOREtP)
            if cutlass.const_expr(self.local_pv_carry and prepared_step != 0):
                if (cutlass.const_expr(prepared_step == 1) or kv_tile != 0) and any_row_advanced:
                    if cutlass.const_expr(self.full_range_probability):
                        carry_octaves = (old_row_max - row_max) * octave_mult
                    elif cutlass.const_expr(self.direct_p_bytes and not range_path):
                        carry_octaves = (old_row_max - row_max) * octave_mult
                    elif cutlass.const_expr(range_path):
                        carry_octaves = _select_f32(
                            row_advanced, -delta_raw * octave_mult, Float32(0.0)
                        )
                    else:
                        carry_octaves = _carry_octaves(old_row_max, row_max)
                    self.rescale_local_pv(
                        carry_copies,
                        cute.math.exp2(carry_octaves, fastmath=True),
                    )
            if cutlass.const_expr(not self.pv_fp8):
                sPSF_words[lane // 32, lane % 32, 0, stage] = Int32(sf_bytes)
                sPSF_words[lane // 32, lane % 32, 1, stage] = Int32(sf_bytes >> Int64(32))
            if cutlass.const_expr(self.pair and not self.pv_fp8):
                sPSF_words[lane // 32, lane % 32, 2, stage] = Int32(sf2_bytes)
                sPSF_words[lane // 32, lane % 32, 3, stage] = Int32(sf2_bytes >> Int64(32))
            cute.arch.fence_view_async_tmem_store()
            if cutlass.const_expr(self.bias_in_values):
                _tmem_release()
            if cutlass.const_expr(self.wide_qk or not self.pv_fp8):
                cute.arch.fence_view_async_shared()
            if cutlass.const_expr(self.wide_qk):
                cute.arch.inline_ptx(
                    "barrier.cta.arrive {$r0}, 160;", read_only_args=[Int32(10 + stage)]
                )
            else:
                pi_handle.commit()
        if cutlass.const_expr(self.lite):
            # The tile of original key rows goes back once P, which depends on every load
            # of the exact dot, is stored.
            cute.arch.mbarrier_arrive(lite_args[5] + (lite_args[6] + kv_tile) % 2)
        if cutlass.const_expr(prepared_step in (0, 1)):
            si_peek_status = mma_si_consumer.try_wait()
        elif cutlass.const_expr(prepared_step < 0):
            if not is_last_iter:
                si_peek_status = mma_si_consumer.try_wait()

        stats_args = (row_sum, row_max, row_code_offset, row_peak)
        pipeline_args = (
            si_peek_status,
            mma_si_consumer,
            si_corr_producer,
            pi_mma_producer,
            inplace_producer,
            inplace_consumer,
            load_kb_consumer,
            qk_sf_inplace_producer,
        )
        return stats_args, pipeline_args

    def pack_fp8_half(self, rS, rP_i32, mult, offset, first_key):
        for index in range(first_key, first_key + TILE // 2, 4):
            low = cute.arch.fma_packed_f32x2(
                (rS[index], rS[index + 1]), (mult, mult), (offset, offset)
            )
            high = cute.arch.fma_packed_f32x2(
                (rS[index + 2], rS[index + 3]), (mult, mult), (offset, offset)
            )
            rP_i32[(index - first_key) // 4] = _pack_fp8_high_bytes(
                _f16_pair_raw(*low), _f16_pair_raw(*high)
            )

    def pack_fp8(self, rS, minus_max, rP_i32, row_sum, mult, offset, code_mult_ready=False):
        """P of one tile as E4M3 bytes of p * P8_SCALE (four keys per word); returns the row
        sum with the tile's probabilities added. The exponent of a key is formed eight keys
        ahead of its exp2.

        The exp2 instruction and the FP pipe are separate units of a scheduler, shared by its
        two softmax warps: the key pairs in `exp2_poly_pairs` (of every 16) take exp2 as a
        polynomial on the FP pipe so that both units are busy."""
        if cutlass.const_expr(self.exp_free_p):
            # No exponential: with u = log2(p * P8_SCALE), SCORE_STEPS * (u + 15) lands on the
            # FP32 subnormal grid with one multiply-add of the raw score (`mult` is the row
            # multiplier in steps, `offset` the steps of P8_SCALE less the row's reference).
            # There its bit pattern is the FP16 encoding of 2^floor(u) * (1 + frac(u)), which
            # is cut to the E4M3 grid. The same values go to P and, added as FP16 pairs per 16
            # keys, to the row sum.
            if cutlass.const_expr(self.shared_s):
                if cutlass.const_expr(self.affine_p and not code_mult_ready):
                    mult = cute.arch.mul_packed_f32x2((mult, mult), (Float32(2.0), Float32(2.0)))[0]
                # The row sum is the tensor core's: the weights go to P as they land, and the
                # E4M3 convert rounds them.
                for e in range(0, TILE, 4):
                    z0 = cute.arch.fma_packed_f32x2(
                        (rS[e], rS[e + 1]), (mult, mult), (offset, offset)
                    )
                    z1 = cute.arch.fma_packed_f32x2(
                        (rS[e + 2], rS[e + 3]), (mult, mult), (offset, offset)
                    )
                    low = _f16_pair_raw(z0[0], z0[1])
                    high = _f16_pair_raw(z1[0], z1[1])
                    if cutlass.const_expr(self.affine_p):
                        rP_i32[e // 4] = _pack_fp8_high_bytes(low, high)
                    else:
                        rP_i32[e // 4] = _e4m3_word_of_f16(low, high)
                return row_sum
            total = (Float32(0.0), Float32(0.0))
            for blk in range(TILE // SF_VEC):
                block_sum = None
                for e in range(blk * SF_VEC, (blk + 1) * SF_VEC, 4):
                    halves = []
                    for j in (e, e + 2):
                        z = cute.arch.fma_packed_f32x2(
                            (rS[j], rS[j + 1]), (mult, mult), (offset, offset)
                        )
                        pair16 = _f16_pair_of_code(z[0], z[1])
                        block_sum = (
                            pair16 if block_sum is None else _add_f16_pairs(block_sum, pair16)
                        )
                        halves.append(pair16)
                    rP_i32[e // 4] = _e4m3_word_of_f16(halves[0], halves[1])
                total = cute.arch.add_packed_f32x2(
                    total, (_f32_of_f16_low(block_sum), _f32_of_f16_high(block_sum))
                )
            return row_sum + (total[0] + total[1]) * Float32(1.0 / P8_SCALE)
        ahead = 8
        shift = minus_max + Float32(LOG2_P8_SCALE)

        def exponents(e):
            rS[e], rS[e + 1] = cute.arch.fma_packed_f32x2(
                (rS[e], rS[e + 1]), (mult, mult), (shift, shift)
            )

        for e in range(0, ahead, 2):
            exponents(e)
        total = (Float32(0.0), Float32(0.0))
        for e in range(0, TILE, 4):
            for j in (e, e + 2):
                if j + ahead < TILE:
                    exponents(j + ahead)
                if (j // 2) % 16 in self.exp2_poly_pairs:
                    rS[j], rS[j + 1] = fmha_utils.ex2_emulation_packed_f32x2(rS[j], rS[j + 1])
                else:
                    rS[j] = cute.math.exp2(rS[j], fastmath=True)
                    rS[j + 1] = cute.math.exp2(rS[j + 1], fastmath=True)
                total = cute.arch.add_packed_f32x2(total, (rS[j], rS[j + 1]))
            rP_i32[e // 4] = _e4m3_word(rS[e], rS[e + 1], rS[e + 2], rS[e + 3])
        return row_sum + (total[0] + total[1]) * Float32(1.0 / P8_SCALE)

    def pack_groups(self, rS, shifts, finish, mult):
        """The P packing pipeline over one tile of scores.

        Per group of PACK_GROUP keys: exponents (value * mult + its block's shift) as FP16
        pairs one step ahead, exp2 of the group, then `finish(group, values)` for the group
        before, whose values (in units of its block's code step, as FP16 pairs) are settled
        by then. Every instruction has a step of independent work between it and what it
        depends on.
        """
        groups = TILE // PACK_GROUP
        pairs = PACK_GROUP // 2
        exponents = [None] * (TILE // 2)
        values = [None] * (TILE // 2)

        def scale(g):
            for j in range(pairs):
                e = g * PACK_GROUP + 2 * j
                shift = shifts[e // SF_VEC]
                x0, x1 = cute.arch.fma_packed_f32x2(
                    (rS[e], rS[e + 1]), (mult, mult), (shift, shift)
                )
                exponents[e // 2] = _f16_pair_of(x0, x1)

        scale(0)
        for g in range(groups):
            if g + 1 < groups:
                scale(g + 1)
            for j in range(g * pairs, (g + 1) * pairs):
                values[j] = _f16_pair_exp2(exponents[j])
            if g >= 1:
                finish(g - 1, values)
        finish(groups - 1, values)

    def pack_single(self, rS, shifts, units, rP_i32, row_sum, mult):
        """P of one tile as one NVFP4 block per 16 keys; returns the row sum with the tile's
        probabilities added."""
        pairs = PACK_GROUP // 2
        group_sums = [None] * (TILE // PACK_GROUP)

        def finish(g, values):
            word, total = _f16_codes_and_sum(values[g * pairs : (g + 1) * pairs])
            rP_i32[g] = word
            group_sums[g] = total

        self.pack_groups(rS, shifts, finish, mult)
        groups_per_block = SF_VEC // PACK_GROUP
        for blk in range(TILE // SF_VEC):
            total = _f16_lanes_sum(
                group_sums[groups_per_block * blk], group_sums[groups_per_block * blk + 1]
            )
            row_sum = row_sum + total * units[blk]
        return row_sum

    def pack_pair(self, rS, shifts, units, sf_table, rP_i32, row_sum, mult):
        """P of one tile as two NVFP4 blocks per 16 keys (paired variant); returns the row sum
        with the tile's probabilities added and the scale bytes of the second blocks."""
        num_blocks = TILE // SF_VEC
        per_block = SF_VEC // 2
        words_per_block = SF_VEC // 8
        groups_per_block = SF_VEC // PACK_GROUP
        inverse_share = 1.0 / PAIR_FIRST_SHARE
        state = dict(row_sum=row_sum, sf2_bytes=Int64(0))
        firsts = [None] * num_blocks
        factors = [None] * num_blocks
        sf2 = [None] * num_blocks

        def first_block(blk, values):
            # Codes of the first block, what they leave, and from that the second block's
            # scale and the factor that takes the rests to its code units.
            first = _pair_first_codes(values[blk * per_block : (blk + 1) * per_block])
            firsts[blk] = first
            total, rest_min = _pair_block_stats(first[10], first[11])
            state["row_sum"] = state["row_sum"] + total * (units[blk] * Float32(inverse_share))
            # The rests are held negated, so the smallest one is the largest magnitude.
            sf2[blk] = _scale_byte((Float32(0.0) - rest_min) * units[blk])
            # Negative: the rests are negated. Capped where FP16 can still hold it; only a
            # block whose rests are all next to zero gets there.
            factors[blk] = _f16_pair(
                cute.arch.fmax(
                    (Float32(0.0) - units[blk]) * sf_table[2, sf2[blk]],
                    Float32(-F16_FACTOR_CAP),
                )
            )

        def second_block(blk):
            second = _pair_second_codes(firsts[blk][2:10], factors[blk])
            for w in range(words_per_block):
                rP_i32[words_per_block * blk + w] = firsts[blk][w]
                rP_i32[words_per_block * (num_blocks + blk) + w] = second[w]
            state["sf2_bytes"] = state["sf2_bytes"] | (Int64(sf2[blk]) << Int64(8 * blk))

        def finish(g, values):
            # A block's first codes follow the exp2 of its last group by one step, its second
            # codes by two: the second block's scale passes through a table in between.
            if g % groups_per_block == groups_per_block - 1:
                blk = g // groups_per_block
                first_block(blk, values)
                if blk >= 1:
                    second_block(blk - 1)

        self.pack_groups(rS, shifts, finish, mult)
        second_block(num_blocks - 1)
        return state["row_sum"], state["sf2_bytes"]

    @cute.jit
    def prepared_softmax_loop(
        self,
        stage,
        kv_tiles,
        last_valid_keys,
        stats_args,
        pipeline_args_,
        value_args_,
        atom_args,
        tensor_args_,
        range_path: bool,
    ):
        if kv_tiles > 1:
            stats_args, pipeline_args_ = self.softmax_step(
                stage,
                (Int32(0), False, last_valid_keys),
                stats_args,
                pipeline_args_,
                value_args_,
                atom_args,
                tensor_args_,
                prepared_step=0,
                range_path=range_path,
            )
            for tile_index in cutlass.range(1, kv_tiles - 1, 1, unroll=1):
                stats_args, pipeline_args_ = self.softmax_step(
                    stage,
                    (tile_index, False, last_valid_keys),
                    stats_args,
                    pipeline_args_,
                    value_args_,
                    atom_args,
                    tensor_args_,
                    prepared_step=1,
                    range_path=range_path,
                )
        return self.softmax_step(
            stage,
            (kv_tiles - 1, True, last_valid_keys),
            stats_args,
            pipeline_args_,
            value_args_,
            atom_args,
            tensor_args_,
            prepared_step=2,
            range_path=range_path,
        )

    @cute.jit
    def softmax(
        self,
        stage: Int32,
        p_tail_barrier: cute.Pointer,
        qk_thr_mma: cute.ThrMma,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        inplace_args: Tuple,
        qk_sf_inplace_producer: pipeline.PipelineProducer,
        value_args: Tuple,
        sched_args: Tuple,
    ):
        (
            tStS,
            sPSF_words,
            mQMult,
            sKBias,
            mSfTable,
            sSfTable,
            sVec,
            mQ,
            mQShift,
            sQO,
            sKO,
            pv_thr_mma,
            tOtO0,
            q_sf_tensor,
            ksf_bounds,
            q_codes_smem,
        ) = tensor_args
        mma_si_consumer, si_corr_producer, pi_mma_producer, load_kb_consumer = pipeline_args
        inplace_producer, inplace_consumer = inplace_args
        seqlen_q, seqlen_k, all_kv_tiles, scale, orig_full_ptr, orig_empty_ptr = value_args
        tile_sched, work_tile = sched_args
        global_last_keys = seqlen_k - (all_kv_tiles - 1) * TILE
        p_smem = q_codes_smem + stage * PACKED_K_BYTES

        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.softmax0_warp_ids))
        carry_copies = None
        if cutlass.const_expr(self.local_pv_carry):
            output = cute.make_tensor(
                tOtO0.iterator + stage * (self.tmem_o1_offset - self.tmem_o0_offset), tOtO0.layout
            )
            sums = cute.make_tensor(output.iterator + self.head_dim, output.layout)
            carry_copies = (
                self.o_chunk_copies(pv_thr_mma, output, 64),
                self.o_chunk_copies(pv_thr_mma, sums, 2),
            )

        cS = cute.make_identity_tensor(self.qk_mma_tiler[:2])
        tScS = qk_thr_mma.partition_C(cS)
        # Everything of a stage in tensor memory sits at a fixed distance from stage 0's.
        tStSi = cute.make_tensor(
            tStS.iterator + stage * (self.tmem_s1_offset - self.tmem_s0_offset), tStS.layout
        )
        vec_layout = cute.make_layout((TILE, self.vec_cols))
        tmem_vec_offset = self.tmem_vec0_offset + stage * (
            self.tmem_vec1_offset - self.tmem_vec0_offset
        )
        tStS_vec = cute.make_tensor(
            tStS.iterator + tmem_vec_offset, cute.composition(tStS.layout, vec_layout)
        )
        tScS_vec = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, vec_layout))
        p_store_cols = self.tmem_p_code_cols // (2 if self.split_p else 1)
        p_layout = cute.make_layout((TILE, p_store_cols))
        tmem_p_offset = self.tmem_p0_offset + stage * (self.tmem_p1_offset - self.tmem_p0_offset)
        tStS_P = cute.make_tensor(
            tStS.iterator + tmem_p_offset, cute.composition(tStS.layout, p_layout)
        )
        tScS_P = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, p_layout))

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        full_score_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), self.acc_dtype
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(full_score_atom, tStSi)
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStSi)
        # The same scores as two loads: the 32 columns that the other stage's scale factors
        # go to, and the 96 before them.
        tail_layout = cute.make_layout((TILE, 32))
        head_layout = cute.make_layout((TILE, 96))
        tStS_tail = cute.make_tensor(
            tStSi.iterator + 96, cute.composition(tStSi.layout, tail_layout)
        )
        tScS_tail = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, tail_layout))
        tStS_head = cute.make_tensor(tStSi.iterator, cute.composition(tStSi.layout, head_layout))
        tScS_head = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, head_layout))
        load_tail = tcgen05.make_tmem_copy(tmem_load_atom, tStS_tail)
        thr_load_tail = load_tail.get_slice(thread_idx)
        load_head = tcgen05.make_tmem_copy(tmem_load_atom, tStS_head)
        thr_load_head = load_head.get_slice(thread_idx)
        split_load = (
            load_tail,
            thr_load_tail.partition_S(tStS_tail),
            thr_load_tail.partition_D(tScS_tail).shape,
            load_head,
            thr_load_head.partition_S(tStS_head),
            thr_load_head.partition_D(tScS_head).shape,
        )
        if cutlass.const_expr(self.local_pv_carry):
            half_layout = cute.make_layout((TILE, 64))
            half_score_layout = cute.composition(tStSi.layout, half_layout)
            lo_score = cute.make_tensor(tStSi.iterator, half_score_layout)
            hi_score = cute.make_tensor(tStSi.iterator + 64, half_score_layout)
            half_coord = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, half_layout))
            half_atom = full_score_atom
            if cutlass.const_expr(self.wide_qk):
                # The load also returns the maximum of the 64 scores of each row.
                half_atom = cute.make_copy_atom(
                    tcgen05.copy.LdRed32x32bOp(
                        tcgen05.copy.Repetition(64), redOp=tcgen05.TmemLoadRedOp.MAX
                    ),
                    self.acc_dtype,
                )
            half_load = tcgen05.make_tmem_copy(half_atom, lo_score)
            half_thread = half_load.get_slice(thread_idx)
            split_load = (
                half_load,
                half_thread.partition_S(lo_score),
                half_thread.partition_S(hi_score),
                half_thread.partition_D(half_coord).shape,
            )
        tmem_store_vec_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.vec_cols)), self.acc_dtype
        )
        tiled_tmem_store_vec = tcgen05.make_tmem_copy(tmem_store_vec_atom, tStS_vec)
        thr_tmem_store_vec = tiled_tmem_store_vec.get_slice(thread_idx)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_store_cols)),
            self.acc_dtype,
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)
        tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_P)
        tTMEM_STOREcP = thr_tmem_store.partition_S(tScS_P)
        lane = tTMEM_STORE_VECcS[0][0]
        sVecRow = cute.make_tensor(
            sVec.iterator + (stage * TILE + lane) * self.vec_cols, cute.make_layout(self.vec_cols)
        )

        # Each thread copies one row of the scale-factor table into its warpgroup's copy.
        sf_table = cute.make_tensor(
            sSfTable.iterator + stage * 4 * SF_TABLE_ROWS,
            cute.make_layout((4, SF_TABLE_ROWS), stride=(1, 4)),
        )
        if cutlass.const_expr(not self.pv_fp8):
            cute.make_tensor(sf_table.iterator + 4 * lane, cute.make_layout(4)).store(
                _vector_view(mSfTable.iterator + 4 * lane, Float32, 4).load()
            )
            if stage == 0:
                subgroup_sync(self.softmax0_barrier)
            else:
                subgroup_sync(self.softmax1_barrier)
        # The first QK product of stage 0 waits for softmax1's signal that S1 was read;
        # nothing was produced yet, so softmax1 signals once up front. The same goes for the
        # signal each warpgroup waits for at the start of a work tile, which afterwards
        # comes from the end of the other warpgroup's previous work tile.
        if stage == 1:
            self.signal_score_read(stage, qk_sf_inplace_producer)
            if cutlass.const_expr(self.inplace_p):
                inplace_producer.commit()
        rP_kept = None
        if cutlass.const_expr(self.own_p):
            rP_kept = cute.make_rmem_tensor(tTMEM_STOREcP.shape, self.acc_dtype)
        # Tiles of original key rows this CTA has gone through (exact_score_only).
        orig_base = Int32(0)
        while work_tile.is_valid_tile:
            curr_block_coord = work_tile.tile_idx
            first_kv, kv_tiles = self.key_tile_range(curr_block_coord[1][0], all_kv_tiles)
            last_valid_keys = _select_i32(
                first_kv + kv_tiles == all_kv_tiles, global_last_keys, TILE
            )
            row, query_coordinate = self.scheduled_query_row(
                curr_block_coord, stage, lane, seqlen_q
            )
            if cutlass.const_expr(not self.full_query_tiles):
                row = _select_i32(row < seqlen_q, row, seqlen_q - 1)
            row_mult = mQMult[row, query_coordinate]
            reverse_score = row_mult < Float32(0.0)
            if cutlass.const_expr(self.bias_in_values):
                row_mult = abs(row_mult)
            octave_mult = row_mult * Float32(1.0 / SCORE_STEPS)
            # The row's headroom (see ROW_REFERENCE_PHASES) in the units of the raw scores.
            least_headroom = ROW_HEADROOM_OCTAVES - (ROW_REFERENCE_PHASES // 2 - 1) / 8.0
            raw_headroom = (
                Float32(least_headroom * SCORE_STEPS)
                + Float32(lane % ROW_REFERENCE_PHASES) * Float32(SCORE_STEPS / 8.0)
            ) / row_mult
            code_mult = Float32(0.0)
            q_mult = row_mult * Float32(1.0 / MMA_UNIT)
            if cutlass.const_expr(self.exp_free_p):
                # The row multiplier in steps: score * q_mult is a number of steps.
                q_mult, code_mult = cute.arch.mul_packed_f32x2(
                    (row_mult, row_mult), (Float32(STEP), Float32(2.0 * STEP))
                )
            lite_args = split_load
            if cutlass.const_expr(self.lite):
                head = curr_block_coord[2]
                self.stage_query_row(sQO, mQ[row, None, head], stage * TILE + lane)
                lite_args = (
                    sQO,
                    sKO,
                    mQShift[row, head],
                    scale,
                    orig_full_ptr,
                    orig_empty_ptr,
                    orig_base,
                    Float32(1.0) / q_mult if self.tc_bias else None,
                )
            value_args_ = (
                q_mult,
                octave_mult,
                raw_headroom,
                code_mult,
                reverse_score,
                lane,
                lite_args,
            )
            atom_args = (
                tiled_tmem_load,
                tiled_tmem_store,
                tiled_tmem_store_vec,
                thr_tmem_load.partition_D(tScS).shape,
                tTMEM_STORE_VECcS.shape,
                tTMEM_STOREcP.shape,
                carry_copies,
            )
            tensor_args_ = (
                tTMEM_LOADtS,
                sVecRow,
                tTMEM_STOREtP,
                sKBias,
                sf_table,
                sPSF_words,
                rP_kept,
                p_tail_barrier,
                p_smem,
            )
            stats_args = (Float32(0.0), -Float32.inf, Float32(0.0), -Float32.inf)
            reference_scale = Float32(0.125)
            si_peek_status = mma_si_consumer.try_wait()
            # P1 of tile i goes into S0 columns and is consumed after the QK product of tile
            # i + 1 for stage 0, so softmax1 runs one signal behind softmax0. Softmax0 takes
            # the matching signal of softmax1 here, which keeps the two warpgroups on the
            # same instructions.
            if cutlass.const_expr(self.inplace_p):
                inplace_consumer.wait_and_advance()
            pipeline_args_ = (
                si_peek_status,
                mma_si_consumer,
                si_corr_producer,
                pi_mma_producer,
                inplace_producer,
                inplace_consumer,
                load_kb_consumer,
                qk_sf_inplace_producer,
            )
            first_tile = 0
            if cutlass.const_expr(self.own_p):
                # The first tile has no previous P to store.
                first_tile = 1
                stats_args, pipeline_args_ = self.softmax_step(
                    stage,
                    (Int32(0), kv_tiles == 1, last_valid_keys),
                    stats_args,
                    pipeline_args_,
                    value_args_,
                    atom_args,
                    tensor_args_,
                )
            if cutlass.const_expr(
                self.local_pv_carry and self.bias_in_values and self.full_range_probability
            ):
                reference_scale = octave_mult
                stats_args, pipeline_args_ = self.prepared_softmax_loop(
                    stage,
                    kv_tiles,
                    last_valid_keys,
                    stats_args,
                    pipeline_args_,
                    value_args_,
                    atom_args,
                    tensor_args_,
                    False,
                )
            elif cutlass.const_expr(self.local_pv_carry and self.bias_in_values):
                reference_scale = octave_mult
                # Linear (batch, head) indices of the query head and its KV head.
                heads = mQ.shape[2]
                query_head = cute.make_layout(
                    heads, stride=((1, heads[0][0]), cute.size(heads[0]))
                )(query_coordinate)
                kv_head = cute.make_layout(heads, stride=((0, 1), heads[0][1]))(curr_block_coord[2])
                if _bounded_logits(
                    q_sf_tensor, ksf_bounds, query_head, kv_head, row, seqlen_q, row_mult
                ):
                    stats_args, pipeline_args_ = self.prepared_softmax_loop(
                        stage,
                        kv_tiles,
                        last_valid_keys,
                        stats_args,
                        pipeline_args_,
                        value_args_,
                        atom_args,
                        tensor_args_,
                        False,
                    )
                else:
                    stats_args, pipeline_args_ = self.prepared_softmax_loop(
                        stage,
                        kv_tiles,
                        last_valid_keys,
                        stats_args,
                        pipeline_args_,
                        value_args_,
                        atom_args,
                        tensor_args_,
                        True,
                    )
            else:
                for i in cutlass.range(first_tile, kv_tiles, 1, unroll=1):
                    stats_args, pipeline_args_ = self.softmax_step(
                        stage,
                        (i, i == kv_tiles - 1, last_valid_keys),
                        stats_args,
                        pipeline_args_,
                        value_args_,
                        atom_args,
                        tensor_args_,
                        self.own_p,
                    )
            (
                _,
                mma_si_consumer,
                si_corr_producer,
                pi_mma_producer,
                inplace_producer,
                inplace_consumer,
                load_kb_consumer,
                qk_sf_inplace_producer,
            ) = pipeline_args_
            if cutlass.const_expr(self.own_p):
                # P of the last tile: its score columns were read at the start of the tile.
                last_handle = pi_mma_producer.acquire_and_advance()
                cute.copy(tiled_tmem_store, rP_kept, tTMEM_STOREtP)
                cute.arch.fence_view_async_tmem_store()
                last_handle.commit()
            if cutlass.const_expr(self.inplace_p):
                inplace_producer.commit()
                inplace_producer.advance()
            if cutlass.const_expr(not self.bias_in_values):
                rVec = cute.make_rmem_tensor(tTMEM_STORE_VECcS.shape, self.acc_dtype)
                for c in cutlass.range_constexpr(self.vec_cols):
                    rVec[c] = Float32(0.0)
                rVec[0] = stats_args[0]
                rVec[1] = stats_args[1]
                if cutlass.const_expr(self.exp_free_p):
                    rVec[1] = _score_units(stats_args[1], Float32(0.0))[0]
                rVecBits = cute.recast_tensor(rVec, dtype=Int32)
                vec_i_handle = si_corr_producer.acquire_and_advance()
                for c in cutlass.range_constexpr(self.vec_cols):
                    sVecRow[c] = rVecBits[c]
                vec_i_handle.commit()
            if cutlass.const_expr(self.tail_config is not None):
                if curr_block_coord[1][0] > 0:
                    si_corr_producer = self.publish_tail_reference(
                        si_corr_producer, sVecRow, stats_args[1], reference_scale
                    )
            orig_base = orig_base + kv_tiles
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

    @cute.jit
    def publish_tail_reference(self, producer, row_values, reference, scale):
        handle = producer.acquire_and_advance()
        stats = cute.make_tensor(
            cute.recast_ptr(row_values.iterator, dtype=Float32), row_values.layout
        )
        stats[0] = reference
        stats[1] = scale
        handle.commit()
        return producer

    def exact_score(self, stage, lane, kv_tile, key, lite_args):
        """Exact score of `key` of this tile for this thread's row: the BF16 dot of the original
        query and key rows times scale, minus q_shift. Waits for the tile of original key rows;
        the caller hands it back."""
        sQO, sKO, q_shift, scale, full_ptr, empty_ptr, base, unit = lite_args
        count = base + kv_tile
        slot = count % 2
        cute.arch.mbarrier_wait(full_ptr + slot, (count // 2) % 2)
        # Eight partial sums taken in turn: consecutive multiply-adds do not wait for each
        # other's result.
        chains = 8
        chunk = 16
        sums = [Float32(0.0)] * chains
        for c in range(0, self.head_dim, chunk):
            qv = cute.make_tensor(
                sQO.iterator + (stage * TILE + lane) * ORIG_PITCH + c, cute.make_layout(chunk)
            ).load()
            kv = cute.make_tensor(
                sKO.iterator + (slot * TILE + key) * ORIG_PITCH + c, cute.make_layout(chunk)
            ).load()
            prod = qv.to(Float32) * kv.to(Float32)
            for j in range(chunk):
                sums[j % chains] = sums[j % chains] + prod[j]
        dot = _sum_tree(sums)
        exact = dot * scale - q_shift
        # With the bias in the accumulator the scores stay in its units.
        return exact * unit if unit is not None else exact

    def stage_query_row(self, sQO, gQ, slot):
        """Copy one original query row into its shared-memory slot."""
        d = self.head_dim
        chunk = 32
        for c in range(0, d, chunk):
            cute.make_tensor(sQO.iterator + slot * ORIG_PITCH + c, cute.make_layout(chunk)).store(
                _vector_view(gQ.iterator + c, cutlass.BFloat16, chunk).load()
            )

    def exact_weights(self, stage, rVec, smem_args, value_args, den_exact):
        """Exact scores of this tile's selected keys as weights relative to the new row maximum.

        Returns the updated exact part of the denominator, the weights (BF16, in units of
        the PV accumulator) and the in-tile keys.
        """
        sQO, sKO, sVO = smem_args
        lane, q_shift, scale = value_args
        n = self.value_keys
        d = self.head_dim
        rVec_i32 = cute.recast_tensor(rVec, dtype=Int32)
        new_max = rVec[1]
        weights = []
        keys = []
        for k in range(n):
            idx = rVec_i32[2 + k]
            valid = idx >= 0
            key = _select_i32(valid, idx, 0)
            # Eight partial sums taken in turn, as in exact_score.
            sums = [Float32(0.0)] * 8
            for c in range(0, d, 16):
                qv = cute.make_tensor(
                    sQO.iterator + (stage * TILE + lane) * ORIG_PITCH + c, cute.make_layout(16)
                ).load()
                kv = cute.make_tensor(
                    sKO.iterator + key * ORIG_PITCH + c, cute.make_layout(16)
                ).load()
                prod = qv.to(Float32) * kv.to(Float32)
                for j in range(16):
                    sums[j % 8] = sums[j % 8] + prod[j]
            dot = _sum_tree(sums)
            exact = dot * scale - q_shift
            excess = cute.arch.fmin(exact - new_max, Float32(EXACT_LOGIT_CAP))
            weight = cute.math.exp2(excess * LOG2_E, fastmath=True)
            weight = _select_f32(valid, weight, 0.0)
            # The value row is multiplied by the weight rounded to BF16; the denominator
            # takes the same rounded weight.
            weight = cutlass.BFloat16(weight * Float32(self.pv_unit))
            den_exact = den_exact + Float32(weight) * Float32(1.0 / self.pv_unit)
            weights.append(weight)
            keys.append(key)
        return (den_exact, *weights, *keys)

    def o_chunk_copies(self, thr_mma, tOtO, chunk):
        """This thread's tensor-memory load and store of `chunk` accumulator columns."""
        cO = cute.make_identity_tensor(self.pv_mma_tiler[:2])
        tOcO = thr_mma.partition_C(cO)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(chunk)), self.acc_dtype
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(chunk)), self.acc_dtype
        )
        chunk_layout = cute.make_layout((TILE, chunk))
        tOtO_i = cute.make_tensor(tOtO.iterator, cute.composition(tOtO.layout, chunk_layout))
        tOcO_i = cute.make_tensor(tOcO.iterator, cute.composition(tOcO.layout, chunk_layout))
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_i)
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_i)
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)
        return (
            tiled_tmem_load,
            tiled_tmem_store,
            thr_tmem_load.partition_S(tOtO_i),
            thr_tmem_store.partition_D(tOtO_i),
            thr_tmem_load.partition_D(tOcO_i).shape,
        )

    def rescale_local_pv(self, copies, carry):
        (
            (load, store, load_base, store_base, shape),
            (load_sums, store_sums, sum_src, sum_dst, sum_shape),
        ) = copies
        lower = cute.make_rmem_tensor(shape, self.acc_dtype)
        upper = cute.make_rmem_tensor(shape, self.acc_dtype)
        sums = cute.make_rmem_tensor(sum_shape, self.acc_dtype)
        cute.copy(load, load_base, lower)
        cute.copy(load, cute.make_tensor(load_base.iterator + 64, load_base.layout), upper)
        cute.copy(load_sums, sum_src, sums)
        cute.arch.fence_view_async_tmem_load()
        for fragment in (lower, upper):
            for index in range(0, 64, 2):
                fragment[index], fragment[index + 1] = cute.arch.mul_packed_f32x2(
                    (fragment[index], fragment[index + 1]), (carry, carry)
                )
        sums[0], sums[1] = cute.arch.mul_packed_f32x2((sums[0], sums[1]), (carry, carry))
        cute.copy(store, lower, store_base)
        cute.copy(store, upper, cute.make_tensor(store_base.iterator + 64, store_base.layout))
        cute.copy(store_sums, sums, sum_dst)

    @cute.jit
    def correction_step(
        self,
        stage: int,
        is_first: bool,
        thr_mma: cute.ThrMma,
        tiled_tmem_load_vec: cute.TiledCopy,
        tensor_args: Tuple,
        smem_args: Tuple,
        pipeline_args: Tuple,
        value_args: Tuple,
        den_exact: Float32,
    ):
        """Consume the row vector of one tile and bring the PV accumulator, which holds the
        tiles before this one, to the new row maximum.

        With exact keys the accumulator also receives their weighted value rows (on the
        first tile it is seeded with them), then goes to the MMA warp for this tile's
        product.
        """
        tOtO, sVecRow, tTMEM_LOAD_VECcS, sum_base = tensor_args
        si_corr_consumer, mma_corr_consumer, o_ready_producer = pipeline_args
        if cutlass.const_expr(self.local_pv_carry):
            return si_corr_consumer, mma_corr_consumer, o_ready_producer, den_exact
        n = self.value_keys
        chunk = 16
        num_chunks = self.head_dim // chunk

        rVec = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, self.acc_dtype)
        rVecBits = cute.recast_tensor(rVec, dtype=Int32)
        vec_i_handle = si_corr_consumer.wait_and_advance()
        if cutlass.const_expr(self.bias_in_values):
            rVecBits[0] = sVecRow[0]
        else:
            for c in cutlass.range_constexpr(self.vec_cols):
                rVecBits[c] = sVecRow[c]
        vec_i_handle.release()

        tiled_tmem_load, tiled_tmem_store, tLoadO, tStoreO, o_shape = self.o_chunk_copies(
            thr_mma, tOtO, chunk
        )
        if cutlass.const_expr(n == 0):
            if cutlass.const_expr(not is_first):
                oi_handle = mma_corr_consumer.wait_and_advance()
                if cutlass.const_expr(self.bias_in_values):
                    delta = rVec[0]
                else:
                    delta = (rVec[0] - rVec[1]) * Float32(LOG2_E)
                if cute.arch.vote_ballot_sync(delta != Float32(0.0)) != 0:
                    if cutlass.const_expr(self.bias_in_values):
                        _tmem_acquire()
                    carry = cute.math.exp2(delta, fastmath=True)
                    for i in cutlass.range_constexpr(num_chunks):
                        rO = cute.make_rmem_tensor(o_shape, self.acc_dtype)
                        cute.copy(
                            tiled_tmem_load,
                            cute.make_tensor(tLoadO.iterator + i * chunk, tLoadO.layout),
                            rO,
                        )
                        for j in cutlass.range_constexpr(0, chunk, 2):
                            rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                                (rO[j], rO[j + 1]), (carry, carry)
                            )
                        cute.copy(
                            tiled_tmem_store,
                            rO,
                            cute.make_tensor(tStoreO.iterator + i * chunk, tStoreO.layout),
                        )
                    if cutlass.const_expr(self.shared_s):
                        # The row sums of P that the tensor core keeps next to the accumulator.
                        sum_cols = 2 if self.bias_in_values else chunk
                        sum_load, sum_store, tLoadSum, tStoreSum, sum_shape = self.o_chunk_copies(
                            thr_mma, sum_base, sum_cols
                        )
                        rSum = cute.make_rmem_tensor(sum_shape, self.acc_dtype)
                        cute.copy(sum_load, tLoadSum, rSum)
                        for j in cutlass.range_constexpr(0, sum_cols, 2):
                            rSum[j], rSum[j + 1] = cute.arch.mul_packed_f32x2(
                                (rSum[j], rSum[j + 1]), (carry, carry)
                            )
                        cute.copy(sum_store, rSum, tStoreSum)
                    if cutlass.const_expr(self.lite or self.bias_in_values):
                        cute.arch.fence_view_async_tmem_store()
                    if cutlass.const_expr(self.bias_in_values):
                        _tmem_release()
                if cutlass.const_expr(not self.lite and not self.bias_in_values):
                    cute.arch.fence_view_async_tmem_store()
                oi_handle.release()
        else:
            carry = Float32(0.0)
            if cutlass.const_expr(not is_first):
                carry = cute.math.exp2((rVec[0] - rVec[1]) * LOG2_E, fastmath=True)
            state = self.exact_weights(stage, rVec, smem_args, value_args[:3], den_exact * carry)
            den_exact = state[0]
            # The value rows of the tile are needed from here on.
            if cutlass.const_expr(value_args[3] is not None):
                cute.arch.mbarrier_wait(value_args[3][0], value_args[3][1])
            ready_handle = o_ready_producer.acquire_and_advance()
            if cutlass.const_expr(not is_first):
                oi_handle = mma_corr_consumer.wait_and_advance()
                if cute.arch.vote_ballot_sync(rVec[0] != rVec[1]) != 0:
                    for i in cutlass.range_constexpr(num_chunks):
                        rO = cute.make_rmem_tensor(o_shape, self.acc_dtype)
                        cute.copy(
                            tiled_tmem_load,
                            cute.make_tensor(tLoadO.iterator + i * chunk, tLoadO.layout),
                            rO,
                        )
                        for j in cutlass.range_constexpr(0, chunk, 2):
                            rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                                (rO[j], rO[j + 1]), (carry, carry)
                            )
                        cute.copy(
                            tiled_tmem_store,
                            rO,
                            cute.make_tensor(tStoreO.iterator + i * chunk, tStoreO.layout),
                        )
                    cute.arch.fence_view_async_tmem_store()
            sVO = smem_args[2]
            for i in cutlass.range_constexpr(num_chunks):
                rO = cute.make_rmem_tensor(o_shape, self.acc_dtype)
                if cutlass.const_expr(is_first):
                    for j in cutlass.range_constexpr(chunk):
                        rO[j] = Float32(0.0)
                else:
                    cute.copy(
                        tiled_tmem_load,
                        cute.make_tensor(tLoadO.iterator + i * chunk, tLoadO.layout),
                        rO,
                    )
                for k in cutlass.range_constexpr(n):
                    values = cute.make_tensor(
                        sVO.iterator + state[1 + n + k] * ORIG_PITCH + i * chunk,
                        cute.make_layout(chunk),
                    ).load()
                    weights = cute.full_like(values, state[1 + k])
                    weighted = values.to(Float32) * weights.to(Float32)
                    for j in cutlass.range_constexpr(chunk):
                        rO[j] = rO[j] + weighted[j]
                cute.copy(
                    tiled_tmem_store,
                    rO,
                    cute.make_tensor(tStoreO.iterator + i * chunk, tStoreO.layout),
                )
            cute.arch.fence_view_async_tmem_store()
            if cutlass.const_expr(not is_first):
                oi_handle.release()
            ready_handle.commit()
        return si_corr_consumer, mma_corr_consumer, o_ready_producer, den_exact

    @cute.jit
    def finish_tile(
        self, thr_mma, load_vec, accumulators, shared, states, output, rows, tail, tma_info=None
    ):
        partials, slot, lane = tail
        if cutlass.const_expr(self.tail_config is not None):
            if slot > 0:
                valid0, valid1, den0, den1, _, _ = rows
                _, _, _, _, span, key_tiles, period, _, _ = self.tail_config
                partial_index = slot - 1
                if cutlass.const_expr(span != 0):
                    pair = fmha_utils.stream_fragment_index(partial_index, key_tiles, span, period)
                    partial_index = 2 * pair + (cute.arch.block_idx()[0] & 1)
                partial_offset = (partial_index * (2 * TILE) + lane) * PARTIAL_ROW_PITCH
                base = partials.iterator + cute.assume(partial_offset, divby=8)
                gO0 = cute.make_tensor(base, cute.make_layout(self.head_dim))
                gO1 = cute.make_tensor(
                    base + TILE * PARTIAL_ROW_PITCH, cute.make_layout(self.head_dim)
                )
                states = self.finish_stages(
                    thr_mma,
                    load_vec,
                    accumulators,
                    shared,
                    states,
                    (gO0, gO1, PARTIAL_ROW_PITCH),
                    (valid0, valid1, den0, den1, Int32(0), Int32(0)),
                    True,
                )
            else:
                states = self.finish_stages(
                    thr_mma, load_vec, accumulators, shared, states, output, rows, False, tma_info
                )
        else:
            states = self.finish_stages(
                thr_mma, load_vec, accumulators, shared, states, output, rows, False, tma_info
            )
        return states

    @cute.jit
    def finish_stages(
        self,
        thr_mma,
        load_vec,
        accumulators,
        shared,
        states,
        output,
        rows,
        raw_partial: bool,
        tma_info=None,
    ):
        tOtO0, tOtO1, tSumO0, tSumO1 = accumulators
        sVecRow0, sVecRow1, coords, sVScale, stage_rows = shared
        s0_corr_consumer, s1_corr_consumer, mma_corr_consumer = states
        gO0, gO1, o_row_stride = output
        valid0, valid1, den0, den1, clamp0, clamp1 = rows
        s0_corr_consumer, mma_corr_consumer = self.correction_epilog(
            thr_mma,
            load_vec,
            (tOtO0, sVecRow0, coords, gO0, sVScale),
            (s0_corr_consumer, mma_corr_consumer),
            valid0,
            den0,
            tSumO0,
            stage_rows,
            o_row_stride,
            clamp0,
            raw_partial,
            None if tma_info is None else (tma_info[0], tma_info[1]),
        )
        s1_corr_consumer, mma_corr_consumer = self.correction_epilog(
            thr_mma,
            load_vec,
            (tOtO1, sVecRow1, coords, gO1, sVScale),
            (s1_corr_consumer, mma_corr_consumer),
            valid1,
            den1,
            tSumO1,
            stage_rows,
            o_row_stride,
            clamp1,
            raw_partial,
            None if tma_info is None else (tma_info[0], tma_info[2]),
        )
        return s0_corr_consumer, s1_corr_consumer, mma_corr_consumer

    @cute.jit
    def store_output_half(self, stage_rows, tma_info, half: int):
        # The asynchronous copy engine may read every lane's generic SMEM writes.
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            (o_tensor, atom, layout), (warp_row, warp_head) = tma_info
            pointer = cute.make_ptr(
                self.o_dtype, stage_rows.toint(), cute.AddressSpace.smem, assumed_align=1024
            )
            source = cute.make_tensor(pointer, layout)
            target_rows = o_tensor[None, None, warp_head]
            target = cute.local_tile(target_rows, (32, 64), (warp_row // 32, half))
            source_part, target_part = cute.nvgpu.cpasync.tma_partition(
                atom,
                0,
                cute.make_layout(1),
                cute.group_modes(source, 0, 2),
                cute.group_modes(target, 0, 2),
            )
            cute.copy(atom, source_part, target_part)
            cute.arch.cp_async_bulk_commit_group()
            # The next half reuses the same 4 KiB warp buffer.
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()

    @cute.jit
    def correction_epilog(
        self,
        thr_mma: cute.ThrMma,
        tiled_tmem_load_vec: cute.TiledCopy,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        row_valid,
        den_exact: Float32,
        sum_base=None,
        stage_rows=None,
        row_stride=None,
        row_clamp=None,
        raw_partial: bool = False,
        tma_info=None,
    ):
        """Normalize one row, scale per channel and store it.

        With `stage_rows` (BF16 output), the warp's 32 rows go through that shared-memory
        buffer (32 x 64 BF16, 16-byte granules swizzled by row) half a row at a time, so
        that each store instruction writes 128 contiguous bytes of four rows; the
        accumulator is released after its last tensor-memory load. `row_stride` is the
        distance of consecutive output rows in elements and `row_clamp` how many rows this
        thread's row lies past the row `gO` points to (rows past the last query are clamped
        to it)."""
        tOtO, sVecRow, tTMEM_LOAD_VECcS, gO, sVScale = tensor_args
        si_corr_consumer, mma_corr_consumer = pipeline_args
        chunk = 16
        tiled_tmem_load, tiled_tmem_store, tLoadO, tStoreO, o_shape = self.o_chunk_copies(
            thr_mma, tOtO, chunk
        )

        o_scale = Float32(0.0)
        reference = Float32(0.0)
        reference_scale = Float32(0.0)
        if cutlass.const_expr(raw_partial):
            vec_i_handle = si_corr_consumer.wait_and_advance()
            ref_stats = cute.make_tensor(
                cute.recast_ptr(sVecRow.iterator, dtype=Float32), sVecRow.layout
            )
            reference = ref_stats[0]
            reference_scale = ref_stats[1]
            vec_i_handle.release()
        if cutlass.const_expr(not self.bias_in_values):
            vec_i_handle = si_corr_consumer.wait_and_advance()
            rVec = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, self.acc_dtype)
            rVecBits = cute.recast_tensor(rVec, dtype=Int32)
            for c in cutlass.range_constexpr(self.vec_cols):
                rVecBits[c] = sVecRow[c]
            vec_i_handle.release()
            o_scale = Float32(1.0 / self.pv_unit) / (rVec[0] + den_exact)

        # The correction warps wait here for the last PV product of the work tile: they
        # poll with a sleep instead of waking on every barrier event of the CTA.
        oi_ready = mma_corr_consumer.try_wait()
        while not oi_ready:
            cute.arch.inline_ptx(f"nanosleep.u32 {EPILOG_POLL_NS};")
            oi_ready = mma_corr_consumer.try_wait()
        oi_handle = mma_corr_consumer.wait_and_advance(oi_ready)
        if cutlass.const_expr(self.bias_in_values):
            _tmem_acquire()
        if cutlass.const_expr(self.shared_s):
            # The denominator is the tensor core's sum of this row's P.
            sum_cols = 2 if self.bias_in_values else chunk
            sum_load, _, tLoadSum, _, sum_shape = self.o_chunk_copies(thr_mma, sum_base, sum_cols)
            rSum = cute.make_rmem_tensor(sum_shape, self.acc_dtype)
            cute.copy(sum_load, tLoadSum, rSum)
            if cutlass.const_expr(raw_partial):
                if row_valid:
                    self.store_partial_stats(
                        gO.iterator, rSum[0] + rSum[1], reference, reference_scale
                    )
            elif cutlass.const_expr(self.bias_in_values):
                # The two sum columns hold the weighted row sum of P in units of V8_SCALE.
                o_scale = Float32(1.0) / (rSum[0] + rSum[1])
            else:
                o_scale = Float32(1.0 / V8_SCALE) / rSum[0]
        chunks = self.head_dim // chunk
        staged = cutlass.const_expr(stage_rows is not None)
        wl = cute.arch.lane_idx()
        valid_rows = cutlass.Uint32(0)
        if cutlass.const_expr(not self.full_query_tiles):
            valid_rows = cute.arch.vote_ballot_sync(row_valid)
        for i in cutlass.range_constexpr(chunks):
            rO = cute.make_rmem_tensor(o_shape, self.acc_dtype)
            cute.copy(
                tiled_tmem_load, cute.make_tensor(tLoadO.iterator + i * chunk, tLoadO.layout), rO
            )
            if cutlass.const_expr(not raw_partial):
                rVS = cute.make_rmem_tensor(chunk, Float32)
                rVS.store(
                    cute.make_tensor(sVScale.iterator + i * chunk, cute.make_layout(chunk)).load()
                )
                for j in cutlass.range_constexpr(0, chunk, 2):
                    rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                        (rO[j], rO[j + 1]), (o_scale, o_scale)
                    )
                    rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                        (rO[j], rO[j + 1]), (rVS[j], rVS[j + 1])
                    )
            rOut = cute.make_rmem_tensor(chunk, self.o_dtype)
            rOut.store(rO.load().to(self.o_dtype))
            if cutlass.const_expr(staged):
                if cutlass.const_expr(i == chunks - 1):
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.bias_in_values):
                        _tmem_release()
                    oi_handle.release()
                for h in cutlass.range_constexpr(2):
                    granule = 2 * (i % 4) + h
                    slot = wl * 8 + (granule ^ (wl & 7))
                    _smem_vector(stage_rows + slot * 8, 8).store(
                        cute.make_tensor(rOut.iterator + h * 8, cute.make_layout(8)).load()
                    )
                if cutlass.const_expr(i % 4 == 3):
                    if cutlass.const_expr(tma_info is not None and not raw_partial):
                        self.store_output_half(stage_rows, tma_info, i // 4)
                    else:
                        cute.arch.sync_warp()
                        granule = wl & 7
                        first = wl >> 3
                        # This thread stores granule `granule` of rows first, first + 4, ...
                        out_base = gO.iterator + (
                            (row_clamp + first - wl) * row_stride + (i // 4) * 64 + granule * 8
                        )
                        smem_base = stage_rows + first * 64
                        for k in cutlass.range_constexpr(8):
                            src = first + 4 * k
                            values = _smem_vector(
                                smem_base + (32 * 64 // 8) * k + ((granule ^ (src & 7)) * 8), 8
                            ).load()
                            row_live = True
                            if cutlass.const_expr(not self.full_query_tiles):
                                row_live = ((valid_rows >> src) & cutlass.Uint32(1)) != 0
                            if row_live:
                                _vector_view(
                                    out_base + (4 * k) * row_stride, self.o_dtype, 8
                                ).store(values)
                        cute.arch.sync_warp()
            else:
                if row_valid:
                    _vector_view(gO.iterator + i * chunk, self.o_dtype, chunk).store(rOut.load())
        if cutlass.const_expr(not staged):
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(self.bias_in_values):
                _tmem_release()
            oi_handle.release()
        return si_corr_consumer, mma_corr_consumer

    @cute.jit
    def store_partial_stats(self, output, denominator, reference, reference_scale):
        stats = _vector_view(output + self.head_dim, Float32, 4)
        values = cute.make_rmem_tensor(4, Float32)
        values[0] = denominator
        values[1] = reference
        values[2] = reference_scale
        values[3] = Float32(0.0)
        stats.store(values.load())


# ---------------------------------------------------------------------------------------------
# Repacking of the prepared K and V into the per-tile slots the attention kernel reads.
# ---------------------------------------------------------------------------------------------

PACK_V_INPUT_ROWS = 144
PACK_V_ROWS = 136
PACK_KSF_BYTES = TILE * 16
PACK_THREADS = 256


@cute.jit
def _words16(base: cute.Pointer, offset):
    address = base + cute.assume(offset, divby=16)
    return cute.make_tensor(cute.recast_ptr(address, dtype=cutlass.Uint32), cute.make_layout(4))


@cute.jit
def _nan_lanes(word: cutlass.Uint32):
    return ((word & cutlass.Uint32(0x7F7F7F7F)) + cutlass.Uint32(0x01010101)) & cutlass.Uint32(
        0x80808080
    )


@cute.jit
def _zero_nans(word: cutlass.Uint32):
    return word & ~((_nan_lanes(word) >> 7) * cutlass.Uint32(0xFF))


@cute.jit
def _pack_query_tail(query_pack, kv_head, query_group_head, heads_k):
    q4, q_sf, packed_q4, packed_qsf, queries, heads_q = query_pack
    thread, _, _ = cute.arch.thread_idx()
    source_row0 = queries // (2 * TILE) * (2 * TILE)
    local_row = thread // 8
    vector = thread % 8
    source_head = kv_head * (heads_q // heads_k) + query_group_head
    source_row = source_row0 + local_row
    target_row = query_group_head * PACKED_QUERY_ROWS_PER_HEAD + local_row
    target_byte = (target_row * heads_k + kv_head) * TILE + vector * 16
    copy16 = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128
    )
    fragment = cute.make_rmem_tensor(4, cutlass.Uint32)
    if source_row < queries:
        source_byte = (Int64(source_row) * heads_q + source_head) * TILE + vector * 16
        cute.copy(copy16, _words16(q4.iterator, source_byte), fragment)
    else:
        fragment.fill(0)
    cute.copy(copy16, fragment, _words16(packed_q4.iterator, target_byte))

    # Four FP8 scales share a word, indexed by scale group and row modulo 32.
    if thread < 4 * PACKED_QUERY_ROWS_PER_HEAD:
        scale_row = thread % PACKED_QUERY_ROWS_PER_HEAD
        group = thread // PACKED_QUERY_ROWS_PER_HEAD
        word = Int32(0)
        if source_row0 + scale_row < queries:
            atoms = (queries + TILE - 1) // TILE
            source_atom = Int64(source_head) * atoms + atoms - 1
            byte_offset = source_atom * PACK_KSF_BYTES + (group * 32 + scale_row) * 16
            source = cute.recast_ptr(q_sf.iterator + cute.assume(byte_offset, divby=4), dtype=Int32)
            word = cute.make_tensor(source, cute.make_layout(1))[0]
        target_atom = kv_head * 2 + query_group_head // 4
        offset = (
            target_atom * PACK_KSF_BYTES + (group * 32 + scale_row) * 16 + query_group_head % 4 * 4
        )
        target = cute.recast_ptr(packed_qsf.iterator + cute.assume(offset, divby=4), dtype=Int32)
        cute.make_tensor(target, cute.make_layout(1))[0] = word


@cute.kernel
def _pack_kv_tma_kernel(
    k_atom,
    k_tensor,
    k_layout,
    k_mma,
    k_sf: cute.Tensor,
    v_atom,
    v_tensor,
    v_layout,
    packed: cute.Tensor,
    bound: cute.Tensor,
    heads_k: Int32,
    num_tiles: Int32,
    query_pack,
    wide_qk: cutlass.Constexpr,
):
    tile, head, batch = cute.arch.block_idx()
    cute.arch.inline_ptx("griddepcontrol.launch_dependents;")
    if cutlass.const_expr(query_pack is not None):
        if tile >= num_tiles:
            _pack_query_tail(query_pack, head, tile - num_tiles, heads_k)
    if tile < num_tiles:
        _pack_gathered_kv(
            k_atom,
            k_tensor,
            k_layout,
            k_mma,
            k_sf,
            v_atom,
            v_tensor,
            v_layout,
            packed,
            bound,
            heads_k,
            num_tiles,
            tile,
            head,
            batch,
            wide_qk,
        )


@cute.struct
class _TmaPackStorage:
    ready: Int64
    scale_peaks: cute.struct.MemRange[Int32, 4]
    scale_totals: cute.struct.MemRange[Int32, 4]
    data: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, PACKED_KV_SLOT], 1024]


@cute.jit
def _fix_gathered_k(copy16, data, scales, row, vector, wide_qk):
    group = vector >> 1
    offset = group * 512 + (row & 31) * 16 + (row >> 5) * 4 + (vector & 1) * 2
    scale_pair = cute.make_tensor(
        cute.recast_ptr(scales + cute.assume(offset, divby=2), dtype=cutlass.Uint16),
        cute.make_layout(1),
    )
    raw = cutlass.Uint32(scale_pair[0])
    negative = raw & ~_nan_lanes(raw) & cutlass.Uint32(0x8080)
    if negative != 0:
        if cutlass.const_expr(wide_qk):
            target = _words16(data, row * TILE + (vector ^ (row & 7)) * 16)
        else:
            swizzled = ((vector & 1) ^ ((row >> 2) & 1)) * 16
            target = _words16(data, group * TILE * 32 + row * 32 + swizzled)
        words = cute.make_rmem_tensor(4, cutlass.Uint32)
        cute.copy(copy16, target, words)
        low = ((negative >> 7) & cutlass.Uint32(1)) * cutlass.Uint32(0x88888888)
        high = ((negative >> 15) & cutlass.Uint32(1)) * cutlass.Uint32(0x88888888)
        words[0] = words[0] ^ low
        words[1] = words[1] ^ low
        words[2] = words[2] ^ high
        words[3] = words[3] ^ high
        cute.copy(copy16, words, target)


@cute.jit
def _fix_gathered_v(copy16, data, row, vector):
    target = _words16(data, row * TILE + (vector ^ (row & 7)) * 16)
    words = cute.make_rmem_tensor(4, cutlass.Uint32)
    cute.copy(copy16, target, words)
    invalid = cutlass.Uint32(0)
    for word in cutlass.range_constexpr(4):
        invalid = invalid | _nan_lanes(words[word])
    if invalid != 0:
        for word in cutlass.range_constexpr(4):
            words[word] = _zero_nans(words[word])
        cute.copy(copy16, words, target)


@cute.jit
def _pack_gathered_kv(
    k_atom,
    k_tensor,
    k_layout,
    k_mma,
    k_sf,
    v_atom,
    v_tensor,
    v_layout,
    packed,
    bound,
    heads_k,
    num_tiles,
    tile,
    head,
    batch,
    wide_qk,
):
    thread, _, _ = cute.arch.thread_idx()
    rank = Int64(batch) * heads_k + head
    slot = rank * num_tiles + tile
    storage = utils.SmemAllocator().allocate(_TmaPackStorage)
    barrier = storage.ready.ptr
    data = storage.data.data_ptr()
    scale_dest = data + PACKED_K_BYTES
    value_dest = data + PACKED_V_OFFSET
    out = packed.iterator + cute.assume(slot * PACKED_KV_SLOT, divby=16)
    scale_peaks = storage.scale_peaks.get_tensor(cute.make_layout(4))
    scale_totals = storage.scale_totals.get_tensor(cute.make_layout(4))
    if thread == 0:
        cute.arch.mbarrier_init(barrier, 1)
    cute.arch.sync_threads()
    if cute.arch.warp_idx() == 0:
        k_smem = cute.make_tensor(
            cute.recast_ptr(data, k_layout.inner, dtype=cutlass.Float4E2M1FN), k_layout.outer
        )
        v_smem = cute.make_tensor(
            cute.recast_ptr(value_dest, v_layout.inner, dtype=cutlass.Float8E4M3FN),
            v_layout.outer,
        )
        k_gmem = cute.flat_divide(k_tensor, (TILE, 2 * TILE))
        k_smem, k_gmem = cute.nvgpu.cpasync.tma_partition(
            k_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(k_smem, 0, 3),
            cute.group_modes(k_mma.get_slice(0).partition_B(k_gmem), 0, 3),
        )
        v_gmem = cute.flat_divide(v_tensor, (PACK_V_ROWS, TILE))
        v_smem, v_gmem = cute.nvgpu.cpasync.tma_partition(
            v_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(v_smem, 0, 3),
            cute.group_modes(v_gmem, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, PACKED_KV_SLOT)
        cute.copy(k_atom, k_gmem[None, tile, 0, (head, batch)], k_smem, tma_bar_ptr=barrier)
        cute.copy(v_atom, v_gmem[None, 0, tile, (head, batch)], v_smem, tma_bar_ptr=barrier)
        with cute.arch.elect_one():
            origin = k_sf.iterator + cute.assume(slot * PACK_KSF_BYTES, divby=16)
            cute.arch.inline_ptx(
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                "[{$r0}], [{$r1}], {$r2}, [{$r3}];",
                read_only_args=[
                    Int32(scale_dest.toint()),
                    Int64(origin.toint()),
                    Int32(PACK_KSF_BYTES),
                    Int32(barrier.toint()),
                ],
            )
    cute.arch.mbarrier_wait(barrier, 0)
    copy16 = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128
    )
    vector = thread & 7
    first_row = thread >> 3
    for wave in cutlass.range_constexpr(TILE * 8 // PACK_THREADS):
        row = first_row + wave * (PACK_THREADS // 8)
        _fix_gathered_k(copy16, data, scale_dest, row, vector, wide_qk)
        _fix_gathered_v(copy16, value_dest, row, vector)
    if thread < (PACK_V_ROWS - TILE) * 8:
        _fix_gathered_v(copy16, value_dest, first_row + TILE, vector)
    # All key-code sign corrections have read the original scale bytes.
    cute.arch.sync_threads()
    if thread < PACK_KSF_BYTES // 16:
        words = cute.make_rmem_tensor(4, cutlass.Uint32)
        target = _words16(scale_dest, thread * 16)
        cute.copy(copy16, target, words)
        max_byte = cutlass.Uint32(0)
        total = Int32(0)
        for word in cutlass.range_constexpr(4):
            canonical = _zero_nans(words[word]) & cutlass.Uint32(0x7F7F7F7F)
            words[word] = canonical
            for byte in cutlass.range_constexpr(4):
                code = (canonical >> (8 * byte)) & cutlass.Uint32(0x7F)
                max_byte = max(max_byte, code)
                total = total + Int32(code)
        cute.copy(copy16, words, target)
        warp_max = cute.arch.warp_redux_sync(Int32(max_byte), "max")
        warp_total = cute.arch.warp_redux_sync(total, "add")
        if (thread & 31) == 0:
            scale_peaks[thread // 32] = warp_max
            scale_totals[thread // 32] = warp_total
    cute.arch.fence_view_async_shared()
    cute.arch.sync_threads()
    if thread == 0:
        peak = max(max(scale_peaks[0], scale_peaks[1]), max(scale_peaks[2], scale_peaks[3]))
        # For these tile counts, reserve the upper byte for the maximum and
        # rank this tile by the quantized sum of its scale bytes.
        lower = Int32(0xFFFFFF) - tile
        if 16 <= num_tiles and num_tiles <= 128:
            sm = scale_totals[0] + scale_totals[1] + scale_totals[2] + scale_totals[3]
            lower = ((sm >> 2) << 8) | (Int32(255) - tile)
        bound[slot] = (peak << 24) | lower
        cute.arch.inline_ptx(
            "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
            read_only_args=[Int64(out.toint()), Int32(data.toint()), Int32(PACKED_KV_SLOT)],
        )
        cute.arch.cp_async_bulk_commit_group()
        cute.arch.cp_async_bulk_wait_group(0, read=False)


@cute.jit
def launch_pack_kv(
    k4: cute.Tensor,
    k_sf: cute.Tensor,
    v4: cute.Tensor,
    packed: cute.Tensor,
    bound: cute.Tensor,
    batch: Int32,
    num_keys: Int32,
    heads_k: Int32,
    stream: cuda.CUstream,
    query_pack=None,
    wide_qk: cutlass.Constexpr = False,
):
    """Repack the K and V operands of the eight-product inputs for the attention kernel.

    Flat, contiguous, 16-byte aligned uint8 views of k4 (b, s_k, h_k, 128), k_sf
    (b, h_k, tiles * 2048) and v4 (b, h_k, 144, tiles * 128), tiles = ceil(s_k / 128). Per
    (b, h_k, tile) the slot at ((b * h_k + h_k index) * tiles + tile) * PACKED_KV_SLOT of
    `packed` holds the key codes (the sign of each scale folded into its codes), the
    magnitudes of the key scales, and the first 136 value rows. Values use 128-byte swizzled
    rows; keys use 32-byte swizzled panels, or 128-byte swizzled rows with `wide_qk` (the layout
    the attention kernel built with wide_qk reads). NaN codes and keys
    past s_k are zero. Each tile writes one `bound` word containing its largest
    scale byte and inverted index, for attention to reduce by KV head.
    `packed` must not alias the sources.
    """
    num_tiles = (num_keys - 1) // TILE + 1
    padded_keys = num_tiles * TILE
    fp4 = cutlass.Float4E2M1FN
    fp8 = cutlass.Float8E4M3FN
    k_tiler = (TILE, TILE, 2 * TILE)
    k_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
        fp4,
        fp4,
        OperandMajorMode.K,
        OperandMajorMode.K,
        fp8,
        SF_VEC,
        tcgen05.CtaGroup.ONE,
        k_tiler[:2],
    )
    k_shape = k_mma.partition_shape_B((TILE, 2 * TILE))
    k_layout = cute.select(
        tcgen05.tile_to_mma_shape(
            tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128
                if wide_qk
                else tcgen05.SmemLayoutAtomKind.K_SW32,
                fp4,
            ),
            cute.append(k_shape, 1),
            order=(1, 2, 3),
        ),
        mode=[0, 1, 2],
    )
    k_gmem = cute.make_tensor(
        cute.recast_ptr(k4.iterator, dtype=fp4),
        cute.make_layout(
            (num_keys, 2 * TILE, (heads_k, batch)),
            stride=(2 * TILE * heads_k, 1, (2 * TILE, heads_k * num_keys * 2 * TILE)),
        ),
    )
    k_atom, k_tensor = cute.nvgpu.make_tiled_tma_atom_B(
        cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
        k_gmem,
        k_layout,
        k_tiler,
        k_mma,
        (1, 1, 1, 1),
    )
    v_layout = cute.tile_to_shape(
        tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, fp8),
        (PACK_V_ROWS, TILE, 1),
        (0, 1, 2),
    )
    v_gmem = cute.make_tensor(
        cute.recast_ptr(v4.iterator, dtype=fp8),
        cute.make_layout(
            (PACK_V_INPUT_ROWS, num_keys, (heads_k, batch)),
            stride=(
                padded_keys,
                1,
                (PACK_V_INPUT_ROWS * padded_keys, heads_k * PACK_V_INPUT_ROWS * padded_keys),
            ),
        ),
    )
    v_atom, v_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
        cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        v_gmem,
        v_layout,
        (PACK_V_ROWS, TILE),
    )
    q_tiles = 0
    if cutlass.const_expr(query_pack is not None):
        q_tiles = 8
    _pack_kv_tma_kernel(
        k_atom,
        k_tensor,
        k_layout,
        k_mma,
        k_sf,
        v_atom,
        v_tensor,
        v_layout,
        packed,
        bound,
        heads_k,
        num_tiles,
        query_pack,
        wide_qk,
    ).launch(grid=[num_tiles + q_tiles, heads_k, batch], block=[PACK_THREADS, 1, 1], stream=stream)


@cute.kernel
def _pack_query_tail_kernel(query_pack, heads_k: Int32):
    group_head, kv_head, _ = cute.arch.block_idx()
    _pack_query_tail(query_pack, kv_head, group_head, heads_k)


@cute.jit
def launch_pack_query_tail(
    q4: cute.Tensor,
    q_sf: cute.Tensor,
    packed_q4: cute.Tensor,
    packed_qsf: cute.Tensor,
    queries: Int32,
    heads_q: Int32,
    heads_k: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    """The rows behind the last full 256-row query tile (at most PACKED_QUERY_ROWS_PER_HEAD of
    them) of one batch, per KV head: the rows of its 8 query heads side by side in one query
    tile of `packed_q4` (codes, (256, h_k, 128) bytes) and `packed_qsf` (their scales)."""
    _pack_query_tail_kernel(
        (q4, q_sf, packed_q4, packed_qsf, queries, heads_q), Int32(heads_k)
    ).launch(grid=[8, heads_k, 1], block=[PACK_THREADS, 1, 1], stream=stream)


# ---------------------------------------------------------------------------------------------
# The last wave of work tiles: when the output tiles do not fill a whole number of waves of
# CTAs, the CTAs of the last wave split its tiles' keys among them and write partial rows
# (unnormalized sums, their denominator and softmax reference); a second kernel merges them.
# ---------------------------------------------------------------------------------------------

MERGE_WARPS = 4


def tail_config(sms, batch, query_tiles, heads_q, heads_k, key_tiles, compact):
    """How the last wave of work tiles is split among the CTAs of `sms` SMs (None: no split).
    query_tiles: 256-row query tiles per head; compact: the query tail is packed."""
    if query_tiles * (heads_q // heads_k) % 2 or key_tiles < 16:
        return None
    clusters = sms // 2
    output_tiles = batch * heads_q * query_tiles + (heads_k if compact else 0)
    full_waves, tail_clusters = divmod(output_tiles // 2, clusters)
    if not full_waves or not tail_clusters or 3 * tail_clusters > 2 * clusters:
        return None
    span = 0
    period = 1
    single_helpers = -1
    if 2 * tail_clusters <= clusters:
        min_keys, split_cap = (4, 16) if compact else (8, 8)
        splits = min(clusters // tail_clusters, key_tiles // min_keys, split_cap)
        pieces = tail_clusters * splits
    else:
        splits = 2
        single_helpers = 2 * clusters - 3 * tail_clusters
        pieces = tail_clusters * splits
    return (
        2 * clusters,
        2 * full_waves * clusters,
        2 * tail_clusters,
        splits,
        span,
        key_tiles,
        period,
        2 * pieces,
        single_helpers,
    )


@cute.jit
def _partial_row(partials, offset):
    return partials.iterator + cute.assume(offset, divby=8)


@cute.jit
def _read_partial_stats(partials, offset):
    pointer = _partial_row(partials, offset) + 128
    stats = cute.make_tensor(cute.recast_ptr(pointer, dtype=Float32), cute.make_layout(4))
    values = cute.make_rmem_tensor(4, Float32)
    values.store(stats.load())
    return values[0], values[1], values[2]


@cute.kernel
def _merge_tail(
    partials: cute.Tensor,
    v_scale: cute.Tensor,
    out: cute.Tensor,
    queries: Int32,
    query_tiles: cutlass.Constexpr[int],
    heads_q: cutlass.Constexpr[int],
    heads_k: cutlass.Constexpr[int],
    full_ctas: cutlass.Constexpr[int],
    tail_ctas: cutlass.Constexpr[int],
    splits: cutlass.Constexpr[int],
    span: cutlass.Constexpr[int],
    key_tiles: cutlass.Constexpr[int],
    period: cutlass.Constexpr[int],
    compact: cutlass.Constexpr[bool],
):
    row_block, tail, _ = cute.arch.block_idx()
    local_row = row_block * MERGE_WARPS + cute.arch.warp_idx()
    work = full_ctas + tail
    row = (work % query_tiles) * (2 * TILE) + local_row
    query_head = work // query_tiles
    if cutlass.const_expr(compact):
        regular_tiles = query_tiles * heads_q
        if work >= regular_tiles:
            row = query_tiles * (2 * TILE) + local_row % PACKED_QUERY_ROWS_PER_HEAD
            query_head = (work - regular_tiles) * (
                heads_q // heads_k
            ) + local_row // PACKED_QUERY_ROWS_PER_HEAD
    if row < queries:
        # query_head counts (batch, query head) pairs: its KV head and output row likewise.
        kv_head = query_head // (heads_q // heads_k)
        batch_index = query_head // heads_q
        head_in_batch = query_head - batch_index * heads_q
        channel = 4 * cute.arch.lane_idx()
        reference = cute.make_rmem_tensor(splits, Float32)
        sums = cute.make_rmem_tensor(splits, Float32)
        scale_to_octaves = Float32(0.0)
        max_reference = -Float32.inf
        row_offset = (tail * (2 * TILE) + local_row) * PARTIAL_ROW_PITCH
        part_stride = tail_ctas * (2 * TILE) * PARTIAL_ROW_PITCH
        actual_splits = Int32(splits)
        if cutlass.const_expr(span != 0):
            first_key = (tail // 2) * key_tiles
            first = fmha_utils.stream_fragment_index(first_key, key_tiles, span, period)
            end = fmha_utils.stream_fragment_index(first_key + key_tiles, key_tiles, span, period)
            actual_splits = end - first
            first_cta = 2 * first + (tail & 1)
            row_offset = (first_cta * (2 * TILE) + local_row) * PARTIAL_ROW_PITCH
            part_stride = 2 * (2 * TILE) * PARTIAL_ROW_PITCH
        for split in cutlass.range_constexpr(splits):
            if split < actual_splits:
                denominator, row_reference, reference_scale = _read_partial_stats(
                    partials, row_offset + split * part_stride
                )
                sums[split] = denominator
                reference[split] = row_reference
                max_reference = cute.arch.fmax(max_reference, row_reference)
                if cutlass.const_expr(split == 0):
                    scale_to_octaves = reference_scale

        numerators = cute.make_rmem_tensor(4, Float32)
        numerators.fill(0.0)
        den = Float32(0.0)
        for split in cutlass.range_constexpr(splits):
            if split < actual_splits:
                row_ptr = _partial_row(partials, row_offset + split * part_stride)
                values = cute.make_tensor(
                    row_ptr + cute.assume(channel, divby=4), cute.make_layout(4)
                )
                weight = cute.math.exp2(
                    (reference[split] - max_reference) * scale_to_octaves, fastmath=True
                )
                numerators.store(numerators.load() + values.load().to(Float32) * weight)
                den = den + weight * sums[split]

        scale = cute.make_tensor(
            v_scale.iterator + cute.assume(kv_head * 128 + channel, divby=4),
            cute.make_layout(4),
        )
        out_row = Int64(batch_index) * queries + Int64(row)
        out_offset = (out_row * heads_q + head_in_batch) * 128 + channel
        output = cute.make_tensor(
            out.iterator + cute.assume(out_offset, divby=4), cute.make_layout(4)
        )
        output.store((numerators.load() * (Float32(1.0) / den) * scale.load()).to(cutlass.BFloat16))


@cute.jit
def launch_merge_tail(
    partials: cute.Tensor,
    v_scale: cute.Tensor,
    out: cute.Tensor,
    queries: Int32,
    stream: cuda.CUstream,
    query_tiles: cutlass.Constexpr[int],
    heads_q: cutlass.Constexpr[int],
    heads_k: cutlass.Constexpr[int],
    full_ctas: cutlass.Constexpr[int],
    tail_ctas: cutlass.Constexpr[int],
    splits: cutlass.Constexpr[int],
    span: cutlass.Constexpr[int],
    key_tiles: cutlass.Constexpr[int],
    period: cutlass.Constexpr[int],
    compact: cutlass.Constexpr[bool],
):
    """Merge the partial rows of the last wave of work tiles (`tail_config`) into `out`
    (BF16)."""
    _merge_tail(
        partials,
        v_scale,
        out,
        queries,
        query_tiles,
        heads_q,
        heads_k,
        full_ctas,
        tail_ctas,
        splits,
        span,
        key_tiles,
        period,
        compact,
    ).launch(
        grid=((2 * TILE) // MERGE_WARPS, tail_ctas, 1),
        block=(32 * MERGE_WARPS, 1, 1),
        stream=stream,
    )
