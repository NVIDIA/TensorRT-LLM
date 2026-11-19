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

"""Full attention for head_dim 128 with both products on NVFP4 tensor cores (Blackwell).

Per query row r of query head h and key j, over consecutive 128-key tiles:

    score[r, j] = mma(q4, k4)[r, j] * q_mult[r] + k_bias[h, j]
    exact[r, j] = dot(q[r], k[j]) * scale - q_shift[r]        (the n largest scores of the tile)
    p[r, j]     = exp(score[r, j] - m[r]),  m = running maximum of the scores left in P
    out[r]      = sum_j P4[r, j] * V4[:, j] + sum_exact exp(min(exact - m, 60)) * v[j] * v_rscale
    answer[r]   = out[r] / den[r] * v_scale

Q4, K4 and V4 arrive packed (E2M1 codes, one E4M3 scale per 16 elements, scales stored times
2688). P4 is the tile's probabilities packed the same way inside the kernel, with the n exact
keys removed. n is fixed at compile time.

The paired variant (compile time, n = 0) carries every operand as two NVFP4 blocks that sit
side by side along the contracted dimension, so that one product of twice the width computes
x0 * y0 + x1 * y1:

    left operands (Q, P):   x0 = NVFP4(3/4 x),  x1 = NVFP4(x - x0)
    right operands (K, V):  y0 = NVFP4(y),      y1 = NVFP4(4 y - 3 y0)

Q4 and K4 are then 256 codes per row and V4 is 256 codes per channel per 128-key tile
(y0 of the tile's keys, then y1); the kernel packs both blocks of P.

Warp roles: two softmax warpgroups (one per 128-row half of the 256-row CTA tile) turn scores
into packed P; the correction warpgroup rescales the PV accumulators when a row maximum moves,
recomputes the exact keys in FP32, adds their value rows to the accumulators and stores the
result; one warp issues every tensor-core product; one warp drives the TMA loads of the packed
operands and one those of the k_bias tiles and of the original K and V tiles.

Shared memory besides the packed operand stages: the CTA's 256 original query rows (each copied
by the correction thread that owns the row), the current original K and V tiles, v_rscale, a
few k_bias tiles and, in the paired variant, the current tile's scores
of every softmax thread.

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
"""

import math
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
SF_VEC = 16
TILE = 128
# The row maximum tracks the scores that stay in P, so an exact score may exceed it. Its
# weight exp(exact - maximum) is capped at exp(EXACT_LOGIT_CAP) so that the PV accumulator,
# which also carries MMA_UNIT, stays finite in FP32.
EXACT_LOGIT_CAP = 60.0
# Distance (in units of the scores) from a row's largest score to the reference its
# probabilities are taken against, at the time the reference moves.
ROW_REFERENCE_MARGIN = 2.0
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
# TMEM columns of a scale-factor tile per 64 contracted elements, and the 32-bit words of one
# such group in shared memory (128 rows of 4 scales).
SF_COLS_PER_GROUP = 4
SF_WORDS_PER_GROUP = 128
# Paired variant: words between the shared-memory score rows of consecutive softmax threads.
# The 4 words past the tile put consecutive threads 4 banks apart, so the 128-bit accesses of
# a warp load every bank equally.
SCRATCH_PITCH = TILE + 4
# Rows of the scale-factor table the kernel uses: the non-negative E4M3 bytes.
SF_TABLE_ROWS = 128
# k_bias tiles in shared memory at a time; the softmax threads free them tile by tile.
KB_STAGES = 4


def make_thread_cooperative_group(size: int):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, size)


def _select_f32(cond, if_value, else_value) -> Float32:
    return Float32(cutlass.select_(cond, Float32(if_value), Float32(else_value)))


def _select_i32(cond, if_value, else_value) -> Int32:
    return Int32(cutlass.select_(cond, Int32(if_value), Int32(else_value)))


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


def _e2m1_word(values) -> Int32:
    """Eight FP32 values to eight E2M1 codes, element i in bits [4i, 4i+4)."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a, b, c, d;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b, {$r3}, {$r2};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 c, {$r5}, {$r4};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d, {$r7}, {$r6};\n"
        "  mov.b32 {$w0}, {a, b, c, d};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[Float32(v) for v in values],
    )


def _e2m1_word_decoded(values):
    """Eight FP32 values to eight E2M1 codes (element i in bits [4i, 4i+4)) and the eight
    values those codes stand for."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b8 a, b, c, d;\n"
        "  .reg .b32 h;\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b, {$r3}, {$r2};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 c, {$r5}, {$r4};\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d, {$r7}, {$r6};\n"
        "  mov.b32 {$w0}, {a, b, c, d};\n"
        "  cvt.rn.f16x2.e2m1x2 h, a;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 {$w1}, lo;\n"
        "  cvt.f32.f16 {$w2}, hi;\n"
        "  cvt.rn.f16x2.e2m1x2 h, b;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 {$w3}, lo;\n"
        "  cvt.f32.f16 {$w4}, hi;\n"
        "  cvt.rn.f16x2.e2m1x2 h, c;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 {$w5}, lo;\n"
        "  cvt.f32.f16 {$w6}, hi;\n"
        "  cvt.rn.f16x2.e2m1x2 h, d;\n"
        "  mov.b32 {lo, hi}, h;\n"
        "  cvt.f32.f16 {$w7}, lo;\n"
        "  cvt.f32.f16 {$w8}, hi;\n"
        "}",
        write_only_types=[Int32] + [Float32] * 8,
        read_only_args=[Float32(v) for v in values],
    )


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


def _pair_first_block(values, inverse_share: float):
    """First NVFP4 block of 16 values given in units of its code step.

    Returns its two code words and, per value, what the codes leave of value / share,
    negated.
    """
    words = []
    rest = []
    for w in range(0, len(values), 8):
        decoded = _e2m1_word_decoded(values[w : w + 8])
        words.append(decoded[0])
        for j in range(0, 8, 2):
            r0, r1 = cute.arch.fma_packed_f32x2(
                (values[w + j], values[w + j + 1]),
                (-inverse_share, -inverse_share),
                (decoded[1 + j], decoded[2 + j]),
            )
            rest.append(r0)
            rest.append(r1)
    return words, rest


def _sum(values) -> Float32:
    """Sum of an even number of FP32 values, added pairwise as a tree."""
    sums = [(values[j], values[j + 1]) for j in range(0, len(values), 2)]
    while len(sums) > 1:
        sums = [
            cute.arch.add_packed_f32x2(sums[j], sums[j + 1]) for j in range(0, len(sums) - 1, 2)
        ] + sums[len(sums) & ~1 :]
    return sums[0][0] + sums[0][1]


def _max_magnitude(values) -> Float32:
    """Largest magnitude of FP32 values, reduced as a tree."""
    peaks = [cute.math.absf(value) for value in values]
    while len(peaks) > 1:
        peaks = [cute.arch.fmax(peaks[j], peaks[j + 1]) for j in range(0, len(peaks) - 1, 2)] + (
            peaks[len(peaks) & ~1 :]
        )
    return peaks[0]


class BlackwellTefAttentionForward:
    arch_str: str = "sm_100"

    def __init__(self, exact_keys: int, is_persistent: bool, pair: bool = False):
        """
        :param exact_keys: keys per query row per 128-key tile whose score and value product
            are recomputed in FP32 from the original rows.
        :param is_persistent: one CTA per SM walking the work tiles, instead of one CTA per tile.
        :param pair: every operand is two NVFP4 blocks along the contracted dimension
            (requires exact_keys = 0).
        """
        if exact_keys < 0 or exact_keys > 6:
            raise ValueError(f"exact_keys must be in [0, 6], got {exact_keys}")
        if pair and exact_keys != 0:
            raise ValueError("The paired variant has no exact keys")
        self.exact_keys = exact_keys
        self.pair = pair
        self.is_persistent = is_persistent
        self.head_dim = 128
        self.acc_dtype = Float32
        self.fp4_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.cta_tiler = (2 * TILE, TILE, self.head_dim)
        # NVFP4 blocks per operand along the contracted dimension.
        self.blocks = 2 if pair else 1
        self.qk_width = self.blocks * self.head_dim
        self.pv_width = self.blocks * TILE
        # (rows, keys, contracted head_dim) and (rows, channels, contracted keys)
        self.qk_mma_tiler = (TILE, TILE, self.qk_width)
        self.pv_mma_tiler = (TILE, self.head_dim, self.pv_width)
        self.cluster_shape_mn = (1, 1)

        self.softmax0_warp_ids = (0, 1, 2, 3)
        self.softmax1_warp_ids = (4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.orig_load_warp_id = 14
        self.empty_warp_id = 15
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.arch_str)

        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * 16
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp
            * (
                1
                + len(self.softmax0_warp_ids)
                + len(self.softmax1_warp_ids)
                + len(self.correction_warp_ids)
            ),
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
        self.tmem_p_code_cols = self.pv_width * self.fp4_dtype.width // 32
        self.tmem_pv_sf_cols = SF_COLS_PER_GROUP * (self.pv_width // 64)
        self.tmem_qk_sf_cols = SF_COLS_PER_GROUP * (self.qk_width // 64)
        self.tmem_qk0_sf_offset = 224
        self.tmem_qk1_sf_offset = 96
        if (
            self.tmem_p_code_cols + 2 * self.tmem_pv_sf_cols
            > self.tmem_qk1_sf_offset - self.tmem_p1_offset
            or 2 * self.tmem_qk_sf_cols > TILE - self.tmem_qk1_sf_offset
        ):
            raise RuntimeError("P and the scale factors do not fit inside one S accumulator")
        self.tmem_vec0_offset = 0
        self.tmem_vec1_offset = 128
        vec_cols = 2
        while vec_cols < 2 + exact_keys:
            vec_cols *= 2
        self.vec_cols = vec_cols

        self.num_regs_softmax = 192
        self.num_regs_correction = 96
        self.num_regs_other = 32
        self.buffer_align_bytes = 1024

        self.q_stage = 2
        # The paired variant spends shared memory on one score row per softmax thread.
        self.kv_stage = 2 if pair else 3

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
        v_scale_tensor: cute.Tensor,
        v_rscale_tensor: cute.Tensor,
        sf_table_tensor: cute.Tensor,
        o_tensor: cute.Tensor,
        problem_size: Tuple[Int32, Int32, Int32, Int32, Int32],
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
        :param v_tensor: (b, s_k, h_k, 136) BF16 original values, columns >= 128 unused
        :param q_mult_tensor: (b, s_q, h_q) FP32
        :param q_shift_tensor: (b, s_q, h_q) FP32
        :param k_bias_tensor: (b, h_q, s_kp) FP32, -inf for keys >= s_k
        :param v_scale_tensor: (b, h_k, 128) FP32
        :param v_rscale_tensor: (b, h_k, 128) FP32
        :param sf_table_tensor: (256, 4) FP32, per E4M3 byte with value s: log2(2688 / s),
            s / 2688, 2688 / s and an unused column; only the non-negative bytes are read
        :param o_tensor: (b, s_q, h_q, 128) BF16 output
        :param problem_size: (b, s_q, s_k, h_q, h_k)
        :param scale: softmax scale of the exact scores
        """
        b, s_q, s_k, h_q, h_k = problem_size
        h_r = h_q // h_k
        d = self.head_dim
        s_kp = (s_k + TILE - 1) // TILE * TILE
        self.o_dtype = o_tensor.element_type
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
        v_sf = cute.make_tensor(
            v_sf_tensor.iterator,
            blockscaled_utils.tile_atom_to_shape_SF((d, s_v, (h_k, b)), SF_VEC),
        )
        o = cute.make_tensor(
            o_tensor.iterator,
            cute.make_layout((s_q, d, heads), stride=(d * h_q, 1, ((d, d * h_r), d * h_q * s_q))),
        )
        mQ = cute.make_tensor(q_tensor.iterator, o.layout)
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
        per_channel = cute.make_layout((d, heads), stride=(1, ((0, d), d * h_k)))
        mVScale = cute.make_tensor(v_scale_tensor.iterator, per_channel)
        mVRScale = cute.make_tensor(v_rscale_tensor.iterator, per_channel)
        mSfTable = cute.make_tensor(
            sf_table_tensor.iterator, cute.make_layout((4, 256), stride=(1, 4))
        )

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, heads)), self.cta_tiler, self.is_persistent
        )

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
        pv_tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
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

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (qk_tiled_mma.thr_id.shape,)
        )

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, self.fp4_dtype, self.q_stage
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, self.fp4_dtype, self.kv_stage
        )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.fp4_dtype, self.kv_stage
        )
        q_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            qk_tiled_mma, self.qk_mma_tiler, SF_VEC, self.q_stage
        )
        k_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            qk_tiled_mma, self.qk_mma_tiler, SF_VEC, self.kv_stage
        )
        v_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            pv_tiled_mma, self.pv_mma_tiler, SF_VEC, self.kv_stage
        )
        # One stage per softmax warpgroup.
        p_sf_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            pv_tiled_mma, self.pv_mma_tiler, SF_VEC, 2
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, self.fp4_dtype, 1
        )
        # K and V tiles alternate in the same staged buffers.
        if cutlass.const_expr(
            cute.cosize(k_smem_layout_staged) != cute.cosize(v_smem_layout_staged)
            or cute.cosize(k_sf_smem_layout_staged) != cute.cosize(v_sf_smem_layout_staged)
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
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, v4, v_smem_layout, self.pv_mma_tiler, pv_tiled_mma, cluster_shape
        )
        v_sf_smem_layout = cute.slice_(v_sf_smem_layout_staged, (None, None, None, 0))
        tma_atom_v_sf, tma_tensor_v_sf = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            v_sf,
            v_sf_smem_layout,
            self.pv_mma_tiler,
            pv_tiled_mma,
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
        self.tma_copy_orig_bytes = 2 * cute.size_in_bytes(cutlass.BFloat16, orig_smem_layout)
        kb_smem_layout = cute.make_layout(TILE)
        tma_atom_kb, tma_tensor_kb = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mKBias, kb_smem_layout, (TILE,)
        )
        self.tma_copy_kb_bytes = cute.size_in_bytes(Float32, kb_smem_layout)
        orig_rows = TILE if self.exact_keys > 0 else 1

        self.tma_copy_q_bytes = cute.size_in_bytes(
            self.fp4_dtype, q_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, q_sf_smem_layout)
        self.tma_copy_k_bytes = cute.size_in_bytes(
            self.fp4_dtype, k_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, k_sf_smem_layout)
        self.tma_copy_v_bytes = cute.size_in_bytes(
            self.fp4_dtype, v_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, v_sf_smem_layout)

        @cute.struct
        class SharedStorage:
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, 2]
            p0_mma_mbar_ptr: cute.struct.MemRange[Int64, 2]
            p1_mma_mbar_ptr: cute.struct.MemRange[Int64, 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, 2]
            o0_ready_mbar_ptr: cute.struct.MemRange[Int64, 2]
            o1_ready_mbar_ptr: cute.struct.MemRange[Int64, 2]
            load_orig_mbar_ptr: cute.struct.MemRange[Int64, 2]
            load_kb_mbar_ptr: cute.struct.MemRange[Int64, KB_STAGES * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, 2 * 2]
            s0_p1_inplace_barrier_ptr: cute.struct.MemRange[Int64, 2]
            s1_p0_inplace_barrier_ptr: cute.struct.MemRange[Int64, 2]
            qk_sf_inplace_0_barrier_ptr: cute.struct.MemRange[Int64, 2]
            qk_sf_inplace_1_barrier_ptr: cute.struct.MemRange[Int64, 2]
            tmem_holding_buf: Int32
            sVRScale: cute.struct.MemRange[Float32, d]
            sKBias: cute.struct.Align[
                cute.struct.MemRange[Float32, KB_STAGES * TILE], self.buffer_align_bytes
            ]
            # Paired variant: the tile's scores of every softmax thread, replaced block by
            # block with the block's P code words.
            sScratch: cute.struct.Align[
                cute.struct.MemRange[Float32, 2 * TILE * SCRATCH_PITCH if self.pair else 4],
                self.buffer_align_bytes,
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
                cute.struct.MemRange[cutlass.BFloat16, orig_rows * pitch], self.buffer_align_bytes
            ]
            sVO: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, orig_rows * pitch], self.buffer_align_bytes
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
                cute.struct.MemRange[self.fp4_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sKSF: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(k_sf_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sPSF: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(p_sf_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_q_sf,
            tma_tensor_q_sf,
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
            tma_atom_ko,
            tma_tensor_ko,
            tma_atom_vo,
            tma_tensor_vo,
            o,
            mQ,
            mQMult,
            mQShift,
            mVScale,
            mVRScale,
            mSfTable,
            s_q,
            s_k,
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
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ4: cute.Tensor,
        tma_atom_q_sf: cute.CopyAtom,
        mQSF: cute.Tensor,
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
        tma_atom_ko: cute.CopyAtom,
        mKO: cute.Tensor,
        tma_atom_vo: cute.CopyAtom,
        mVO: cute.Tensor,
        mO: cute.Tensor,
        mQ: cute.Tensor,
        mQMult: cute.Tensor,
        mQShift: cute.Tensor,
        mVScale: cute.Tensor,
        mVRScale: cute.Tensor,
        mSfTable: cute.Tensor,
        seqlen_q: Int32,
        seqlen_k: Int32,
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
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k_sf)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v_sf)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        warp_threads = self.threads_per_warp
        softmax_threads = warp_threads * len(self.softmax0_warp_ids)
        corr_threads = warp_threads * len(self.correction_warp_ids)
        mma_group = make_thread_cooperative_group(1)

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=mma_group,
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_kv_producer, load_kv_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=mma_group,
            tx_count=self.tma_copy_k_bytes,
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_kv_full_mbar_ptr = storage.load_kv_mbar_ptr.data_ptr()
        load_kv_empty_mbar_ptr = load_kv_full_mbar_ptr + self.kv_stage
        mma_s0_producer, mma_s0_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.mma_s0_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        mma_s1_producer, mma_s1_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.mma_s1_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        p0_mma_producer, p0_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.p0_mma_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        p1_mma_producer, p1_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.p1_mma_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # The row vector of a stage sits in that stage's S columns, so the MMA warp joins the
        # softmax warpgroup as a producer: the next QK product waits until the vector was read.
        s0_corr_producer, s0_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads + warp_threads),
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.s0_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        s1_corr_producer, s1_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads + warp_threads),
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.s1_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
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
        load_orig_producer, load_orig_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.load_orig_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_orig_full_mbar_ptr = storage.load_orig_mbar_ptr.data_ptr()
        load_orig_empty_mbar_ptr = load_orig_full_mbar_ptr + 1
        # k_bias tiles: loaded by one warp, read by every softmax thread.
        load_kb_producer, load_kb_consumer = pipeline.PipelineAsync.create(
            num_stages=KB_STAGES,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(2 * softmax_threads),
            barrier_storage=storage.load_kb_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_kb_full_mbar_ptr = storage.load_kb_mbar_ptr.data_ptr()
        load_kb_empty_mbar_ptr = load_kb_full_mbar_ptr + KB_STAGES
        mma_corr_producer, mma_corr_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # Softmax0 signals after copying S0 to registers (P1 and its scale factors may then
        # overwrite S0 columns), and the other way around.
        s0_p1_inplace_producer, s0_p1_inplace_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.s0_p1_inplace_barrier_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        s1_p0_inplace_producer, s1_p0_inplace_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.s1_p0_inplace_barrier_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # Same for the Q/K scale factors of stage j, copied into S(1-j) by the MMA warp.
        qk_sf_inplace_0_producer, qk_sf_inplace_0_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.qk_sf_inplace_0_barrier_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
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
        _, mma_si_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=mma_group,
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.mma_s0_mbar_ptr.data_ptr() + softmax_stage * 2,
            defer_sync=True,
        ).make_participants()
        pi_mma_producer, _ = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.p0_mma_mbar_ptr.data_ptr() + softmax_stage * 2,
            defer_sync=True,
        ).make_participants()
        si_corr_producer, _ = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads + warp_threads),
            consumer_group=make_thread_cooperative_group(corr_threads),
            barrier_storage=storage.s0_corr_mbar_ptr.data_ptr() + softmax_stage * 2,
            defer_sync=True,
        ).make_participants()
        si_inplace_producer, _ = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.s0_p1_inplace_barrier_ptr.data_ptr() + softmax_stage * 2,
            defer_sync=True,
        ).make_participants()
        _, si_inplace_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=make_thread_cooperative_group(softmax_threads),
            barrier_storage=storage.s0_p1_inplace_barrier_ptr.data_ptr() + other_stage * 2,
            defer_sync=True,
        ).make_participants()
        si_qk_sf_inplace_producer, _ = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(softmax_threads),
            consumer_group=mma_group,
            barrier_storage=storage.qk_sf_inplace_0_barrier_ptr.data_ptr() + other_stage * 2,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.correction_warp_ids[0],
            arch=self.arch_str,
        )
        pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner)
        sQSF = storage.sQSF.get_tensor(q_sf_smem_layout_staged)
        sK = storage.sK.get_tensor(k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner)
        sKSF = storage.sKSF.get_tensor(k_sf_smem_layout_staged)
        sV = storage.sK.get_tensor(v_smem_layout_staged.outer, swizzle=v_smem_layout_staged.inner)
        sVSF = storage.sKSF.get_tensor(v_sf_smem_layout_staged)
        sPSF = storage.sPSF.get_tensor(p_sf_smem_layout_staged)
        d = self.head_dim
        orig_rows = TILE if self.exact_keys > 0 else 1
        pitch = ORIG_PITCH
        orig_layout = cute.make_layout((orig_rows, pitch, 1), stride=(pitch, 1, orig_rows * pitch))
        sKO = storage.sKO.get_tensor(orig_layout)
        sVO = storage.sVO.get_tensor(orig_layout)
        sQO = storage.sQO.get_tensor(cute.make_layout(2 * orig_rows * pitch))
        sVRScale = storage.sVRScale.get_tensor(cute.make_layout(d))
        sKBias = storage.sKBias.get_tensor(cute.make_layout((TILE, KB_STAGES), stride=(1, TILE)))
        sScratch = storage.sScratch.get_tensor(
            cute.make_layout(2 * TILE * SCRATCH_PITCH if self.pair else 4)
        )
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
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = pv_thr_mma.make_fragment_B(sV)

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
        pipeline_init_wait()
        kv_tiles = (seqlen_k + TILE - 1) // TILE

        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.empty_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                gQ = cute.flat_divide(mQ4, cute.select(self.qk_mma_tiler, mode=[0, 2]))
                tQsQ, tQgQ_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQ, 0, 3),
                    cute.group_modes(qk_thr_mma.partition_A(gQ), 0, 3),
                )
                tQgQ = tQgQ_all[None, None, 0, curr_block_coord[2]]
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
                gK = cute.flat_divide(mK4, cute.select(self.qk_mma_tiler, mode=[1, 2]))
                tKsK, tKgK_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_k,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sK, 0, 3),
                    cute.group_modes(qk_thr_mma.partition_B(gK), 0, 3),
                )
                tKgK = tKgK_all[None, None, 0, curr_block_coord[2]]
                gKSF = cute.local_tile(
                    mKSF, cute.select(self.qk_mma_tiler, mode=[1, 2]), (None, None, None)
                )
                tKsKSF, tKgKSF_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_k_sf,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sKSF, 0, 3),
                    cute.group_modes(qk_thr_mma.partition_B(gKSF), 0, 3),
                )
                tKsKSF = cute.filter_zeros(tKsKSF)
                tKgKSF_all = cute.filter_zeros(tKgKSF_all)
                tKgKSF = tKgKSF_all[None, None, 0, sf_l_k]
                gV = cute.flat_divide(mV4, cute.select(self.pv_mma_tiler, mode=[1, 2]))
                tVsV, tVgV_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sV, 0, 3),
                    cute.group_modes(pv_thr_mma.partition_B(gV), 0, 3),
                )
                tVgV = tVgV_all[None, 0, None, curr_block_coord[2]]
                gVSF = cute.local_tile(
                    mVSF, cute.select(self.pv_mma_tiler, mode=[1, 2]), (None, None, None)
                )
                tVsVSF, tVgVSF_all = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_v_sf,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sVSF, 0, 3),
                    cute.group_modes(pv_thr_mma.partition_B(gVSF), 0, 3),
                )
                tVsVSF = cute.filter_zeros(tVsVSF)
                tVgVSF_all = cute.filter_zeros(tVgVSF_all)
                tVgVSF = tVgVSF_all[None, 0, None, sf_l_k]

                q0_coord = 2 * curr_block_coord[0]
                q0_handle = load_q_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_q,
                    tQgQ[None, q0_coord],
                    tQsQ[None, q0_handle.index],
                    tma_bar_ptr=q0_handle.barrier,
                )
                cute.copy(
                    tma_atom_q_sf,
                    tQgQSF[None, q0_coord],
                    tQsQSF[None, q0_handle.index],
                    tma_bar_ptr=q0_handle.barrier,
                )
                k_handle = load_kv_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_k,
                    tKgK[None, 0],
                    tKsK[None, k_handle.index],
                    tma_bar_ptr=k_handle.barrier,
                )
                cute.copy(
                    tma_atom_k_sf,
                    tKgKSF[None, 0],
                    tKsKSF[None, k_handle.index],
                    tma_bar_ptr=k_handle.barrier,
                )
                q1_coord = q0_coord + 1
                q1_handle = load_q_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_q,
                    tQgQ[None, q1_coord],
                    tQsQ[None, q1_handle.index],
                    tma_bar_ptr=q1_handle.barrier,
                )
                cute.copy(
                    tma_atom_q_sf,
                    tQgQSF[None, q1_coord],
                    tQsQSF[None, q1_handle.index],
                    tma_bar_ptr=q1_handle.barrier,
                )
                kv_coord = Int32(1)
                for i in cutlass.range(1, kv_tiles, 1, unroll=1):
                    k_handle = load_kv_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_k,
                        tKgK[None, kv_coord],
                        tKsK[None, k_handle.index],
                        tma_bar_ptr=k_handle.barrier,
                    )
                    cute.copy(
                        tma_atom_k_sf,
                        tKgKSF[None, kv_coord],
                        tKsKSF[None, k_handle.index],
                        tma_bar_ptr=k_handle.barrier,
                    )
                    v_handle, load_kv_producer = self.kv_producer_acquire_and_advance(
                        load_kv_producer,
                        load_kv_empty_mbar_ptr,
                        load_kv_full_mbar_ptr,
                        self.tma_copy_v_bytes,
                    )
                    cute.copy(
                        tma_atom_v,
                        tVgV[None, kv_coord - 1],
                        tVsV[None, v_handle.index],
                        tma_bar_ptr=load_kv_full_mbar_ptr + v_handle.index,
                    )
                    cute.copy(
                        tma_atom_v_sf,
                        tVgVSF[None, kv_coord - 1],
                        tVsVSF[None, v_handle.index],
                        tma_bar_ptr=load_kv_full_mbar_ptr + v_handle.index,
                    )
                    kv_coord += 1
                v_handle, load_kv_producer = self.kv_producer_acquire_and_advance(
                    load_kv_producer,
                    load_kv_empty_mbar_ptr,
                    load_kv_full_mbar_ptr,
                    self.tma_copy_v_bytes,
                )
                cute.copy(
                    tma_atom_v,
                    tVgV[None, kv_coord - 1],
                    tVsV[None, v_handle.index],
                    tma_bar_ptr=load_kv_full_mbar_ptr + v_handle.index,
                )
                cute.copy(
                    tma_atom_v_sf,
                    tVgVSF[None, kv_coord - 1],
                    tVsVSF[None, v_handle.index],
                    tma_bar_ptr=load_kv_full_mbar_ptr + v_handle.index,
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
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
            p_sf_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
                pv_tiled_mma,
                self.pv_mma_tiler,
                SF_VEC,
                cute.slice_(p_sf_smem_layout_staged, (None, None, None, 0)),
            )
            v_sf_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
                pv_tiled_mma,
                self.pv_mma_tiler,
                SF_VEC,
                cute.slice_(v_sf_smem_layout_staged, (None, None, None, 0)),
            )

            def sf_tmem(col, layout):
                return cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + col, dtype=self.sf_dtype), layout
                )

            sf_cols = self.tmem_qk_sf_cols
            tCtQSF0 = sf_tmem(self.tmem_qk0_sf_offset, q_sf_tmem_layout)
            tCtKSF0 = sf_tmem(self.tmem_qk0_sf_offset + sf_cols, k_sf_tmem_layout)
            tCtQSF1 = sf_tmem(self.tmem_qk1_sf_offset, q_sf_tmem_layout)
            tCtKSF1 = sf_tmem(self.tmem_qk1_sf_offset + sf_cols, k_sf_tmem_layout)
            sf_cols = self.tmem_pv_sf_cols
            p_cols = self.tmem_p_code_cols
            tCtPSF0 = sf_tmem(self.tmem_p0_offset + p_cols, p_sf_tmem_layout)
            tCtVSF0 = sf_tmem(self.tmem_p0_offset + p_cols + sf_cols, v_sf_tmem_layout)
            tCtPSF1 = sf_tmem(self.tmem_p1_offset + p_cols, p_sf_tmem_layout)
            tCtVSF1 = sf_tmem(self.tmem_p1_offset + p_cols + sf_cols, v_sf_tmem_layout)

            copy_qsf0, tCsQSF0_s2t, tCtQSF0_s2t = self.s2t_copy_and_partition(sQSF, tCtQSF0)
            copy_ksf0, tCsKSF0_s2t, tCtKSF0_s2t = self.s2t_copy_and_partition(sKSF, tCtKSF0)
            copy_qsf1, tCsQSF1_s2t, tCtQSF1_s2t = self.s2t_copy_and_partition(sQSF, tCtQSF1)
            copy_ksf1, tCsKSF1_s2t, tCtKSF1_s2t = self.s2t_copy_and_partition(sKSF, tCtKSF1)
            copy_psf0, tCsPSF0_s2t, tCtPSF0_s2t = self.s2t_copy_and_partition(sPSF, tCtPSF0)
            copy_vsf0, tCsVSF0_s2t, tCtVSF0_s2t = self.s2t_copy_and_partition(sVSF, tCtVSF0)
            copy_psf1, tCsPSF1_s2t, tCtPSF1_s2t = self.s2t_copy_and_partition(sPSF, tCtPSF1)
            copy_vsf1, tCsVSF1_s2t, tCtVSF1_s2t = self.s2t_copy_and_partition(sVSF, tCtVSF1)
            p0_sf_stage = (None, None, None, None, 0)
            p1_sf_stage = (None, None, None, None, 1)

            while work_tile.is_valid_tile:
                q0_handle = load_q_consumer.wait_and_advance()
                tSrQ0 = tSrQ[None, None, None, q0_handle.index]
                q0_sf_stage = (None, None, None, None, q0_handle.index)
                k_handle = load_kv_consumer.wait_and_advance()
                tSrK0 = tSrK[None, None, None, k_handle.index]
                k_sf_stage = (None, None, None, None, k_handle.index)
                mma_s0_producer, s0_corr_producer, qk_sf_inplace_0_consumer = self.mma_qk(
                    qk_tiled_mma,
                    (tSrQ0, tSrK0, tStS0),
                    (
                        copy_qsf0,
                        tCsQSF0_s2t[q0_sf_stage],
                        tCtQSF0_s2t,
                        tCtQSF0,
                        copy_ksf0,
                        tCsKSF0_s2t[k_sf_stage],
                        tCtKSF0_s2t,
                        tCtKSF0,
                    ),
                    (mma_s0_producer, s0_corr_producer),
                    qk_sf_inplace_0_consumer,
                )
                q1_handle = load_q_consumer.wait_and_advance()
                tSrQ1 = tSrQ[None, None, None, q1_handle.index]
                q1_sf_stage = (None, None, None, None, q1_handle.index)
                mma_s1_producer, s1_corr_producer, qk_sf_inplace_1_consumer = self.mma_qk(
                    qk_tiled_mma,
                    (tSrQ1, tSrK0, tStS1),
                    (
                        copy_qsf1,
                        tCsQSF1_s2t[q1_sf_stage],
                        tCtQSF1_s2t,
                        tCtQSF1,
                        copy_ksf1,
                        tCsKSF1_s2t[k_sf_stage],
                        tCtKSF1_s2t,
                        tCtKSF1,
                    ),
                    (mma_s1_producer, s1_corr_producer),
                    qk_sf_inplace_1_consumer,
                )
                k_handle.release()
                pv_whether_acc = False
                for i in cutlass.range(1, kv_tiles, 1, unroll=1):
                    k_handle = load_kv_consumer.wait_and_advance()
                    tSrKi = tSrK[None, None, None, k_handle.index]
                    k_sf_stage = (None, None, None, None, k_handle.index)
                    mma_s0_producer, s0_corr_producer, qk_sf_inplace_0_consumer = self.mma_qk(
                        qk_tiled_mma,
                        (tSrQ0, tSrKi, tStS0),
                        (
                            copy_qsf0,
                            tCsQSF0_s2t[q0_sf_stage],
                            tCtQSF0_s2t,
                            tCtQSF0,
                            copy_ksf0,
                            tCsKSF0_s2t[k_sf_stage],
                            tCtKSF0_s2t,
                            tCtKSF0,
                        ),
                        (mma_s0_producer, s0_corr_producer),
                        qk_sf_inplace_0_consumer,
                    )
                    v_handle = load_kv_consumer.wait_and_advance()
                    tOrVi = tOrV[None, None, None, v_handle.index]
                    v_sf_stage = (None, None, None, None, v_handle.index)
                    mma_corr_producer, p0_mma_consumer, o0_ready_consumer = self.mma_pv(
                        pv_tiled_mma,
                        pv_whether_acc,
                        (tOrP0, tOrVi, tOtO0),
                        (
                            copy_psf0,
                            tCsPSF0_s2t[p0_sf_stage],
                            tCtPSF0_s2t,
                            tCtPSF0,
                            copy_vsf0,
                            tCsVSF0_s2t[v_sf_stage],
                            tCtVSF0_s2t,
                            tCtVSF0,
                        ),
                        (mma_corr_producer, p0_mma_consumer, o0_ready_consumer),
                    )
                    mma_s1_producer, s1_corr_producer, qk_sf_inplace_1_consumer = self.mma_qk(
                        qk_tiled_mma,
                        (tSrQ1, tSrKi, tStS1),
                        (
                            copy_qsf1,
                            tCsQSF1_s2t[q1_sf_stage],
                            tCtQSF1_s2t,
                            tCtQSF1,
                            copy_ksf1,
                            tCsKSF1_s2t[k_sf_stage],
                            tCtKSF1_s2t,
                            tCtKSF1,
                        ),
                        (mma_s1_producer, s1_corr_producer),
                        qk_sf_inplace_1_consumer,
                    )
                    k_handle.release()
                    mma_corr_producer, p1_mma_consumer, o1_ready_consumer = self.mma_pv(
                        pv_tiled_mma,
                        pv_whether_acc,
                        (tOrP1, tOrVi, tOtO1),
                        (
                            copy_psf1,
                            tCsPSF1_s2t[p1_sf_stage],
                            tCtPSF1_s2t,
                            tCtPSF1,
                            copy_vsf1,
                            tCsVSF1_s2t[v_sf_stage],
                            tCtVSF1_s2t,
                            tCtVSF1,
                        ),
                        (mma_corr_producer, p1_mma_consumer, o1_ready_consumer),
                    )
                    pv_whether_acc = True
                    v_handle.release()
                q0_handle.release()
                q1_handle.release()
                v_handle = load_kv_consumer.wait_and_advance()
                tOrVi = tOrV[None, None, None, v_handle.index]
                v_sf_stage = (None, None, None, None, v_handle.index)
                mma_corr_producer, p0_mma_consumer, o0_ready_consumer = self.mma_pv(
                    pv_tiled_mma,
                    pv_whether_acc,
                    (tOrP0, tOrVi, tOtO0),
                    (
                        copy_psf0,
                        tCsPSF0_s2t[p0_sf_stage],
                        tCtPSF0_s2t,
                        tCtPSF0,
                        copy_vsf0,
                        tCsVSF0_s2t[v_sf_stage],
                        tCtVSF0_s2t,
                        tCtVSF0,
                    ),
                    (mma_corr_producer, p0_mma_consumer, o0_ready_consumer),
                )
                mma_corr_producer, p1_mma_consumer, o1_ready_consumer = self.mma_pv(
                    pv_tiled_mma,
                    pv_whether_acc,
                    (tOrP1, tOrVi, tOtO1),
                    (
                        copy_psf1,
                        tCsPSF1_s2t[p1_sf_stage],
                        tCtPSF1_s2t,
                        tCtPSF1,
                        copy_vsf1,
                        tCsVSF1_s2t[v_sf_stage],
                        tCtVSF1_s2t,
                        tCtVSF1,
                    ),
                    (mma_corr_producer, p1_mma_consumer, o1_ready_consumer),
                )
                v_handle.release()
                # The MMA warp's share of the final row vectors.
                vec0_handle = s0_corr_producer.acquire_and_advance()
                vec0_handle.commit()
                vec1_handle = s1_corr_producer.acquire_and_advance()
                vec1_handle.commit()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        # ///////////////////////////////////////////////////////////////////////////////
        #  k_bias tiles, and the original K and V tiles for the exact keys
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.orig_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                gKB = cute.flat_divide(mKBias, (TILE,))[None, None, curr_block_coord[2]]
                tKBsKB, tKBgKB = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_kb,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sKBias, 0, 1),
                    cute.group_modes(gKB, 0, 1),
                )
                if cutlass.const_expr(self.exact_keys > 0):
                    gKO = cute.flat_divide(mKO, (TILE, pitch))[
                        None, None, None, 0, curr_block_coord[2]
                    ]
                    tKOsKO, tKOgKO = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_ko,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sKO, 0, 2),
                        cute.group_modes(gKO, 0, 2),
                    )
                    gVO = cute.flat_divide(mVO, (TILE, pitch))[
                        None, None, None, 0, curr_block_coord[2]
                    ]
                    tVOsVO, tVOgVO = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_vo,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sVO, 0, 2),
                        cute.group_modes(gVO, 0, 2),
                    )
                for i in cutlass.range(0, kv_tiles, 1, unroll=1):
                    kb_handle, load_kb_producer = self.kv_producer_acquire_and_advance(
                        load_kb_producer,
                        load_kb_empty_mbar_ptr,
                        load_kb_full_mbar_ptr,
                        self.tma_copy_kb_bytes,
                    )
                    cute.copy(
                        tma_atom_kb,
                        tKBgKB[None, i],
                        tKBsKB[None, kb_handle.index],
                        tma_bar_ptr=load_kb_full_mbar_ptr + kb_handle.index,
                    )
                    if cutlass.const_expr(self.exact_keys > 0):
                        orig_handle, load_orig_producer = self.kv_producer_acquire_and_advance(
                            load_orig_producer,
                            load_orig_empty_mbar_ptr,
                            load_orig_full_mbar_ptr,
                            self.tma_copy_orig_bytes,
                        )
                        cute.copy(
                            tma_atom_ko,
                            tKOgKO[None, i],
                            tKOsKO[None, 0],
                            tma_bar_ptr=load_orig_full_mbar_ptr,
                        )
                        cute.copy(
                            tma_atom_vo,
                            tVOgVO[None, i],
                            tVOsVO[None, 0],
                            tma_bar_ptr=load_orig_full_mbar_ptr,
                        )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Softmax, both warpgroups
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx < self.correction_warp_ids[0]:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tStS, tStS0, tStS1, tOtO0, tOtO1, tOrP0, tOrP1 = make_tmem_tensors(
                self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            self.softmax(
                softmax_stage,
                qk_thr_mma,
                (tStS, sPSF_words, mQMult, sKBias, mSfTable, sSfTable, sScratch),
                (mma_si_consumer, si_corr_producer, pi_mma_producer, load_kb_consumer),
                (si_inplace_producer, si_inplace_consumer),
                si_qk_sf_inplace_producer,
                (seqlen_q, kv_tiles),
                (tile_sched, work_tile),
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_correction)
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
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
            smem_args = (sQO, sKO, sVO, sVRScale)
            n_exact = self.exact_keys
            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                head_coord = curr_block_coord[2]
                row0 = curr_block_coord[0] * self.cta_tiler[0] + lane
                row1 = row0 + TILE
                valid0 = row0 < seqlen_q
                valid1 = row1 < seqlen_q
                row0 = _select_i32(valid0, row0, seqlen_q - 1)
                row1 = _select_i32(valid1, row1, seqlen_q - 1)
                q_shift0 = Float32(0.0)
                q_shift1 = Float32(0.0)
                if cutlass.const_expr(n_exact > 0):
                    q_shift0 = mQShift[row0, head_coord]
                    q_shift1 = mQShift[row1, head_coord]
                    self.stage_query_row(sQO, mQ[row0, None, head_coord], lane)
                    self.stage_query_row(sQO, mQ[row1, None, head_coord], TILE + lane)
                    sVRScale[lane] = mVRScale[lane, head_coord]
                    self.correction_barrier.arrive_and_wait()
                    orig_handle = load_orig_consumer.wait_and_advance()
                s0_corr_consumer, mma_corr_consumer, o0_ready_producer, den0 = self.correction_step(
                    0,
                    True,
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (tOtO0, tTMEM_LOAD_VECtS0, tTMEM_LOAD_VECcS),
                    smem_args,
                    (s0_corr_consumer, mma_corr_consumer, o0_ready_producer),
                    (lane, q_shift0, scale),
                    Float32(0.0),
                )
                s1_corr_consumer, mma_corr_consumer, o1_ready_producer, den1 = self.correction_step(
                    1,
                    True,
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (tOtO1, tTMEM_LOAD_VECtS1, tTMEM_LOAD_VECcS),
                    smem_args,
                    (s1_corr_consumer, mma_corr_consumer, o1_ready_producer),
                    (lane, q_shift1, scale),
                    Float32(0.0),
                )
                if cutlass.const_expr(n_exact > 0):
                    orig_handle.release()
                for i in cutlass.range(1, kv_tiles, 1, unroll=1):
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
                        (tOtO0, tTMEM_LOAD_VECtS0, tTMEM_LOAD_VECcS),
                        smem_args,
                        (s0_corr_consumer, mma_corr_consumer, o0_ready_producer),
                        (lane, q_shift0, scale),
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
                        (tOtO1, tTMEM_LOAD_VECtS1, tTMEM_LOAD_VECcS),
                        smem_args,
                        (s1_corr_consumer, mma_corr_consumer, o1_ready_producer),
                        (lane, q_shift1, scale),
                        den1,
                    )
                    if cutlass.const_expr(n_exact > 0):
                        orig_handle.release()
                gVScale = mVScale[None, head_coord]
                s0_corr_consumer, mma_corr_consumer = self.correction_epilog(
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (
                        tOtO0,
                        tTMEM_LOAD_VECtS0,
                        tTMEM_LOAD_VECcS,
                        mO[row0, None, head_coord],
                        gVScale,
                    ),
                    (s0_corr_consumer, mma_corr_consumer),
                    valid0,
                    den0,
                )
                s1_corr_consumer, mma_corr_consumer = self.correction_epilog(
                    pv_thr_mma,
                    tiled_tmem_load_vec,
                    (
                        tOtO1,
                        tTMEM_LOAD_VECtS1,
                        tTMEM_LOAD_VECcS,
                        mO[row1, None, head_coord],
                        gVScale,
                    ),
                    (s1_corr_consumer, mma_corr_consumer),
                    valid1,
                    den1,
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            tmem.relinquish_alloc_permit()
            self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
        return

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
    def mma_qk(
        self,
        tiled_mma: cute.TiledMma,
        tensor_args: Tuple,
        scale_args: Tuple,
        pipeline_args: Tuple,
        qk_sf_inplace_consumer: pipeline.PipelineConsumer,
    ):
        tSrQi, tSrK, tStSi = tensor_args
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
        si_handle = mma_si_producer.acquire_and_advance()
        veci_handle = si_corr_producer.acquire_and_advance()
        veci_handle.commit()
        qk_sf_inplace_consumer.wait_and_advance()
        cute.copy(copy_qsf, tCsQSF_stage, tCtQSF_s2t)
        cute.copy(copy_ksf, tCsKSF_stage, tCtKSF_s2t)
        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        cute.gemm(qk_tiled_mma, tStSi, [tSrQi, tCtQSF], [tSrK, tCtKSF], tStSi)
        si_handle.commit()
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
        exact = self.exact_keys > 0
        if cutlass.const_expr(exact):
            ready_handle = o_ready_consumer.wait_and_advance()
        cute.copy(copy_psf, tCsPSF_stage, tCtPSF_s2t)
        cute.copy(copy_vsf, tCsVSF_stage, tCtVSF_s2t)
        num_kphases = cute.size(tOrPi, mode=[2])
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            kphase_coord = (None, None, kphase_idx)
            pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, exact or whether_acc or kphase_idx != 0)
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
    def softmax_step(
        self,
        stage: int,
        iter_args: Tuple,
        stats_args: Tuple,
        pipeline_args: Tuple,
        value_args: Tuple,
        atom_args: Tuple,
        tensor_args: Tuple,
    ):
        """One 128-key tile of one softmax warpgroup: scores to packed P."""
        row_sum, row_max = stats_args
        kv_tile, is_last_iter = iter_args
        q_mult, lane, qk_sf_inplace_producer = value_args
        (
            si_peek_status,
            mma_si_consumer,
            si_corr_producer,
            pi_mma_producer,
            inplace_producer,
            inplace_consumer,
            load_kb_consumer,
        ) = pipeline_args
        (
            tiled_tmem_load,
            tiled_tmem_store,
            tiled_tmem_store_vec,
            s_shape,
            vec_shape,
            p_shape,
        ) = atom_args
        (
            tTMEM_LOADtS,
            tTMEM_STORE_VECtS,
            tTMEM_STOREtP,
            sKBias,
            sf_table,
            sPSF_words,
            sScratch,
        ) = tensor_args
        n = self.exact_keys
        neg_inf = -Float32.inf

        si_handle = mma_si_consumer.wait_and_advance(si_peek_status)
        rS = cute.make_rmem_tensor(s_shape, self.acc_dtype)
        cute.copy(tiled_tmem_load, tTMEM_LOADtS, rS)
        cute.arch.fence_view_async_tmem_load()
        # S is in registers: its columns may now take the other stage's scale factors and P.
        qk_sf_inplace_producer.commit()
        qk_sf_inplace_producer.advance()
        si_handle.release()
        inplace_producer.commit()
        inplace_producer.advance()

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
        if cutlass.const_expr(n == 1):
            # The largest score sits where its 16-key block maximum and its column maximum
            # (same position in every block) both equal the tile maximum.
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
            best_pos = Int32(0)
            for pos in cutlass.range_constexpr(SF_VEC - 1, -1, -1):
                best_pos = _select_i32(column_max[pos] == best, pos, best_pos)
            rVec_i32[2] = best_blk * SF_VEC + best_pos
            # Push that one score out of P: block indicator times position penalty.
            penalty = []
            for pos in cutlass.range_constexpr(SF_VEC):
                penalty.append(_select_f32(best_pos == pos, -REMOVED_SCORE, 0.0))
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
        # so far) and, through exp, the block scales.
        block_max = []
        for blk in cutlass.range_constexpr(TILE // SF_VEC):
            base = blk * SF_VEC
            max_a = rS[base]
            max_b = rS[base + 1]
            for j in cutlass.range_constexpr(2, SF_VEC, 2):
                max_a = cute.arch.fmax(max_a, rS[base + j])
                max_b = cute.arch.fmax(max_b, rS[base + j + 1])
            block_max.append(cute.arch.fmax(max_a, max_b))
        tile_max_a = cute.arch.fmax(
            cute.arch.fmax(block_max[0], block_max[1]), cute.arch.fmax(block_max[2], block_max[3])
        )
        tile_max_b = cute.arch.fmax(
            cute.arch.fmax(block_max[4], block_max[5]), cute.arch.fmax(block_max[6], block_max[7])
        )
        tile_max = cute.arch.fmax(tile_max_a, tile_max_b)
        if cutlass.const_expr(n == 1):
            # A tile whose only key was removed has no score left.
            tile_max = _select_f32(tile_max < -0.5 * REMOVED_SCORE, neg_inf, tile_max)
        # The row's reference stays ROW_REFERENCE_MARGIN above the largest score seen when it
        # last moved, and moves only when a score exceeds it: probabilities stay at or below
        # 1 and the accumulator is rescaled on few tiles.
        old_row_max = row_max
        row_max = _select_f32(tile_max > row_max, tile_max + Float32(ROW_REFERENCE_MARGIN), row_max)
        row_max = _select_f32(row_max == neg_inf, 0.0, row_max)
        rVec[0] = old_row_max
        rVec[1] = row_max
        vec_i_handle = si_corr_producer.acquire_and_advance()
        cute.copy(tiled_tmem_store_vec, rVec, tTMEM_STORE_VECtS)
        cute.arch.fence_view_async_tmem_store()
        vec_i_handle.commit()

        row_sum = row_sum * cute.math.exp2((old_row_max - row_max) * LOG2_E, fastmath=True)
        minus_max = (0.0 - row_max) * LOG2_E

        # NVFP4: per 16 keys an E4M3 scale 448 * max (stored times 2688) and E2M1 codes of
        # p * 2688 / scale, computed as exp2(log2 p + log2(2688 / scale)).
        rP = cute.make_rmem_tensor(p_shape, self.acc_dtype)
        rP_i32 = cute.recast_tensor(rP, dtype=Int32)
        num_blocks = TILE // SF_VEC
        words_per_block = SF_VEC // 8
        # One scale byte per block, block 0 lowest; `sf2_bytes` belongs to the second NVFP4
        # block of P (paired variant).
        sf_bytes = Int64(0)
        sf2_bytes = Int64(0)
        if cutlass.const_expr(self.pair):
            # The first block of P holds PAIR_FIRST_SHARE of p. Its scales are settled here;
            # the rest is a run-time loop over the 16-key blocks, with the scores in shared
            # memory, so that the instructions of a softmax step stay cached.
            scratch = cute.make_tensor(
                sScratch.iterator + (stage * TILE + lane) * SCRATCH_PITCH, cute.make_layout(TILE)
            )
            scratch_i32 = cute.make_tensor(
                cute.recast_ptr(scratch.iterator, dtype=Int32), cute.make_layout(TILE)
            )
            for base in cutlass.range_constexpr(SF_VEC, TILE, SF_VEC):
                cute.make_tensor(scratch.iterator + base, cute.make_layout(SF_VEC)).store(
                    cute.make_tensor(rS.iterator + base, cute.make_layout(SF_VEC)).load()
                )
            for blk in cutlass.range_constexpr(num_blocks):
                # The row maximum has p = 1 exactly, which puts its scale on an E4M3 rounding
                # tie; the difference is taken first so that p is exactly 1.
                p_max = cute.math.exp2((block_max[blk] - row_max) * LOG2_E, fastmath=True)
                sf_bytes = sf_bytes | (
                    Int64(_scale_byte(p_max * PAIR_FIRST_SHARE)) << Int64(8 * blk)
                )
            inverse_share = 1.0 / PAIR_FIRST_SHARE
            # exp2 of score * LOG2_E + shift is share * p * 2688 / scale: p in units of the
            # first block's code step.
            shift_base = minus_max + Float32(LOG2_PAIR_FIRST_SHARE)
            first_byte = Int32(sf_bytes) & 0xFF
            unit = sf_table[1, first_byte]
            shift = shift_base + sf_table[0, first_byte]
            first_vals = []
            for j in cutlass.range_constexpr(0, SF_VEC, 2):
                x0, x1 = cute.arch.fma_packed_f32x2(
                    (rS[j], rS[j + 1]), (LOG2_E, LOG2_E), (shift, shift)
                )
                first_vals.append(cute.math.exp2(x0, fastmath=True))
                first_vals.append(cute.math.exp2(x1, fastmath=True))
            vals = tuple(first_vals)
            # Each pass packs one block and, in the shadow of that, takes the exponentials
            # of the next one: exp2 is the slow instruction and the packing fits between.
            for blk in cutlass.range(num_blocks - 1, unroll=1):
                rNext = cute.make_rmem_tensor(SF_VEC, Float32)
                rNext.store(
                    cute.make_tensor(
                        scratch.iterator + (blk + 1) * SF_VEC, cute.make_layout(SF_VEC)
                    ).load()
                )
                next_byte = Int32(sf_bytes >> Int64(8 * (blk + 1))) & 0xFF
                rRow = cute.make_rmem_tensor(4, Float32)
                rRow.store(
                    cute.make_tensor(sf_table.iterator + 4 * next_byte, cute.make_layout(4)).load()
                )
                next_shift = shift_base + rRow[0]
                row_sum = row_sum + _sum(vals) * (unit * Float32(inverse_share))
                words, rest = _pair_first_block(vals, inverse_share)
                sf2_byte = _scale_byte(_max_magnitude(rest) * unit)
                # Negative: `rest` holds the negated values.
                to_codes = (Float32(0.0) - unit) * sf_table[2, sf2_byte]
                next_vals = []
                codes = []
                for j in cutlass.range_constexpr(0, SF_VEC, 2):
                    x0, x1 = cute.arch.fma_packed_f32x2(
                        (rNext[j], rNext[j + 1]), (LOG2_E, LOG2_E), (next_shift, next_shift)
                    )
                    next_vals.append(cute.math.exp2(x0, fastmath=True))
                    v0, v1 = cute.arch.mul_packed_f32x2(
                        (rest[j], rest[j + 1]), (to_codes, to_codes)
                    )
                    codes.append(v0)
                    codes.append(v1)
                    next_vals.append(cute.math.exp2(x1, fastmath=True))
                    if cutlass.const_expr(j % 8 == 6):
                        words.append(_e2m1_word(codes[j - 6 : j + 2]))
                rWords = cute.make_rmem_tensor(2 * words_per_block, Int32)
                for w in cutlass.range_constexpr(2 * words_per_block):
                    rWords[w] = words[w]
                # The block's code words take the place of its first scores.
                cute.make_tensor(
                    scratch_i32.iterator + blk * SF_VEC, cute.make_layout(2 * words_per_block)
                ).store(rWords.load())
                sf2_bytes = sf2_bytes | (Int64(sf2_byte) << Int64(8 * blk))
                vals = tuple(next_vals)
                unit = rRow[1]
            last = num_blocks - 1
            row_sum = row_sum + _sum(vals) * (unit * Float32(inverse_share))
            words, rest = _pair_first_block(vals, inverse_share)
            sf2_byte = _scale_byte(_max_magnitude(rest) * unit)
            to_codes = (Float32(0.0) - unit) * sf_table[2, sf2_byte]
            for w in cutlass.range_constexpr(words_per_block):
                codes = []
                for j in cutlass.range_constexpr(8 * w, 8 * w + 8, 2):
                    v0, v1 = cute.arch.mul_packed_f32x2(
                        (rest[j], rest[j + 1]), (to_codes, to_codes)
                    )
                    codes.append(v0)
                    codes.append(v1)
                words.append(_e2m1_word(codes))
            sf2_bytes = sf2_bytes | (Int64(sf2_byte) << Int64(8 * last))
            for w in cutlass.range_constexpr(words_per_block):
                rP_i32[words_per_block * last + w] = words[w]
                rP_i32[words_per_block * (num_blocks + last) + w] = words[words_per_block + w]
            for blk in cutlass.range_constexpr(last):
                rWords = cute.make_rmem_tensor(2 * words_per_block, Int32)
                rWords.store(
                    cute.make_tensor(
                        scratch_i32.iterator + blk * SF_VEC, cute.make_layout(2 * words_per_block)
                    ).load()
                )
                for w in cutlass.range_constexpr(words_per_block):
                    rP_i32[words_per_block * blk + w] = rWords[w]
                    rP_i32[words_per_block * (num_blocks + blk) + w] = rWords[words_per_block + w]
        else:
            for blk in cutlass.range_constexpr(num_blocks):
                base = blk * SF_VEC
                p_max = cute.math.exp2(block_max[blk] * LOG2_E + minus_max, fastmath=True)
                sf = cute.arch.fmin(cute.arch.fmax(p_max * 448.0, Float32(2.0**-9)), Float32(448.0))
                sf_byte = _e4m3_byte(sf)
                shift = minus_max + sf_table[0, sf_byte]
                sum_a = Float32(0.0)
                sum_b = Float32(0.0)
                for w in cutlass.range_constexpr(words_per_block):
                    vals = []
                    for j in cutlass.range_constexpr(0, 8, 2):
                        e = base + 8 * w + j
                        x0, x1 = cute.arch.fma_packed_f32x2(
                            (rS[e], rS[e + 1]), (LOG2_E, LOG2_E), (shift, shift)
                        )
                        v0 = cute.math.exp2(x0, fastmath=True)
                        v1 = cute.math.exp2(x1, fastmath=True)
                        sum_a, sum_b = cute.arch.add_packed_f32x2((sum_a, sum_b), (v0, v1))
                        vals.append(v0)
                        vals.append(v1)
                    rP_i32[words_per_block * blk + w] = _e2m1_word(vals)
                row_sum = row_sum + (sum_a + sum_b) * sf_table[1, sf_byte]
                sf_bytes = sf_bytes | (Int64(sf_byte) << Int64(8 * blk))

        inplace_consumer.wait_and_advance()
        pi_handle = pi_mma_producer.acquire_and_advance()
        cute.copy(tiled_tmem_store, rP, tTMEM_STOREtP)
        sPSF_words[lane // 32, lane % 32, 0, stage] = Int32(sf_bytes)
        sPSF_words[lane // 32, lane % 32, 1, stage] = Int32(sf_bytes >> Int64(32))
        if cutlass.const_expr(self.pair):
            sPSF_words[lane // 32, lane % 32, 2, stage] = Int32(sf2_bytes)
            sPSF_words[lane // 32, lane % 32, 3, stage] = Int32(sf2_bytes >> Int64(32))
        cute.arch.fence_view_async_tmem_store()
        cute.arch.fence_view_async_shared()
        pi_handle.commit()
        if not is_last_iter:
            si_peek_status = mma_si_consumer.try_wait()

        stats_args = (row_sum, row_max)
        pipeline_args = (
            si_peek_status,
            mma_si_consumer,
            si_corr_producer,
            pi_mma_producer,
            inplace_producer,
            inplace_consumer,
            load_kb_consumer,
        )
        return stats_args, pipeline_args

    @cute.jit
    def softmax(
        self,
        stage: Int32,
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
            sScratch,
        ) = tensor_args
        mma_si_consumer, si_corr_producer, pi_mma_producer, load_kb_consumer = pipeline_args
        inplace_producer, inplace_consumer = inplace_args
        seqlen_q, kv_tiles = value_args
        tile_sched, work_tile = sched_args

        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.softmax0_warp_ids))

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
        p_layout = cute.make_layout((TILE, self.tmem_p_code_cols))
        tmem_p_offset = self.tmem_p0_offset + stage * (self.tmem_p1_offset - self.tmem_p0_offset)
        tStS_P = cute.make_tensor(
            tStS.iterator + tmem_p_offset, cute.composition(tStS.layout, p_layout)
        )
        tScS_P = cute.make_tensor(tScS.iterator, cute.composition(tScS.layout, p_layout))

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStSi)
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStSi)
        tmem_store_vec_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.vec_cols)), self.acc_dtype
        )
        tiled_tmem_store_vec = tcgen05.make_tmem_copy(tmem_store_vec_atom, tStS_vec)
        thr_tmem_store_vec = tiled_tmem_store_vec.get_slice(thread_idx)
        tTMEM_STORE_VECtS = thr_tmem_store_vec.partition_D(tStS_vec)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.tmem_p_code_cols)),
            self.acc_dtype,
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)
        tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_P)
        tTMEM_STOREcP = thr_tmem_store.partition_S(tScS_P)
        lane = tTMEM_STORE_VECcS[0][0]

        # Each thread copies one row of the scale-factor table into its warpgroup's copy.
        sf_table = cute.make_tensor(
            sSfTable.iterator + stage * 4 * SF_TABLE_ROWS,
            cute.make_layout((4, SF_TABLE_ROWS), stride=(1, 4)),
        )
        cute.make_tensor(sf_table.iterator + 4 * lane, cute.make_layout(4)).store(
            _vector_view(mSfTable.iterator + 4 * lane, Float32, 4).load()
        )
        if stage == 0:
            self.softmax0_barrier.arrive_and_wait()
        else:
            self.softmax1_barrier.arrive_and_wait()
        # The first QK product of stage 0 waits for softmax1's signal that S1 was read;
        # nothing was produced yet, so softmax1 signals once up front. The same goes for the
        # signal each warpgroup waits for at the start of a work tile, which afterwards
        # comes from the end of the other warpgroup's previous work tile.
        if stage == 1:
            qk_sf_inplace_producer.commit()
            inplace_producer.commit()
        while work_tile.is_valid_tile:
            curr_block_coord = work_tile.tile_idx
            row = curr_block_coord[0] * self.cta_tiler[0] + stage * TILE + lane
            row = _select_i32(row < seqlen_q, row, seqlen_q - 1)
            q_mult = mQMult[row, curr_block_coord[2]] * Float32(1.0 / MMA_UNIT)
            value_args_ = (q_mult, lane, qk_sf_inplace_producer)
            atom_args = (
                tiled_tmem_load,
                tiled_tmem_store,
                tiled_tmem_store_vec,
                thr_tmem_load.partition_D(tScS).shape,
                tTMEM_STORE_VECcS.shape,
                tTMEM_STOREcP.shape,
            )
            tensor_args_ = (
                tTMEM_LOADtS,
                tTMEM_STORE_VECtS,
                tTMEM_STOREtP,
                sKBias,
                sf_table,
                sPSF_words,
                sScratch,
            )
            stats_args = (Float32(0.0), -Float32.inf)
            si_peek_status = mma_si_consumer.try_wait()
            # P1 of tile i goes into S0 columns and is consumed after the QK product of tile
            # i + 1 for stage 0, so softmax1 runs one signal behind softmax0. Softmax0 takes
            # the matching signal of softmax1 here, which keeps the two warpgroups on the
            # same instructions.
            inplace_consumer.wait_and_advance()
            pipeline_args_ = (
                si_peek_status,
                mma_si_consumer,
                si_corr_producer,
                pi_mma_producer,
                inplace_producer,
                inplace_consumer,
                load_kb_consumer,
            )
            for i in cutlass.range(0, kv_tiles, 1, unroll=1):
                stats_args, pipeline_args_ = self.softmax_step(
                    stage,
                    (i, i == kv_tiles - 1),
                    stats_args,
                    pipeline_args_,
                    value_args_,
                    atom_args,
                    tensor_args_,
                )
            (
                _,
                mma_si_consumer,
                si_corr_producer,
                pi_mma_producer,
                inplace_producer,
                inplace_consumer,
                load_kb_consumer,
            ) = pipeline_args_
            inplace_producer.commit()
            inplace_producer.advance()
            # Final row sum and maximum for the epilogue.
            rVec = cute.make_rmem_tensor(tTMEM_STORE_VECcS.shape, self.acc_dtype)
            for c in cutlass.range_constexpr(self.vec_cols):
                rVec[c] = Float32(0.0)
            rVec[0] = stats_args[0]
            rVec[1] = stats_args[1]
            vec_i_handle = si_corr_producer.acquire_and_advance()
            cute.copy(tiled_tmem_store_vec, rVec, tTMEM_STORE_VECtS)
            cute.arch.fence_view_async_tmem_store()
            vec_i_handle.commit()
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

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

        Returns the updated exact part of the denominator, the weights and the in-tile keys.
        """
        sQO, sKO, sVO, sVRScale = smem_args
        lane, q_shift, scale = value_args
        n = self.exact_keys
        d = self.head_dim
        rVec_i32 = cute.recast_tensor(rVec, dtype=Int32)
        new_max = rVec[1]
        weights = []
        keys = []
        chunk = 32
        for k in range(n):
            idx = rVec_i32[2 + k]
            valid = idx >= 0
            key = _select_i32(valid, idx, 0)
            dot = Float32(0.0)
            for c in range(0, d, chunk):
                qv = cute.make_tensor(
                    sQO.iterator + (stage * TILE + lane) * ORIG_PITCH + c, cute.make_layout(chunk)
                ).load()
                kv = cute.make_tensor(
                    sKO.iterator + key * ORIG_PITCH + c, cute.make_layout(chunk)
                ).load()
                prod = qv.to(Float32) * kv.to(Float32)
                dot = dot + prod.reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            exact = dot * scale - q_shift
            excess = cute.arch.fmin(exact - new_max, Float32(EXACT_LOGIT_CAP))
            weight = cute.math.exp2(excess * LOG2_E, fastmath=True)
            weight = _select_f32(valid, weight, 0.0)
            den_exact = den_exact + weight
            weights.append(weight)
            keys.append(key)
        return (den_exact, *weights, *keys)

    def exact_values(self, smem_args, key, col, width):
        """v[key, col : col + width] * v_rscale as FP32 registers."""
        sQO, sKO, sVO, sVRScale = smem_args
        d = self.head_dim
        vals = cute.make_tensor(
            sVO.iterator + key * ORIG_PITCH + col, cute.make_layout(width)
        ).load()
        rscale = cute.make_tensor(sVRScale.iterator + col, cute.make_layout(width)).load()
        out = cute.make_rmem_tensor(width, Float32)
        out.store(vals.to(Float32) * rscale)
        return out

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

        With exact keys the accumulator also receives their FP32 value rows (on the first
        tile it is seeded with them), then goes to the MMA warp for this tile's product.
        """
        tOtO, tTMEM_LOAD_VECtSi, tTMEM_LOAD_VECcS = tensor_args
        si_corr_consumer, mma_corr_consumer, o_ready_producer = pipeline_args
        n = self.exact_keys
        chunk = 16
        num_chunks = self.head_dim // chunk

        rVec = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, self.acc_dtype)
        vec_i_handle = si_corr_consumer.wait_and_advance()
        cute.copy(tiled_tmem_load_vec, tTMEM_LOAD_VECtSi, rVec)
        cute.arch.fence_view_async_tmem_load()
        vec_i_handle.release()

        tiled_tmem_load, tiled_tmem_store, tLoadO, tStoreO, o_shape = self.o_chunk_copies(
            thr_mma, tOtO, chunk
        )
        if cutlass.const_expr(n == 0):
            if cutlass.const_expr(not is_first):
                carry = cute.math.exp2((rVec[0] - rVec[1]) * LOG2_E, fastmath=True)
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
                oi_handle.release()
        else:
            carry = Float32(0.0)
            if cutlass.const_expr(not is_first):
                carry = cute.math.exp2((rVec[0] - rVec[1]) * LOG2_E, fastmath=True)
            state = self.exact_weights(stage, rVec, smem_args, value_args, den_exact * carry)
            den_exact = state[0]
            ready_handle = o_ready_producer.acquire_and_advance()
            if cutlass.const_expr(not is_first):
                oi_handle = mma_corr_consumer.wait_and_advance()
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
                    for j in cutlass.range_constexpr(0, chunk, 2):
                        rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                            (rO[j], rO[j + 1]), (carry, carry)
                        )
                for k in cutlass.range_constexpr(n):
                    weight = state[1 + k] * Float32(MMA_UNIT)
                    rV = self.exact_values(smem_args, state[1 + n + k], i * chunk, chunk)
                    for j in cutlass.range_constexpr(0, chunk, 2):
                        rO[j], rO[j + 1] = cute.arch.fma_packed_f32x2(
                            (rV[j], rV[j + 1]), (weight, weight), (rO[j], rO[j + 1])
                        )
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
    def correction_epilog(
        self,
        thr_mma: cute.ThrMma,
        tiled_tmem_load_vec: cute.TiledCopy,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        row_valid,
        den_exact: Float32,
    ):
        """Normalize one row, scale per channel and store it."""
        tOtO, tTMEM_LOAD_VECtSi, tTMEM_LOAD_VECcS, gO, gVScale = tensor_args
        si_corr_consumer, mma_corr_consumer = pipeline_args
        chunk = 16
        tiled_tmem_load, tiled_tmem_store, tLoadO, tStoreO, o_shape = self.o_chunk_copies(
            thr_mma, tOtO, chunk
        )

        vec_i_handle = si_corr_consumer.wait_and_advance()
        rVec = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, self.acc_dtype)
        cute.copy(tiled_tmem_load_vec, tTMEM_LOAD_VECtSi, rVec)
        cute.arch.fence_view_async_tmem_load()
        vec_i_handle.release()

        oi_handle = mma_corr_consumer.wait_and_advance()
        o_scale = Float32(1.0 / MMA_UNIT) / (rVec[0] + den_exact)
        for i in cutlass.range_constexpr(self.head_dim // chunk):
            rO = cute.make_rmem_tensor(o_shape, self.acc_dtype)
            cute.copy(
                tiled_tmem_load, cute.make_tensor(tLoadO.iterator + i * chunk, tLoadO.layout), rO
            )
            rVS = cute.make_rmem_tensor(chunk, Float32)
            rVS.store(_vector_view(gVScale.iterator + i * chunk, Float32, chunk).load())
            for j in cutlass.range_constexpr(0, chunk, 2):
                rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                    (rO[j], rO[j + 1]), (o_scale, o_scale)
                )
                rO[j], rO[j + 1] = cute.arch.mul_packed_f32x2(
                    (rO[j], rO[j + 1]), (rVS[j], rVS[j + 1])
                )
            rOut = cute.make_rmem_tensor(chunk, self.o_dtype)
            rOut.store(rO.load().to(self.o_dtype))
            if row_valid:
                _vector_view(gO.iterator + i * chunk, self.o_dtype, chunk).store(rOut.load())
        cute.arch.fence_view_async_tmem_load()
        oi_handle.release()
        return si_corr_consumer, mma_corr_consumer
