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
"""Arithmetic of the softmax, the epilogues and the preparations in CuTe DSL operations.

The exp2 landing on the f32 subnormal grid, packing, scale helpers, float bit casts, tree and warp reductions, and the
hashed start values of the eigensolvers. Inline-PTX arithmetic is in the PTX modules of common/ and of the families.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import (
    BFloat16,
    Float8E4M3FN,
    Float16,
    Float32,
    Int16,
    Int32,
    Int64,
    Uint16,
    Uint32,
)
from cutlass.cutlass_dsl import T, dsl_user_op

from .. import target
from ..constants import (
    E4M3_MAX,
    QK_SMOOTHING_EDGE_ROWS,
    QK_SMOOTHING_EPS,
    QK_SMOOTHING_MAX_FACTOR,
    QK_SMOOTHING_SAMPLE_ROWS,
    SUBNORMAL_ULPS,
)
from .dsl import (
    FPRoundingMode,
    SaturationMode,
    convert,
    convert_and_pack_integer,
    cvt_f32x2_to_f8x2,
)

RN = cute.math.RoundingMode.NEAREST_EVEN


def subnormal_anchor_bias(m, a, prescale_log2: int):
    """-m * a + (15 + prescale_log2) * 2^-139 on the f32 subnormal grid: the anchor score m lands on 2^prescale_log2."""
    bias = Float32((15 + prescale_log2) * SUBNORMAL_ULPS * 2.0**-149)
    return cute.math.fma(cute.math.neg(Float32(m)), Float32(a), bias, rounding=RN)


def subnormal_scale(a):
    """Return a * 2^-139 on the f32 subnormal grid (round to nearest): the multiplier of the exp2 landing."""
    return cute.math.mul(
        Float32(a),
        Float32(SUBNORMAL_ULPS * 2.0**-149),
        rounding=RN,
    )


def ex2_sub_f16x2(x0, x1, a, b):
    """Return an i32 word of two f16: 2^t of the f32 x0 in the low half and of x1 in the high half.

    * a = scale * 2^-139 and b = (bias + 15) * 2^-139 are f32 subnormals (a power-of-two scale, or one that keeps ~11
      significant bits there): x a + b (fma.rn.f32x2) lands on the subnormal grid with the bits round(1024 * (t + 15)),
      the f16 pattern of 2^t with a linear mantissa.
    * The saturating pack (cvt.pack.sat.u16.s32) of the two bit patterns, read as s32, is unsigned: t < -15, -inf -> +0.
    """
    z = cute.arch.fma_packed_f32x2((x0, x1), (a, a), (b, b))
    return convert_and_pack_integer(z[1].bitcast(Int32), z[0].bitcast(Int32), Uint16)


def f16x2x2_to_e4m3x4(a, b):
    """Return one word of four E4M3 bytes (RNE, satfinite) from two words of two f16 each; a fills the low half."""
    lo, hi = (
        convert(
            cutlass.Vector.from_elements((w,), Int32).bitcast(Float16),
            Float8E4M3FN,
            rnd=FPRoundingMode.RN,
            sat=SaturationMode.SATFINITE,
        )
        for w in (a, b)
    )
    return cutlass.Vector.from_elements((lo, hi), Int16).bitcast(Int32)[0]


def bf16x2(lo, hi):
    """Return one word of two BF16 (RNE) from two FP32; lo in the low half."""
    pair = cutlass.Vector.from_elements((hi, lo), Float32)
    return convert(pair, BFloat16, rnd=FPRoundingMode.RN).bitcast(Uint32)[0]


def bf16_f32(w, j):
    """Return BF16 half j (0: low, 1: high) of the word w as f32."""
    return u2f(w << Uint32(16)) if j == 0 else u2f(w & Uint32(0xFFFF0000))


def bf16_means(sums, fc):
    """Return the f32 sums divided by fc (RNE), rounded to BF16 and given as f32."""
    words = [
        bf16x2(
            cute.math.div(sums[2 * e], fc, rounding=RN),
            cute.math.div(sums[2 * e + 1], fc, rounding=RN),
        )
        for e in range(len(sums) // 2)
    ]
    return [bf16_f32(w, j) for w in words for j in range(2)]


def e4m3x4(a, b, c, d):
    """Return one word of four E4M3 bytes (RNE, satfinite) from four FP32; a in the low byte."""
    lo, hi = (
        cvt_f32x2_to_f8x2(y, x, Float8E4M3FN, rnd=FPRoundingMode.RN, sat=SaturationMode.SATFINITE)
        for x, y in ((a, b), (c, d))
    )
    return cutlass.Vector.from_elements((lo, hi), Int16).bitcast(Uint32)[0]


def rcp_or_zero(x):
    """Return the approximate reciprocal of the f32 x (rcp.approx.f32) when x > 0, else 0."""
    return Float32(cutlass.select_(x > Float32(0.0), cute.math.rcp(x, approx=True), Float32(0.0)))


def tree_sum(vals):
    """Return the pairwise tree sum of a list of FP32 values (a power of two of them); halves added as f32x2 pairs."""
    acc = list(vals)
    while len(acc) > 2:
        half = len(acc) // 2
        nxt = []
        for j in range(0, half, 2):
            pa = cute.arch.add_packed_f32x2(
                (acc[j], acc[j + 1]), (acc[half + j], acc[half + j + 1])
            )
            nxt += [pa[0], pa[1]]
        acc = nxt
    return acc[0] + acc[1]


@dsl_user_op
def f2u(x, *, loc=None, ip=None):
    """Return the bit pattern of the f32 x as a Uint32."""
    return Uint32(llvm.bitcast(T.i32(), Float32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def u2f(x, *, loc=None, ip=None):
    """Return the f32 with the bit pattern of the Uint32 x."""
    return Float32(llvm.bitcast(T.f32(), Uint32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


def pow2_ceil(x):
    """Return the power of two at or above max(x, 1e-30), for a finite f32 x >= 0: the exponent field of the maximum,
    raised by one when its mantissa is nonzero (adding the largest mantissa carries into the exponent exactly then)."""
    bits = f2u(cute.arch.fmax(x, Float32(1e-30)))
    return u2f((bits + Uint32(0x007FFFFF)) & Uint32(0x7F800000))


def pow2_ceil_448(m):
    """Return the power of two at or above max(m / 448, 1e-30), for a finite f32 m >= 0: the scale that brings values
    of magnitude up to m into the E4M3 range. The product with the f32 nearest to 1 / 448 gives the power of two of
    the quotient for every such m."""
    return pow2_ceil(cute.math.mul(m, Float32(1.0 / E4M3_MAX), rounding=RN))


def round_m3(x):
    """Return x (FP32, >= 0) rounded to 3 mantissa bits, nearest even, at any exponent."""
    b = f2u(x)
    b = b + Uint32(0x7FFFF) + ((b >> 20) & Uint32(1))
    return u2f(b & Uint32(0xFFF00000))


def scale_bf16x2(x, a):
    """Return the i32 word of the two BF16 halves of the i32 word x, each times the f32 a, rounded back to BF16: each
    half in the high 16 bits of an f32, one packed multiply of the pair, then the packing of bf16x2."""
    lo = u2f(Uint32(x) << Uint32(16))
    hi = u2f(Uint32(x) & Uint32(0xFFFF0000))
    return Int32(bf16x2(*cute.arch.mul_packed_f32x2((lo, hi), (a, a))))


def ht512_token(sample: Int32, valid_count: Int32) -> Int32:
    """Return the token in [0, max(valid_count - 1, 0)] for slot `sample` in [0, min(valid_count, 512)) of the
    deterministic head-interior-tail stratified draw over `valid_count` valid prefix tokens."""
    total = Int32(QK_SMOOTHING_SAMPLE_ROWS)
    edge = Int32(QK_SMOOTHING_EDGE_ROWS)
    mid_end = Int32(QK_SMOOTHING_SAMPLE_ROWS - QK_SMOOTHING_EDGE_ROWS)
    denom = Int64(QK_SMOOTHING_SAMPLE_ROWS - 2 * QK_SMOOTHING_EDGE_ROWS - 1)
    n = cutlass.max(valid_count, Int32(1))
    mid_span = Int64(cutlass.max(n - Int32(2 * QK_SMOOTHING_EDGE_ROWS + 1), Int32(0)))
    mid_idx = Int64(cutlass.max(sample - edge, Int32(0)))
    mid_tok = edge + Int32((mid_idx * mid_span) // denom)
    tail_tok = n - total + sample
    strat = Int32(
        cutlass.select_(
            sample < edge,
            sample,
            Int32(cutlass.select_(sample >= mid_end, tail_tok, mid_tok)),
        )
    )
    tok = Int32(cutlass.select_(n <= total, sample, strat))
    return cutlass.max(cutlass.min(tok, n - Int32(1)), Int32(0))


def safe_k_center(mu: Float32, hi: Float32, lo: Float32) -> Float32:
    """Return m_safe for channel mean `mu` and sampled bounds [`lo`, `hi`]. Moves `mu` toward zero, at most to the
    sampled midrange `(hi + lo) / 2`, and returns 0 when their signs differ."""
    zero = Float32(0.0)
    mid = Float32(0.5) * (hi + lo)
    mag = cute.arch.fmin(cute.math.abs(mu), cute.math.abs(mid))
    signed = Float32(cutlass.select_(mu >= zero, mag, -mag))
    ok = (mu * mid > zero) & (signed - signed == zero)
    return Float32(cutlass.select_(ok, signed, zero))


def smoothing_factors(
    s_q: Float32, s_k: Float32, live: Int32
) -> tuple[Uint16, Float32, Uint16, Float32]:
    """Return (d_bits, d_q, inv_bits, d_k) for one channel from its token-normalized peaks `s_q` and `s_k`
    (constants.py); d_q and d_k are the exact FP32 values of the rounded BF16 bits d_bits and inv_bits."""
    one = Float32(1.0)
    zero = Float32(0.0)
    eps = Float32(QK_SMOOTHING_EPS)
    max_f = Float32(QK_SMOOTHING_MAX_FACTOR)
    inv_max_f = Float32(1.0 / QK_SMOOTHING_MAX_FACTOR)
    active = (live != 0) & ((s_q > eps) | (s_k > eps))
    ratio = (s_k + eps) / (s_q + eps)
    d_raw = cute.arch.fmin(cute.arch.fmax(cute.math.sqrt(ratio, fastmath=True), inv_max_f), max_f)
    d = Float32(cutlass.select_(active & (d_raw - d_raw == zero), d_raw, one))
    d_bits = d.to(BFloat16).bitcast(Uint16)
    d_q = u2f(d_bits.to(Uint32) << Uint32(16))
    inv_bits = (one / d_q).to(BFloat16).bitcast(Uint16)
    d_k = u2f(inv_bits.to(Uint32) << Uint32(16))
    return d_bits, d_q, inv_bits, d_k


def halfwarp_sum(x: Float32) -> Float32:
    """Return the sum of the f32 x over a 16-lane half-warp, by four butterfly shuffles."""
    for o in (8, 4, 2, 1):
        x = x + cute.arch.shuffle_sync_bfly(x, offset=Int32(o))
    return x


def _inv_row_smr(rsum: Float32) -> Float32:
    """Return `1 / ((rsum_row / 128)^2 + QK_SMOOTHING_EPS)` across a 16-lane half-warp, using `rcp.approx` below the
    subnormal reciprocal threshold and exact division near `FLT_MAX`."""
    rmean = halfwarp_sum(rsum) * Float32(1.0 / 128.0)
    denom = rmean * rmean + Float32(QK_SMOOTHING_EPS)
    return Float32(
        cutlass.select_(
            rmean < Float32(1.0e18),
            cute.arch.rcp_approx(denom),
            Float32(1.0) / denom,
        )
    )


@cute.jit
def smooth_pass1_row(qw, kw, q_ok, k_ok, s_q, k_sum, k_hi, k_lo) -> None:
    """Accumulate one sampled Q/K row chunk (8 channels per lane across a 16-lane half-warp): update token-normalized
    Q peaks `s_q` and uncentered K `(k_sum, k_hi, k_lo)`."""
    zero = Float32(0.0)
    qa = cute.make_rmem_tensor((8,), Float32)
    rsum = zero
    for e in cutlass.range_constexpr(4):
        q0 = u2f(qw[e] << Uint32(16))
        q1 = u2f(qw[e] & Uint32(0xFFFF0000))
        a0 = cute.math.abs(Float32(cutlass.select_(q_ok & (q0 - q0 == zero), q0, zero)))
        a1 = cute.math.abs(Float32(cutlass.select_(q_ok & (q1 - q1 == zero), q1, zero)))
        qa[2 * e] = a0
        qa[2 * e + 1] = a1
        rsum = rsum + cute.math.sqrt(a0, fastmath=True) + cute.math.sqrt(a1, fastmath=True)
        k0 = u2f(kw[e] << Uint32(16))
        k1 = u2f(kw[e] & Uint32(0xFFFF0000))
        ok0 = k_ok & (k0 - k0 == zero)
        ok1 = k_ok & (k1 - k1 == zero)
        c0 = Float32(cutlass.select_(ok0, k0, zero))
        c1 = Float32(cutlass.select_(ok1, k1, zero))
        k_sum[2 * e] = k_sum[2 * e] + c0
        k_sum[2 * e + 1] = k_sum[2 * e + 1] + c1
        k_hi[2 * e] = Float32(cutlass.select_(ok0, cute.arch.fmax(k_hi[2 * e], c0), k_hi[2 * e]))
        k_hi[2 * e + 1] = Float32(
            cutlass.select_(ok1, cute.arch.fmax(k_hi[2 * e + 1], c1), k_hi[2 * e + 1])
        )
        k_lo[2 * e] = Float32(cutlass.select_(ok0, cute.arch.fmin(k_lo[2 * e], c0), k_lo[2 * e]))
        k_lo[2 * e + 1] = Float32(
            cutlass.select_(ok1, cute.arch.fmin(k_lo[2 * e + 1], c1), k_lo[2 * e + 1])
        )
    inv_rho = _inv_row_smr(rsum)
    for e in cutlass.range_constexpr(8):
        s_q[e] = Float32(cutlass.select_(q_ok, cute.arch.fmax(s_q[e], qa[e] * inv_rho), s_q[e]))


@cute.jit
def smooth_pass2_row(kw, k_ok, m_loc, s_k) -> None:
    """Accumulate one sampled K row chunk centered by `m_loc` into token-normalized K peaks `s_k`."""
    zero = Float32(0.0)
    ka = cute.make_rmem_tensor((8,), Float32)
    rsum = zero
    for e in cutlass.range_constexpr(4):
        k0 = u2f(kw[e] << Uint32(16))
        k1 = u2f(kw[e] & Uint32(0xFFFF0000))
        ok0 = k_ok & (k0 - k0 == zero)
        ok1 = k_ok & (k1 - k1 == zero)
        a0 = Float32(cutlass.select_(ok0, cute.math.abs(k0 - m_loc[2 * e]), zero))
        a1 = Float32(cutlass.select_(ok1, cute.math.abs(k1 - m_loc[2 * e + 1]), zero))
        ka[2 * e] = a0
        ka[2 * e + 1] = a1
        rsum = rsum + cute.math.sqrt(a0, fastmath=True) + cute.math.sqrt(a1, fastmath=True)
    inv_rho = _inv_row_smr(rsum)
    for e in cutlass.range_constexpr(8):
        s_k[e] = Float32(cutlass.select_(k_ok, cute.arch.fmax(s_k[e], ka[e] * inv_rho), s_k[e]))


def centered_k_gram_scale(
    gk_diag: Float32, s: Float32, m: Float32, nk: Float32, d_k: Float32, has_k
) -> tuple[Float32, Float32]:
    """Return `(k_var, k_gram)` for centered K Gram diagonal `gk_diag - 2*s*m + nk*m^2`, zeroing `k_gram` when `has_k`
    is false or centered variance collapses to FP32 cancellation noise."""
    k_var = gk_diag - (s + s) * m + nk * m * m
    k_gram = Float32(
        cutlass.select_(has_k & (k_var > gk_diag * Float32(1.0e-6)), d_k, Float32(0.0))
    )
    return k_var, k_gram


def quad_sum(*xs):
    """Return the sums of the f32 values xs over the four lanes of the quad, by two butterfly shuffles each.

    Return one value for one input, else a tuple.
    """
    for o in (1, 2):
        xs = tuple(x + cute.arch.shuffle_sync_bfly(x, offset=o) for x in xs)
    return xs[0] if len(xs) == 1 else xs


def quad_max(*xs):
    """Return the maxima of the f32 values xs over the four lanes of the quad, by two butterfly shuffles each.

    Return one value for one input, else a tuple.
    """
    for o in (1, 2):
        xs = tuple(cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=o)) for x in xs)
    return xs[0] if len(xs) == 1 else xs


def warp_sum(x):
    """Return the sum of the f32 x over the lanes of the warp, by five butterfly shuffles."""
    for o in (16, 8, 4, 2, 1):
        x = x + cute.arch.shuffle_sync_bfly(x, offset=Int32(o))
    return x


def warp_max(x):
    """Return the maximum of the f32 x over the lanes of the warp: one warp reduction where the target has it on f32,
    five butterfly shuffles otherwise."""
    if target.has_redux_f32():
        return cute.arch.warp_redux_sync(x, "fmax")
    for o in (16, 8, 4, 2, 1):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=Int32(o)))
    return x


def hash01(i, key):
    """Return a value in [-0.5, 0.5) from the integers i and key by integer avalanche mixing: the deterministic dense
    start vectors of the eigensolvers."""
    h = Uint32(i + 1) ^ (Uint32(key) * Uint32(0x9E3779B9))
    h = (h ^ (h >> Uint32(16))) * Uint32(0x7FEB352D)
    h = (h ^ (h >> Uint32(15))) * Uint32(0x846CA68B)
    h = h ^ (h >> Uint32(16))
    return Float32(h >> Uint32(8)) * Float32(1.0 / 16777216.0) - Float32(0.5)
