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
"""Block quantizers of the preparation passes: NVFP4 (16 values, UE4M3) and MXFP8 (32 values, UE8M0)."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Uint8, Uint32

from ...common.expmath import e4m3x4, f2u, pow2_ceil_448, rcp_or_zero, round_m3, u2f
from ...common.ptx import f32x8_to_e2m1x8
from ..ptx import e2m1x8_to_f32x8, e4m3x4_to_f32x4

_SIXTH = 0.16666667163372040


def _mul2_list(x, s):
    """Return [x_j * s], by packed FP32x2 multiplies."""
    out = []
    for j in range(0, len(x), 2):
        p = cute.arch.mul_packed_f32x2((x[j], x[j + 1]), (s, s))
        out += [p[0], p[1]]
    return out


def absmax(x):
    """Return max |x_j|, as a chain of maxima with the absolute values."""
    am = cute.math.absf(x[0])
    for j in range(1, len(x)):
        am = cute.arch.fmax(am, cute.math.absf(x[j]))
    return am


_absmax = absmax


def _nvfp4_codes(x, am):
    """Return the UE4M3 scale of a 16-value block whose max |x| is am (am / 6 rounded to three mantissa bits, round_m3)
    and the block's two words of E2M1 codes."""
    sc = round_m3(am * Float32(_SIXTH))
    inv = rcp_or_zero(sc)
    y = _mul2_list(x, inv)
    return sc, f32x8_to_e2m1x8(y[0:8]), f32x8_to_e2m1x8(y[8:16])


def quant16_dq_knownmax(x, am):
    """Quantize an NVFP4 block of 16 values whose max |x| is am: return the UE4M3 scale, two words of E2M1 codes and
    the quantization residual x - dequantized x (one FMA per value)."""
    sc, w0, w1 = _nvfp4_codes(x, am)
    vals = e2m1x8_to_f32x8(w0) + e2m1x8_to_f32x8(w1)
    nsc = -sc
    dq = []
    for j in range(0, 16, 2):
        p = cute.arch.fma_packed_f32x2((vals[j], vals[j + 1]), (nsc, nsc), (x[j], x[j + 1]))
        dq += [p[0], p[1]]
    return sc, w0, w1, dq


def quant16(x, am=None):
    """Quantize an NVFP4 block of 16 values (am: their max |x| where it is known): return the UE4M3 scale and two
    words of E2M1 codes."""
    return _nvfp4_codes(x, _absmax(x) if am is None else am)


def _mxfp8_codes(x: list, am: Float32) -> tuple[Uint8, Float32, list]:
    """Return (ue8m0_u8, scale_f32, 8 u32 words of 32 E4M3 bytes) for a 32-value block whose max |x| is am."""
    nz = am > Float32(0.0)
    sc_pos = pow2_ceil_448(am)
    exp_pos = (f2u(sc_pos) >> Uint32(23)) & Uint32(0xFF)
    # Cap UE8M0 exponent at 253 (2^126) so its reciprocal u2f((254 - exp) << 23) = 2^(127 - exp) stays a normal FP32.
    exp_clamped = Uint32(cutlass.select_(exp_pos > Uint32(253), Uint32(253), exp_pos))
    sc = Float32(cutlass.select_(nz, u2f(exp_clamped << Uint32(23)), Float32(0.0)))
    ue8m0 = Uint32(cutlass.select_(nz, exp_clamped, Uint32(0)))
    inv = Float32(
        cutlass.select_(nz, u2f((Uint32(254) - exp_clamped) << Uint32(23)), Float32(0.0))
    )
    y = _mul2_list(x, inv)
    words = [e4m3x4(y[4 * k], y[4 * k + 1], y[4 * k + 2], y[4 * k + 3]) for k in range(8)]
    return ue8m0.to(Uint8), sc, words


def quant32_mxf8_dq_knownmax(
    x: list, am0: Float32, am1: Float32
) -> tuple[Uint8, list, list]:
    """Quantize an MXFP8 block of 32 values with known half-block maxima: return (ue8m0_u8, 8 u32 E4M3 words, dq[32])."""
    am = cute.arch.fmax(am0, am1)
    ue8m0, sc, words = _mxfp8_codes(x, am)
    nsc = -sc
    dq = []
    for k in range(8):
        vals = e4m3x4_to_f32x4(words[k])
        for j in (0, 2):
            p = cute.arch.fma_packed_f32x2(
                (vals[j], vals[j + 1]), (nsc, nsc), (x[4 * k + j], x[4 * k + j + 1])
            )
            dq += [p[0], p[1]]
    return ue8m0, words, dq


def quant32_mxf8(x: list, am: Float32 | None = None) -> tuple[Uint8, list]:
    """Quantize an MXFP8 block of 32 values (am: max |x| if known): return (ue8m0_u8, 8 u32 E4M3 words)."""
    ue8m0, _, words = _mxfp8_codes(x, _absmax(x) if am is None else am)
    return ue8m0, words
