/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

// The SwiGLU-OAI pair function shared by the M3.1 SWIGLU_MXFP8 producers (swigluOaiMxfp8Sm103.cu, prefill;
// swigluOaiMxfp8DecodeSm107.cu, decode): one definition, so the two producers cannot drift apart.

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

// swigluOaiSm103.cu's swigluOaiBf16x2, instruction for instruction (the Triton silu_and_mul sequence at limit 7,
// alpha 1.702, beta 1): one packed bf16 pair of gate and up values -> its two bf16 results.
static __device__ __forceinline__ uint32_t swigluOaiBf16x2(uint32_t gate, uint32_t up)
{
    uint32_t r;
    asm("{\n\t.reg .b32 g, glim, gl, gh, ul, uh, one, lim, t0, t1, e0, e1, s0, s1, r0, r1;\n\t.reg .b16 hl, hh;\n\t"
        "mov.b32 glim, 0x40E040E0;\n\tmin.bf16x2 g, %1, glim;\n\t"
        "mov.b32 {hl, hh}, g;\n\tcvt.f32.bf16 gl, hl;\n\tcvt.f32.bf16 gh, hh;\n\t"
        "mov.b32 {hl, hh}, %2;\n\tcvt.f32.bf16 ul, hl;\n\tcvt.f32.bf16 uh, hh;\n\t"
        "mov.b32 lim, 0f40E00000;\n\tmin.xorsign.abs.f32 ul, ul, lim;\n\tmin.xorsign.abs.f32 uh, uh, lim;\n\t"
        "mov.b32 one, 0f3F800000;\n\tadd.rn.f32 ul, ul, one;\n\tadd.rn.f32 uh, uh, one;\n\t"
        "mul.rn.f32 t0, gl, 0fBFD9DB23;\n\tmul.rn.f32 t1, gh, 0fBFD9DB23;\n\t"
        "mul.rn.f32 t0, t0, 0f3FB8AA3B;\n\tmul.rn.f32 t1, t1, 0f3FB8AA3B;\n\t"
        "ex2.approx.f32 e0, t0;\n\tex2.approx.f32 e1, t1;\n\t"
        "add.rn.f32 e0, e0, one;\n\tadd.rn.f32 e1, e1, one;\n\t"
        "div.full.f32 s0, one, e0;\n\tdiv.full.f32 s1, one, e1;\n\t"
        "mul.rn.f32 r0, s0, gl;\n\tmul.rn.f32 r1, s1, gh;\n\t"
        "mul.rn.f32 r0, ul, r0;\n\tmul.rn.f32 r1, uh, r1;\n\t"
        "cvt.rn.bf16x2.f32 %0, r1, r0;\n\t}"
        : "=r"(r)
        : "r"(gate), "r"(up));
    return r;
}

// swigluOaiBf16x2 with its paired rn adds and multiplies issued as packed f32x2 operations (sm_100+): each lane of an
// f32x2 add / mul is the same IEEE round-to-nearest operation as the scalar one, and the clamps, conversions, ex2 and
// div.full stay scalar and in the same order, so every result bit equals swigluOaiBf16x2's. Fewer issued instructions
// for the instruction-bound prefill producer (SWIGLU_F32X2).
static __device__ __forceinline__ uint32_t swigluOaiBf16x2F32x2(uint32_t gate, uint32_t up)
{
    uint32_t r;
    asm("{\n\t.reg .b32 g, glim, gl, gh, ul, uh, lim, e0, e1, s0, s1;\n\t.reg .b16 hl, hh;\n\t"
        ".reg .b64 G, U, ONE2, C1, C2, T, E, S, R;\n\t"
        "mov.b32 glim, 0x40E040E0;\n\tmin.bf16x2 g, %1, glim;\n\t"
        "mov.b32 {hl, hh}, g;\n\tcvt.f32.bf16 gl, hl;\n\tcvt.f32.bf16 gh, hh;\n\t"
        "mov.b32 {hl, hh}, %2;\n\tcvt.f32.bf16 ul, hl;\n\tcvt.f32.bf16 uh, hh;\n\t"
        "mov.b32 lim, 0f40E00000;\n\tmin.xorsign.abs.f32 ul, ul, lim;\n\tmin.xorsign.abs.f32 uh, uh, lim;\n\t"
        "mov.b64 G, {gl, gh};\n\tmov.b64 U, {ul, uh};\n\t"
        "mov.b64 ONE2, {0f3F800000, 0f3F800000};\n\tmov.b64 C1, {0fBFD9DB23, 0fBFD9DB23};\n\t"
        "mov.b64 C2, {0f3FB8AA3B, 0f3FB8AA3B};\n\t"
        "add.rn.f32x2 U, U, ONE2;\n\t"
        "mul.rn.f32x2 T, G, C1;\n\tmul.rn.f32x2 T, T, C2;\n\t"
        "mov.b64 {e0, e1}, T;\n\tex2.approx.f32 e0, e0;\n\tex2.approx.f32 e1, e1;\n\t"
        "mov.b64 E, {e0, e1};\n\tadd.rn.f32x2 E, E, ONE2;\n\tmov.b64 {e0, e1}, E;\n\t"
        "div.full.f32 s0, 0f3F800000, e0;\n\tdiv.full.f32 s1, 0f3F800000, e1;\n\t"
        "mov.b64 S, {s0, s1};\n\tmul.rn.f32x2 R, S, G;\n\tmul.rn.f32x2 R, U, R;\n\t"
        "mov.b64 {s0, s1}, R;\n\tcvt.rn.bf16x2.f32 %0, s1, s0;\n\t}"
        : "=r"(r)
        : "r"(gate), "r"(up));
    return r;
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
