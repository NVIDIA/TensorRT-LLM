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

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoe.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoePtx.cuh"

#include <cstdint>
#include <cuda_bf16.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe
{

namespace
{

constexpr int kThreads = 256;
constexpr int kHidden = kFastSharedFc1Hidden; // 5120 = 8 warps * 10 chunks * 64

#if defined(__CUDA_ARCH__)

__device__ __forceinline__ uint4 ldGlobalCsV4(void const* ptr)
{
    uint4 v{};
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ldGlobalCaV4(void const* ptr)
{
    uint4 v{};
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mmaM16n8k16Bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fp8x4ToBf16x4S2(uint32_t x, uint32_t s2, uint32_t& o0, uint32_t& o1)
{
    asm("{\n\t"
        ".reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
        "mul.rn.bf16x2 %0, %0, %3;\n\t"
        "mul.rn.bf16x2 %1, %1, %3;\n\t"
        "}"
        : "=r"(o0), "=r"(o1)
        : "r"(x), "r"(s2));
}

__device__ __forceinline__ uint32_t u8ToS2(uint32_t b)
{
    uint32_t const s = (b & 0xFFU) << 23;
    return s | (s >> 16);
}

__device__ __forceinline__ uint16_t toBf16Rn(float v)
{
    uint16_t b = 0U;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(v));
    return b;
}

__device__ __forceinline__ uint32_t swigluBf16x2Limit(uint32_t gate, uint32_t up, float limF32)
{
    uint32_t const limB = __float_as_uint(limF32);
    uint32_t const limBf16x2 = (limB >> 16) | (limB & 0xFFFF0000U);
    uint32_t out = 0U;
    asm("{\n\t"
        ".reg .b16 g0, g1, u0, u1;\n\t"
        ".reg .b32 gm;\n\t"
        ".reg .f32 a0, a1, b0, b1, t0, t1, s0, s1, one;\n\t"
        "min.bf16x2 gm, %1, %4;\n\t"
        "mov.b32 {g0, g1}, gm;\n\t"
        "mov.b32 {u0, u1}, %2;\n\t"
        "cvt.f32.bf16 a0, g0;\n\t"
        "cvt.f32.bf16 a1, g1;\n\t"
        "cvt.f32.bf16 b0, u0;\n\t"
        "cvt.f32.bf16 b1, u1;\n\t"
        "min.xorsign.abs.f32 b0, b0, %3;\n\t"
        "min.xorsign.abs.f32 b1, b1, %3;\n\t"
        "mul.f32 t0, a0, 0fBFB8AA3B;\n\t"
        "mul.f32 t1, a1, 0fBFB8AA3B;\n\t"
        "ex2.approx.f32 t0, t0;\n\t"
        "ex2.approx.f32 t1, t1;\n\t"
        "add.f32 t0, t0, 0f3F800000;\n\t"
        "add.f32 t1, t1, 0f3F800000;\n\t"
        "mov.f32 one, 0f3F800000;\n\t"
        "div.full.f32 s0, one, t0;\n\t"
        "div.full.f32 s1, one, t1;\n\t"
        "mul.f32 s0, a0, s0;\n\t"
        "mul.f32 s1, a1, s1;\n\t"
        "add.f32 b0, b0, 0f00000000;\n\t"
        "add.f32 b1, b1, 0f00000000;\n\t"
        "mul.f32 s0, b0, s0;\n\t"
        "mul.f32 s1, b1, s1;\n\t"
        "cvt.rn.bf16x2.f32 %0, s1, s0;\n\t"
        "}"
        : "=r"(out)
        : "r"(gate), "r"(up), "f"(limF32), "r"(limBf16x2));
    return out;
}

#endif // defined(__CUDA_ARCH__)

//! Swap-AB shared-expert FC1 + clamped SwiGLU kernel (1 CTA per 8 output columns, 2 CTAs/SM, 0 spills).
//! Packs 8 gate rows and 8 up rows into a single m16n8k16 MMA tile, halving CTA count and MMAs.
template <bool kUsePdl, bool kReleaseAfterWait>
__global__ void __launch_bounds__(kThreads, 2) fastSharedFc1SwapAbKernel(int32_t numTokens, int32_t halfN,
    __nv_bfloat16 const* __restrict__ xIn, uint8_t const* __restrict__ w13, uint8_t const* __restrict__ s13,
    float swigluLimit, __nv_bfloat16* __restrict__ out)
{
#if defined(__CUDA_ARCH__)
    uint4 wgReg[10];
    uint4 wuReg[10];
    uint32_t spack[5];
    {
        int const tid0 = threadIdx.x;
        int const lane0 = tid0 & 31;
        int const gRow = blockIdx.x * 8 + (lane0 >> 2);
        int const uRow = halfN + gRow;
        int const kBase = (tid0 >> 5) * 640 + 16 * (lane0 & 3);
#pragma unroll
        for (int p = 0; p < 5; ++p)
        {
            int const c0 = 2 * p;
            int const c1 = 2 * p + 1;
            int const k0 = kBase + c0 * 64;
            int const k1 = kBase + c1 * 64;
            wgReg[c0] = ldGlobalCsV4(w13 + static_cast<int64_t>(gRow) * kHidden + k0);
            wuReg[c0] = ldGlobalCsV4(w13 + static_cast<int64_t>(uRow) * kHidden + k0);
            wgReg[c1] = ldGlobalCsV4(w13 + static_cast<int64_t>(gRow) * kHidden + k1);
            wuReg[c1] = ldGlobalCsV4(w13 + static_cast<int64_t>(uRow) * kHidden + k1);
            uint32_t const b0 = s13[static_cast<int64_t>(gRow) * (kHidden / 32) + (k0 >> 5)];
            uint32_t const b1 = s13[static_cast<int64_t>(uRow) * (kHidden / 32) + (k0 >> 5)];
            uint32_t const b2 = s13[static_cast<int64_t>(gRow) * (kHidden / 32) + (k1 >> 5)];
            uint32_t const b3 = s13[static_cast<int64_t>(uRow) * (kHidden / 32) + (k1 >> 5)];
            spack[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }

    if constexpr (kUsePdl)
    {
        if constexpr (kReleaseAfterWait)
        {
            detail::pdlWait();
            detail::pdlLaunchDependents();
        }
        else
        {
            detail::pdlLaunchDependents();
            detail::pdlWait();
        }
    }

    int const cid = blockIdx.x;
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const r = lane >> 2;
    int const q = lane & 3;
    int const kWarp0 = warp * 640;

    float d0 = 0.0F;
    float d1 = 0.0F;
    float d2 = 0.0F;
    float d3 = 0.0F;
#pragma unroll
    for (int c = 0; c < 10; ++c)
    {
        int const k0 = kWarp0 + c * 64 + 16 * q;
        uint4 alo0 = {0U, 0U, 0U, 0U};
        uint4 alo1 = {0U, 0U, 0U, 0U};
        if (r < numTokens)
        {
            alo0 = ldGlobalCaV4(xIn + static_cast<int64_t>(r) * kHidden + k0);
            alo1 = ldGlobalCaV4(xIn + static_cast<int64_t>(r) * kHidden + k0 + 8);
        }
        uint32_t const pk = spack[c >> 1] >> ((c & 1) * 16);
        uint32_t const sg = u8ToS2(pk);
        uint32_t const su = u8ToS2(pk >> 8);
        uint32_t const* wgp = reinterpret_cast<uint32_t const*>(&wgReg[c]);
        uint32_t const* wup = reinterpret_cast<uint32_t const*>(&wuReg[c]);
        uint32_t const* a0p = reinterpret_cast<uint32_t const*>(&alo0);
        uint32_t const* a1p = reinterpret_cast<uint32_t const*>(&alo1);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            uint32_t fa0 = 0U;
            uint32_t fa1 = 0U;
            uint32_t fa2 = 0U;
            uint32_t fa3 = 0U;
            fp8x4ToBf16x4S2(wgp[j], sg, fa0, fa2);
            fp8x4ToBf16x4S2(wup[j], su, fa1, fa3);
            uint32_t const fb0 = (j < 2) ? a0p[2 * j] : a1p[2 * j - 4];
            uint32_t const fb1 = (j < 2) ? a0p[2 * j + 1] : a1p[2 * j - 3];
            mmaM16n8k16Bf16(d0, d1, d2, d3, fa0, fa1, fa2, fa3, fb0, fb1);
        }
    }

    __shared__ float sRed[8 * 8 * 16];
    float* wr = sRed + warp * 128;
    wr[(2 * q) * 16 + r] = d0;
    wr[(2 * q + 1) * 16 + r] = d1;
    wr[(2 * q) * 16 + r + 8] = d2;
    wr[(2 * q + 1) * 16 + r + 8] = d3;
    __syncthreads();

    if (tid < numTokens * 8)
    {
        int const row = tid >> 3;
        int const col = tid & 7;
        float g = 0.0F;
        float u = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w)
        {
            g += sRed[w * 128 + row * 16 + col];
            u += sRed[w * 128 + row * 16 + col + 8];
        }
        uint32_t const sw = swigluBf16x2Limit(toBf16Rn(g), toBf16Rn(u), swigluLimit);
        reinterpret_cast<uint16_t*>(out)[static_cast<int64_t>(row) * halfN + cid * 8 + col]
            = static_cast<uint16_t>(sw & 0xFFFFU);
    }
#endif // defined(__CUDA_ARCH__)
}

template <bool kUsePdl, bool kReleaseAfterWait>
void launchFastSharedFc1Impl(FastSharedFc1Params const& params, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<uint32_t>(params.halfN / 8), 1U, 1U);
    cfg.blockDim = dim3(kThreads, 1U, 1U);
    cfg.dynamicSmemBytes = 0U;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1]{};
    if constexpr (kUsePdl)
    {
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fastSharedFc1SwapAbKernel<kUsePdl, kReleaseAfterWait>, params.numTokens,
        params.halfN, static_cast<__nv_bfloat16 const*>(params.xBf16), params.w13, params.s13, params.swigluLimit,
        static_cast<__nv_bfloat16*>(params.outBf16)));
}

} // namespace

void runFastSharedFc1(FastSharedFc1Params const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "sm103_fast_shared_fc1_swiglu requires an SM103 GPU");
    TLLM_CHECK_WITH_INFO(params.numTokens >= 1 && params.numTokens <= kFastSharedFc1MaxTokens,
        "sm103_fast_shared_fc1_swiglu: numTokens (%d) must be in [1, %d]", params.numTokens, kFastSharedFc1MaxTokens);
    TLLM_CHECK_WITH_INFO(params.halfN > 0 && (params.halfN % 8) == 0,
        "sm103_fast_shared_fc1_swiglu: halfN (%d) must be a positive multiple of 8", params.halfN);

    if (!params.enablePdl)
    {
        launchFastSharedFc1Impl<false, true>(params, stream);
    }
    else if (params.releaseAfterWait)
    {
        launchFastSharedFc1Impl<true, true>(params, stream);
    }
    else
    {
        launchFastSharedFc1Impl<true, false>(params, stream);
    }
}

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
