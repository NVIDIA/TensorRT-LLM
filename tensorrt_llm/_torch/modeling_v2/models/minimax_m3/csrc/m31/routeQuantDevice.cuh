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

// DEP_ROUTER_FOLD boundary: the device pieces of noaux_tc_fp4_quantize_stage_out that the
// post-attention add + RMSNorm runs on the rows it holds. Each piece reproduces the stock code it names bit for bit
// (the UT compares the staged bytes): the single-group noaux top-k with its routing weight (noAuxTcKernels.cu
// deepseek_v3_topk_block, non-group branch, and noAuxTcRoutingWeight) and the NVFP4 conversion of one 8-element
// vector with a 16-element block shared by an adjacent thread pair (quantization.cuh cvt_warp_fp16_to_fp4<bf16, 16,
// false> with the linear scale layout).
#pragma once

#include "tensorrt_llm/kernels/moeTopKFuncs.cuh"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace route_quant
{
namespace cg = cooperative_groups;

//! noAuxTcKernels.cu sigmoid_accurate.
__device__ __forceinline__ float sigmoidAccurate(float x)
{
    return 0.5f * tanhf(0.5f * x) + 0.5f;
}

//! noAuxTcKernels.cu scalingFactorAsShortFloat.
__device__ __forceinline__ bool scalingFactorAsShortFloat(double factor, float& factorFloat)
{
    uint64_t const bits = static_cast<uint64_t>(__double_as_longlong(factor));
    int const exponent = static_cast<int>((bits >> 52) & 0x7FFU) - 1023;
    uint64_t const mantissa = bits & ((uint64_t{1} << 52) - 1);
    factorFloat
        = __uint_as_float((static_cast<uint32_t>(exponent + 127) << 23) | static_cast<uint32_t>(mantissa >> 29));
    bool const shortMantissa = (mantissa & ((uint64_t{1} << 33) - 1)) == 0;
    bool const inRange = exponent >= -20 && (exponent < 20 || (exponent == 20 && mantissa == 0));
    return (bits >> 63) == 0 && shortMantissa && inRange;
}

//! noAuxTcKernels.cu noAuxTcRoutingWeightFp64 (static: every kernel file that includes this header keeps its own copy).
static __device__ __noinline__ float routingWeightFp64(float s, float S, double c)
{
    return static_cast<float>(s * c / (S + 1e-20));
}

//! noAuxTcKernels.cu noAuxTcRoutingWeight (the FP64 expression without FP64 instructions on the common path).
__device__ __forceinline__ float routingWeight(float s, float S, double c)
{
    float cFloat;
    if (scalingFactorAsShortFloat(c, cFloat) && S >= 0x1p-13f)
    {
        float const pHi = __fmul_rn(s, cFloat);
        if (pHi >= 0x1p-60f)
        {
            float const pLo = __fmaf_rn(s, cFloat, -pHi);
            float const q = __fdiv_rn(pHi, S);
            float const r = __fmaf_rn(-q, S, pHi);
            float const e = __fdiv_rn(__fadd_rn(r, pLo), S);
            float const y = __fadd_rn(q, e);
            uint32_t const bits = __float_as_uint(y);
            if ((bits & 0x7FFFFFU) != 0 && (bits & 0x7F800000U) != 0x7F800000U)
            {
                float const ulp = __uint_as_float(bits & 0x7F800000U) * 0x1p-23f;
                float const g = __fsub_rn(e, __fsub_rn(y, q));
                if (fabsf(g) < 0.5F * ulp - 0x1p-20f * ulp)
                {
                    return y;
                }
            }
        }
    }
    return routingWeightFp64(s, S, c);
}

//! deepseek_v3_topk_block's single-group selection for one row whose sigmoid scores and biased scores are in shared
//! memory (sig / biased, numExperts entries), run by warp 0 of the CTA: the top-k ids and their weights
//! s * c / (S + 1e-20) (Fp32Weight: noAuxTcRoutingWeight, else the float expression), lanes < topk storing
//! ids[lane] / weights[lane]. MaxNumExperts is the stock expert tier (128 or 256), MaxNumTopExperts 32 as the
//! route-quant launch instantiates it.
template <int MaxNumExperts, bool Fp32Weight, int MaxNumTopExperts = 32>
__device__ __forceinline__ void topkWarp0(cg::thread_block_tile<32> const& warp, float const* sig, float const* biased,
    int numExperts, int topk, double routedScalingFactor, int32_t* ids, float* weights)
{
    int32_t const laneIdx = threadIdx.x % 32;
    static constexpr float invalidScoreFloat = float{-INFINITY};
    constexpr int NumChunks = (MaxNumExperts + 32 - 1) / 32;
    float topScores[MaxNumTopExperts];
    int32_t topExperts[MaxNumTopExperts];
    float localScores[NumChunks];
    int32_t localIdx[NumChunks];
#pragma unroll
    for (int ii = 0; ii < NumChunks; ++ii)
    {
        auto expertIdx = ii * 32 + laneIdx;
        localIdx[ii] = expertIdx;
        localScores[ii] = expertIdx < numExperts ? biased[expertIdx] : invalidScoreFloat;
    }
    tensorrt_llm::kernels::reduce_topk::reduceTopK(
        warp, topScores, topExperts, localScores, localIdx, invalidScoreFloat, topk);
    int32_t expertIdx = laneIdx < topk ? topExperts[laneIdx] : MaxNumExperts - 1;
    float scoreNorm = laneIdx < topk ? sig[expertIdx] : 0.F;
    auto redNorm = cg::reduce(warp, scoreNorm, cg::plus<float>{});
    if constexpr (Fp32Weight)
    {
        if (laneIdx < topk)
        {
            weights[laneIdx] = routingWeight(scoreNorm, redNorm, routedScalingFactor);
            ids[laneIdx] = expertIdx;
        }
    }
    else
    {
        auto finalScore = static_cast<float>(scoreNorm * routedScalingFactor / (redNorm + 1e-20));
        if (laneIdx < topk)
        {
            weights[laneIdx] = finalScore;
            ids[laneIdx] = expertIdx;
        }
    }
}

//! NORM_TOPK_MERGE: the largest topk (<= kMergeTopK) of a warp's selection keys. Each lane holds a descending list of
//! kMergeTopK keys; a butterfly over the lanes merges each list with its partner's (the larger of a[i] and b[3 - i]
//! is a bitonic sequence holding the top four of both, sorted by two compare-exchange rounds), so after the five levels
//! every lane holds the warp's top four in descending order. The keys are reduceTopK's packed (value, 65535 - index)
//! words, distinct per expert, so the selection and its order are reduceTopK's whenever that loop never pops a lane's
//! filler (k <= the candidates a lane holds): five dependent shuffle steps instead of k x five.
constexpr int kMergeTopK = 4;
using SelectKey = tensorrt_llm::kernels::reduce_topk::TopKRedType<float>;

__device__ __forceinline__ void compareExchangeDesc(uint64_t& hi, uint64_t& lo)
{
    uint64_t const a = hi > lo ? hi : lo;
    lo = hi > lo ? lo : hi;
    hi = a;
}

//! a (descending) <- the top kMergeTopK of a and b (both descending), descending.
__device__ __forceinline__ void mergeTop4(uint64_t (&a)[kMergeTopK], uint64_t const (&b)[kMergeTopK])
{
    uint64_t c0 = a[0] > b[3] ? a[0] : b[3];
    uint64_t c1 = a[1] > b[2] ? a[1] : b[2];
    uint64_t c2 = a[2] > b[1] ? a[2] : b[1];
    uint64_t c3 = a[3] > b[0] ? a[3] : b[0];
    compareExchangeDesc(c0, c2);
    compareExchangeDesc(c1, c3);
    compareExchangeDesc(c0, c1);
    compareExchangeDesc(c2, c3);
    a[0] = c0;
    a[1] = c1;
    a[2] = c2;
    a[3] = c3;
}

//! Every lane of the warp <- the top kMergeTopK of the 32 lanes' lists.
__device__ __forceinline__ void warpMergeTop4(uint64_t (&a)[kMergeTopK])
{
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        uint64_t b[kMergeTopK];
#pragma unroll
        for (int i = 0; i < kMergeTopK; ++i)
            b[i] = __shfl_xor_sync(0xFFFFFFFFu, a[i], o);
        mergeTop4(a, b);
    }
}

//! The descending top kMergeTopK of N keys (N a multiple of 4): each group of four sorted by reduceTopK's Sort<4>
//! network, then merged.
template <int N>
__device__ __forceinline__ void localTop4(uint64_t const (&k)[N], uint64_t (&a)[kMergeTopK])
{
    static_assert(N % kMergeTopK == 0, "whole groups of four");
#pragma unroll
    for (int g = 0; g < N; g += kMergeTopK)
    {
        uint64_t t[kMergeTopK] = {k[g], k[g + 1], k[g + 2], k[g + 3]};
        compareExchangeDesc(t[0], t[2]);
        compareExchangeDesc(t[1], t[3]);
        compareExchangeDesc(t[0], t[1]);
        compareExchangeDesc(t[2], t[3]);
        compareExchangeDesc(t[1], t[2]);
        if (g == 0)
        {
#pragma unroll
            for (int i = 0; i < kMergeTopK; ++i)
                a[i] = t[i];
        }
        else
            mergeTop4(a, t);
    }
}

//! topkWarp0's ids and weights from the merged top list (every lane holds it, descending): the same weight
//! expression and the same warp sum, lane k < topk holding the k-th expert.
template <int MaxNumExperts, bool Fp32Weight>
__device__ __forceinline__ void topkWeightsFromList(cg::thread_block_tile<32> const& warp,
    uint64_t const (&top)[kMergeTopK], float const* sig, int topk, double routedScalingFactor, int32_t* ids,
    float* weights)
{
    int32_t const laneIdx = threadIdx.x % 32;
    uint64_t const mine = laneIdx == 0 ? top[0] : laneIdx == 1 ? top[1] : laneIdx == 2 ? top[2] : top[3];
    float value;
    int32_t index;
    SelectKey::unpack(value, index, mine);
    int32_t expertIdx = laneIdx < topk ? index : MaxNumExperts - 1;
    float scoreNorm = laneIdx < topk ? sig[expertIdx] : 0.F;
    auto redNorm = cg::reduce(warp, scoreNorm, cg::plus<float>{});
    if constexpr (Fp32Weight)
    {
        if (laneIdx < topk)
        {
            weights[laneIdx] = routingWeight(scoreNorm, redNorm, routedScalingFactor);
            ids[laneIdx] = expertIdx;
        }
    }
    else
    {
        auto finalScore = static_cast<float>(scoreNorm * routedScalingFactor / (redNorm + 1e-20));
        if (laneIdx < topk)
        {
            weights[laneIdx] = finalScore;
            ids[laneIdx] = expertIdx;
        }
    }
}

//! NORM_TOPK_MERGE form of topkWarp0 (topk <= kMergeTopK): the same candidates (expert ii * 32 + lane, -inf past
//! numExperts) and keys, the selection by warpMergeTop4, the weights by topkWarp0's code.
template <int MaxNumExperts, bool Fp32Weight>
__device__ __forceinline__ void topkWarp0Merge(cg::thread_block_tile<32> const& warp, float const* sig,
    float const* biased, int numExperts, int topk, double routedScalingFactor, int32_t* ids, float* weights)
{
    int32_t const laneIdx = threadIdx.x % 32;
    constexpr int NumChunks = (MaxNumExperts + 32 - 1) / 32;
    static_assert(NumChunks >= kMergeTopK, "the merge equals reduceTopK only when a lane never pops its filler");
    uint64_t keys[NumChunks];
#pragma unroll
    for (int ii = 0; ii < NumChunks; ++ii)
    {
        int const expertIdx = ii * 32 + laneIdx;
        keys[ii] = SelectKey::makeCmpVal(expertIdx < numExperts ? biased[expertIdx] : float{-INFINITY}, expertIdx);
    }
    uint64_t top[kMergeTopK];
    localTop4(keys, top);
    warpMergeTop4(top);
    topkWeightsFromList<MaxNumExperts, Fp32Weight>(warp, top, sig, topk, routedScalingFactor, ids, weights);
}

//! quantization.cuh cvt_warp_fp16_to_fp4<__nv_bfloat16, 16, false> of the 8 BF16 values packed in v, the 16-value
//! block shared with the adjacent lane (lane ^ 1, same code path); returns the 8 E2M1 codes and the E4M3 block scale
//! (sfByte, the same on both lanes of the pair).
__device__ __forceinline__ uint32_t cvtBf16x8ToFp4Sf(uint4 v, float sfScaleVal, uint8_t& sfByte)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __nv_bfloat162 const* e = reinterpret_cast<__nv_bfloat162 const*>(&v);
    __nv_bfloat162 localMax = __habs2(e[0]);
#pragma unroll
    for (int i = 1; i < 4; i++)
    {
        localMax = __hmax2(localMax, __habs2(e[i]));
    }
    uint32_t laneId = 0;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
    uint32_t const sfGroupMask = 0x3U << (laneId & ~1U);
    localMax = __hmax2(__shfl_xor_sync(sfGroupMask, localMax, 1), localMax);
    float vecMax = float(__hmax(localMax.x, localMax.y));
    float rcp6;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(rcp6) : "f"(6.0f));
    auto SFValue = sfScaleVal * (vecMax * rcp6);
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    uint8_t const fp8SFVal = tmp.__x;
    SFValue = static_cast<float>(tmp);
    float rcpScale, outputScale = 0.0f;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(rcpScale) : "f"(sfScaleVal));
    if (vecMax != 0)
    {
        float const prod = SFValue * rcpScale;
        asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(outputScale) : "f"(prod));
    }
    sfByte = fp8SFVal;
    float2 f[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        f[i] = __bfloat1622float2(e[i]);
        f[i].x *= outputScale;
        f[i].y *= outputScale;
    }
    uint32_t val;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(val)
        : "f"(f[0].x), "f"(f[0].y), "f"(f[1].x), "f"(f[1].y), "f"(f[2].x), "f"(f[2].y), "f"(f[3].x), "f"(f[3].y));
    return val;
#else
    sfByte = 0;
    return 0;
#endif
}

//! cvtBf16x8ToFp4Sf that writes the block scale to sfOut when it is not null (the even lane of the pair).
__device__ __forceinline__ uint32_t cvtBf16x8ToFp4(uint4 v, float sfScaleVal, uint8_t* sfOut)
{
    uint8_t sfByte;
    uint32_t const val = cvtBf16x8ToFp4Sf(v, sfScaleVal, sfByte);
    if (sfOut)
    {
        *sfOut = sfByte;
    }
    return val;
}

} // namespace route_quant
} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
