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
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/moe/cuteDsl/megaMoeStageRoutes.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoe.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoePtx.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe
{

namespace
{

constexpr int kThreads = 256;
constexpr int kHighThreads = 128;
constexpr int kHighExperts = 384;
constexpr int kHighHidden = 5120;
constexpr int kHighTopK = 6;
constexpr int kPhase1ScoreThreads = 192;
constexpr int kPhase1ScoreWarps = 6;
constexpr int kPhase1QuantGroups = 64;
constexpr int kPhase2QuantThreads = 224;
constexpr uint32_t kRqHasStaged = 1U << 0;
constexpr uint32_t kRqStagedI32 = 1U << 1;
constexpr uint32_t kRqRemap = 1U << 2;
constexpr uint32_t kRqReplicas = 1U << 3;
constexpr uint32_t kRqHasCount = 1U << 4;
constexpr uint32_t kRqCountMask = 1U << 5;
constexpr uint32_t kRqWeightsBf16 = 1U << 6;
constexpr uint32_t kRqHasLiveWord = 1U << 7;

struct alignas(32) U32x8
{
    uint32_t v[8];
};

#if defined(__CUDA_ARCH__)

__device__ __forceinline__ float2 ldgL2efF2(void const* ptr, uint64_t ef)
{
    float2 r{};
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
                 : "=f"(r.x), "=f"(r.y)
                 : "l"(ptr), "l"(ef));
    return r;
}

__device__ __forceinline__ U32x8 ldgV8(void const* ptr)
{
    U32x8 r{};
    asm volatile(
        "ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
    return r;
}

__device__ __forceinline__ int32_t warpReduxMaxS32(int32_t v)
{
    int32_t r = 0;
    asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__device__ __forceinline__ int32_t orderedF32(float v)
{
    uint32_t const bits = __float_as_uint(v);
    int32_t const mask = static_cast<int32_t>(bits) >> 31;
    return static_cast<int32_t>(bits ^ (static_cast<uint32_t>(mask) & 0x7FFFFFFFU));
}

__device__ __forceinline__ uint32_t f32x8ToE2m1x8(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7)
{
    uint32_t r = 0U;
    asm("{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(r)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return r;
}

__device__ __forceinline__ uint32_t bf16x2Absmax4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    uint32_t r = 0U;
    asm("{\n.reg .b32 a0, a1, a2, a3, m0, m1;\n"
        "and.b32 a0, %1, 0x7FFF7FFF;\n"
        "and.b32 a1, %2, 0x7FFF7FFF;\n"
        "and.b32 a2, %3, 0x7FFF7FFF;\n"
        "and.b32 a3, %4, 0x7FFF7FFF;\n"
        "max.bf16x2 m0, a0, a1;\n"
        "max.bf16x2 m1, a2, a3;\n"
        "max.bf16x2 %0, m0, m1;\n}"
        : "=r"(r)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3));
    return r;
}

__device__ __forceinline__ float bf16x2PairMaxF32(uint32_t a, uint32_t b)
{
    uint32_t m = 0U;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(a), "r"(b));
    float const f0 = __uint_as_float((m & 0xFFFFU) << 16);
    float const f1 = __uint_as_float(m & 0xFFFF0000U);
    return fmaxf(f0, f1);
}

__device__ __forceinline__ void unpackBf16x16(U32x8 const& u, float out[16])
{
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        out[2 * i] = __uint_as_float((u.v[i] & 0xFFFFU) << 16);
        out[2 * i + 1] = __uint_as_float(u.v[i] & 0xFFFF0000U);
    }
}

__device__ __forceinline__ float dsv4SoftplusSqrt(float logit)
{
    float const sp = (logit > 20.0F) ? logit : log1pf(expf(logit));
    return __fsqrt_rn(sp);
}

template <bool kWithMx = false>
__device__ __forceinline__ void dsv4QuantGroup16(nv_bfloat16 const* __restrict__ xRow, float scale, float rcpScale,
    uint32_t* __restrict__ xFp4Row, uint8_t* __restrict__ xSfRow, int group, int lane, uint8_t* mxRow = nullptr,
    uint8_t* mxScale = nullptr, int64_t row = 0)
{
    U32x8 const u = ldgV8(xRow + group * 16);
    uint32_t const a0 = bf16x2Absmax4(u.v[0], u.v[1], u.v[2], u.v[3]);
    uint32_t const a1 = bf16x2Absmax4(u.v[4], u.v[5], u.v[6], u.v[7]);
    float const amax = fmaxf(0.0F, bf16x2PairMaxF32(a0, a1));

    float el[16];
    unpackBf16x16(u, el);

    float const rcp6 = detail::rcpApproxFtz(6.0F);
    uint32_t const code = detail::f32ToE4m3Byte(__fmul_rn(scale, __fmul_rn(amax, rcp6)));
    float outScale = 0.0F;
    if (__float_as_uint(amax) != 0U)
    {
        outScale = detail::rcpApproxFtz(__fmul_rn(detail::e4m3ByteToF32(code), rcpScale));
    }

    uint32_t const w0 = f32x8ToE2m1x8(__fmul_rn(el[0], outScale), __fmul_rn(el[1], outScale),
        __fmul_rn(el[2], outScale), __fmul_rn(el[3], outScale), __fmul_rn(el[4], outScale), __fmul_rn(el[5], outScale),
        __fmul_rn(el[6], outScale), __fmul_rn(el[7], outScale));
    uint32_t const w1 = f32x8ToE2m1x8(__fmul_rn(el[8], outScale), __fmul_rn(el[9], outScale),
        __fmul_rn(el[10], outScale), __fmul_rn(el[11], outScale), __fmul_rn(el[12], outScale),
        __fmul_rn(el[13], outScale), __fmul_rn(el[14], outScale), __fmul_rn(el[15], outScale));
    detail::stGlobalV2B32(xFp4Row + 2 * group, w0, w1);

    unsigned const quadMask = 0xFU << (lane & ~3);
    uint32_t const c1 = __shfl_down_sync(quadMask, code, 1, 4);
    uint32_t const c2 = __shfl_down_sync(quadMask, code, 2, 4);
    uint32_t const c3 = __shfl_down_sync(quadMask, code, 3, 4);
    if ((lane & 3) == 0)
    {
        uint32_t const p4 = code | (c1 << 8) | (c2 << 16) | (c3 << 24);
        *reinterpret_cast<uint32_t*>(xSfRow + group) = p4;
    }

    if constexpr (kWithMx)
    {
        float const amax32 = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
        uint32_t const bits = __float_as_uint(__fmul_rn(amax32, 1.0F / 448.0F));
        uint32_t const exponent = min(254U, (bits >> 23) + ((bits & 0x7FFFFFU) != 0U));
        float const encode = __uint_as_float((254U - exponent) << 23);
        uint32_t words[4];
#pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            float const v0 = __fmul_rn(el[w * 4], encode);
            float const v1 = __fmul_rn(el[w * 4 + 1], encode);
            float const v2 = __fmul_rn(el[w * 4 + 2], encode);
            float const v3 = __fmul_rn(el[w * 4 + 3], encode);
            asm("{ .reg .b16 p0, p1; "
                "cvt.rn.satfinite.e4m3x2.f32 p0, %2, %1; "
                "cvt.rn.satfinite.e4m3x2.f32 p1, %4, %3; "
                "mov.b32 %0, {p0, p1}; }"
                : "=r"(words[w])
                : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
        }
        *reinterpret_cast<uint4*>(mxRow + group * 16) = make_uint4(words[0], words[1], words[2], words[3]);
        uint32_t const sf1 = __shfl_xor_sync(0xFFFFFFFFU, exponent, 2);
        uint32_t const pair = exponent | (sf1 << 8);
        uint32_t const sf2 = __shfl_xor_sync(0xFFFFFFFFU, pair, 4);
        if ((group & 7) == 0)
        {
            int64_t const atomOffset
                = (row / 128) * (kHighHidden / 128 * 512) + (group / 8) * 512 + (row % 32) * 16 + (row / 32 % 4) * 4;
            *reinterpret_cast<uint32_t*>(mxScale + atomOffset) = pair | (sf2 << 16);
        }
    }
}

struct RouteCandidate
{
    int32_t key;
    int32_t expert;
    float score;
};

__device__ __forceinline__ bool betterRoute(RouteCandidate lhs, RouteCandidate rhs)
{
    return lhs.key > rhs.key || (lhs.key == rhs.key && lhs.expert < rhs.expert);
}

// Three warps score 128 experts each and keep their six local winners. Warp 0 merges those lists
// with the same tie-break and score normalization order as the generic route kernel.
__device__ __forceinline__ int scoreHighRoute(
    float4 logits, float4 bias, int expert, RouteCandidate* winners, bool count)
{
    constexpr RouteCandidate kTaken{INT32_MIN, kHighExperts, 0.0F};
    float const l[] = {logits.x, logits.y, logits.z, logits.w};
    float const b[] = {bias.x, bias.y, bias.z, bias.w};
    RouteCandidate candidates[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float const score = dsv4SoftplusSqrt(l[i]);
        candidates[i] = {orderedF32(__fadd_rn(score, b[i])), expert + i, score};
    }
    auto sortPair = [&](int i, int j)
    {
        if (betterRoute(candidates[j], candidates[i]))
        {
            auto const tmp = candidates[i];
            candidates[i] = candidates[j];
            candidates[j] = tmp;
        }
    };
    sortPair(0, 1);
    sortPair(2, 3);
    sortPair(0, 2);
    sortPair(1, 3);
    sortPair(1, 2);
#pragma unroll
    for (int k = 0; k < kHighTopK; ++k)
    {
        int32_t const top = warpReduxMaxS32(candidates[0].key);
        int32_t const winningExpert
            = kHighExperts - warpReduxMaxS32(candidates[0].key == top ? kHighExperts - candidates[0].expert : 0);
        if (candidates[0].expert == winningExpert)
        {
            winners[k] = candidates[0];
            candidates[0] = candidates[1];
            candidates[1] = candidates[2];
            candidates[2] = candidates[3];
            candidates[3] = kTaken;
        }
    }
    return count && __any_sync(0xFFFFFFFFU, logits.x != 0 || logits.y != 0 || logits.z != 0 || logits.w != 0);
}

__device__ __forceinline__ RouteCandidate mergeHighRoutes(RouteCandidate const* winners, int lane)
{
    constexpr RouteCandidate kTaken{INT32_MIN, kHighExperts, 0.0F};
    RouteCandidate local = lane < 3 * kHighTopK ? winners[lane] : kTaken;
    RouteCandidate selected = kTaken;
#pragma unroll
    for (int k = 0; k < kHighTopK; ++k)
    {
        int32_t const top = warpReduxMaxS32(local.key);
        // Find the lowest expert among equal keys across the three warp-local lists.
        int32_t const expert = kHighExperts - warpReduxMaxS32(local.key == top ? kHighExperts - local.expert : 0);
        int32_t const source = warpReduxMaxS32(local.expert == expert ? lane : -1);
        float const score = __shfl_sync(0xFFFFFFFFU, local.score, source);
        if (lane == k)
        {
            selected = {top, expert, score};
        }
        if (lane == source)
        {
            local = kTaken;
        }
    }
    return selected;
}
#endif // defined(__CUDA_ARCH__)

//! M-way parallel Split-K Route+Quant kernel. All global reads and writes execute after pdlWait,
//! and pdlLaunchDependents fires after CTA synchronization.
//! kExpertsPerLane == 12 holds keys in registers for E = 384;
//! kExpertsPerLane == 0 handles any E in [32, 1024] divisible by 32 via shared memory.
template <int kSplits, int kExpertsPerLane, bool kUsePdl, bool kHighM = false, bool kWithMx = false>
__global__ void __launch_bounds__(kHighM ? kHighThreads : kThreads, kHighM ? 12 : 4) sm103LowMRouteQuantKernel(
    float const* __restrict__ parts, int64_t splitStride, int64_t rowStride, float const* __restrict__ bias,
    nv_bfloat16 const* __restrict__ x, float const* __restrict__ globalScale, int32_t* __restrict__ ids,
    void* __restrict__ weights, uint32_t* __restrict__ xFp4, uint8_t* __restrict__ xSf, void* __restrict__ stagedIds,
    int32_t const* __restrict__ slotOfExpert, int32_t* __restrict__ countHist, int32_t const* __restrict__ countFlag,
    int32_t const* __restrict__ countBound, int8_t const* __restrict__ countRows, int32_t countRowOffset,
    int64_t countRowsLen, int32_t const* __restrict__ liveRowWord, int32_t numRows, int32_t bucketRows,
    int32_t numExperts, int32_t topK, int32_t hiddenSize, float routedScalingFactor, uint32_t rqFlags,
    uint8_t* __restrict__ xMx, uint8_t* __restrict__ xMxScale)
{
#if defined(__CUDA_ARCH__)
    extern __shared__ uint8_t smemRaw[];
    int32_t* sKeys = reinterpret_cast<int32_t*>(smemRaw);
    float* sScores = reinterpret_cast<float*>(sKeys + numExperts);
    __shared__ int32_t sWarpNz[kHighM ? 3 : kPhase1ScoreWarps];
    __shared__ RouteCandidate sWinners[kHighM ? 3 * kHighTopK : 1];

    int64_t const row = static_cast<int64_t>(blockIdx.x);
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;

    int const numPairs = numExperts >> 1;
    int const numGroups = hiddenSize >> 4;

    if constexpr (kUsePdl)
    {
        detail::pdlWait();
    }

    if (row >= numRows)
    {
        if (blockIdx.y == 0 && (rqFlags & kRqHasStaged) != 0U)
        {
            int64_t const tailBase = numRows + (row - numRows) * 32LL;
            int const rOff = tid >> 3;
            for (int64_t tr = tailBase + rOff; tr < bucketRows && tr < tailBase + 32;
                 tr += (kHighM ? kHighThreads : kThreads) / 8)
            {
                for (int kOff = tid & 7; kOff < topK; kOff += 8)
                {
                    if ((rqFlags & kRqStagedI32) != 0U)
                    {
                        static_cast<int32_t*>(stagedIds)[tr * topK + kOff] = -1;
                    }
                    else
                    {
                        static_cast<int64_t*>(stagedIds)[tr * topK + kOff] = -1LL;
                    }
                    if ((rqFlags & kRqWeightsBf16) != 0U)
                    {
                        static_cast<nv_bfloat16*>(weights)[tr * topK + kOff] = __float2bfloat16_rn(0.0F);
                    }
                    else
                    {
                        static_cast<float*>(weights)[tr * topK + kOff] = 0.0F;
                    }
                }
            }
        }
        if constexpr (kUsePdl)
        {
            __syncthreads();
            if (warp == 0)
            {
                detail::pdlLaunchDependents();
            }
        }
        return;
    }

    float const scale = __ldg(globalScale);
    float const rcpScale = detail::rcpApproxFtz(scale);

    nv_bfloat16 const* xRow = x + row * hiddenSize;
    uint32_t* fp4Row = xFp4 + row * (hiddenSize >> 3);
    uint8_t* sfRow = xSf + row * numGroups;

    if constexpr (kHighM)
    {
        uint8_t* mxRow = nullptr;
        if constexpr (kWithMx)
        {
            mxRow = xMx + row * kHighHidden;
        }
        int const group = tid + static_cast<int>(blockIdx.y) * kHighThreads;
        dsv4QuantGroup16<kWithMx>(xRow, scale, rcpScale, fp4Row, sfRow, group, lane, mxRow, xMxScale, row);
        if (blockIdx.y != 0)
        {
            if (tid < 64)
            {
                dsv4QuantGroup16<kWithMx>(
                    xRow, scale, rcpScale, fp4Row, sfRow, group + kHighThreads, lane, mxRow, xMxScale, row);
            }
            if constexpr (kUsePdl)
            {
                __syncthreads();
                if (warp == 0)
                {
                    detail::pdlLaunchDependents();
                }
            }
            return;
        }
        if (tid < 96)
        {
            int const expert = tid * 4;
            float const* logit = parts + row * rowStride + expert;
            float4 lv = *reinterpret_cast<float4 const*>(logit);
#pragma unroll
            for (int s = 1; s < kSplits; ++s)
            {
                float4 const p = *reinterpret_cast<float4 const*>(logit + s * splitStride);
                lv = make_float4(
                    __fadd_rn(lv.x, p.x), __fadd_rn(lv.y, p.y), __fadd_rn(lv.z, p.z), __fadd_rn(lv.w, p.w));
            }
            float4 const bv = *reinterpret_cast<float4 const*>(bias + expert);
            int const nz = scoreHighRoute(lv, bv, expert, sWinners + warp * kHighTopK, (rqFlags & kRqHasCount) != 0U);
            if (lane == 0)
            {
                sWarpNz[warp] = nz;
            }
        }
    }
    // Phase 1 (low-M): warps 0..5 sum Split-K partials + softplus_sqrt + bias while warps 6..7 quantize groups 0..63.
    else if (tid < kPhase1ScoreThreads)
    {
        int nz = 0;
        uint64_t const ef = detail::evictFirstPolicy();
        if constexpr (kExpertsPerLane == 12)
        {
            float2 const bv = *reinterpret_cast<float2 const*>(bias + tid * 2);
            float const* baseP = parts + row * rowStride + tid * 2;
            float2 acc = ldgL2efF2(baseP, ef);
#pragma unroll
            for (int s = 1; s < kSplits; ++s)
            {
                float2 const v = ldgL2efF2(baseP + s * splitStride, ef);
                acc.x = __fadd_rn(acc.x, v.x);
                acc.y = __fadd_rn(acc.y, v.y);
            }
            if ((rqFlags & kRqHasCount) != 0U)
            {
                nz = (acc.x != 0.0F || acc.y != 0.0F) ? 1 : 0;
            }
            float const sc0 = dsv4SoftplusSqrt(acc.x);
            float const sc1 = dsv4SoftplusSqrt(acc.y);
            sScores[tid * 2] = sc0;
            sScores[tid * 2 + 1] = sc1;
            sKeys[tid * 2] = orderedF32(__fadd_rn(sc0, bv.x));
            sKeys[tid * 2 + 1] = orderedF32(__fadd_rn(sc1, bv.y));
        }
        else
        {
            for (int idx = tid; idx < numPairs; idx += kPhase1ScoreThreads)
            {
                float2 const bv = *reinterpret_cast<float2 const*>(bias + idx * 2);
                float const* baseP = parts + row * rowStride + idx * 2;
                float2 acc = ldgL2efF2(baseP, ef);
#pragma unroll
                for (int s = 1; s < kSplits; ++s)
                {
                    float2 const v = ldgL2efF2(baseP + s * splitStride, ef);
                    acc.x = __fadd_rn(acc.x, v.x);
                    acc.y = __fadd_rn(acc.y, v.y);
                }
                if ((rqFlags & kRqHasCount) != 0U && (acc.x != 0.0F || acc.y != 0.0F))
                {
                    nz = 1;
                }
                float const sc0 = dsv4SoftplusSqrt(acc.x);
                float const sc1 = dsv4SoftplusSqrt(acc.y);
                sScores[idx * 2] = sc0;
                sScores[idx * 2 + 1] = sc1;
                sKeys[idx * 2] = orderedF32(__fadd_rn(sc0, bv.x));
                sKeys[idx * 2 + 1] = orderedF32(__fadd_rn(sc1, bv.y));
            }
        }
        if ((rqFlags & kRqHasCount) != 0U)
        {
            int const wnz = __any_sync(0xFFFFFFFFU, nz != 0) ? 1 : 0;
            if (lane == 0)
            {
                sWarpNz[warp] = wnz;
            }
        }
    }
    else
    {
        int const g = tid - kPhase1ScoreThreads;
        if (g < numGroups)
        {
            dsv4QuantGroup16(xRow, scale, rcpScale, fp4Row, sfRow, g, lane);
        }
    }

    __syncthreads();

    // Phase 2: warp 0 selects top-K via redux.sync.max.s32 while warps 1..7 quantize remaining groups.
    if (warp == 0)
    {
        int32_t myPickExpert = 0;
        float myPickScore = 0.0F;
        if constexpr (kHighM)
        {
            auto const pick = mergeHighRoutes(sWinners, lane);
            myPickExpert = pick.expert;
            myPickScore = pick.score;
        }
        else if constexpr (kExpertsPerLane == 12)
        {
            int32_t keys[12];
#pragma unroll
            for (int v = 0; v < 12; ++v)
            {
                keys[v] = sKeys[lane + v * 32];
            }

            for (int k = 0; k < topK; ++k)
            {
                int32_t best = keys[0];
                int32_t bestE = lane;
#pragma unroll
                for (int v = 1; v < 12; ++v)
                {
                    if (keys[v] > best)
                    {
                        best = keys[v];
                        bestE = lane + v * 32;
                    }
                }
                int32_t const top = warpReduxMaxS32(best);
                int32_t const rem = (best == top) ? (numExperts - bestE) : 0;
                int32_t const chosenE = numExperts - warpReduxMaxS32(rem);
                if (lane == k)
                {
                    myPickExpert = chosenE;
                }
#pragma unroll
                for (int v = 0; v < 12; ++v)
                {
                    if (lane + v * 32 == chosenE)
                    {
                        keys[v] = static_cast<int32_t>(0x80000000U);
                    }
                }
            }
        }
        else
        {
            int const expertsPerLane = numExperts >> 5;
            for (int k = 0; k < topK; ++k)
            {
                int32_t best = sKeys[lane];
                int32_t bestE = lane;
                for (int v = 1; v < expertsPerLane; ++v)
                {
                    int32_t const cand = sKeys[lane + v * 32];
                    if (cand > best)
                    {
                        best = cand;
                        bestE = lane + v * 32;
                    }
                }
                int32_t const top = warpReduxMaxS32(best);
                int32_t const rem = (best == top) ? (numExperts - bestE) : 0;
                int32_t const chosenE = numExperts - warpReduxMaxS32(rem);
                if (lane == k)
                {
                    myPickExpert = chosenE;
                }
                if ((chosenE & 31) == lane)
                {
                    sKeys[chosenE] = static_cast<int32_t>(0x80000000U);
                }
            }
        }

        if constexpr (!kHighM)
        {
            myPickScore = (lane < topK) ? sScores[myPickExpert] : 0.0F;
        }
        float total = myPickScore;
        total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFU, total, 16));
        total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFU, total, 8));
        total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFU, total, 4));
        total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFU, total, 2));
        total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFU, total, 1));

        int32_t counted = 0;
        if ((rqFlags & kRqHasCount) != 0U)
        {
            counted = sWarpNz[0] | sWarpNz[1] | sWarpNz[2];
            if constexpr (!kHighM)
            {
                counted |= sWarpNz[3] | sWarpNz[4] | sWarpNz[5];
            }
            if (countFlag[0] == 0)
            {
                counted = 0;
            }
            int64_t const g = row + static_cast<int64_t>(countRowOffset);
            int32_t const bound = countBound[0];
            if (bound >= 0 && g >= static_cast<int64_t>(bound))
            {
                counted = 0;
            }
            if ((rqFlags & kRqCountMask) != 0U)
            {
                if (g < 0 || g >= countRowsLen || countRows[g] == 0)
                {
                    counted = 0;
                }
            }
        }

        bool const dropped
            = ((rqFlags & kRqHasLiveWord) != 0U) && (row >= kernels::megaMoeLiveRows(liveRowWord[0], numRows));

        if (lane < topK)
        {
            ids[row * topK + lane] = myPickExpert;
            if ((rqFlags & kRqHasCount) != 0U && counted != 0)
            {
                atomicAdd(countHist + myPickExpert, 1);
            }
            if ((rqFlags & kRqHasStaged) != 0U)
            {
                int32_t bidE = myPickExpert;
                if ((rqFlags & kRqReplicas) != 0U)
                {
                    int32_t const meta = __ldg(slotOfExpert + myPickExpert);
                    int32_t const copies = meta >> 16;
                    uint64_t const hashed = (static_cast<uint64_t>(row) * 0x9E3779B1ULL) & 0xFFFFFFFFULL;
                    int32_t const copy = static_cast<int32_t>((hashed >> 16) % static_cast<uint64_t>(copies));
                    bidE = __ldg(slotOfExpert + numExperts + (meta & 0xFFFF) + copy);
                }
                else if ((rqFlags & kRqRemap) != 0U)
                {
                    bidE = __ldg(slotOfExpert + myPickExpert);
                }
                if (dropped)
                {
                    bidE = -1;
                }
                if ((rqFlags & kRqStagedI32) != 0U)
                {
                    static_cast<int32_t*>(stagedIds)[row * topK + lane] = bidE;
                }
                else
                {
                    static_cast<int64_t*>(stagedIds)[row * topK + lane] = static_cast<int64_t>(bidE);
                }
            }
            float w = __fmul_rn(__fdiv_rn(myPickScore, __fadd_rn(total, 1e-20F)), routedScalingFactor);
            if (dropped)
            {
                w = 0.0F;
            }
            if ((rqFlags & kRqWeightsBf16) != 0U)
            {
                static_cast<nv_bfloat16*>(weights)[row * topK + lane] = __float2bfloat16_rn(w);
            }
            else
            {
                static_cast<float*>(weights)[row * topK + lane] = w;
            }
        }
    }
    else if constexpr (!kHighM)
    {
        for (int g = kPhase1QuantGroups + (tid - 32); g < numGroups; g += kPhase2QuantThreads)
        {
            dsv4QuantGroup16(xRow, scale, rcpScale, fp4Row, sfRow, g, lane);
        }
    }

    if constexpr (kUsePdl)
    {
        __syncthreads();
        if (warp == 0)
        {
            detail::pdlLaunchDependents();
        }
    }
#endif // defined(__CUDA_ARCH__)
}

template <int kSplits, int kExpertsPerLane, bool kUsePdl, bool kHighM = false, bool kWithMx = false>
void launchRouteQuantImpl(LowMRouteQuantParams const& params, uint32_t rqFlags, int32_t gridX, cudaStream_t stream)
{
    size_t const smemBytes = kHighM ? 0 : static_cast<size_t>(params.numExperts) * (sizeof(int32_t) + sizeof(float));
    common::launchWithPdl(kHighM ? "sm103HighMRouteQuantV4" : "sm103LowMRouteQuant", kUsePdl,
        sm103LowMRouteQuantKernel<kSplits, kExpertsPerLane, kUsePdl, kHighM, kWithMx>,
        dim3(static_cast<uint32_t>(gridX), kHighM ? 2U : 1U, 1U), dim3(kHighM ? kHighThreads : kThreads, 1U, 1U),
        smemBytes, stream, params.parts, params.splitStride, params.rowStride, params.bias,
        static_cast<nv_bfloat16 const*>(params.xBf16), params.globalScale, params.ids, params.weights, params.xFp4,
        params.xSf, params.stagedIds, params.slotOfExpert, params.countHist, params.countFlag, params.countBound,
        params.countRows, params.countRowOffset, params.countRowsLen, params.liveRowWord, params.numRows,
        params.bucketRows, params.numExperts, params.topK, params.hiddenSize, params.routedScalingFactor, rqFlags,
        params.xMx, params.xMxScale);
}

template <int kSplits>
void dispatchRouteQuantArch(LowMRouteQuantParams const& params, uint32_t rqFlags, int32_t gridX, cudaStream_t stream)
{
    bool const fast384 = (params.numExperts == 384);
    if (params.enablePdl)
    {
        if (fast384)
        {
            launchRouteQuantImpl<kSplits, 12, true>(params, rqFlags, gridX, stream);
        }
        else
        {
            launchRouteQuantImpl<kSplits, 0, true>(params, rqFlags, gridX, stream);
        }
    }
    else
    {
        if (fast384)
        {
            launchRouteQuantImpl<kSplits, 12, false>(params, rqFlags, gridX, stream);
        }
        else
        {
            launchRouteQuantImpl<kSplits, 0, false>(params, rqFlags, gridX, stream);
        }
    }
}

} // namespace

void runLowMRouteQuant(LowMRouteQuantParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "sm103_lowm_route_quant requires an SM103 GPU");
    TLLM_CHECK_WITH_INFO(
        params.splits == 1 || params.splits == 2 || params.splits == 4 || params.splits == 8 || params.splits == 10,
        "sm103_lowm_route_quant: unsupported splits=%d", params.splits);
    TLLM_CHECK_WITH_INFO(
        params.numExperts >= 32 && params.numExperts <= kMaxRouteQuantExperts && (params.numExperts % 32) == 0,
        "sm103_lowm_route_quant: numExperts (%d) must be a multiple of 32 in [32, %d]", params.numExperts,
        kMaxRouteQuantExperts);
    TLLM_CHECK_WITH_INFO(params.topK >= 1 && params.topK <= kMaxRouteQuantTopK && params.topK <= params.numExperts,
        "sm103_lowm_route_quant: topK (%d) out of supported range", params.topK);
    TLLM_CHECK_WITH_INFO(params.hiddenSize >= 64 && (params.hiddenSize % 64) == 0,
        "sm103_lowm_route_quant: hiddenSize (%d) must be a positive multiple of 64", params.hiddenSize);

    if (params.numRows <= 0 && (params.stagedIds == nullptr || params.bucketRows <= 0))
    {
        return;
    }

    uint32_t rqFlags = 0U;
    if (params.stagedIds != nullptr)
    {
        rqFlags |= kRqHasStaged;
        if (params.stagedI32)
        {
            rqFlags |= kRqStagedI32;
        }
    }
    if (params.slotOfExpert != nullptr)
    {
        rqFlags |= (params.replicas ? kRqReplicas : kRqRemap);
    }
    if (params.countHist != nullptr)
    {
        rqFlags |= kRqHasCount;
        if (params.countRows != nullptr)
        {
            rqFlags |= kRqCountMask;
        }
    }
    if (params.weightsBf16)
    {
        rqFlags |= kRqWeightsBf16;
    }
    if (params.liveRowWord != nullptr)
    {
        rqFlags |= kRqHasLiveWord;
    }

    int32_t const tailCtas = (params.bucketRows > params.numRows && (rqFlags & kRqHasStaged) != 0U)
        ? ((params.bucketRows - params.numRows + 31) / 32)
        : 0;
    int32_t const gridX = params.numRows + tailCtas;
    if (gridX <= 0)
    {
        return;
    }

    if (params.useHighM)
    {
        TLLM_CHECK_WITH_INFO(params.numExperts == kHighExperts && params.hiddenSize == kHighHidden
                && params.topK == kHighTopK && params.rowStride % 4 == 0 && params.splitStride % 4 == 0
                && reinterpret_cast<uintptr_t>(params.parts) % 16 == 0
                && reinterpret_cast<uintptr_t>(params.bias) % 16 == 0,
            "SM103 high-M RouteQuant requires aligned logits, E=384, H=5120 and topK=6");
        auto launch = [&](auto splits, auto pdl, auto mx)
        {
            launchRouteQuantImpl<decltype(splits)::value, 12, decltype(pdl)::value, true, decltype(mx)::value>(
                params, rqFlags, gridX, stream);
        };
        auto dispatch = [&](auto splits, auto pdl)
        {
            if (params.xMx != nullptr)
            {
                launch(splits, pdl, std::true_type{});
            }
            else
            {
                launch(splits, pdl, std::false_type{});
            }
        };
        auto dispatchSplits = [&](auto pdl)
        {
            switch (params.splits)
            {
            case 2: dispatch(std::integral_constant<int, 2>{}, pdl); break;
            case 1: dispatch(std::integral_constant<int, 1>{}, pdl); break;
            default: TLLM_THROW("SM103 high-M RouteQuant: unsupported splits=%d", params.splits);
            }
        };
        if (params.enablePdl)
        {
            dispatchSplits(std::true_type{});
        }
        else
        {
            dispatchSplits(std::false_type{});
        }
        return;
    }

    switch (params.splits)
    {
    case 8: dispatchRouteQuantArch<8>(params, rqFlags, gridX, stream); break;
    case 10: dispatchRouteQuantArch<10>(params, rqFlags, gridX, stream); break;
    case 4: dispatchRouteQuantArch<4>(params, rqFlags, gridX, stream); break;
    case 2: dispatchRouteQuantArch<2>(params, rqFlags, gridX, stream); break;
    case 1: dispatchRouteQuantArch<1>(params, rqFlags, gridX, stream); break;
    default: TLLM_THROW("sm103_lowm_route_quant: unsupported splits=%d", params.splits);
    }
}

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
