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
#include "tensorrt_llm/kernels/mhcKernels/sm103Common.cuh"
#include "tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.h"

#include <cstdint>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103
{

namespace
{

using namespace detail;

#if !defined(PLACEHOLDER_KERNELS)

// ============================================================================
// 1. Champion m0: 80-Thread/Row Q-Norm (N=1280) + 128x4 Swizzled NVFP4
//    RPB=2 (160T/CTA), 1 thread = 1 exact 16-elem NVFP4 block, 0 tail, 0 spill.
//    Reads global scale from device pointer for CUDA-Graph capture safety.
// ============================================================================

template <bool kStoreNorm, bool kUsePdl>
__global__ void __launch_bounds__(160, 4)
    qnormNvfp480tM0Kernel(__nv_bfloat16 const* __restrict__ x, __nv_bfloat16 const* __restrict__ w,
        __nv_bfloat16* __restrict__ normOut, uint8_t* __restrict__ q4, uint8_t* __restrict__ s4,
        float const* __restrict__ scaleFactorPtr, int64_t M, int64_t paddedM, int64_t xStride, float eps)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kRpb = 2;
    __shared__ float sSum[kRpb][5];
    int const tid = threadIdx.x;
    int const rLoc = tid / 80;
    int const blk = tid - rLoc * 80; // 0..79
    int64_t const row = static_cast<int64_t>(blockIdx.x) * kRpb + rLoc;

    // Preload 16 BF16 weights before PDL wait (256-bit coalesced).
    U32x8 const wu = ldgV8Nc(w + blk * 16);

    if constexpr (kUsePdl)
    {
        pdlWait();
    }

    bool const validRow = (row < M);
    bool const padRow = (!validRow) && (row < paddedM);
    int64_t const sf4Base = (row / 128) * (80LL * 128LL) + (row % 32) * 16LL + ((row % 128) / 32) * 4LL;

    U32x8 xu{};
    if (validRow)
    {
        xu = ldgV8(x + row * xStride + blk * 16);
    }

    float fx[16];
    float sq = 0.0f;
    if (validRow)
    {
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            float const a = bf16x2Lo(xu.w[i]);
            float const b = bf16x2Hi(xu.w[i]);
            fx[2 * i] = a;
            fx[2 * i + 1] = b;
            sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
        }
    }

    // 16-lane half-warp butterfly reduction (every 16-block group stays within one half-warp).
    sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 1));
    sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 2));
    sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 4));
    sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 8));
    if ((blk & 15) == 0)
    {
        sSum[rLoc][blk >> 4] = sq;
    }
    __syncthreads();

    uint32_t const validMask = __ballot_sync(0xFFFFFFFFu, validRow);
    if (validRow)
    {
        float const total = sSum[rLoc][0] + sSum[rLoc][1] + sSum[rLoc][2] + sSum[rLoc][3] + sSum[rLoc][4];
        float const inv = rsqrtApproxFtz(__fadd_rn(__fdiv_rn(total, 1280.0f), eps));
        float const globalScale = (scaleFactorPtr != nullptr) ? __ldg(scaleFactorPtr) : 1.0f;
        float const rcp6 = rcpApproxFtz(6.0f);
        float const rcpGs = rcpApproxFtz(globalScale);

        U32x8 normVec;
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            float const g0 = bf16x2Lo(wu.w[i]);
            float const g1 = bf16x2Hi(wu.w[i]);
            uint32_t const packed
                = packBf16x2(__fmul_rn(__fmul_rn(fx[2 * i], inv), g0), __fmul_rn(__fmul_rn(fx[2 * i + 1], inv), g1));
            normVec.w[i] = packed;
            fx[2 * i] = bf16x2Lo(packed);
            fx[2 * i + 1] = bf16x2Hi(packed);
        }

        if constexpr (kStoreNorm)
        {
            stgV8(normOut + row * 1280LL + blk * 16, normVec);
        }

        uint32_t sf = 0u;
        uint32_t q0 = 0u;
        uint32_t q1 = 0u;
        nvfp4Quant16Exact(fx, globalScale, rcp6, rcpGs, sf, q0, q1);
        stgV2(q4 + row * 640LL + blk * 8, q0, q1);

        uint32_t const s1 = __shfl_down_sync(validMask, sf, 1);
        uint32_t const s2 = __shfl_down_sync(validMask, sf, 2);
        uint32_t const s3 = __shfl_down_sync(validMask, sf, 3);
        if ((blk & 3) == 0)
        {
            *reinterpret_cast<uint32_t*>(s4 + sf4Base + (blk >> 2) * 512LL) = sf | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
    else if (padRow && blk < 20)
    {
        *reinterpret_cast<uint32_t*>(s4 + sf4Base + blk * 512LL) = 0u;
    }
    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
#else
    static_cast<void>(x);
    static_cast<void>(w);
    static_cast<void>(normOut);
    static_cast<void>(q4);
    static_cast<void>(s4);
    static_cast<void>(scaleFactorPtr);
    static_cast<void>(M);
    static_cast<void>(paddedM);
    static_cast<void>(xStride);
    static_cast<void>(eps);
#endif
}

// ============================================================================
// 2. SM103 256-bit BF16 -> 128x4 Swizzled NVFP4 Row Quantization
// ============================================================================

template <bool kUsePdl>
__global__ void __launch_bounds__(512, 2)
    nvfp4QuantizeRowsV256Kernel(__nv_bfloat16 const* __restrict__ x, uint8_t* __restrict__ q, uint8_t* __restrict__ s,
        float const* __restrict__ scaleFactorPtr, int64_t M, int64_t paddedM, int64_t N, int64_t xStride)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int64_t const row = static_cast<int64_t>(blockIdx.x);
    if (row >= paddedM)
    {
        return;
    }

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int64_t const nBlocks = N >> 4;
    int64_t const nGroups4 = nBlocks >> 2;
    int64_t const sfRowBase = (row / 128) * (nBlocks * 128LL) + (row % 32) * 16LL + ((row % 128) / 32) * 4LL;

    if constexpr (kUsePdl)
    {
        pdlWait();
    }

    if (row >= M)
    {
        for (int64_t g = tid; g < nGroups4; g += blockDim.x)
        {
            *reinterpret_cast<uint32_t*>(s + sfRowBase + g * 512LL) = 0u;
        }
        if constexpr (kUsePdl)
        {
            pdlLaunch();
        }
        return;
    }

    float const globalScale = (scaleFactorPtr != nullptr) ? __ldg(scaleFactorPtr) : 1.0f;
    float const rcp6 = rcpApproxFtz(6.0f);
    float const rcpGs = rcpApproxFtz(globalScale);
    __nv_bfloat16 const* xRow = x + row * xStride;
    uint8_t* qRow = q + row * (N >> 1);

    for (int64_t blk = tid; blk < nBlocks; blk += blockDim.x)
    {
        U32x8 const u = ldgV8(xRow + blk * 16);
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            v[2 * i] = bf16x2Lo(u.w[i]);
            v[2 * i + 1] = bf16x2Hi(u.w[i]);
        }
        uint32_t sf = 0u;
        uint32_t q0 = 0u;
        uint32_t q1 = 0u;
        nvfp4Quant16Exact(v, globalScale, rcp6, rcpGs, sf, q0, q1);
        stgV2(qRow + blk * 8, q0, q1);

        uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, sf, 1);
        uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, sf, 2);
        uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, sf, 3);
        if ((lane & 3) == 0)
        {
            *reinterpret_cast<uint32_t*>(s + sfRowBase + (blk >> 2) * 512LL) = sf | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }

    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
#else
    static_cast<void>(x);
    static_cast<void>(q);
    static_cast<void>(s);
    static_cast<void>(scaleFactorPtr);
    static_cast<void>(M);
    static_cast<void>(paddedM);
    static_cast<void>(N);
    static_cast<void>(xStride);
#endif
}

// ============================================================================
// 3. SM103 256-bit BF16 -> 128x4 Swizzled MXFP8 Row Quantization
// ============================================================================

template <bool kUsePdl>
__global__ void __launch_bounds__(256, 4) mxfp8QuantizeSwizzledV256Kernel(__nv_bfloat16 const* __restrict__ x,
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, int64_t M, int64_t paddedM, int64_t N, int64_t xStride)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int64_t const row = static_cast<int64_t>(blockIdx.x);
    if (row >= paddedM)
    {
        return;
    }

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int64_t const nBlocks16 = N >> 4;
    int64_t const nBlocks32 = N >> 5;
    int64_t const nGroups4 = nBlocks32 >> 2;
    int64_t const sfRowBase = (row / 128) * (nBlocks32 * 128LL) + (row % 32) * 16LL + ((row % 128) / 32) * 4LL;

    if constexpr (kUsePdl)
    {
        pdlWait();
    }

    if (row >= M)
    {
        for (int64_t g = tid; g < nGroups4; g += blockDim.x)
        {
            *reinterpret_cast<uint32_t*>(s + sfRowBase + g * 512LL) = 0u;
        }
        if constexpr (kUsePdl)
        {
            pdlLaunch();
        }
        return;
    }

    __nv_bfloat16 const* xRow = x + row * xStride;
    uint8_t* qRow = q + row * N;

    for (int64_t b16 = tid; b16 < nBlocks16; b16 += blockDim.x)
    {
        U32x8 const u = ldgV8(xRow + b16 * 16);
        float v[16];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            float const a = bf16x2Lo(u.w[i]);
            float const b = bf16x2Hi(u.w[i]);
            v[2 * i] = a;
            v[2 * i + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint32_t sfU32 = 0u;
        float const recip = mxfp8ScaleInv(amax, sfU32);
        uint32_t const f0 = packE4m3x4Scaled(v[0], v[1], v[2], v[3], recip);
        uint32_t const f1 = packE4m3x4Scaled(v[4], v[5], v[6], v[7], recip);
        uint32_t const f2 = packE4m3x4Scaled(v[8], v[9], v[10], v[11], recip);
        uint32_t const f3 = packE4m3x4Scaled(v[12], v[13], v[14], v[15], recip);
        stgV4(qRow + b16 * 16, f0, f1, f2, f3);

        uint32_t const eb = sfU32 & 0xFFu;
        uint32_t const e1 = __shfl_down_sync(0xFFFFFFFFu, eb, 2);
        uint32_t const e2 = __shfl_down_sync(0xFFFFFFFFu, eb, 4);
        uint32_t const e3 = __shfl_down_sync(0xFFFFFFFFu, eb, 6);
        if ((lane & 7) == 0)
        {
            int64_t const grp = (b16 >> 1) >> 2;
            *reinterpret_cast<uint32_t*>(s + sfRowBase + grp * 512LL) = eb | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }

    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
#else
    static_cast<void>(x);
    static_cast<void>(q);
    static_cast<void>(s);
    static_cast<void>(M);
    static_cast<void>(paddedM);
    static_cast<void>(N);
    static_cast<void>(xStride);
#endif
}

// ============================================================================
// 4. Unified 100%-Bitwise Q-Norm (1280) + MXFP8 and Single-Copy SWA-Scatter (512)
// ============================================================================

__device__ __forceinline__ void unpackBf16x8(uint4 const v, float out[8])
{
    uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        out[2 * i] = bf16x2Lo(w[i]);
        out[2 * i + 1] = bf16x2Hi(w[i]);
    }
}

__device__ __forceinline__ float divFullF32(float a, float b)
{
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float rsqrtApproxF32(float x)
{
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float maxNanF32(float a, float b)
{
    if (isnan(a))
    {
        return a;
    }
    if (isnan(b))
    {
        return b;
    }
    return fmaxf(a, b);
}

__device__ __forceinline__ float sumsqTree16(uint4 u0, uint4 u1)
{
    auto sq2 = [](uint32_t w) -> float2
    {
        float2 const f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&w));
        return __fmul2_rn(f, f);
    };
    float2 const a0 = __fadd2_rn(sq2(u0.x), sq2(u0.y));
    float2 const a1 = __fadd2_rn(sq2(u0.z), sq2(u0.w));
    float2 const a2 = __fadd2_rn(sq2(u1.x), sq2(u1.y));
    float2 const a3 = __fadd2_rn(sq2(u1.z), sq2(u1.w));
    float2 const b0 = __fadd2_rn(a0, a1);
    float2 const b1 = __fadd2_rn(a2, a3);
    float2 const c = __fadd2_rn(b0, b1);
    return __fadd_rn(c.x, c.y);
}

__device__ __forceinline__ float warpSumTriton(float val)
{
    val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
    val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
    val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
    val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
    val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
    return val;
}

__device__ __forceinline__ uint4 quantize32Blk2Lane(float const v[16], uint32_t& blkExp)
{
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float const recip = mxfp8ScaleInv(amax, blkExp);
    uint4 out;
    out.x = packE4m3x4Scaled(v[0], v[1], v[2], v[3], recip);
    out.y = packE4m3x4Scaled(v[4], v[5], v[6], v[7], recip);
    out.z = packE4m3x4Scaled(v[8], v[9], v[10], v[11], recip);
    out.w = packE4m3x4Scaled(v[12], v[13], v[14], v[15], recip);
    return out;
}

__device__ __forceinline__ uint2 quantize32Blk4Lane(float const v[8], uint32_t& blkExp)
{
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float const recip = mxfp8ScaleInv(amax, blkExp);
    uint2 out;
    out.x = packE4m3x4Scaled(v[0], v[1], v[2], v[3], recip);
    out.y = packE4m3x4Scaled(v[4], v[5], v[6], v[7], recip);
    return out;
}

template <bool kStoreNorm>
__device__ __forceinline__ void doQNormMxfp81280(__nv_bfloat16 const* __restrict__ rowPtr,
    __nv_bfloat16 const* __restrict__ w, __nv_bfloat16* __restrict__ yBase, uint8_t* __restrict__ qBase,
    uint32_t* __restrict__ s32, float eps, int lane)
{
    uint4 const* xRow = reinterpret_cast<uint4 const*>(rowPtr);
    uint4 const* wVec = reinterpret_cast<uint4 const*>(w);
    uint4 const r0 = xRow[lane * 2];
    uint4 const r1 = xRow[lane * 2 + 1];
    uint4 const r2 = xRow[64 + lane * 2];
    uint4 const r3 = xRow[64 + lane * 2 + 1];
    uint4 const r4 = xRow[128 + lane];

    float const w0Sum = warpSumTriton(sumsqTree16(r0, r1));
    float const w1Sum = warpSumTriton(sumsqTree16(r2, r3));
    uint4 r4Hi;
    r4Hi.x = __shfl_down_sync(0xFFFFFFFFu, r4.x, 1);
    r4Hi.y = __shfl_down_sync(0xFFFFFFFFu, r4.y, 1);
    r4Hi.z = __shfl_down_sync(0xFFFFFFFFu, r4.z, 1);
    r4Hi.w = __shfl_down_sync(0xFFFFFFFFu, r4.w, 1);
    float s16 = ((lane & 1) == 0) ? sumsqTree16(r4, r4Hi) : 0.0f;
    s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 16));
    s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 8));
    s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 4));
    s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 2));
    float const w2Sum = __shfl_sync(0xFFFFFFFFu, s16, 0);
    float const sumsq = __fadd_rn(__fadd_rn(w0Sum, w2Sum), w1Sum);
    float const inv = rsqrtApproxFtz(__fadd_rn(divFullF32(sumsq, 1280.0f), eps));

    auto emitChunk512 = [&](uint4 u0, uint4 u1, int wOff, int qByteOff, int grpBase)
    {
        float x[16];
        float wv[16];
        unpackBf16x8(u0, &x[0]);
        unpackBf16x8(u1, &x[8]);
        unpackBf16x8(__ldg(&wVec[wOff + lane * 2]), &wv[0]);
        unpackBf16x8(__ldg(&wVec[wOff + lane * 2 + 1]), &wv[8]);
        uint32_t yw[8];
#pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            __nv_bfloat16 const b = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x[i], inv), wv[i]));
            x[i] = __bfloat162float(b);
            if constexpr (kStoreNorm)
            {
                uint16_t const rb = *reinterpret_cast<uint16_t const*>(&b);
                if ((i & 1) == 0)
                {
                    yw[i >> 1] = static_cast<uint32_t>(rb);
                }
                else
                {
                    yw[i >> 1] |= (static_cast<uint32_t>(rb) << 16);
                }
            }
        }
        if constexpr (kStoreNorm)
        {
            uint4* yPtr = reinterpret_cast<uint4*>(yBase + qByteOff);
            yPtr[lane * 2] = make_uint4(yw[0], yw[1], yw[2], yw[3]);
            yPtr[lane * 2 + 1] = make_uint4(yw[4], yw[5], yw[6], yw[7]);
        }
        uint32_t expU8 = 0u;
        reinterpret_cast<uint4*>(qBase + qByteOff)[lane] = quantize32Blk2Lane(x, expU8);
        uint32_t const e1 = __shfl_down_sync(0xFFFFFFFFu, expU8, 2);
        uint32_t const e2 = __shfl_down_sync(0xFFFFFFFFu, expU8, 4);
        uint32_t const e3 = __shfl_down_sync(0xFFFFFFFFu, expU8, 6);
        if ((lane & 7) == 0)
        {
            s32[static_cast<int64_t>(grpBase + (lane >> 3)) * 128] = expU8 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    };

    emitChunk512(r0, r1, 0, 0, 0);
    emitChunk512(r2, r3, 64, 512, 4);
    {
        float x[8];
        float wv[8];
        unpackBf16x8(r4, &x[0]);
        unpackBf16x8(__ldg(&wVec[128 + lane]), &wv[0]);
        uint32_t yw[4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            __nv_bfloat16 const b = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x[i], inv), wv[i]));
            x[i] = __bfloat162float(b);
            if constexpr (kStoreNorm)
            {
                uint16_t const rb = *reinterpret_cast<uint16_t const*>(&b);
                if ((i & 1) == 0)
                {
                    yw[i >> 1] = static_cast<uint32_t>(rb);
                }
                else
                {
                    yw[i >> 1] |= (static_cast<uint32_t>(rb) << 16);
                }
            }
        }
        if constexpr (kStoreNorm)
        {
            reinterpret_cast<uint4*>(yBase + 1024)[lane] = make_uint4(yw[0], yw[1], yw[2], yw[3]);
        }
        uint32_t expU8 = 0u;
        reinterpret_cast<uint2*>(qBase + 1024)[lane] = quantize32Blk4Lane(x, expU8);
        uint32_t const e1 = __shfl_down_sync(0xFFFFFFFFu, expU8, 4);
        uint32_t const e2 = __shfl_down_sync(0xFFFFFFFFu, expU8, 8);
        uint32_t const e3 = __shfl_down_sync(0xFFFFFFFFu, expU8, 12);
        if (lane == 0)
        {
            s32[8 * 128] = expU8 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
        else if (lane == 16)
        {
            s32[9 * 128] = expU8 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }
}

// Single deduplicated SWA K-Norm + RoPE + FP8 QuantizeScatter device helper.
__device__ __forceinline__ void doSwaScatter512(__nv_bfloat16 const* __restrict__ swaRowPtr,
    __nv_bfloat16 const* __restrict__ kvNormW, int32_t const* __restrict__ positions, float const* __restrict__ cosSin,
    int64_t cosSinRows, uint8_t* __restrict__ swaPool, int64_t const* __restrict__ swaSlots, int32_t row,
    int64_t swaCapacity, int64_t swaPoolStride, int64_t swaSlotStride, float kvEps, int lane)
{
    int64_t const slot = swaSlots[static_cast<int64_t>(row) * swaSlotStride];
    if (slot < 0 || slot >= swaCapacity)
    {
        return;
    }
    int64_t const pos = static_cast<int64_t>(positions[row]);
    if (pos < 0 || pos >= cosSinRows)
    {
        return;
    }

    uint4 const* swaIn = reinterpret_cast<uint4 const*>(swaRowPtr);
    uint4 const* kvwIn = reinterpret_cast<uint4 const*>(kvNormW);
    int const first = lane * 16;
    float sx[16];
    unpackBf16x8(swaIn[lane * 2], &sx[0]);
    unpackBf16x8(swaIn[lane * 2 + 1], &sx[8]);

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
        p0 = __fadd_rn(p0, __fmul_rn(sx[c], sx[c]));
        p1 = __fadd_rn(p1, __fmul_rn(sx[4 + c], sx[4 + c]));
        p2 = __fadd_rn(p2, __fmul_rn(sx[8 + c], sx[8 + c]));
        p3 = __fadd_rn(p3, __fmul_rn(sx[12 + c], sx[12 + c]));
    }
    float total = __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3));
    total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
    total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 2));
    total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 4));
    float across = 0.0f;
    across = __fadd_rn(across, __shfl_sync(0xFFFFFFFFu, total, 0));
    across = __fadd_rn(across, __shfl_sync(0xFFFFFFFFu, total, 8));
    across = __fadd_rn(across, __shfl_sync(0xFFFFFFFFu, total, 16));
    across = __fadd_rn(across, __shfl_sync(0xFFFFFFFFu, total, 24));
    float const kvInv = rsqrtApproxF32(__fadd_rn(__fdiv_rn(across, 512.0f), kvEps));

    float kvw[16];
    unpackBf16x8(__ldg(&kvwIn[lane * 2]), &kvw[0]);
    unpackBf16x8(__ldg(&kvwIn[lane * 2 + 1]), &kvw[8]);
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        sx[j] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(sx[j], kvInv), kvw[j])));
    }

    if (first >= 448)
    {
        float const* csRow = cosSin + pos * 64;
        int const pairBase = (first - 448) >> 1;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            float const cV = csRow[pairBase + j];
            float const sV = csRow[32 + pairBase + j];
            float const a = sx[2 * j];
            float const b = sx[2 * j + 1];
            sx[2 * j] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(cV, a, -__fmul_rn(sV, b))));
            sx[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(sV, a, __fmul_rn(cV, b))));
        }
    }

    float lmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        lmax = maxNanF32(lmax, fmaxf(sx[j], -sx[j]));
    }
    lmax = maxNanF32(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
    bool const gnan = isnan(lmax);
    float const clamped = (lmax < 1.0e-4f) ? 1.0e-4f : lmax;
    uint32_t const cbits = __float_as_uint(__fdiv_rn(clamped, 448.0f));
    int32_t expVal = static_cast<int32_t>((cbits >> 23) & 0xFFu) - 127 + ((cbits & 0x7FFFFFu) != 0u ? 1 : 0);
    int32_t scaleByte = (expVal > 128) ? 255 : ((expVal + 127) & 255);
    float const invScale = (expVal >= 128) ? 0.0f : __uint_as_float(static_cast<uint32_t>((127 - expVal) & 255) << 23);
    if (gnan)
    {
        scaleByte = 0;
    }

    uint4 outV;
    if (gnan)
    {
        outV = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    }
    else
    {
        outV.x = packE4m3x4Scaled(sx[0], sx[1], sx[2], sx[3], invScale);
        outV.y = packE4m3x4Scaled(sx[4], sx[5], sx[6], sx[7], invScale);
        outV.z = packE4m3x4Scaled(sx[8], sx[9], sx[10], sx[11], invScale);
        outV.w = packE4m3x4Scaled(sx[12], sx[13], sx[14], sx[15], invScale);
    }
    uint8_t* dstRow = swaPool + slot * swaPoolStride;
    reinterpret_cast<uint4*>(dstRow)[lane] = outV;
    if ((lane & 1) == 0)
    {
        dstRow[512 + (lane >> 1)] = static_cast<uint8_t>(scaleByte);
    }
}

template <int kWarpsPerCta, bool kUsePdl, bool kStoreNorm>
__global__ void rmsNormMxfp81280Kernel(__nv_bfloat16 const* __restrict__ x, __nv_bfloat16 const* __restrict__ w,
    __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q, uint8_t* __restrict__ s, int32_t M, int64_t xStride,
    float eps)
{
    constexpr int kN = 1280;
    constexpr int kNBlocks = 40;
    int const lane = threadIdx.x & 31;
    int const warp = threadIdx.x >> 5;
    int32_t row = 0;
    if constexpr (kWarpsPerCta == 4)
    {
        row = static_cast<int32_t>(blockIdx.x >> 5) * 128 + static_cast<int32_t>(blockIdx.x & 31) + warp * 32;
    }
    else
    {
        int32_t const sub = static_cast<int32_t>(blockIdx.x & 63);
        row = static_cast<int32_t>(blockIdx.x >> 6) * 128 + (sub & 31) + ((sub >> 5) * 2 + warp) * 32;
    }

    int64_t const tileBase = static_cast<int64_t>(row >> 7) * kNBlocks * 128 + static_cast<int64_t>(row & 31) * 16
        + static_cast<int64_t>((row & 127) >> 5) * 4;
    uint32_t* s32 = reinterpret_cast<uint32_t*>(s + tileBase);

    if constexpr (kUsePdl)
    {
        pdlWait();
    }

    if (row >= M)
    {
        if (lane < 10)
        {
            s32[static_cast<int64_t>(lane) * 128] = 0u;
        }
        if constexpr (kUsePdl)
        {
            pdlLaunch();
        }
        return;
    }

    doQNormMxfp81280<kStoreNorm>(x + static_cast<int64_t>(row) * xStride, w,
        kStoreNorm ? (y + static_cast<int64_t>(row) * kN) : nullptr, q + static_cast<int64_t>(row) * kN, s32, eps,
        lane);

    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
}

template <bool kSplitRole, bool kUsePdl>
__global__ void fusedQNormMxfp8SwaScatterKernel(__nv_bfloat16 const* __restrict__ combined,
    __nv_bfloat16 const* __restrict__ qNormW, uint8_t* __restrict__ qFp8, uint8_t* __restrict__ qSf,
    __nv_bfloat16 const* __restrict__ kvNormW, int32_t const* __restrict__ positions, float const* __restrict__ cosSin,
    int64_t cosSinRows, uint8_t* __restrict__ swaPool, int64_t const* __restrict__ swaSlots, int32_t M,
    int64_t combinedStride, int64_t swaCapacity, int64_t swaPoolStride, int64_t swaSlotStride, float qEps, float kvEps)
{
    constexpr int kN = 1280;
    constexpr int kNBlocks = 40;
    int const lane = threadIdx.x & 31;
    int const warp = threadIdx.x >> 5;

    if constexpr (kUsePdl)
    {
        pdlWait();
    }

    if constexpr (kSplitRole)
    {
        int const role = warp >> 2;
        int const w = warp & 3;
        int32_t const tile = static_cast<int32_t>(blockIdx.x >> 5);
        int32_t const r0 = static_cast<int32_t>(blockIdx.x & 31);
        int32_t const row = tile * 128 + r0 + w * 32;
        if (role == 0)
        {
            int64_t const tileBase = static_cast<int64_t>(tile) * kNBlocks * 128 + static_cast<int64_t>(r0) * 16
                + static_cast<int64_t>(w) * 4;
            uint32_t* s32 = reinterpret_cast<uint32_t*>(qSf + tileBase);
            if (row >= M)
            {
                if (lane < 10)
                {
                    s32[static_cast<int64_t>(lane) * 128] = 0u;
                }
            }
            else
            {
                doQNormMxfp81280<false>(combined + static_cast<int64_t>(row) * combinedStride, qNormW, nullptr,
                    qFp8 + static_cast<int64_t>(row) * kN, s32, qEps, lane);
            }
        }
        else if (row < M)
        {
            doSwaScatter512(combined + static_cast<int64_t>(row) * combinedStride + kN, kvNormW, positions, cosSin,
                cosSinRows, swaPool, swaSlots, row, swaCapacity, swaPoolStride, swaSlotStride, kvEps, lane);
        }
    }
    else
    {
        int32_t const sub = static_cast<int32_t>(blockIdx.x & 63);
        int32_t const row = static_cast<int32_t>(blockIdx.x >> 6) * 128 + (sub & 31) + ((sub >> 5) * 2 + warp) * 32;
        int64_t const tileBase = static_cast<int64_t>(row >> 7) * kNBlocks * 128 + static_cast<int64_t>(row & 31) * 16
            + static_cast<int64_t>((row & 127) >> 5) * 4;
        uint32_t* s32 = reinterpret_cast<uint32_t*>(qSf + tileBase);
        if (row >= M)
        {
            if (lane < 10)
            {
                s32[static_cast<int64_t>(lane) * 128] = 0u;
            }
        }
        else
        {
            __nv_bfloat16 const* rowPtr = combined + static_cast<int64_t>(row) * combinedStride;
            doQNormMxfp81280<false>(rowPtr, qNormW, nullptr, qFp8 + static_cast<int64_t>(row) * kN, s32, qEps, lane);
            doSwaScatter512(rowPtr + kN, kvNormW, positions, cosSin, cosSinRows, swaPool, swaSlots, row, swaCapacity,
                swaPoolStride, swaSlotStride, kvEps, lane);
        }
    }

    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
}

template <typename Fn, typename... Args>
void launchSimplePdl(Fn fn, dim3 grid, dim3 block, cudaStream_t stream, bool usePdl, Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (usePdl)
    {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

#endif // !defined(PLACEHOLDER_KERNELS)

} // namespace

void launchQNormNvfp480tSm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, __nv_bfloat16* normOut,
    uint8_t* quantOut, uint8_t* scaleOut, float const* scaleFactorPtr, int64_t M, int64_t xStride, float eps,
    bool usePdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(x);
    static_cast<void>(weight);
    static_cast<void>(normOut);
    static_cast<void>(quantOut);
    static_cast<void>(scaleOut);
    static_cast<void>(scaleFactorPtr);
    static_cast<void>(M);
    static_cast<void>(xStride);
    static_cast<void>(eps);
    static_cast<void>(usePdl);
    static_cast<void>(stream);
    TLLM_THROW("launchQNormNvfp480tSm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchQNormNvfp480tSm103 requires an SM103 (sm_103a) GPU");
    if (M <= 0)
    {
        return;
    }
    int64_t const paddedM = ((M + 127) / 128) * 128;
    dim3 const grid(static_cast<unsigned>((paddedM + 1) / 2), 1, 1);
    dim3 const block(160, 1, 1);
    bool const storeNorm = (normOut != nullptr);
    if (storeNorm && usePdl)
    {
        launchSimplePdl(qnormNvfp480tM0Kernel<true, true>, grid, block, stream, true, x, weight, normOut, quantOut,
            scaleOut, scaleFactorPtr, M, paddedM, xStride, eps);
    }
    else if (storeNorm)
    {
        launchSimplePdl(qnormNvfp480tM0Kernel<true, false>, grid, block, stream, false, x, weight, normOut, quantOut,
            scaleOut, scaleFactorPtr, M, paddedM, xStride, eps);
    }
    else if (usePdl)
    {
        launchSimplePdl(qnormNvfp480tM0Kernel<false, true>, grid, block, stream, true, x, weight, normOut, quantOut,
            scaleOut, scaleFactorPtr, M, paddedM, xStride, eps);
    }
    else
    {
        launchSimplePdl(qnormNvfp480tM0Kernel<false, false>, grid, block, stream, false, x, weight, normOut, quantOut,
            scaleOut, scaleFactorPtr, M, paddedM, xStride, eps);
    }
#endif
}

void launchNvfp4QuantizeV256Sm103(__nv_bfloat16 const* x, uint8_t* quantOut, uint8_t* scaleOut,
    float const* scaleFactorPtr, int64_t M, int64_t N, int64_t xStride, bool usePdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(x);
    static_cast<void>(quantOut);
    static_cast<void>(scaleOut);
    static_cast<void>(scaleFactorPtr);
    static_cast<void>(M);
    static_cast<void>(N);
    static_cast<void>(xStride);
    static_cast<void>(usePdl);
    static_cast<void>(stream);
    TLLM_THROW("launchNvfp4QuantizeV256Sm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchNvfp4QuantizeV256Sm103 requires an SM103 (sm_103a) GPU");
    if (M <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(N > 0 && (N % 128 == 0), "N must be a positive multiple of 128");
    int64_t const paddedM = ((M + 127) / 128) * 128;
    int64_t const nBlocks = N >> 4;
    int const threads = (nBlocks <= 512 && (nBlocks % 32 == 0)) ? static_cast<int>(nBlocks) : 256;
    dim3 const grid(static_cast<unsigned>(paddedM), 1, 1);
    dim3 const block(static_cast<unsigned>(threads), 1, 1);
    if (usePdl)
    {
        launchSimplePdl(nvfp4QuantizeRowsV256Kernel<true>, grid, block, stream, true, x, quantOut, scaleOut,
            scaleFactorPtr, M, paddedM, N, xStride);
    }
    else
    {
        launchSimplePdl(nvfp4QuantizeRowsV256Kernel<false>, grid, block, stream, false, x, quantOut, scaleOut,
            scaleFactorPtr, M, paddedM, N, xStride);
    }
#endif
}

void launchMxfp8QuantizeV256Sm103(__nv_bfloat16 const* x, uint8_t* quantOut, uint8_t* scaleOut, int64_t M, int64_t N,
    int64_t xStride, bool usePdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(x);
    static_cast<void>(quantOut);
    static_cast<void>(scaleOut);
    static_cast<void>(M);
    static_cast<void>(N);
    static_cast<void>(xStride);
    static_cast<void>(usePdl);
    static_cast<void>(stream);
    TLLM_THROW("launchMxfp8QuantizeV256Sm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchMxfp8QuantizeV256Sm103 requires an SM103 (sm_103a) GPU");
    if (M <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(N > 0 && (N % 128 == 0), "N must be a positive multiple of 128");
    int64_t const paddedM = ((M + 127) / 128) * 128;
    int64_t const nBlocks16 = N >> 4;
    int const threads = (nBlocks16 <= 256 && (nBlocks16 % 32 == 0)) ? static_cast<int>(nBlocks16) : 256;
    dim3 const grid(static_cast<unsigned>(paddedM), 1, 1);
    dim3 const block(static_cast<unsigned>(threads), 1, 1);
    if (usePdl)
    {
        launchSimplePdl(mxfp8QuantizeSwizzledV256Kernel<true>, grid, block, stream, true, x, quantOut, scaleOut, M,
            paddedM, N, xStride);
    }
    else
    {
        launchSimplePdl(mxfp8QuantizeSwizzledV256Kernel<false>, grid, block, stream, false, x, quantOut, scaleOut, M,
            paddedM, N, xStride);
    }
#endif
}

void launchRmsNormMxfp81280Sm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, __nv_bfloat16* normOut,
    uint8_t* quantOut, uint8_t* scaleOut, int32_t M, int64_t xStride, float eps, bool usePdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(x);
    static_cast<void>(weight);
    static_cast<void>(normOut);
    static_cast<void>(quantOut);
    static_cast<void>(scaleOut);
    static_cast<void>(M);
    static_cast<void>(xStride);
    static_cast<void>(eps);
    static_cast<void>(usePdl);
    static_cast<void>(stream);
    TLLM_THROW("launchRmsNormMxfp81280Sm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchRmsNormMxfp81280Sm103 requires an SM103 (sm_103a) GPU");
    if (M <= 0)
    {
        return;
    }
    int32_t const paddedM = ((M + 127) / 128) * 128;
    int const wpc = (M >= 8192) ? 2 : 4;
    dim3 const grid(static_cast<unsigned>(paddedM / wpc), 1, 1);
    dim3 const block(static_cast<unsigned>(wpc * 32), 1, 1);
    bool const storeNorm = (normOut != nullptr);

    auto go = [&](auto wpcTag, auto snTag)
    {
        if (usePdl)
        {
            launchSimplePdl(rmsNormMxfp81280Kernel<decltype(wpcTag)::value, true, decltype(snTag)::value>, grid, block,
                stream, true, x, weight, normOut, quantOut, scaleOut, M, xStride, eps);
        }
        else
        {
            launchSimplePdl(rmsNormMxfp81280Kernel<decltype(wpcTag)::value, false, decltype(snTag)::value>, grid, block,
                stream, false, x, weight, normOut, quantOut, scaleOut, M, xStride, eps);
        }
    };
    if (wpc == 2 && storeNorm)
    {
        go(std::integral_constant<int, 2>{}, std::true_type{});
    }
    else if (wpc == 2)
    {
        go(std::integral_constant<int, 2>{}, std::false_type{});
    }
    else if (storeNorm)
    {
        go(std::integral_constant<int, 4>{}, std::true_type{});
    }
    else
    {
        go(std::integral_constant<int, 4>{}, std::false_type{});
    }
#endif
}

void launchFusedQNormMxfp8SwaScatterSm103(__nv_bfloat16 const* combined, __nv_bfloat16 const* qNormW, uint8_t* qFp8,
    uint8_t* qSf, __nv_bfloat16 const* kvNormW, int32_t const* positions, float const* cosSin, int64_t cosSinRows,
    uint8_t* swaPool, int64_t const* swaSlots, int32_t M, int64_t combinedStride, int64_t swaCapacity,
    int64_t swaPoolStride, int64_t swaSlotStride, float qEps, float kvEps, bool usePdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(combined);
    static_cast<void>(qNormW);
    static_cast<void>(qFp8);
    static_cast<void>(qSf);
    static_cast<void>(kvNormW);
    static_cast<void>(positions);
    static_cast<void>(cosSin);
    static_cast<void>(cosSinRows);
    static_cast<void>(swaPool);
    static_cast<void>(swaSlots);
    static_cast<void>(M);
    static_cast<void>(combinedStride);
    static_cast<void>(swaCapacity);
    static_cast<void>(swaPoolStride);
    static_cast<void>(swaSlotStride);
    static_cast<void>(qEps);
    static_cast<void>(kvEps);
    static_cast<void>(usePdl);
    static_cast<void>(stream);
    TLLM_THROW("launchFusedQNormMxfp8SwaScatterSm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchFusedQNormMxfp8SwaScatterSm103 requires an SM103 (sm_103a) GPU");
    if (M <= 0)
    {
        return;
    }
    int32_t const paddedM = ((M + 127) / 128) * 128;
    bool const splitRole = (M <= 2048);
    if (splitRole)
    {
        dim3 const grid(static_cast<unsigned>(paddedM / 4), 1, 1);
        dim3 const block(256, 1, 1);
        if (usePdl)
        {
            launchSimplePdl(fusedQNormMxfp8SwaScatterKernel<true, true>, grid, block, stream, true, combined, qNormW,
                qFp8, qSf, kvNormW, positions, cosSin, cosSinRows, swaPool, swaSlots, M, combinedStride, swaCapacity,
                swaPoolStride, swaSlotStride, qEps, kvEps);
        }
        else
        {
            launchSimplePdl(fusedQNormMxfp8SwaScatterKernel<true, false>, grid, block, stream, false, combined, qNormW,
                qFp8, qSf, kvNormW, positions, cosSin, cosSinRows, swaPool, swaSlots, M, combinedStride, swaCapacity,
                swaPoolStride, swaSlotStride, qEps, kvEps);
        }
    }
    else
    {
        dim3 const grid(static_cast<unsigned>(paddedM / 2), 1, 1);
        dim3 const block(64, 1, 1);
        if (usePdl)
        {
            launchSimplePdl(fusedQNormMxfp8SwaScatterKernel<false, true>, grid, block, stream, true, combined, qNormW,
                qFp8, qSf, kvNormW, positions, cosSin, cosSinRows, swaPool, swaSlots, M, combinedStride, swaCapacity,
                swaPoolStride, swaSlotStride, qEps, kvEps);
        }
        else
        {
            launchSimplePdl(fusedQNormMxfp8SwaScatterKernel<false, false>, grid, block, stream, false, combined, qNormW,
                qFp8, qSf, kvNormW, positions, cosSin, cosSinRows, swaPool, swaSlots, M, combinedStride, swaCapacity,
                swaPoolStride, swaSlotStride, qEps, kvEps);
        }
    }
#endif
}

} // namespace kernels::mhc::sm103

TRTLLM_NAMESPACE_END
