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
#include "tensorrt_llm/kernels/engramKernels/engramKernels.h"
#include "tensorrt_llm/kernels/engramKernels/engramPtxHelpers.cuh"

#include <atomic>
#include <cmath>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda/barrier>
#include <cuda_fp8.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::engram
{

namespace
{

constexpr int kFusedSmemHBytes = kEngramHcMult * kEngramHiddenSize * static_cast<int>(sizeof(__nv_bfloat16));
constexpr int kFusedSmemChunkFloats = 5 * 6 * 128; // 5 chunks x 6 DotTripletF2 floats x 128 Triton lanes
constexpr int kFusedSmemTotalBytes = kFusedSmemHBytes + kFusedSmemChunkFloats * static_cast<int>(sizeof(float));
constexpr float kInvHidden = 1.0F / static_cast<float>(kEngramHiddenSize);
constexpr float kInvSqrtHidden = 0.013975424859373686F; // 1 / sqrt(5120)
constexpr int kMaxTrackedDevices = 64;

#if !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030

__device__ __forceinline__ uint32_t nextAdpEpoch(uint32_t epoch)
{
    // Cycle 1..0xFFFFFFFE (even period 2^32 - 2) so epoch & 1 always alternates across rollover.
    return (epoch >= 0xFFFFFFFEU) ? 1U : (epoch + 1U);
}

__device__ __forceinline__ uint32_t prevAdpEpoch(uint32_t stateEpoch)
{
    return (stateEpoch == 1U) ? 0xFFFFFFFEU : (stateEpoch - 1U);
}

// Only CTAs on this GPU touch the ticket. Their acq_rel chain collects all
// writes before the last CTA's barrier. Each publishing lane then releases
// those writes to its peer with st.release.sys.
__device__ __forceinline__ uint32_t takeAdpTicket(int32_t* ptr, bool cudaRlx)
{
    if (!cudaRlx)
    {
        detail::fenceAcqRelSys();
    }
    return detail::atomAcqRelGpuAddU32(ptr, 1U);
}

// Each peer lane pairs its matching system load with the producer's release store.
// The fence orders later payload reads without a second load of the flag.
__device__ __forceinline__ void waitForAdpEpoch(void const* addr, uint32_t epoch, int32_t sleepNs, bool cudaRlx)
{
    if (detail::ldRlxSysU32(addr) != epoch)
    {
        uint64_t const startNs = detail::globalTimerNs();
        while (detail::ldRlxSysU32(addr) != epoch)
        {
            if (detail::globalTimerNs() - startNs > detail::kEngramSpinTimeoutNs)
            {
                __trap();
            }
            detail::nanoSleep(sleepNs);
        }
    }
    if (cudaRlx)
    {
        detail::fenceAcqRelSys();
    }
    else
    {
        static_cast<void>(detail::ldAcqSysU32(addr));
    }
}

__device__ __forceinline__ uint32_t mhcPostWord(uint32_t xu, uint32_t r0u, uint32_t r1u, uint32_t r2u, uint32_t r3u,
    float pm, float c0, float c1, float c2, float c3)
{
    float2 const xf = detail::bf2U32ToF2(xu);
    float ax = pm * xf.x;
    float ay = pm * xf.y;
    float2 const f0 = detail::bf2U32ToF2(r0u);
    ax = fmaf(c0, f0.x, ax);
    ay = fmaf(c0, f0.y, ay);
    float2 const f1 = detail::bf2U32ToF2(r1u);
    ax = fmaf(c1, f1.x, ax);
    ay = fmaf(c1, f1.y, ay);
    float2 const f2 = detail::bf2U32ToF2(r2u);
    ax = fmaf(c2, f2.x, ax);
    ay = fmaf(c2, f2.y, ay);
    float2 const f3 = detail::bf2U32ToF2(r3u);
    ax = fmaf(c3, f3.x, ax);
    ay = fmaf(c3, f3.y, ay);
    return detail::f2ToBf2U32(make_float2(ax, ay));
}

__device__ __forceinline__ uint32_t addGateWord(uint32_t hu, uint32_t vu, float gate)
{
    float2 const hf = detail::bf2U32ToF2(hu);
    float2 const vf = detail::bf2U32ToF2(vu);
    return detail::f2ToBf2U32(
        make_float2(__fadd_rn(hf.x, __fmul_rn(gate, vf.x)), __fadd_rn(hf.y, __fmul_rn(gate, vf.y))));
}

struct DotTripletF2
{
    float2 h2;
    float2 k2;
    float2 dot;
};

__device__ __forceinline__ float2 addF2(float2 a, float2 b)
{
    return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

__device__ __forceinline__ DotTripletF2 addTripletF2(DotTripletF2 a, DotTripletF2 b)
{
    return {addF2(a.h2, b.h2), addF2(a.k2, b.k2), addF2(a.dot, b.dot)};
}

__device__ __forceinline__ DotTripletF2 pairToTripletF2(uint32_t hu, uint32_t ku, float wx, float wy)
{
    float2 const hf = detail::bf2U32ToF2(hu);
    float2 const kf = detail::bf2U32ToF2(ku);
    return {
        make_float2(__fmul_rn(hf.x, hf.x), __fmul_rn(hf.y, hf.y)),
        make_float2(__fmul_rn(kf.x, kf.x), __fmul_rn(kf.y, kf.y)),
        make_float2(__fmul_rn(__fmul_rn(hf.x, wx), kf.x), __fmul_rn(__fmul_rn(hf.y, wy), kf.y)),
    };
}

__device__ __forceinline__ DotTripletF2 reduceDot8F2(uint4 h4, uint4 k4, float4 w0, float4 w1)
{
    DotTripletF2 const p0 = pairToTripletF2(h4.x, k4.x, w0.x, w0.y);
    DotTripletF2 const p1 = pairToTripletF2(h4.y, k4.y, w0.z, w0.w);
    DotTripletF2 const p2 = pairToTripletF2(h4.z, k4.z, w1.x, w1.y);
    DotTripletF2 const p3 = pairToTripletF2(h4.w, k4.w, w1.z, w1.w);
    return addTripletF2(addTripletF2(p0, p1), addTripletF2(p2, p3));
}

__device__ __forceinline__ DotTripletF2 addTritonMaskedPadChunk(DotTripletF2 c4)
{
    // Stands in for Triton's masked +0.0 tiles 5..7 (BLOCK=8192, DIM=5120): in IEEE-754 RN,
    // (-0.0F) + (+0.0F) = +0.0F, matching Triton's copysignf sign on an all-(-0.0) dot row.
    float dx;
    float dy;
    asm("add.rn.f32 %0, %1, 0f00000000;" : "=f"(dx) : "f"(c4.dot.x));
    asm("add.rn.f32 %0, %1, 0f00000000;" : "=f"(dy) : "f"(c4.dot.y));
    c4.dot = make_float2(dx, dy);
    return c4;
}

__device__ __forceinline__ float collapsedSumSquares(uint4 liCur)
{
    float2 const b0 = detail::bf2U32ToF2(liCur.x);
    float2 const b1 = detail::bf2U32ToF2(liCur.y);
    float2 const b2 = detail::bf2U32ToF2(liCur.z);
    float2 const b3 = detail::bf2U32ToF2(liCur.w);
    return b0.x * b0.x + b0.y * b0.y + b1.x * b1.x + b1.y * b1.y + b2.x * b2.x + b2.y * b2.y + b3.x * b3.x
        + b3.y * b3.y;
}

__device__ __forceinline__ float reduceWarp4(float const sRed[10][12], int col)
{
    return __fadd_rn(__fadd_rn(sRed[0][col], sRed[2][col]), __fadd_rn(sRed[1][col], sRed[3][col]));
}

__device__ __forceinline__ float computeGateScalar(float th, float tk, float td, float eps)
{
    // Bitwise mirror of Triton 3.9.0 sm_103a PTX (PRECOMPUTED_WEIGHT=True, add_residual=True, HC=4):
    //   mean = __fmul_rn(t, kInvHidden [0x394CCCCD == div.approx.f32 1/5120]) + eps -> rsqrt.approx.ftz
    //   sqrt.approx.ftz -> copysign -> mul(-log2(e)) -> ex2.approx -> add(1) -> div.full.f32(1, denom).
    float hRstd;
    float kRstd;
    float sq;
    float ex;
    float gate;
    float const hMean = __fadd_rn(__fmul_rn(th, kInvHidden), eps);
    float const kMean = __fadd_rn(__fmul_rn(tk, kInvHidden), eps);
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(hRstd) : "f"(hMean));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(kRstd) : "f"(kMean));
    float const dot = __fmul_rn(__fmul_rn(__fmul_rn(hRstd, kRstd), td), kInvSqrtHidden);
    float const clamped = fmaxf(fabsf(dot), 1.0e-6F);
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(sq) : "f"(clamped));
    float const sr = copysignf(sq, dot);
    float const negLog2E = __int_as_float(0xBFB8AA3B);
    float const scaled = __fmul_rn(sr, negLog2E);
    asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"(scaled));
    float const denom = __fadd_rn(ex, 1.0F);
    asm("div.full.f32 %0, %1, %2;" : "=f"(gate) : "f"(1.0F), "f"(denom));
    return gate;
}

__device__ __forceinline__ int64_t sfOffset128x4(int64_t row, int64_t blk)
{
    return (row >> 7) * (static_cast<int64_t>(kEngramSfCols) * 128LL) + (blk >> 2) * 512LL + (row & 31LL) * 16LL
        + ((row & 127LL) >> 5) * 4LL + (blk & 3LL);
}

__device__ __forceinline__ uint8_t amaxToUe8m0(float amax, float& rcpOut)
{
    float rcp448;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(rcp448) : "f"(448.0F));
    float const sfVal = amax * rcp448;
    uint8_t const exp = static_cast<uint8_t>(__nv_cvt_float_to_e8m0(sfVal, __NV_SATFINITE, cudaRoundPosInf));
    if (amax == 0.0F)
    {
        rcpOut = 0.0F;
    }
    else if (exp == 0U)
    {
        // Match mxfp8_quantize's exp2f_rcp(0) == 1.0F (quantization.cuh).
        rcpOut = 1.0F;
    }
    else
    {
        rcpOut = exp2f(127.0F - static_cast<float>(exp));
    }
    return exp;
}

__device__ __forceinline__ uint32_t packE4m3x4(float a0, float a1, float a2, float a3)
{
    __nv_fp8x2_storage_t const lo = __nv_cvt_float2_to_fp8x2(make_float2(a0, a1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t const hi = __nv_cvt_float2_to_fp8x2(make_float2(a2, a3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

#endif // !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030

// ============================================================================
// Kernel 1: SM103 High-MLP 256-bit Grace C2C UVA Owner Push (DIM=128/256, QB=32)
// ============================================================================
template <int kNumThreads, int kDim, int kRpt, bool kMxfp4>
__launch_bounds__(kNumThreads, 1) __global__ void adpOwnerPushV256Kernel(uint8_t const* __restrict__ weightPtr,
    uint8_t const* __restrict__ scalePtr, int64_t const* __restrict__ offsetsPtr, int32_t const* __restrict__ countsPtr,
    int32_t const* __restrict__ statePtr, int32_t* __restrict__ ticketPtr, uint64_t const* __restrict__ peersPtr,
    int64_t rowsByteBase, int64_t flagsByteBase, int32_t maxCount, int32_t numRows, int32_t rank, int32_t nranks,
    int32_t layer, int32_t numLayers, int32_t capacity, int32_t heads, int32_t localHeads, int32_t headStart,
    bool cudaRlx)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    static_assert(kDim == 128 || kDim == 256, "adpOwnerPushV256Kernel supports dim 128 or 256");
    constexpr int kLanesPerRow = kDim / 16; // 16 elems/lane -> 32B BF16 st.v8
    constexpr int kLaneShift = (kDim == 256) ? 4 : 3;
    constexpr int kRowsPerWave = kNumThreads / kLanesPerRow;
    constexpr int kRowsPerIter = kRowsPerWave * kRpt;
    constexpr int64_t kWeightRowBytes = kMxfp4 ? (kDim / 2) : kDim;
    constexpr int64_t kScaleRowBytes = kDim / kEngramSfBlockSize;
    constexpr uint64_t kOutRowBytes = static_cast<uint64_t>(kDim) * 2ULL;

    int const tid = threadIdx.x;
    int const laneInRow = tid & (kLanesPerRow - 1);
    int const rowInWave = tid >> kLaneShift;
    int const laneInWarp = tid & 31;
    int const groupBaseLane = laneInWarp & ~(kLanesPerRow - 1);
    int const scaleByteIdx = laneInRow >> 1;
    int const cta = blockIdx.x;
    int const grid = gridDim.x;
    int const perSrc = maxCount * localHeads;

    uint32_t const stateEpoch = detail::ldAcqGpuU32(statePtr);
    uint32_t const epoch = prevAdpEpoch(stateEpoch);
    int64_t const slotI64 = 1 + static_cast<int64_t>(numLayers) * capacity * heads;
    int64_t const* const mineHash = reinterpret_cast<int64_t const*>(peersPtr[rank]);
    int64_t const hashSlotBase = static_cast<int64_t>(epoch & 1U) * nranks * slotI64;

    int64_t const step = static_cast<int64_t>(grid) * kRowsPerIter;
    for (int64_t base = static_cast<int64_t>(cta) * kRowsPerIter; base < numRows; base += step)
    {
        int32_t rSrc[kRpt];
        int32_t rTok[kRpt];
        int32_t rHead[kRpt];
        bool rValid[kRpt];
        uint2 w4Loaded[kRpt];
        uint4 w8Loaded[kRpt];
        uint64_t sLoaded[kRpt];

        // Phase 1: Issue all kRpt host Grace-C2C UVA loads before converting any row.
#pragma unroll
        for (int j = 0; j < kRpt; ++j)
        {
            int64_t const r = base + static_cast<int64_t>(j) * kRowsPerWave + rowInWave;
            bool ok = (r < numRows);
            int64_t idx = -1;
            if (ok)
            {
                int32_t const src = static_cast<int32_t>(r / perSrc);
                int32_t const rem = static_cast<int32_t>(r - static_cast<int64_t>(src) * perSrc);
                int32_t const tok = rem / localHeads;
                int32_t const lh = rem - tok * localHeads;
                ok = (tok < countsPtr[src]);
                if (ok)
                {
                    int32_t const head = headStart + lh;
                    rSrc[j] = src;
                    rTok[j] = tok;
                    rHead[j] = head;
                    idx = mineHash[hashSlotBase + static_cast<int64_t>(src) * slotI64 + 1
                        + (static_cast<int64_t>(layer) * capacity + tok) * heads + head];
                    idx += offsetsPtr[lh];
                }
            }
            rValid[j] = ok;
            sLoaded[j] = 0x7F7F7F7F7F7F7F7FULL;
            if constexpr (kMxfp4)
            {
                w4Loaded[j] = make_uint2(0U, 0U);
                if (ok)
                {
                    w4Loaded[j] = detail::ldgEvictU2(weightPtr + idx * kWeightRowBytes + laneInRow * 8);
                    if (laneInRow == 0)
                    {
                        if constexpr (kDim == 256)
                        {
                            sLoaded[j] = detail::ldgEvictU64(scalePtr + idx * kScaleRowBytes);
                        }
                        else
                        {
                            sLoaded[j] = static_cast<uint64_t>(detail::ldgEvictU32(scalePtr + idx * kScaleRowBytes));
                        }
                    }
                }
            }
            else
            {
                w8Loaded[j] = make_uint4(0U, 0U, 0U, 0U);
                if (ok)
                {
                    w8Loaded[j] = detail::ldgEvictU4(weightPtr + idx * kWeightRowBytes + laneInRow * 16);
                    if (laneInRow == 0)
                    {
                        if constexpr (kDim == 256)
                        {
                            sLoaded[j] = detail::ldgEvictU64(scalePtr + idx * kScaleRowBytes);
                        }
                        else
                        {
                            sLoaded[j] = static_cast<uint64_t>(detail::ldgEvictU32(scalePtr + idx * kScaleRowBytes));
                        }
                    }
                }
            }
        }

        // Phase 2: Exact dequantization + SM103 256-bit peer store.
#pragma unroll
        for (int j = 0; j < kRpt; ++j)
        {
            uint32_t sLo = static_cast<uint32_t>(sLoaded[j] & 0xFFFFFFFFULL);
            uint32_t sHi = static_cast<uint32_t>(sLoaded[j] >> 32);
            sLo = __shfl_sync(0xFFFFFFFFU, sLo, groupBaseLane);
            if constexpr (kDim == 256)
            {
                sHi = __shfl_sync(0xFFFFFFFFU, sHi, groupBaseLane);
            }
            if (!rValid[j])
            {
                continue;
            }

            uint32_t const sWord = (scaleByteIdx < 4) ? sLo : sHi;
            uint32_t const code = (sWord >> ((scaleByteIdx & 3) * 8)) & 0xFFU;
            float const scale = detail::ue8m0ToF32(code);

            uint32_t w0;
            uint32_t w1;
            uint32_t w2;
            uint32_t w3;
            if constexpr (kMxfp4)
            {
                w0 = detail::e2m1x4ToE4m3x4(w4Loaded[j].x & 0xFFFFU);
                w1 = detail::e2m1x4ToE4m3x4(w4Loaded[j].x >> 16);
                w2 = detail::e2m1x4ToE4m3x4(w4Loaded[j].y & 0xFFFFU);
                w3 = detail::e2m1x4ToE4m3x4(w4Loaded[j].y >> 16);
            }
            else
            {
                w0 = w8Loaded[j].x;
                w1 = w8Loaded[j].y;
                w2 = w8Loaded[j].z;
                w3 = w8Loaded[j].w;
            }

            detail::U32x8 out;
            out.v[0] = detail::e4m3x2ScaleToBf16x2(w0 & 0xFFFFU, scale);
            out.v[1] = detail::e4m3x2ScaleToBf16x2(w0 >> 16, scale);
            out.v[2] = detail::e4m3x2ScaleToBf16x2(w1 & 0xFFFFU, scale);
            out.v[3] = detail::e4m3x2ScaleToBf16x2(w1 >> 16, scale);
            out.v[4] = detail::e4m3x2ScaleToBf16x2(w2 & 0xFFFFU, scale);
            out.v[5] = detail::e4m3x2ScaleToBf16x2(w2 >> 16, scale);
            out.v[6] = detail::e4m3x2ScaleToBf16x2(w3 & 0xFFFFU, scale);
            out.v[7] = detail::e4m3x2ScaleToBf16x2(w3 >> 16, scale);

            uint64_t const dstAddr = peersPtr[rSrc[j]] + static_cast<uint64_t>(rowsByteBase)
                + (static_cast<uint64_t>(rTok[j]) * heads + rHead[j]) * kOutRowBytes
                + static_cast<uint64_t>(laneInRow) * 32ULL;
            detail::stgV8(reinterpret_cast<void*>(dstAddr), out);
        }
    }

    __syncthreads();
    __shared__ int32_t sPushLast;
    if (tid == 0)
    {
        uint32_t const ticket = takeAdpTicket(ticketPtr, cudaRlx);
        sPushLast = (ticket == static_cast<uint32_t>(grid - 1)) ? 1 : 0;
        if (sPushLast != 0)
        {
            detail::stRlxGpuU32(ticketPtr, 0U);
        }
    }
    __syncthreads();
    if (sPushLast != 0 && tid < nranks)
    {
        uint64_t const faddr
            = peersPtr[tid] + static_cast<uint64_t>(flagsByteBase) + static_cast<uint64_t>(rank) * 4ULL;
        detail::stRelSysU32(reinterpret_cast<void*>(faddr), epoch);
    }
#endif
}

// ============================================================================
// Kernel 2: SM103 Raw-Int64 Hash Exchange (parallel st.release.sys + nanosleep wait)
// ============================================================================
__launch_bounds__(256, 1) __global__
    void adpHashExchangeKernel(int64_t const* __restrict__ h0Ptr, int64_t const* __restrict__ h1Ptr, int64_t stride0,
        int64_t stride1, int32_t* __restrict__ countsPtr, int32_t* __restrict__ statePtr,
        int32_t* __restrict__ ticketPtr, uint64_t const* __restrict__ peersPtr, int64_t flagsByteBase, int32_t count,
        int32_t rank, int32_t nranks, int32_t numLayers, int32_t capacity, int32_t heads, int32_t sleepNs, bool cudaRlx)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    int const tid = threadIdx.x;
    int const cta = blockIdx.x;
    int const grid = gridDim.x;
    int64_t const slotI64 = 1 + static_cast<int64_t>(numLayers) * capacity * heads;
    uint32_t const epoch = detail::ldAcqGpuU32(statePtr);
    uint32_t const parity = epoch & 1U;
    int64_t const slotBase = static_cast<int64_t>(parity) * nranks * slotI64;

    if (cta == 0 && tid < nranks)
    {
        auto* const dst = reinterpret_cast<int64_t*>(peersPtr[tid]);
        dst[slotBase + static_cast<int64_t>(rank) * slotI64] = static_cast<int64_t>(count);
    }

    int64_t const layerElems = static_cast<int64_t>(count) * heads;
    int64_t const pushElems = static_cast<int64_t>(numLayers) * layerElems;
    int64_t const step = static_cast<int64_t>(grid) * 256;
    for (int64_t idx = static_cast<int64_t>(cta) * 256 + tid; idx < pushElems; idx += step)
    {
        int64_t const layer = idx / layerElems;
        int64_t const rem = idx - layer * layerElems;
        int64_t const t = rem / heads;
        int64_t const h = rem - t * heads;
        int64_t const val = (layer == 0) ? h0Ptr[t * stride0 + h] : h1Ptr[t * stride1 + h];
        int64_t const offs = slotBase + static_cast<int64_t>(rank) * slotI64 + 1 + (layer * capacity + t) * heads + h;
        for (int p = 0; p < nranks; ++p)
        {
            reinterpret_cast<int64_t*>(peersPtr[p])[offs] = val;
        }
    }

    __syncthreads();
    __shared__ int32_t sIsLast;
    if (tid == 0)
    {
        uint32_t const ticket = takeAdpTicket(ticketPtr, cudaRlx);
        sIsLast = (ticket == static_cast<uint32_t>(grid - 1)) ? 1 : 0;
        if (sIsLast != 0)
        {
            detail::stRlxGpuU32(ticketPtr, 0U);
        }
    }
    __syncthreads();

    if (sIsLast != 0)
    {
        uint64_t const flagOff
            = static_cast<uint64_t>(flagsByteBase) + static_cast<uint64_t>(parity * nranks + rank) * 4ULL;
        if (tid < nranks)
        {
            detail::stRelSysU32(reinterpret_cast<void*>(peersPtr[tid] + flagOff), epoch);
        }
        uint64_t const mineFlags
            = peersPtr[rank] + static_cast<uint64_t>(flagsByteBase) + static_cast<uint64_t>(parity * nranks) * 4ULL;
        if (tid < nranks)
        {
            void const* const addr = reinterpret_cast<void const*>(mineFlags + static_cast<uint64_t>(tid) * 4ULL);
            waitForAdpEpoch(addr, epoch, sleepNs, cudaRlx);
            auto const* const mineI64 = reinterpret_cast<int64_t const*>(peersPtr[rank]);
            countsPtr[tid] = static_cast<int32_t>(mineI64[slotBase + static_cast<int64_t>(tid) * slotI64]);
        }
        __syncthreads();
        if (tid == 0)
        {
            detail::stRelGpuU32(statePtr, nextAdpEpoch(epoch));
        }
    }
#endif
}

// ============================================================================
// Kernel 2b: Multi-CTA division-free snapshot copy for gather_hashes=True
//   Grid: (ceil(maxCount / 8), numLayers, nranks), Block: 256 (8 warps = 8 tokens/CTA).
// ============================================================================
__launch_bounds__(256, 4) __global__ void adpHashGatherCopyKernel(int64_t* __restrict__ gatheredPtr,
    int32_t const* __restrict__ countsPtr, int32_t const* __restrict__ statePtr, uint64_t const* __restrict__ peersPtr,
    int32_t maxCount, int32_t rank, int32_t nranks, int32_t numLayers, int32_t capacity, int32_t heads)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    int const r = static_cast<int>(blockIdx.z);
    int const layer = static_cast<int>(blockIdx.y);
    int const warpId = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const t = static_cast<int>(blockIdx.x) * 8 + warpId;
    if (t >= countsPtr[r])
    {
        return;
    }
    uint32_t const epoch = prevAdpEpoch(detail::ldAcqGpuU32(statePtr));
    int64_t const slotI64 = 1 + static_cast<int64_t>(numLayers) * capacity * heads;
    int64_t const slotBase = static_cast<int64_t>(epoch & 1U) * nranks * slotI64;
    int64_t const* const srcRow = reinterpret_cast<int64_t const*>(peersPtr[rank]) + slotBase
        + static_cast<int64_t>(r) * slotI64 + 1 + (static_cast<int64_t>(layer) * capacity + t) * heads;
    int64_t* const dstRow = gatheredPtr + ((static_cast<int64_t>(r) * numLayers + layer) * maxCount + t) * heads;
    for (int h = lane; h < heads; h += 32)
    {
        dstRow[h] = srcRow[h];
    }
#endif
}

// ============================================================================
// Kernel 3: SM103 Single-CTA Receive Wait
// ============================================================================
__launch_bounds__(32, 1) __global__
    void adpReceiveWaitKernel(int32_t const* __restrict__ statePtr, uint64_t const* __restrict__ peersPtr,
        int64_t flagsByteBase, int32_t rank, int32_t nranks, int32_t sleepNs, bool cudaRlx)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    int const tid = threadIdx.x;
    if (tid >= nranks)
    {
        return;
    }
    uint32_t const stateEpoch = detail::ldAcqGpuU32(statePtr);
    uint32_t const epoch = prevAdpEpoch(stateEpoch);
    uint64_t const addr = peersPtr[rank] + static_cast<uint64_t>(flagsByteBase) + static_cast<uint64_t>(tid) * 4ULL;
    waitForAdpEpoch(reinterpret_cast<void const*>(addr), epoch, sleepNs, cudaRlx);
#endif
}

// ============================================================================
// Kernel 4: SM103 320-thread 1-Ahead L2-Prefetch Fused EngramGate + Collapse + Norm
//   Supports optional deferred mhcPost, optional BF16/MXFP8 output, dynamic validRows <= B,
//   and optional multimodal tokenMask (image tokens receive zero Engram delta).
//   Maintains 30-40 warps/SM occupancy while reducing Engram gate dots in Triton's exact
//   4-warp (128-lane, stride-1024) float2 binary-tree order.
// ============================================================================
constexpr int kPackedBytes = kEngramFoldSlots * kEngramHiddenSize / 2;
constexpr int kScaleBytes = kEngramFoldSlots * kEngramHiddenSize / kEngramFoldBlockSize * 2;
constexpr int kFoldBytes = kPackedBytes + kScaleBytes + kEngramHiddenSize * 2;

#if !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
using FoldBarrier = cuda::barrier<cuda::thread_scope_block>;

__device__ __forceinline__ void loadFoldInputs(
    uint8_t* dst, uint8_t const* packed, __nv_bfloat16 const* scales, __nv_bfloat16 const* shared)
{
    __shared__ __align__(8) uint64_t storage;
    auto& ready = *reinterpret_cast<FoldBarrier*>(&storage);
    // Only the issuing lane waits on the transactions. The CTA joins it at the coefficient barrier.
    init(&ready, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto copy = [&](uint8_t* out, void const* in, int bytes)
    { cuda::device::memcpy_async_tx(out, static_cast<uint8_t const*>(in), cuda::aligned_size_t<16>(bytes), ready); };
    copy(dst, packed, kPackedBytes);
    copy(dst + kPackedBytes, scales, kScaleBytes);
    copy(dst + kPackedBytes + kScaleBytes, shared, kEngramHiddenSize * 2);
    ready.wait(cuda::device::barrier_arrive_tx(ready, 1, kFoldBytes));
}

// The wire stores two E2M1 values per byte and one BF16 maximum per 16 values.
// Round the six-slot sum to BF16 before the separate shared-expert addition.
__device__ __forceinline__ uint4 foldExperts(uint8_t const* data, int col, unsigned valid)
{
    auto const* scales = reinterpret_cast<__nv_bfloat16 const*>(data + kPackedBytes);
    auto const* shared = reinterpret_cast<__nv_bfloat16 const*>(data + kPackedBytes + kScaleBytes);
    float2 sum[4]{};
#pragma unroll
    for (int slot = 0; slot < kEngramFoldSlots; ++slot)
    {
        int const offset = slot * kEngramHiddenSize + col;
        uint32_t const word = *reinterpret_cast<uint32_t const*>(data + offset / 2);
        float const scale = (valid & (1U << slot))
            ? __fmul_rn(__bfloat162float(scales[offset / kEngramFoldBlockSize]), 1.F / kEngramE2m1Max)
            : 0.F;
        uint32_t pairs[4];
        asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %4;"
            "cvt.rn.bf16x2.e2m1x2 %0, a; cvt.rn.bf16x2.e2m1x2 %1, b;"
            "cvt.rn.bf16x2.e2m1x2 %2, c; cvt.rn.bf16x2.e2m1x2 %3, d; }"
            : "=r"(pairs[0]), "=r"(pairs[1]), "=r"(pairs[2]), "=r"(pairs[3])
            : "r"(word));
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float2 const x = detail::bf2U32ToF2(pairs[j]);
            sum[j] = __fadd2_rn(sum[j], __fmul2_rn(x, make_float2(scale, scale)));
        }
    }
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        float2 const routed = detail::bf2U32ToF2(detail::f2ToBf2U32(sum[j]));
        float2 const sh = detail::bf2U32ToF2(reinterpret_cast<uint32_t const*>(shared + col)[j]);
        out[j] = detail::f2ToBf2U32(addF2(sh, routed));
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}
#endif

template <bool kHasPost, bool kStoreBf16, bool kStoreFp8, bool kFold = false>
__launch_bounds__(320, kHasPost ? 3 : 4) __global__ void fusedEngramGateCollapseNorm1AheadKernel(
    __nv_bfloat16 const* __restrict__ xPrev, __nv_bfloat16 const* __restrict__ hiddenIn,
    float const* __restrict__ postMixPrev, float const* __restrict__ combMixPrev, __nv_bfloat16 const* __restrict__ kv,
    float const* __restrict__ gateNormProd, float const* __restrict__ preMix,
    __nv_bfloat16 const* __restrict__ normWeight, __nv_bfloat16* __restrict__ residualOut,
    __nv_bfloat16* __restrict__ yBf16, uint8_t* __restrict__ yFp8, uint8_t* __restrict__ yTiledSf,
    uint8_t const* __restrict__ tokenMask, int32_t batchSize, int32_t validRows, float engramEps, float normEps,
    uint8_t const* packed, __nv_bfloat16 const* scales, int64_t const* experts, int32_t numExperts)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    int const tok = blockIdx.x;
    int const tid = threadIdx.x; // 0..319 (10 warps)
    int const warpId = tid >> 5;
    int const lane = tid & 31;

    if (tok >= batchSize)
    {
        if constexpr (kStoreFp8)
        {
            if (tid < kEngramSfCols)
            {
                yTiledSf[sfOffset128x4(tok, tid)] = 0U;
            }
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t sDyn[];
    uint4* const sHU4 = reinterpret_cast<uint4*>(sDyn); // [4][640] = 40,960 B
    // [5 chunks][6 DotTripletF2 floats][128 Triton lanes] = 15,360 B (bank-conflict-free float stores/loads).
    float* const sChunk = reinterpret_cast<float*>(sDyn + kFusedSmemHBytes);
    __shared__ float sPost[kEngramHcMult];
    __shared__ float sComb[kEngramHcMult][kEngramHcMult];
    __shared__ float sPre[kEngramHcMult];
    __shared__ float sRed[10][12];
    __shared__ float sGate[kEngramHcMult];
    __shared__ float sLiRstd;
    __shared__ int32_t sDoEngram;

    if (tid == 0)
    {
        bool const active = (tok < validRows) && (kv != nullptr) && (tokenMask == nullptr || tokenMask[tok] != 0U);
        sDoEngram = active ? 1 : 0;
    }
    if (tid < kEngramHcMult)
    {
        sPre[tid] = preMix[static_cast<int64_t>(tok) * kEngramHcMult + tid];
        if constexpr (kHasPost)
        {
            sPost[tid] = postMixPrev[static_cast<int64_t>(tok) * kEngramHcMult + tid];
        }
    }
    if constexpr (kHasPost)
    {
        if (tid < 16)
        {
            sComb[tid >> 2][tid & 3] = combMixPrev[static_cast<int64_t>(tok) * 16 + tid];
        }
    }
    int64_t const tokH = static_cast<int64_t>(tok) * kEngramHiddenSize;
    // Use the last warp for TMA while the first warp loads the coefficients.
    // The dot-product scratch is free until the post update completes.
    unsigned valid = 0;
    if constexpr (kFold)
    {
        if (tid == 319)
        {
            loadFoldInputs(sDyn + kFusedSmemHBytes, packed + static_cast<int64_t>(tok) * kPackedBytes,
                scales + static_cast<int64_t>(tok) * (kScaleBytes / 2), xPrev + tokH);
        }
        int64_t const id = lane < kEngramFoldSlots ? experts[tok * kEngramFoldSlots + lane] : -1;
        valid = __ballot_sync(0xFFFFFFFFU, id >= 0 && id < numExperts);
    }
    __syncthreads();

    // Phase 1A: Optional deferred mhcPost -> sHU4[4][640] + 1-ahead L2 prefetch of k0.
    if constexpr (kHasPost)
    {
        uint64_t const ef = detail::makeL2EvictFirstPolicy();
        __nv_bfloat16 const* const rp = hiddenIn + tokH * kEngramHcMult;
#pragma unroll 1
        for (int vc = 0; vc < 2; ++vc)
        {
            int const vecIdx = vc * 320 + tid;
            int const hOff = vecIdx * 8;
            uint4 const xRaw = kFold ? foldExperts(sDyn + kFusedSmemHBytes, hOff, valid)
                                     : detail::ldgU4L2EvictFirst(xPrev + tokH + hOff, ef);
            uint4 const r0 = detail::ldgU4L2EvictFirst(rp + 0 * kEngramHiddenSize + hOff, ef);
            uint4 const r1 = detail::ldgU4L2EvictFirst(rp + 1 * kEngramHiddenSize + hOff, ef);
            uint4 const r2 = detail::ldgU4L2EvictFirst(rp + 2 * kEngramHiddenSize + hOff, ef);
            uint4 const r3 = detail::ldgU4L2EvictFirst(rp + 3 * kEngramHiddenSize + hOff, ef);
            if (sDoEngram != 0 && (lane & 7) == 0)
            {
                detail::prefetchL2(kv + tokH * 5 + hOff);
            }
#pragma unroll 1
            for (int j = 0; j < kEngramHcMult; ++j)
            {
                float const pm = sPost[j];
                float const c0 = sComb[0][j];
                float const c1 = sComb[1][j];
                float const c2 = sComb[2][j];
                float const c3 = sComb[3][j];
                uint4 hj;
                hj.x = mhcPostWord(xRaw.x, r0.x, r1.x, r2.x, r3.x, pm, c0, c1, c2, c3);
                hj.y = mhcPostWord(xRaw.y, r0.y, r1.y, r2.y, r3.y, pm, c0, c1, c2, c3);
                hj.z = mhcPostWord(xRaw.z, r0.z, r1.z, r2.z, r3.z, pm, c0, c1, c2, c3);
                hj.w = mhcPostWord(xRaw.w, r0.w, r1.w, r2.w, r3.w, pm, c0, c1, c2, c3);
                sHU4[j * 640 + vecIdx] = hj;
            }
        }
        __syncthreads();
    }

    // Phase 1B: Engram key dot product with 1-ahead pipelined L2 prefetch (k_{j+1}, then v on j==3).
    // All 320 threads (= 5 chunks x 64 lanes x 2 halves) load coalesced 16B vectors and emit
    // per-(chunk, triton_lane) DotTripletF2 into sChunk; warps 0..3 then reduce in Triton's exact
    // ((c0 + c1) + (c2 + c3)) + c4 -> warp shfl(16..1) -> 4-warp order.
    if (sDoEngram != 0)
    {
        uint64_t const ef = detail::makeL2EvictFirstPolicy();
        __nv_bfloat16 const* const kvTok = kv + tokH * 5;
        __nv_bfloat16 const* const rp = hiddenIn + tokH * kEngramHcMult;
        int const chunk = tid >> 6; // 0..4
        int const sub = tid & 63;   // 0..63
#pragma unroll 1
        for (int j = 0; j < kEngramHcMult; ++j)
        {
            if ((lane & 7) == 0)
            {
                detail::prefetchL2(kvTok + (j + 1) * kEngramHiddenSize + (chunk * 128 + sub) * 8);
                detail::prefetchL2(kvTok + (j + 1) * kEngramHiddenSize + (chunk * 128 + 64 + sub) * 8);
            }
#pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                int const lt = half * 64 + sub;
                int const vecIdx = chunk * 128 + lt;
                int const hOff = vecIdx * 8;
                uint4 const hj = kHasPost ? sHU4[j * 640 + vecIdx]
                                          : detail::ldgU4L2EvictFirst(rp + j * kEngramHiddenSize + hOff, ef);
                if constexpr (!kHasPost)
                {
                    sHU4[j * 640 + vecIdx] = hj;
                }
                uint4 const kj = detail::ldgU4L2EvictFirst(kvTok + j * kEngramHiddenSize + hOff, ef);
                float4 const w0 = __ldg(reinterpret_cast<float4 const*>(gateNormProd + j * kEngramHiddenSize + hOff));
                float4 const w1
                    = __ldg(reinterpret_cast<float4 const*>(gateNormProd + j * kEngramHiddenSize + hOff + 4));
                DotTripletF2 const d = reduceDot8F2(hj, kj, w0, w1);
                int const base = chunk * (6 * 128) + lt;
                sChunk[base + 0 * 128] = d.h2.x;
                sChunk[base + 1 * 128] = d.h2.y;
                sChunk[base + 2 * 128] = d.k2.x;
                sChunk[base + 3 * 128] = d.k2.y;
                sChunk[base + 4 * 128] = d.dot.x;
                sChunk[base + 5 * 128] = d.dot.y;
            }
            __syncthreads();
            if (tid < 128)
            {
                auto loadC = [&](int c) -> DotTripletF2
                {
                    int const base = c * (6 * 128) + tid;
                    return {
                        make_float2(sChunk[base + 0 * 128], sChunk[base + 1 * 128]),
                        make_float2(sChunk[base + 2 * 128], sChunk[base + 3 * 128]),
                        make_float2(sChunk[base + 4 * 128], sChunk[base + 5 * 128]),
                    };
                };
                DotTripletF2 const a0 = addTripletF2(loadC(0), loadC(1));
                DotTripletF2 const a1 = addTripletF2(loadC(2), loadC(3));
                DotTripletF2 const totF2 = addTripletF2(addTripletF2(a0, a1), addTritonMaskedPadChunk(loadC(4)));
                float sh2 = __fadd_rn(totF2.h2.x, totF2.h2.y);
                float sk2 = __fadd_rn(totF2.k2.x, totF2.k2.y);
                float sd = __fadd_rn(totF2.dot.x, totF2.dot.y);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    sh2 = __fadd_rn(sh2, __shfl_xor_sync(0xFFFFFFFFU, sh2, off));
                    sk2 = __fadd_rn(sk2, __shfl_xor_sync(0xFFFFFFFFU, sk2, off));
                    sd = __fadd_rn(sd, __shfl_xor_sync(0xFFFFFFFFU, sd, off));
                }
                if (lane == 0)
                {
                    sRed[warpId][j] = sh2;
                    sRed[warpId][4 + j] = sk2;
                    sRed[warpId][8 + j] = sd;
                }
            }
            __syncthreads();
        }
        if (tid < kEngramHcMult)
        {
            float const th = reduceWarp4(sRed, tid);
            float const tk = reduceWarp4(sRed, 4 + tid);
            float const td = reduceWarp4(sRed, 8 + tid);
            sGate[tid] = computeGateScalar(th, tk, td, engramEps);
        }
        __syncthreads();
    }
    else if constexpr (!kHasPost)
    {
        uint64_t const ef = detail::makeL2EvictFirstPolicy();
        __nv_bfloat16 const* const rp = hiddenIn + tokH * kEngramHcMult;
#pragma unroll 1
        for (int j = 0; j < kEngramHcMult; ++j)
        {
#pragma unroll 1
            for (int vc = 0; vc < 2; ++vc)
            {
                int const vecIdx = vc * 320 + tid;
                int const hOff = vecIdx * 8;
                sHU4[j * 640 + vecIdx] = detail::ldgU4L2EvictFirst(rp + j * kEngramHiddenSize + hOff, ef);
            }
        }
    }

    // Phase 2: Gate + L2evict residual store + mHC collapse -> sHU4[0..639].
    float liSumSq = 0.0F;
    {
        uint64_t const ef = detail::makeL2EvictFirstPolicy();
        __nv_bfloat16* const rcTok = residualOut + tokH * kEngramHcMult;
        __nv_bfloat16 const* const vTok = (sDoEngram != 0) ? (kv + tokH * 5 + 4 * kEngramHiddenSize) : nullptr;
#pragma unroll 1
        for (int vc = 0; vc < 2; ++vc)
        {
            int const vecIdx = vc * 320 + tid;
            int const hOff = vecIdx * 8;
            uint4 const vRaw
                = (sDoEngram != 0) ? detail::ldgU4L2EvictFirst(vTok + hOff, ef) : make_uint4(0U, 0U, 0U, 0U);
            float c0x = 0.0F;
            float c0y = 0.0F;
            float c1x = 0.0F;
            float c1y = 0.0F;
            float c2x = 0.0F;
            float c2y = 0.0F;
            float c3x = 0.0F;
            float c3y = 0.0F;
#pragma unroll 1
            for (int j = 0; j < kEngramHcMult; ++j)
            {
                uint4 hj = sHU4[j * 640 + vecIdx];
                if (sDoEngram != 0)
                {
                    float const gj = sGate[j];
                    hj.x = addGateWord(hj.x, vRaw.x, gj);
                    hj.y = addGateWord(hj.y, vRaw.y, gj);
                    hj.z = addGateWord(hj.z, vRaw.z, gj);
                    hj.w = addGateWord(hj.w, vRaw.w, gj);
                }
                detail::stgU4L2EvictFirst(rcTok + j * kEngramHiddenSize + hOff, hj, ef);
                float const pv = sPre[j];
                float2 const h0 = detail::bf2U32ToF2(hj.x);
                c0x = fmaf(pv, h0.x, c0x);
                c0y = fmaf(pv, h0.y, c0y);
                float2 const h1 = detail::bf2U32ToF2(hj.y);
                c1x = fmaf(pv, h1.x, c1x);
                c1y = fmaf(pv, h1.y, c1y);
                float2 const h2 = detail::bf2U32ToF2(hj.z);
                c2x = fmaf(pv, h2.x, c2x);
                c2y = fmaf(pv, h2.y, c2y);
                float2 const h3 = detail::bf2U32ToF2(hj.w);
                c3x = fmaf(pv, h3.x, c3x);
                c3y = fmaf(pv, h3.y, c3y);
            }
            uint4 liCur;
            liCur.x = detail::f2ToBf2U32(make_float2(c0x, c0y));
            liCur.y = detail::f2ToBf2U32(make_float2(c1x, c1y));
            liCur.z = detail::f2ToBf2U32(make_float2(c2x, c2y));
            liCur.w = detail::f2ToBf2U32(make_float2(c3x, c3y));
            sHU4[vecIdx] = liCur;
            liSumSq += collapsedSumSquares(liCur);
        }
    }

    // Phase 3: RMSNorm rstd.
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        liSumSq += __shfl_xor_sync(0xFFFFFFFFU, liSumSq, off);
    }
    if (lane == 0)
    {
        sRed[warpId][0] = liSumSq;
    }
    __syncthreads();
    if (tid == 0)
    {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < 10; ++w)
        {
            tot += sRed[w][0];
        }
        sLiRstd = rsqrtf(tot * kInvHidden + normEps);
    }
    __syncthreads();
    float const rstd = sLiRstd;

    // Phase 4: RMSNorm + optional BF16 + optional MXFP8 (coalesced u32 SF store).
#pragma unroll 1
    for (int vc = 0; vc < 2; ++vc)
    {
        int const vecIdx = vc * 320 + tid;
        int const hOff = vecIdx * 8;
        uint4 const liCur = sHU4[vecIdx];
        uint4 const nw = __ldg(reinterpret_cast<uint4 const*>(normWeight + hOff));
        float2 const l0 = detail::bf2U32ToF2(liCur.x);
        float2 const n0 = detail::bf2U32ToF2(nw.x);
        float2 const l1 = detail::bf2U32ToF2(liCur.y);
        float2 const n1 = detail::bf2U32ToF2(nw.y);
        float2 const l2 = detail::bf2U32ToF2(liCur.z);
        float2 const n2 = detail::bf2U32ToF2(nw.z);
        float2 const l3 = detail::bf2U32ToF2(liCur.w);
        float2 const n3 = detail::bf2U32ToF2(nw.w);
        uint32_t const yw0 = detail::f2ToBf2U32(make_float2(l0.x * rstd * n0.x, l0.y * rstd * n0.y));
        uint32_t const yw1 = detail::f2ToBf2U32(make_float2(l1.x * rstd * n1.x, l1.y * rstd * n1.y));
        uint32_t const yw2 = detail::f2ToBf2U32(make_float2(l2.x * rstd * n2.x, l2.y * rstd * n2.y));
        uint32_t const yw3 = detail::f2ToBf2U32(make_float2(l3.x * rstd * n3.x, l3.y * rstd * n3.y));
        if constexpr (kStoreBf16)
        {
            *reinterpret_cast<uint4*>(yBf16 + tokH + hOff) = make_uint4(yw0, yw1, yw2, yw3);
        }
        if constexpr (kStoreFp8)
        {
            float2 const q0 = detail::bf2U32ToF2(yw0);
            float2 const q1 = detail::bf2U32ToF2(yw1);
            float2 const q2 = detail::bf2U32ToF2(yw2);
            float2 const q3 = detail::bf2U32ToF2(yw3);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y))),
                fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q3.x), fabsf(q3.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
            float rcp;
            uint32_t const e0 = static_cast<uint32_t>(amaxToUe8m0(amax, rcp));
            uint2 qPacked;
            qPacked.x = packE4m3x4(q0.x * rcp, q0.y * rcp, q1.x * rcp, q1.y * rcp);
            qPacked.y = packE4m3x4(q2.x * rcp, q2.y * rcp, q3.x * rcp, q3.y * rcp);
            *reinterpret_cast<uint2*>(yFp8 + tokH + hOff) = qPacked;
            uint32_t const e1 = __shfl_down_sync(0xFFFFFFFFU, e0, 4);
            uint32_t const e2 = __shfl_down_sync(0xFFFFFFFFU, e0, 8);
            uint32_t const e3 = __shfl_down_sync(0xFFFFFFFFU, e0, 12);
            if ((lane & 15) == 0)
            {
                *reinterpret_cast<uint32_t*>(yTiledSf + sfOffset128x4(tok, hOff >> 5))
                    = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            }
        }
    }
#endif
}

// ============================================================================
// Kernel 5: SM103 128-thread Standalone Engram Gate
//   Bitwise identical to Triton 3.9.0's 4-warp sm_103a PRECOMPUTED_WEIGHT specialization
//   (add_residual=True, HC=4, DIM=5120): each thread owns 5 x 8 BF16 elements strided by 1024 cols.
// ============================================================================
#if !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
template <bool kAddResidual, bool kCluster = false, bool kPost = false, bool kUsePdl = false>
__device__ __forceinline__ void gateHead(__nv_bfloat16 const* hiddenPtr, __nv_bfloat16 const* kvPtr,
    float const* weightProdPtr, __nv_bfloat16* outputPtr, float eps, int32_t hcMult, uint4* gated = nullptr,
    FusedEngramGateCollapseNormParams const* p = nullptr)
{
    int const row = blockIdx.x;
    int const token = row / hcMult;
    int const head = row - token * hcMult;
    int const tid = threadIdx.x; // 0..127 (4 warps)
    int const warpId = tid >> 5;
    int const lane = tid & 31;

    __nv_bfloat16 const* const hRow = hiddenPtr + static_cast<int64_t>(row) * kEngramHiddenSize;
    __nv_bfloat16 const* const kRow = kvPtr + (static_cast<int64_t>(token) * (hcMult + 1) + head) * kEngramHiddenSize;
    __nv_bfloat16 const* const vRow = kvPtr + (static_cast<int64_t>(token) * (hcMult + 1) + hcMult) * kEngramHiddenSize;
    float const* const wRow = weightProdPtr + static_cast<int64_t>(head) * kEngramHiddenSize;
    __nv_bfloat16* const oRow = outputPtr + static_cast<int64_t>(row) * kEngramHiddenSize;

    float4 const w0First = __ldg(reinterpret_cast<float4 const*>(wRow + tid * 8));
    float4 const w1First = __ldg(reinterpret_cast<float4 const*>(wRow + tid * 8 + 4));
    // Only the constant weights can be prefetched before the producer finishes.
    if constexpr (kUsePdl)
    {
        cudaGridDependencySynchronize();
    }
    uint64_t const ef = detail::makeL2EvictFirstPolicy();

    // Load the entire row before writing it. Only the non-post path supports in-place output.
    uint4 hArr[5];
#pragma unroll
    for (int vc = 0; vc < 5; ++vc)
    {
        int const col = vc * 1024 + tid * 8;
        if constexpr (kPost)
        {
            auto const* r = hiddenPtr + token * kEngramHcMult * kEngramHiddenSize + col;
            uint4 const x = detail::ldgU4L2EvictFirst(p->xPrev + token * kEngramHiddenSize + col, ef);
            uint4 const a = detail::ldgU4L2EvictFirst(r, ef);
            uint4 const b = detail::ldgU4L2EvictFirst(r + kEngramHiddenSize, ef);
            uint4 const c = detail::ldgU4L2EvictFirst(r + 2 * kEngramHiddenSize, ef);
            uint4 const d = detail::ldgU4L2EvictFirst(r + 3 * kEngramHiddenSize, ef);
            float const pm = p->postMixPrev[row];
            auto const* cm = p->combMixPrev + token * kEngramHcMult * kEngramHcMult + head;
            auto post = [&](uint32_t xu, uint32_t word0, uint32_t word1, uint32_t word2, uint32_t word3)
            { return mhcPostWord(xu, word0, word1, word2, word3, pm, cm[0], cm[4], cm[8], cm[12]); };
            hArr[vc] = make_uint4(post(x.x, a.x, b.x, c.x, d.x), post(x.y, a.y, b.y, c.y, d.y),
                post(x.z, a.z, b.z, c.z, d.z), post(x.w, a.w, b.w, c.w, d.w));
        }
        else
        {
            hArr[vc] = detail::ldgU4L2EvictFirst(hRow + col, ef);
        }
    }

    auto reduceKeyChunk = [&](int vc) -> DotTripletF2
    {
        int const col = vc * 1024 + tid * 8;
        float4 const w0 = (vc == 0) ? w0First : __ldg(reinterpret_cast<float4 const*>(wRow + col));
        float4 const w1 = (vc == 0) ? w1First : __ldg(reinterpret_cast<float4 const*>(wRow + col + 4));
        uint4 const k4 = detail::ldgU4L2EvictFirst(kRow + col, ef);
        if ((lane & 7) == 0)
        {
            detail::prefetchL2(vRow + col);
        }
        return reduceDot8F2(hArr[vc], k4, w0, w1);
    };
    // Exact Triton binary-tree order ((c0 + c1) + (c2 + c3)) + (c4 + masked_pad_0) with minimal live registers.
    DotTripletF2 const a0 = addTripletF2(reduceKeyChunk(0), reduceKeyChunk(1));
    DotTripletF2 const a1 = addTripletF2(reduceKeyChunk(2), reduceKeyChunk(3));
    DotTripletF2 const totF2 = addTripletF2(addTripletF2(a0, a1), addTritonMaskedPadChunk(reduceKeyChunk(4)));
    float sh2 = __fadd_rn(totF2.h2.x, totF2.h2.y);
    float sk2 = __fadd_rn(totF2.k2.x, totF2.k2.y);
    float sd = __fadd_rn(totF2.dot.x, totF2.dot.y);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        sh2 = __fadd_rn(sh2, __shfl_xor_sync(0xFFFFFFFFU, sh2, off));
        sk2 = __fadd_rn(sk2, __shfl_xor_sync(0xFFFFFFFFU, sk2, off));
        sd = __fadd_rn(sd, __shfl_xor_sync(0xFFFFFFFFU, sd, off));
    }

    __shared__ float sH2[4];
    __shared__ float sK2[4];
    __shared__ float sDot[4];
    __shared__ float sGate;
    if (lane == 0)
    {
        sH2[warpId] = sh2;
        sK2[warpId] = sk2;
        sDot[warpId] = sd;
    }
    __syncthreads();

    if (warpId == 0 && lane == 0)
    {
        float const bh = __fadd_rn(__fadd_rn(sH2[0], sH2[2]), __fadd_rn(sH2[1], sH2[3]));
        float const bk = __fadd_rn(__fadd_rn(sK2[0], sK2[2]), __fadd_rn(sK2[1], sK2[3]));
        float const bd = __fadd_rn(__fadd_rn(sDot[0], sDot[2]), __fadd_rn(sDot[1], sDot[3]));
        sGate = computeGateScalar(bh, bk, bd, eps);
    }
    __syncthreads();
    float const gate = sGate;

#pragma unroll
    for (int vc = 0; vc < 5; ++vc)
    {
        int const col = vc * 1024 + tid * 8;
        uint4 const v4 = detail::ldgU4L2EvictFirst(vRow + col, ef);
        uint4 o4;
        if constexpr (kAddResidual)
        {
            o4.x = addGateWord(hArr[vc].x, v4.x, gate);
            o4.y = addGateWord(hArr[vc].y, v4.y, gate);
            o4.z = addGateWord(hArr[vc].z, v4.z, gate);
            o4.w = addGateWord(hArr[vc].w, v4.w, gate);
        }
        else
        {
            float2 const vf0 = detail::bf2U32ToF2(v4.x);
            float2 const vf1 = detail::bf2U32ToF2(v4.y);
            float2 const vf2 = detail::bf2U32ToF2(v4.z);
            float2 const vf3 = detail::bf2U32ToF2(v4.w);
            o4.x = detail::f2ToBf2U32(make_float2(__fmul_rn(gate, vf0.x), __fmul_rn(gate, vf0.y)));
            o4.y = detail::f2ToBf2U32(make_float2(__fmul_rn(gate, vf1.x), __fmul_rn(gate, vf1.y)));
            o4.z = detail::f2ToBf2U32(make_float2(__fmul_rn(gate, vf2.x), __fmul_rn(gate, vf2.y)));
            o4.w = detail::f2ToBf2U32(make_float2(__fmul_rn(gate, vf3.x), __fmul_rn(gate, vf3.y)));
        }
        detail::stgU4L2EvictFirst(oRow + col, o4, ef);
        if constexpr (kCluster)
        {
            gated[col / 8] = o4;
        }
    }
}
#endif

// Each CTA computes one head. The first ten warps reproduce the two 320-vector
// passes of the full-size kernel, including the order of the RMS reduction.
template <bool kPost>
__global__ void engramLlSm103Kernel(FusedEngramGateCollapseNormParams p)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    auto cluster = cooperative_groups::this_cluster();
    __shared__ uint4 gated[640];
    __shared__ float sums[10];
    __shared__ float rstd;
    gateHead<true, true, kPost>(p.hiddenIn, p.kv, p.gateNormProd, p.residualOut, p.engramEps, kEngramHcMult, gated, &p);
    cluster.sync();
    int const token = blockIdx.x / kEngramHcMult;
    int const tid = cluster.block_rank() * 128 + threadIdx.x;
    uint4 collapsed[2];
    if (tid < 320)
    {
        float ss = 0.F;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            float2 acc[4]{};
#pragma unroll
            for (int h = 0; h < kEngramHcMult; ++h)
            {
                uint4 const v = cluster.map_shared_rank(gated, h)[i * 320 + tid];
                uint32_t const words[]{v.x, v.y, v.z, v.w};
                float const scale = p.preMix[token * kEngramHcMult + h];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    float2 const pair = detail::bf2U32ToF2(words[j]);
                    acc[j].x = fmaf(scale, pair.x, acc[j].x);
                    acc[j].y = fmaf(scale, pair.y, acc[j].y);
                }
            }
            uint4 const v = make_uint4(detail::f2ToBf2U32(acc[0]), detail::f2ToBf2U32(acc[1]),
                detail::f2ToBf2U32(acc[2]), detail::f2ToBf2U32(acc[3]));
            collapsed[i] = v;
            ss += collapsedSumSquares(v);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            ss += __shfl_xor_sync(0xFFFFFFFFU, ss, off);
        }
        if ((tid & 31) == 0)
        {
            cluster.map_shared_rank(sums, 0)[tid / 32] = ss;
        }
    }
    cluster.sync();
    if (tid == 0)
    {
        float total = 0.F;
#pragma unroll
        for (int w = 0; w < 10; ++w)
        {
            total += sums[w];
        }
        rstd = rsqrtf(total * kInvHidden + p.normEps);
    }
    cluster.sync();
    if (tid < 320)
    {
        float const inv = *cluster.map_shared_rank(&rstd, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            int const offset = token * 640 + i * 320 + tid;
            uint4 const w = reinterpret_cast<uint4 const*>(p.normWeight)[i * 320 + tid];
            uint4 const v = collapsed[i];
            auto norm = [inv](uint32_t x, uint32_t weight)
            {
                float2 const a = detail::bf2U32ToF2(x);
                float2 const b = detail::bf2U32ToF2(weight);
                return detail::f2ToBf2U32(make_float2(a.x * inv * b.x, a.y * inv * b.y));
            };
            reinterpret_cast<uint4*>(p.yBf16)[offset]
                = make_uint4(norm(v.x, w.x), norm(v.y, w.y), norm(v.z, w.z), norm(v.w, w.w));
        }
    }
    // CTA 0 must keep its shared rstd alive until all peer reads finish.
    cluster.sync();
#endif
}

template <bool kAddResidual, bool kUsePdl>
__launch_bounds__(128, 5) __global__
    void engramGateSm103Kernel(__nv_bfloat16 const* hiddenPtr, __nv_bfloat16 const* __restrict__ kvPtr,
        float const* __restrict__ weightProdPtr, __nv_bfloat16* outputPtr, float eps, int32_t hcMult)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    gateHead<kAddResidual, false, false, kUsePdl>(hiddenPtr, kvPtr, weightProdPtr, outputPtr, eps, hcMult);
    if constexpr (kUsePdl)
    {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <bool kHasPost, bool kStoreBf16, bool kStoreFp8, bool kFold = false>
void launchFused1Ahead(FusedEngramGateCollapseNormParams const& p, int grid, cudaStream_t stream)
{
    constexpr int kBytes = kFold ? kFusedSmemHBytes + kFoldBytes : kFusedSmemTotalBytes;
    auto* const kernel = &fusedEngramGateCollapseNorm1AheadKernel<kHasPost, kStoreBf16, kStoreFp8, kFold>;
    static std::atomic<uint64_t> sConfiguredDevices{0};
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    uint64_t const bit = (device >= 0 && device < kMaxTrackedDevices) ? (uint64_t{1} << device) : 0ULL;
    if (bit == 0ULL || (sConfiguredDevices.load(std::memory_order_acquire) & bit) == 0ULL)
    {
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
        if (bit != 0ULL)
        {
            sConfiguredDevices.fetch_or(bit, std::memory_order_release);
        }
    }
    kernel<<<grid, 320, kBytes, stream>>>(p.xPrev, p.hiddenIn, p.postMixPrev, p.combMixPrev, p.kv, p.gateNormProd,
        p.preMix, p.normWeight, p.residualOut, p.yBf16, p.yFp8, p.yTiledSf, p.tokenMask, p.batchSize, p.validRows,
        p.engramEps, p.normEps, p.packed, p.scales, p.experts, p.numExperts);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

template <bool kAddResidual, bool kUsePdl>
void launchEngramGateImpl(EngramGateParams const& p, cudaStream_t stream)
{
    int const grid = p.numTokens * p.hcMult;
    if constexpr (kUsePdl)
    {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned int>(grid), 1U, 1U);
        cfg.blockDim = dim3(128U, 1U, 1U);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, engramGateSm103Kernel<kAddResidual, true>, p.hidden, p.kv, p.weightProd, p.output, p.eps, p.hcMult));
    }
    else
    {
        engramGateSm103Kernel<kAddResidual, false>
            <<<grid, 128, 0, stream>>>(p.hidden, p.kv, p.weightProd, p.output, p.eps, p.hcMult);
        TLLM_CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

bool isSm103Supported()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    // Zero-initialized: 0 = unprobed, 1 = supported, -1 = unsupported.
    static std::atomic<int8_t> sCached[kMaxTrackedDevices]{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
    {
        static_cast<void>(cudaGetLastError());
        return false;
    }
    bool const trackable = (device >= 0 && device < kMaxTrackedDevices);
    if (trackable)
    {
        int8_t const cached = sCached[device].load(std::memory_order_acquire);
        if (cached != 0)
        {
            return cached > 0;
        }
    }
    bool supported = false;
    if (common::getSMVersion() == 103)
    {
        cudaFuncAttributes attributes{};
        cudaError_t const status = cudaFuncGetAttributes(&attributes, adpReceiveWaitKernel);
        if (status == cudaSuccess)
        {
            supported = true;
        }
        else
        {
            static_cast<void>(cudaGetLastError());
        }
    }
    if (trackable)
    {
        sCached[device].store(supported ? 1 : -1, std::memory_order_release);
    }
    return supported;
#endif
}

void runAdpHashExchange(AdpHashExchangeParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 Engram ADP hash exchange requires SM103");
    TLLM_CHECK_WITH_INFO(params.nranks > 0 && params.nranks <= 32, "ADP hash exchange supports 1..32 ranks");
    TLLM_CHECK_WITH_INFO(params.grid > 0, "ADP hash exchange requires positive grid");
    adpHashExchangeKernel<<<params.grid, 256, 0, stream>>>(params.h0, params.h1, params.stride0, params.stride1,
        params.counts, params.state, params.ticket, params.peers, params.flagsByteBase, params.count, params.rank,
        params.nranks, params.numLayers, params.capacity, params.heads, params.sleepNs, params.cudaRlx);
    TLLM_CUDA_CHECK(cudaGetLastError());
    if (params.gathered != nullptr && params.maxCount > 0)
    {
        dim3 const gatherGrid(static_cast<unsigned>((params.maxCount + 7) / 8), static_cast<unsigned>(params.numLayers),
            static_cast<unsigned>(params.nranks));
        adpHashGatherCopyKernel<<<gatherGrid, 256, 0, stream>>>(params.gathered, params.counts, params.state,
            params.peers, params.maxCount, params.rank, params.nranks, params.numLayers, params.capacity, params.heads);
        TLLM_CUDA_CHECK(cudaGetLastError());
    }
}

void runAdpOwnerPush(AdpOwnerPushParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 Engram ADP owner push requires SM103");
    TLLM_CHECK_WITH_INFO(params.dim == 128 || params.dim == 256, "ADP owner push supports dim 128 or 256");
    TLLM_CHECK_WITH_INFO(params.nranks > 0 && params.nranks <= 32, "ADP owner push supports 1..32 ranks");
    if (params.numRows <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(params.grid > 0, "ADP owner push requires positive grid");

#define LAUNCH_ADP_PUSH(DIM_V, RPT_V, FP4_V)                                                                           \
    adpOwnerPushV256Kernel<1024, DIM_V, RPT_V, FP4_V><<<params.grid, 1024, 0, stream>>>(params.weight, params.scale,   \
        params.offsets, params.counts, params.state, params.ticket, params.peers, params.rowsByteBase,                 \
        params.flagsByteBase, params.maxCount, params.numRows, params.rank, params.nranks, params.layer,               \
        params.numLayers, params.capacity, params.heads, params.localHeads, params.headStart, params.cudaRlx)

    if (params.dim == 256)
    {
        if (params.mxfp4)
        {
            if (params.rpt == 2)
            {
                LAUNCH_ADP_PUSH(256, 2, true);
            }
            else
            {
                LAUNCH_ADP_PUSH(256, 4, true);
            }
        }
        else
        {
            LAUNCH_ADP_PUSH(256, 4, false);
        }
    }
    else
    {
        if (params.mxfp4)
        {
            if (params.rpt == 2)
            {
                LAUNCH_ADP_PUSH(128, 2, true);
            }
            else
            {
                LAUNCH_ADP_PUSH(128, 4, true);
            }
        }
        else
        {
            LAUNCH_ADP_PUSH(128, 4, false);
        }
    }
#undef LAUNCH_ADP_PUSH
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runAdpReceiveWait(AdpReceiveWaitParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 Engram ADP receive wait requires SM103");
    TLLM_CHECK_WITH_INFO(params.nranks > 0 && params.nranks <= 32, "ADP receive wait supports 1..32 ranks");
    adpReceiveWaitKernel<<<1, 32, 0, stream>>>(
        params.state, params.peers, params.flagsByteBase, params.rank, params.nranks, params.sleepNs, params.cudaRlx);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runFusedEngramGateCollapseNorm(FusedEngramGateCollapseNormParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 fused Engram gate/collapse/norm requires SM103");
    if (params.batchSize == 0)
    {
        return;
    }
    bool const hasPost = params.xPrev != nullptr;
    bool const storeBf16 = params.yBf16 != nullptr;
    bool const storeFp8 = params.yFp8 != nullptr;
    TLLM_CHECK_WITH_INFO(storeBf16 || storeFp8, "Fused Engram gate/collapse/norm requires yBf16 or yFp8");
    int const grid = storeFp8 ? (((params.batchSize + 127) / 128) * 128) : params.batchSize;

    if (params.packed != nullptr)
    {
        if (storeBf16 && storeFp8)
        {
            launchFused1Ahead<true, true, true, true>(params, grid, stream);
        }
        else if (storeFp8)
        {
            launchFused1Ahead<true, false, true, true>(params, grid, stream);
        }
        else
        {
            launchFused1Ahead<true, true, false, true>(params, grid, stream);
        }
        return;
    }
    if (params.batchSize <= 8 && params.validRows == params.batchSize && params.kv != nullptr
        && params.tokenMask == nullptr && !storeFp8)
    {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {kEngramHcMult, 1, 1};
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(params.batchSize * kEngramHcMult);
        cfg.blockDim = dim3(128);
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        auto* const kernel = hasPost ? engramLlSm103Kernel<true> : engramLlSm103Kernel<false>;
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, params));
        return;
    }

    if (hasPost)
    {
        if (storeBf16 && storeFp8)
        {
            launchFused1Ahead<true, true, true>(params, grid, stream);
        }
        else if (!storeBf16 && storeFp8)
        {
            launchFused1Ahead<true, false, true>(params, grid, stream);
        }
        else
        {
            launchFused1Ahead<true, true, false>(params, grid, stream);
        }
    }
    else
    {
        if (storeBf16 && storeFp8)
        {
            launchFused1Ahead<false, true, true>(params, grid, stream);
        }
        else if (!storeBf16 && storeFp8)
        {
            launchFused1Ahead<false, false, true>(params, grid, stream);
        }
        else
        {
            launchFused1Ahead<false, true, false>(params, grid, stream);
        }
    }
}

void runEngramGate(EngramGateParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 Engram gate requires SM103");
    if (params.numTokens == 0)
    {
        return;
    }
    if (params.addResidual && params.usePdl)
    {
        launchEngramGateImpl<true, true>(params, stream);
    }
    else if (params.addResidual && !params.usePdl)
    {
        launchEngramGateImpl<true, false>(params, stream);
    }
    else if (!params.addResidual && params.usePdl)
    {
        launchEngramGateImpl<false, true>(params, stream);
    }
    else
    {
        launchEngramGateImpl<false, false>(params, stream);
    }
}

} // namespace kernels::engram

TRTLLM_NAMESPACE_END
