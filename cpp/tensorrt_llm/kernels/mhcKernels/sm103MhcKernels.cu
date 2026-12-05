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

#include <array>
#include <atomic>
#include <cstdint>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103
{

namespace
{

using namespace detail;

constexpr int kMult = 4;
constexpr int kMixes = 24;
constexpr int kPart = 25;
constexpr int kMaxDevices = 32;

#if !defined(PLACEHOLDER_KERNELS)

// Lock-free per-kernel, per-device attribute configuration guard (0 ns steady-state host overhead).
// Non-type template parameter kFn guarantees every distinct kernel instantiation owns its own atomic mask.
template <auto kFn, int kCluster, size_t kSmemBytes>
void configureClusterAttrOnce()
{
    static std::atomic<uint32_t> sConfiguredMask{0u};
    int const dev = common::getDevice();
    uint32_t const bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit != 0u && (sConfiguredMask.load(std::memory_order_acquire) & bit) != 0u)
    {
        return;
    }
    if constexpr (kSmemBytes > 48 * 1024)
    {
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<void const*>(kFn),
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)));
    }
    if constexpr (kCluster > 1 && kCluster != 2 && kCluster != 4 && kCluster != 8)
    {
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<void const*>(kFn), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    if (bit != 0u)
    {
        sConfiguredMask.fetch_or(bit, std::memory_order_release);
    }
}

// ============================================================================
// 1. Unified Hardware-Cluster DSMEM MMA + Sinkhorn mHC Coefficient Kernel
//    Merges Low-Latency (M<=24) and Multi-Cluster (M<=128) kernels.
//    When kWeightIsBf16 == false, reads FP32 weight directly and splits each
//    weight into 3 exact BF16 parts in registers (full 24-bit FP32 accuracy,
//    zero weight precision loss).
// ============================================================================

__device__ __forceinline__ void sqAccU32(float& sq, uint32_t w)
{
    float const lo = bf16x2Lo(w);
    float const hi = bf16x2Hi(w);
    sq = fmaFtz(lo, lo, sq);
    sq = fmaFtz(hi, hi, sq);
}

__device__ __forceinline__ void splitF32PairTo3Bf16(float x, float y, uint32_t& p0, uint32_t& p1, uint32_t& p2)
{
    p0 = packBf16x2(x, y);
    float const rx1 = x - bf16x2Lo(p0);
    float const ry1 = y - bf16x2Hi(p0);
    p1 = packBf16x2(rx1, ry1);
    float const rx2 = rx1 - bf16x2Lo(p1);
    float const ry2 = ry1 - bf16x2Hi(p1);
    p2 = packBf16x2(rx2, ry2);
}

template <int kKTotal, int kFixedSinkhornIters>
__device__ __forceinline__ void runTokenTailChunk(int tid, int mLocal, int mOff, float const* __restrict__ sSum,
    float const* __restrict__ sHc, float* __restrict__ preOut, float* __restrict__ postOut, float* __restrict__ combOut,
    int sinkhornIters, float rmsEps, float hcEps, float sinkhornEps, float postMult)
{
    int const token = tid >> 2;
    int const r = tid & 3;
    bool const valid = (token < mLocal);
    int const tc = valid ? token : 0;
    int const b = tc * kPart;

    float const yPre = sSum[b + r];
    float const yPost = sSum[b + kMult + r];
    float yComb[4];
    float baseComb[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        yComb[k] = sSum[b + 2 * kMult + 4 * r + k];
        baseComb[k] = sHc[2 * kMult + 4 * r + k];
    }
    float const rstd = rsqrtApproxFtz(addFtz(rmsEps, divFtz(sSum[b + kMixes], static_cast<float>(kKTotal))));
    float const pre = addFtz(hcEps, sigmoidOfExp(expFtzNeg(fmaFtz(sHc[kMixes], mulFtz(rstd, yPre), sHc[r]))));
    float const post
        = mulFtz(postMult, sigmoidOfExp(expFtzNeg(fmaFtz(sHc[kMixes + 1], mulFtz(rstd, yPost), sHc[kMult + r]))));
    int const gtok = mOff + tc;
    if (valid)
    {
        preOut[gtok * 4 + r] = pre;
        postOut[gtok * 4 + r] = post;
    }

    float c[4];
    float e[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        c[k] = fmaFtz(sHc[kMixes + 2], mulFtz(rstd, yComb[k]), baseComb[k]);
    }
    float const rowMax = maxFtz(maxFtz(c[0], c[1]), maxFtz(c[2], c[3]));
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        e[k] = expFtzPos(subFtz(c[k], rowMax));
    }
    float const inv = rcpApproxFtz(addFtz(addFtz(addFtz(e[0], e[1]), e[2]), e[3]));
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        c[k] = fmaFtz(inv, e[k], sinkhornEps);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        float const t1 = addFtz(c[k], __shfl_xor_sync(0xFFFFFFFFu, c[k], 1));
        float const t2 = addFtz(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 2));
        c[k] = mulFtz(rcpApproxFtz(addFtz(sinkhornEps, t2)), c[k]);
    }

    auto stepIter = [&]()
    {
        float const rinv = rcpApproxFtz(addFtz(sinkhornEps, addFtz(addFtz(addFtz(c[0], c[1]), c[2]), c[3])));
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            c[k] = mulFtz(rinv, c[k]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float const t1 = addFtz(c[k], __shfl_xor_sync(0xFFFFFFFFu, c[k], 1));
            float const t2 = addFtz(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 2));
            c[k] = mulFtz(rcpApproxFtz(addFtz(sinkhornEps, t2)), c[k]);
        }
    };

    if constexpr (kFixedSinkhornIters > 0)
    {
#pragma unroll
        for (int it = 0; it < kFixedSinkhornIters - 1; ++it)
        {
            stepIter();
        }
    }
    else
    {
        for (int it = 0; it < sinkhornIters - 1; ++it)
        {
            stepIter();
        }
    }

    if (valid)
    {
        float* dst = combOut + (gtok * 4 + r) * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            dst[k] = c[k];
        }
    }
}

// kWeightMode: 0 = FP32 [24, K] (on-the-fly 3-part split),
//              1 = BF16 [24, K] (single part),
//              3 = pre-split exact 3x BF16 [3, 24, K] (full FP32 precision, coalesced 256-bit loads, 0 spill).
template <int kHidden, int kMChunk, int kCluster, int kWarps, int kWeightMode, bool kWeightL2Normal>
__global__ void __launch_bounds__(kWarps * 32, 1) mhcCoefClusterSm103Kernel(__nv_bfloat16 const* __restrict__ residual,
    void const* __restrict__ weight, float const* __restrict__ scale, float const* __restrict__ base,
    float* __restrict__ preOut, float* __restrict__ postOut, float* __restrict__ combOut, int M, int sinkhornIters,
    float rmsEps, float hcEps, float sinkhornEps, float postMult, int usePdl, int releaseAfterWait)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kKTotal = kMult * kHidden;
    constexpr int kThreads = kWarps * 32;
    constexpr int kMTiles = (kMChunk + 15) / 16;
    constexpr int kNsMax = kMChunk * kPart;
    constexpr int kNsPad = (kNsMax + 3) & ~3;
    constexpr int kKPerCta = kKTotal / kCluster;
    constexpr int kKPerWarp = kKPerCta / kWarps;
    constexpr int kNumChunks = kKPerWarp / 64;
    static_assert(kKTotal % (kCluster * kWarps * 64) == 0, "K must divide evenly across cluster and warps");

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const r = lane >> 2;
    int const q = lane & 3;
    uint32_t const cta = clusterRank();
    int const clusId = static_cast<int>(blockIdx.x) / kCluster;
    int const mOff = clusId * kMChunk;
    int const mLocal = min(kMChunk, max(0, M - mOff));
    int const ns = mLocal * kPart;

    extern __shared__ float smem[];
    float* sHc = smem;
    float* sWred = sHc + 32;
    float* sCta = sWred + kWarps * kNsPad;
    float* sClus = sCta + kNsPad;

    // Split-phase relaxed cluster rendezvous: arrive before PDL wait and the MMA loop so all CTAs
    // confirm startup concurrently with compute before any peer CTA writes to CTA 0's shared memory.
    clusterArriveRelaxed();

    if (tid < kMixes)
    {
        sHc[tid] = __ldg(base + tid);
    }
    else if (tid < kMixes + 3)
    {
        sHc[tid] = __ldg(scale + (tid - kMixes));
    }

    if (usePdl != 0)
    {
        pdlWait();
        if (releaseAfterWait != 0)
        {
            pdlLaunch();
        }
    }
    if (mLocal <= 0)
    {
        clusterWait();
        return;
    }

    float accHi[kMTiles][3][4];
    float accLo[kWeightMode == 0 ? kMTiles : 1][3][4];
    float sqLo[kMTiles];
    float sqHi[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
    {
        sqLo[mt] = 0.0f;
        sqHi[mt] = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 3; ++nt)
        {
#pragma unroll
            for (int v = 0; v < 4; ++v)
            {
                accHi[mt][nt][v] = 0.0f;
                if constexpr (kWeightMode == 0)
                {
                    accLo[mt][nt][v] = 0.0f;
                }
            }
        }
    }

    int const kWarp0 = static_cast<int>(cta) * kKPerCta + warp * kKPerWarp;
    uint64_t const ef = l2EvictFirst();

#pragma unroll
    for (int ch = 0; ch < kNumChunks; ++ch)
    {
        int const k0 = kWarp0 + ch * 64 + q * 16;

        U32x8 actLo[kMTiles];
        U32x8 ahi[kMTiles];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt)
        {
            int const ml = mt * 16 + r;
            int const mh = ml + 8;
            actLo[mt] = {};
            ahi[mt] = {};
            if (ml < mLocal)
            {
                actLo[mt] = ldgV8(residual + static_cast<int64_t>(mOff + ml) * kKTotal + k0);
#pragma unroll
                for (int u = 0; u < 8; ++u)
                {
                    sqAccU32(sqLo[mt], actLo[mt].w[u]);
                }
            }
            if constexpr (kMChunk > 8)
            {
                if (mh < mLocal)
                {
                    ahi[mt] = ldgV8(residual + static_cast<int64_t>(mOff + mh) * kKTotal + k0);
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                    {
                        sqAccU32(sqHi[mt], ahi[mt].w[u]);
                    }
                }
            }
        }

        if constexpr (kWeightMode == 1)
        {
            auto const* wBf16 = reinterpret_cast<__nv_bfloat16 const*>(weight);
            U32x8 b[3];
#pragma unroll
            for (int nt = 0; nt < 3; ++nt)
            {
                void const* wPtr = wBf16 + static_cast<int64_t>(nt * 8 + r) * kKTotal + k0;
                b[nt] = kWeightL2Normal ? ldgV8Nc(wPtr) : ldgV8NcL2(wPtr, ef);
            }
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt)
            {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    uint32_t const a0 = actLo[mt].w[2 * s];
                    uint32_t const a1 = ahi[mt].w[2 * s];
                    uint32_t const a2 = actLo[mt].w[2 * s + 1];
                    uint32_t const a3 = ahi[mt].w[2 * s + 1];
#pragma unroll
                    for (int nt = 0; nt < 3; ++nt)
                    {
                        mmaM16N8K16Bf16(accHi[mt][nt][0], accHi[mt][nt][1], accHi[mt][nt][2], accHi[mt][nt][3], a0, a1,
                            a2, a3, b[nt].w[2 * s], b[nt].w[2 * s + 1]);
                    }
                }
            }
        }
        else if constexpr (kWeightMode == 3)
        {
            // Pre-split exact 3-part BF16 [3, 24, K] stored smallest-to-largest or accumulated
            // p=2 -> p=1 -> p=0 into a single register accumulator array (0 spills, 100% coalesced
            // 256-bit loads, full 24-bit FP32 accuracy).
            auto const* wBf16 = reinterpret_cast<__nv_bfloat16 const*>(weight);
            constexpr int64_t kPartStride = static_cast<int64_t>(kMixes) * kKTotal;
#pragma unroll
            for (int p = 2; p >= 0; --p)
            {
                __nv_bfloat16 const* wPart = wBf16 + static_cast<int64_t>(p) * kPartStride;
                U32x8 b[3];
#pragma unroll
                for (int nt = 0; nt < 3; ++nt)
                {
                    void const* wPtr = wPart + static_cast<int64_t>(nt * 8 + r) * kKTotal + k0;
                    b[nt] = kWeightL2Normal ? ldgV8Nc(wPtr) : ldgV8NcL2(wPtr, ef);
                }
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt)
                {
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        uint32_t const a0 = actLo[mt].w[2 * s];
                        uint32_t const a1 = ahi[mt].w[2 * s];
                        uint32_t const a2 = actLo[mt].w[2 * s + 1];
                        uint32_t const a3 = ahi[mt].w[2 * s + 1];
#pragma unroll
                        for (int nt = 0; nt < 3; ++nt)
                        {
                            mmaM16N8K16Bf16(accHi[mt][nt][0], accHi[mt][nt][1], accHi[mt][nt][2], accHi[mt][nt][3], a0,
                                a1, a2, a3, b[nt].w[2 * s], b[nt].w[2 * s + 1]);
                        }
                    }
                }
            }
        }
        else
        {
            auto const* wF32 = reinterpret_cast<float const*>(weight);
#pragma unroll
            for (int nt = 0; nt < 3; ++nt)
            {
                float const* wRow = wF32 + static_cast<int64_t>(nt * 8 + r) * kKTotal + k0;
                U32x8 const raw0 = kWeightL2Normal ? ldgV8Nc(wRow) : ldgV8NcL2(wRow, ef);
                U32x8 const raw1 = kWeightL2Normal ? ldgV8Nc(wRow + 8) : ldgV8NcL2(wRow + 8, ef);

                uint32_t bp0[8];
                uint32_t bp1[8];
                uint32_t bp2[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    splitF32PairTo3Bf16(
                        __uint_as_float(raw0.w[2 * i]), __uint_as_float(raw0.w[2 * i + 1]), bp0[i], bp1[i], bp2[i]);
                    splitF32PairTo3Bf16(__uint_as_float(raw1.w[2 * i]), __uint_as_float(raw1.w[2 * i + 1]), bp0[4 + i],
                        bp1[4 + i], bp2[4 + i]);
                }

#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt)
                {
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        uint32_t const a0 = actLo[mt].w[2 * s];
                        uint32_t const a1 = ahi[mt].w[2 * s];
                        uint32_t const a2 = actLo[mt].w[2 * s + 1];
                        uint32_t const a3 = ahi[mt].w[2 * s + 1];
                        mmaM16N8K16Bf16(accHi[mt][nt][0], accHi[mt][nt][1], accHi[mt][nt][2], accHi[mt][nt][3], a0, a1,
                            a2, a3, bp0[2 * s], bp0[2 * s + 1]);
                        mmaM16N8K16Bf16(accLo[mt][nt][0], accLo[mt][nt][1], accLo[mt][nt][2], accLo[mt][nt][3], a0, a1,
                            a2, a3, bp1[2 * s], bp1[2 * s + 1]);
                        mmaM16N8K16Bf16(accLo[mt][nt][0], accLo[mt][nt][1], accLo[mt][nt][2], accLo[mt][nt][3], a0, a1,
                            a2, a3, bp2[2 * s], bp2[2 * s + 1]);
                    }
                }
            }
        }
    }

    float* wdst = sWred + warp * kNsPad;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
    {
        int const ml = mt * 16 + r;
        int const mh = ml + 8;
        float sl = addFtz(sqLo[mt], __shfl_xor_sync(0xFFFFFFFFu, sqLo[mt], 1));
        sl = addFtz(sl, __shfl_xor_sync(0xFFFFFFFFu, sl, 2));
        if (ml < mLocal)
        {
#pragma unroll
            for (int nt = 0; nt < 3; ++nt)
            {
                float const v0 = (kWeightMode == 0) ? addFtz(accHi[mt][nt][0], accLo[mt][nt][0]) : accHi[mt][nt][0];
                float const v1 = (kWeightMode == 0) ? addFtz(accHi[mt][nt][1], accLo[mt][nt][1]) : accHi[mt][nt][1];
                wdst[ml * kPart + nt * 8 + 2 * q] = v0;
                wdst[ml * kPart + nt * 8 + 2 * q + 1] = v1;
            }
            if (q == 0)
            {
                wdst[ml * kPart + kMixes] = sl;
            }
        }
        if constexpr (kMChunk > 8)
        {
            float sh = addFtz(sqHi[mt], __shfl_xor_sync(0xFFFFFFFFu, sqHi[mt], 1));
            sh = addFtz(sh, __shfl_xor_sync(0xFFFFFFFFu, sh, 2));
            if (mh < mLocal)
            {
#pragma unroll
                for (int nt = 0; nt < 3; ++nt)
                {
                    float const v2 = (kWeightMode == 0) ? addFtz(accHi[mt][nt][2], accLo[mt][nt][2]) : accHi[mt][nt][2];
                    float const v3 = (kWeightMode == 0) ? addFtz(accHi[mt][nt][3], accLo[mt][nt][3]) : accHi[mt][nt][3];
                    wdst[mh * kPart + nt * 8 + 2 * q] = v2;
                    wdst[mh * kPart + nt * 8 + 2 * q + 1] = v3;
                }
                if (q == 0)
                {
                    wdst[mh * kPart + kMixes] = sh;
                }
            }
        }
    }
    __syncthreads();
    clusterWait();

    uint32_t const clusBase = cvtaShared(sClus);
    uint32_t const cta0Dst = mapaSharedCluster(clusBase + cta * kNsPad * sizeof(float), 0u);
    for (int idx = tid; idx < ns; idx += kThreads)
    {
        float sum = sWred[idx];
#pragma unroll
        for (int w = 1; w < kWarps; ++w)
        {
            sum = addFtz(sum, sWred[w * kNsPad + idx]);
        }
        if (cta == 0u)
        {
            sClus[idx] = sum;
        }
        else
        {
            stSharedClusterF32(cta0Dst + idx * sizeof(float), sum);
        }
    }

    clusterArrive();
    clusterWait();

    if (cta == 0u)
    {
        for (int idx = tid; idx < ns; idx += kThreads)
        {
            float total = sClus[idx];
#pragma unroll
            for (int c = 1; c < kCluster; ++c)
            {
                total = addFtz(total, sClus[c * kNsPad + idx]);
            }
            sCta[idx] = total;
        }
        __syncthreads();
        if (tid < ((mLocal + 7) / 8) * 32)
        {
            if (sinkhornIters == 20)
            {
                runTokenTailChunk<kKTotal, 20>(
                    tid, mLocal, mOff, sCta, sHc, preOut, postOut, combOut, 20, rmsEps, hcEps, sinkhornEps, postMult);
            }
            else
            {
                runTokenTailChunk<kKTotal, 0>(tid, mLocal, mOff, sCta, sHc, preOut, postOut, combOut, sinkhornIters,
                    rmsEps, hcEps, sinkhornEps, postMult);
            }
        }
    }
#else
    static_cast<void>(residual);
    static_cast<void>(weight);
    static_cast<void>(scale);
    static_cast<void>(base);
    static_cast<void>(preOut);
    static_cast<void>(postOut);
    static_cast<void>(combOut);
    static_cast<void>(M);
    static_cast<void>(sinkhornIters);
    static_cast<void>(rmsEps);
    static_cast<void>(hcEps);
    static_cast<void>(sinkhornEps);
    static_cast<void>(postMult);
    static_cast<void>(usePdl);
    static_cast<void>(releaseAfterWait);
#endif
}

template <int kHidden, int kMChunk, int kCluster, int kWarps, int kWeightMode, bool kWeightL2Normal>
void launchMhcCoefTyped(__nv_bfloat16 const* residual, void const* weight, float const* scale, float const* base,
    float* preOut, float* postOut, float* combOut, int M, int sinkhornIters, float rmsEps, float hcEps,
    float sinkhornEps, float postMult, bool usePdl, bool releaseAfterWait, cudaStream_t stream)
{
    constexpr int kNsPad = (kMChunk * kPart + 3) & ~3;
    constexpr size_t kSmem = (32 + (kWarps + 1 + kCluster) * kNsPad) * sizeof(float);
    constexpr auto kFn = &mhcCoefClusterSm103Kernel<kHidden, kMChunk, kCluster, kWarps, kWeightMode, kWeightL2Normal>;
    configureClusterAttrOnce<kFn, kCluster, kSmem>();

    int const nClusters = (M + kMChunk - 1) / kMChunk;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(nClusters * kCluster), 1, 1);
    cfg.blockDim = dim3(static_cast<unsigned>(kWarps * 32), 1, 1);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    int nattrs = 0;
    attrs[nattrs].id = cudaLaunchAttributeClusterDimension;
    attrs[nattrs].val.clusterDim.x = static_cast<unsigned>(kCluster);
    attrs[nattrs].val.clusterDim.y = 1;
    attrs[nattrs].val.clusterDim.z = 1;
    ++nattrs;
    if (usePdl)
    {
        attrs[nattrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[nattrs].val.programmaticStreamSerializationAllowed = 1;
        ++nattrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = nattrs;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kFn, residual, weight, scale, base, preOut, postOut, combOut, M,
        sinkhornIters, rmsEps, hcEps, sinkhornEps, postMult, usePdl ? 1 : 0, releaseAfterWait ? 1 : 0));
}

template <int kHidden, int kWarps, int kWeightMode>
void dispatchMhcCoefByM(__nv_bfloat16 const* residual, void const* weight, float const* scale, float const* base,
    float* preOut, float* postOut, float* combOut, int M, int sinkhornIters, float rmsEps, float hcEps,
    float sinkhornEps, float postMult, bool usePdl, bool releaseAfterWait, cudaStream_t stream)
{
    if (M <= 8)
    {
        launchMhcCoefTyped<kHidden, 8, 16, kWarps, kWeightMode, false>(residual, weight, scale, base, preOut, postOut,
            combOut, M, sinkhornIters, rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
    }
    else if (M <= 16)
    {
        launchMhcCoefTyped<kHidden, 16, 16, kWarps, kWeightMode, false>(residual, weight, scale, base, preOut, postOut,
            combOut, M, sinkhornIters, rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
    }
    else if (M < 64)
    {
        launchMhcCoefTyped<kHidden, 16, 16, kWarps, kWeightMode, true>(residual, weight, scale, base, preOut, postOut,
            combOut, M, sinkhornIters, rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
    }
    else
    {
        launchMhcCoefTyped<kHidden, 32, 16, kWarps, kWeightMode, true>(residual, weight, scale, base, preOut, postOut,
            combOut, M, sinkhornIters, rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
    }
}

// ============================================================================
// 2. Unified SM103 PostCollapseNorm + Hardware-Cluster (C=5/4/3/2) + PostMoE Fold
//    Merges plain_cluster, postmoe_fold_c5, k816_pcn, mhc80_pcn, and pcn_fp4.
// ============================================================================

struct PcnKernelArgs
{
    uint8_t const* xPtr;
    uint8_t const* resPtr;
    float const* postPtr;
    float const* combPtr;
    float const* prePtr;
    uint8_t const* wPtr;
    uint8_t* resOutPtr;
    uint8_t* outPtr;
    uint8_t* qPtr;
    uint8_t* sfPtr;
    float const* nvfp4ScalePtr;
    float* sqOutPtr;
    uint8_t const* foldRowsPtr;
    uint16_t const* foldSfPtr;
    float const* foldScoresPtr;
    uint8_t const* foldIdxPtr;
    int64_t planeRowBytes;
    int64_t planeKBytes;
    int64_t sfRowElems;
    int64_t sfKElems;
    int64_t idxRowElems;
    int64_t pf0Addr;
    int64_t pf0Bytes;
    int64_t pf1Addr;
    int64_t pf1Bytes;
    float normEps;
    int32_t foldMode;
    int32_t foldTopk;
    int32_t foldNumExperts;
    int32_t foldHasScores;
    int32_t foldIdxI32;
    int32_t quantMode;
    int32_t resAfterWait;
};

template <int kHidden>
__device__ __forceinline__ void storeMxfp8Vec8(int tok, int vi, uint4 yv, uint8_t* qPtr, uint8_t* sfPtr)
{
    float const f0 = bf16x2Lo(yv.x);
    float const f1 = bf16x2Hi(yv.x);
    float const f2 = bf16x2Lo(yv.y);
    float const f3 = bf16x2Hi(yv.y);
    float const f4 = bf16x2Lo(yv.z);
    float const f5 = bf16x2Hi(yv.z);
    float const f6 = bf16x2Lo(yv.w);
    float const f7 = bf16x2Hi(yv.w);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint32_t sfU32 = 0u;
    float const os = mxfp8ScaleInv(amax, sfU32);
    uint32_t const w0 = packE4m3x4Scaled(f0, f1, f2, f3, os);
    uint32_t const w1 = packE4m3x4Scaled(f4, f5, f6, f7, os);
    stgV2(qPtr + static_cast<int64_t>(tok) * kHidden + static_cast<int64_t>(vi) * 8LL, w0, w1);
    if ((vi & 3) == 0)
    {
        sfPtr[sfOffset128x4(tok, vi >> 2, kHidden / 32)] = static_cast<uint8_t>(sfU32 & 0xFFu);
    }
}

template <int kHidden>
__device__ __forceinline__ void storeNvfp4LinearVec8(
    int tok, int vi, uint4 yv, uint8_t* qPtr, uint8_t* sfPtr, float const* scalePtr)
{
    float const f0 = bf16x2Lo(yv.x), f1 = bf16x2Hi(yv.x);
    float const f2 = bf16x2Lo(yv.y), f3 = bf16x2Hi(yv.y);
    float const f4 = bf16x2Lo(yv.z), f5 = bf16x2Hi(yv.z);
    float const f6 = bf16x2Lo(yv.w), f7 = bf16x2Hi(yv.w);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    float const globalScale = __ldg(scalePtr);
    float const rcp6 = rcpApproxFtz(6.0f);
    float const rcpGs = rcpApproxFtz(globalScale);
    uint32_t const sf = f32ToE4m3U8(__fmul_rn(globalScale, __fmul_rn(amax, rcp6)));
    float const invSc = (__float_as_uint(amax) != 0u) ? rcpApproxFtz(__fmul_rn(e4m3U8ToF32(sf), rcpGs)) : 0.0f;
    uint32_t const q = packE2m1x8(__fmul_rn(f0, invSc), __fmul_rn(f1, invSc), __fmul_rn(f2, invSc),
        __fmul_rn(f3, invSc), __fmul_rn(f4, invSc), __fmul_rn(f5, invSc), __fmul_rn(f6, invSc), __fmul_rn(f7, invSc));
    *reinterpret_cast<uint32_t*>(qPtr + static_cast<int64_t>(tok) * (kHidden / 2) + static_cast<int64_t>(vi) * 4LL) = q;
    if ((vi & 1) == 0)
    {
        sfPtr[static_cast<int64_t>(tok) * (kHidden / 16) + (vi >> 1)] = static_cast<uint8_t>(sf & 0xFFu);
    }
}

template <int kHidden, int kCluster, int kBlockT, bool kHasFold, bool kOutSq, bool kUsePdl>
__global__ void __launch_bounds__(kBlockT, 2) mhcPcnClusterSm103Kernel(PcnKernelArgs const __grid_constant__ a)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kTotalVecs = kHidden / 8;
    constexpr int kNumWarps = kBlockT / 32;
    static_assert(kTotalVecs % 32 == 0, "kTotalVecs must be warp-aligned for safe shuffle reduction");

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const tok = static_cast<int>(blockIdx.x) / kCluster;
    uint32_t const cta = clusterRank();
    int const gtid = static_cast<int>(cta) * kBlockT + tid;
    bool const active = (kCluster * kBlockT == kTotalVecs) || (gtid < kTotalVecs);

    // Split-phase relaxed cluster rendezvous: confirm all peer CTAs have started before any peer
    // DSMEM broadcast while hiding arrival latency behind loads and compute.
    clusterArriveRelaxed();

    if (tid < 32 && (a.pf0Bytes > 0 || a.pf1Bytes > 0))
    {
        prefetchL2Slice(static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), lane, a.pf0Addr, a.pf0Bytes);
        prefetchL2Slice(static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), lane, a.pf1Addr, a.pf1Bytes);
    }

    uint64_t const polFirst = l2EvictFirst();
    uint64_t const polLast = l2EvictLast();
    int64_t const colByte = static_cast<int64_t>(gtid) * 16LL;
    int64_t const tokHBytes = static_cast<int64_t>(tok) * (kHidden * 2LL);
    int64_t const tokResBytes = static_cast<int64_t>(tok) * (kMult * kHidden * 2LL);
    uint8_t const* rbase = a.resPtr + tokResBytes + colByte;

    uint4 rv0{};
    uint4 rv1{};
    uint4 rv2{};
    uint4 rv3{};
    if (active && a.resAfterWait == 0)
    {
        rv0 = ldgV4NcL2(rbase + 0 * (kHidden * 2LL), polFirst);
        rv1 = ldgV4NcL2(rbase + 1 * (kHidden * 2LL), polFirst);
        rv2 = ldgV4NcL2(rbase + 2 * (kHidden * 2LL), polFirst);
        rv3 = ldgV4NcL2(rbase + 3 * (kHidden * 2LL), polFirst);
    }
    uint4 w0{};
    if (active)
    {
        w0 = ldgV4Nc(a.wPtr + colByte);
    }

    // Tie non-volatile streaming base pointers to `pdlWait()` via zero-cost SSA
    // barriers so frontend scheduling cannot hoist post-wait `ldgV4Na` loads above
    // `ACQBULK`, while keeping the BF16 fold loop free to pipeline across experts.
    uint8_t const* xPtrAfterWait = a.xPtr;
    uint8_t const* foldRowsAfterWait = a.foldRowsPtr;
    uint8_t const* rbaseAfterWait = rbase;
    if constexpr (kUsePdl)
    {
        pdlWait();
        xPtrAfterWait = pdlDepend(xPtrAfterWait);
        foldRowsAfterWait = pdlDepend(foldRowsAfterWait);
        rbaseAfterWait = pdlDepend(rbaseAfterWait);
    }

    float4 const pre4 = ldgF4(a.prePtr + static_cast<int64_t>(tok) * 4);
    float4 const post4 = ldgF4(a.postPtr + static_cast<int64_t>(tok) * 4);

    if (active && a.resAfterWait != 0)
    {
        rv0 = ldgV4Na(rbaseAfterWait + 0 * (kHidden * 2LL));
        rv1 = ldgV4Na(rbaseAfterWait + 1 * (kHidden * 2LL));
        rv2 = ldgV4Na(rbaseAfterWait + 2 * (kHidden * 2LL));
        rv3 = ldgV4Na(rbaseAfterWait + 3 * (kHidden * 2LL));
    }

    uint32_t validMask = 0xFFFFFFFFu;
    if constexpr (kHasFold)
    {
        if (a.foldMode != static_cast<int32_t>(PostCollapseFoldMode::kSharedAdd) && a.foldNumExperts > 0)
        {
            bool laneOk = false;
            if (lane < a.foldTopk)
            {
                if (a.foldIdxI32 != 0)
                {
                    int32_t const ex = reinterpret_cast<int32_t const*>(
                        a.foldIdxPtr)[static_cast<int64_t>(tok) * a.idxRowElems + lane];
                    laneOk = (static_cast<uint32_t>(ex) < static_cast<uint32_t>(a.foldNumExperts));
                }
                else
                {
                    int64_t const ex = reinterpret_cast<int64_t const*>(
                        a.foldIdxPtr)[static_cast<int64_t>(tok) * a.idxRowElems + lane];
                    laneOk = (static_cast<uint64_t>(ex) < static_cast<uint64_t>(a.foldNumExperts));
                }
            }
            validMask = __ballot_sync(0xFFFFFFFFu, laneOk);
        }
    }

    float resSq = 0.0f;
    float sumSq = 0.0f;
    uint4 lv{};

    if (active)
    {
        uint4 xv{};
        if constexpr (!kHasFold)
        {
            xv = ldgV4Na(xPtrAfterWait + tokHBytes + colByte);
        }
        else
        {
            uint4 const sh = ldgV4Na(xPtrAfterWait + tokHBytes + colByte);
            if (a.foldMode == static_cast<int32_t>(PostCollapseFoldMode::kSharedAdd))
            {
                uint4 const x2 = ldgV4Na(foldRowsAfterWait + tokHBytes + colByte);
                xv.x = packBf16x2(__fadd_rn(bf16x2Lo(sh.x), bf16x2Lo(x2.x)), __fadd_rn(bf16x2Hi(sh.x), bf16x2Hi(x2.x)));
                xv.y = packBf16x2(__fadd_rn(bf16x2Lo(sh.y), bf16x2Lo(x2.y)), __fadd_rn(bf16x2Hi(sh.y), bf16x2Hi(x2.y)));
                xv.z = packBf16x2(__fadd_rn(bf16x2Lo(sh.z), bf16x2Lo(x2.z)), __fadd_rn(bf16x2Hi(sh.z), bf16x2Hi(x2.z)));
                xv.w = packBf16x2(__fadd_rn(bf16x2Lo(sh.w), bf16x2Lo(x2.w)), __fadd_rn(bf16x2Hi(sh.w), bf16x2Hi(x2.w)));
            }
            else
            {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                uint8_t const* pbase = foldRowsAfterWait + static_cast<int64_t>(tok) * a.planeRowBytes + colByte;
                float const* scRow = a.foldScoresPtr + static_cast<int64_t>(tok) * a.foldTopk;
                for (int k = 0; k < a.foldTopk; ++k)
                {
                    if ((a.foldNumExperts <= 0) || ((validMask >> k) & 1u))
                    {
                        uint4 const rw = ldgV4Na(pbase + static_cast<int64_t>(k) * a.planeKBytes);
                        if (a.foldHasScores != 0)
                        {
                            float const sc = __ldg(scRow + k);
                            s0 = __fmaf_rn(bf16x2Lo(rw.x), sc, s0);
                            s1 = __fmaf_rn(bf16x2Hi(rw.x), sc, s1);
                            s2 = __fmaf_rn(bf16x2Lo(rw.y), sc, s2);
                            s3 = __fmaf_rn(bf16x2Hi(rw.y), sc, s3);
                            s4 = __fmaf_rn(bf16x2Lo(rw.z), sc, s4);
                            s5 = __fmaf_rn(bf16x2Hi(rw.z), sc, s5);
                            s6 = __fmaf_rn(bf16x2Lo(rw.w), sc, s6);
                            s7 = __fmaf_rn(bf16x2Hi(rw.w), sc, s7);
                        }
                        else
                        {
                            s0 = __fadd_rn(s0, bf16x2Lo(rw.x));
                            s1 = __fadd_rn(s1, bf16x2Hi(rw.x));
                            s2 = __fadd_rn(s2, bf16x2Lo(rw.y));
                            s3 = __fadd_rn(s3, bf16x2Hi(rw.y));
                            s4 = __fadd_rn(s4, bf16x2Lo(rw.z));
                            s5 = __fadd_rn(s5, bf16x2Hi(rw.z));
                            s6 = __fadd_rn(s6, bf16x2Lo(rw.w));
                            s7 = __fadd_rn(s7, bf16x2Hi(rw.w));
                        }
                    }
                }
                if (a.foldMode == static_cast<int32_t>(PostCollapseFoldMode::kBf16Two))
                {
                    uint32_t const rx = packBf16x2(s0, s1);
                    uint32_t const ry = packBf16x2(s2, s3);
                    uint32_t const rz = packBf16x2(s4, s5);
                    uint32_t const rw = packBf16x2(s6, s7);
                    xv.x = packBf16x2(__fadd_rn(bf16x2Lo(sh.x), bf16x2Lo(rx)), __fadd_rn(bf16x2Hi(sh.x), bf16x2Hi(rx)));
                    xv.y = packBf16x2(__fadd_rn(bf16x2Lo(sh.y), bf16x2Lo(ry)), __fadd_rn(bf16x2Hi(sh.y), bf16x2Hi(ry)));
                    xv.z = packBf16x2(__fadd_rn(bf16x2Lo(sh.z), bf16x2Lo(rz)), __fadd_rn(bf16x2Hi(sh.z), bf16x2Hi(rz)));
                    xv.w = packBf16x2(__fadd_rn(bf16x2Lo(sh.w), bf16x2Lo(rw)), __fadd_rn(bf16x2Hi(sh.w), bf16x2Hi(rw)));
                }
                else
                {
                    xv.x = packBf16x2(__fadd_rn(s0, bf16x2Lo(sh.x)), __fadd_rn(s1, bf16x2Hi(sh.x)));
                    xv.y = packBf16x2(__fadd_rn(s2, bf16x2Lo(sh.y)), __fadd_rn(s3, bf16x2Hi(sh.y)));
                    xv.z = packBf16x2(__fadd_rn(s4, bf16x2Lo(sh.z)), __fadd_rn(s5, bf16x2Hi(sh.z)));
                    xv.w = packBf16x2(__fadd_rn(s6, bf16x2Lo(sh.w)), __fadd_rn(s7, bf16x2Hi(sh.w)));
                }
            }
        }

        // Burst-load all 16 combine weights as 4 coherent 128-bit `float4` vectors
        // rather than 16 scalar loads across `doStream(0..3)` to avoid per-stream stalls.
        float const* cbase = a.combPtr + static_cast<int64_t>(tok) * 16;
        float4 const comb0 = ldgF4(cbase + 0);
        float4 const comb1 = ldgF4(cbase + 4);
        float4 const comb2 = ldgF4(cbase + 8);
        float4 const comb3 = ldgF4(cbase + 12);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        auto doStream = [&](int j, float pj, float prj, float c0, float c1, float c2, float c3)
        {
            auto calc = [&](uint32_t xw, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t
            {
                float lo = __fmul_rn(pj, bf16x2Lo(xw));
                float hi = __fmul_rn(pj, bf16x2Hi(xw));
                lo = __fmaf_rn(c0, bf16x2Lo(u0), lo);
                hi = __fmaf_rn(c0, bf16x2Hi(u0), hi);
                lo = __fmaf_rn(c1, bf16x2Lo(u1), lo);
                hi = __fmaf_rn(c1, bf16x2Hi(u1), hi);
                lo = __fmaf_rn(c2, bf16x2Lo(u2), lo);
                hi = __fmaf_rn(c2, bf16x2Hi(u2), hi);
                lo = __fmaf_rn(c3, bf16x2Lo(u3), lo);
                hi = __fmaf_rn(c3, bf16x2Hi(u3), hi);
                return packBf16x2(lo, hi);
            };
            uint4 cur;
            cur.x = calc(xv.x, rv0.x, rv1.x, rv2.x, rv3.x);
            cur.y = calc(xv.y, rv0.y, rv1.y, rv2.y, rv3.y);
            cur.z = calc(xv.z, rv0.z, rv1.z, rv2.z, rv3.z);
            cur.w = calc(xv.w, rv0.w, rv1.w, rv2.w, rv3.w);
            stgV4L2(a.resOutPtr + tokResBytes + j * (kHidden * 2LL) + colByte, cur, polLast);

            float const f0 = bf16x2Lo(cur.x), f1 = bf16x2Hi(cur.x);
            float const f2 = bf16x2Lo(cur.y), f3 = bf16x2Hi(cur.y);
            float const f4 = bf16x2Lo(cur.z), f5 = bf16x2Hi(cur.z);
            float const f6 = bf16x2Lo(cur.w), f7 = bf16x2Hi(cur.w);
            if constexpr (kOutSq)
            {
                resSq = __fmaf_rn(f0, f0, resSq);
                resSq = __fmaf_rn(f1, f1, resSq);
                resSq = __fmaf_rn(f2, f2, resSq);
                resSq = __fmaf_rn(f3, f3, resSq);
                resSq = __fmaf_rn(f4, f4, resSq);
                resSq = __fmaf_rn(f5, f5, resSq);
                resSq = __fmaf_rn(f6, f6, resSq);
                resSq = __fmaf_rn(f7, f7, resSq);
            }
            if (j == 0)
            {
                a0 = __fmul_rn(prj, f0);
                a1 = __fmul_rn(prj, f1);
                a2 = __fmul_rn(prj, f2);
                a3 = __fmul_rn(prj, f3);
                a4 = __fmul_rn(prj, f4);
                a5 = __fmul_rn(prj, f5);
                a6 = __fmul_rn(prj, f6);
                a7 = __fmul_rn(prj, f7);
            }
            else
            {
                a0 = __fmaf_rn(prj, f0, a0);
                a1 = __fmaf_rn(prj, f1, a1);
                a2 = __fmaf_rn(prj, f2, a2);
                a3 = __fmaf_rn(prj, f3, a3);
                a4 = __fmaf_rn(prj, f4, a4);
                a5 = __fmaf_rn(prj, f5, a5);
                a6 = __fmaf_rn(prj, f6, a6);
                a7 = __fmaf_rn(prj, f7, a7);
            }
        };
        doStream(0, post4.x, pre4.x, comb0.x, comb1.x, comb2.x, comb3.x);
        doStream(1, post4.y, pre4.y, comb0.y, comb1.y, comb2.y, comb3.y);
        doStream(2, post4.z, pre4.z, comb0.z, comb1.z, comb2.z, comb3.z);
        doStream(3, post4.w, pre4.w, comb0.w, comb1.w, comb2.w, comb3.w);

        lv.x = packBf16x2(a0, a1);
        lv.y = packBf16x2(a2, a3);
        lv.z = packBf16x2(a4, a5);
        lv.w = packBf16x2(a6, a7);
        sumSq = __fmaf_rn(bf16x2Lo(lv.x), bf16x2Lo(lv.x), sumSq);
        sumSq = __fmaf_rn(bf16x2Hi(lv.x), bf16x2Hi(lv.x), sumSq);
        sumSq = __fmaf_rn(bf16x2Lo(lv.y), bf16x2Lo(lv.y), sumSq);
        sumSq = __fmaf_rn(bf16x2Hi(lv.y), bf16x2Hi(lv.y), sumSq);
        sumSq = __fmaf_rn(bf16x2Lo(lv.z), bf16x2Lo(lv.z), sumSq);
        sumSq = __fmaf_rn(bf16x2Hi(lv.z), bf16x2Hi(lv.z), sumSq);
        sumSq = __fmaf_rn(bf16x2Lo(lv.w), bf16x2Lo(lv.w), sumSq);
        sumSq = __fmaf_rn(bf16x2Hi(lv.w), bf16x2Hi(lv.w), sumSq);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        sumSq += __shfl_xor_sync(0xFFFFFFFFu, sumSq, off);
        if constexpr (kOutSq)
        {
            resSq += __shfl_xor_sync(0xFFFFFFFFu, resSq, off);
        }
    }
    __shared__ float sRed[kNumWarps];
    __shared__ float sRsq[kNumWarps];
    __shared__ float sClusSq[kCluster];
    __shared__ float sClusRsq[kCluster];
    if (lane == 0)
    {
        sRed[warp] = sumSq;
        if constexpr (kOutSq)
        {
            sRsq[warp] = resSq;
        }
    }
    __syncthreads();

    float ctaSum = 0.0f;
    float ctaRsq = 0.0f;
#pragma unroll
    for (int wi = 0; wi < kNumWarps; ++wi)
    {
        ctaSum += sRed[wi];
        if constexpr (kOutSq)
        {
            ctaRsq += sRsq[wi];
        }
    }
    clusterWait();
    if (tid < kCluster)
    {
        stSharedClusterF32(mapaSharedCluster(cvtaShared(&sClusSq[cta]), static_cast<uint32_t>(tid)), ctaSum);
        if constexpr (kOutSq)
        {
            if (tid == 0)
            {
                stSharedClusterF32(mapaSharedCluster(cvtaShared(&sClusRsq[cta]), 0u), ctaRsq);
            }
        }
    }
    clusterArrive();
    clusterWait();

    float total = 0.0f;
#pragma unroll
    for (int ci = 0; ci < kCluster; ++ci)
    {
        total += sClusSq[ci];
    }
    if constexpr (kOutSq)
    {
        if (cta == 0u && tid == 0)
        {
            float rtot = 0.0f;
#pragma unroll
            for (int ci = 0; ci < kCluster; ++ci)
            {
                rtot += sClusRsq[ci];
            }
            a.sqOutPtr[tok] = rtot;
        }
    }

    if (active)
    {
        float const rstd = rsqrtApproxFtz(__fmaf_rn(total, 1.0f / static_cast<float>(kHidden), a.normEps));
        uint4 yv;
        yv.x = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(lv.x), rstd), bf16x2Lo(w0.x)),
            __fmul_rn(__fmul_rn(bf16x2Hi(lv.x), rstd), bf16x2Hi(w0.x)));
        yv.y = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(lv.y), rstd), bf16x2Lo(w0.y)),
            __fmul_rn(__fmul_rn(bf16x2Hi(lv.y), rstd), bf16x2Hi(w0.y)));
        yv.z = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(lv.z), rstd), bf16x2Lo(w0.z)),
            __fmul_rn(__fmul_rn(bf16x2Hi(lv.z), rstd), bf16x2Hi(w0.z)));
        yv.w = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(lv.w), rstd), bf16x2Lo(w0.w)),
            __fmul_rn(__fmul_rn(bf16x2Hi(lv.w), rstd), bf16x2Hi(w0.w)));
        if (a.quantMode != 2)
        {
            stgV4(a.outPtr + tokHBytes + colByte, yv);
        }
        if (a.quantMode == 1 || a.quantMode == 2)
        {
            storeMxfp8Vec8<kHidden>(tok, gtid, yv, a.qPtr, a.sfPtr);
        }
        else if (a.quantMode == 3)
        {
            storeNvfp4LinearVec8<kHidden>(tok, gtid, yv, a.qPtr, a.sfPtr, a.nvfp4ScalePtr);
        }
    }
    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
#else
    static_cast<void>(a);
#endif
}

// Single-CTA 256-bit v8 PostCollapseNorm (supports Plain, NoPost, FP4-Fold, MXFP8, skip_bf16, out_sq, l2_prefetch).
template <int kHidden, bool kPostUpdate, bool kFp4Fold, int kQuantMode, bool kOutSq, bool kUsePdl>
__global__ void __launch_bounds__(kHidden / 16, kPostUpdate ? 1 : 2)
    mhcPcnV256Sm103Kernel(PcnKernelArgs const __grid_constant__ a)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kThreads = kHidden / 16;
    constexpr int kNumWarps = kThreads / 32;
    constexpr int kSfCols = kHidden / 32;
    static_assert(kHidden % 512 == 0, "kHidden must be a multiple of 512 for 256-bit v8 PCN");

    int const tid = threadIdx.x;
    int const tok = static_cast<int>(blockIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;

    if (tid < 32 && (a.pf0Bytes > 0 || a.pf1Bytes > 0))
    {
        prefetchL2Slice(tok, static_cast<int>(gridDim.x), lane, a.pf0Addr, a.pf0Bytes);
        prefetchL2Slice(tok, static_cast<int>(gridDim.x), lane, a.pf1Addr, a.pf1Bytes);
    }

    uint64_t const polFirst = l2EvictFirst();
    uint64_t const polLast = l2EvictLast();
    int64_t const colByte = static_cast<int64_t>(tid) * 32LL;
    int64_t const tokHBytes = static_cast<int64_t>(tok) * (kHidden * 2LL);
    int64_t const tokResBytes = static_cast<int64_t>(tok) * (kMult * kHidden * 2LL);
    uint8_t const* rbase = a.resPtr + tokResBytes + colByte;

    U32x8 rv0{};
    U32x8 rv1{};
    U32x8 rv2{};
    U32x8 rv3{};
    if constexpr (kPostUpdate && !kFp4Fold)
    {
        if (a.resAfterWait == 0)
        {
            rv0 = ldgV8NcL2(rbase + 0 * (kHidden * 2LL), polFirst);
            rv1 = ldgV8NcL2(rbase + 1 * (kHidden * 2LL), polFirst);
            rv2 = ldgV8NcL2(rbase + 2 * (kHidden * 2LL), polFirst);
            rv3 = ldgV8NcL2(rbase + 3 * (kHidden * 2LL), polFirst);
        }
    }

    // Anchor post-wait base pointers to `pdlWait()` via zero-cost SSA barriers so
    // all dynamic loads remain strictly after `ACQBULK`.
    uint8_t const* xPtrAfterWait = a.xPtr;
    uint8_t const* foldRowsAfterWait = a.foldRowsPtr;
    uint8_t const* rbaseAfterWait = rbase;
    if constexpr (kUsePdl)
    {
        pdlWait();
        xPtrAfterWait = pdlDepend(xPtrAfterWait);
        foldRowsAfterWait = pdlDepend(foldRowsAfterWait);
        rbaseAfterWait = pdlDepend(rbaseAfterWait);
    }

    U32x8 xv{};
    if constexpr (kFp4Fold)
    {
        uint32_t vm = 0xFFFFFFFFu;
        if (a.foldNumExperts > 0)
        {
            bool laneOk = false;
            if (lane < a.foldTopk)
            {
                if (a.foldIdxI32 != 0)
                {
                    int32_t const ex = reinterpret_cast<int32_t const*>(
                        a.foldIdxPtr)[static_cast<int64_t>(tok) * a.idxRowElems + lane];
                    laneOk = (static_cast<uint32_t>(ex) < static_cast<uint32_t>(a.foldNumExperts));
                }
                else
                {
                    int64_t const ex = reinterpret_cast<int64_t const*>(
                        a.foldIdxPtr)[static_cast<int64_t>(tok) * a.idxRowElems + lane];
                    laneOk = (static_cast<uint64_t>(ex) < static_cast<uint64_t>(a.foldNumExperts));
                }
            }
            vm = __ballot_sync(0xFFFFFFFFu, laneOk);
        }
        float laneScore = 1.0f;
        if (a.foldHasScores != 0 && lane < a.foldTopk)
        {
            laneScore = __ldg(a.foldScoresPtr + static_cast<int64_t>(tok) * a.foldTopk + lane);
        }

        U32x8 const shV = ldgV8Na(xPtrAfterWait + tokHBytes + colByte);
        uint8_t const* qBase
            = foldRowsAfterWait + static_cast<int64_t>(tok) * a.planeRowBytes + static_cast<int64_t>(tid) * 8LL;
        uint16_t const* sfBase = a.foldSfPtr + static_cast<int64_t>(tok) * a.sfRowElems + tid;
        constexpr float kRcp6 = 1.0f / 6.0f;
        float2 accLo[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
        float2 accHi[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

        for (int k = 0; k < a.foldTopk; ++k)
        {
            if (a.foldNumExperts <= 0 || ((vm >> k) & 1u))
            {
                uint2 const qw = ldgU64Ef(qBase + static_cast<int64_t>(k) * a.planeKBytes, polFirst);
                uint16_t const sw = __ldg(sfBase + static_cast<int64_t>(k) * a.sfKElems);
                float const sc = __fmul_rn(__uint_as_float(static_cast<uint32_t>(sw) << 16), kRcp6);
                if (a.foldHasScores != 0)
                {
                    float const scoreK = __shfl_sync(0xFFFFFFFFu, laneScore, k);
                    float2 tlo[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
                    float2 tmpHi[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
                    e2m1x8ExactAccumF32(qw.x, sc, tlo);
                    e2m1x8ExactAccumF32(qw.y, sc, tmpHi);
#pragma unroll
                    for (int p = 0; p < 4; ++p)
                    {
                        accLo[p].x = __fmaf_rn(tlo[p].x, scoreK, accLo[p].x);
                        accLo[p].y = __fmaf_rn(tlo[p].y, scoreK, accLo[p].y);
                        accHi[p].x = __fmaf_rn(tmpHi[p].x, scoreK, accHi[p].x);
                        accHi[p].y = __fmaf_rn(tmpHi[p].y, scoreK, accHi[p].y);
                    }
                }
                else
                {
                    e2m1x8ExactAccumF32(qw.x, sc, accLo);
                    e2m1x8ExactAccumF32(qw.y, sc, accHi);
                }
            }
        }

        // Load residuals after FP4 fold accumulators so register pressure stays low.
        rv0 = ldgV8NcL2(rbaseAfterWait + 0 * (kHidden * 2LL), polFirst);
        rv1 = ldgV8NcL2(rbaseAfterWait + 1 * (kHidden * 2LL), polFirst);
        rv2 = ldgV8NcL2(rbaseAfterWait + 2 * (kHidden * 2LL), polFirst);
        rv3 = ldgV8NcL2(rbaseAfterWait + 3 * (kHidden * 2LL), polFirst);

        bool const singleRound = (a.foldMode == static_cast<int32_t>(PostCollapseFoldMode::kFp4));
#pragma unroll
        for (int p = 0; p < 4; ++p)
        {
            if (singleRound)
            {
                xv.w[p]
                    = packBf16x2(__fadd_rn(accLo[p].x, bf16x2Lo(shV.w[p])), __fadd_rn(accLo[p].y, bf16x2Hi(shV.w[p])));
                xv.w[4 + p] = packBf16x2(
                    __fadd_rn(accHi[p].x, bf16x2Lo(shV.w[4 + p])), __fadd_rn(accHi[p].y, bf16x2Hi(shV.w[4 + p])));
            }
            else
            {
                uint32_t const r0 = packBf16x2(accLo[p].x, accLo[p].y);
                uint32_t const r1 = packBf16x2(accHi[p].x, accHi[p].y);
                xv.w[p] = packBf16x2(
                    __fadd_rn(bf16x2Lo(shV.w[p]), bf16x2Lo(r0)), __fadd_rn(bf16x2Hi(shV.w[p]), bf16x2Hi(r0)));
                xv.w[4 + p] = packBf16x2(
                    __fadd_rn(bf16x2Lo(shV.w[4 + p]), bf16x2Lo(r1)), __fadd_rn(bf16x2Hi(shV.w[4 + p]), bf16x2Hi(r1)));
            }
        }
    }
    else if constexpr (kPostUpdate)
    {
        if (a.resAfterWait != 0)
        {
            rv0 = ldgV8NcL2(rbaseAfterWait + 0 * (kHidden * 2LL), polFirst);
            rv1 = ldgV8NcL2(rbaseAfterWait + 1 * (kHidden * 2LL), polFirst);
            rv2 = ldgV8NcL2(rbaseAfterWait + 2 * (kHidden * 2LL), polFirst);
            rv3 = ldgV8NcL2(rbaseAfterWait + 3 * (kHidden * 2LL), polFirst);
        }
        xv = ldgV8Na(xPtrAfterWait + tokHBytes + colByte);
    }
    else
    {
        rv0 = ldgV8Nc(rbaseAfterWait + 0 * (kHidden * 2LL));
        rv1 = ldgV8Nc(rbaseAfterWait + 1 * (kHidden * 2LL));
        rv2 = ldgV8Nc(rbaseAfterWait + 2 * (kHidden * 2LL));
        rv3 = ldgV8Nc(rbaseAfterWait + 3 * (kHidden * 2LL));
    }

    float4 const pre4 = ldgF4(a.prePtr + static_cast<int64_t>(tok) * 4);
    float4 const post4
        = kPostUpdate ? ldgF4(a.postPtr + static_cast<int64_t>(tok) * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    float const* cbase = a.combPtr + static_cast<int64_t>(tok) * 16;
    float4 const comb0 = kPostUpdate ? ldgF4(cbase + 0) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 const comb1 = kPostUpdate ? ldgF4(cbase + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 const comb2 = kPostUpdate ? ldgF4(cbase + 8) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 const comb3 = kPostUpdate ? ldgF4(cbase + 12) : make_float4(0.f, 0.f, 0.f, 0.f);

    float accLo[8];
    float accHi[8];
    float resSq = 0.0f;

    auto doStream = [&](int j, float pj, float prj, U32x8 const& rj, float c0, float c1, float c2, float c3)
    {
        U32x8 cur;
        if constexpr (kPostUpdate)
        {
#pragma unroll
            for (int p = 0; p < 8; ++p)
            {
                float actLo = __fmul_rn(pj, bf16x2Lo(xv.w[p]));
                float ahi = __fmul_rn(pj, bf16x2Hi(xv.w[p]));
                actLo = __fmaf_rn(c0, bf16x2Lo(rv0.w[p]), actLo);
                ahi = __fmaf_rn(c0, bf16x2Hi(rv0.w[p]), ahi);
                actLo = __fmaf_rn(c1, bf16x2Lo(rv1.w[p]), actLo);
                ahi = __fmaf_rn(c1, bf16x2Hi(rv1.w[p]), ahi);
                actLo = __fmaf_rn(c2, bf16x2Lo(rv2.w[p]), actLo);
                ahi = __fmaf_rn(c2, bf16x2Hi(rv2.w[p]), ahi);
                actLo = __fmaf_rn(c3, bf16x2Lo(rv3.w[p]), actLo);
                ahi = __fmaf_rn(c3, bf16x2Hi(rv3.w[p]), ahi);
                cur.w[p] = packBf16x2(actLo, ahi);
            }
            stgV8L2(a.resOutPtr + tokResBytes + j * (kHidden * 2LL) + colByte, cur, polLast);
        }
        else
        {
            cur = rj;
        }
#pragma unroll
        for (int p = 0; p < 8; ++p)
        {
            float const flo = bf16x2Lo(cur.w[p]);
            float const fhi = bf16x2Hi(cur.w[p]);
            if constexpr (kOutSq)
            {
                resSq = __fmaf_rn(flo, flo, resSq);
                resSq = __fmaf_rn(fhi, fhi, resSq);
            }
            if (j == 0)
            {
                accLo[p] = __fmul_rn(prj, flo);
                accHi[p] = __fmul_rn(prj, fhi);
            }
            else
            {
                accLo[p] = __fmaf_rn(prj, flo, accLo[p]);
                accHi[p] = __fmaf_rn(prj, fhi, accHi[p]);
            }
        }
    };

    doStream(0, post4.x, pre4.x, rv0, comb0.x, comb1.x, comb2.x, comb3.x);
    doStream(1, post4.y, pre4.y, rv1, comb0.y, comb1.y, comb2.y, comb3.y);
    doStream(2, post4.z, pre4.z, rv2, comb0.z, comb1.z, comb2.z, comb3.z);
    doStream(3, post4.w, pre4.w, rv3, comb0.w, comb1.w, comb2.w, comb3.w);

    U32x8 liV;
    float sumSq = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p)
    {
        uint32_t const lw = packBf16x2(accLo[p], accHi[p]);
        liV.w[p] = lw;
        float const flo = bf16x2Lo(lw);
        float const fhi = bf16x2Hi(lw);
        sumSq = __fmaf_rn(flo, flo, sumSq);
        sumSq = __fmaf_rn(fhi, fhi, sumSq);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        sumSq += __shfl_xor_sync(0xFFFFFFFFu, sumSq, off);
        if constexpr (kOutSq)
        {
            resSq += __shfl_xor_sync(0xFFFFFFFFu, resSq, off);
        }
    }
    __shared__ float sRed[kNumWarps];
    __shared__ float sRsq[kNumWarps];
    if (lane == 0)
    {
        sRed[warp] = sumSq;
        if constexpr (kOutSq)
        {
            sRsq[warp] = resSq;
        }
    }
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int wi = 0; wi < kNumWarps; ++wi)
    {
        total += sRed[wi];
    }
    float const rstd = rsqrtApproxFtz(__fmaf_rn(total, 1.0f / static_cast<float>(kHidden), a.normEps));

    if constexpr (kOutSq)
    {
        if (tid == 0)
        {
            float rtot = 0.0f;
#pragma unroll
            for (int wi = 0; wi < kNumWarps; ++wi)
            {
                rtot += sRsq[wi];
            }
            a.sqOutPtr[tok] = rtot;
        }
    }

    U32x8 const w0 = ldgV8Nc(a.wPtr + colByte);
    if constexpr (kQuantMode == 0)
    {
        U32x8 yv;
#pragma unroll
        for (int p = 0; p < 8; ++p)
        {
            yv.w[p] = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(liV.w[p]), rstd), bf16x2Lo(w0.w[p])),
                __fmul_rn(__fmul_rn(bf16x2Hi(liV.w[p]), rstd), bf16x2Hi(w0.w[p])));
        }
        stgV8(a.outPtr + tokHBytes + colByte, yv);
    }
    else if constexpr (kQuantMode == 3)
    {
        U32x8 y0;
        float fv[16];
#pragma unroll
        for (int p = 0; p < 8; ++p)
        {
            uint32_t const pw = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(liV.w[p]), rstd), bf16x2Lo(w0.w[p])),
                __fmul_rn(__fmul_rn(bf16x2Hi(liV.w[p]), rstd), bf16x2Hi(w0.w[p])));
            y0.w[p] = pw;
            fv[2 * p] = bf16x2Lo(pw);
            fv[2 * p + 1] = bf16x2Hi(pw);
        }
        stgV8(a.outPtr + tokHBytes + colByte, y0);
        float const globalScale = __ldg(a.nvfp4ScalePtr);
        float const rcp6 = rcpApproxFtz(6.0f);
        float const rcpGs = rcpApproxFtz(globalScale);
        uint32_t sf = 0u, q0 = 0u, q1 = 0u;
        nvfp4Quant16Exact(fv, globalScale, rcp6, rcpGs, sf, q0, q1);
        stgV2(a.qPtr + static_cast<int64_t>(tok) * (kHidden / 2) + static_cast<int64_t>(tid) * 8LL, q0, q1);
        a.sfPtr[static_cast<int64_t>(tok) * (kHidden / 16) + tid] = static_cast<uint8_t>(sf & 0xFFu);
    }
    else
    {
        U32x8 y0;
        float amax = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p)
        {
            uint32_t const pw = packBf16x2(__fmul_rn(__fmul_rn(bf16x2Lo(liV.w[p]), rstd), bf16x2Lo(w0.w[p])),
                __fmul_rn(__fmul_rn(bf16x2Hi(liV.w[p]), rstd), bf16x2Hi(w0.w[p])));
            y0.w[p] = pw;
            amax = fmaxf(amax, fmaxf(fabsf(bf16x2Lo(pw)), fabsf(bf16x2Hi(pw))));
        }
        if constexpr (kQuantMode == 1)
        {
            stgV8(a.outPtr + tokHBytes + colByte, y0);
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint32_t sfU32 = 0u;
        float const os = mxfp8ScaleInv(amax, sfU32);
        uint32_t const q0
            = packE4m3x4Scaled(bf16x2Lo(y0.w[0]), bf16x2Hi(y0.w[0]), bf16x2Lo(y0.w[1]), bf16x2Hi(y0.w[1]), os);
        uint32_t const q1
            = packE4m3x4Scaled(bf16x2Lo(y0.w[2]), bf16x2Hi(y0.w[2]), bf16x2Lo(y0.w[3]), bf16x2Hi(y0.w[3]), os);
        uint32_t const q2
            = packE4m3x4Scaled(bf16x2Lo(y0.w[4]), bf16x2Hi(y0.w[4]), bf16x2Lo(y0.w[5]), bf16x2Hi(y0.w[5]), os);
        uint32_t const q3
            = packE4m3x4Scaled(bf16x2Lo(y0.w[6]), bf16x2Hi(y0.w[6]), bf16x2Lo(y0.w[7]), bf16x2Hi(y0.w[7]), os);
        stgV4(a.qPtr + static_cast<int64_t>(tok) * kHidden + static_cast<int64_t>(tid) * 16LL, q0, q1, q2, q3);
        uint32_t const s1 = __shfl_xor_sync(0xFFFFFFFFu, sfU32, 2);
        uint32_t const s2 = __shfl_xor_sync(0xFFFFFFFFu, sfU32, 4);
        uint32_t const s3 = __shfl_xor_sync(0xFFFFFFFFu, sfU32, 6);
        if ((lane & 7) == 0)
        {
            uint32_t const packed = (sfU32 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
            *reinterpret_cast<uint32_t*>(a.sfPtr + sfOffset128x4(tok, tid >> 1, kSfCols)) = packed;
        }
    }
    if constexpr (kUsePdl)
    {
        pdlLaunch();
    }
#else
    static_cast<void>(a);
#endif
}

template <auto kFn, int kCluster>
void launchClusterPcn(PcnKernelArgs const& args, int M, int blockT, bool usePdl, cudaStream_t stream)
{
    configureClusterAttrOnce<kFn, kCluster, 0>();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(M * kCluster), 1, 1);
    cfg.blockDim = dim3(static_cast<unsigned>(blockT), 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    int nattrs = 0;
    attrs[nattrs].id = cudaLaunchAttributeClusterDimension;
    attrs[nattrs].val.clusterDim.x = static_cast<unsigned>(kCluster);
    attrs[nattrs].val.clusterDim.y = 1;
    attrs[nattrs].val.clusterDim.z = 1;
    ++nattrs;
    if (usePdl)
    {
        attrs[nattrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[nattrs].val.programmaticStreamSerializationAllowed = 1;
        ++nattrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = nattrs;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kFn, args));
}

template <int kHidden, bool kPostUpdate, bool kFp4Fold, int kQuantMode, bool kOutSq>
void launchV256Pcn(PcnKernelArgs const& args, int M, bool usePdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(M), 1, 1);
    cfg.blockDim = dim3(static_cast<unsigned>(kHidden / 16), 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1]{};
    if (usePdl)
    {
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, mhcPcnV256Sm103Kernel<kHidden, kPostUpdate, kFp4Fold, kQuantMode, kOutSq, true>, args));
    }
    else
    {
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, mhcPcnV256Sm103Kernel<kHidden, kPostUpdate, kFp4Fold, kQuantMode, kOutSq, false>, args));
    }
}

template <int kHidden>
void dispatchV256PcnByFlags(PcnKernelArgs const& args, int M, bool postUpdate, bool fp4Fold, int quantMode, bool outSq,
    bool usePdl, cudaStream_t stream)
{
    auto goSq = [&](auto pu, auto fp4, auto qm)
    {
        if (outSq)
        {
            launchV256Pcn<kHidden, decltype(pu)::value, decltype(fp4)::value, decltype(qm)::value, true>(
                args, M, usePdl, stream);
        }
        else
        {
            launchV256Pcn<kHidden, decltype(pu)::value, decltype(fp4)::value, decltype(qm)::value, false>(
                args, M, usePdl, stream);
        }
    };
    auto goQm = [&](auto pu, auto fp4)
    {
        if (quantMode == 0)
        {
            goSq(pu, fp4, std::integral_constant<int, 0>{});
        }
        else if (quantMode == 1)
        {
            goSq(pu, fp4, std::integral_constant<int, 1>{});
        }
        else if (quantMode == 2)
        {
            goSq(pu, fp4, std::integral_constant<int, 2>{});
        }
        else
        {
            goSq(pu, fp4, std::integral_constant<int, 3>{});
        }
    };
    if (postUpdate && fp4Fold)
    {
        goQm(std::true_type{}, std::true_type{});
    }
    else if (postUpdate)
    {
        goQm(std::true_type{}, std::false_type{});
    }
    else
    {
        goQm(std::false_type{}, std::false_type{});
    }
}

// ============================================================================
// 3. Parameterized SM103 256-bit TopkReduce (16e2m1xbf16, 100% Bitwise Exact)
// ============================================================================

template <int kFixedTopk, bool kHasExtra, bool kHasIdx, bool kIdxI32>
__global__ void __launch_bounds__(128, 8) topkReduceFp4V256Kernel(uint8_t const* __restrict__ combineQuant,
    uint16_t const* __restrict__ combineSf, void const* __restrict__ topkIndices,
    __nv_bfloat16 const* __restrict__ extraTerm, __nv_bfloat16* __restrict__ out, int64_t qRowBytes, int64_t qKBytes,
    int64_t sfRowElems, int64_t sfKElems, int64_t idxRowElems, int64_t exRowElems, int64_t outRowElems, int32_t M,
    int32_t tilesPerRow, int32_t topk, int32_t numExperts)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int32_t const worker = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
    int32_t const tok = worker / tilesPerRow;
    int32_t const tile = worker - tok * tilesPerRow;
    if (tok >= M)
    {
        return;
    }

    uint64_t const ef = l2EvictFirst();
    cudaGridDependencySynchronize();

    int32_t const effTopk = (kFixedTopk > 0) ? kFixedTopk : topk;
    uint32_t validMask = 0xFFFFFFFFu;
    if constexpr (kHasIdx)
    {
        if (tilesPerRow % 32 == 0 && effTopk <= 32)
        {
            uint32_t const lane = threadIdx.x & 31u;
            bool lv = false;
            if (static_cast<int32_t>(lane) < effTopk)
            {
                if constexpr (kIdxI32)
                {
                    int32_t const e
                        = reinterpret_cast<int32_t const*>(topkIndices)[static_cast<int64_t>(tok) * idxRowElems + lane];
                    lv = (static_cast<uint32_t>(e) < static_cast<uint32_t>(numExperts));
                }
                else
                {
                    int64_t const e
                        = reinterpret_cast<int64_t const*>(topkIndices)[static_cast<int64_t>(tok) * idxRowElems + lane];
                    lv = (static_cast<uint64_t>(e) < static_cast<uint64_t>(numExperts));
                }
            }
            validMask = __ballot_sync(0xFFFFFFFFu, lv);
        }
        else
        {
            validMask = 0u;
            for (int k = 0; k < effTopk; ++k)
            {
                bool lv = false;
                if constexpr (kIdxI32)
                {
                    int32_t const e
                        = reinterpret_cast<int32_t const*>(topkIndices)[static_cast<int64_t>(tok) * idxRowElems + k];
                    lv = (static_cast<uint32_t>(e) < static_cast<uint32_t>(numExperts));
                }
                else
                {
                    int64_t const e
                        = reinterpret_cast<int64_t const*>(topkIndices)[static_cast<int64_t>(tok) * idxRowElems + k];
                    lv = (static_cast<uint64_t>(e) < static_cast<uint64_t>(numExperts));
                }
                if (lv)
                {
                    validMask |= (1u << k);
                }
            }
        }
    }

    uint8_t const* qBase = combineQuant + static_cast<int64_t>(tok) * qRowBytes + static_cast<int64_t>(tile) * 8LL;
    uint16_t const* sfBase = combineSf + static_cast<int64_t>(tok) * sfRowElems + tile;
    constexpr float kRcp6 = 1.0f / 6.0f;
    float2 accLo[4] = {};
    float2 accHi[4] = {};

    if constexpr (kFixedTopk > 0)
    {
        uint16_t sfV[kFixedTopk];
        uint2 qV[kFixedTopk];
#pragma unroll
        for (int k = 0; k < kFixedTopk; ++k)
        {
            if (!kHasIdx || ((validMask >> k) & 1u))
            {
                sfV[k] = __ldg(sfBase + static_cast<int64_t>(k) * sfKElems);
                qV[k] = ldgU64Ef(qBase + static_cast<int64_t>(k) * qKBytes, ef);
            }
            else
            {
                sfV[k] = 0u;
                qV[k] = make_uint2(0u, 0u);
            }
        }
        U32x8 exW{};
        if constexpr (kHasExtra)
        {
            exW = ldgV8Ef(extraTerm + static_cast<int64_t>(tok) * exRowElems + static_cast<int64_t>(tile) * 16LL, ef);
        }
#pragma unroll
        for (int k = 0; k < kFixedTopk; ++k)
        {
            if (!kHasIdx || ((validMask >> k) & 1u))
            {
                float const sfF = __fmul_rn(__uint_as_float(static_cast<uint32_t>(sfV[k]) << 16), kRcp6);
                e2m1x8ExactAccumF32(qV[k].x, sfF, accLo);
                e2m1x8ExactAccumF32(qV[k].y, sfF, accHi);
            }
        }
        U32x8 outW;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float2 v0 = accLo[i];
            float2 v1 = accHi[i];
            if constexpr (kHasExtra)
            {
                v0 = __fadd2_rn(v0, __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&exW.w[i])));
                v1 = __fadd2_rn(v1, __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&exW.w[i + 4])));
            }
            __nv_bfloat162 const b0 = __float22bfloat162_rn(v0);
            __nv_bfloat162 const b1 = __float22bfloat162_rn(v1);
            outW.w[i] = *reinterpret_cast<uint32_t const*>(&b0);
            outW.w[i + 4] = *reinterpret_cast<uint32_t const*>(&b1);
        }
        stgV8(out + static_cast<int64_t>(tok) * outRowElems + static_cast<int64_t>(tile) * 16LL, outW);
        cudaTriggerProgrammaticLaunchCompletion();
    }
    else
    {
        for (int k = 0; k < effTopk; ++k)
        {
            if (!kHasIdx || ((validMask >> k) & 1u))
            {
                uint16_t const sf = __ldg(sfBase + static_cast<int64_t>(k) * sfKElems);
                uint2 const q = ldgU64Ef(qBase + static_cast<int64_t>(k) * qKBytes, ef);
                float const sfF = __fmul_rn(__uint_as_float(static_cast<uint32_t>(sf) << 16), kRcp6);
                e2m1x8ExactAccumF32(q.x, sfF, accLo);
                e2m1x8ExactAccumF32(q.y, sfF, accHi);
            }
        }
        U32x8 exW{};
        if constexpr (kHasExtra)
        {
            exW = ldgV8Ef(extraTerm + static_cast<int64_t>(tok) * exRowElems + static_cast<int64_t>(tile) * 16LL, ef);
        }
        U32x8 outW;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float2 v0 = accLo[i];
            float2 v1 = accHi[i];
            if constexpr (kHasExtra)
            {
                v0 = __fadd2_rn(v0, __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&exW.w[i])));
                v1 = __fadd2_rn(v1, __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&exW.w[i + 4])));
            }
            __nv_bfloat162 const b0 = __float22bfloat162_rn(v0);
            __nv_bfloat162 const b1 = __float22bfloat162_rn(v1);
            outW.w[i] = *reinterpret_cast<uint32_t const*>(&b0);
            outW.w[i + 4] = *reinterpret_cast<uint32_t const*>(&b1);
        }
        stgV8(out + static_cast<int64_t>(tok) * outRowElems + static_cast<int64_t>(tile) * 16LL, outW);
        cudaTriggerProgrammaticLaunchCompletion();
    }
#else
    static_cast<void>(combineQuant);
    static_cast<void>(combineSf);
    static_cast<void>(topkIndices);
    static_cast<void>(extraTerm);
    static_cast<void>(out);
    static_cast<void>(qRowBytes);
    static_cast<void>(qKBytes);
    static_cast<void>(sfRowElems);
    static_cast<void>(sfKElems);
    static_cast<void>(idxRowElems);
    static_cast<void>(exRowElems);
    static_cast<void>(outRowElems);
    static_cast<void>(M);
    static_cast<void>(tilesPerRow);
    static_cast<void>(topk);
    static_cast<void>(numExperts);
#endif
}

#endif // !defined(PLACEHOLDER_KERNELS)

} // namespace

bool isSupported()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    static std::array<std::atomic<int>, kMaxDevices> sCached{};
    int const device = common::getDevice();
    if (device >= 0 && device < kMaxDevices)
    {
        int const known = sCached[device].load(std::memory_order_acquire);
        if (known != 0)
        {
            return known == 1;
        }
    }
    bool supported = (common::getSMVersion() == 103);
    if (supported)
    {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, topkReduceFp4V256Kernel<6, false, false, true>) != cudaSuccess)
        {
            static_cast<void>(cudaGetLastError());
            supported = false;
        }
    }
    if (device >= 0 && device < kMaxDevices)
    {
        sCached[device].store(supported ? 1 : 2, std::memory_order_release);
    }
    return supported;
#endif
}

void launchMhcCoefSm103(__nv_bfloat16 const* residual, void const* weight, int weightMode, float const* scale,
    float const* base, float* preOut, float* postOut, float* combOut, int M, int hiddenSize, int sinkhornIters,
    float rmsEps, float hcEps, float sinkhornEps, float postMult, bool usePdl, bool releaseAfterWait,
    cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(residual);
    static_cast<void>(weight);
    static_cast<void>(weightMode);
    static_cast<void>(scale);
    static_cast<void>(base);
    static_cast<void>(preOut);
    static_cast<void>(postOut);
    static_cast<void>(combOut);
    static_cast<void>(M);
    static_cast<void>(hiddenSize);
    static_cast<void>(sinkhornIters);
    static_cast<void>(rmsEps);
    static_cast<void>(hcEps);
    static_cast<void>(sinkhornEps);
    static_cast<void>(postMult);
    static_cast<void>(usePdl);
    static_cast<void>(releaseAfterWait);
    static_cast<void>(stream);
    TLLM_THROW("launchMhcCoefSm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchMhcCoefSm103 requires an SM103 (sm_103a) GPU");
    TLLM_CHECK_WITH_INFO(M >= 1 && M <= 128, "launchMhcCoefSm103 supports 1 <= M <= 128, got M=%d", M);
    TLLM_CHECK_WITH_INFO(sinkhornIters >= 1, "launchMhcCoefSm103 requires sinkhornIters >= 1");

    auto runForHidden = [&](auto hTag, auto wTag)
    {
        constexpr int kH = decltype(hTag)::value;
        constexpr int kW = decltype(wTag)::value;
        if (weightMode == 3)
        {
            dispatchMhcCoefByM<kH, kW, 3>(residual, weight, scale, base, preOut, postOut, combOut, M, sinkhornIters,
                rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
        }
        else if (weightMode == 1)
        {
            dispatchMhcCoefByM<kH, kW, 1>(residual, weight, scale, base, preOut, postOut, combOut, M, sinkhornIters,
                rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
        }
        else
        {
            dispatchMhcCoefByM<kH, kW, 0>(residual, weight, scale, base, preOut, postOut, combOut, M, sinkhornIters,
                rmsEps, hcEps, sinkhornEps, postMult, usePdl, releaseAfterWait, stream);
        }
    };

    if (hiddenSize == 5120)
    {
        runForHidden(std::integral_constant<int, 5120>{}, std::integral_constant<int, 20>{});
    }
    else if (hiddenSize == 4096)
    {
        runForHidden(std::integral_constant<int, 4096>{}, std::integral_constant<int, 16>{});
    }
    else if (hiddenSize == 7168)
    {
        runForHidden(std::integral_constant<int, 7168>{}, std::integral_constant<int, 14>{});
    }
    else
    {
        TLLM_THROW("launchMhcCoefSm103 unsupported hiddenSize=%d (expected 4096, 5120, or 7168)", hiddenSize);
    }
#endif
}

void launchMhcPostCollapseNormSm103(MhcPostCollapseNormSm103Params const& params, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(params);
    static_cast<void>(stream);
    TLLM_THROW("launchMhcPostCollapseNormSm103 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchMhcPostCollapseNormSm103 requires an SM103 (sm_103a) GPU");
    if (params.M <= 0)
    {
        return;
    }

    PcnKernelArgs args{};
    args.xPtr = reinterpret_cast<uint8_t const*>(params.x);
    args.resPtr = reinterpret_cast<uint8_t const*>(params.res);
    args.postPtr = params.post;
    args.combPtr = params.comb;
    args.prePtr = params.pre;
    args.wPtr = reinterpret_cast<uint8_t const*>(params.weight);
    args.resOutPtr = reinterpret_cast<uint8_t*>(params.resOut);
    args.outPtr = reinterpret_cast<uint8_t*>(params.out);
    args.qPtr = params.qOut;
    args.sfPtr = params.sfOut;
    args.nvfp4ScalePtr = params.nvfp4Scale;
    args.sqOutPtr = params.sqOut;
    args.foldRowsPtr = reinterpret_cast<uint8_t const*>(params.foldRows);
    args.foldSfPtr = params.foldSf;
    args.foldScoresPtr = params.foldScores;
    args.foldIdxPtr = reinterpret_cast<uint8_t const*>(params.foldIdx);
    args.planeRowBytes = params.planeRowBytes;
    args.planeKBytes = params.planeKBytes;
    args.sfRowElems = params.sfRowElems;
    args.sfKElems = params.sfKElems;
    args.idxRowElems = params.idxRowElems;
    args.pf0Addr = params.pf0Addr;
    args.pf0Bytes = params.pf0Bytes;
    args.pf1Addr = params.pf1Addr;
    args.pf1Bytes = params.pf1Bytes;
    args.normEps = params.normEps;
    args.foldMode = static_cast<int32_t>(params.foldMode);
    args.foldTopk = params.foldTopk;
    args.foldNumExperts = (params.foldIdx != nullptr && params.foldNumExperts > 0) ? params.foldNumExperts : 0;
    args.foldHasScores = params.foldHasScores ? 1 : 0;
    args.foldIdxI32 = params.foldIdxI32 ? 1 : 0;
    args.quantMode = params.quantMode;
    args.resAfterWait = params.resAfterWait ? 1 : 0;

    bool const outSq = (params.sqOut != nullptr);
    bool const isFp4Fold
        = (params.foldMode == PostCollapseFoldMode::kFp4 || params.foldMode == PostCollapseFoldMode::kFp4Two);
    bool const isBf16OrSharedFold = (params.foldMode == PostCollapseFoldMode::kBf16
        || params.foldMode == PostCollapseFoldMode::kBf16Two || params.foldMode == PostCollapseFoldMode::kSharedAdd);

    int clusterC = params.clusterSize;
    if (clusterC == 0)
    {
        if (params.postUpdate && !isFp4Fold && params.hiddenSize == 5120 && params.M <= 48)
        {
            if (isBf16OrSharedFold)
            {
                clusterC = (params.M <= 24) ? 5 : 2;
            }
            else
            {
                clusterC = (params.M <= 24) ? 5 : 3;
            }
        }
        else
        {
            clusterC = 1;
        }
    }

    if (clusterC > 1)
    {
        TLLM_CHECK_WITH_INFO(params.hiddenSize == 5120 && params.postUpdate && !isFp4Fold,
            "Cluster PostCollapseNorm requires hiddenSize=5120, postUpdate=true, and non-FP4 fold");
        auto dispatchCluster = [&](auto cTag, auto btTag)
        {
            constexpr int kC = decltype(cTag)::value;
            constexpr int kBt = decltype(btTag)::value;
            auto goPdl = [&](auto foldTag, auto sqTag)
            {
                if (params.usePdl)
                {
                    launchClusterPcn<&mhcPcnClusterSm103Kernel<5120, kC, kBt, decltype(foldTag)::value,
                                         decltype(sqTag)::value, true>,
                        kC>(args, params.M, kBt, true, stream);
                }
                else
                {
                    launchClusterPcn<&mhcPcnClusterSm103Kernel<5120, kC, kBt, decltype(foldTag)::value,
                                         decltype(sqTag)::value, false>,
                        kC>(args, params.M, kBt, false, stream);
                }
            };
            auto goSq = [&](auto foldTag)
            {
                if (outSq)
                {
                    goPdl(foldTag, std::true_type{});
                }
                else
                {
                    goPdl(foldTag, std::false_type{});
                }
            };
            if (isBf16OrSharedFold)
            {
                goSq(std::true_type{});
            }
            else
            {
                goSq(std::false_type{});
            }
        };

        if (clusterC == 5)
        {
            dispatchCluster(std::integral_constant<int, 5>{}, std::integral_constant<int, 128>{});
        }
        else if (clusterC == 4)
        {
            dispatchCluster(std::integral_constant<int, 4>{}, std::integral_constant<int, 160>{});
        }
        else if (clusterC == 3)
        {
            dispatchCluster(std::integral_constant<int, 3>{}, std::integral_constant<int, 224>{});
        }
        else if (clusterC == 2)
        {
            dispatchCluster(std::integral_constant<int, 2>{}, std::integral_constant<int, 320>{});
        }
        else
        {
            TLLM_THROW("Unsupported SM103 cluster size=%d (expected 1..5)", clusterC);
        }
        return;
    }

    TLLM_CHECK_WITH_INFO(!isBf16OrSharedFold,
        "Single-CTA 256-bit SM103 PostCollapseNorm supports plain, no-post, or FP4 fold; use clusterSize>=2 for BF16 "
        "MoE fold");
    if (params.hiddenSize == 5120)
    {
        dispatchV256PcnByFlags<5120>(
            args, params.M, params.postUpdate, isFp4Fold, params.quantMode, outSq, params.usePdl, stream);
    }
    else if (params.hiddenSize == 4096)
    {
        dispatchV256PcnByFlags<4096>(
            args, params.M, params.postUpdate, isFp4Fold, params.quantMode, outSq, params.usePdl, stream);
    }
    else if (params.hiddenSize == 7168)
    {
        dispatchV256PcnByFlags<7168>(
            args, params.M, params.postUpdate, isFp4Fold, params.quantMode, outSq, params.usePdl, stream);
    }
    else
    {
        TLLM_THROW("launchMhcPostCollapseNormSm103 unsupported hiddenSize=%d", params.hiddenSize);
    }
#endif
}

void launchTopkReduceFp4V256(uint8_t const* combineQuant, uint16_t const* combineSf, void const* topkIndices,
    __nv_bfloat16 const* extraTerm, __nv_bfloat16* out, int64_t qRowBytes, int64_t qKBytes, int64_t sfRowElems,
    int64_t sfKElems, int64_t idxRowElems, int64_t exRowElems, int64_t outRowElems, int M, int hiddenSize, int topk,
    int numExperts, bool idxIsI32, bool usePdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    static_cast<void>(combineQuant);
    static_cast<void>(combineSf);
    static_cast<void>(topkIndices);
    static_cast<void>(extraTerm);
    static_cast<void>(out);
    static_cast<void>(qRowBytes);
    static_cast<void>(qKBytes);
    static_cast<void>(sfRowElems);
    static_cast<void>(sfKElems);
    static_cast<void>(idxRowElems);
    static_cast<void>(exRowElems);
    static_cast<void>(outRowElems);
    static_cast<void>(M);
    static_cast<void>(hiddenSize);
    static_cast<void>(topk);
    static_cast<void>(numExperts);
    static_cast<void>(idxIsI32);
    static_cast<void>(usePdl);
    static_cast<void>(stream);
    TLLM_THROW("launchTopkReduceFp4V256 requires an SM103 (sm_103a) build and GPU");
#else
    TLLM_CHECK_WITH_INFO(isSupported(), "launchTopkReduceFp4V256 requires an SM103 (sm_103a) GPU");
    if (M <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(hiddenSize > 0 && (hiddenSize % 16 == 0), "hiddenSize must be divisible by 16");
    TLLM_CHECK_WITH_INFO(topk > 0 && topk <= 32, "topk must be in [1, 32]");

    int32_t const tilesPerRow = hiddenSize / 16;
    int64_t const totalWorkers = static_cast<int64_t>(M) * tilesPerRow;
    int32_t const grid = static_cast<int32_t>((totalWorkers + 127) / 128);
    bool const hasExtra = (extraTerm != nullptr);
    bool const hasIdx = (topkIndices != nullptr && numExperts > 0);

    auto launch = [&](auto kTag, auto exTag, auto ixTag, auto i32Tag)
    {
        auto fn = &topkReduceFp4V256Kernel<decltype(kTag)::value, decltype(exTag)::value, decltype(ixTag)::value,
            decltype(i32Tag)::value>;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.stream = stream;
        cudaLaunchAttribute attrs[1]{};
        if (usePdl)
        {
            attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attrs;
            cfg.numAttrs = 1;
        }
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, combineQuant, combineSf, topkIndices, extraTerm, out, qRowBytes,
            qKBytes, sfRowElems, sfKElems, idxRowElems, exRowElems, outRowElems, M, tilesPerRow, topk, numExperts));
    };

    auto goI32 = [&](auto kTag, auto exTag, auto ixTag)
    {
        if (idxIsI32)
        {
            launch(kTag, exTag, ixTag, std::true_type{});
        }
        else
        {
            launch(kTag, exTag, ixTag, std::false_type{});
        }
    };
    auto goExIdx = [&](auto kTag)
    {
        if (hasExtra && hasIdx)
        {
            goI32(kTag, std::true_type{}, std::true_type{});
        }
        else if (hasExtra)
        {
            goI32(kTag, std::true_type{}, std::false_type{});
        }
        else if (hasIdx)
        {
            goI32(kTag, std::false_type{}, std::true_type{});
        }
        else
        {
            goI32(kTag, std::false_type{}, std::false_type{});
        }
    };

    if (topk == 6)
    {
        goExIdx(std::integral_constant<int, 6>{});
    }
    else
    {
        goExIdx(std::integral_constant<int, 0>{});
    }
#endif
}

} // namespace kernels::mhc::sm103

TRTLLM_NAMESPACE_END
