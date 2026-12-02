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
#include <cuda.h>
#include <cuda_bf16.h>
#include <map>
#include <mutex>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe
{

namespace
{

constexpr int kThreads = 256;
constexpr int kNumAcc = 2;
constexpr size_t kMaxTmapCacheEntries = 4096;

#if defined(__CUDA_ARCH__)

template <bool kZeroTail>
__device__ __forceinline__ uint32_t scalePackBf16x2(float lo, float hi, float s)
{
    uint32_t out = 0U;
    if constexpr (kZeroTail)
    {
        asm("{\n\t.reg .f32 a, b;\n\t"
            "add.rn.f32 a, %1, 0f00000000;\n\t"
            "add.rn.f32 b, %2, 0f00000000;\n\t"
            "mul.rn.f32 a, a, %3;\n\t"
            "mul.rn.f32 b, b, %3;\n\t"
            "cvt.rn.satfinite.bf16x2.f32 %0, b, a;\n\t}"
            : "=r"(out)
            : "f"(lo), "f"(hi), "f"(s));
    }
    else
    {
        asm("{\n\t.reg .f32 a, b;\n\t"
            "mul.rn.f32 a, %1, %3;\n\t"
            "mul.rn.f32 b, %2, %3;\n\t"
            "cvt.rn.satfinite.bf16x2.f32 %0, b, a;\n\t}"
            : "=r"(out)
            : "f"(lo), "f"(hi), "f"(s));
    }
    return out;
}

template <bool kZeroTail>
__device__ __forceinline__ void fc2EpilogueStore(
    float const rAcc[8], float s, int y, int mt, int rows, int wq, int lane, int hiddenSize, __nv_bfloat16* outBf16)
{
    int64_t const col = static_cast<int64_t>(mt * kTileM + wq * 32 + lane * 4);
#pragma unroll
    for (int j = 0; j < kTileN; ++j)
    {
        if (j >= rows)
        {
            break;
        }
        float const partner = __shfl_down_sync(0xFFFFFFFFU, rAcc[j], 8);
        uint32_t const packed = scalePackBf16x2<kZeroTail>(rAcc[j], partner, s);
        uint32_t const hiPacked = __shfl_down_sync(0xFFFFFFFFU, packed, 16);
        if (lane < 8)
        {
            int const r = y * kTileN + j;
            detail::stGlobalV2B32(outBf16 + static_cast<int64_t>(r) * hiddenSize + col, packed, hiPacked);
        }
    }
}

#endif // defined(__CUDA_ARCH__)

template <int kStages>
struct alignas(1024) Fc2PackK256Smem
{
    uint8_t sA[kStages][16384];
    uint8_t sSFA[kStages][2048];
    uint8_t sB[kStages][1024];
    // Packed 128B-stride sSFB (4 x 128B per K=256 stage) eliminates SMEM zeroing.
    uint8_t sSFB[kStages][512];
    uint8_t sSFB_tail_pad[384];
    uint64_t aFull[kStages];
    uint64_t bFull[kStages];
    uint64_t abEmpty[kStages];
    uint64_t accFull[kNumAcc];
    uint64_t accEmpty[kNumAcc];
    uint64_t tmemBar;
    uint32_t tmemBase;
};

template <int kStages, int kMinCsm, int kFixedHidden, int kFixedInter, bool kHasTail64, bool kEvict, bool kUsePdl,
    bool kReleaseAfterWait, bool kZeroTail>
__global__ void __launch_bounds__(kThreads, kMinCsm) fc2PackK256Sm103Kernel(
    CUtensorMap const __grid_constant__ tmapW2_128, CUtensorMap const __grid_constant__ tmapW2_32,
    uint8_t const* __restrict__ w2Ptr, uint8_t const* __restrict__ w2SfPtr, uint8_t const* __restrict__ actPtr,
    uint8_t const* __restrict__ actSfPtr, float const* __restrict__ scalePtr, int32_t const* __restrict__ ctaBatch,
    int32_t const* __restrict__ ctaLimit, int32_t const* __restrict__ numCtasPtr, int32_t maxCtas, int32_t hiddenSizeIn,
    int32_t intermediateSizeIn, __nv_bfloat16* __restrict__ outBf16)
{
#if defined(__CUDA_ARCH__)
    static_assert(kStages == 3 || kStages == 5);
    constexpr uint32_t kTmemCols = 64U;
    constexpr uint32_t kSfaCol0 = 16U;
    constexpr uint32_t kSfbCol0 = 32U;

    int const hiddenSize = (kFixedHidden > 0) ? kFixedHidden : hiddenSizeIn;
    int const intermediateSize = (kFixedInter > 0) ? kFixedInter : intermediateSizeIn;
    int const mTiles = (kFixedHidden > 0) ? (kFixedHidden / kTileM) : (hiddenSize >> 7);
    int const iBytes = (kFixedInter > 0) ? (kFixedInter / 2) : (intermediateSize >> 1);
    int const kGroups = (kFixedInter > 0) ? (kFixedInter / 64) : (intermediateSize >> 6);
    int const fullK256 = (kFixedInter > 0) ? (kFixedInter / 256) : (intermediateSize >> 8);
    int const kTiles = fullK256 + (kHasTail64 ? 1 : 0);
    int const preZeroKt = (kTiles < kStages) ? kTiles : kStages;
    int64_t const w2TileBytes = static_cast<int64_t>(kTileM) * iBytes;
    int64_t const w2SfTileBytes = static_cast<int64_t>(kTileM) * (intermediateSize >> 4);

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const bidx = blockIdx.x;
    int const gdx = gridDim.x;

    int nCtas = *numCtasPtr;
    if (nCtas > maxCtas)
    {
        nCtas = maxCtas;
    }
    int const numTiles = nCtas * mTiles;

    if (bidx >= numTiles)
    {
        if constexpr (kUsePdl)
        {
            if constexpr (kReleaseAfterWait)
            {
                detail::pdlWait();
            }
            if (warp == 0)
            {
                detail::pdlLaunchDependents();
            }
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t smemRaw[];
    auto& sm = *reinterpret_cast<Fc2PackK256Smem<kStages>*>(smemRaw);

    int const y0 = bidx / mTiles;
    int const mt0 = bidx % mTiles;
    int const e0 = ctaBatch[y0];
    int const rows0 = ctaLimit[y0] - y0 * kTileN;

    if (warp == 0)
    {
        detail::prefetchTmap(&tmapW2_128);
        if constexpr (kHasTail64)
        {
            detail::prefetchTmap(&tmapW2_32);
        }
        if (detail::electOne())
        {
#pragma unroll
            for (int s = 0; s < kStages; ++s)
            {
                detail::mbarInit(&sm.aFull[s], 1U);
                detail::mbarInit(&sm.bFull[s], 32U);
                detail::mbarInit(&sm.abEmpty[s], 1U);
            }
#pragma unroll
            for (int a = 0; a < kNumAcc; ++a)
            {
                detail::mbarInit(&sm.accFull[a], 1U);
                detail::mbarInit(&sm.accEmpty[a], 128U);
            }
            detail::mbarInit(&sm.tmemBar, 32U + 128U);
            detail::mbarInitFence();

            // Issue initial tile-0 weight TMA loads before __syncthreads() to hide prologue latency.
            uint64_t const wp0 = kEvict ? detail::evictFirstPolicy() : 0ULL;
            int const yRow0 = e0 * hiddenSize + mt0 * kTileM;
            uint8_t const* sf0 = w2SfPtr + (static_cast<int64_t>(e0) * mTiles + mt0) * w2SfTileBytes;

#pragma unroll
            for (int kt = 0; kt < preZeroKt; ++kt)
            {
                if (!kHasTail64 || kt < fullK256)
                {
                    detail::mbarArriveExpectTx(&sm.aFull[kt], 16384U + 2048U);
                    detail::tmaLoad2d<kEvict>(
                        detail::smemAddr(sm.sA[kt]), &tmapW2_128, &sm.aFull[kt], kt * 128, yRow0, wp0);
                    detail::bulkLoad1d<kEvict>(
                        detail::smemAddr(sm.sSFA[kt]), sf0 + kt * 2048, 2048U, &sm.aFull[kt], wp0);
                }
                else
                {
                    detail::mbarArriveExpectTx(&sm.aFull[kt], 4096U + 512U);
                    detail::tmaLoad2d<kEvict>(
                        detail::smemAddr(sm.sA[kt]), &tmapW2_32, &sm.aFull[kt], fullK256 * 128, yRow0, wp0);
                    detail::bulkLoad1d<kEvict>(
                        detail::smemAddr(sm.sSFA[kt]), sf0 + fullK256 * 2048, 512U, &sm.aFull[kt], wp0);
                }
            }
        }
    }
    __syncthreads();

    if constexpr (kUsePdl && !kReleaseAfterWait)
    {
        if (warp == 0)
        {
            detail::pdlLaunchDependents();
        }
    }

    if (warp == 0)
    {
        uint64_t const wp = kEvict ? detail::evictFirstPolicy() : 0ULL;
        if constexpr (kFixedInter == 576)
        {
            int step = 3;
            for (int t = bidx + gdx; t < numTiles; t += gdx)
            {
                int const y = t / mTiles;
                int const mt = t % mTiles;
                int const ex = ctaBatch[y];
                int const yRow = ex * hiddenSize + mt * kTileM;
                uint8_t const* sfBase = w2SfPtr + (static_cast<int64_t>(ex) * mTiles + mt) * w2SfTileBytes;

#pragma unroll
                for (int kt = 0; kt < 3; ++kt)
                {
                    int const idx = step % kStages;
                    if (step >= kStages)
                    {
                        uint32_t const ph = ((step / kStages) - 1) & 1U;
                        detail::mbarWait(&sm.abEmpty[idx], ph);
                    }
                    if (detail::electOne())
                    {
                        if (kt < 2)
                        {
                            detail::mbarArriveExpectTx(&sm.aFull[idx], 16384U + 2048U);
                            detail::tmaLoad2d<kEvict>(
                                detail::smemAddr(sm.sA[idx]), &tmapW2_128, &sm.aFull[idx], kt * 128, yRow, wp);
                            detail::bulkLoad1d<kEvict>(
                                detail::smemAddr(sm.sSFA[idx]), sfBase + kt * 2048, 2048U, &sm.aFull[idx], wp);
                        }
                        else
                        {
                            detail::mbarArriveExpectTx(&sm.aFull[idx], 4096U + 512U);
                            detail::tmaLoad2d<kEvict>(
                                detail::smemAddr(sm.sA[idx]), &tmapW2_32, &sm.aFull[idx], 256, yRow, wp);
                            detail::bulkLoad1d<kEvict>(
                                detail::smemAddr(sm.sSFA[idx]), sfBase + 4096, 512U, &sm.aFull[idx], wp);
                        }
                    }
                    ++step;
                }
            }
        }
        else
        {
            int step = 0;
            for (int t = bidx; t < numTiles; t += gdx)
            {
                int const y = (t == bidx) ? y0 : (t / mTiles);
                int const mt = (t == bidx) ? mt0 : (t % mTiles);
                int const ex = (t == bidx) ? e0 : ctaBatch[y];
                int const yRow = ex * hiddenSize + mt * kTileM;
                uint8_t const* sfBase = w2SfPtr + (static_cast<int64_t>(ex) * mTiles + mt) * w2SfTileBytes;

                for (int kt = 0; kt < kTiles; ++kt)
                {
                    if (step < preZeroKt)
                    {
                        ++step;
                        continue;
                    }
                    int const idx = step % kStages;
                    if (step >= kStages)
                    {
                        uint32_t const ph = ((step / kStages) - 1) & 1U;
                        detail::mbarWait(&sm.abEmpty[idx], ph);
                    }
                    if (detail::electOne())
                    {
                        if (!kHasTail64 || kt < fullK256)
                        {
                            detail::mbarArriveExpectTx(&sm.aFull[idx], 16384U + 2048U);
                            detail::tmaLoad2d<kEvict>(
                                detail::smemAddr(sm.sA[idx]), &tmapW2_128, &sm.aFull[idx], kt * 128, yRow, wp);
                            detail::bulkLoad1d<kEvict>(
                                detail::smemAddr(sm.sSFA[idx]), sfBase + kt * 2048, 2048U, &sm.aFull[idx], wp);
                        }
                        else
                        {
                            detail::mbarArriveExpectTx(&sm.aFull[idx], 4096U + 512U);
                            detail::tmaLoad2d<kEvict>(
                                detail::smemAddr(sm.sA[idx]), &tmapW2_32, &sm.aFull[idx], fullK256 * 128, yRow, wp);
                            detail::bulkLoad1d<kEvict>(
                                detail::smemAddr(sm.sSFA[idx]), sfBase + fullK256 * 2048, 512U, &sm.aFull[idx], wp);
                        }
                    }
                    ++step;
                }
            }
        }
    }
    else if (warp == 1)
    {
        if constexpr (kUsePdl)
        {
            detail::pdlWait();
            if constexpr (kReleaseAfterWait)
            {
                detail::pdlLaunchDependents();
            }
        }
        int const row = lane >> 2;
        int const pair = lane & 3;
        int const c0 = pair << 1;
        int const c1 = c0 + 1;
        uint32_t const sw0 = static_cast<uint32_t>((c0 ^ row) << 4);
        uint32_t const sw1 = static_cast<uint32_t>((c1 ^ row) << 4);
        uint32_t const rowSbOff = static_cast<uint32_t>(row * 128);
        uint32_t const sfbLaneOff = static_cast<uint32_t>(pair * 128 + row * 16);

        int step = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const y = (t == bidx) ? y0 : (t / mTiles);
            int const r0 = y * kTileN;
            int const rows = (t == bidx) ? rows0 : (ctaLimit[y] - r0);
            bool const valid = (row < rows);
            uint8_t const* hRow = actPtr + static_cast<int64_t>(r0 + row) * iBytes;
            uint8_t const* sfbY = actSfPtr + static_cast<int64_t>(y) * kGroups * 32 + row * 4;

#pragma unroll
            for (int kt = 0; kt < kTiles; ++kt)
            {
                int const idx = step % kStages;
                if (step >= kStages)
                {
                    uint32_t const ph = ((step / kStages) - 1) & 1U;
                    detail::mbarWait(&sm.abEmpty[idx], ph);
                }
                if (valid)
                {
                    uint32_t const sbSt = detail::smemAddr(sm.sB[idx]) + rowSbOff;
                    if (!kHasTail64 || kt < fullK256)
                    {
                        uint8_t const* src = hRow + kt * 128;
                        detail::cpAsync16(sbSt + sw0, src + c0 * 16);
                        detail::cpAsync16(sbSt + sw1, src + c1 * 16);
                        detail::cpAsync4(detail::smemAddr(sm.sSFB[idx]) + sfbLaneOff, sfbY + (kt * 4 + pair) * 32);
                    }
                    else if (pair == 0)
                    {
                        uint8_t const* src = hRow + fullK256 * 128;
                        detail::cpAsync16(sbSt + sw0, src);
                        detail::cpAsync16(sbSt + sw1, src + 16);
                        detail::cpAsync4(
                            detail::smemAddr(sm.sSFB[idx]) + static_cast<uint32_t>(row * 16), sfbY + fullK256 * 4 * 32);
                    }
                }
                detail::cpAsyncArriveNoinc(&sm.bFull[idx]);
                ++step;
            }
        }
    }
    else if (warp == 2)
    {
        detail::tcgen05Alloc(&sm.tmemBase, kTmemCols);
        detail::mbarArrive(&sm.tmemBar);
        detail::tcgen05Relinquish();
        uint32_t const tmemBase = sm.tmemBase;
        uint32_t const tsfaBase = tmemBase + kSfaCol0;
        uint32_t const tsfbBase = tmemBase + kSfbCol0;

        int abStep = 0;
        int accStep = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const aidx = accStep & 1;
            uint32_t const tmemAcc = tmemBase + aidx * kTileN;

#pragma unroll
            for (int kt = 0; kt < kTiles; ++kt)
            {
                int const sidx = abStep % kStages;
                uint32_t const sph = (abStep / kStages) & 1U;

                detail::mbarWait(&sm.aFull[sidx], sph);
                if (detail::electOne())
                {
                    uint32_t const sfaA = detail::smemAddr(sm.sSFA[sidx]);
                    if (!kHasTail64 || kt < fullK256)
                    {
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                        {
                            detail::tcgen05CpSf(tsfaBase + p * 4U, sfaA + p * 512U);
                        }
                    }
                    else
                    {
                        detail::tcgen05CpSf(tsfaBase, sfaA);
                    }
                }
                if (kt == 0 && accStep >= kNumAcc)
                {
                    uint32_t const aph = ((accStep >> 1) - 1) & 1U;
                    detail::mbarWait(&sm.accEmpty[aidx], aph);
                }

                detail::mbarWait(&sm.bFull[sidx], sph);
                if (detail::electOne())
                {
                    uint32_t const sfbA = detail::smemAddr(sm.sSFB[sidx]);
                    if (!kHasTail64 || kt < fullK256)
                    {
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                        {
                            detail::tcgen05CpSf(tsfbBase + p * 4U, sfbA + p * 128U);
                        }
                        detail::issueMmaK256<false>(tmemAcc, detail::smemAddr(sm.sA[sidx]),
                            detail::smemAddr(sm.sB[sidx]), tsfaBase, tsfbBase, kt == 0);
                    }
                    else
                    {
                        detail::tcgen05CpSf(tsfbBase, sfbA);
                        constexpr uint32_t kId64 = detail::makeIdescNvfp4(128U, 8U, 0U, 0U, 0U);
                        detail::tcgen05MmaNvfp4(tmemAcc, detail::makeDescSw32(detail::smemAddr(sm.sA[sidx])),
                            detail::makeDescSw128(detail::smemAddr(sm.sB[sidx])), kId64, tsfaBase, tsfbBase,
                            (fullK256 > 0) ? 1U : 0U);
                    }
                    detail::tcgen05Commit(&sm.abEmpty[sidx]);
                }
                ++abStep;
            }
            if (detail::electOne())
            {
                detail::tcgen05Commit(&sm.accFull[aidx]);
            }
            ++accStep;
        }
        if (accStep >= 1)
        {
            int const last = accStep - 1;
            detail::mbarWait(&sm.accEmpty[last & 1], (last >> 1) & 1U);
        }
        if (accStep >= 2)
        {
            int const prev = accStep - 2;
            detail::mbarWait(&sm.accEmpty[prev & 1], (prev >> 1) & 1U);
        }
        detail::tcgen05Dealloc(tmemBase, kTmemCols);
    }
    else if (warp == 3)
    {
        // Pre-PDL L2 prefetch of wave-2 and tail tiles, plus post-PDL wave-3 prefetch.
        int const t = (lane < 2) ? (bidx + gdx) : (gdx - 1 - bidx);
        if (lane < 4 && t < numTiles && (lane < 2 || (bidx * 2 < gdx)))
        {
            int64_t const tidxW = static_cast<int64_t>(ctaBatch[t / mTiles]) * mTiles + (t % mTiles);
            if ((lane & 1) == 0)
            {
                detail::prefetchBulkL2(w2Ptr + tidxW * w2TileBytes, static_cast<uint32_t>(w2TileBytes));
            }
            else
            {
                detail::prefetchBulkL2(w2SfPtr + tidxW * w2SfTileBytes, static_cast<uint32_t>(w2SfTileBytes));
            }
        }
        if constexpr (kUsePdl)
        {
            detail::pdlWait();
        }
        int const t3 = bidx + 2 * gdx;
        if (lane < 2 && t3 < numTiles)
        {
            int64_t const tidxW = static_cast<int64_t>(ctaBatch[t3 / mTiles]) * mTiles + (t3 % mTiles);
            if (lane == 0)
            {
                detail::prefetchBulkL2(w2Ptr + tidxW * w2TileBytes, static_cast<uint32_t>(w2TileBytes));
            }
            else
            {
                detail::prefetchBulkL2(w2SfPtr + tidxW * w2SfTileBytes, static_cast<uint32_t>(w2SfTileBytes));
            }
        }
    }
    else if (warp >= 4)
    {
        int const wq = warp - 4;
        detail::mbarArrive(&sm.tmemBar);
        detail::mbarWait(&sm.tmemBar, 0U);
        uint32_t const tmemBase = sm.tmemBase;
        uint32_t const tmemRowOff = static_cast<uint32_t>(wq * 32) << 16;

        int accStep = 0;
        for (int t = bidx; t < numTiles; t += gdx)
        {
            int const y = (t == bidx) ? y0 : (t / mTiles);
            int const mt = (t == bidx) ? mt0 : (t % mTiles);
            int const ex = (t == bidx) ? e0 : ctaBatch[y];
            int const rows = (t == bidx) ? rows0 : (ctaLimit[y] - y * kTileN);
            float const s = __ldg(scalePtr + ex);

            int const aidx = accStep & 1;
            uint32_t const aph = (accStep >> 1) & 1U;
            detail::mbarWait(&sm.accFull[aidx], aph);

            float rAcc[8];
            detail::tcgen05LdX8(tmemBase + tmemRowOff + aidx * kTileN, rAcc);
            detail::tcgen05WaitLd();
            detail::mbarArrive(&sm.accEmpty[aidx]);
            ++accStep;

            fc2EpilogueStore<kZeroTail>(rAcc, s, y, mt, rows, wq, lane, hiddenSize, outBf16);
        }
    }
#endif // defined(__CUDA_ARCH__)
}

struct TmapPair
{
    CUtensorMap m128;
    CUtensorMap m32;
};

TmapPair const& getCachedW2Tmaps(void const* base, int64_t rows, int64_t colsBytes, int l2Promo)
{
    static std::mutex sMutex;
    static std::map<std::tuple<int, void const*, int64_t, int64_t, int>, TmapPair> sCache;
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard<std::mutex> const lock(sMutex);
    auto const key = std::make_tuple(device, base, rows, colsBytes, l2Promo);
    auto it = sCache.find(key);
    if (it == sCache.end())
    {
        if (sCache.size() >= kMaxTmapCacheEntries)
        {
            sCache.clear();
        }
        TmapPair tp{};
        cuuint64_t const dims[2] = {static_cast<cuuint64_t>(colsBytes), static_cast<cuuint64_t>(rows)};
        cuuint64_t const strides[1] = {static_cast<cuuint64_t>(colsBytes)};
        CUtensorMapL2promotion const promo128 = (l2Promo == 2)
            ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
            : ((l2Promo == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE);
        cuuint32_t const box128[2] = {128U, 128U};
        tp.m128 = detail::encodeTensorMapTiled(2, base, dims, strides, box128, CU_TENSOR_MAP_SWIZZLE_128B, promo128);
        cuuint32_t const box32[2] = {32U, 128U};
        tp.m32 = detail::encodeTensorMapTiled(
            2, base, dims, strides, box32, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        it = sCache.emplace(key, tp).first;
    }
    return it->second;
}

template <int kStages, int kMinCsm, int kFixedHidden, int kFixedInter, bool kHasTail64, bool kEvict, bool kUsePdl,
    bool kReleaseAfterWait, bool kZeroTail>
void launchFc2Impl(TmapPair const& tp, LowMFc2Params const& params, cudaStream_t stream)
{
    auto kernel = fc2PackK256Sm103Kernel<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, kEvict, kUsePdl,
        kReleaseAfterWait, kZeroTail>;
    constexpr size_t kSmemBytes = sizeof(Fc2PackK256Smem<kStages>);
    detail::ensureDynamicSmemAttr(kernel, kSmemBytes);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<uint32_t>(params.gridCtas), 1U, 1U);
    cfg.blockDim = dim3(kThreads, 1U, 1U);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1]{};
    if constexpr (kUsePdl)
    {
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, tp.m128, tp.m32, params.w2, params.w2Sf, params.act, params.actSf,
        params.scale, params.ctaBatch, params.ctaLimit, params.numCtasPtr, params.maxCtas, params.hiddenSize,
        params.intermediateSize, static_cast<__nv_bfloat16*>(params.outBf16)));
}

template <int kStages, int kMinCsm, int kFixedHidden, int kFixedInter, bool kHasTail64, bool kEvict, bool kZeroTail>
void dispatchFc2Pdl(TmapPair const& tp, LowMFc2Params const& params, cudaStream_t stream)
{
    if (!params.enablePdl)
    {
        launchFc2Impl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, kEvict, false, true, kZeroTail>(
            tp, params, stream);
    }
    else if (params.releaseAfterWait)
    {
        launchFc2Impl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, kEvict, true, true, kZeroTail>(
            tp, params, stream);
    }
    else
    {
        launchFc2Impl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, kEvict, true, false, kZeroTail>(
            tp, params, stream);
    }
}

template <int kStages, int kMinCsm, int kFixedHidden, int kFixedInter, bool kHasTail64>
void dispatchFc2Flags(TmapPair const& tp, LowMFc2Params const& params, cudaStream_t stream)
{
    if (params.evictFirst)
    {
        if (params.zeroTail)
        {
            dispatchFc2Pdl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, true, true>(tp, params, stream);
        }
        else
        {
            dispatchFc2Pdl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, true, false>(tp, params, stream);
        }
    }
    else
    {
        if (params.zeroTail)
        {
            dispatchFc2Pdl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, false, true>(tp, params, stream);
        }
        else
        {
            dispatchFc2Pdl<kStages, kMinCsm, kFixedHidden, kFixedInter, kHasTail64, false, false>(tp, params, stream);
        }
    }
}

template <int kStages, int kMinCsm>
void dispatchFc2Tail(TmapPair const& tp, LowMFc2Params const& params, cudaStream_t stream)
{
    if (params.hiddenSize == 5120 && params.intermediateSize == 576)
    {
        dispatchFc2Flags<kStages, kMinCsm, 5120, 576, true>(tp, params, stream);
    }
    else if ((params.intermediateSize % 256) == 64)
    {
        dispatchFc2Flags<kStages, kMinCsm, 0, 0, true>(tp, params, stream);
    }
    else
    {
        dispatchFc2Flags<kStages, kMinCsm, 0, 0, false>(tp, params, stream);
    }
}

} // namespace

void runLowMFc2(LowMFc2Params const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "sm103_lowm_moe_fc2 requires an SM103 GPU");
    TLLM_CHECK_WITH_INFO(params.hiddenSize > 0 && params.hiddenSize % kTileM == 0,
        "sm103_lowm_moe_fc2: hiddenSize (%d) must be a positive multiple of %d", params.hiddenSize, kTileM);
    int const interRem = params.intermediateSize % 256;
    TLLM_CHECK_WITH_INFO(params.intermediateSize >= 256 && (interRem == 0 || interRem == 64),
        "sm103_lowm_moe_fc2: intermediateSize (%d) must be >= 256 with remainder 0 or 64 mod 256",
        params.intermediateSize);
    TLLM_CHECK_WITH_INFO(params.gridCtas > 0 && params.maxCtas > 0 && params.numLocalExperts > 0,
        "sm103_lowm_moe_fc2: gridCtas, maxCtas, and numLocalExperts must be positive");

    int64_t const rows = static_cast<int64_t>(params.numLocalExperts) * params.hiddenSize;
    int64_t const colsBytes = params.intermediateSize / 2;
    TmapPair const& tp = getCachedW2Tmaps(params.w2, rows, colsBytes, params.l2Promo);

    switch (params.variant)
    {
    case LowMFc2Variant::kCompact3Cta: dispatchFc2Tail<3, 3>(tp, params, stream); break;
    case LowMFc2Variant::kPipelined2Cta: dispatchFc2Tail<5, 2>(tp, params, stream); break;
    }
}

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
