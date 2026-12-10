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
#include "tensorrt_llm/kernels/csa2Indexer/csa2Indexer.h"
#include "tensorrt_llm/kernels/csa2Indexer/csa2IndexerUtils.cuh"

#include <array>
#include <atomic>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer
{

namespace
{

using namespace detail;

// ============================================================================
// 1. TMA Block-Mapped Sparse Top-K (SM103)
//    Two-level 8-bit radix select over group minima (2048 groups of 8 BF16
//    logits), then over elements of the winning groups; ties resolved lowest
//    column first. Zero spills (48 regs), 100% bitwise exact Top-512 over 16384.
// ============================================================================

struct SparseTopkArgs
{
    uint16_t const* logits;
    int32_t const* counts;
    int32_t const* sparseBlocks;
    int32_t* out;
    int64_t logitStride;
    int64_t blkStride;
    int64_t outStride;
    int32_t rows;
};

template <bool kPdl>
__global__ __launch_bounds__(256, 5) void sparseTopkBlocksKernel(SparseTopkArgs const __grid_constant__ args)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(args);
    __trap();
#else
    constexpr int kThreads = 256;
    constexpr int kTopK = 512;
    constexpr int kWarps = 8;
    constexpr int kGroups = 2048;

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row = blockIdx.x;

    __shared__ __align__(128) uint32_t sLogits[8192];
    __shared__ __align__(16) uint16_t sGkeys[kGroups];
    __shared__ __align__(16) uint16_t sChosen[kTopK];
    __shared__ __align__(16) uint32_t sHist[512];
    __shared__ __align__(16) uint32_t sSums[kWarps];
    __shared__ __align__(16) int32_t sScalars[8];
    __shared__ __align__(8) uint64_t sMbar;

    sHist[tid] = 0u;
    sHist[tid + 256] = 0u;
    if (tid == 0)
    {
        sScalars[4] = 0;
        mbarInit(&sMbar, 1u);
    }
    __syncthreads();

    pdlWait(kPdl);

    int32_t n = __ldg(args.counts + row);
    if (n < 0)
    {
        n = 0;
    }
    if (n > kSparseTopkWidth)
    {
        n = kSparseTopkWidth;
    }
    int32_t const* __restrict__ blkRow = args.sparseBlocks + static_cast<int64_t>(row) * args.blkStride;
    int32_t* __restrict__ outRow = args.out + static_cast<int64_t>(row) * args.outStride;

    if (n <= kTopK)
    {
        for (int i = tid; i < kTopK; i += kThreads)
        {
            int32_t v = -1;
            if (i < n)
            {
                v = (__ldg(blkRow + (i >> 3)) << 3) | (i & 7);
            }
            outRow[i] = v;
        }
        pdlLaunchDependents(kPdl);
        return;
    }

    int32_t const nb = (n + 7) >> 3;
    uint16_t const* __restrict__ lrow = args.logits + static_cast<int64_t>(row) * args.logitStride;
    uint64_t const pol = makePolicyEvictFirst();

    uint32_t const totalBytes = static_cast<uint32_t>((n * 2 + 15) & ~15);
    if (tid == 0)
    {
        tmaLoad1dEvictFirst(sLogits, lrow, totalBytes, &sMbar, pol);
    }
    mbarWaitParity(&sMbar, 0u);

#pragma unroll
    for (int s = 0; s < 8; ++s)
    {
        int const gidx = s * 256 + tid;
        int const col = gidx * 8;
        uint32_t key = 0x10000u;
        if (col + 7 < n)
        {
            uint4 const w4 = reinterpret_cast<uint4 const*>(sLogits)[gidx];
            uint32_t const m = __vminu2(__vminu2(bf16x2ToOrderedKeyU32(w4.x), bf16x2ToOrderedKeyU32(w4.y)),
                __vminu2(bf16x2ToOrderedKeyU32(w4.z), bf16x2ToOrderedKeyU32(w4.w)));
            key = min(m & 0xFFFFu, m >> 16);
        }
        else if (col < n)
        {
            uint4 const w4 = reinterpret_cast<uint4 const*>(sLogits)[gidx];
            auto checkPair = [&](int off, uint32_t w)
            {
                if (col + off < n)
                {
                    key = min(key, bf16ToOrderedKey(w));
                }
                if (col + off + 1 < n)
                {
                    key = min(key, bf16ToOrderedKey(w >> 16));
                }
            };
            checkPair(0, w4.x);
            checkPair(2, w4.y);
            checkPair(4, w4.z);
            checkPair(6, w4.w);
        }
        sGkeys[gidx] = static_cast<uint16_t>(key);
        if (key < 0x10000u)
        {
            redSmemAddU32(&sHist[key >> 8], 1u);
        }
    }
    __syncthreads();

    int const gbase = tid * 8;
    uint4 const g4 = reinterpret_cast<uint4 const*>(sGkeys)[tid];
    uint32_t const bkp[4] = {g4.x, g4.y, g4.z, g4.w};

    uint32_t thr1 = 0x10000u;
    int32_t quota1 = 0;
    int32_t const ns = min(nb, kTopK);
    if (nb > kTopK)
    {
        if (warp == 0)
        {
            int32_t hi = 0;
            int32_t rem = 0;
            int32_t ex = 0;
            warp0Scan256(sHist, kTopK, 0, lane, hi, rem, ex);
            if (lane == 0)
            {
                sScalars[0] = hi;
                sScalars[1] = rem;
                sScalars[2] = ex;
            }
        }
        __syncthreads();
        uint32_t const hi = static_cast<uint32_t>(sScalars[0]);
        int32_t const rem = sScalars[1];
        if (sScalars[2] != 0)
        {
            thr1 = (hi + 1u) << 8;
            quota1 = 0;
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                uint32_t const k0 = bkp[i] & 0xFFFFu;
                uint32_t const k1 = bkp[i] >> 16;
                if ((gbase + 2 * i < nb) && ((k0 >> 8) == hi))
                {
                    redSmemAddU32(&sHist[256 + (k0 & 255u)], 1u);
                }
                if ((gbase + 2 * i + 1 < nb) && ((k1 >> 8) == hi))
                {
                    redSmemAddU32(&sHist[256 + (k1 & 255u)], 1u);
                }
            }
            __syncthreads();
            if (warp == 0)
            {
                int32_t lo = 0;
                int32_t q = 0;
                int32_t ex = 0;
                warp0Scan256(sHist + 256, rem, 0, lane, lo, q, ex);
                if (lane == 0)
                {
                    sScalars[0] = static_cast<int32_t>((hi << 8) | static_cast<uint32_t>(lo));
                    sScalars[1] = q;
                }
            }
            __syncthreads();
            thr1 = static_cast<uint32_t>(sScalars[0]);
            quota1 = sScalars[1];
        }
    }

    uint32_t lm1 = 0u;
    uint32_t tm1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        uint32_t const k0 = bkp[i] & 0xFFFFu;
        uint32_t const k1 = bkp[i] >> 16;
        if (gbase + 2 * i < nb)
        {
            if (k0 < thr1)
            {
                lm1 |= (1u << (2 * i));
            }
            else if (k0 == thr1)
            {
                tm1 |= (1u << (2 * i));
            }
        }
        if (gbase + 2 * i + 1 < nb)
        {
            if (k1 < thr1)
            {
                lm1 |= (1u << (2 * i + 1));
            }
            else if (k1 == thr1)
            {
                tm1 |= (1u << (2 * i + 1));
            }
        }
    }
    uint32_t const v1 = static_cast<uint32_t>(__popc(lm1)) | (static_cast<uint32_t>(__popc(tm1)) << 16);
    uint32_t inc1 = v1;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1)
    {
        uint32_t const u = __shfl_up_sync(0xFFFFFFFFu, inc1, s);
        if (lane >= s)
        {
            inc1 += u;
        }
    }
    if (lane == 31)
    {
        sSums[warp] = inc1;
    }
    sHist[tid] = 0u;
    sHist[tid + 256] = 0u;
    if (tid == 0)
    {
        sScalars[4] = 0;
    }
    __syncthreads();
    uint32_t bef1 = inc1 - v1;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
    {
        if (w < warp)
        {
            bef1 += sSums[w];
        }
    }
    {
        int32_t rank = static_cast<int32_t>(bef1 >> 16);
        int32_t slot = static_cast<int32_t>(bef1 & 0xFFFFu) + min(rank, quota1);
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            bool take = ((lm1 >> i) & 1u) != 0u;
            if ((tm1 >> i) & 1u)
            {
                if (rank < quota1)
                {
                    take = true;
                }
                ++rank;
            }
            if (take)
            {
                sChosen[slot++] = static_cast<uint16_t>(gbase + i);
            }
        }
    }
    __syncthreads();

    int32_t const gid0 = (2 * tid + 0 < ns) ? static_cast<int32_t>(sChosen[2 * tid + 0]) : -1;
    int32_t const gid1 = (2 * tid + 1 < ns) ? static_cast<int32_t>(sChosen[2 * tid + 1]) : -1;

    int32_t const floor1
        = (quota1 == 0 && thr1 < 0x10000u) ? static_cast<int32_t>(thr1 - 1u) : static_cast<int32_t>(thr1);
    bool const useAnchor2 = (floor1 < 0x10000);
    int32_t const base2 = (floor1 > 255) ? (floor1 - 255) : 0;

    uint32_t ek[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t emask = 0u;
    uint32_t myAbove2 = 0u;
    auto recL2 = [&](uint32_t k, int bit)
    {
        emask |= (1u << bit);
        if (useAnchor2)
        {
            int32_t const d = static_cast<int32_t>(k) - base2;
            if (d >= 0)
            {
                redSmemAddU32(&sHist[d], 1u);
            }
            else
            {
                ++myAbove2;
            }
        }
        else
        {
            redSmemAddU32(&sHist[k >> 8], 1u);
        }
    };

    if (gid0 >= 0)
    {
        uint4 const w4 = reinterpret_cast<uint4 const*>(sLogits)[gid0];
        ek[0] = w4.x;
        ek[1] = w4.y;
        ek[2] = w4.z;
        ek[3] = w4.w;
        int const col = gid0 * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            uint32_t const lo = bf16ToOrderedKey(ek[j]);
            uint32_t const hi = bf16ToOrderedKey(ek[j] >> 16);
            ek[j] = lo | (hi << 16);
            if (col + 2 * j < n && static_cast<int32_t>(lo) <= floor1)
            {
                recL2(lo, 2 * j);
            }
            if (col + 2 * j + 1 < n && static_cast<int32_t>(hi) <= floor1)
            {
                recL2(hi, 2 * j + 1);
            }
        }
    }
    if (gid1 >= 0)
    {
        uint4 const w4 = reinterpret_cast<uint4 const*>(sLogits)[gid1];
        ek[4] = w4.x;
        ek[5] = w4.y;
        ek[6] = w4.z;
        ek[7] = w4.w;
        int const col = gid1 * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            uint32_t const lo = bf16ToOrderedKey(ek[4 + j]);
            uint32_t const hi = bf16ToOrderedKey(ek[4 + j] >> 16);
            ek[4 + j] = lo | (hi << 16);
            if (col + 2 * j < n && static_cast<int32_t>(lo) <= floor1)
            {
                recL2(lo, 8 + 2 * j);
            }
            if (col + 2 * j + 1 < n && static_cast<int32_t>(hi) <= floor1)
            {
                recL2(hi, 8 + 2 * j + 1);
            }
        }
    }

    if (useAnchor2 && __any_sync(0xFFFFFFFFu, myAbove2 != 0u))
    {
        uint32_t sa = myAbove2;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1)
        {
            sa += __shfl_down_sync(0xFFFFFFFFu, sa, d);
        }
        if (lane == 0)
        {
            redSmemAddU32(reinterpret_cast<uint32_t*>(&sScalars[4]), sa);
        }
    }
    __syncthreads();

    uint32_t thr2 = 0x10000u;
    int32_t quota2 = 0;
    bool need2Pass = !useAnchor2;
    if (useAnchor2)
    {
        int32_t const sAbove = sScalars[4];
        if (warp == 0)
        {
            int32_t idx = 0;
            int32_t rem = 0;
            int32_t ex = 0;
            warp0Scan256(sHist, kTopK, sAbove, lane, idx, rem, ex);
            if (lane == 0)
            {
                sScalars[0] = idx;
                sScalars[1] = rem;
            }
        }
        __syncthreads();
        if (sScalars[0] >= 0)
        {
            thr2 = static_cast<uint32_t>(base2 + sScalars[0]);
            quota2 = sScalars[1];
        }
        else
        {
            sHist[tid] = 0u;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                uint32_t const lo = ek[i] & 0xFFFFu;
                uint32_t const hi = ek[i] >> 16;
                if ((emask >> (2 * i)) & 1u)
                {
                    redSmemAddU32(&sHist[lo >> 8], 1u);
                }
                if ((emask >> (2 * i + 1)) & 1u)
                {
                    redSmemAddU32(&sHist[hi >> 8], 1u);
                }
            }
            __syncthreads();
            need2Pass = true;
        }
    }
    if (need2Pass)
    {
        if (warp == 0)
        {
            int32_t hi = 0;
            int32_t rem = 0;
            int32_t ex = 0;
            warp0Scan256(sHist, kTopK, 0, lane, hi, rem, ex);
            if (lane == 0)
            {
                sScalars[0] = hi;
                sScalars[1] = rem;
                sScalars[2] = ex;
            }
        }
        __syncthreads();
        uint32_t const hi2 = static_cast<uint32_t>(sScalars[0]);
        int32_t const rem2 = sScalars[1];
        if (sScalars[2] != 0)
        {
            thr2 = (hi2 + 1u) << 8;
            quota2 = 0;
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                uint32_t const lo = ek[i] & 0xFFFFu;
                uint32_t const hi = ek[i] >> 16;
                if (((emask >> (2 * i)) & 1u) && ((lo >> 8) == hi2))
                {
                    redSmemAddU32(&sHist[256 + (lo & 255u)], 1u);
                }
                if (((emask >> (2 * i + 1)) & 1u) && ((hi >> 8) == hi2))
                {
                    redSmemAddU32(&sHist[256 + (hi & 255u)], 1u);
                }
            }
            __syncthreads();
            if (warp == 0)
            {
                int32_t lo = 0;
                int32_t q = 0;
                int32_t ex = 0;
                warp0Scan256(sHist + 256, rem2, 0, lane, lo, q, ex);
                if (lane == 0)
                {
                    sScalars[0] = static_cast<int32_t>((hi2 << 8) | static_cast<uint32_t>(lo));
                    sScalars[1] = q;
                }
            }
            __syncthreads();
            thr2 = static_cast<uint32_t>(sScalars[0]);
            quota2 = sScalars[1];
        }
    }

    uint32_t lm2 = 0u;
    uint32_t tm2 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        uint32_t const lo = ek[i] & 0xFFFFu;
        uint32_t const hi = ek[i] >> 16;
        if ((emask >> (2 * i)) & 1u)
        {
            if (lo < thr2)
            {
                lm2 |= (1u << (2 * i));
            }
            else if (lo == thr2)
            {
                tm2 |= (1u << (2 * i));
            }
        }
        if ((emask >> (2 * i + 1)) & 1u)
        {
            if (hi < thr2)
            {
                lm2 |= (1u << (2 * i + 1));
            }
            else if (hi == thr2)
            {
                tm2 |= (1u << (2 * i + 1));
            }
        }
    }
    uint32_t const v2 = static_cast<uint32_t>(__popc(lm2)) | (static_cast<uint32_t>(__popc(tm2)) << 16);
    uint32_t inc2 = v2;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1)
    {
        uint32_t const u = __shfl_up_sync(0xFFFFFFFFu, inc2, s);
        if (lane >= s)
        {
            inc2 += u;
        }
    }
    if (lane == 31)
    {
        sSums[warp] = inc2;
    }
    __syncthreads();
    uint32_t bef2 = inc2 - v2;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
    {
        if (w < warp)
        {
            bef2 += sSums[w];
        }
    }

    if ((lm2 | tm2) != 0u)
    {
        int32_t rank = static_cast<int32_t>(bef2 >> 16);
        int32_t slot = static_cast<int32_t>(bef2 & 0xFFFFu) + min(rank, quota2);
        uint32_t win = lm2;
        if (tm2 != 0u && rank < quota2)
        {
            uint32_t tm = tm2;
            while (tm != 0u && rank < quota2)
            {
                int const b = __ffs(tm) - 1;
                win |= (1u << b);
                tm &= (tm - 1u);
                ++rank;
            }
        }
        auto emitGroup = [&](uint32_t gw, int32_t gid)
        {
            if (gw != 0u)
            {
                int32_t const base = __ldg(blkRow + gid) << 3;
                while (gw != 0u)
                {
                    int const j = __ffs(gw) - 1;
                    stGlobalNaS32(outRow + slot++, base | j);
                    gw &= (gw - 1u);
                }
            }
        };
        emitGroup(win & 0xFFu, gid0);
        emitGroup((win >> 8) & 0xFFu, gid1);
    }
    pdlLaunchDependents(kPdl);
#endif
}

// ============================================================================
// 2. Single-CTA Mapped Radix Top-K (SM103)
//    512-thread two-level 8-group radix select over up to 16384 BF16 scores
//    with lowest-index tie breaking. Zero cluster barriers, ~5 KB SMEM, 0 spills.
// ============================================================================

struct MappedTopkArgs
{
    uint16_t const* scores;
    int32_t const* counts;
    int32_t const* positions;
    int32_t* out;
    int64_t scoreStride;
    int64_t posStride;
    int32_t rows;
    int32_t width;
    int32_t topK;
    uint8_t usePdl;
};

template <int kWarps>
__device__ __forceinline__ int32_t blockScanPacked(int32_t tidx, int32_t val, int32_t* __restrict__ sWarp)
{
    int32_t const lane = tidx & 31;
    int32_t const warp = tidx >> 5;
    int32_t inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        int32_t const up = __shfl_up_sync(0xFFFFFFFFu, inc, d);
        if (lane >= d)
        {
            inc += up;
        }
    }
    if (lane == 31)
    {
        sWarp[warp] = inc;
    }
    __syncthreads();
    int32_t before = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
    {
        int32_t const wc = sWarp[w];
        if (w < warp)
        {
            before += wc;
        }
    }
    return before + inc - val;
}

__global__ void __launch_bounds__(512, 2) mappedRadixTopkKernel(MappedTopkArgs const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    constexpr int kThreads = 512;
    constexpr int kWarps = kThreads / 32;
    constexpr int kMaxGroups = 2048;
    constexpr int kGroupsPerThread = kMaxGroups / kThreads; // 4

    __shared__ alignas(16) uint32_t sHist[256];
    __shared__ alignas(16) uint16_t sWinGrp[512];
    __shared__ alignas(16) int32_t sCtl[4];
    __shared__ alignas(16) int32_t sWarp[kWarps];

    int32_t const tidx = static_cast<int32_t>(threadIdx.x);
    int32_t const lane = tidx & 31;
    int32_t const warp = tidx >> 5;
    int32_t const row = static_cast<int32_t>(blockIdx.x);

    if (tidx < 256)
    {
        sHist[tidx] = 0u;
    }
    __syncthreads();

    pdlWait(a.usePdl != 0);

    int32_t length = __ldg(a.counts + row);
    if (length > a.width)
    {
        length = a.width;
    }
    if (length < 0)
    {
        length = 0;
    }

    int32_t const topK = a.topK;
    int32_t const* posRow = a.positions + static_cast<int64_t>(row) * a.posStride;
    int32_t* outRow = a.out + static_cast<int64_t>(row) * topK;

    if (topK >= length)
    {
        for (int32_t i = tidx; i < topK; i += kThreads)
        {
            outRow[i] = (i < length) ? __ldg(posRow + i) : -1;
        }
        pdlLaunchDependents(a.usePdl != 0);
        return;
    }

    uint16_t const* scoreRow = a.scores + static_cast<int64_t>(row) * a.scoreStride;
    int32_t const numGrps = (length + 7) >> 3;

    // Stage 1: select Top-512 groups of 8 in ascending group order.
    int32_t cWin = numGrps;
    if (numGrps <= topK)
    {
        for (int32_t g = tidx; g < numGrps; g += kThreads)
        {
            sWinGrp[g] = static_cast<uint16_t>(g);
        }
        __syncthreads();
    }
    else
    {
        uint32_t gpk[kGroupsPerThread / 2] = {};
        uint32_t gvalid = 0u;
        int32_t const gBase = tidx * kGroupsPerThread;
#pragma unroll
        for (int gi = 0; gi < kGroupsPerThread; ++gi)
        {
            int32_t const g = gBase + gi;
            if (g < numGrps)
            {
                int32_t const col0 = g * 8;
                uint4 const v4 = ldGlobalNcV4U32(scoreRow + col0);
                uint32_t const ws[4] = {v4.x, v4.y, v4.z, v4.w};
                uint32_t best = 0xFFFFu;
                if (col0 + 7 < length)
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        uint32_t const k0 = bf16ToOrderedKey(ws[i]);
                        uint32_t const k1 = bf16ToOrderedKey(ws[i] >> 16);
                        if (k0 < best)
                        {
                            best = k0;
                        }
                        if (k1 < best)
                        {
                            best = k1;
                        }
                    }
                }
                else
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        if (col0 + 2 * i < length)
                        {
                            uint32_t const k0 = bf16ToOrderedKey(ws[i]);
                            if (k0 < best)
                            {
                                best = k0;
                            }
                        }
                        if (col0 + 2 * i + 1 < length)
                        {
                            uint32_t const k1 = bf16ToOrderedKey(ws[i] >> 16);
                            if (k1 < best)
                            {
                                best = k1;
                            }
                        }
                    }
                }
                if ((gi & 1) == 0)
                {
                    gpk[gi >> 1] = best;
                }
                else
                {
                    gpk[gi >> 1] |= (best << 16);
                }
                gvalid |= (1u << gi);
                redSmemAddU32(sHist + (best >> 8), 1u);
            }
        }
        __syncthreads();
        if (warp == 0)
        {
            int32_t hb = 0;
            int32_t r0 = 0;
            int32_t ex0 = 0;
            warp0Scan256(sHist, topK, 0, lane, hb, r0, ex0);
            if (lane == 0)
            {
                sCtl[0] = hb;
                sCtl[1] = r0;
                sCtl[2] = ex0;
            }
        }
        __syncthreads();
        int32_t const hi = sCtl[0];
        int32_t const rem0 = sCtl[1];
        int32_t const ex0 = sCtl[2];
        if (tidx < 256)
        {
            sHist[tidx] = 0u;
        }
        __syncthreads();

        int32_t gThr = (hi + 1) << 8;
        int32_t gTies = 0;
        if (ex0 == 0)
        {
            if (gvalid != 0u)
            {
#pragma unroll
                for (int gi = 0; gi < kGroupsPerThread; ++gi)
                {
                    if ((gvalid & (1u << gi)) != 0u)
                    {
                        uint32_t const k = ((gi & 1) == 0) ? (gpk[gi >> 1] & 0xFFFFu) : (gpk[gi >> 1] >> 16);
                        if (static_cast<int32_t>(k >> 8) == hi)
                        {
                            redSmemAddU32(sHist + (k & 0xFFu), 1u);
                        }
                    }
                }
            }
            __syncthreads();
            if (warp == 0)
            {
                int32_t lb = 0;
                int32_t r1 = 0;
                int32_t ex1 = 0;
                warp0Scan256(sHist, rem0, 0, lane, lb, r1, ex1);
                if (lane == 0)
                {
                    sCtl[0] = (hi << 8) | lb;
                    sCtl[1] = r1;
                }
            }
            __syncthreads();
            gThr = sCtl[0];
            gTies = sCtl[1];
            if (tidx < 256)
            {
                sHist[tidx] = 0u;
            }
            __syncthreads();
        }

        uint32_t gtM = 0u;
        uint32_t eqM = 0u;
        if (gvalid != 0u)
        {
#pragma unroll
            for (int gi = 0; gi < kGroupsPerThread; ++gi)
            {
                if ((gvalid & (1u << gi)) != 0u)
                {
                    int32_t const k
                        = static_cast<int32_t>(((gi & 1) == 0) ? (gpk[gi >> 1] & 0xFFFFu) : (gpk[gi >> 1] >> 16));
                    if (k < gThr)
                    {
                        gtM |= (1u << gi);
                    }
                    else if (k == gThr)
                    {
                        eqM |= (1u << gi);
                    }
                }
            }
        }
        int32_t const before = blockScanPacked<kWarps>(tidx, (__popc(gtM) << 16) | __popc(eqM), sWarp);
        int32_t tieR = before & 0xFFFF;
        int32_t slot = (before >> 16) + ((tieR < gTies) ? tieR : gTies);
        if ((gtM | eqM) != 0u)
        {
#pragma unroll
            for (int gi = 0; gi < kGroupsPerThread; ++gi)
            {
                bool take = (gtM & (1u << gi)) != 0u;
                if ((eqM & (1u << gi)) != 0u)
                {
                    if (tieR < gTies)
                    {
                        take = true;
                    }
                    tieR += 1;
                }
                if (take)
                {
                    sWinGrp[slot] = static_cast<uint16_t>(gBase + gi);
                    slot += 1;
                }
            }
        }
        cWin = topK;
        __syncthreads();
    }

    // Stage 2: rank all valid elements of the <= 512 winning groups (1 group per thread).
    uint32_t epk[4] = {};
    uint32_t evalid = 0u;
    if (tidx < cWin)
    {
        int32_t const col0 = static_cast<int32_t>(sWinGrp[tidx]) * 8;
        uint4 const v4 = ldGlobalNcV4U32(scoreRow + col0);
        uint32_t const ws[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            uint32_t const k0 = (col0 + 2 * i < length) ? bf16ToOrderedKey(ws[i]) : 0xFFFFu;
            uint32_t const k1 = (col0 + 2 * i + 1 < length) ? bf16ToOrderedKey(ws[i] >> 16) : 0xFFFFu;
            epk[i] = k0 | (k1 << 16);
            if (col0 + 2 * i < length)
            {
                evalid |= (1u << (2 * i));
                redSmemAddU32(sHist + (k0 >> 8), 1u);
            }
            if (col0 + 2 * i + 1 < length)
            {
                evalid |= (1u << (2 * i + 1));
                redSmemAddU32(sHist + (k1 >> 8), 1u);
            }
        }
    }
    __syncthreads();

    if (warp == 0)
    {
        int32_t hb = 0;
        int32_t r0 = 0;
        int32_t ex0 = 0;
        warp0Scan256(sHist, topK, 0, lane, hb, r0, ex0);
        if (lane == 0)
        {
            sCtl[0] = hb;
            sCtl[1] = r0;
            sCtl[2] = ex0;
        }
    }
    __syncthreads();
    int32_t const hi2 = sCtl[0];
    int32_t const rem2 = sCtl[1];
    int32_t const ex2 = sCtl[2];
    if (tidx < 256)
    {
        sHist[tidx] = 0u;
    }
    __syncthreads();

    int32_t thr2 = (hi2 + 1) << 8;
    int32_t ties2 = 0;
    if (ex2 == 0)
    {
        if (evalid != 0u)
        {
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                if ((evalid & (1u << e)) != 0u)
                {
                    uint32_t const k = ((e & 1) == 0) ? (epk[e >> 1] & 0xFFFFu) : (epk[e >> 1] >> 16);
                    if (static_cast<int32_t>(k >> 8) == hi2)
                    {
                        redSmemAddU32(sHist + (k & 0xFFu), 1u);
                    }
                }
            }
        }
        __syncthreads();
        if (warp == 0)
        {
            int32_t lb = 0;
            int32_t r1 = 0;
            int32_t ex1 = 0;
            warp0Scan256(sHist, rem2, 0, lane, lb, r1, ex1);
            if (lane == 0)
            {
                sCtl[0] = (hi2 << 8) | lb;
                sCtl[1] = r1;
            }
        }
        __syncthreads();
        thr2 = sCtl[0];
        ties2 = sCtl[1];
    }

    uint32_t gt2 = 0u;
    uint32_t eq2 = 0u;
    if (evalid != 0u)
    {
#pragma unroll
        for (int e = 0; e < 8; ++e)
        {
            if ((evalid & (1u << e)) != 0u)
            {
                int32_t const k = static_cast<int32_t>(((e & 1) == 0) ? (epk[e >> 1] & 0xFFFFu) : (epk[e >> 1] >> 16));
                if (k < thr2)
                {
                    gt2 |= (1u << e);
                }
                else if (k == thr2)
                {
                    eq2 |= (1u << e);
                }
            }
        }
    }
    int32_t const before2 = blockScanPacked<kWarps>(tidx, (__popc(gt2) << 16) | __popc(eq2), sWarp);
    int32_t tieR2 = before2 & 0xFFFF;
    int32_t slot2 = (before2 >> 16) + ((tieR2 < ties2) ? tieR2 : ties2);
    if ((gt2 | eq2) != 0u)
    {
        int32_t const col0 = static_cast<int32_t>(sWinGrp[tidx]) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            bool take = (gt2 & (1u << j)) != 0u;
            if ((eq2 & (1u << j)) != 0u)
            {
                if (tieR2 < ties2)
                {
                    take = true;
                }
                tieR2 += 1;
            }
            if (take)
            {
                outRow[slot2] = __ldg(posRow + col0 + j);
                slot2 += 1;
            }
        }
    }
    pdlLaunchDependents(a.usePdl != 0);
#endif
}

// ============================================================================
// 3. Fused Pre-MQA Indexer Metadata Kernel (4 -> 1 parallel SM103 launch)
//    CTAs 0..count-1 derive blocks / valid / optional masked_blocks / ctx / vis
//    / req_ctx across all pageCapacity columns; CTA count concurrently builds
//    DeepGEMM's schedule[numSms + 1, 2] with zero inter-CTA synchronization.
// ============================================================================

struct PreMqaArgs
{
    int32_t const* table;
    int64_t const* tokenReq;
    int64_t const* decodeVis;
    int32_t* blocks;
    int32_t* maskedBlocks;
    int32_t* ctx;
    int32_t* vis;
    uint8_t* valid;
    int32_t* reqCtx;
    int32_t* schedule;
    int64_t tableStride;
    int64_t blocksStride;
    int64_t maskedStride;
    int64_t validStride;
    int32_t count;
    int32_t requestCount;
    int32_t sourcePages;
    int32_t contextRequests;
    int32_t pageCapacity;
    int32_t pps;
    int32_t nextN;
    int32_t numSms;
    int32_t splitKv;
    int32_t splitHeads;
    int32_t emitSchedule;
    int32_t vec4Ok;
    int32_t maskedVec4Ok;
};

constexpr int32_t kDeepGemmMaskedPage = 1 << 30;

template <bool kMasked, bool kPdl>
__global__ __launch_bounds__(256, 4) void preMqaMetadataFusedKernel(PreMqaArgs const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const bidx = blockIdx.x;

    pdlWait(kPdl);

    // Parallel schedule CTA runs independently on CTA `count`.
    if (bidx == a.count)
    {
        if (a.emitSchedule == 0)
        {
            pdlLaunchDependents(kPdl);
            return;
        }
        int const nReq = a.count / a.nextN;
        int const schedNextN = (a.splitHeads != 0) ? 1 : a.nextN;
        int const totalTokens = nReq * schedNextN;

        __shared__ int32_t sPrefix[256];
        if (totalTokens == 0)
        {
            if (tid <= a.numSms)
            {
                a.schedule[tid * 2 + 0] = 0;
                a.schedule[tid * 2 + 1] = 0;
            }
            pdlLaunchDependents(kPdl);
            return;
        }
        int32_t myWork = 0;
        if (tid < nReq)
        {
            int const qLast = tid * a.nextN + (a.nextN - 1);
            int32_t const req = static_cast<int32_t>(__ldg(a.tokenReq + qLast)) - a.contextRequests;
            bool const adm = (req >= 0) && (req < a.requestCount);
            int32_t const end = adm ? static_cast<int32_t>(__ldg(a.decodeVis + qLast)) : 0;
            int32_t const ctxLen = (end > 1) ? end : 1;
            myWork = ((ctxLen + a.splitKv - 1) / a.splitKv) * schedNextN;
        }
        __shared__ int32_t sWsum[8];
        int32_t incl = myWork;
#pragma unroll
        for (int st = 0; st < 5; ++st)
        {
            int32_t const up = __shfl_up_sync(0xFFFFFFFFu, incl, 1 << st);
            if (lane >= (1 << st))
            {
                incl += up;
            }
        }
        if (lane == 31)
        {
            sWsum[warp] = incl;
        }
        __syncthreads();
        int32_t wbefore = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w)
        {
            if (w < warp)
            {
                wbefore += sWsum[w];
            }
        }
        incl += wbefore;
        if (tid < nReq)
        {
            sPrefix[tid] = incl;
        }
        __syncthreads();

        int32_t const totalWork = sPrefix[nReq - 1];
        int32_t const qDiv = totalWork / a.numSms;
        int32_t const rem = totalWork % a.numSms;

        if (tid <= a.numSms)
        {
            int32_t const w = tid * qDiv + ((tid < rem) ? tid : rem);
            int lo = 0;
            int hi = nReq;
            while (lo < hi)
            {
                int const mid = (lo + hi) >> 1;
                if (sPrefix[mid] <= w)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid;
                }
            }
            if (lo < nReq)
            {
                int32_t const before = (lo > 0) ? sPrefix[lo - 1] : 0;
                a.schedule[tid * 2 + 0] = lo * schedNextN;
                a.schedule[tid * 2 + 1] = (w - before) / schedNextN;
            }
            else
            {
                a.schedule[tid * 2 + 0] = totalTokens;
                a.schedule[tid * 2 + 1] = 0;
            }
        }
        pdlLaunchDependents(kPdl);
        return;
    }

    int const q = bidx;
    if (q >= a.count)
    {
        return;
    }

    int32_t const req = static_cast<int32_t>(__ldg(a.tokenReq + q)) - a.contextRequests;
    bool const admitted = (req >= 0) && (req < a.requestCount);
    int32_t const safeReq = (req < 0) ? 0 : ((req >= a.requestCount) ? (a.requestCount - 1) : req);
    int32_t const end = admitted ? static_cast<int32_t>(__ldg(a.decodeVis + q)) : 0;
    int32_t const ctxLen = (end > 1) ? end : 1;

    if (tid == 0)
    {
        a.vis[q] = end;
        a.ctx[q] = ctxLen;
        if (a.splitHeads != 0 && ((q % a.nextN) == (a.nextN - 1)))
        {
            a.reqCtx[q / a.nextN] = ctxLen;
        }
    }

    int32_t const totalPages = a.pageCapacity;
    int32_t const* tRow = a.table + static_cast<int64_t>(safeReq) * a.tableStride;
    int32_t* bRow = a.blocks + static_cast<int64_t>(q) * a.blocksStride;
    int32_t* mRow = kMasked ? (a.maskedBlocks + static_cast<int64_t>(q) * a.maskedStride) : nullptr;
    uint8_t* vRow = a.valid + static_cast<int64_t>(q) * a.validStride;
    bool const okBase = admitted && (a.requestCount > 0);
    int32_t const maskedUnbacked = admitted ? kDeepGemmMaskedPage : 0;

    if (a.pps == 4 && a.vec4Ok != 0 && (!kMasked || a.maskedVec4Ok != 0))
    {
        int32_t const fullGroups = totalPages >> 2;
        for (int32_t src = tid; src < fullGroups; src += 256)
        {
            bool const validSrc = okBase && (src < a.sourcePages);
            int32_t const phys = validSrc ? __ldg(tRow + src) : -1;
            bool const backed = validSrc && (phys >= 0);
            int32_t const b0 = backed ? (phys << 2) : 0;
            int4 const bVec = backed ? make_int4(b0, b0 + 1, b0 + 2, b0 + 3) : make_int4(0, 0, 0, 0);
            reinterpret_cast<int4*>(bRow)[src] = bVec;
            reinterpret_cast<uint32_t*>(vRow)[src] = backed ? 0x01010101u : 0u;
            if constexpr (kMasked)
            {
                reinterpret_cast<int4*>(mRow)[src]
                    = backed ? bVec : make_int4(maskedUnbacked, maskedUnbacked, maskedUnbacked, maskedUnbacked);
            }
        }
        int32_t const tailBase = fullGroups << 2;
        if (tid < (totalPages - tailBase))
        {
            int32_t const offs = tailBase + tid;
            int32_t const src = offs >> 2;
            bool const validSrc = okBase && (src < a.sourcePages);
            int32_t const phys = validSrc ? __ldg(tRow + src) : -1;
            bool const backed = validSrc && (phys >= 0);
            int32_t const native = backed ? ((phys << 2) | (offs & 3)) : 0;
            bRow[offs] = native;
            vRow[offs] = backed ? 1u : 0u;
            if constexpr (kMasked)
            {
                mRow[offs] = backed ? native : maskedUnbacked;
            }
        }
    }
    else
    {
        int32_t const pps = a.pps;
        bool const ppsPow2 = (pps > 0) && ((pps & (pps - 1)) == 0);
        int32_t const ppsShift = ppsPow2 ? (__ffs(pps) - 1) : 0;
        int32_t const ppsMask = pps - 1;
        for (int32_t offs = tid; offs < totalPages; offs += 256)
        {
            int32_t const src = ppsPow2 ? (offs >> ppsShift) : (offs / pps);
            int32_t const rem = ppsPow2 ? (offs & ppsMask) : (offs - src * pps);
            bool const validSrc = okBase && (src < a.sourcePages);
            int32_t const phys = validSrc ? __ldg(tRow + src) : -1;
            bool const backed = validSrc && (phys >= 0);
            int32_t const native = backed ? (phys * pps + rem) : 0;
            bRow[offs] = native;
            vRow[offs] = backed ? 1u : 0u;
            if constexpr (kMasked)
            {
                mRow[offs] = backed ? native : maskedUnbacked;
            }
        }
    }
    pdlLaunchDependents(kPdl);
#endif
}

} // namespace

bool isSupported()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    static std::array<std::atomic<int>, kMaxDevices> cached{};
    int const device = common::getDevice();
    if (device >= 0 && device < kMaxDevices)
    {
        int const known = cached[device].load(std::memory_order_acquire);
        if (known != 0)
        {
            return known == 1;
        }
    }
    bool supported = (common::getSMVersion() == 103);
    if (supported)
    {
        // All six SM103 CSA2 kernels are compiled into the same csa2_indexer_sm103_src
        // object library with the same sm_103a architecture target, so probing one kernel
        // verifies SM103 binary availability for the whole suite.
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(&attributes, sparseTopkBlocksKernel<false>) != cudaSuccess)
        {
            static_cast<void>(cudaGetLastError());
            supported = false;
        }
    }
    if (device >= 0 && device < kMaxDevices)
    {
        cached[device].store(supported ? 1 : 2, std::memory_order_release);
    }
    return supported;
#endif
}

void runSparseTopkBlocks(SparseTopkBlocksParams const& params, cudaStream_t stream)
{
    if (params.rows <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(params.rows == 1 || params.outStride >= kSparseTopkK,
        "runSparseTopkBlocks: multi-row output requires outStride >= 512");
    SparseTopkArgs args{};
    args.logits = params.logits;
    args.counts = params.counts;
    args.sparseBlocks = params.sparseBlocks;
    args.out = params.out;
    args.logitStride = params.logitStride;
    args.blkStride = params.blkStride;
    args.outStride = params.outStride;
    args.rows = params.rows;

    dim3 const grid(static_cast<unsigned int>(params.rows), 1, 1);
    if (params.enablePdl)
    {
        common::launchWithPdl(
            "csa2_sparse_topk_blocks", true, sparseTopkBlocksKernel<true>, grid, dim3(256), 0, stream, args);
    }
    else
    {
        common::launchWithPdl(
            "csa2_sparse_topk_blocks", false, sparseTopkBlocksKernel<false>, grid, dim3(256), 0, stream, args);
    }
}

void runMappedRadixTopk(MappedRadixTopkParams const& params, cudaStream_t stream)
{
    if (params.rows <= 0)
    {
        return;
    }
    MappedTopkArgs args{};
    args.scores = params.scores;
    args.counts = params.counts;
    args.positions = params.positions;
    args.out = params.out;
    args.scoreStride = params.scoreStride;
    args.posStride = params.posStride;
    args.rows = params.rows;
    args.width = params.width;
    args.topK = params.topK;
    args.usePdl = params.enablePdl ? 1 : 0;

    dim3 const grid(static_cast<unsigned int>(params.rows), 1, 1);
    common::launchWithPdl(
        "csa2_mapped_radix_topk", params.enablePdl, mappedRadixTopkKernel, grid, dim3(512), 0, stream, args);
}

void runPreMqaMetadata(PreMqaMetadataParams const& params, cudaStream_t stream)
{
    if (params.count <= 0)
    {
        return;
    }
    PreMqaArgs args{};
    args.table = params.table;
    args.tokenReq = params.tokenReq;
    args.decodeVis = params.decodeVis;
    args.blocks = params.blocks;
    args.maskedBlocks = params.maskedBlocks;
    args.ctx = params.ctx;
    args.vis = params.vis;
    args.valid = params.valid;
    args.reqCtx = params.reqCtx;
    args.schedule = params.schedule;
    args.tableStride = params.tableStride;
    args.blocksStride = params.blocksStride;
    args.maskedStride = params.maskedStride;
    args.validStride = params.validStride;
    args.count = params.count;
    args.requestCount = params.requestCount;
    args.sourcePages = params.sourcePages;
    args.contextRequests = params.contextRequests;
    args.pageCapacity = params.pageCapacity;
    args.pps = params.pps;
    args.nextN = params.nextN;
    args.numSms = params.numSms;
    args.splitKv = params.splitKv;
    args.splitHeads = params.splitHeads ? 1 : 0;
    args.emitSchedule = params.emitSchedule ? 1 : 0;
    args.vec4Ok = params.vec4Ok ? 1 : 0;
    args.maskedVec4Ok = params.maskedVec4Ok ? 1 : 0;

    dim3 const grid(static_cast<uint32_t>(params.count + (params.emitSchedule ? 1 : 0)), 1, 1);
    bool const masked = params.maskedBlocks != nullptr;
    if (masked)
    {
        if (params.enablePdl)
        {
            common::launchWithPdl(
                "csa2_pre_mqa_metadata", true, preMqaMetadataFusedKernel<true, true>, grid, dim3(256), 0, stream, args);
        }
        else
        {
            common::launchWithPdl("csa2_pre_mqa_metadata", false, preMqaMetadataFusedKernel<true, false>, grid,
                dim3(256), 0, stream, args);
        }
    }
    else
    {
        if (params.enablePdl)
        {
            common::launchWithPdl("csa2_pre_mqa_metadata", true, preMqaMetadataFusedKernel<false, true>, grid,
                dim3(256), 0, stream, args);
        }
        else
        {
            common::launchWithPdl("csa2_pre_mqa_metadata", false, preMqaMetadataFusedKernel<false, false>, grid,
                dim3(256), 0, stream, args);
        }
    }
}

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
