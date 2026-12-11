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

#include <cuda_bf16.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer
{

namespace
{

using namespace detail;

// ============================================================================
// 1. Fused Staging Compaction and Deduplication (SM103)
//    256-thread zero-spill compaction & dedup replacing StageCompact +
//    StageDedup in one launch with aligned-8 anchor semantics, Block-8 fast
//    probe, all-valid fast path, and 4096-slot SMEM hash table.
// ============================================================================

struct StageCompactDedupArgs
{
    int64_t const* __restrict__ swaSlots;
    int32_t const* __restrict__ mainLogical;
    void const* __restrict__ requests;
    int64_t const* __restrict__ visible;
    int32_t const* __restrict__ table;
    int32_t* __restrict__ reuseSwaTag;
    int32_t* __restrict__ srcDesc;
    int32_t* __restrict__ ownBlocks;
    int32_t* __restrict__ lengths;
    int32_t* __restrict__ indices;
    int64_t swaRs;
    int64_t mainRs;
    int64_t rtagRs;
    int64_t descRs;
    int64_t idxRs;
    int64_t swaCap;
    int64_t mainCap;
    int32_t tableRows;
    int32_t tableCols;
    int64_t tableStride;
    int32_t pageShift;
    int32_t pageMask;
    int64_t maxPositions;
    int32_t bankExtra;
    int32_t count;
    int32_t swaWidth;
    int32_t mainWidth;
    int32_t capacity;
    int32_t block8Aligned;
};

template <typename ReqT>
__device__ __forceinline__ int64_t loadReq(void const* ptr, int idx)
{
    return static_cast<int64_t>(__ldg(reinterpret_cast<ReqT const*>(ptr) + idx));
}

template <typename ReqT, bool kPdl>
__global__ __launch_bounds__(256, 4) void stageCompactDedupKernel(StageCompactDedupArgs const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    constexpr int kHashBits = 12;
    constexpr int kHashSize = 1 << kHashBits;
    constexpr int kHashMask = kHashSize - 1;
    constexpr int kProbes = 32;

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const q = blockIdx.x;
    if (q >= a.count)
    {
        return;
    }

    __shared__ __align__(16) int32_t sAncBlk[64];
    __shared__ __align__(16) int64_t sAncSwaSlot[128];
    __shared__ __align__(16) uint16_t sAncSwaDst[128];
    __shared__ __align__(16) int32_t sOwnBits[8];
    __shared__ __align__(16) int32_t sWcnt[3 * 8];
    __shared__ __align__(16) int32_t sHkeys[kHashSize];
    __shared__ __align__(16) uint16_t sHdsts[kHashSize];

    pdlWait(kPdl);

    // Aligned-8 group anchor: earliest contiguous query of the same request in [q & ~7, q].
    int64_t const req = loadReq<ReqT>(a.requests, q);
    int ancQ = q;
    int const groupOff = q & 7;
    bool searching = true;
#pragma unroll
    for (int step = 1; step < 8; ++step)
    {
        if (searching && groupOff >= step)
        {
            if (loadReq<ReqT>(a.requests, q - step) == req)
            {
                ancQ = q - step;
            }
            else
            {
                searching = false;
            }
        }
    }

    bool const reqOk = (req >= 0) && (req < static_cast<int64_t>(a.tableRows));
    int32_t const* tRow = reqOk ? (a.table + req * a.tableStride) : nullptr;
    int32_t const* qMrow = a.mainLogical + static_cast<int64_t>(q) * a.mainRs;
    int32_t const* aMrow = (ancQ != q) ? (a.mainLogical + static_cast<int64_t>(ancQ) * a.mainRs) : nullptr;
    int64_t const qVis = __ldg(a.visible + q);
    int64_t const aVis = (ancQ != q) ? __ldg(a.visible + ancQ) : qVis;
    int32_t const extraCap = a.capacity - 128;

    bool const geomStd = reqOk && (a.block8Aligned != 0) && (a.swaWidth == 128) && (a.mainWidth == 512)
        && (a.capacity == 640) && (a.pageShift >= 3);

    // 1-instruction fast Block-8 probe (Full layers vs Reindex layers).
    bool maybeB8 = false;
    if (geomStd)
    {
        int4 const probeQ0 = __ldg(reinterpret_cast<int4 const*>(qMrow) + 0);
        int4 const probeQ1 = __ldg(reinterpret_cast<int4 const*>(qMrow) + 1);
        maybeB8 = ((probeQ0.x & 7) == 0) && (probeQ0.y == probeQ0.x + 1) && (probeQ0.z == probeQ0.x + 2)
            && (probeQ0.w == probeQ0.x + 3) && (probeQ1.x == probeQ0.x + 4) && (probeQ1.w == probeQ0.x + 7);
        if (maybeB8 && ancQ != q)
        {
            int4 const probeA0 = __ldg(reinterpret_cast<int4 const*>(aMrow) + 0);
            maybeB8 = ((probeA0.x & 7) == 0) && (probeA0.y == probeA0.x + 1) && (probeA0.w == probeA0.x + 3);
        }
    }

    // Fast Block-8 path.
    if (maybeB8)
    {
        int64_t qSwa = -1LL;
        int32_t qBase4 = -1;
        int32_t qSl0 = -1;
        bool okLocal = true;

        if (tid < 128)
        {
            int const half = tid & 1;
            qSwa = __ldg(a.swaSlots + static_cast<int64_t>(q) * a.swaRs + tid);
            int4 const m4 = __ldg(reinterpret_cast<int4 const*>(qMrow) + tid);
            qBase4 = m4.x - (half << 2);
            int32_t const pbase = __shfl_xor_sync(0xFFFFFFFFu, qBase4, 1);
            bool const c4 = (qSwa >= 0) && (qSwa < a.swaCap) && ((qBase4 & 7) == 0) && (m4.y == m4.x + 1)
                && (m4.z == m4.x + 2) && (m4.w == m4.x + 3) && (qBase4 >= 0)
                && (static_cast<int64_t>(qBase4 + 7) < qVis) && (static_cast<int64_t>(qBase4 + 7) < a.maxPositions)
                && (pbase == qBase4);
            int32_t const pg = qBase4 >> a.pageShift;
            bool const pgOk = c4 && (pg < a.tableCols);
            int32_t const phSelf = (pgOk && half == 0) ? __ldg(tRow + pg) : -1;
            int32_t const ph = __shfl_sync(0xFFFFFFFFu, phSelf, lane & ~1);
            int64_t const qSl64 = (static_cast<int64_t>(ph) << a.pageShift) | (qBase4 & a.pageMask);
            okLocal = pgOk && (ph >= 0) && (qSl64 >= 0) && (qSl64 + 7 < a.mainCap);
            qSl0 = okLocal ? static_cast<int32_t>(qSl64) : -1;
        }
        else if (ancQ != q)
        {
            int const atid = tid - 128;
            int const half = atid & 1;
            int64_t const aSwa = __ldg(a.swaSlots + static_cast<int64_t>(ancQ) * a.swaRs + atid);
            int4 const m4 = __ldg(reinterpret_cast<int4 const*>(aMrow) + atid);
            int32_t const abase4 = m4.x - (half << 2);
            int32_t const pbase = __shfl_xor_sync(0xFFFFFFFFu, abase4, 1);
            bool const c4 = (aSwa >= 0) && (aSwa < a.swaCap) && ((abase4 & 7) == 0) && (m4.y == m4.x + 1)
                && (m4.z == m4.x + 2) && (m4.w == m4.x + 3) && (abase4 >= 0)
                && (static_cast<int64_t>(abase4 + 7) < aVis) && (static_cast<int64_t>(abase4 + 7) < a.maxPositions)
                && (pbase == abase4);
            int32_t const pg = abase4 >> a.pageShift;
            bool const pgOk = c4 && (pg < a.tableCols);
            int32_t const phSelf = (pgOk && half == 0) ? __ldg(tRow + pg) : -1;
            int32_t const ph = __shfl_sync(0xFFFFFFFFu, phSelf, lane & ~1);
            int64_t const asl64 = (static_cast<int64_t>(ph) << a.pageShift) | (abase4 & a.pageMask);
            okLocal = pgOk && (ph >= 0) && (asl64 >= 0) && (asl64 + 7 < a.mainCap);
            sAncSwaSlot[atid] = aSwa;
            if (half == 0)
            {
                sAncBlk[atid >> 1] = abase4;
            }
        }

        if (__syncthreads_and(okLocal))
        {
            int32_t* descR = a.srcDesc + static_cast<int64_t>(q) * a.descRs;
            int32_t* idxR = a.indices + static_cast<int64_t>(q) * a.idxRs;
            int32_t* rtagR = a.reuseSwaTag + static_cast<int64_t>(q) * a.rtagRs;
            if (tid == 0)
            {
                a.lengths[q] = 640;
            }

            if (ancQ == q)
            {
                if (tid < 128)
                {
                    int const half = tid & 1;
                    descR[tid] = static_cast<int32_t>(qSwa) | (1 << 30);
                    rtagR[tid] = tid;
                    idxR[tid] = q * 128 + tid;
                    int32_t const ds = qSl0 + (half << 2);
                    int32_t const qi = a.bankExtra + q * extraCap + (tid << 2);
                    stGlobalNaV4S32(descR + 128 + (tid << 2), ds, ds + 1, ds + 2, ds + 3);
                    stGlobalNaV4S32(idxR + 128 + (tid << 2), qi, qi + 1, qi + 2, qi + 3);
                    if (tid == 0)
                    {
                        a.ownBlocks[q] = 0xF;
                    }
                }
            }
            else
            {
                int32_t ownMask = 0;
                if (tid < 128)
                {
                    int const half = tid & 1;
                    int const shifted = tid + (q - ancQ);
                    if (shifted < 128 && sAncSwaSlot[shifted] == qSwa)
                    {
                        descR[tid] = -1;
                        rtagR[tid] = -1;
                        idxR[tid] = ancQ * 128 + shifted;
                    }
                    else
                    {
                        descR[tid] = static_cast<int32_t>(qSwa) | (1 << 30);
                        rtagR[tid] = tid;
                        idxR[tid] = q * 128 + tid;
                        ownMask = 1 << (tid >> 5);
                    }
                    int32_t const ancBLo = sAncBlk[lane];
                    int32_t const ancBHi = sAncBlk[lane + 32];
                    int32_t matchBlk = -1;
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                    {
                        int32_t const queryB = __shfl_sync(0xFFFFFFFFu, qBase4, j * 2);
                        uint32_t const mLo = __ballot_sync(0xFFFFFFFFu, ancBLo == queryB);
                        uint32_t const mHi = __ballot_sync(0xFFFFFFFFu, ancBHi == queryB);
                        if ((lane >> 1) == j)
                        {
                            matchBlk = mLo ? (__ffs(mLo) - 1) : (mHi ? (32 + __ffs(mHi) - 1) : -1);
                        }
                    }
                    if (matchBlk >= 0)
                    {
                        int32_t const ai = a.bankExtra + ancQ * extraCap + (matchBlk << 3) + (half << 2);
                        stGlobalNaV4S32(descR + 128 + (tid << 2), -1, -1, -1, -1);
                        stGlobalNaV4S32(idxR + 128 + (tid << 2), ai, ai + 1, ai + 2, ai + 3);
                    }
                    else
                    {
                        int32_t const ds = qSl0 + (half << 2);
                        int32_t const qi = a.bankExtra + q * extraCap + (tid << 2);
                        stGlobalNaV4S32(descR + 128 + (tid << 2), ds, ds + 1, ds + 2, ds + 3);
                        stGlobalNaV4S32(idxR + 128 + (tid << 2), qi, qi + 1, qi + 2, qi + 3);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    ownMask |= __shfl_xor_sync(0xFFFFFFFFu, ownMask, off);
                }
                if (lane == 0)
                {
                    sOwnBits[warp] = ownMask;
                }
                __syncthreads();
                if (tid == 0)
                {
                    a.ownBlocks[q] = sOwnBits[0] | sOwnBits[1] | sOwnBits[2] | sOwnBits[3];
                }
            }
            pdlLaunchDependents(kPdl);
            return;
        }
    }

    // 256-thread parallel Reindex / General path.
    if (ancQ != q)
    {
        uint4 const neg1 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        uint4* hk4 = reinterpret_cast<uint4*>(sHkeys);
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            hk4[e * 256 + tid] = neg1;
        }
        if (tid < 128)
        {
            sAncSwaSlot[tid] = -1LL;
            sAncSwaDst[tid] = 0xFFFFu;
        }
    }

    int64_t qSwa = -1LL;
    bool qSwaOk = false;
    if (tid < a.swaWidth)
    {
        qSwa = __ldg(a.swaSlots + static_cast<int64_t>(q) * a.swaRs + tid);
        qSwaOk = (qSwa >= 0 && qSwa < a.swaCap);
    }

    int32_t const maxMain = min(a.mainWidth, max(0, a.capacity - a.swaWidth));
    int32_t qSl[2] = {-1, -1};
    bool qOk[2] = {false, false};
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int const mc = i * 256 + tid;
        int32_t const lg = (reqOk && mc < maxMain) ? __ldg(qMrow + mc) : -1;
        if (lg >= 0 && static_cast<int64_t>(lg) < qVis && static_cast<int64_t>(lg) < a.maxPositions)
        {
            int32_t const pg = lg >> a.pageShift;
            if (pg < a.tableCols)
            {
                int32_t const ph = __ldg(tRow + pg);
                if (ph >= 0)
                {
                    int64_t const sl64 = (static_cast<int64_t>(ph) << a.pageShift) | (lg & a.pageMask);
                    if (sl64 >= 0 && sl64 < a.mainCap)
                    {
                        qSl[i] = static_cast<int32_t>(sl64);
                        qOk[i] = true;
                    }
                }
            }
        }
    }

    int64_t aSwa = -1LL;
    bool aSwaOk = false;
    int32_t aSl[2] = {-1, -1};
    bool aOk[2] = {false, false};
    if (ancQ != q)
    {
        if (tid < a.swaWidth)
        {
            aSwa = __ldg(a.swaSlots + static_cast<int64_t>(ancQ) * a.swaRs + tid);
            aSwaOk = (aSwa >= 0 && aSwa < a.swaCap);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            int const mc = i * 256 + tid;
            int32_t const lg = (reqOk && mc < maxMain) ? __ldg(aMrow + mc) : -1;
            if (lg >= 0 && static_cast<int64_t>(lg) < aVis && static_cast<int64_t>(lg) < a.maxPositions)
            {
                int32_t const pg = lg >> a.pageShift;
                if (pg < a.tableCols)
                {
                    int32_t const ph = __ldg(tRow + pg);
                    if (ph >= 0)
                    {
                        int64_t const sl64 = (static_cast<int64_t>(ph) << a.pageShift) | (lg & a.pageMask);
                        if (sl64 >= 0 && sl64 < a.mainCap)
                        {
                            aSl[i] = static_cast<int32_t>(sl64);
                            aOk[i] = true;
                        }
                    }
                }
            }
        }
    }

    bool const localAllv = reqOk && (a.swaWidth == 128) && (a.mainWidth == 512) && (a.capacity == 640)
        && ((tid >= 128) || qSwaOk) && qOk[0] && qOk[1]
        && ((ancQ == q) || (((tid >= 128) || aSwaOk) && aOk[0] && aOk[1]));

    int32_t* descR = a.srcDesc + static_cast<int64_t>(q) * a.descRs;
    int32_t* idxR = a.indices + static_cast<int64_t>(q) * a.idxRs;
    int32_t* rtagR = a.reuseSwaTag + static_cast<int64_t>(q) * a.rtagRs;

    // All-valid zero-ballot fast path (also synchronizes sHkeys clear via __syncthreads_and).
    if (__syncthreads_and(localAllv))
    {
        if (tid == 0)
        {
            a.lengths[q] = 640;
        }
        if (ancQ == q)
        {
            if (tid < 128)
            {
                descR[tid] = static_cast<int32_t>(qSwa) | (1 << 30);
                rtagR[tid] = tid;
                idxR[tid] = q * 128 + tid;
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                int const mc = i * 256 + tid;
                descR[128 + mc] = qSl[i];
                idxR[128 + mc] = a.bankExtra + q * extraCap + mc;
            }
            if (tid == 0)
            {
                a.ownBlocks[q] = 0xF;
            }
            pdlLaunchDependents(kPdl);
            return;
        }

        if (tid < 128)
        {
            sAncSwaSlot[tid] = aSwa;
            sAncSwaDst[tid] = static_cast<uint16_t>(tid);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            int32_t const sl = aSl[i];
            uint16_t const dk = static_cast<uint16_t>(128 + i * 256 + tid);
            int32_t entry = static_cast<int32_t>((static_cast<uint32_t>(sl) * 2654435761u) >> (32 - kHashBits));
            for (int pr = 0; pr < kProbes; ++pr)
            {
                int32_t const prev = casSmemS32(&sHkeys[entry], -1, sl);
                if (prev == -1)
                {
                    sHdsts[entry] = dk;
                    break;
                }
                if (prev == sl)
                {
                    break;
                }
                entry = (entry + 1) & kHashMask;
            }
        }
        __syncthreads();

        int32_t ownMask = 0;
        if (tid < 128)
        {
            int const shifted = tid + (q - ancQ);
            if (shifted < 128 && sAncSwaSlot[shifted] == qSwa)
            {
                descR[tid] = -1;
                rtagR[tid] = -1;
                idxR[tid] = ancQ * 128 + shifted;
            }
            else
            {
                descR[tid] = static_cast<int32_t>(qSwa) | (1 << 30);
                rtagR[tid] = tid;
                idxR[tid] = q * 128 + tid;
                ownMask = 1 << (tid >> 5);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            int const mc = i * 256 + tid;
            int32_t const sl = qSl[i];
            int32_t ancDst = -1;
            int32_t entry = static_cast<int32_t>((static_cast<uint32_t>(sl) * 2654435761u) >> (32 - kHashBits));
            for (int pr = 0; pr < kProbes; ++pr)
            {
                int32_t const stored = sHkeys[entry];
                if (stored == sl)
                {
                    ancDst = static_cast<int32_t>(sHdsts[entry]);
                    break;
                }
                if (stored == -1)
                {
                    break;
                }
                entry = (entry + 1) & kHashMask;
            }
            if (ancDst >= 128)
            {
                descR[128 + mc] = -1;
                idxR[128 + mc] = a.bankExtra + ancQ * extraCap + (ancDst - 128);
            }
            else
            {
                descR[128 + mc] = sl;
                idxR[128 + mc] = a.bankExtra + q * extraCap + mc;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            ownMask |= __shfl_xor_sync(0xFFFFFFFFu, ownMask, off);
        }
        if (lane == 0)
        {
            sOwnBits[warp] = ownMask;
        }
        __syncthreads();
        if (tid == 0)
        {
            a.ownBlocks[q] = sOwnBits[0] | sOwnBits[1] | sOwnBits[2] | sOwnBits[3];
        }
        pdlLaunchDependents(kPdl);
        return;
    }

    // General partial-valid compaction and deduplication path.
    uint32_t const below = (1u << lane) - 1u;
    int32_t const cap = a.capacity;
    if (ancQ != q)
    {
        uint32_t const b0 = __ballot_sync(0xFFFFFFFFu, (tid < 128) && aSwaOk);
        uint32_t const b1 = __ballot_sync(0xFFFFFFFFu, aOk[0]);
        uint32_t const b2 = __ballot_sync(0xFFFFFFFFu, aOk[1]);
        int32_t const p0 = __popc(b0 & below);
        int32_t const p1 = __popc(b1 & below);
        int32_t const p2 = __popc(b2 & below);
        if (lane == 0)
        {
            sWcnt[0 * 8 + warp] = __popc(b0);
            sWcnt[1 * 8 + warp] = __popc(b1);
            sWcnt[2 * 8 + warp] = __popc(b2);
        }
        __syncthreads();
        int32_t baseK[3];
        int32_t run = 0;
#pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int32_t woff = 0;
            int32_t sumk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w)
            {
                int32_t const v = sWcnt[k * 8 + w];
                if (w < warp)
                {
                    woff += v;
                }
                sumk += v;
            }
            baseK[k] = run + woff;
            run += sumk;
        }
        if (tid < 128 && aSwaOk)
        {
            sAncSwaSlot[tid] = aSwa;
            sAncSwaDst[tid] = static_cast<uint16_t>(baseK[0] + p0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            if (aOk[i])
            {
                int32_t const sl = aSl[i];
                uint16_t const ad = static_cast<uint16_t>(baseK[i + 1] + (i == 0 ? p1 : p2));
                int32_t entry = static_cast<int32_t>((static_cast<uint32_t>(sl) * 2654435761u) >> (32 - kHashBits));
                for (int pr = 0; pr < kProbes; ++pr)
                {
                    int32_t const prev = casSmemS32(&sHkeys[entry], -1, sl);
                    if (prev == -1)
                    {
                        sHdsts[entry] = ad;
                        break;
                    }
                    if (prev == sl)
                    {
                        break;
                    }
                    entry = (entry + 1) & kHashMask;
                }
            }
        }
        __syncthreads();
    }

    uint32_t const qb0 = __ballot_sync(0xFFFFFFFFu, (tid < 128) && qSwaOk);
    uint32_t const qb1 = __ballot_sync(0xFFFFFFFFu, qOk[0]);
    uint32_t const qb2 = __ballot_sync(0xFFFFFFFFu, qOk[1]);
    int32_t const qp0 = __popc(qb0 & below);
    int32_t const qp1 = __popc(qb1 & below);
    int32_t const qp2 = __popc(qb2 & below);
    if (lane == 0)
    {
        sWcnt[0 * 8 + warp] = __popc(qb0);
        sWcnt[1 * 8 + warp] = __popc(qb1);
        sWcnt[2 * 8 + warp] = __popc(qb2);
    }
    __syncthreads();
    int32_t qbase[3];
    int32_t total = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        int32_t woff = 0;
        int32_t sumk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w)
        {
            int32_t const v = sWcnt[k * 8 + w];
            if (w < warp)
            {
                woff += v;
            }
            sumk += v;
        }
        qbase[k] = total + woff;
        total += sumk;
    }
    if (tid == 0)
    {
        a.lengths[q] = (total < 1) ? 1 : total;
    }

    int32_t ownMask = 0;
    if (ancQ == q)
    {
        if (tid < 128 && qSwaOk)
        {
            int32_t const d0 = qbase[0] + qp0;
            descR[d0] = static_cast<int32_t>(qSwa) | (1 << 30);
            rtagR[d0] = tid;
            idxR[d0] = q * 128 + d0;
            ownMask = 1 << (d0 >> 5);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            if (qOk[i])
            {
                int32_t const dk = qbase[i + 1] + (i == 0 ? qp1 : qp2);
                descR[dk] = qSl[i];
                if (dk < 128)
                {
                    rtagR[dk] = -1;
                }
                idxR[dk] = (dk < 128) ? (q * 128 + dk) : (a.bankExtra + q * extraCap + dk - 128);
            }
        }
    }
    else
    {
        int const shift = q - ancQ;
        if (tid < 128 && qSwaOk)
        {
            int32_t const d0 = qbase[0] + qp0;
            int32_t ancDst = -1;
            int const shifted = tid + shift;
            if (shifted < a.swaWidth && sAncSwaSlot[shifted] == qSwa)
            {
                uint16_t const raw = sAncSwaDst[shifted];
                if (raw != 0xFFFFu)
                {
                    ancDst = static_cast<int32_t>(raw);
                }
            }
            if (ancDst >= 0)
            {
                descR[d0] = -1;
                rtagR[d0] = -1;
                idxR[d0] = ancQ * 128 + ancDst;
            }
            else
            {
                descR[d0] = static_cast<int32_t>(qSwa) | (1 << 30);
                rtagR[d0] = tid;
                idxR[d0] = q * 128 + d0;
                ownMask = 1 << (d0 >> 5);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            if (qOk[i])
            {
                int32_t const dk = qbase[i + 1] + (i == 0 ? qp1 : qp2);
                int32_t const sl = qSl[i];
                int32_t ancDst = -1;
                int32_t entry = static_cast<int32_t>((static_cast<uint32_t>(sl) * 2654435761u) >> (32 - kHashBits));
                for (int pr = 0; pr < kProbes; ++pr)
                {
                    int32_t const stored = sHkeys[entry];
                    if (stored == sl)
                    {
                        ancDst = static_cast<int32_t>(sHdsts[entry]);
                        break;
                    }
                    if (stored == -1)
                    {
                        break;
                    }
                    entry = (entry + 1) & kHashMask;
                }
                bool const samePool = ((ancDst < 128) && (dk < 128)) || ((ancDst >= 128) && (dk >= 128));
                if (ancDst >= 0 && samePool)
                {
                    descR[dk] = -1;
                    if (dk < 128)
                    {
                        rtagR[dk] = -1;
                    }
                    idxR[dk] = (ancDst < 128) ? (ancQ * 128 + ancDst) : (a.bankExtra + ancQ * extraCap + ancDst - 128);
                }
                else
                {
                    descR[dk] = sl;
                    if (dk < 128)
                    {
                        rtagR[dk] = -1;
                    }
                    idxR[dk] = (dk < 128) ? (q * 128 + dk) : (a.bankExtra + q * extraCap + dk - 128);
                }
            }
        }
    }
    if (total < cap)
    {
        for (int r = tid; r < cap; r += 256)
        {
            if (r >= total)
            {
                if (r < 128)
                {
                    rtagR[r] = -1;
                }
                if (r == 0 && total == 0)
                {
                    descR[0] = -2;
                    idxR[0] = q * 128;
                }
                else
                {
                    descR[r] = -1;
                    idxR[r] = -1;
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        ownMask |= __shfl_xor_sync(0xFFFFFFFFu, ownMask, off);
    }
    if (lane == 0)
    {
        sOwnBits[warp] = ownMask;
    }
    __syncthreads();
    if (tid == 0)
    {
        a.ownBlocks[q] = sOwnBits[0] | sOwnBits[1] | sOwnBits[2] | sOwnBits[3] | sOwnBits[4] | sOwnBits[5] | sOwnBits[6]
            | sOwnBits[7];
    }
    pdlLaunchDependents(kPdl);
#endif
}

// ============================================================================
// 2. Dynamic-Scale FP8 Stage Dequantization (SM103)
//    Single-launch 8-warp ILP=2 dequantization with pow2 F16 fast path, exact
//    FP32 fallback, staging-group reuse with per-layer SWA slot revalidation &
//    scale-change restaging, and optional Q rescale fixup.
// ============================================================================

#if !defined(PLACEHOLDER_KERNELS)

__device__ __forceinline__ void ldGlobalNcL2128BV8U32(void const* ptr, uint32_t& r0, uint32_t& r1, uint32_t& r2,
    uint32_t& r3, uint32_t& r4, uint32_t& r5, uint32_t& r6, uint32_t& r7)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L2::128B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
#else
    uint4 const a = ldGlobalNcV4U32(ptr);
    uint4 const b = ldGlobalNcV4U32(reinterpret_cast<uint8_t const*>(ptr) + 16);
    r0 = a.x;
    r1 = a.y;
    r2 = a.z;
    r3 = a.w;
    r4 = b.x;
    r5 = b.y;
    r6 = b.z;
    r7 = b.w;
#endif
}

__device__ __forceinline__ void stGlobalNaV8U32(
    void* ptr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(r0), "r"(r1),
                 "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6), "r"(r7)
                 : "memory");
#else
    uint4* p = reinterpret_cast<uint4*>(ptr);
    p[0] = make_uint4(r0, r1, r2, r3);
    p[1] = make_uint4(r4, r5, r6, r7);
#endif
}

__device__ __forceinline__ void stGlobalNaEfV8U32(void* ptr, uint64_t pol, uint32_t r0, uint32_t r1, uint32_t r2,
    uint32_t r3, uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;" ::"l"(ptr),
                 "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6), "r"(r7), "l"(pol)
                 : "memory");
#else
    static_cast<void>(pol);
    stGlobalNaV8U32(ptr, r0, r1, r2, r3, r4, r5, r6, r7);
#endif
}

__device__ __forceinline__ uint32_t f16x2Splat(float v)
{
    uint32_t out = 0u;
    asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ void e4m3x2ToF32(uint32_t src, float& lo, float& hi)
{
    asm("{\n\t.reg .b16 s, a, b;\n\t.reg .b32 h;\n\t"
        "cvt.u16.u32 s, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 h, s;\n\t"
        "mov.b32 {a, b}, h;\n\t"
        "cvt.f32.f16 %0, a;\n\t"
        "cvt.f32.f16 %1, b;\n\t}"
        : "=f"(lo), "=f"(hi)
        : "r"(src));
}

__device__ __forceinline__ void e2m1x2ToF32(uint32_t src, float& lo, float& hi)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{\n\t.reg .b8 s;\n\t.reg .b16 a, b;\n\t.reg .b32 h;\n\t"
        "cvt.u8.u32 s, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 h, s;\n\t"
        "mov.b32 {a, b}, h;\n\t"
        "cvt.f32.f16 %0, a;\n\t"
        "cvt.f32.f16 %1, b;\n\t}"
        : "=f"(lo), "=f"(hi)
        : "r"(src));
#else
    static_cast<void>(src);
    lo = 0.F;
    hi = 0.F;
#endif
}

__device__ __forceinline__ uint32_t f32x2ToE4m3x2(float lo, float hi)
{
    uint32_t out = 0u;
    asm("{\n\t.reg .b16 h;\n\tcvt.rn.satfinite.e4m3x2.f32 h, %2, %1;\n\tcvt.u32.u16 %0, h;\n\t}"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float ue8m0ToF32(uint32_t scaleByte)
{
    uint32_t const byte = scaleByte & 0xFFu;
    uint32_t const bits = (byte == 0u) ? 0x00400000u : (byte << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void fastMainX16Pow2(uint32_t w0, uint32_t w1, uint32_t scaleByte, uint32_t quantF16x2,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{\n\t"
        ".reg .b16 sb, x0, y0, x1, y1, x2, y2, x3, y3;\n\t"
        ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
        ".reg .b32 gs, l, h;\n\t"
        "prmt.b32 gs, %6, 0, 0x0000;\n\t"
        "cvt.u16.u32 sb, gs;\n\t"
        "cvt.rn.f16x2.e4m3x2 gs, sb;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "mov.b32 {b4, b5, b6, b7}, %5;\n\t"
        "cvt.rn.f16x2.e2m1x2 l, b0; cvt.rn.f16x2.e2m1x2 h, b1;\n\t"
        "mul.rn.f16x2 l, l, gs; mul.rn.f16x2 h, h, gs;\n\t"
        "mul.rn.f16x2 l, l, %7; mul.rn.f16x2 h, h, %7;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 x0, l; cvt.rn.satfinite.e4m3x2.f16x2 y0, h;\n\t"
        "mov.b32 %0, {x0, y0};\n\t"
        "cvt.rn.f16x2.e2m1x2 l, b2; cvt.rn.f16x2.e2m1x2 h, b3;\n\t"
        "mul.rn.f16x2 l, l, gs; mul.rn.f16x2 h, h, gs;\n\t"
        "mul.rn.f16x2 l, l, %7; mul.rn.f16x2 h, h, %7;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 x1, l; cvt.rn.satfinite.e4m3x2.f16x2 y1, h;\n\t"
        "mov.b32 %1, {x1, y1};\n\t"
        "cvt.rn.f16x2.e2m1x2 l, b4; cvt.rn.f16x2.e2m1x2 h, b5;\n\t"
        "mul.rn.f16x2 l, l, gs; mul.rn.f16x2 h, h, gs;\n\t"
        "mul.rn.f16x2 l, l, %7; mul.rn.f16x2 h, h, %7;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 x2, l; cvt.rn.satfinite.e4m3x2.f16x2 y2, h;\n\t"
        "mov.b32 %2, {x2, y2};\n\t"
        "cvt.rn.f16x2.e2m1x2 l, b6; cvt.rn.f16x2.e2m1x2 h, b7;\n\t"
        "mul.rn.f16x2 l, l, gs; mul.rn.f16x2 h, h, gs;\n\t"
        "mul.rn.f16x2 l, l, %7; mul.rn.f16x2 h, h, %7;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 x3, l; cvt.rn.satfinite.e4m3x2.f16x2 y3, h;\n\t"
        "mov.b32 %3, {x3, y3};\n\t"
        "}"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
        : "r"(w0), "r"(w1), "r"(scaleByte), "r"(quantF16x2));
#else
    static_cast<void>(w0);
    static_cast<void>(w1);
    static_cast<void>(scaleByte);
    static_cast<void>(quantF16x2);
    o0 = o1 = o2 = o3 = 0u;
#endif
}

__device__ __forceinline__ void genericMainX16F32(
    uint32_t w0, uint32_t w1, uint32_t scaleByte, float quant, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
    float factor = 0.F;
    float dummy = 0.F;
    e4m3x2ToF32(scaleByte & 0xFFu, factor, dummy);
    uint32_t const ws[2] = {w0, w1};
    uint32_t out[4];
#pragma unroll
    for (int word = 0; word < 4; ++word)
    {
        uint32_t const src = ws[word >> 1] >> ((word & 1) * 16);
        float a0 = 0.F;
        float a1 = 0.F;
        float a2 = 0.F;
        float a3 = 0.F;
        e2m1x2ToF32(src & 0xFFu, a0, a1);
        e2m1x2ToF32((src >> 8) & 0xFFu, a2, a3);
        uint32_t const lo
            = f32x2ToE4m3x2(__fmul_rn(__fmul_rn(a0, factor), quant), __fmul_rn(__fmul_rn(a1, factor), quant));
        uint32_t const hi
            = f32x2ToE4m3x2(__fmul_rn(__fmul_rn(a2, factor), quant), __fmul_rn(__fmul_rn(a3, factor), quant));
        out[word] = lo | (hi << 16);
    }
    o0 = out[0];
    o1 = out[1];
    o2 = out[2];
    o3 = out[3];
}

__device__ __forceinline__ void fastSwaX32Pow2(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    uint32_t w5, uint32_t w6, uint32_t w7, uint32_t sc2, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3,
    uint32_t& o4, uint32_t& o5, uint32_t& o6, uint32_t& o7)
{
    asm("{\n\t"
        ".reg .b32 l, h;\n\t"
        ".reg .b16 a, b, x, y;\n\t"
        "mov.b32 {a, b}, %8;  cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %0, {x, y};\n\t"
        "mov.b32 {a, b}, %9;  cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %1, {x, y};\n\t"
        "mov.b32 {a, b}, %10; cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %2, {x, y};\n\t"
        "mov.b32 {a, b}, %11; cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %3, {x, y};\n\t"
        "mov.b32 {a, b}, %12; cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %4, {x, y};\n\t"
        "mov.b32 {a, b}, %13; cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %5, {x, y};\n\t"
        "mov.b32 {a, b}, %14; cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %6, {x, y};\n\t"
        "mov.b32 {a, b}, %15; cvt.rn.f16x2.e4m3x2 l, a; cvt.rn.f16x2.e4m3x2 h, b; mul.rn.f16x2 l, l, %16; mul.rn.f16x2 "
        "h, h, %16; cvt.rn.satfinite.e4m3x2.f16x2 x, l; cvt.rn.satfinite.e4m3x2.f16x2 y, h; mov.b32 %7, {x, y};\n\t"
        "}"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3), "=r"(o4), "=r"(o5), "=r"(o6), "=r"(o7)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(w4), "r"(w5), "r"(w6), "r"(w7), "r"(sc2));
}

__device__ __forceinline__ void dequantSwaX32(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    uint32_t w5, uint32_t w6, uint32_t w7, uint32_t scaleByte, bool qPow2, int32_t qExp, float quant, uint32_t& o0,
    uint32_t& o1, uint32_t& o2, uint32_t& o3, uint32_t& o4, uint32_t& o5, uint32_t& o6, uint32_t& o7)
{
    int32_t const sb = static_cast<int32_t>(scaleByte & 0xFFu);
    int32_t const effExp = sb - 127 + qExp;
    if (qPow2 && sb >= 10 && sb <= 245 && effExp >= -24 && effExp <= 15)
    {
        uint32_t const sc2 = f16x2Splat(ue8m0ToF32(scaleByte) * quant);
        fastSwaX32Pow2(w0, w1, w2, w3, w4, w5, w6, w7, sc2, o0, o1, o2, o3, o4, o5, o6, o7);
        return;
    }
    float const factor = ue8m0ToF32(scaleByte);
    auto convWord = [&](uint32_t wi) -> uint32_t
    {
        float a0 = 0.F, a1 = 0.F, a2 = 0.F, a3 = 0.F;
        e4m3x2ToF32(wi & 0xFFFFu, a0, a1);
        e4m3x2ToF32(wi >> 16, a2, a3);
        a0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a0, factor)));
        a1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a1, factor)));
        a2 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a2, factor)));
        a3 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a3, factor)));
        return f32x2ToE4m3x2(__fmul_rn(a0, quant), __fmul_rn(a1, quant))
            | (f32x2ToE4m3x2(__fmul_rn(a2, quant), __fmul_rn(a3, quant)) << 16);
    };
    o0 = convWord(w0);
    o1 = convWord(w1);
    o2 = convWord(w2);
    o3 = convWord(w3);
    o4 = convWord(w4);
    o5 = convWord(w5);
    o6 = convWord(w6);
    o7 = convWord(w7);
}

__device__ __forceinline__ void rescaleE4m3Chunks(
    uint8_t* target, float factor, int32_t first, int32_t chunks, int32_t step)
{
    uint4* ptr4 = reinterpret_cast<uint4*>(target);
    for (int32_t chunk = first; chunk < chunks; chunk += step)
    {
        uint4 v = ptr4[chunk];
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float a = 0.F;
            float b = 0.F;
            float c = 0.F;
            float d = 0.F;
            e4m3x2ToF32(words[j] & 0xFFFFu, a, b);
            e4m3x2ToF32(words[j] >> 16, c, d);
            uint32_t const lo = f32x2ToE4m3x2(__fmul_rn(a, factor), __fmul_rn(b, factor));
            uint32_t const hi = f32x2ToE4m3x2(__fmul_rn(c, factor), __fmul_rn(d, factor));
            words[j] = lo | (hi << 16);
        }
        ptr4[chunk] = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

#endif // !defined(PLACEHOLDER_KERNELS)

struct StageDequantArgs
{
    uint8_t const* swaPool;
    uint8_t const* mainPool;
    int64_t const* swaSlots;
    int32_t const* srcDesc;
    int32_t const* reuseSwaTag;
    int32_t const* ownBlocks;
    uint8_t* primary;
    uint8_t* extra;
    uint32_t* counter;
    float const* quantScale;
    float* stagedScales;
    float const* qDequantScale;
    float const* dequantScale;
    float* bmm1Scale;
    float* bmm2Scale;
    uint8_t* qFixupTarget;
    float const* qFixupScale;
    int64_t swaRowStride;
    int64_t descRowStride;
    int64_t rtagRowStride;
    int64_t swaPoolStride;
    int64_t mainPoolStride;
    int64_t swaCapacity;
    int32_t count;
    int32_t swaWidth;
    int32_t capacity;
    int32_t extraRows;
    int32_t totalRowBlocks;
    int32_t slot;
    int32_t qFixupChunks;
    float softmaxScale;
    uint8_t main32BAligned;
    bool lateTrigger;
};

template <bool kReuse, bool kStEf, bool kEarlyTrigger, bool kPdlWait>
__global__ __launch_bounds__(128, 8) void stageDequantSm103Kernel(StageDequantArgs const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    int const tid = threadIdx.x;
    int const qg = blockIdx.x;
    int const initBlk = blockIdx.y;
    int const warp = tid >> 5;
    int const lane = tid & 31;

    pdlWait(kPdlWait);
    if constexpr (kEarlyTrigger)
    {
        pdlLaunchDependents(!a.lateTrigger);
    }

    float const quant = __ldg(a.quantScale);
    if (qg == 0 && initBlk == 0 && tid == 0)
    {
        a.counter[0] = 0u;
        float const dqQ = __ldg(a.qDequantScale);
        float const dq = __ldg(a.dequantScale);
        float const b1 = dqQ * dq * a.softmaxScale;
        a.bmm1Scale[0] = b1;
        a.bmm1Scale[1] = b1 * 1.4426950408889634f;
        a.bmm2Scale[0] = dq;
        a.stagedScales[1 - a.slot] = quant;
    }

    if (a.qFixupTarget != nullptr && a.qFixupChunks > 0)
    {
        float const factor = __fdiv_rn(1.0f, __ldg(a.qFixupScale));
        if (factor != 1.0f)
        {
            int32_t const flatTid = (static_cast<int32_t>(initBlk) * static_cast<int32_t>(gridDim.x) + qg) * 128 + tid;
            int32_t const stride = static_cast<int32_t>(gridDim.x * gridDim.y) * 128;
            rescaleE4m3Chunks(a.qFixupTarget, factor, flatTid, a.qFixupChunks, stride);
        }
    }

    bool const keep = kReuse && (quant == __ldg(a.stagedScales + a.slot));

    uint32_t const qBits = __float_as_uint(quant);
    int32_t const qExp = static_cast<int32_t>((qBits >> 23) & 255u) - 127;
    bool const qPow2 = ((qBits & 0x807FFFFFu) == 0u) && (qExp >= -24) && (qExp <= 15);
    uint32_t const qPair = f16x2Splat(quant);
    uint64_t const pol = makePolicyEvictFirst();

    __shared__ int32_t sDesc[128];
    __shared__ uint8_t sQl[128];
    __shared__ int32_t sWcnt[4];

    int const qBase = qg * 4;
    int const q = qBase + warp;
    int const rowGrid = static_cast<int>(gridDim.y);
    int const blkEnd = (kReuse && !keep) ? a.totalRowBlocks : (initBlk + 1);

    for (int blk = initBlk; blk < blkEnd; blk += rowGrid)
    {
        int const dst = blk * 32 + lane;
        int32_t desc = -1;
        if (q < a.count && dst < a.capacity)
        {
            if constexpr (kReuse)
            {
                if (blk < 4)
                {
                    int32_t const ownBits = __ldg(a.ownBlocks + q);
                    int32_t const rtag = ((ownBits >> blk) & 1) != 0
                        ? __ldg(a.reuseSwaTag + static_cast<int64_t>(q) * a.rtagRowStride + dst)
                        : -1;
                    if (rtag >= 0)
                    {
                        int64_t const swaSl = (rtag < a.swaWidth)
                            ? __ldg(a.swaSlots + static_cast<int64_t>(q) * a.swaRowStride + rtag)
                            : -1LL;
                        desc = (swaSl >= 0 && swaSl < a.swaCapacity) ? (static_cast<int32_t>(swaSl) | (1 << 30)) : -2;
                    }
                    else if (!keep)
                    {
                        int32_t const orig = __ldg(a.srcDesc + static_cast<int64_t>(q) * a.descRowStride + dst);
                        if (orig == -2 || (orig >= 0 && (orig & (1 << 30)) == 0))
                        {
                            desc = orig;
                        }
                    }
                }
                else
                {
                    desc = __ldg(a.srcDesc + static_cast<int64_t>(q) * a.descRowStride + dst);
                }
            }
            else
            {
                desc = __ldg(a.srcDesc + static_cast<int64_t>(q) * a.descRowStride + dst);
            }
        }

        bool const sel = (desc != -1);
        uint32_t const ballot = __ballot_sync(0xFFFFFFFFu, sel);
        if (lane == 0)
        {
            sWcnt[warp] = __popc(ballot);
        }
        __syncthreads();

        int32_t off = 0;
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            int32_t const c = sWcnt[w];
            if (w < warp)
            {
                off += c;
            }
            tot += c;
        }
        if (tot == 0)
        {
            __syncthreads();
            continue;
        }
        if (sel)
        {
            int32_t const pos = off + __popc(ballot & ((1u << lane) - 1u));
            sDesc[pos] = desc;
            sQl[pos] = static_cast<uint8_t>((warp << 5) | lane);
        }
        __syncthreads();

        if (blk >= 4)
        {
            int const extDstBase = blk * 32 - 128;
            int64_t const extRowStride = static_cast<int64_t>(a.extraRows) * 512;
            if (a.main32BAligned != 0 && qPow2)
            {
                int const qwid = tid >> 3;
                int const sub = tid & 7;
                int64_t const payOff = sub * 32;
                int64_t const scOff = 256 + sub * 4;
                for (int baseI = 0; baseI < tot; baseI += 32)
                {
                    uint32_t w[2][8];
                    uint32_t sc[2];
                    uint8_t ql[2];
                    bool ok[2];
#pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        int const entry = baseI + qwid * 2 + r;
                        ok[r] = (entry < tot);
                        if (ok[r])
                        {
                            uint8_t const* rb = a.mainPool + static_cast<int64_t>(sDesc[entry]) * a.mainPoolStride;
                            ql[r] = sQl[entry];
                            ldGlobalNcL2128BV8U32(
                                rb + payOff, w[r][0], w[r][1], w[r][2], w[r][3], w[r][4], w[r][5], w[r][6], w[r][7]);
                            sc[r] = __ldg(reinterpret_cast<uint32_t const*>(rb + scOff));
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        if (ok[r])
                        {
                            uint8_t* dst0 = a.extra + static_cast<int64_t>(qBase + (ql[r] >> 5)) * extRowStride
                                + static_cast<int64_t>(extDstBase + (ql[r] & 31)) * 512 + sub * 64;
                            uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u, o4 = 0u, o5 = 0u, o6 = 0u, o7 = 0u;
                            fastMainX16Pow2(w[r][0], w[r][1], sc[r] & 0xFFu, qPair, o0, o1, o2, o3);
                            fastMainX16Pow2(w[r][2], w[r][3], (sc[r] >> 8) & 0xFFu, qPair, o4, o5, o6, o7);
                            if constexpr (kStEf)
                            {
                                stGlobalNaEfV8U32(dst0, pol, o0, o1, o2, o3, o4, o5, o6, o7);
                            }
                            else
                            {
                                stGlobalNaV8U32(dst0, o0, o1, o2, o3, o4, o5, o6, o7);
                            }
                            fastMainX16Pow2(w[r][4], w[r][5], (sc[r] >> 16) & 0xFFu, qPair, o0, o1, o2, o3);
                            fastMainX16Pow2(w[r][6], w[r][7], sc[r] >> 24, qPair, o4, o5, o6, o7);
                            if constexpr (kStEf)
                            {
                                stGlobalNaEfV8U32(dst0 + 32, pol, o0, o1, o2, o3, o4, o5, o6, o7);
                            }
                            else
                            {
                                stGlobalNaV8U32(dst0 + 32, o0, o1, o2, o3, o4, o5, o6, o7);
                            }
                        }
                    }
                }
            }
            else
            {
                int const hw = tid >> 4;
                int const slane = tid & 15;
                int64_t const payOff = slane * 16;
                int64_t const scOff = 256 + slane * 2;
                for (int baseI = 0; baseI < tot; baseI += 16)
                {
                    int const entry = baseI + hw * 2;
                    for (int r = 0; r < 2; ++r)
                    {
                        int const e = entry + r;
                        if (e < tot)
                        {
                            uint8_t const* rb = a.mainPool + static_cast<int64_t>(sDesc[e]) * a.mainPoolStride;
                            uint8_t const ql = sQl[e];
                            uint4 const wv = ldGlobalNcV4U32(rb + payOff);
                            uint32_t const scv
                                = static_cast<uint32_t>(__ldg(reinterpret_cast<uint16_t const*>(rb + scOff)));
                            uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u, o4 = 0u, o5 = 0u, o6 = 0u, o7 = 0u;
                            if (qPow2)
                            {
                                fastMainX16Pow2(wv.x, wv.y, scv & 0xFFu, qPair, o0, o1, o2, o3);
                                fastMainX16Pow2(wv.z, wv.w, scv >> 8, qPair, o4, o5, o6, o7);
                            }
                            else
                            {
                                genericMainX16F32(wv.x, wv.y, scv & 0xFFu, quant, o0, o1, o2, o3);
                                genericMainX16F32(wv.z, wv.w, scv >> 8, quant, o4, o5, o6, o7);
                            }
                            uint8_t* dstPtr = a.extra + static_cast<int64_t>(qBase + (ql >> 5)) * extRowStride
                                + static_cast<int64_t>(extDstBase + (ql & 31)) * 512 + slane * 32;
                            if constexpr (kStEf)
                            {
                                stGlobalNaEfV8U32(dstPtr, pol, o0, o1, o2, o3, o4, o5, o6, o7);
                            }
                            else
                            {
                                stGlobalNaV8U32(dstPtr, o0, o1, o2, o3, o4, o5, o6, o7);
                            }
                        }
                    }
                }
            }
        }
        else
        {
            int const hw = tid >> 4;
            int const slane = tid & 15;
            int64_t const firstCh = slane * 32;
            int const dstBase = blk * 32;
            for (int baseI = 0; baseI < tot; baseI += 16)
            {
                int const es[2] = {baseI + hw * 2, baseI + hw * 2 + 1};
                int32_t kds[2] = {3, 3};
                uint8_t qls[2] = {0, 0};
                uint32_t w[2][8];
                uint32_t sc[2];
#pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    if (es[r] < tot)
                    {
                        int32_t const dv = sDesc[es[r]];
                        qls[r] = sQl[es[r]];
                        if (dv == -2)
                        {
                            kds[r] = 0;
                        }
                        else if ((dv & (1 << 30)) != 0)
                        {
                            kds[r] = 1;
                            uint8_t const* rb = a.swaPool + static_cast<int64_t>(dv & 0x3FFFFFFF) * a.swaPoolStride;
                            uint4 const v0 = ldGlobalNcV4U32(rb + firstCh);
                            uint4 const v1 = ldGlobalNcV4U32(rb + firstCh + 16);
                            w[r][0] = v0.x;
                            w[r][1] = v0.y;
                            w[r][2] = v0.z;
                            w[r][3] = v0.w;
                            w[r][4] = v1.x;
                            w[r][5] = v1.y;
                            w[r][6] = v1.z;
                            w[r][7] = v1.w;
                            sc[r] = static_cast<uint32_t>(__ldg(rb + 512 + slane));
                        }
                        else
                        {
                            kds[r] = 2;
                            uint8_t const* rb = a.mainPool + static_cast<int64_t>(dv) * a.mainPoolStride;
                            uint4 const v0 = ldGlobalNcV4U32(rb + slane * 16);
                            w[r][0] = v0.x;
                            w[r][1] = v0.y;
                            w[r][2] = v0.z;
                            w[r][3] = v0.w;
                            sc[r]
                                = static_cast<uint32_t>(__ldg(reinterpret_cast<uint16_t const*>(rb + 256 + slane * 2)));
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    if (kds[r] != 3)
                    {
                        uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u, o4 = 0u, o5 = 0u, o6 = 0u, o7 = 0u;
                        if (kds[r] == 1)
                        {
                            dequantSwaX32(w[r][0], w[r][1], w[r][2], w[r][3], w[r][4], w[r][5], w[r][6], w[r][7], sc[r],
                                qPow2, qExp, quant, o0, o1, o2, o3, o4, o5, o6, o7);
                        }
                        else if (kds[r] == 2)
                        {
                            if (qPow2)
                            {
                                fastMainX16Pow2(w[r][0], w[r][1], sc[r] & 0xFFu, qPair, o0, o1, o2, o3);
                                fastMainX16Pow2(w[r][2], w[r][3], sc[r] >> 8, qPair, o4, o5, o6, o7);
                            }
                            else
                            {
                                genericMainX16F32(w[r][0], w[r][1], sc[r] & 0xFFu, quant, o0, o1, o2, o3);
                                genericMainX16F32(w[r][2], w[r][3], sc[r] >> 8, quant, o4, o5, o6, o7);
                            }
                        }
                        uint8_t* dstPtr = a.primary
                            + (static_cast<int64_t>(qBase + (qls[r] >> 5)) * 128 + dstBase + (qls[r] & 31)) * 512
                            + firstCh;
                        if constexpr (kStEf)
                        {
                            stGlobalNaEfV8U32(dstPtr, pol, o0, o1, o2, o3, o4, o5, o6, o7);
                        }
                        else
                        {
                            stGlobalNaV8U32(dstPtr, o0, o1, o2, o3, o4, o5, o6, o7);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (kEarlyTrigger)
    {
        // Large staging grids can span several waves. Admit the dependent FMHA
        // after this CTA's staging work so its wait does not occupy staging SMs.
        pdlLaunchDependents(a.lateTrigger);
    }
#endif
}

template <bool kReuse, bool kStEf>
void dispatchStageDequantFlags(
    StageDequantArgs const& args, dim3 grid, bool earlyTrigger, bool pdlWait, cudaStream_t stream)
{
    if (earlyTrigger && pdlWait)
    {
        common::launchWithPdl("csa2_stage_dequant", true, stageDequantSm103Kernel<kReuse, kStEf, true, true>, grid,
            dim3(128), 0, stream, args);
    }
    else if (earlyTrigger)
    {
        common::launchWithPdl("csa2_stage_dequant", false, stageDequantSm103Kernel<kReuse, kStEf, true, false>, grid,
            dim3(128), 0, stream, args);
    }
    else if (pdlWait)
    {
        common::launchWithPdl("csa2_stage_dequant", true, stageDequantSm103Kernel<kReuse, kStEf, false, true>, grid,
            dim3(128), 0, stream, args);
    }
    else
    {
        common::launchWithPdl("csa2_stage_dequant", false, stageDequantSm103Kernel<kReuse, kStEf, false, false>, grid,
            dim3(128), 0, stream, args);
    }
}

} // namespace

void runStageCompactDedup(StageCompactDedupParams const& params, cudaStream_t stream)
{
    if (params.count <= 0)
    {
        return;
    }
    StageCompactDedupArgs a{};
    a.swaSlots = params.swaSlots;
    a.mainLogical = params.mainLogical;
    a.requests = params.requests;
    a.visible = params.visible;
    a.table = params.table;
    a.reuseSwaTag = params.reuseSwaTag;
    a.srcDesc = params.srcDesc;
    a.ownBlocks = params.ownBlocks;
    a.lengths = params.lengths;
    a.indices = params.indices;
    a.swaRs = params.swaRowStride;
    a.mainRs = params.mainRowStride;
    a.rtagRs = params.rtagRowStride;
    a.descRs = params.descRowStride;
    a.idxRs = params.idxRowStride;
    a.swaCap = params.swaCapacity;
    a.mainCap = params.mainCapacity;
    a.tableRows = params.tableRows;
    a.tableCols = params.tableCols;
    a.tableStride = params.tableStride;
    a.pageShift = params.pageShift;
    a.pageMask = params.pageMask;
    a.maxPositions = params.maxPositions;
    a.bankExtra = params.bankExtra;
    a.count = params.count;
    a.swaWidth = params.swaWidth;
    a.mainWidth = params.mainWidth;
    a.capacity = params.capacity;
    a.block8Aligned = params.block8Aligned ? 1 : 0;

    dim3 const grid(static_cast<unsigned int>(params.count), 1, 1);
    dim3 const block(256, 1, 1);
    if (params.requestsInt64)
    {
        if (params.enablePdl)
        {
            common::launchWithPdl(
                "csa2_stage_compact_dedup", true, stageCompactDedupKernel<int64_t, true>, grid, block, 0, stream, a);
        }
        else
        {
            common::launchWithPdl(
                "csa2_stage_compact_dedup", false, stageCompactDedupKernel<int64_t, false>, grid, block, 0, stream, a);
        }
    }
    else
    {
        if (params.enablePdl)
        {
            common::launchWithPdl(
                "csa2_stage_compact_dedup", true, stageCompactDedupKernel<int32_t, true>, grid, block, 0, stream, a);
        }
        else
        {
            common::launchWithPdl(
                "csa2_stage_compact_dedup", false, stageCompactDedupKernel<int32_t, false>, grid, block, 0, stream, a);
        }
    }
}

void runStageDequant(StageDequantParams const& params, cudaStream_t stream)
{
    if (params.count <= 0 || params.capacity <= 0)
    {
        return;
    }
    int32_t const totalRowBlocks = (params.capacity + 31) / 32;
    int32_t const rowGrid = params.reuse ? min(totalRowBlocks, 4) : totalRowBlocks;
    int32_t const qg4 = (params.count + 3) / 4;

    StageDequantArgs args{};
    args.swaPool = params.swaPool;
    args.mainPool = params.mainPool;
    args.swaSlots = params.swaSlots;
    args.srcDesc = params.srcDesc;
    args.reuseSwaTag = params.reuseSwaTag;
    args.ownBlocks = params.ownBlocks;
    args.primary = params.primary;
    args.extra = params.extra;
    args.counter = params.counter;
    args.quantScale = params.quantScale;
    args.stagedScales = params.stagedScales;
    args.qDequantScale = params.qDequantScale;
    args.dequantScale = params.dequantScale;
    args.bmm1Scale = params.bmm1Scale;
    args.bmm2Scale = params.bmm2Scale;
    args.qFixupTarget = params.qFixupTarget;
    args.qFixupScale = params.qFixupScale;
    args.swaRowStride = params.swaRowStride;
    args.descRowStride = params.descRowStride;
    args.rtagRowStride = params.rtagRowStride;
    args.swaPoolStride = params.swaPoolStride;
    args.mainPoolStride = params.mainPoolStride;
    args.swaCapacity = params.swaCapacity;
    args.count = params.count;
    args.swaWidth = params.swaWidth;
    args.capacity = params.capacity;
    args.extraRows = params.extraRows;
    args.totalRowBlocks = totalRowBlocks;
    args.slot = params.slot;
    args.qFixupChunks = params.qFixupChunks;
    args.softmaxScale = params.softmaxScale;
    args.main32BAligned = params.main32BAligned ? 1 : 0;
    args.lateTrigger = params.count > 512;

    dim3 const grid(static_cast<unsigned int>(qg4), static_cast<unsigned int>(rowGrid), 1);
    bool const stEf = params.count > 512;
    if (params.reuse)
    {
        if (stEf)
        {
            dispatchStageDequantFlags<true, true>(args, grid, params.earlyTrigger, params.pdlWait, stream);
        }
        else
        {
            dispatchStageDequantFlags<true, false>(args, grid, params.earlyTrigger, params.pdlWait, stream);
        }
    }
    else
    {
        if (stEf)
        {
            dispatchStageDequantFlags<false, true>(args, grid, params.earlyTrigger, params.pdlWait, stream);
        }
        else
        {
            dispatchStageDequantFlags<false, false>(args, grid, params.earlyTrigger, params.pdlWait, stream);
        }
    }
}

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
