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
#include <cuda_bf16.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer
{

namespace
{

using namespace detail;

constexpr int kWidth = kReindexWidth;
constexpr int kSparseBlock = 8;
constexpr int kPageRows = kIndexPageRows;
constexpr int kHeads = kReindexHeads;
constexpr int kTopK = kReindexTopK;
constexpr int kRadix = 256;
constexpr int kAccStages = 2;

#if !defined(PLACEHOLDER_KERNELS)

__device__ __forceinline__ bool electOne()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pred = 0u;
    asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.u32 %0, 1, 0, p;\n\t}" : "=r"(pred));
    return pred != 0u;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ void mbarInitFence()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarArrive(uint64_t* bar)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smemAddr(bar)) : "memory");
#else
    static_cast<void>(bar);
#endif
}

__device__ __forceinline__ void mbarWaitAcquire(uint64_t* bar, uint32_t phase)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t const addr = smemAddr(bar);
    asm volatile(
        "{\n\t.reg .pred P1;\n\tLAB_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_WAIT_%=;\n\t}" ::"r"(addr),
        "r"(phase)
        : "memory");
#else
    static_cast<void>(bar);
    static_cast<void>(phase);
#endif
}

__device__ __forceinline__ void cpAsync16(uint32_t dstSmem, void const* srcGmem)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dstSmem), "l"(srcGmem) : "memory");
#else
    static_cast<void>(dstSmem);
    static_cast<void>(srcGmem);
#endif
}

__device__ __forceinline__ void cpAsync4(uint32_t dstSmem, void const* srcGmem)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dstSmem), "l"(srcGmem) : "memory");
#else
    static_cast<void>(dstSmem);
    static_cast<void>(srcGmem);
#endif
}

__device__ __forceinline__ void cpAsyncArriveNoinc(uint64_t* mbar)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smemAddr(mbar)) : "memory");
#else
    static_cast<void>(mbar);
#endif
}

__device__ __forceinline__ void fenceProxyAsyncSmem()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05BeforeThreadSync()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05AfterThreadSync()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05Alloc(uint32_t* smemTmemBase, uint32_t cols)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smemAddr(smemTmemBase)), "r"(cols)
        : "memory");
#else
    static_cast<void>(smemTmemBase);
    static_cast<void>(cols);
#endif
}

__device__ __forceinline__ void tcgen05Relinquish()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05Dealloc(uint32_t tmemBase, uint32_t cols)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmemBase), "r"(cols) : "memory");
#else
    static_cast<void>(tmemBase);
    static_cast<void>(cols);
#endif
}

__device__ __forceinline__ uint64_t makeDescSw64(uint32_t saddr)
{
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFu) | (1ull << 16);
    uint64_t const hi = static_cast<uint64_t>(512u >> 4) | (1ull << 14) | (4ull << 29);
    return lo | (hi << 32);
}

__device__ __forceinline__ uint64_t makeDescSf(uint32_t saddr)
{
    uint64_t const lo = static_cast<uint64_t>((saddr >> 4) & 0x7FFFu) | (1ull << 16);
    uint64_t const hi = static_cast<uint64_t>(128u >> 4) | (1ull << 14);
    return lo | (hi << 32);
}

constexpr __host__ __device__ uint32_t makeIdescMxf4(uint32_t m, uint32_t n, uint32_t aSfId, uint32_t bSfId)
{
    return (1u << 7) | (1u << 10) | (((n >> 3) & 0x3Fu) << 17) | (1u << 23) | (((m >> 4) & 0x1Fu) << 24)
        | ((aSfId & 3u) << 29) | ((bSfId & 3u) << 4);
}

__device__ __forceinline__ void tcgen05CpSf(uint32_t tmemCol, uint32_t smemSfAddr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmemCol), "l"(makeDescSf(smemSfAddr))
                 : "memory");
#else
    static_cast<void>(tmemCol);
    static_cast<void>(smemSfAddr);
#endif
}

__device__ __forceinline__ void tcgen05MmaMxf4(uint32_t dTmem, uint64_t aDesc, uint64_t bDesc, uint32_t idesc,
    uint32_t sfaTmem, uint32_t sfbTmem, uint32_t enableD)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t}" ::"r"(dTmem),
        "l"(aDesc), "l"(bDesc), "r"(idesc), "r"(sfaTmem), "r"(sfbTmem), "r"(enableD)
        : "memory");
#else
    static_cast<void>(dTmem);
    static_cast<void>(aDesc);
    static_cast<void>(bDesc);
    static_cast<void>(idesc);
    static_cast<void>(sfaTmem);
    static_cast<void>(sfbTmem);
    static_cast<void>(enableD);
#endif
}

__device__ __forceinline__ void tcgen05Commit(uint64_t* mbar)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smemAddr(mbar)) : "memory");
#else
    static_cast<void>(mbar);
#endif
}

__device__ __forceinline__ void tcgen05LdX32(uint32_t taddr, uint32_t r[32])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]),
        "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
        "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(taddr));
#else
    static_cast<void>(taddr);
    for (int i = 0; i < 32; ++i)
    {
        r[i] = 0u;
    }
#endif
}

__device__ __forceinline__ uint32_t headSumBf16(uint32_t const acc[32], uint32_t const* __restrict__ sW)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
#pragma unroll
    for (int hb = 0; hb <= 16; hb += 16)
    {
#pragma unroll
        for (int ho = 0; ho <= 12; ho += 4)
        {
            int const h = hb + ho;
            uint32_t const w0 = sW[h >> 1];
            uint32_t const w1 = sW[(h + 2) >> 1];
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "r"(acc[h + 1]), "r"(acc[h]));
            asm("fma.rn.bf16x2 %0, %1, %2, %0;" : "+r"(s0) : "r"(p0), "r"(w0));
            asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "r"(acc[h + 3]), "r"(acc[h + 2]));
            asm("fma.rn.bf16x2 %0, %1, %2, %0;" : "+r"(s1) : "r"(p1), "r"(w1));
        }
    }
    uint32_t s = 0u;
    uint32_t t = 0u;
    uint32_t out = 0u;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(s) : "r"(s0), "r"(s1));
    asm("prmt.b32 %0, %1, %1, 0x1032;" : "=r"(t) : "r"(s));
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(s), "r"(t));
    return out & 0xFFFFu;
#else
    static_cast<void>(acc);
    static_cast<void>(sW);
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t clusterRank()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t r = 0u;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
#else
    return 0u;
#endif
}

__device__ __forceinline__ void clusterArrive()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void clusterWait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t mapaSharedCluster(uint32_t saddr, uint32_t peer)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t dst = 0u;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(saddr), "r"(peer));
    return dst;
#else
    static_cast<void>(peer);
    return saddr;
#endif
}

__device__ __forceinline__ void stClusterV4(uint32_t dstCaddr, int32_t a, int32_t b, int32_t c, int32_t d)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(dstCaddr), "r"(a), "r"(b), "r"(c), "r"(d)
                 : "memory");
#else
    static_cast<void>(dstCaddr);
    static_cast<void>(a);
    static_cast<void>(b);
    static_cast<void>(c);
    static_cast<void>(d);
#endif
}

__device__ __forceinline__ void loadKvTile(int t, int nslots, int lane, int32_t const* __restrict__ blocksCta,
    int32_t const* __restrict__ tableR, uint8_t const* __restrict__ pagesPtr, int64_t pageStride, uint32_t kvDstBase,
    uint32_t sfaDstBase, uint64_t* kvFullBar)
{
    int const slot0 = t * 16;
    int32_t blkL = 0;
    int32_t pgL = 0;
    if (lane < 16 && (slot0 + lane) < nslots)
    {
        blkL = __ldg(blocksCta + slot0 + lane);
        pgL = __ldg(tableR + (blkL >> 3));
    }
#pragma unroll
    for (int p = 0; p < 8; ++p)
    {
        int const j = (p << 1) + (lane >> 4);
        int32_t const blk = __shfl_sync(0xFFFFFFFFu, blkL, j);
        int32_t const pg = __shfl_sync(0xFFFFFFFFu, pgL, j);
        if (slot0 + j < nslots)
        {
            uint8_t const* src
                = pagesPtr + static_cast<int64_t>(pg) * pageStride + static_cast<int64_t>((blk & 7) * 512);
            int const l16 = lane & 15;
            int const m0 = (j << 3) + (l16 >> 2);
            uint32_t const dst0 = kvDstBase + m0 * 64u + (((l16 & 3) ^ ((m0 >> 1) & 3)) << 4);
            cpAsync16(dst0, src + l16 * 16);

            int const ch1 = l16 + 16;
            int const m1 = (j << 3) + (ch1 >> 2);
            uint32_t const dst1 = kvDstBase + m1 * 64u + (((ch1 & 3) ^ ((m1 >> 1) & 3)) << 4);
            cpAsync16(dst1, src + ch1 * 16);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const m = (i << 5) + lane;
        int const j = m >> 3;
        int32_t const blk = __shfl_sync(0xFFFFFFFFu, blkL, j);
        int32_t const pg = __shfl_sync(0xFFFFFFFFu, pgL, j);
        if (slot0 + j < nslots)
        {
            uint8_t const* srcSf = pagesPtr + static_cast<int64_t>(pg) * pageStride
                + static_cast<int64_t>(kPageRows * 64 + (blk & 7) * 32 + (m & 7) * 4);
            cpAsync4(sfaDstBase + (((m & 31) << 2) + (m >> 5)) * 4u, srcSf);
        }
    }
    cpAsyncArriveNoinc(kvFullBar);
}

#endif // !defined(PLACEHOLDER_KERNELS)

template <int kCluster, int kKvStages, int kThreads>
struct alignas(1024) ReindexSmem
{
    static constexpr int kChunk = kWidth / kCluster;
    static constexpr int kNumWarps = kThreads / 32;

    union alignas(1024) PhaseUnion
    {
        struct
        {
            uint8_t sKv[kKvStages][8192];
            uint8_t sQ[2048];
            uint8_t sSfa[kKvStages][512];
            uint8_t sSfb[512];
        } p1;

        struct
        {
            int32_t histAll[2 * kCluster * kRadix];
            int32_t localHistR1[kRadix];
        } p2;
    } u;

    uint16_t sharedOrdered[kChunk];
    int32_t localHist[kRadix];
    uint32_t sW[16];
    int32_t ctaCounts[2 * kCluster];
    int32_t sScalars[4];
    int32_t sWarpSums[kNumWarps];
    int32_t sWarpEq[kNumWarps];
    uint64_t kvFull[kKvStages];
    uint64_t kvEmpty[kKvStages];
    uint64_t qBar;
    uint64_t accFull[kAccStages];
    uint64_t accEmpty[kAccStages];
    uint32_t tmemBase;
};

struct ReindexKernelArgs
{
    uint8_t const* qPtr;
    int32_t const* sfqPtr;
    uint32_t const* wPtr;
    uint8_t const* pagesPtr;
    int32_t const* tablePtr;
    int32_t const* reqPtr;
    int32_t const* blocksPtr;
    int32_t const* countsPtr;
    int32_t const* posPtr;
    int32_t* outPtr;
    int32_t rows;
    int32_t tableStride;
    int32_t blocksStride;
    int32_t posStride;
    int64_t pageStride;
    uint8_t usePdl;
};

template <int kCluster, int kKvStages, int kThreads, int kMinCsm>
__global__ void __launch_bounds__(kThreads, kMinCsm)
    reindexSelectSm103Kernel(ReindexKernelArgs const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    static_assert(kCluster == 8);
    static_assert(kThreads == 256 || kThreads == 512);
    static_assert(kKvStages == 6 || kKvStages == 8 || kKvStages == 16);

    constexpr int kChunk = kWidth / kCluster;
    constexpr int kNumWarps = kThreads / 32;
    constexpr int kElemsPerThr = kChunk / kThreads;
    constexpr int kClusterSteps = 3;
    constexpr int kEpiWarps = (kThreads == 512) ? 8 : 4;
    constexpr int kMmaWarp = kEpiWarps;
    constexpr int kLoadWarp0 = kEpiWarps + 1;
    constexpr int kLoadWarps = kNumWarps - kLoadWarp0;
    constexpr uint32_t kTmemCols = 128u;
    constexpr uint32_t kSfaBase = kAccStages * kHeads;
    constexpr uint32_t kSfbBase = kSfaBase + 16u;

    extern __shared__ __align__(1024) uint8_t smemRaw[];
    auto& sm = *reinterpret_cast<ReindexSmem<kCluster, kKvStages, kThreads>*>(smemRaw);

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const bidx = blockIdx.x;
    int const cta = static_cast<int>(clusterRank());
    int const rowIdx = bidx / kCluster;
    bool const usePdl = (a.usePdl != 0);

    if (tid == 0)
    {
#pragma unroll
        for (int s = 0; s < kKvStages; ++s)
        {
            mbarInit(&sm.kvFull[s], 32u);
            mbarInit(&sm.kvEmpty[s], 1u);
        }
        mbarInit(&sm.qBar, 32u);
#pragma unroll
        for (int st = 0; st < kAccStages; ++st)
        {
            mbarInit(&sm.accFull[st], 1u);
            mbarInit(&sm.accEmpty[st], 128u);
        }
        mbarInitFence();
    }
    if (tid < 32)
    {
        reinterpret_cast<uint4*>(sm.u.p1.sSfb)[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64)
    {
        reinterpret_cast<uint4*>(sm.localHist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (warp == kMmaWarp)
    {
        tcgen05Alloc(&sm.tmemBase, kTmemCols);
        tcgen05Relinquish();
        tcgen05BeforeThreadSync();
    }
    __syncthreads();
    tcgen05AfterThreadSync();
    uint32_t const tmemBase = sm.tmemBase;

    pdlWait(usePdl);

    if (tid < 16)
    {
        if ((reinterpret_cast<uintptr_t>(a.wPtr) & 3u) == 0u)
        {
            sm.sW[tid] = __ldg(a.wPtr + static_cast<int64_t>(rowIdx) * 16 + tid);
        }
        else
        {
            uint16_t const* w16
                = reinterpret_cast<uint16_t const*>(a.wPtr) + static_cast<int64_t>(rowIdx) * kHeads + tid * 2;
            sm.sW[tid] = static_cast<uint32_t>(__ldg(w16)) | (static_cast<uint32_t>(__ldg(w16 + 1)) << 16);
        }
    }

    int32_t length = __ldg(a.countsPtr + rowIdx);
    if (length < 0)
    {
        length = 0;
    }
    if (length > kWidth)
    {
        length = kWidth;
    }
    int32_t const chunkStart = cta * kChunk;
    int32_t actual = 0;
    if (chunkStart < length)
    {
        actual = length - chunkStart;
        if (actual > kChunk)
        {
            actual = kChunk;
        }
    }
    int32_t* __restrict__ outRow = a.outPtr + static_cast<int64_t>(rowIdx) * kTopK;
    int32_t const* __restrict__ posRow = a.posPtr + static_cast<int64_t>(rowIdx) * a.posStride;

    if (kTopK >= length)
    {
        for (int i = tid; i < actual; i += kThreads)
        {
            outRow[chunkStart + i] = __ldg(posRow + chunkStart + i);
        }
        if (cta == 0)
        {
            for (int i = length + tid; i < kTopK; i += kThreads)
            {
                outRow[i] = -1;
            }
        }
        __syncthreads();
        if (warp == kMmaWarp)
        {
            tcgen05Dealloc(tmemBase, kTmemCols);
        }
        pdlLaunchDependents(usePdl);
        return;
    }

    int32_t back = rowIdx - lane;
    if (back < 0)
    {
        back = 0;
    }
    int32_t const preReq = __ldg(a.reqPtr + back);
    int32_t const mineReq = __shfl_sync(0xFFFFFFFFu, preReq, 0);
    uint32_t const same = __ballot_sync(0xFFFFFFFFu, (preReq == mineReq) && (lane <= rowIdx));
    uint32_t const run = ~same;
    int32_t const runLen = __popc((run & (0u - run)) - 1u);
    int32_t const tableRow = rowIdx - ((runLen - 1) & 1);

    int32_t const nslots = (actual + kSparseBlock - 1) / kSparseBlock;
    int32_t const ntiles = (nslots + 15) / 16;

    int32_t const* __restrict__ blocksCta
        = a.blocksPtr + static_cast<int64_t>(rowIdx) * a.blocksStride + cta * (kChunk / kSparseBlock);
    int32_t const* __restrict__ tableR = a.tablePtr + static_cast<int64_t>(tableRow) * a.tableStride;

    __syncthreads();

    // Phase 1: multi-warp initial burst + circular pipelined tcgen05 MXF4 MMA + fused R0 histogram.
    if constexpr (kKvStages == 16 && kThreads == 512)
    {
        if (warp < 8)
        {
            if (warp < ntiles)
            {
                loadKvTile(warp, nslots, lane, blocksCta, tableR, a.pagesPtr, a.pageStride, smemAddr(sm.u.p1.sKv[warp]),
                    smemAddr(sm.u.p1.sSfa[warp]), &sm.kvFull[warp]);
            }
            if (warp == 7 && 15 < ntiles)
            {
                loadKvTile(15, nslots, lane, blocksCta, tableR, a.pagesPtr, a.pageStride, smemAddr(sm.u.p1.sKv[15]),
                    smemAddr(sm.u.p1.sSfa[15]), &sm.kvFull[15]);
            }
        }
        else if (warp >= 9)
        {
            int const tInit = warp - 1;
            if (tInit < ntiles)
            {
                loadKvTile(tInit, nslots, lane, blocksCta, tableR, a.pagesPtr, a.pageStride,
                    smemAddr(sm.u.p1.sKv[tInit]), smemAddr(sm.u.p1.sSfa[tInit]), &sm.kvFull[tInit]);
            }
        }
    }
    else
    {
        if (warp < kEpiWarps)
        {
            if (warp < kKvStages && warp < ntiles)
            {
                loadKvTile(warp, nslots, lane, blocksCta, tableR, a.pagesPtr, a.pageStride, smemAddr(sm.u.p1.sKv[warp]),
                    smemAddr(sm.u.p1.sSfa[warp]), &sm.kvFull[warp]);
            }
        }
        else if (warp >= kLoadWarp0)
        {
            int const lw = warp - kLoadWarp0;
            if constexpr (kKvStages > kEpiWarps)
            {
                int const tInit = kEpiWarps + lw;
                if (tInit < kKvStages && tInit < ntiles)
                {
                    loadKvTile(tInit, nslots, lane, blocksCta, tableR, a.pagesPtr, a.pageStride,
                        smemAddr(sm.u.p1.sKv[tInit]), smemAddr(sm.u.p1.sSfa[tInit]), &sm.kvFull[tInit]);
                }
            }
            for (int t = kKvStages + lw; t < ntiles; t += kLoadWarps)
            {
                int const s = t % kKvStages;
                uint32_t const ph = static_cast<uint32_t>(((t / kKvStages) - 1) & 1);
                mbarWaitAcquire(&sm.kvEmpty[s], ph);
                loadKvTile(t, nslots, lane, blocksCta, tableR, a.pagesPtr, a.pageStride, smemAddr(sm.u.p1.sKv[s]),
                    smemAddr(sm.u.p1.sSfa[s]), &sm.kvFull[s]);
            }
        }
    }

    if (warp == kMmaWarp)
    {
        uint8_t const* qRow = a.qPtr + static_cast<int64_t>(rowIdx) * 2048;
        uint32_t const qBase = smemAddr(sm.u.p1.sQ);
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int const g = lane + (i << 5);
            int const head = g >> 2;
            uint32_t const dst = qBase + head * 64u + (((g & 3) ^ ((head >> 1) & 3)) << 4);
            cpAsync16(dst, qRow + g * 16);
        }
        cpAsync4(smemAddr(sm.u.p1.sSfb) + lane * 16u, a.sfqPtr + static_cast<int64_t>(rowIdx) * kHeads + lane);
        cpAsyncArriveNoinc(&sm.qBar);

        mbarWaitAcquire(&sm.qBar, 0U);
        fenceProxyAsyncSmem();
        if (ntiles > 0 && electOne())
        {
            tcgen05CpSf(tmemBase + kSfbBase, smemAddr(sm.u.p1.sSfb));
        }

        uint64_t const db0 = makeDescSw64(qBase);
        constexpr uint32_t kId0 = makeIdescMxf4(128, kHeads, 0, 0);
        constexpr uint32_t kId1 = makeIdescMxf4(128, kHeads, 2, 2);

        for (int t = 0; t < ntiles; ++t)
        {
            int const s = t % kKvStages;
            uint32_t const sph = static_cast<uint32_t>((t / kKvStages) & 1);
            mbarWaitAcquire(&sm.kvFull[s], sph);
            fenceProxyAsyncSmem();

            int const st = t & 1;
            if (t >= kAccStages)
            {
                uint32_t const aph = static_cast<uint32_t>(((t >> 1) - 1) & 1);
                mbarWaitAcquire(&sm.accEmpty[st], aph);
            }
            tcgen05AfterThreadSync();
            if (electOne())
            {
                uint32_t const tsfa = tmemBase + kSfaBase + static_cast<uint32_t>(st) * 8u;
                tcgen05CpSf(tsfa, smemAddr(sm.u.p1.sSfa[s]));
                uint64_t const da0 = makeDescSw64(smemAddr(sm.u.p1.sKv[s]));
                uint32_t const dTmem = tmemBase + static_cast<uint32_t>(st * kHeads);
                tcgen05MmaMxf4(dTmem, da0, db0, kId0, tsfa, tmemBase + kSfbBase, 0u);
                tcgen05MmaMxf4(dTmem, da0 + 2, db0 + 2, kId1, tsfa, tmemBase + kSfbBase, 1u);
                tcgen05Commit(&sm.kvEmpty[s]);
                tcgen05Commit(&sm.accFull[st]);
            }
        }
    }
    else if (warp < kEpiWarps)
    {
        int const wg = warp >> 2;
        int const sub = warp & 3;
        constexpr int kNumWg = kEpiWarps / 4;
        uint32_t const tmemSub = static_cast<uint32_t>(sub * 32) << 16;

        for (int t = wg; t < ntiles; t += kNumWg)
        {
            int const st = t & 1;
            uint32_t const aph = static_cast<uint32_t>((t >> 1) & 1);
            mbarWaitAcquire(&sm.accFull[st], aph);
            tcgen05AfterThreadSync();

            uint32_t acc[32];
            tcgen05LdX32(tmemBase + static_cast<uint32_t>(st * kHeads) + tmemSub, acc);
            tcgen05BeforeThreadSync();
            mbarArrive(&sm.accEmpty[st]);

            uint32_t const bits = headSumBf16(acc, sm.sW);
            uint16_t const key = static_cast<uint16_t>(bf16ToOrderedKey(bits));
            int const col = (t << 7) + (sub << 5) + lane;
            if (col < actual)
            {
                sm.sharedOrdered[col] = key;
                redSmemAddS32(&sm.localHist[(key >> 8) & 0xFFu], 1);
            }
        }
    }

    __syncthreads();
    if (warp == kMmaWarp)
    {
        tcgen05Dealloc(tmemBase, kTmemCols);
    }

    // Phase 2: 2-round DSMEM cluster radix Top-512.
    {
        constexpr int kZeroV4 = (2 * kCluster * kRadix + kRadix) / 4;
        uint4* p2V4 = reinterpret_cast<uint4*>(sm.u.p2.histAll);
        for (int i = tid; i < kZeroV4; i += kThreads)
        {
            p2V4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();
    clusterArrive();
    clusterWait();

    auto pushHist = [&](int roundIdx, int32_t const* srcHist)
    {
        constexpr int kGroups = kRadix / 4;
        uint32_t const mineSaddr = smemAddr(sm.u.p2.histAll + (roundIdx * kCluster + cta) * kRadix);
        if constexpr (kCluster * kGroups <= kThreads)
        {
            int const g = tid & 63;
            int const peer = tid >> 6;
            if (peer < kCluster)
            {
                int32_t const c0 = srcHist[4 * g + 0];
                int32_t const c1 = srcHist[4 * g + 1];
                int32_t const c2 = srcHist[4 * g + 2];
                int32_t const c3 = srcHist[4 * g + 3];
                if ((c0 | c1 | c2 | c3) != 0)
                {
                    stClusterV4(mapaSharedCluster(mineSaddr + 16u * g, static_cast<uint32_t>(peer)), c0, c1, c2, c3);
                }
            }
        }
        else
        {
            constexpr int kPeersPerThr = (kCluster * kGroups) / kThreads;
            int const g = tid & 63;
            int const part = tid >> 6;
            int32_t const c0 = srcHist[4 * g + 0];
            int32_t const c1 = srcHist[4 * g + 1];
            int32_t const c2 = srcHist[4 * g + 2];
            int32_t const c3 = srcHist[4 * g + 3];
            if ((c0 | c1 | c2 | c3) != 0)
            {
#pragma unroll
                for (int j = 0; j < kPeersPerThr; ++j)
                {
                    uint32_t const peer = static_cast<uint32_t>(part * kPeersPerThr + j);
                    stClusterV4(mapaSharedCluster(mineSaddr + 16u * g, peer), c0, c1, c2, c3);
                }
            }
        }
    };

    auto rowThreshold = [&](int roundIdx, int32_t remainingK, int32_t& outB, int32_t& outRem)
    {
        int32_t const* base = sm.u.p2.histAll + roundIdx * kCluster * kRadix;
        if constexpr (kThreads == 256)
        {
            int32_t count = 0;
#pragma unroll
            for (int c = 0; c < kCluster; ++c)
            {
                count += base[c * kRadix + tid];
            }
            int32_t incl = count;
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
                sm.sWarpSums[warp] = incl;
            }
            if (tid == 0)
            {
                sm.sScalars[0] = 0;
                sm.sScalars[1] = remainingK;
            }
            __syncthreads();
            int32_t before = 0;
#pragma unroll
            for (int w = 0; w < kNumWarps; ++w)
            {
                if (w < warp)
                {
                    before += sm.sWarpSums[w];
                }
            }
            incl += before;
            int32_t const prev = incl - count;
            if (incl >= remainingK && prev < remainingK)
            {
                sm.sScalars[0] = tid;
                sm.sScalars[1] = remainingK - prev;
            }
            __syncthreads();
        }
        else
        {
            constexpr int kHalf = kCluster / 2;
            int const bucket = tid >> 1;
            int32_t part = 0;
#pragma unroll
            for (int j = 0; j < kHalf; ++j)
            {
                part += base[((tid & 1) * kHalf + j) * kRadix + bucket];
            }
            int32_t const count = part + __shfl_xor_sync(0xFFFFFFFFu, part, 1);
            int32_t incl = count;
#pragma unroll
            for (int st = 0; st < 4; ++st)
            {
                int32_t const up = __shfl_up_sync(0xFFFFFFFFu, incl, 2 << st);
                if (lane >= (2 << st))
                {
                    incl += up;
                }
            }
            if (lane == 31)
            {
                sm.sWarpSums[warp] = incl;
            }
            if (tid == 0)
            {
                sm.sScalars[0] = 0;
                sm.sScalars[1] = remainingK;
            }
            __syncthreads();
            int32_t before = 0;
#pragma unroll
            for (int w = 0; w < kNumWarps; ++w)
            {
                if (w < warp)
                {
                    before += sm.sWarpSums[w];
                }
            }
            incl += before;
            int32_t const prev = incl - count;
            if ((tid & 1) == 0 && incl >= remainingK && prev < remainingK)
            {
                sm.sScalars[0] = bucket;
                sm.sScalars[1] = remainingK - prev;
            }
            __syncthreads();
        }
        outB = sm.sScalars[0];
        outRem = sm.sScalars[1];
    };

    pushHist(0, sm.localHist);
    clusterArrive();
    clusterWait();
    int32_t b0 = 0;
    int32_t rem0 = kTopK;
    rowThreshold(0, kTopK, b0, rem0);
    uint16_t const prefix0 = static_cast<uint16_t>(b0 << 8);

    uint32_t kr0 = 0xFFFFFFFFu;
    uint32_t kr1 = 0xFFFFFFFFu;
    if constexpr (kElemsPerThr == 4)
    {
        int const col0 = tid * 4;
        if (col0 + 3 < actual)
        {
            uint2 const v = *reinterpret_cast<uint2 const*>(sm.sharedOrdered + col0);
            kr0 = v.x;
            kr1 = v.y;
        }
        else
        {
            uint16_t tmp[4] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                if (col0 + j < actual)
                {
                    tmp[j] = sm.sharedOrdered[col0 + j];
                }
            }
            kr0 = static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16);
            kr1 = static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16);
        }
        uint16_t const k0 = static_cast<uint16_t>(kr0 & 0xFFFFu);
        uint16_t const k1 = static_cast<uint16_t>(kr0 >> 16);
        uint16_t const k2 = static_cast<uint16_t>(kr1 & 0xFFFFu);
        uint16_t const k3 = static_cast<uint16_t>(kr1 >> 16);
        if (col0 + 0 < actual && (k0 & 0xFF00u) == prefix0)
        {
            redSmemAddS32(&sm.u.p2.localHistR1[k0 & 0xFFu], 1);
        }
        if (col0 + 1 < actual && (k1 & 0xFF00u) == prefix0)
        {
            redSmemAddS32(&sm.u.p2.localHistR1[k1 & 0xFFu], 1);
        }
        if (col0 + 2 < actual && (k2 & 0xFF00u) == prefix0)
        {
            redSmemAddS32(&sm.u.p2.localHistR1[k2 & 0xFFu], 1);
        }
        if (col0 + 3 < actual && (k3 & 0xFF00u) == prefix0)
        {
            redSmemAddS32(&sm.u.p2.localHistR1[k3 & 0xFFu], 1);
        }
    }
    else
    {
#pragma unroll 1
        for (int j = 0; j < kElemsPerThr; ++j)
        {
            int const col = tid * kElemsPerThr + j;
            if (col < actual)
            {
                uint16_t const ov = sm.sharedOrdered[col];
                if ((ov & 0xFF00u) == prefix0)
                {
                    redSmemAddS32(&sm.u.p2.localHistR1[ov & 0xFFu], 1);
                }
            }
        }
    }
    __syncthreads();
    pushHist(1, sm.u.p2.localHistR1);
    clusterArrive();
    clusterWait();
    int32_t b1 = 0;
    int32_t remainingK = rem0;
    rowThreshold(1, rem0, b1, remainingK);
    uint16_t const prefix = static_cast<uint16_t>(prefix0 | b1);

    if (warp < kCluster)
    {
        int32_t const* h0 = sm.u.p2.histAll + warp * kRadix;
        int32_t const* h1 = sm.u.p2.histAll + (kCluster + warp) * kRadix;
        int32_t part = 0;
#pragma unroll
        for (int i = 0; i < kRadix / 32; ++i)
        {
            int const binIdx = (i << 5) + lane;
            if (binIdx < b0)
            {
                part += h0[binIdx];
            }
            if (binIdx < b1)
            {
                part += h1[binIdx];
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
        {
            part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
        }
        if (lane == 0)
        {
            sm.ctaCounts[warp] = part;
            sm.ctaCounts[kCluster + warp] = h1[b1];
        }
    }

    int32_t myGt = 0;
    int32_t myEq = 0;
    if constexpr (kElemsPerThr == 4)
    {
        int const col0 = tid * 4;
        uint16_t const ks[4] = {
            static_cast<uint16_t>(kr0 & 0xFFFFu),
            static_cast<uint16_t>(kr0 >> 16),
            static_cast<uint16_t>(kr1 & 0xFFFFu),
            static_cast<uint16_t>(kr1 >> 16),
        };
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            if (col0 + j < actual)
            {
                if (ks[j] < prefix)
                {
                    ++myGt;
                }
                else if (ks[j] == prefix)
                {
                    ++myEq;
                }
            }
        }
    }
    else
    {
#pragma unroll 1
        for (int j = 0; j < kElemsPerThr; ++j)
        {
            int const col = tid * kElemsPerThr + j;
            if (col < actual)
            {
                uint16_t const kv = sm.sharedOrdered[col];
                if (kv < prefix)
                {
                    ++myGt;
                }
                else if (kv == prefix)
                {
                    ++myEq;
                }
            }
        }
    }

    int32_t gtIncl = myGt;
    int32_t eqIncl = myEq;
#pragma unroll
    for (int st = 0; st < 5; ++st)
    {
        int32_t const upGt = __shfl_up_sync(0xFFFFFFFFu, gtIncl, 1 << st);
        int32_t const upEq = __shfl_up_sync(0xFFFFFFFFu, eqIncl, 1 << st);
        if (lane >= (1 << st))
        {
            gtIncl += upGt;
            eqIncl += upEq;
        }
    }
    if (lane == 31)
    {
        sm.sWarpSums[warp] = gtIncl;
        sm.sWarpEq[warp] = eqIncl;
    }
    __syncthreads();

    int32_t above = 0;
    int32_t ties = 0;
    if (lane < kCluster)
    {
        above = sm.ctaCounts[lane];
        ties = sm.ctaCounts[kCluster + lane];
    }
    int32_t tiesIncl = ties;
#pragma unroll
    for (int st = 0; st < kClusterSteps; ++st)
    {
        int32_t const up = __shfl_up_sync(0xFFFFFFFFu, tiesIncl, 1 << st);
        if (lane >= (1 << st))
        {
            tiesIncl += up;
        }
    }
    int32_t admit = remainingK - (tiesIncl - ties);
    if (admit > ties)
    {
        admit = ties;
    }
    if (admit < 0)
    {
        admit = 0;
    }
    int32_t const taken = above + admit;
    int32_t takenIncl = taken;
#pragma unroll
    for (int st = 0; st < kClusterSteps; ++st)
    {
        int32_t const up = __shfl_up_sync(0xFFFFFFFFu, takenIncl, 1 << st);
        if (lane >= (1 << st))
        {
            takenIncl += up;
        }
    }
    int32_t const need = __shfl_sync(0xFFFFFFFFu, admit, cta);
    int32_t const base = __shfl_sync(0xFFFFFFFFu, takenIncl - taken, cta);
    int32_t const total = __shfl_sync(0xFFFFFFFFu, takenIncl, kCluster - 1);

    int32_t gtBefore = gtIncl - myGt;
    int32_t eqBefore = eqIncl - myEq;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w)
    {
        if (w < warp)
        {
            gtBefore += sm.sWarpSums[w];
            eqBefore += sm.sWarpEq[w];
        }
    }
    int32_t const eqAdmittedBefore = (eqBefore < need) ? eqBefore : need;
    int32_t slot = base + gtBefore + eqAdmittedBefore;

    if (myGt > 0 || (myEq > 0 && eqBefore < need))
    {
        if constexpr (kElemsPerThr == 4)
        {
            int const col0 = tid * 4;
            uint16_t const ks[4] = {
                static_cast<uint16_t>(kr0 & 0xFFFFu),
                static_cast<uint16_t>(kr0 >> 16),
                static_cast<uint16_t>(kr1 & 0xFFFFu),
                static_cast<uint16_t>(kr1 >> 16),
            };
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int const col = col0 + j;
                if (col < actual)
                {
                    uint16_t const kv = ks[j];
                    if (kv < prefix)
                    {
                        outRow[slot++] = __ldg(posRow + chunkStart + col);
                    }
                    else if (kv == prefix)
                    {
                        if (eqBefore < need)
                        {
                            outRow[slot++] = __ldg(posRow + chunkStart + col);
                        }
                        ++eqBefore;
                    }
                }
            }
        }
        else
        {
#pragma unroll 1
            for (int j = 0; j < kElemsPerThr; ++j)
            {
                int const col = tid * kElemsPerThr + j;
                if (col < actual)
                {
                    uint16_t const kv = sm.sharedOrdered[col];
                    if (kv < prefix)
                    {
                        outRow[slot++] = __ldg(posRow + chunkStart + col);
                    }
                    else if (kv == prefix)
                    {
                        if (eqBefore < need)
                        {
                            outRow[slot++] = __ldg(posRow + chunkStart + col);
                        }
                        ++eqBefore;
                    }
                }
            }
        }
    }
    if (cta == kCluster - 1)
    {
        for (int k = total + tid; k < kTopK; k += kThreads)
        {
            outRow[k] = -1;
        }
    }
    pdlLaunchDependents(usePdl);
#endif
}

template <int kCluster, int kKvStages, int kThreads, int kMinCsm>
void ensureDynamicSmemAttribute()
{
    static std::array<std::atomic<bool>, kMaxDevices> configured{};
    int const device = common::getDevice();
    if (device >= 0 && device < kMaxDevices && configured[device].load(std::memory_order_acquire))
    {
        return;
    }
    constexpr size_t kSmem = sizeof(ReindexSmem<kCluster, kKvStages, kThreads>);
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(reindexSelectSm103Kernel<kCluster, kKvStages, kThreads, kMinCsm>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    if (device >= 0 && device < kMaxDevices)
    {
        configured[device].store(true, std::memory_order_release);
    }
}

template <int kCluster, int kKvStages, int kThreads, int kMinCsm>
void launchReindexCluster(ReindexKernelArgs const& args, cudaStream_t stream)
{
    constexpr size_t kSmem = sizeof(ReindexSmem<kCluster, kKvStages, kThreads>);
    ensureDynamicSmemAttribute<kCluster, kKvStages, kThreads, kMinCsm>();

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<uint32_t>(args.rows * kCluster), 1, 1);
    cfg.blockDim = dim3(static_cast<uint32_t>(kThreads), 1, 1);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = static_cast<unsigned int>(kCluster);
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    if (args.usePdl != 0)
    {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, reindexSelectSm103Kernel<kCluster, kKvStages, kThreads, kMinCsm>, args));
}

} // namespace

void runReindexSelect(ReindexSelectParams const& params, cudaStream_t stream)
{
    if (params.rows <= 0)
    {
        return;
    }
    ReindexKernelArgs args{};
    args.qPtr = params.q;
    args.sfqPtr = params.sfQ;
    args.wPtr = params.weights;
    args.pagesPtr = params.pages;
    args.tablePtr = params.table;
    args.reqPtr = params.rowRequests;
    args.blocksPtr = params.blocks;
    args.countsPtr = params.counts;
    args.posPtr = params.positions;
    args.outPtr = params.out;
    args.rows = params.rows;
    args.tableStride = params.tableStride;
    args.blocksStride = params.blocksStride;
    args.posStride = params.posStride;
    args.pageStride = params.pageStride;
    args.usePdl = params.enablePdl ? 1 : 0;

    if (params.rows <= 12)
    {
        launchReindexCluster<8, 16, 512, 1>(args, stream);
    }
    else if (params.rows <= 32)
    {
        launchReindexCluster<8, 8, 512, 2>(args, stream);
    }
    else
    {
        launchReindexCluster<8, 6, 256, 3>(args, stream);
    }
}

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
