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

#include "glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/csrc/postAttentionHopWide.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace post_attention_hop
{
namespace
{
namespace cg = cooperative_groups;

// The 8-row hop (postAttentionHop.cu) with router logits, rescheduled for 9-24 rows.
//
// Per row, every step is the 8-row hop's, in the same order and with the same operands:
//   * CTA c of a cluster owns hidden slice c (768 elements, 96 vectors of 8); the rank sum of a vector adds the 8
//     ranks' BF16 partials in FP32 in rank order from +0.0, then adds the BF16 residual (bf16 add), and forms the
//     vector's sum of squares of the BF16 result element by element;
//   * the slice's sum of squares is the warp butterfly over each 32 vectors, then (w0 + w2) + w1; the row's is the 8
//     slices' in slice order; rcpRms = rsqrtf(sum / 6144 + eps); normed = bf16(float(y) * rcpRms * float(gamma));
//   * the logits of 64 experts of one cluster are formed per slice by the same 12 warps (4 expert tiles of m16 x
//     3 k-groups of 256, 4 MMA chains summed (c0 + c1) + (c2 + c3)) on the same register fragments, then summed over
//     the k-groups in order from +0.0 and over the 8 slices by the same lane butterfly.
// The router MMA's n dimension holds the rows a CTA owns, as in the 8-row hop; an output column of an m16n8k16 MMA
// depends only on that column of B, so a row's logits do not depend on which column, or which other rows, it shares
// the tile with.
//
// What changes is the row grouping. The 8-row hop has 4 expert groups x min(R, 3) row groups and at most 3 rows per
// CTA; for R rows the wide hop has 4 x kRowSplit clusters of 8 CTAs (kRowSplit = 3: 96 CTAs; 4: 128) and
// ceil(R / kRowSplit) <= 8 rows per CTA, so a CTA thread collects up to two vectors (384 threads, 768 row-slice
// vectors at 8 rows). Every CTA of the grid spins on data other CTAs of every rank publish, so the grid must be
// co-resident (one CTA per SM); the caller checks the SM count and the device's cluster capacity
// (postAttentionHopWideMaxActiveClusters: 15 clusters of 8 on a 152-SM GB300, so 4 row groups do not fit).
//
// Two protocol details differ from the 8-row hop, neither touching the arithmetic: a CTA reports its arrival (the
// protocol state has been read) right after reading the state, before any global store, instead of with a
// red.release after the rank sum; and a thread with two vectors polls both in one loop.
constexpr int kSlices = 8;
constexpr int kSlice = kHiddenDim / kSlices;
constexpr int kEltsPerVec = 8;
constexpr int kVecPerSlice = kSlice / kEltsPerVec;
constexpr int kNativeWarpsPerSlice = kVecPerSlice / 32;
// Row stride of the normalized-slice tile in 16-byte vectors (as in the 8-row hop).
constexpr int kNormedStride = kVecPerSlice + 4;
constexpr int kMmaChains = 4;
constexpr uint32_t kLamportSentinel = 0x80000000U;

// The 8-row hop's router configuration HopConfig<4, *>: these fix the logits' summation tree.
constexpr int kExpertGroups = 4;
constexpr int kThreads = 384;
constexpr int kWarps = kThreads / 32;
constexpr int kExpertsPerCluster = kNumExperts / kExpertGroups;
constexpr int kExpertTiles = kExpertsPerCluster / 16;
constexpr int kKGroups = kWarps / kExpertTiles;
constexpr int kKPerGroup = kSlice / kKGroups;
constexpr int kPairsPerGroup = kKPerGroup / 32;
constexpr int kExpertsPerOwner = kExpertsPerCluster / kSlices;
// Rows on the MMA's n8 dimension: the most rows one CTA owns.
constexpr int kMmaRows = 8;

static_assert(kHiddenDim % (kSlices * kEltsPerVec * 32) == 0);
static_assert(kVecPerSlice == kNativeWarpsPerSlice * 32);
static_assert(kExpertsPerCluster % 16 == 0 && kWarps % kExpertTiles == 0 && kSlice % (kKGroups * 32) == 0);
static_assert(kPairsPerGroup % (kMmaChains / 2) == 0);
static_assert(kExpertTiles == 4 && kKGroups == 3 && kPairsPerGroup == 8 && kExpertsPerOwner == 8);
// The owner-sum loop below steps by whole warps: 8 experts x rows x 8 slices is a multiple of 32 for any row count.
static_assert((kExpertsPerOwner * kSlices) % 32 == 0 && kThreads % 32 == 0);

struct alignas(16) WideStorage
{
    uint4 gamma[kVecPerSlice];
    float vecSq[kMmaRows][kVecPerSlice];
    float warpSq[kMmaRows][kNativeWarpsPerSlice];
    float blockSq[kMmaRows][kSlices];
    uint4 normed[kMmaRows][kNormedStride]; // local row on the MMA n dimension; unused rows stay zero
    float partial[kSlices][kKGroups][kExpertsPerOwner][kMmaRows];
    // The protocol state {current buffer, bytes to clear}, read once per CTA.
    uint32_t protocol[2];
    // Completes when all slice sums of this CTA's rows have arrived (st.async complete_tx).
    alignas(8) uint64_t normBar;
    // Completes when all partial logits of the experts this CTA owns have arrived.
    alignas(8) uint64_t routerBar;
};

#ifdef TLLM_GLM_PAH_WIDE_TIMING
// Development-only phase timestamps (globaltimer, ns) of thread 0 of every CTA for the most recent launch.
__device__ unsigned long long gWideTiming[kWideTimingMaxCtas][kWideTimingStamps];
#define WIDE_STAMP(i)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        if (threadIdx.x == 0)                                                                                          \
        {                                                                                                              \
            unsigned long long t;                                                                                      \
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));                                                      \
            gWideTiming[blockIdx.y * gridDim.x + blockIdx.x][i] = t;                                                   \
        }                                                                                                              \
    } while (0)
#else
#define WIDE_STAMP(i)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
    } while (0)
#endif

union BfVec
{
    uint4 packed;
    __nv_bfloat16 elts[kEltsPerVec];
};

__device__ __forceinline__ uint4 loadVolatile(void const* ptr)
{
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 loadConstant(void const* ptr)
{
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ bool isDirty(uint4 const& v)
{
    return v.x == kLamportSentinel || v.y == kLamportSentinel || v.z == kLamportSentinel || v.w == kLamportSentinel;
}

// Lamport payloads must never contain the sentinel word: map bf16 -0.0 to +0.0 (the reduction starts from +0.0, so
// the sum is unchanged).
__device__ __forceinline__ uint4 sanitize(uint4 v)
{
    BfVec b;
    b.packed = v;
#pragma unroll
    for (int i = 0; i < kEltsPerVec; ++i)
    {
        if (__bfloat16_as_ushort(b.elts[i]) == 0x8000U)
        {
            b.elts[i] = __ushort_as_bfloat16(0);
        }
    }
    return b.packed;
}

__device__ __forceinline__ uint32_t sharedAddr(void const* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Address of the same shared-memory object in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t clusterAddr(uint32_t addr, uint32_t rank)
{
    uint32_t out;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
    return out;
}

__device__ __forceinline__ void mbarrierInitExpectTx(uint64_t* bar, uint32_t bytes)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sharedAddr(bar)) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sharedAddr(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbarrierWaitPhase0(uint64_t* bar)
{
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "WIDE_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [%0], 0;\n"
        "@!done bra WIDE_MBAR_WAIT_%=;\n"
        "}\n" ::"r"(sharedAddr(bar))
        : "memory");
}

// Remote shared-memory stores that complete transactions on the destination CTA's mbarrier.
__device__ __forceinline__ void storeAsync(uint32_t remoteAddr, float v, uint32_t remoteBar)
{
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(remoteAddr), "f"(v),
                 "r"(remoteBar)
                 : "memory");
}

__device__ __forceinline__ void storeAsync(uint32_t remoteAddr, float a, float b, uint32_t remoteBar)
{
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(remoteAddr),
                 "f"(a), "f"(b), "r"(remoteBar)
                 : "memory");
}

__device__ __forceinline__ void mmaBf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int R, int kRowSplit>
__global__ void __launch_bounds__(kThreads, 1) postAttnHopWideKernel(PostAttnHopParams const params)
{
    static_assert(R >= kWideMinRows && R <= kWideMaxRows);
    static_assert(kRowSplit >= 1 && kRowSplit <= R);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int kClusters = kExpertGroups * kRowSplit;
    constexpr int kGridCtas = kClusters * kSlices;
    // Rows one CTA collects, normalizes and multiplies (the first row group has the most).
    constexpr int kRowsPerCta = (R + kRowSplit - 1) / kRowSplit;
    static_assert(kRowsPerCta <= kMmaRows, "the router MMA maps a CTA's rows onto the n8 dimension");
    // Row-slice vectors one thread collects.
    constexpr int kItemsPerThread = (kRowsPerCta * kVecPerSlice + kThreads - 1) / kThreads;

    __shared__ WideStorage st;

    cg::cluster_group cluster = cg::this_cluster();
    int const slice = static_cast<int>(cluster.block_rank());
    int const clusterId = blockIdx.y;
    int const expertGroup = clusterId % kExpertGroups;
    int const rowGroup = clusterId / kExpertGroups;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const sliceBase = slice * kSlice;

    // Rows this CTA collects and normalizes: local row j is global row rowGroup + j * kRowSplit.
    int const numRowsCta = (R - rowGroup + kRowSplit - 1) / kRowSplit;
    // This thread's items: item i = tid + it * kThreads is vector i % 96 of local row i / 96.
    int itemRow[kItemsPerThread];
    int itemVec[kItemsPerThread];
    bool hasItem[kItemsPerThread];
    size_t rowOff[kItemsPerThread];
    size_t slotBase[kItemsPerThread];
#pragma unroll
    for (int it = 0; it < kItemsPerThread; ++it)
    {
        int const item = tid + it * kThreads;
        itemRow[it] = item / kVecPerSlice;
        itemVec[it] = item % kVecPerSlice;
        hasItem[it] = itemRow[it] < numRowsCta;
        int const row = rowGroup + itemRow[it] * kRowSplit;
        rowOff[it] = static_cast<size_t>(row) * kHiddenDim + sliceBase + itemVec[it] * kEltsPerVec;
        // Lamport layout of one buffer: [row][source rank][kHiddenDim].
        slotBase[it] = static_cast<size_t>(row) * kNumRanks * kHiddenDim + sliceBase + itemVec[it] * kEltsPerVec;
    }
    // The cluster that writes the normalized rows and the residual.
    bool const writesOutputs = expertGroup == 0;

    // ---- Prologue: constant model weights only; may overlap the producer of `input` under PDL. ----
    if (tid < kVecPerSlice)
    {
        st.gamma[tid] = loadConstant(reinterpret_cast<uint4 const*>(params.gamma) + slice * kVecPerSlice + tid);
    }
    int const gid = lane >> 2;
    int const tig = lane & 3;
    uint4 wLo[kPairsPerGroup];
    uint4 wHi[kPairsPerGroup];
    {
        int const tile = warp % kExpertTiles;
        int const kGroup = warp / kExpertTiles;
        auto const* w = reinterpret_cast<__nv_bfloat16 const*>(params.routerWeight);
        int const expert = expertGroup * kExpertsPerCluster + tile * 16 + gid;
#pragma unroll
        for (int p = 0; p < kPairsPerGroup; ++p)
        {
            int const k = sliceBase + kGroup * kKPerGroup + p * 32 + tig * kEltsPerVec;
            wLo[p] = loadConstant(w + static_cast<size_t>(expert) * kHiddenDim + k);
            wHi[p] = loadConstant(w + static_cast<size_t>(expert + 8) * kHiddenDim + k);
        }
        // MMA columns of rows this CTA does not own stay zero.
        for (int i = tid; i < kMmaRows * kNormedStride; i += kThreads)
        {
            st.normed[i / kNormedStride][i % kNormedStride] = make_uint4(0, 0, 0, 0);
        }
    }

    // Cluster-local completion barriers: every CTA of a cluster has the same rows, so each expects the 8 slice sums
    // of its rows and the 8 x kKGroups partial tiles of the experts it owns. A split cluster barrier publishes the
    // initialization; its wait precedes the first remote store, long after all CTAs arrived.
    if (tid == 0)
    {
        mbarrierInitExpectTx(&st.normBar, static_cast<uint32_t>(numRowsCta * kSlices * sizeof(float)));
        mbarrierInitExpectTx(&st.routerBar, static_cast<uint32_t>(sizeof(st.partial)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

    // ---- Wait for the producer of `input` (and transitively of `residualIn` and the protocol state). ----
    WIDE_STAMP(0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    WIDE_STAMP(1);
    // Dependents only start their own prologue; they still wait for this grid to complete.
    asm volatile("griddepcontrol.launch_dependents;");

    auto const* input = reinterpret_cast<__nv_bfloat16 const*>(params.input);
    auto const* residualIn = reinterpret_cast<__nv_bfloat16 const*>(params.residualIn);
    uint4 res[kItemsPerThread];
    // This rank's own partial, as published (sanitized); it is used from registers, not from the multicast copy.
    uint4 own[kItemsPerThread];
#pragma unroll
    for (int it = 0; it < kItemsPerThread; ++it)
    {
        res[it] = make_uint4(0, 0, 0, 0);
        own[it] = make_uint4(0, 0, 0, 0);
        if (hasItem[it])
        {
            res[it] = *reinterpret_cast<uint4 const*>(residualIn + rowOff[it]);
            own[it] = sanitize(*reinterpret_cast<uint4 const*>(input + rowOff[it]));
        }
    }
    // ---- Protocol state: thread 0 reads it with one acquire load and reports this CTA's arrival right away with a
    // relaxed red, which the acquire load keeps after the read. Arriving before any global store of this call keeps
    // the arrival off the critical path: the 8-row hop's red.release after the rank sum waits for the CTA's
    // multicast and clearing stores to drain (~0.5 us). CTA 0 advances the state at its end, once every CTA has
    // reported. ----
    if (tid == 0)
    {
        uint32_t cur0;
        uint32_t clear0;
        asm volatile("ld.acquire.gpu.global.v2.u32 {%0, %1}, [%2];"
                     : "=r"(cur0), "=r"(clear0)
                     : "l"(params.flags)
                     : "memory");
        st.protocol[0] = cur0;
        st.protocol[1] = clear0;
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(params.flags + 2), "r"(1U) : "memory");
    }
    __syncthreads();
    WIDE_STAMP(11);
    uint32_t const cur = st.protocol[0];
    uint32_t const clearBytes = st.protocol[1];
    char* ucBase = reinterpret_cast<char*>(params.ucBuffer);
    auto* curUc = reinterpret_cast<__nv_bfloat16*>(ucBase + cur * kWideLamportBufferBytes);
    auto* curMc
        = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<char*>(params.mcBuffer) + cur * kWideLamportBufferBytes);

    // ---- Publish this rank's partial to every rank (one multicast store per vector). The rank's own partial of a
    // row slice is published by exactly one CTA of the grid: the one whose expert group is the local row mod 4. ----
#pragma unroll
    for (int it = 0; it < kItemsPerThread; ++it)
    {
        if (hasItem[it] && itemRow[it] % kExpertGroups == expertGroup)
        {
            *reinterpret_cast<uint4*>(curMc + slotBase[it] + static_cast<size_t>(params.rank) * kHiddenDim) = own[it];
        }
    }

    WIDE_STAMP(2);
    // ---- Collect the other ranks' partials. ----
    uint4 vals[kItemsPerThread][kNumRanks];
#pragma unroll
    for (int it = 0; it < kItemsPerThread; ++it)
    {
        if (hasItem[it])
        {
#pragma unroll
            for (int s = 0; s < kNumRanks; ++s)
            {
                vals[it][s] = s == params.rank
                    ? own[it]
                    : loadVolatile(curUc + slotBase[it] + static_cast<size_t>(s) * kHiddenDim);
            }
        }
    }

    // ---- Reset the previous call's buffer to the sentinel (reused two calls from now), off the poll's path. ----
    {
        uint32_t const dirty = (cur + kNumLamportBuffers - 1) % kNumLamportBuffers;
        auto* dirtyBuf = reinterpret_cast<uint4*>(ucBase + dirty * kWideLamportBufferBytes);
        uint32_t const numVec = clearBytes / sizeof(uint4);
        uint4 const sentinel = make_uint4(kLamportSentinel, kLamportSentinel, kLamportSentinel, kLamportSentinel);
        uint32_t const ctaLinear = clusterId * kSlices + slice;
        for (uint32_t j = ctaLinear * kThreads + tid; j < numVec; j += kGridCtas * kThreads)
        {
            dirtyBuf[j] = sentinel;
        }
    }

    if constexpr (kItemsPerThread == 1)
    {
        if (hasItem[0])
        {
            bool pending = true;
            while (pending)
            {
                pending = false;
#pragma unroll
                for (int s = 0; s < kNumRanks; ++s)
                {
                    if (isDirty(vals[0][s]))
                    {
                        pending = true;
                        vals[0][s] = loadVolatile(curUc + slotBase[0] + static_cast<size_t>(s) * kHiddenDim);
                    }
                }
            }
        }
    }
    else
    {
        // Two vectors: poll both in one loop, so a slot still in flight for one vector does not hold back the
        // re-polls of the other's (-0.5 us at 24 rows against polling them one after the other).
        bool pending = true;
        while (pending)
        {
            pending = false;
#pragma unroll
            for (int it = 0; it < kItemsPerThread; ++it)
            {
                if (hasItem[it])
                {
#pragma unroll
                    for (int s = 0; s < kNumRanks; ++s)
                    {
                        if (isDirty(vals[it][s]))
                        {
                            pending = true;
                            vals[it][s] = loadVolatile(curUc + slotBase[it] + static_cast<size_t>(s) * kHiddenDim);
                        }
                    }
                }
            }
        }
    }

    WIDE_STAMP(3);
    // ---- Reduce in rank order, add the residual, and form per-vector sums of squares (native arithmetic). ----
    uint4 resOut[kItemsPerThread];
#pragma unroll
    for (int it = 0; it < kItemsPerThread; ++it)
    {
        resOut[it] = make_uint4(0, 0, 0, 0);
        if (hasItem[it])
        {
            float acc[kEltsPerVec];
#pragma unroll
            for (int e = 0; e < kEltsPerVec; ++e)
            {
                acc[e] = 0.F;
            }
#pragma unroll
            for (int s = 0; s < kNumRanks; ++s)
            {
                BfVec x;
                x.packed = vals[it][s];
#pragma unroll
                for (int e = 0; e < kEltsPerVec; ++e)
                {
                    acc[e] += __bfloat162float(x.elts[e]);
                }
            }
            BfVec rv;
            rv.packed = res[it];
            BfVec y;
            float sq = 0.F;
#pragma unroll
            for (int e = 0; e < kEltsPerVec; ++e)
            {
                y.elts[e] = __hadd(__float2bfloat16(acc[e]), rv.elts[e]);
                sq += __bfloat162float(__hmul(y.elts[e], y.elts[e]));
            }
            resOut[it] = y.packed;
            st.vecSq[itemRow[it]][itemVec[it]] = sq;
        }
    }
    __syncthreads();
    WIDE_STAMP(10);

    // ---- RMS: warp butterfly over 32 vectors, then (w0 + w2) + w1 per slice, then the 8 slices in order. ----
    for (int task = warp; task < numRowsCta * kNativeWarpsPerSlice; task += kWarps)
    {
        int const j = task / kNativeWarpsPerSlice;
        int const q = task % kNativeWarpsPerSlice;
        float val = st.vecSq[j][q * 32 + lane];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            val = val + __shfl_xor_sync(0xffffffffU, val, mask, 32);
        }
        if (lane == 0)
        {
            st.warpSq[j][q] = val;
        }
    }
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid < numRowsCta * kSlices)
    {
        int const j = tid / kSlices;
        int const dst = tid % kSlices;
        float const blockSum = (st.warpSq[j][0] + st.warpSq[j][2]) + st.warpSq[j][1];
        storeAsync(
            clusterAddr(sharedAddr(&st.blockSq[j][slice]), dst), blockSum, clusterAddr(sharedAddr(&st.normBar), dst));
    }
    WIDE_STAMP(4);
    mbarrierWaitPhase0(&st.normBar);
    WIDE_STAMP(5);

#pragma unroll
    for (int it = 0; it < kItemsPerThread; ++it)
    {
        if (hasItem[it])
        {
            float fullSum = 0.F;
#pragma unroll
            for (int c = 0; c < kSlices; ++c)
            {
                fullSum += st.blockSq[itemRow[it]][c];
            }
            float const rcpRms = rsqrtf(fullSum / static_cast<float>(kHiddenDim) + params.eps);
            BfVec y;
            y.packed = resOut[it];
            BfVec g;
            g.packed = st.gamma[itemVec[it]];
            BfVec n;
#pragma unroll
            for (int e = 0; e < kEltsPerVec; ++e)
            {
                n.elts[e] = __float2bfloat16(__bfloat162float(y.elts[e]) * rcpRms * __bfloat162float(g.elts[e]));
            }
            if (writesOutputs)
            {
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(params.normOut) + rowOff[it]) = n.packed;
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(params.residualOut) + rowOff[it]) = y.packed;
            }
            st.normed[itemRow[it]][itemVec[it]] = n.packed;
        }
    }

    __syncthreads();
    WIDE_STAMP(6);
    {
        int const tile = warp % kExpertTiles;
        int const kGroup = warp / kExpertTiles;
        // Independent accumulator chains keep the MMA latency off a single dependency chain.
        float acc[kMmaChains][4] = {};
#pragma unroll
        for (int p = 0; p < kPairsPerGroup; ++p)
        {
            // One 16-byte load covers two k16 steps; the k-permutation inside a step is the same for both operands.
            uint4 const b = st.normed[gid][kGroup * (kKPerGroup / kEltsPerVec) + p * 4 + tig];
            int const chain = (2 * p) % kMmaChains;
            mmaBf16(acc[chain], wLo[p].x, wHi[p].x, wLo[p].y, wHi[p].y, b.x, b.y);
            mmaBf16(acc[chain + 1], wLo[p].z, wHi[p].z, wLo[p].w, wHi[p].w, b.z, b.w);
        }
        float sum4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            sum4[i] = (acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i]);
        }
        // Expert e (cluster-local) is owned by CTA e / kExpertsPerOwner.
        int const e0 = tile * 16 + gid;
        int const e1 = e0 + 8;
        uint32_t const owner0 = e0 / kExpertsPerOwner;
        uint32_t const owner1 = e1 / kExpertsPerOwner;
        storeAsync(clusterAddr(sharedAddr(&st.partial[slice][kGroup][e0 % kExpertsPerOwner][tig * 2]), owner0), sum4[0],
            sum4[1], clusterAddr(sharedAddr(&st.routerBar), owner0));
        storeAsync(clusterAddr(sharedAddr(&st.partial[slice][kGroup][e1 % kExpertsPerOwner][tig * 2]), owner1), sum4[2],
            sum4[3], clusterAddr(sharedAddr(&st.routerBar), owner1));
    }
    WIDE_STAMP(7);
    // Also keeps this CTA resident until every partial addressed to it has landed.
    mbarrierWaitPhase0(&st.routerBar);
    WIDE_STAMP(8);

    // This CTA owns experts [slice * kExpertsPerOwner, (slice + 1) * kExpertsPerOwner) of the cluster. Lane groups of
    // 8 sum over the 8 slices; the bound is a multiple of 32, so every warp runs an iteration with all its lanes.
    for (int i = tid; i < kExpertsPerOwner * numRowsCta * kSlices; i += kThreads)
    {
        int const c = i % kSlices;
        int const ij = i / kSlices;
        int const ei = ij / numRowsCta;
        int const j = ij % numRowsCta;
        float sum = 0.F;
#pragma unroll
        for (int kg = 0; kg < kKGroups; ++kg)
        {
            sum += st.partial[c][kg][ei][j];
        }
#pragma unroll
        for (int mask = kSlices / 2; mask > 0; mask >>= 1)
        {
            sum = sum + __shfl_xor_sync(0xffffffffU, sum, mask, kSlices);
        }
        if (c == 0)
        {
            int const r = rowGroup + j * kRowSplit;
            params.routerLogits[r * kNumExperts + expertGroup * kExpertsPerCluster + slice * kExpertsPerOwner + ei]
                = sum;
        }
    }

    WIDE_STAMP(9);
    // ---- CTA 0 advances the protocol state once every CTA has read it (arrivals above). ----
    if (tid == 0 && slice == 0 && clusterId == 0)
    {
        uint32_t arrived = 0;
        do
        {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(arrived) : "l"(params.flags + 2) : "memory");
        } while (arrived < static_cast<uint32_t>(kGridCtas));
        uint4 const next = make_uint4((cur + 1) % kNumLamportBuffers,
            static_cast<uint32_t>(R * kNumRanks * kHiddenDim * sizeof(__nv_bfloat16)), 0U, 0U);
        asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(params.flags), "r"(next.x),
                     "r"(next.y), "r"(next.z), "r"(next.w)
                     : "memory");
    }
#else
    // Clusters, distributed shared memory and PDL need SM90+; the launcher is only reached on supported devices.
    __trap();
#endif
}

template <int R, int kRowSplit>
struct WideLaunch
{
    static cudaLaunchConfig_t config(cudaLaunchAttribute (&attrs)[2], bool enablePdl, cudaStream_t stream)
    {
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = kSlices;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = enablePdl ? 1 : 0;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(kSlices, kExpertGroups * kRowSplit, 1);
        config.blockDim = dim3(kThreads, 1, 1);
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        config.attrs = attrs;
        config.numAttrs = 2;
        return config;
    }

    static cudaError_t launch(PostAttnHopParams const& params)
    {
        cudaLaunchAttribute attrs[2];
        cudaLaunchConfig_t config = WideLaunch::config(attrs, params.enablePdl, params.stream);
        return cudaLaunchKernelEx(&config, postAttnHopWideKernel<R, kRowSplit>, params);
    }

    static int maxActiveClusters()
    {
        cudaLaunchAttribute attrs[2];
        cudaLaunchConfig_t config = WideLaunch::config(attrs, false, nullptr);
        config.numAttrs = 1;
        int clusters = 0;
        if (cudaOccupancyMaxActiveClusters(&clusters, postAttnHopWideKernel<R, kRowSplit>, &config) != cudaSuccess)
        {
            return -1;
        }
        return clusters;
    }
};

// Returns op.template run<WideLaunch<R, kRowSplit>>() for the runtime row count R, or `fallback`.
template <int kRowSplit, typename Op, typename Result>
Result withRows(int numRows, Op const& op, Result fallback)
{
    switch (numRows)
    {
    case 9: return op.template run<WideLaunch<9, kRowSplit>>();
    case 10: return op.template run<WideLaunch<10, kRowSplit>>();
    case 11: return op.template run<WideLaunch<11, kRowSplit>>();
    case 12: return op.template run<WideLaunch<12, kRowSplit>>();
    case 13: return op.template run<WideLaunch<13, kRowSplit>>();
    case 14: return op.template run<WideLaunch<14, kRowSplit>>();
    case 15: return op.template run<WideLaunch<15, kRowSplit>>();
    case 16: return op.template run<WideLaunch<16, kRowSplit>>();
    case 17: return op.template run<WideLaunch<17, kRowSplit>>();
    case 18: return op.template run<WideLaunch<18, kRowSplit>>();
    case 19: return op.template run<WideLaunch<19, kRowSplit>>();
    case 20: return op.template run<WideLaunch<20, kRowSplit>>();
    case 21: return op.template run<WideLaunch<21, kRowSplit>>();
    case 22: return op.template run<WideLaunch<22, kRowSplit>>();
    case 23: return op.template run<WideLaunch<23, kRowSplit>>();
    case 24: return op.template run<WideLaunch<24, kRowSplit>>();
    default: return fallback;
    }
}

struct LaunchOp
{
    PostAttnHopParams const& params;

    template <typename L>
    cudaError_t run() const
    {
        return L::launch(params);
    }
};

struct MaxActiveClustersOp
{
    template <typename L>
    int run() const
    {
        return L::maxActiveClusters();
    }
};

} // namespace

int postAttentionHopWideRowGroups(int numRows, int rowSplit)
{
    if (numRows < kWideMinRows || numRows > kWideMaxRows)
    {
        return 0;
    }
    if (rowSplit == 0)
    {
        // 12 clusters of 8 CTAs (96 SMs), at most 8 rows per CTA.
        return 3;
    }
    return (rowSplit == 3 || rowSplit == 4) ? rowSplit : 0;
}

#ifdef TLLM_GLM_PAH_WIDE_TIMING
cudaError_t copyPostAttnHopWideTiming(unsigned long long* dst, cudaStream_t stream)
{
    return cudaMemcpyFromSymbolAsync(dst, gWideTiming, sizeof(gWideTiming), 0, cudaMemcpyDeviceToHost, stream);
}
#endif

cudaError_t invokePostAttentionHopWide(PostAttnHopParams const& params, int rowSplit)
{
    if (params.rank < 0 || params.rank >= kNumRanks || params.flags == nullptr || params.ucBuffer == nullptr
        || params.mcBuffer == nullptr || params.routerWeight == nullptr || params.routerLogits == nullptr)
    {
        return cudaErrorInvalidValue;
    }
    LaunchOp const op{params};
    switch (postAttentionHopWideRowGroups(params.numRows, rowSplit))
    {
    case 3: return withRows<3>(params.numRows, op, cudaErrorInvalidValue);
    case 4: return withRows<4>(params.numRows, op, cudaErrorInvalidValue);
    default: return cudaErrorInvalidValue;
    }
}

int postAttentionHopWideMaxActiveClusters(int numRows, int rowSplit)
{
    MaxActiveClustersOp const op{};
    switch (postAttentionHopWideRowGroups(numRows, rowSplit))
    {
    case 3: return withRows<3>(numRows, op, -1);
    case 4: return withRows<4>(numRows, op, -1);
    default: return -1;
    }
}

} // namespace post_attention_hop

TRTLLM_MV2_NAMESPACE_END
