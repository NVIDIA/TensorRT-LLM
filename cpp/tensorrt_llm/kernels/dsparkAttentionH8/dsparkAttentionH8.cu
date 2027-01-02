/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "dsparkAttentionH8.h"

#include <cuda_bf16.h>
#include <math_constants.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::dsparkAttentionH8
{
namespace
{

constexpr int kWindow = 128;
constexpr int kPaddedKvRow = kHeadDim + 8;
constexpr int kRowBytes = kPaddedKvRow * sizeof(uint16_t);
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMmaK = 16;
constexpr int kDraftTile = 16;
constexpr uint32_t kFullMask = 0xFFFFFFFFU;
constexpr float kLog2e = 1.4426950408889634F;

template <int kClusterSize>
struct Shared
{
    static constexpr int kWindowRows = kWindow / kClusterSize;
    static constexpr int kKeys = kWindowRows + kDraftTile;
    static constexpr int kProbabilityStride = kKeys + 8;

    alignas(128) uint16_t sK[kKeys * kPaddedKvRow];
    alignas(128) uint16_t sQ[kHeads * kPaddedKvRow];
    alignas(16) uint16_t sP[2][kHeads * kProbabilityStride];
    alignas(16) float sClusO[32 * 128];
    alignas(16) float sClusML[kClusterSize * kHeads * 2];
    alignas(16) float sClusFac[kHeads * (kClusterSize + 1)];
    alignas(16) float sTileMax[kKeys / kMmaK * kHeads];
    alignas(16) float sTileSum[kKeys / kMmaK * kHeads];
    alignas(16) float sSink[kHeads];
    alignas(16) float sRope[kRopeDim];
    uint8_t sValid[kKeys];
    alignas(8) uint64_t sMbarML;
    alignas(8) uint64_t sMbarO;
    alignas(8) uint64_t sMbarTma;
};

__device__ __forceinline__ uint32_t smemAddress(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void pdlWait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdlLaunch()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void copy16(uint32_t dst, void const* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void waitForCopies()
{
    asm volatile("cp.async.wait_all;" ::: "memory");
}

__device__ __forceinline__ void expectBytes(uint32_t addr, uint32_t bytes)
{
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], 1;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr),
        "r"(bytes)
        : "memory");
}

// A missing completion must surface as a CUDA launch failure instead of hanging the stream.
__device__ __forceinline__ uint64_t globalTime()
{
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

template <bool kCluster>
__device__ __forceinline__ void waitForTransaction(uint32_t addr)
{
    auto ready = [addr]()
    {
        uint32_t result;
        if constexpr (kCluster)
        {
            asm volatile(
                "{ .reg .pred p; mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;"
                " selp.u32 %0, 1, 0, p; }"
                : "=r"(result)
                : "r"(addr)
                : "memory");
        }
        else
        {
            asm volatile(
                "{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], 0;"
                " selp.u32 %0, 1, 0, p; }"
                : "=r"(result)
                : "r"(addr)
                : "memory");
        }
        return result != 0;
    };
    constexpr uint64_t kTimeoutNs = 1'000'000'000;
    uint64_t const start = globalTime();
    do
    {
        if (ready())
        {
            return;
        }
    } while (globalTime() - start < kTimeoutNs);
    // The transaction may have completed between the last poll and the clock read.
    if (!ready())
    {
        asm volatile("trap;");
    }
}

__device__ __forceinline__ void bulkLoad(uint32_t dst, void const* src, uint32_t bytes, uint32_t mbar)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(mbar)
                 : "memory");
}

__device__ __forceinline__ uint32_t clusterAddress(uint32_t addr, int cta_rank)
{
    uint32_t out;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(cta_rank));
    return out;
}

__device__ __forceinline__ void clusterArrive()
{
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void clusterWait()
{
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ void storePeerFloat2(uint32_t addr, uint32_t mbar, float v0, float v1)
{
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(addr),
                 "f"(v0), "f"(v1), "r"(mbar)
                 : "memory");
}

__device__ __forceinline__ void storePeerFloat4(uint32_t addr, uint32_t mbar, float v0, float v1, float v2, float v3)
{
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(addr),
        "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(mbar)
        : "memory");
}

__device__ __forceinline__ void loadMatrix4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void loadMatrix4Transposed(
    uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void loadMatrix2(uint32_t addr, uint32_t& r0, uint32_t& r1)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mmaBf16(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float exp2F32(float x)
{
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint16_t bf16Bits(float x)
{
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void unpackBf16(uint32_t packed, float& f0, float& f1)
{
    f0 = __uint_as_float((packed & 0xFFFFu) << 16);
    f1 = __uint_as_float(packed & 0xFFFF0000u);
}

template <int kClusterSize>
__global__ __cluster_dims__(kClusterSize, 1, 1) __launch_bounds__(kThreads, 2) void DSparkAttentionH8(Params p)
{
    using Smem = Shared<kClusterSize>;
    constexpr int kProwBf16 = Smem::kProbabilityStride;
    constexpr int kProwBytes = kProwBf16 * sizeof(uint16_t);
    constexpr int kWindowRows = Smem::kWindowRows;
    constexpr int kTilesPerOwner = 32 / kClusterSize;
    constexpr int kWarpsPerOwner = kWarps / kClusterSize;
    constexpr int kOBytes = sizeof(Smem::sClusO);
    constexpr int kMLBytes = sizeof(Smem::sClusML);

    extern __shared__ __align__(128) uint8_t storage[];
    auto& sm = *reinterpret_cast<Smem*>(storage);
    int const thread = threadIdx.x;
    int const warp = thread / 32;
    int const lane = thread % 32;
    int const group = lane / 4;
    int const ha = 2 * (lane % 4);
    int const hb = ha + 1;
    int const rank = blockIdx.x;
    int const queryRow = blockIdx.y;
    int const batch = queryRow / p.blockSize;
    bool const hasDraft = rank == kClusterSize - 1;
    int const keyRows = kWindowRows + (hasDraft ? kDraftTile : 0);
    int const keyTiles = keyRows / kMmaK;

    uint32_t const kSmem = smemAddress(sm.sK);
    uint32_t const qSmem = smemAddress(sm.sQ);
    if (thread == 0)
    {
        expectBytes(smemAddress(&sm.sMbarML), kMLBytes);
        expectBytes(smemAddress(&sm.sMbarO), kOBytes);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    clusterArrive();

    // All global reads can depend on a producer in the current graph.
    if (p.usePdl)
    {
        pdlWait();
        if (p.releaseEarly)
        {
            pdlLaunch();
        }
    }
    if (thread < kHeads)
    {
        sm.sSink[thread] = __ldg(p.attnSink + thread) * kLog2e;
    }
    if (thread < kRopeDim)
    {
        sm.sRope[thread] = __ldg(p.inverseRopeFreqs + int64_t{queryRow} * kRopeDim + thread);
    }

    int64_t const end = __ldg(p.positions + batch);
    int64_t const length = __ldg(p.validLengths + batch);
    int64_t const capacity = __ldg(p.capacities + batch);
    auto keySource = [&](int row) -> uint16_t const*
    {
        if (row >= kWindowRows)
        {
            int const draft = row - kWindowRows;
            return draft < p.blockSize ? p.draftKv + (int64_t{batch} * kDraftStorage + draft) * kHeadDim : nullptr;
        }
        if (end <= 0)
        {
            return nullptr;
        }
        // Rotate the logical window into 128 columns. Ring views use these same columns.
        int const age = (end - 1 - rank * kWindowRows - row) & (kWindow - 1);
        int64_t const position = end - 1 - age;
        if (age >= length || position < 0 || position >= capacity)
        {
            return nullptr;
        }
        int64_t const column = position / p.pageSize;
        if (column >= p.tableCols)
        {
            return nullptr;
        }
        int const page = __ldg(p.blockTables + int64_t{batch} * p.tableStride + column);
        return page >= 0 && page < p.pageCount ? p.kvPages + page * p.pageStride + (position % p.pageSize) * kHeadDim
                                               : nullptr;
    };
    auto querySource = [&](int head) { return p.q + (int64_t{queryRow} * kHeads + head) * kHeadDim; };
    auto copyRow = [&](uint32_t dst, uint16_t const* src)
    {
        for (int offset = lane * 16; offset < kHeadDim * sizeof(uint16_t); offset += 32 * 16)
        {
            if (src != nullptr)
            {
                copy16(dst + offset, src + offset / sizeof(uint16_t));
            }
            else
            {
                asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" ::"r"(dst + offset) : "memory");
            }
        }
    };

    constexpr int kPayloadBytes = kHeadDim * sizeof(uint16_t);
    if constexpr (kClusterSize == 2)
    {
        // Count precisely the rows that issue a bulk copy. Invalid K rows are zero-filled for PV.
        auto const* key = thread < keyRows ? keySource(thread) : nullptr;
        if (thread < keyRows)
        {
            sm.sValid[thread] = key != nullptr;
        }
        int const rows = __syncthreads_count(key != nullptr);
        uint32_t const bar = smemAddress(&sm.sMbarTma);
        if (thread == 0)
        {
            expectBytes(bar, (rows + kHeads) * kPayloadBytes);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (thread < kHeads)
        {
            bulkLoad(qSmem + thread * kRowBytes, querySource(thread), kPayloadBytes, bar);
        }
        if (key != nullptr)
        {
            bulkLoad(kSmem + thread * kRowBytes, key, kPayloadBytes, bar);
        }
        for (int row = warp; row < keyRows; row += kWarps)
        {
            if (!sm.sValid[row])
            {
                copyRow(kSmem + row * kRowBytes, nullptr);
            }
        }
        waitForTransaction<false>(bar);
    }
    else
    {
        copyRow(qSmem + warp * kRowBytes, querySource(warp));
        for (int row = warp; row < keyRows; row += kWarps)
        {
            auto const* key = keySource(row);
            if (lane == 0)
            {
                sm.sValid[row] = key != nullptr;
            }
            copyRow(kSmem + row * kRowBytes, key);
        }
        waitForCopies();
    }
    __syncthreads();

    uint32_t const aLaneOffset = (lane & 15) * kRowBytes + 16U * (lane >> 4);
    uint32_t const bLaneOffset = (lane & 7) * kRowBytes + 16U * ((lane >> 3) & 1);
    uint32_t const pbLaneBase = smemAddress(sm.sP[lane >> 4]) + (lane & 7) * kProwBytes + 16U * ((lane >> 3) & 1);
    uint32_t const vLaneBase
        = kSmem + ((lane & 7) + 8 * (lane >> 4)) * kRowBytes + 16U * ((lane >> 3) & 1) + 2U * (64 * warp);
    int const destination = warp / kWarpsPerOwner;
    int const warpInOwner = warp % kWarpsPerOwner;

    float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F, v2 = -CUDART_INF_F, v3 = -CUDART_INF_F;
    if (warp < keyTiles)
    {
        float acc[4][4] = {};
        uint32_t aRow = kSmem + static_cast<uint32_t>(16 * warp) * kRowBytes + aLaneOffset;
        uint32_t bRow = qSmem + bLaneOffset;
#pragma unroll
        for (int j = 0; j < 32; ++j)
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            loadMatrix4(aRow + 32u * j, a0, a1, a2, a3);
            loadMatrix2(bRow + 32u * j, b0, b1);
            int c = j & 3;
            mmaBf16(a0, a1, a2, a3, b0, b1, acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
        }
        v0 = ((acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0])) * p.scaleLog2;
        v1 = ((acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1])) * p.scaleLog2;
        v2 = ((acc[0][2] + acc[1][2]) + (acc[2][2] + acc[3][2])) * p.scaleLog2;
        v3 = ((acc[0][3] + acc[1][3]) + (acc[2][3] + acc[3][3])) * p.scaleLog2;
        int kl = 16 * warp + group;
        if (sm.sValid[kl] == 0)
        {
            v0 = -CUDART_INF_F;
            v1 = -CUDART_INF_F;
        }
        if (sm.sValid[kl + 8] == 0)
        {
            v2 = -CUDART_INF_F;
            v3 = -CUDART_INF_F;
        }
        float wm_a = fmaxf(v0, v2), wm_b = fmaxf(v1, v3);
        wm_a = fmaxf(wm_a, __shfl_xor_sync(kFullMask, wm_a, 4));
        wm_b = fmaxf(wm_b, __shfl_xor_sync(kFullMask, wm_b, 4));
        wm_a = fmaxf(wm_a, __shfl_xor_sync(kFullMask, wm_a, 8));
        wm_b = fmaxf(wm_b, __shfl_xor_sync(kFullMask, wm_b, 8));
        wm_a = fmaxf(wm_a, __shfl_xor_sync(kFullMask, wm_a, 16));
        wm_b = fmaxf(wm_b, __shfl_xor_sync(kFullMask, wm_b, 16));
        if (group == 0)
        {
            sm.sTileMax[warp * kHeads + ha] = wm_a;
            sm.sTileMax[warp * kHeads + hb] = wm_b;
        }
    }
    __syncthreads();

    if (warp < keyTiles)
    {
        float tm_a = sm.sTileMax[ha], tm_b = sm.sTileMax[hb];
        for (int w = 1; w < keyTiles; ++w)
        {
            tm_a = fmaxf(tm_a, sm.sTileMax[w * kHeads + ha]);
            tm_b = fmaxf(tm_b, sm.sTileMax[w * kHeads + hb]);
        }
        float p0 = (v0 > -CUDART_INF_F) ? exp2F32(v0 - tm_a) : 0.0f;
        float p1 = (v1 > -CUDART_INF_F) ? exp2F32(v1 - tm_b) : 0.0f;
        float p2 = (v2 > -CUDART_INF_F) ? exp2F32(v2 - tm_a) : 0.0f;
        float p3 = (v3 > -CUDART_INF_F) ? exp2F32(v3 - tm_b) : 0.0f;
        int kl = 16 * warp + group;
        // Keep the rounding residual in BF16 so PV can track the FP32 softmax weights.
        auto storeProbability = [&](int index, float probability)
        {
            auto const rounded = bf16Bits(probability);
            sm.sP[0][index] = rounded;
            sm.sP[1][index] = bf16Bits(probability - __uint_as_float(static_cast<uint32_t>(rounded) << 16));
        };
        storeProbability(ha * kProwBf16 + kl, p0);
        storeProbability(hb * kProwBf16 + kl, p1);
        storeProbability(ha * kProwBf16 + kl + 8, p2);
        storeProbability(hb * kProwBf16 + kl + 8, p3);
        float ps_a = p0 + p2, ps_b = p1 + p3;
        ps_a += __shfl_xor_sync(kFullMask, ps_a, 4);
        ps_b += __shfl_xor_sync(kFullMask, ps_b, 4);
        ps_a += __shfl_xor_sync(kFullMask, ps_a, 8);
        ps_b += __shfl_xor_sync(kFullMask, ps_b, 8);
        ps_a += __shfl_xor_sync(kFullMask, ps_a, 16);
        ps_b += __shfl_xor_sync(kFullMask, ps_b, 16);
        if (group == 0)
        {
            sm.sTileSum[warp * kHeads + ha] = ps_a;
            sm.sTileSum[warp * kHeads + hb] = ps_b;
        }
    }
    __syncthreads();

    clusterWait();

    // Share each CTA's local max/sum and FP32 PV partials across the cluster.
    if (thread < kHeads)
    {
        float tm = sm.sTileMax[thread], ts = sm.sTileSum[thread];
        for (int w = 1; w < keyTiles; ++w)
        {
            tm = fmaxf(tm, sm.sTileMax[w * kHeads + thread]);
            ts += sm.sTileSum[w * kHeads + thread];
        }
        uint32_t mlOffset = smemAddress(&sm.sClusML[(rank * kHeads + thread) * 2]);
        uint32_t mlBar = smemAddress(&sm.sMbarML);
#pragma unroll
        for (int dest = 0; dest < kClusterSize; ++dest)
        {
            storePeerFloat2(clusterAddress(mlOffset, dest), clusterAddress(mlBar, dest), tm, ts);
        }
    }

    uint32_t const oBar = clusterAddress(smemAddress(&sm.sMbarO), destination);
    float oc[4][4] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half)
    {
        for (int ks = 0; ks < keyTiles; ++ks)
        {
            uint32_t pb0, pb1, residual0, residual1;
            loadMatrix4(pbLaneBase + 32u * ks, pb0, pb1, residual0, residual1);
#pragma unroll
            for (int i = 2 * half; i < 2 * half + 2; ++i)
            {
                uint32_t va0, va1, va2, va3;
                loadMatrix4Transposed(
                    vLaneBase + static_cast<uint32_t>(16 * ks) * kRowBytes + 32u * i, va0, va1, va2, va3);
                mmaBf16(va0, va1, va2, va3, pb0, pb1, oc[i][0], oc[i][1], oc[i][2], oc[i][3]);
                mmaBf16(va0, va1, va2, va3, residual0, residual1, oc[i][0], oc[i][1], oc[i][2], oc[i][3]);
            }
        }
#pragma unroll
        for (int i = 2 * half; i < 2 * half + 2; ++i)
        {
            int tile = warpInOwner * 4 + i;
            uint32_t dstOffset = smemAddress(&sm.sClusO[(rank * kTilesPerOwner + tile) * 128 + lane * 4]);
            storePeerFloat4(clusterAddress(dstOffset, destination), oBar, oc[i][0], oc[i][1], oc[i][2], oc[i][3]);
        }
    }

    clusterArrive();
    waitForTransaction<true>(smemAddress(&sm.sMbarML));
    if (thread < kHeads * kClusterSize)
    {
        constexpr uint32_t kClusMask
            = (kHeads * kClusterSize < 32) ? ((1u << (kHeads * kClusterSize)) - 1u) : kFullMask;
        int fh = thread / kClusterSize, fsrc = thread % kClusterSize;
        float rm = sm.sClusML[(fsrc * kHeads + fh) * 2];
        float rl = sm.sClusML[(fsrc * kHeads + fh) * 2 + 1];
        float top = fmaxf(sm.sSink[fh], rm);
        top = fmaxf(top, __shfl_xor_sync(kClusMask, top, 1));
        if constexpr (kClusterSize >= 4)
            top = fmaxf(top, __shfl_xor_sync(kClusMask, top, 2));
        float fs = (rm > -CUDART_INF_F) ? exp2F32(rm - top) : 0.0f;
        sm.sClusFac[fh * (kClusterSize + 1) + fsrc] = fs;
        float part = fs * rl;
        float den = exp2F32(sm.sSink[fh] - top);
        int baseLane = (thread & 31) - fsrc;
#pragma unroll
        for (int k = 0; k < kClusterSize; ++k)
            den += __shfl_sync(kClusMask, part, baseLane + k);
        if (fsrc == 0)
            sm.sClusFac[fh * (kClusterSize + 1) + kClusterSize] = __fdiv_rn(1.0f, den);
    }
    __syncthreads();
    waitForTransaction<true>(smemAddress(&sm.sMbarO));

    constexpr int kOwnerDim = kHeadDim / kClusterSize;
    int const ownerBase = rank * kOwnerDim;
    float const invA = sm.sClusFac[ha * (kClusterSize + 1) + kClusterSize];
    float const invB = sm.sClusFac[hb * (kClusterSize + 1) + kClusterSize];

    for (int ti = warp; ti < kTilesPerOwner; ti += 8)
    {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int src = 0; src < kClusterSize; ++src)
        {
            float fa = sm.sClusFac[ha * (kClusterSize + 1) + src];
            float fb = sm.sClusFac[hb * (kClusterSize + 1) + src];
            float4 v = *reinterpret_cast<float4 const*>(&sm.sClusO[(src * kTilesPerOwner + ti) * 128 + lane * 4]);
            s0 = __fmaf_rn(v.x, fa, s0);
            s1 = __fmaf_rn(v.y, fb, s1);
            s2 = __fmaf_rn(v.z, fa, s2);
            s3 = __fmaf_rn(v.w, fb, s3);
        }
        int ch = ownerBase + 16 * ti + group;
        uint16_t w0 = bf16Bits(s0 * invA), w1 = bf16Bits(s1 * invB);
        uint16_t w2 = bf16Bits(s2 * invA), w3 = bf16Bits(s3 * invB);
        if (ch >= (kHeadDim - kRopeDim))
        {
            int pair0 = (ch - (kHeadDim - kRopeDim)) >> 1, odd = group & 1;
            {
                uint32_t own = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
                uint32_t par = __shfl_xor_sync(kFullMask, own, 4);
                float xa, xb, pa, pb;
                unpackBf16(own, xa, xb);
                unpackBf16(par, pa, pb);
                float c = sm.sRope[2 * pair0];
                float sn = odd ? -sm.sRope[2 * pair0 + 1] : sm.sRope[2 * pair0 + 1];
                w0 = bf16Bits(__fmaf_rn(xa, c, __fmul_rn(pa, sn)));
                w1 = bf16Bits(__fmaf_rn(xb, c, __fmul_rn(pb, sn)));
            }
            {
                uint32_t own = static_cast<uint32_t>(w2) | (static_cast<uint32_t>(w3) << 16);
                uint32_t par = __shfl_xor_sync(kFullMask, own, 4);
                float xa, xb, pa, pb;
                unpackBf16(own, xa, xb);
                unpackBf16(par, pa, pb);
                float c = sm.sRope[2 * (pair0 + 4)];
                float sn = odd ? -sm.sRope[2 * (pair0 + 4) + 1] : sm.sRope[2 * (pair0 + 4) + 1];
                w2 = bf16Bits(__fmaf_rn(xa, c, __fmul_rn(pa, sn)));
                w3 = bf16Bits(__fmaf_rn(xb, c, __fmul_rn(pb, sn)));
            }
        }
        uint32_t own01 = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
        uint32_t own23 = static_cast<uint32_t>(w2) | (static_cast<uint32_t>(w3) << 16);
        uint32_t peer01 = __shfl_xor_sync(kFullMask, own01, 4);
        uint32_t peer23 = __shfl_xor_sync(kFullMask, own23, 4);
        if ((group & 1) == 0)
        {
            uint16_t* outRow = p.out + static_cast<int64_t>(queryRow) * (kHeads * kHeadDim);
            *reinterpret_cast<uint32_t*>(outRow + ha * kHeadDim + ch) = (own01 & 0xFFFFu) | ((peer01 & 0xFFFFu) << 16);
            *reinterpret_cast<uint32_t*>(outRow + hb * kHeadDim + ch) = (own01 >> 16) | (peer01 & 0xFFFF0000u);
            *reinterpret_cast<uint32_t*>(outRow + ha * kHeadDim + ch + 8)
                = (own23 & 0xFFFFu) | ((peer23 & 0xFFFFu) << 16);
            *reinterpret_cast<uint32_t*>(outRow + hb * kHeadDim + ch + 8) = (own23 >> 16) | (peer23 & 0xFFFF0000u);
        }
    }
    clusterWait();

    if (p.usePdl && !p.releaseEarly)
    {
        pdlLaunch();
    }
}

template <int kClusterSize>
cudaError_t launchCluster(Params const& p, cudaStream_t stream)
{
    auto const kernel = DSparkAttentionH8<kClusterSize>;
    constexpr auto kSmemBytes = sizeof(Shared<kClusterSize>);
    auto const status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (status != cudaSuccess)
    {
        return status;
    }
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kClusterSize, p.batch * p.blockSize, 1);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = kSmemBytes;
    config.stream = stream;
    config.attrs = p.usePdl ? &pdl : nullptr;
    config.numAttrs = p.usePdl ? 1 : 0;
    return cudaLaunchKernelEx(&config, kernel, p);
}

} // namespace

cudaError_t launch(Params const& params, cudaStream_t stream)
{
    switch (clusterSizeForBatch(params.batch))
    {
    case 4: return launchCluster<4>(params, stream);
    case 2: return launchCluster<2>(params, stream);
    default: return cudaErrorInvalidValue;
    }
}

} // namespace kernels::dsparkAttentionH8

TRTLLM_NAMESPACE_END
