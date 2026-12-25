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

#include "qwen4_exp/csrc/fastSplitTopKSample.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/fusedSampling/fusedSamplingKernelsCommon.cuh"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::fast_split_topk_sample
{

namespace
{

namespace tk = tensorrt_llm::kernels;
namespace tkf = tensorrt_llm::kernels::fusedSampling;

constexpr int kSplitBlock = 256;
constexpr int kSplitWarps = kSplitBlock / 32; // 8
constexpr int kFinalizeBlock = 1024;
constexpr int kFinalizeFastThreads = 256;
constexpr int kFinalizeFastWarps = kFinalizeFastThreads / 32; // 8
constexpr int kMaxElemsPerThread = 33;                        // 32 vector elements + 1 scalar tail slot
constexpr int kTieSlack = 8;

constexpr size_t align256(size_t n)
{
    return (n + 255u) & ~size_t{255u};
}

constexpr size_t kCandLogitsBytes = align256(sizeof(float) * kFastSampleMaxRows * kFastSampleCandsPerRow);
constexpr size_t kCandIdsBytes = align256(sizeof(int32_t) * kFastSampleMaxRows * kFastSampleCandsPerRow);
constexpr size_t kSplitDroppedBytes = align256(sizeof(float) * kFastSampleMaxRows * kFastSampleSplits);
constexpr size_t kSplitOkBytes = align256(sizeof(int32_t) * kFastSampleMaxRows * kFastSampleSplits);

__device__ __forceinline__ void pdlWait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdlTrigger()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void syncFast256()
{
    asm volatile("bar.sync 1, 256;" ::: "memory");
}

__device__ __forceinline__ uint64_t ldVolatileU64(uint64_t const* p)
{
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void stVolatileU64(uint64_t* p, uint64_t v)
{
    asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint32_t ldAcquireGpuU32(uint32_t const* p)
{
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void stReleaseGpuU32(uint32_t* p, uint32_t v)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.release.gpu.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void stVolatileU32(uint32_t* p, uint32_t v)
{
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

constexpr uint32_t kShardedTagMod = 0x7fffffffu;
constexpr uint32_t kShardedCounterPeriod = 2u * kShardedTagMod;

__device__ __forceinline__ uint64_t* shardedFastSlotPtr(uint64_t* base, int maxRows, int slot, int row, int globalSplit)
{
    size_t const idx
        = (static_cast<size_t>(slot) * maxRows + row) * kFastSampleSplits + static_cast<size_t>(globalSplit);
    return base + idx * kShardedFastWordsPerSplit;
}

__device__ __forceinline__ uint64_t* shardedFallbackRowPtr(
    uint64_t* base, size_t fastWords, int maxRows, int shardCols, int slot, int srcRank, int row)
{
    size_t const pairsPerRow = static_cast<size_t>(shardCols >> 1);
    size_t const idx = (static_cast<size_t>(slot) * kShardedTpSize + srcRank) * maxRows + row;
    return base + fastWords + idx * pairsPerRow;
}

__device__ __forceinline__ uint32_t waitShardedPacket(uint64_t const* addr, uint32_t tag32)
{
    uint64_t pkt = ldVolatileU64(addr);
    while (static_cast<uint32_t>(pkt >> 32) != tag32)
    {
        pkt = ldVolatileU64(addr);
    }
    return static_cast<uint32_t>(pkt);
}

__device__ __forceinline__ uint32_t floatToOrderedUint(float x)
{
    if (x == 0.0f)
    {
        x = 0.0f;
    }
    uint32_t const bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float orderedUintToFloat(uint32_t k)
{
    uint32_t const bits = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(bits);
}

struct RowMode
{
    tkf::RowParams rp;
    bool doSample;
    bool eligible;
    int extractK;
};

__device__ __forceinline__ RowMode loadRowMode(tk::FusedSamplingParams const& params, int row)
{
    RowMode m;
    m.rp = tkf::loadRowParams(params, row);
    m.doSample = !m.rp.greedy && !(m.rp.needTopK && m.rp.topK == 1);
    m.eligible = !m.rp.needMinP && (!m.doSample || (m.rp.needTopK && m.rp.topK <= kFastSampleMaxTopK));
    m.extractK = !m.doSample ? 1 : min(static_cast<int>(m.rp.topK) + kTieSlack, kFastSampleTopPerSplit);
    return m;
}

struct GreedyTop2
{
    uint32_t key1;
    int32_t id1;
    uint32_t key2;
};

__device__ __forceinline__ GreedyTop2 mergeGreedyTop2(GreedyTop2 a, GreedyTop2 b)
{
    if (a.key1 > b.key1)
    {
        return GreedyTop2{a.key1, a.id1, max(a.key2, b.key1)};
    }
    if (b.key1 > a.key1)
    {
        return GreedyTop2{b.key1, b.id1, max(b.key2, a.key1)};
    }
    if (a.key1 == 0u)
    {
        return GreedyTop2{0u, INT32_MAX, 0u};
    }
    return GreedyTop2{a.key1, min(a.id1, b.id1), a.key1};
}

struct SplitTop32Shared
{
    uint32_t sThreadMax[kSplitBlock];
    uint32_t sStrictKey[kSplitBlock];
    int32_t sStrictId[kSplitBlock];
    int32_t sEqId[kSplitBlock];
    uint32_t warpCandKey[kSplitWarps][kFastSampleTopPerSplit + 1];
    int32_t warpCandId[kSplitWarps][kFastSampleTopPerSplit + 1];
    uint32_t warpKey[kSplitWarps];
    int32_t warpId[kSplitWarps];
    uint32_t warpKey2[kSplitWarps];
    uint32_t floorKey;
    int strictCount;
    int eqCount;
};

template <typename T>
__global__ void __launch_bounds__(kSplitBlock)
    splitTop32Kernel(tk::FusedSamplingParams params, FastSplitTopKWorkspace ws)
{
    __shared__ SplitTop32Shared shared;

    int const row = static_cast<int>(blockIdx.x);
    int const split = static_cast<int>(blockIdx.y);
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const statusIdx = row * kFastSampleSplits + split;

    RowMode const mode = loadRowMode(params, row);
    int const vocabSize = params.vocabSize;
    int const chunkPerSplit = ((vocabSize + kFastSampleSplits - 1) / kFastSampleSplits + 7) & ~7;
    int const begin = min(vocabSize, split * chunkPerSplit);
    int const end = (split == kFastSampleSplits - 1) ? vocabSize : min(vocabSize, (split + 1) * chunkPerSplit);
    int const sliceLen = end - begin;

    uint32_t regKey[kMaxElemsPerThread];
#pragma unroll
    for (int s = 0; s < kMaxElemsPerThread; ++s)
    {
        regKey[s] = 0u;
    }

    pdlWait();
    pdlTrigger();

    if (!mode.eligible || sliceLen < kFastSampleTopPerSplit || sliceLen > kSplitBlock * 32)
    {
        if (tid == 0)
        {
            ws.splitOk[statusIdx] = 0;
        }
        return;
    }

    T const* rowLogits = static_cast<T const*>(params.logits) + static_cast<size_t>(row) * vocabSize;
    T const* slicePtr = rowLogits + begin;
    constexpr int kVecWidth = tkf::kVecBytes / sizeof(T);
    constexpr int kMaxVecIters = 32 / kVecWidth;
    bool const aligned = (reinterpret_cast<uintptr_t>(slicePtr) % tkf::kVecBytes) == 0;
    int const vecCount = sliceLen / kVecWidth;
    bool hasNan = false;

    if (!mode.doSample)
    {
        GreedyTop2 local{0u, INT32_MAX, 0u};
        auto accum = [&](int localIdx, float v)
        {
            if (isnan(v))
            {
                hasNan = true;
                return;
            }
            uint32_t const k = floatToOrderedUint(v);
            int32_t const id = begin + localIdx;
            if (k > local.key1)
            {
                local.key2 = local.key1;
                local.key1 = k;
                local.id1 = id;
            }
            else if (k == local.key1)
            {
                local.key2 = k;
                local.id1 = min(local.id1, id);
            }
            else if (k > local.key2)
            {
                local.key2 = k;
            }
        };

        if (aligned)
        {
            int4 const* vecPtr = reinterpret_cast<int4 const*>(slicePtr);
#pragma unroll
            for (int c = 0; c < kMaxVecIters; ++c)
            {
                int const v = tid + c * kSplitBlock;
                if (v < vecCount)
                {
                    int4 const packed = vecPtr[v];
                    T const* elems = reinterpret_cast<T const*>(&packed);
#pragma unroll
                    for (int j = 0; j < kVecWidth; ++j)
                    {
                        accum(v * kVecWidth + j, tkf::toFloat(elems[j]));
                    }
                }
            }
            int const tailIdx = vecCount * kVecWidth + tid;
            if (tailIdx < sliceLen)
            {
                accum(tailIdx, tkf::toFloat(slicePtr[tailIdx]));
            }
        }
        else
        {
#pragma unroll
            for (int c = 0; c < 32; ++c)
            {
                int const i = tid + c * kSplitBlock;
                if (i < sliceLen)
                {
                    accum(i, tkf::toFloat(slicePtr[i]));
                }
            }
        }

        if (__syncthreads_or(hasNan))
        {
            if (tid == 0)
            {
                ws.splitOk[statusIdx] = 0;
            }
            return;
        }

#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            GreedyTop2 other{
                __shfl_xor_sync(0xffffffffu, local.key1, mask),
                __shfl_xor_sync(0xffffffffu, local.id1, mask),
                __shfl_xor_sync(0xffffffffu, local.key2, mask),
            };
            local = mergeGreedyTop2(local, other);
        }
        if (lane == 0)
        {
            shared.warpKey[warp] = local.key1;
            shared.warpId[warp] = local.id1;
            shared.warpKey2[warp] = local.key2;
        }
        __syncthreads();

        if (tid < kSplitWarps)
        {
            GreedyTop2 wval{shared.warpKey[tid], shared.warpId[tid], shared.warpKey2[tid]};
#pragma unroll
            for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
            {
                GreedyTop2 other{
                    __shfl_xor_sync(0xffu, wval.key1, mask),
                    __shfl_xor_sync(0xffu, wval.id1, mask),
                    __shfl_xor_sync(0xffu, wval.key2, mask),
                };
                wval = mergeGreedyTop2(wval, other);
            }
            if (tid == 0)
            {
                int const dstIdx = row * kFastSampleCandsPerRow + split;
                ws.candLogits[dstIdx] = orderedUintToFloat(wval.key1);
                ws.candIds[dstIdx] = wval.id1;
                ws.splitDroppedMax[statusIdx] = (wval.key2 != 0u) ? orderedUintToFloat(wval.key2) : -INFINITY;
                ws.splitOk[statusIdx] = 1;
            }
        }
        return;
    }

    // Stochastic fast path (1 < top_k <= 32):
    // 1. Coalesced int4 load + per-thread max in 1 pass (compile-time constant indices -> LOCAL:0).
    uint32_t threadMaxKey = 0u;
    if (aligned)
    {
        int4 const* vecPtr = reinterpret_cast<int4 const*>(slicePtr);
#pragma unroll
        for (int c = 0; c < kMaxVecIters; ++c)
        {
            int const v = tid + c * kSplitBlock;
            if (v < vecCount)
            {
                int4 const packed = vecPtr[v];
                T const* elems = reinterpret_cast<T const*>(&packed);
#pragma unroll
                for (int j = 0; j < kVecWidth; ++j)
                {
                    float const val = tkf::toFloat(elems[j]);
                    if (isnan(val))
                    {
                        hasNan = true;
                    }
                    else
                    {
                        uint32_t const k = floatToOrderedUint(val);
                        regKey[c * kVecWidth + j] = k;
                        threadMaxKey = max(threadMaxKey, k);
                    }
                }
            }
        }
        int const tailIdx = vecCount * kVecWidth + tid;
        if (tailIdx < sliceLen)
        {
            float const val = tkf::toFloat(slicePtr[tailIdx]);
            if (isnan(val))
            {
                hasNan = true;
            }
            else
            {
                uint32_t const k = floatToOrderedUint(val);
                regKey[32] = k;
                threadMaxKey = max(threadMaxKey, k);
            }
        }
    }
    else
    {
#pragma unroll
        for (int c = 0; c < 32; ++c)
        {
            int const i = tid + c * kSplitBlock;
            if (i < sliceLen)
            {
                float const val = tkf::toFloat(slicePtr[i]);
                if (isnan(val))
                {
                    hasNan = true;
                }
                else
                {
                    uint32_t const k = floatToOrderedUint(val);
                    regKey[c] = k;
                    threadMaxKey = max(threadMaxKey, k);
                }
            }
        }
    }

    shared.sThreadMax[tid] = threadMaxKey;
    if (tid == 0)
    {
        shared.strictCount = 0;
        shared.eqCount = 0;
    }
    if (__syncthreads_or(hasNan))
    {
        if (tid == 0)
        {
            ws.splitOk[statusIdx] = 0;
        }
        return;
    }

    auto slotToId = [&](int slot) -> int32_t
    {
        if (aligned)
        {
            if (slot < 32)
            {
                int const localIdx = (tid + (slot / kVecWidth) * kSplitBlock) * kVecWidth + (slot % kVecWidth);
                return begin + localIdx;
            }
            return begin + vecCount * kVecWidth + tid;
        }
        return begin + tid + slot * kSplitBlock;
    };

    int const extractK = mode.extractK;
    // Fixed stride kFastSampleTopPerSplit (32) per split so finalize needs zero integer division!
    int const baseOut = row * kFastSampleCandsPerRow + split * kFastSampleTopPerSplit;

    // 2. Parallel-rank the 256 per-thread maxima (~50 cycles, 0 loops of barriers!).
    int tRank = 0;
#pragma unroll 16
    for (int j = 0; j < kSplitBlock; ++j)
    {
        uint32_t const oj = shared.sThreadMax[j];
        tRank += (oj > threadMaxKey || (oj == threadMaxKey && j < tid)) ? 1 : 0;
    }
    if (tRank == extractK - 1)
    {
        shared.floorKey = threadMaxKey;
    }
    __syncthreads();

    // 3. Single scan over regKey[0..32] to compact candidates > floorKey (~32 items on real rows!).
    uint32_t const floorKey = shared.floorKey;
    uint32_t threadDroppedMax = 0u;
#pragma unroll
    for (int s = 0; s < kMaxElemsPerThread; ++s)
    {
        uint32_t const k = regKey[s];
        if (k > floorKey)
        {
            int const pos = atomicAdd(&shared.strictCount, 1);
            if (pos < kSplitBlock)
            {
                shared.sStrictKey[pos] = k;
                shared.sStrictId[pos] = slotToId(s);
            }
        }
        else if (k == floorKey && k != 0u)
        {
            int const pos = atomicAdd(&shared.eqCount, 1);
            if (pos < kSplitBlock)
            {
                shared.sEqId[pos] = slotToId(s);
            }
        }
        else
        {
            threadDroppedMax = max(threadDroppedMax, k);
        }
    }
    __syncthreads();

    int const strictN = shared.strictCount;
    int const eqN = shared.eqCount;

    // 4. Parallel-rank the <= 256 survivors in 1 parallel step (~35 shared loads, 0 loops!).
    if (strictN <= kSplitBlock)
    {
        if (strictN >= extractK)
        {
            if (tid < strictN)
            {
                uint32_t const myK = shared.sStrictKey[tid];
                int32_t const myId = shared.sStrictId[tid];
                int r = 0;
                for (int j = 0; j < strictN; ++j)
                {
                    uint32_t const ok = shared.sStrictKey[j];
                    int32_t const oid = shared.sStrictId[j];
                    r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
                }
                if (r < extractK)
                {
                    ws.candLogits[baseOut + r] = orderedUintToFloat(myK);
                    ws.candIds[baseOut + r] = myId;
                }
                else if (r == extractK)
                {
                    ws.splitDroppedMax[statusIdx] = orderedUintToFloat(myK);
                }
            }
            if (strictN == extractK && tid == 0)
            {
                ws.splitDroppedMax[statusIdx] = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
            }
            __syncthreads();
            if (tid == 0)
            {
                ws.splitOk[statusIdx] = 1;
            }
            return;
        }

        if (tid < strictN)
        {
            uint32_t const myK = shared.sStrictKey[tid];
            int32_t const myId = shared.sStrictId[tid];
            int r = 0;
            for (int j = 0; j < strictN; ++j)
            {
                uint32_t const ok = shared.sStrictKey[j];
                int32_t const oid = shared.sStrictId[j];
                r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
            }
            ws.candLogits[baseOut + r] = orderedUintToFloat(myK);
            ws.candIds[baseOut + r] = myId;
        }
        int const needEq = extractK - strictN;
        int const cappedEq = min(eqN, kSplitBlock);
        float const floorVal = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
        if (tid < cappedEq)
        {
            int32_t const myId = shared.sEqId[tid];
            int r = 0;
            for (int j = 0; j < cappedEq; ++j)
            {
                int32_t const oid = shared.sEqId[j];
                r += (oid < myId || (oid == myId && j < tid)) ? 1 : 0;
            }
            if (r < needEq)
            {
                ws.candLogits[baseOut + strictN + r] = floorVal;
                ws.candIds[baseOut + strictN + r] = myId;
            }
        }
        if (strictN + eqN > extractK)
        {
            __syncthreads();
            if (tid == 0)
            {
                ws.splitDroppedMax[statusIdx] = floorVal;
                ws.splitOk[statusIdx] = 1;
            }
            return;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            threadDroppedMax = max(threadDroppedMax, __shfl_xor_sync(0xffffffffu, threadDroppedMax, mask));
        }
        if (lane == 0)
        {
            shared.warpKey[warp] = threadDroppedMax;
        }
        __syncthreads();
        if (tid < kSplitWarps)
        {
            uint32_t wk = shared.warpKey[tid];
#pragma unroll
            for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
            {
                wk = max(wk, __shfl_xor_sync(0xffu, wk, mask));
            }
            if (tid == 0)
            {
                ws.splitDroppedMax[statusIdx] = (wk != 0u) ? orderedUintToFloat(wk) : -INFINITY;
                ws.splitOk[statusIdx] = 1;
            }
        }
        return;
    }

    // Adversarial sorted fallback (strictN > 256): per-warp shuffle + 1-warp merge.
    for (int it = 0; it < extractK; ++it)
    {
        uint32_t bestKey = regKey[0];
        int bestSlot = 0;
#pragma unroll
        for (int s = 1; s < kMaxElemsPerThread; ++s)
        {
            uint32_t const k = regKey[s];
            if (k > bestKey)
            {
                bestKey = k;
                bestSlot = s;
            }
        }
        int32_t bestId = (bestKey != 0u) ? slotToId(bestSlot) : INT32_MAX;
        int winLane = lane;
        uint32_t wk = bestKey;
        int32_t wid = bestId;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            uint32_t const ok = __shfl_xor_sync(0xffffffffu, wk, mask);
            int32_t const oid = __shfl_xor_sync(0xffffffffu, wid, mask);
            int const olane = __shfl_xor_sync(0xffffffffu, winLane, mask);
            if (ok > wk || (ok == wk && oid < wid))
            {
                wk = ok;
                wid = oid;
                winLane = olane;
            }
        }
        if (lane == 0)
        {
            shared.warpCandKey[warp][it] = wk;
            shared.warpCandId[warp][it] = wid;
        }
        if (lane == winLane)
        {
#pragma unroll
            for (int s = 0; s < kMaxElemsPerThread; ++s)
            {
                if (s == bestSlot)
                {
                    regKey[s] = 0u;
                }
            }
        }
    }
    uint32_t remKey = regKey[0];
#pragma unroll
    for (int s = 1; s < kMaxElemsPerThread; ++s)
    {
        remKey = max(remKey, regKey[s]);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
    {
        remKey = max(remKey, __shfl_xor_sync(0xffffffffu, remKey, mask));
    }
    if (lane == 0)
    {
        shared.warpCandKey[warp][extractK] = remKey;
        shared.warpCandId[warp][extractK] = INT32_MAX;
        shared.warpKey2[warp] = remKey;
    }
    __syncthreads();
    if (tid < kSplitWarps)
    {
        int ptr = 0;
        uint32_t curKey = shared.warpCandKey[tid][0];
        int32_t curId = shared.warpCandId[tid][0];
        for (int it = 0; it < extractK; ++it)
        {
            uint32_t wk = curKey;
            int32_t wid = curId;
            int winWarp = tid;
#pragma unroll
            for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
            {
                uint32_t const ok = __shfl_xor_sync(0xffu, wk, mask);
                int32_t const oid = __shfl_xor_sync(0xffu, wid, mask);
                int const ow = __shfl_xor_sync(0xffu, winWarp, mask);
                if (ok > wk || (ok == wk && oid < wid))
                {
                    wk = ok;
                    wid = oid;
                    winWarp = ow;
                }
            }
            if (tid == 0)
            {
                ws.candLogits[baseOut + it] = orderedUintToFloat(wk);
                ws.candIds[baseOut + it] = wid;
            }
            if (tid == winWarp)
            {
                ++ptr;
                curKey = shared.warpCandKey[tid][ptr];
                curId = shared.warpCandId[tid][ptr];
            }
        }
        uint32_t dropKey = max(curKey, shared.warpKey2[tid]);
#pragma unroll
        for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
        {
            dropKey = max(dropKey, __shfl_xor_sync(0xffu, dropKey, mask));
        }
        if (tid == 0)
        {
            ws.splitDroppedMax[statusIdx] = (dropKey != 0u) ? orderedUintToFloat(dropKey) : -INFINITY;
            ws.splitOk[statusIdx] = 1;
        }
    }
}

struct FastFinalizeShared
{
    uint32_t sThreadMax[kFinalizeFastThreads];
    uint32_t sStrictKey[kFinalizeFastThreads];
    int32_t sStrictId[kFinalizeFastThreads];
    int32_t sEqId[kFinalizeFastThreads];
    uint32_t warpKey[kFinalizeFastWarps];
    float topVal[kFastSampleTopPerSplit];
    int32_t topId[kFastSampleTopPerSplit];
    float splitDroppedMax;
    float candRemMax;
    uint32_t floorKey;
    int strictCount;
    int eqCount;
    bool allOk;
    bool fastValid;
};

template <typename T>
__global__ void __launch_bounds__(kFinalizeBlock, 1)
    finalizeTop32SampleKernel(tk::FusedSamplingParams params, FastSplitTopKWorkspace ws)
{
    __shared__ union SharedStorage
    {
        tkf::FusedSamplingShared<kFinalizeBlock> stock;
        FastFinalizeShared fast;
    } uShared;

    int const row = static_cast<int>(blockIdx.x);
    int const tid = static_cast<int>(threadIdx.x);

    RowMode const mode = loadRowMode(params, row);
    float uSample = 0.0f;
    if (mode.eligible && mode.doSample && tid == 0)
    {
        curandStatePhilox4_32_10_t rng;
        tkf::initRowRng(params, row, &rng);
        uSample = curand_uniform(&rng);
    }

    pdlWait();

    if (!mode.eligible)
    {
        tkf::fusedSamplingBody<T, kFinalizeBlock, true, false>(params, uShared.stock);
        return;
    }

    if (tid < kFastSampleSplits)
    {
        int const statusIdx = row * kFastSampleSplits + tid;
        bool const ok = (ws.splitOk[statusIdx] == 1);
        uint32_t const mask = __ballot_sync(0xffffffffu, ok);
        float d = ok ? ws.splitDroppedMax[statusIdx] : FLT_MAX;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            d = fmaxf(d, __shfl_down_sync(0xffffffffu, d, offset));
        }
        if (tid == 0)
        {
            uShared.fast.allOk = (mask == 0xffffffffu);
            uShared.fast.splitDroppedMax = d;
        }
    }
    __syncthreads();

    if (!uShared.fast.allOk)
    {
        tkf::fusedSamplingBody<T, kFinalizeBlock, true, false>(params, uShared.stock);
        return;
    }

    float const* candRow = ws.candLogits + static_cast<size_t>(row) * kFastSampleCandsPerRow;
    int32_t const* idRow = ws.candIds + static_cast<size_t>(row) * kFastSampleCandsPerRow;
    tkf::RowParams const& rp = mode.rp;

    if (!mode.doSample)
    {
        if (tid < kFastSampleSplits)
        {
            float const v1 = candRow[tid];
            int32_t const id1 = idRow[tid];
            float const v2 = ws.splitDroppedMax[row * kFastSampleSplits + tid];
            GreedyTop2 g{
                floatToOrderedUint(v1),
                id1,
                (v2 == -INFINITY) ? 0u : floatToOrderedUint(v2),
            };
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                GreedyTop2 other{
                    __shfl_xor_sync(0xffffffffu, g.key1, mask),
                    __shfl_xor_sync(0xffffffffu, g.id1, mask),
                    __shfl_xor_sync(0xffffffffu, g.key2, mask),
                };
                g = mergeGreedyTop2(g, other);
            }
            if (tid == 0)
            {
                float const globalMax1 = orderedUintToFloat(g.key1);
                float const globalMax2 = (g.key2 != 0u) ? orderedUintToFloat(g.key2) : -INFINITY;
                float const maxScaled = __fmul_rn(globalMax1, rp.tempInv);
                float const runnerUpW = __expf(__fmul_rn(globalMax2, rp.tempInv) - maxScaled);
                bool const safe
                    = isfinite(maxScaled) && ((rp.needTopK && rp.topK == 1) ? (runnerUpW < 1.0f) : (runnerUpW == 0.0f));
                uShared.fast.fastValid = safe;
                if (safe)
                {
                    params.outputTokens[row] = g.id1;
                }
            }
        }
        __syncthreads();
        if (!uShared.fast.fastValid)
        {
            tkf::fusedSamplingBody<T, kFinalizeBlock, true, false>(params, uShared.stock);
        }
        return;
    }

    // Stochastic fast path: 256 threads load 4 fixed-stride candidates each (zero integer division),
    // find floorKey, compact <= 124 survivors, and parallel-rank in 1 step!
    int const extractK = mode.extractK;
    if (tid < kFinalizeFastThreads)
    {
        auto loadCand = [&](int idx, uint32_t& outK, int32_t& outId)
        {
            int const r = idx & (kFastSampleTopPerSplit - 1);
            if (r < extractK)
            {
                outK = floatToOrderedUint(candRow[idx]);
                outId = idRow[idx];
            }
            else
            {
                outK = 0u;
                outId = INT32_MAX;
            }
        };
        uint32_t k0, k1, k2, k3;
        int32_t id0, id1, id2, id3;
        loadCand(tid, k0, id0);
        loadCand(tid + 256, k1, id1);
        loadCand(tid + 512, k2, id2);
        loadCand(tid + 768, k3, id3);

        uint32_t const threadMax = max(max(k0, k1), max(k2, k3));
        uShared.fast.sThreadMax[tid] = threadMax;
        if (tid == 0)
        {
            uShared.fast.strictCount = 0;
            uShared.fast.eqCount = 0;
        }
        syncFast256();

        int tRank = 0;
#pragma unroll 16
        for (int j = 0; j < kFinalizeFastThreads; ++j)
        {
            uint32_t const oj = uShared.fast.sThreadMax[j];
            tRank += (oj > threadMax || (oj == threadMax && j < tid)) ? 1 : 0;
        }
        if (tRank == extractK - 1)
        {
            uShared.fast.floorKey = threadMax;
        }
        syncFast256();

        uint32_t const floorKey = uShared.fast.floorKey;
        uint32_t threadDroppedMax = 0u;
        auto pushCand = [&](uint32_t k, int32_t id)
        {
            if (k > floorKey)
            {
                int const pos = atomicAdd(&uShared.fast.strictCount, 1);
                uShared.fast.sStrictKey[pos] = k;
                uShared.fast.sStrictId[pos] = id;
            }
            else if (k == floorKey && k != 0u)
            {
                int const pos = atomicAdd(&uShared.fast.eqCount, 1);
                if (pos < kFinalizeFastThreads)
                {
                    uShared.fast.sEqId[pos] = id;
                }
            }
            else
            {
                threadDroppedMax = max(threadDroppedMax, k);
            }
        };
        pushCand(k0, id0);
        pushCand(k1, id1);
        pushCand(k2, id2);
        pushCand(k3, id3);
        syncFast256();

        int const strictN = uShared.fast.strictCount; // Mathematically <= 124!
        int const eqN = uShared.fast.eqCount;

        if (strictN >= extractK)
        {
            if (tid < strictN)
            {
                uint32_t const myK = uShared.fast.sStrictKey[tid];
                int32_t const myId = uShared.fast.sStrictId[tid];
                int r = 0;
                for (int j = 0; j < strictN; ++j)
                {
                    uint32_t const ok = uShared.fast.sStrictKey[j];
                    int32_t const oid = uShared.fast.sStrictId[j];
                    r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
                }
                if (r < extractK)
                {
                    uShared.fast.topVal[r] = orderedUintToFloat(myK);
                    uShared.fast.topId[r] = myId;
                }
                else if (r == extractK)
                {
                    uShared.fast.candRemMax = orderedUintToFloat(myK);
                }
            }
            if (strictN == extractK && tid == 0)
            {
                uShared.fast.candRemMax = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
            }
            syncFast256();
        }
        else
        {
            if (tid < strictN)
            {
                uint32_t const myK = uShared.fast.sStrictKey[tid];
                int32_t const myId = uShared.fast.sStrictId[tid];
                int r = 0;
                for (int j = 0; j < strictN; ++j)
                {
                    uint32_t const ok = uShared.fast.sStrictKey[j];
                    int32_t const oid = uShared.fast.sStrictId[j];
                    r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
                }
                uShared.fast.topVal[r] = orderedUintToFloat(myK);
                uShared.fast.topId[r] = myId;
            }
            int const needEq = extractK - strictN;
            int const cappedEq = min(eqN, kFinalizeFastThreads);
            float const floorVal = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
            if (tid < cappedEq)
            {
                int32_t const myId = uShared.fast.sEqId[tid];
                int r = 0;
                for (int j = 0; j < cappedEq; ++j)
                {
                    int32_t const oid = uShared.fast.sEqId[j];
                    r += (oid < myId || (oid == myId && j < tid)) ? 1 : 0;
                }
                if (r < needEq)
                {
                    uShared.fast.topVal[strictN + r] = floorVal;
                    uShared.fast.topId[strictN + r] = myId;
                }
            }
            if (strictN + eqN > extractK)
            {
                if (tid == 0)
                {
                    uShared.fast.candRemMax = floorVal;
                }
                syncFast256();
            }
            else
            {
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                {
                    threadDroppedMax = max(threadDroppedMax, __shfl_xor_sync(0xffffffffu, threadDroppedMax, mask));
                }
                if ((tid & 31) == 0)
                {
                    uShared.fast.warpKey[tid >> 5] = threadDroppedMax;
                }
                syncFast256();
                if (tid < kFinalizeFastWarps)
                {
                    uint32_t wk = uShared.fast.warpKey[tid];
#pragma unroll
                    for (int mask = kFinalizeFastWarps / 2; mask > 0; mask >>= 1)
                    {
                        wk = max(wk, __shfl_xor_sync(0xffu, wk, mask));
                    }
                    if (tid == 0)
                    {
                        uShared.fast.candRemMax = (wk != 0u) ? orderedUintToFloat(wk) : -INFINITY;
                    }
                }
                syncFast256();
            }
        }

        if (tid == 0)
        {
            float const globalRunnerUp = fmaxf(uShared.fast.splitDroppedMax, uShared.fast.candRemMax);
            float const maxScaled = __fmul_rn(uShared.fast.topVal[0], rp.tempInv);
            float const wTopK = __expf(__fmul_rn(uShared.fast.topVal[rp.topK - 1], rp.tempInv) - maxScaled);
            float const wRunnerUp = __expf(__fmul_rn(globalRunnerUp, rp.tempInv) - maxScaled);
            uShared.fast.fastValid = isfinite(maxScaled) && (wRunnerUp < wTopK);
        }
    }
    __syncthreads();

    if (!uShared.fast.fastValid)
    {
        tkf::fusedSamplingBody<T, kFinalizeBlock, true, false>(params, uShared.stock);
        return;
    }

    if (tid < 32)
    {
        int const j = tid;
        bool const inM = (j < extractK);
        float const scaled = inM ? __fmul_rn(uShared.fast.topVal[j], rp.tempInv) : -INFINITY;
        float const maxScaled = __shfl_sync(0xffffffffu, scaled, 0);
        float const w = inM ? __expf(scaled - maxScaled) : 0.0f;
        float const wTopK = __shfl_sync(0xffffffffu, w, rp.topK - 1);
        bool const keepTopK = inM && (w >= wTopK);
        float const wK = keepTopK ? w : 0.0f;

        float cumK = wK;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1)
        {
            float const prev = __shfl_up_sync(0xffffffffu, cumK, offset);
            if (j >= offset)
            {
                cumK += prev;
            }
        }
        float const survivingMass = __shfl_sync(0xffffffffu, cumK, 31);

        bool keep = keepTopK;
        float keptCum = cumK;
        float keptMass = survivingMass;
        if (rp.needTopP)
        {
            float const targetMass = rp.topP * survivingMass;
            uint32_t const exceedMask = __ballot_sync(0xffffffffu, keepTopK && (cumK > targetMass));
            if (exceedMask != 0u)
            {
                int const m = __ffs(exceedMask) - 1;
                float const floorW = __shfl_sync(0xffffffffu, wK, m);
                keep = keepTopK && (wK >= floorW);
                float c = keep ? wK : 0.0f;
#pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1)
                {
                    float const prev = __shfl_up_sync(0xffffffffu, c, offset);
                    if (j >= offset)
                    {
                        c += prev;
                    }
                }
                keptCum = c;
                keptMass = __shfl_sync(0xffffffffu, c, 31);
            }
        }

        float const uTarget = __shfl_sync(0xffffffffu, uSample, 0) * keptMass;
        uint32_t const pickMask = __ballot_sync(0xffffffffu, keep && (keptCum > uTarget));
        int const picked = (pickMask != 0u) ? (__ffs(pickMask) - 1) : 0;
        if (j == 0)
        {
            params.outputTokens[row] = uShared.fast.topId[picked];
        }
    }
}

struct SplitTop32ShardedShared
{
    uint32_t sThreadMax[kSplitBlock];
    uint32_t sStrictKey[kSplitBlock];
    int32_t sStrictId[kSplitBlock];
    int32_t sEqId[kSplitBlock];
    uint32_t warpCandKey[kSplitWarps][kFastSampleTopPerSplit + 1];
    int32_t warpCandId[kSplitWarps][kFastSampleTopPerSplit + 1];
    uint32_t warpKey[kSplitWarps];
    int32_t warpId[kSplitWarps];
    uint32_t warpKey2[kSplitWarps];
    uint32_t outWords[kShardedFastWordsPerSplit];
    uint32_t counter;
    uint32_t floorKey;
    int strictCount;
    int eqCount;
};

__global__ void __launch_bounds__(kSplitBlock)
    splitTop32ShardedKernel(tk::FusedSamplingParams params, ShardedFastSampleParams sfs)
{
    __shared__ SplitTop32ShardedShared shared;

    int const row = static_cast<int>(blockIdx.x);
    int const localSplit = static_cast<int>(blockIdx.y);
    int const globalSplit = sfs.rank * kShardedSplitsPerRank + localSplit;
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;

    RowMode const mode = loadRowMode(params, row);
    int const shardCols = sfs.shardCols;
    int const vocabOffset = sfs.rank * shardCols;
    int const chunkPerSplit = shardCols / kShardedSplitsPerRank;
    int const begin = localSplit * chunkPerSplit;
    int const sliceLen = chunkPerSplit;

    uint32_t regKey[kMaxElemsPerThread];
#pragma unroll
    for (int s = 0; s < kMaxElemsPerThread; ++s)
    {
        regKey[s] = 0u;
    }

    pdlWait();
    if (tid == 0)
    {
        shared.counter = ldAcquireGpuU32(sfs.state);
    }
    __syncthreads();
    pdlTrigger();

    uint32_t const counter = shared.counter;
    int const slot = static_cast<int>(counter & 1u);
    uint32_t const tag32 = (counter % kShardedTagMod) + 1u;
    uint64_t const tagHi = static_cast<uint64_t>(tag32) << 32;

    auto publishFail = [&]()
    {
        if (tid == 0)
        {
#pragma unroll
            for (int q = 0; q < kShardedTpSize; ++q)
            {
                uint64_t* dst = shardedFastSlotPtr(sfs.peerIpc[q], sfs.maxRows, slot, row, globalSplit);
                stVolatileU64(dst, tagHi);
            }
        }
    };

    auto publishWords = [&](int nWords)
    {
        if (tid < nWords)
        {
            uint64_t const pkt = tagHi | shared.outWords[tid];
#pragma unroll
            for (int q = 0; q < kShardedTpSize; ++q)
            {
                uint64_t* dst = shardedFastSlotPtr(sfs.peerIpc[q], sfs.maxRows, slot, row, globalSplit);
                stVolatileU64(dst + tid, pkt);
            }
        }
    };

    if (!mode.eligible || sliceLen < kFastSampleTopPerSplit || sliceLen > kSplitBlock * 32)
    {
        publishFail();
        return;
    }

    using T = __nv_bfloat16;
    T const* rowLogits = static_cast<T const*>(params.logits) + static_cast<size_t>(row) * shardCols;
    T const* slicePtr = rowLogits + begin;
    constexpr int kVecWidth = tkf::kVecBytes / sizeof(T);
    constexpr int kMaxVecIters = 32 / kVecWidth;
    bool const aligned = (reinterpret_cast<uintptr_t>(slicePtr) % tkf::kVecBytes) == 0;
    int const vecCount = sliceLen / kVecWidth;
    bool hasNan = false;
    int const globalBegin = vocabOffset + begin;

    if (!mode.doSample)
    {
        GreedyTop2 local{0u, INT32_MAX, 0u};
        auto accum = [&](int localIdx, float v)
        {
            if (isnan(v))
            {
                hasNan = true;
                return;
            }
            uint32_t const k = floatToOrderedUint(v);
            int32_t const id = globalBegin + localIdx;
            if (k > local.key1)
            {
                local.key2 = local.key1;
                local.key1 = k;
                local.id1 = id;
            }
            else if (k == local.key1)
            {
                local.key2 = k;
                local.id1 = min(local.id1, id);
            }
            else if (k > local.key2)
            {
                local.key2 = k;
            }
        };

        if (aligned)
        {
            int4 const* vecPtr = reinterpret_cast<int4 const*>(slicePtr);
#pragma unroll
            for (int c = 0; c < kMaxVecIters; ++c)
            {
                int const v = tid + c * kSplitBlock;
                if (v < vecCount)
                {
                    int4 const packed = vecPtr[v];
                    T const* elems = reinterpret_cast<T const*>(&packed);
#pragma unroll
                    for (int j = 0; j < kVecWidth; ++j)
                    {
                        accum(v * kVecWidth + j, tkf::toFloat(elems[j]));
                    }
                }
            }
            int const tailIdx = vecCount * kVecWidth + tid;
            if (tailIdx < sliceLen)
            {
                accum(tailIdx, tkf::toFloat(slicePtr[tailIdx]));
            }
        }
        else
        {
#pragma unroll
            for (int c = 0; c < 32; ++c)
            {
                int const i = tid + c * kSplitBlock;
                if (i < sliceLen)
                {
                    accum(i, tkf::toFloat(slicePtr[i]));
                }
            }
        }

        if (__syncthreads_or(hasNan))
        {
            publishFail();
            return;
        }

#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            GreedyTop2 other{
                __shfl_xor_sync(0xffffffffu, local.key1, mask),
                __shfl_xor_sync(0xffffffffu, local.id1, mask),
                __shfl_xor_sync(0xffffffffu, local.key2, mask),
            };
            local = mergeGreedyTop2(local, other);
        }
        if (lane == 0)
        {
            shared.warpKey[warp] = local.key1;
            shared.warpId[warp] = local.id1;
            shared.warpKey2[warp] = local.key2;
        }
        __syncthreads();

        if (tid < kSplitWarps)
        {
            GreedyTop2 wval{shared.warpKey[tid], shared.warpId[tid], shared.warpKey2[tid]};
#pragma unroll
            for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
            {
                GreedyTop2 other{
                    __shfl_xor_sync(0xffu, wval.key1, mask),
                    __shfl_xor_sync(0xffu, wval.id1, mask),
                    __shfl_xor_sync(0xffu, wval.key2, mask),
                };
                wval = mergeGreedyTop2(wval, other);
            }
            if (tid == 0)
            {
                float const dropped = (wval.key2 != 0u) ? orderedUintToFloat(wval.key2) : -INFINITY;
                shared.outWords[0] = 1u;
                shared.outWords[1] = __float_as_uint(dropped);
                shared.outWords[2] = __float_as_uint(orderedUintToFloat(wval.key1));
                shared.outWords[3] = static_cast<uint32_t>(wval.id1);
            }
        }
        __syncthreads();
        publishWords(4);
        return;
    }

    uint32_t threadMaxKey = 0u;
    if (aligned)
    {
        int4 const* vecPtr = reinterpret_cast<int4 const*>(slicePtr);
#pragma unroll
        for (int c = 0; c < kMaxVecIters; ++c)
        {
            int const v = tid + c * kSplitBlock;
            if (v < vecCount)
            {
                int4 const packed = vecPtr[v];
                T const* elems = reinterpret_cast<T const*>(&packed);
#pragma unroll
                for (int j = 0; j < kVecWidth; ++j)
                {
                    float const val = tkf::toFloat(elems[j]);
                    if (isnan(val))
                    {
                        hasNan = true;
                    }
                    else
                    {
                        uint32_t const k = floatToOrderedUint(val);
                        regKey[c * kVecWidth + j] = k;
                        threadMaxKey = max(threadMaxKey, k);
                    }
                }
            }
        }
        int const tailIdx = vecCount * kVecWidth + tid;
        if (tailIdx < sliceLen)
        {
            float const val = tkf::toFloat(slicePtr[tailIdx]);
            if (isnan(val))
            {
                hasNan = true;
            }
            else
            {
                uint32_t const k = floatToOrderedUint(val);
                regKey[32] = k;
                threadMaxKey = max(threadMaxKey, k);
            }
        }
    }
    else
    {
#pragma unroll
        for (int c = 0; c < 32; ++c)
        {
            int const i = tid + c * kSplitBlock;
            if (i < sliceLen)
            {
                float const val = tkf::toFloat(slicePtr[i]);
                if (isnan(val))
                {
                    hasNan = true;
                }
                else
                {
                    uint32_t const k = floatToOrderedUint(val);
                    regKey[c] = k;
                    threadMaxKey = max(threadMaxKey, k);
                }
            }
        }
    }

    int const extractK = mode.extractK;
    shared.sThreadMax[tid] = threadMaxKey;
    if (tid == 0)
    {
        shared.strictCount = 0;
        shared.eqCount = 0;
    }
    if (tid < extractK)
    {
        shared.outWords[2 + 2 * tid] = __float_as_uint(-INFINITY);
        shared.outWords[2 + 2 * tid + 1] = static_cast<uint32_t>(INT32_MAX);
    }
    if (__syncthreads_or(hasNan))
    {
        publishFail();
        return;
    }

    auto slotToId = [&](int slotIdx) -> int32_t
    {
        if (aligned)
        {
            if (slotIdx < 32)
            {
                int const localIdx = (tid + (slotIdx / kVecWidth) * kSplitBlock) * kVecWidth + (slotIdx % kVecWidth);
                return globalBegin + localIdx;
            }
            return globalBegin + vecCount * kVecWidth + tid;
        }
        return globalBegin + tid + slotIdx * kSplitBlock;
    };

    int tRank = 0;
#pragma unroll 16
    for (int j = 0; j < kSplitBlock; ++j)
    {
        uint32_t const oj = shared.sThreadMax[j];
        tRank += (oj > threadMaxKey || (oj == threadMaxKey && j < tid)) ? 1 : 0;
    }
    if (tRank == extractK - 1)
    {
        shared.floorKey = threadMaxKey;
    }
    __syncthreads();

    uint32_t const floorKey = shared.floorKey;
    uint32_t threadDroppedMax = 0u;
#pragma unroll
    for (int s = 0; s < kMaxElemsPerThread; ++s)
    {
        uint32_t const k = regKey[s];
        if (k > floorKey)
        {
            int const pos = atomicAdd(&shared.strictCount, 1);
            if (pos < kSplitBlock)
            {
                shared.sStrictKey[pos] = k;
                shared.sStrictId[pos] = slotToId(s);
            }
        }
        else if (k == floorKey && k != 0u)
        {
            int const pos = atomicAdd(&shared.eqCount, 1);
            if (pos < kSplitBlock)
            {
                shared.sEqId[pos] = slotToId(s);
            }
        }
        else
        {
            threadDroppedMax = max(threadDroppedMax, k);
        }
    }
    __syncthreads();

    int const strictN = shared.strictCount;
    int const eqN = shared.eqCount;
    int const nWords = 2 + 2 * extractK;

    if (strictN <= kSplitBlock)
    {
        if (strictN >= extractK)
        {
            if (tid < strictN)
            {
                uint32_t const myK = shared.sStrictKey[tid];
                int32_t const myId = shared.sStrictId[tid];
                int r = 0;
                for (int j = 0; j < strictN; ++j)
                {
                    uint32_t const ok = shared.sStrictKey[j];
                    int32_t const oid = shared.sStrictId[j];
                    r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
                }
                if (r < extractK)
                {
                    shared.outWords[2 + 2 * r] = __float_as_uint(orderedUintToFloat(myK));
                    shared.outWords[2 + 2 * r + 1] = static_cast<uint32_t>(myId);
                }
                else if (r == extractK)
                {
                    shared.outWords[1] = __float_as_uint(orderedUintToFloat(myK));
                }
            }
            if (strictN == extractK && tid == 0)
            {
                float const dropped = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
                shared.outWords[1] = __float_as_uint(dropped);
            }
            if (tid == 0)
            {
                shared.outWords[0] = 1u;
            }
            __syncthreads();
            publishWords(nWords);
            return;
        }

        if (tid < strictN)
        {
            uint32_t const myK = shared.sStrictKey[tid];
            int32_t const myId = shared.sStrictId[tid];
            int r = 0;
            for (int j = 0; j < strictN; ++j)
            {
                uint32_t const ok = shared.sStrictKey[j];
                int32_t const oid = shared.sStrictId[j];
                r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
            }
            shared.outWords[2 + 2 * r] = __float_as_uint(orderedUintToFloat(myK));
            shared.outWords[2 + 2 * r + 1] = static_cast<uint32_t>(myId);
        }
        int const needEq = extractK - strictN;
        int const cappedEq = min(eqN, kSplitBlock);
        float const floorVal = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
        if (tid < cappedEq)
        {
            int32_t const myId = shared.sEqId[tid];
            int r = 0;
            for (int j = 0; j < cappedEq; ++j)
            {
                int32_t const oid = shared.sEqId[j];
                r += (oid < myId || (oid == myId && j < tid)) ? 1 : 0;
            }
            if (r < needEq)
            {
                int const dstR = strictN + r;
                shared.outWords[2 + 2 * dstR] = __float_as_uint(floorVal);
                shared.outWords[2 + 2 * dstR + 1] = static_cast<uint32_t>(myId);
            }
        }
        if (strictN + eqN > extractK)
        {
            if (tid == 0)
            {
                shared.outWords[0] = 1u;
                shared.outWords[1] = __float_as_uint(floorVal);
            }
            __syncthreads();
            publishWords(nWords);
            return;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            threadDroppedMax = max(threadDroppedMax, __shfl_xor_sync(0xffffffffu, threadDroppedMax, mask));
        }
        if (lane == 0)
        {
            shared.warpKey[warp] = threadDroppedMax;
        }
        __syncthreads();
        if (tid < kSplitWarps)
        {
            uint32_t wk = shared.warpKey[tid];
#pragma unroll
            for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
            {
                wk = max(wk, __shfl_xor_sync(0xffu, wk, mask));
            }
            if (tid == 0)
            {
                float const dropped = (wk != 0u) ? orderedUintToFloat(wk) : -INFINITY;
                shared.outWords[0] = 1u;
                shared.outWords[1] = __float_as_uint(dropped);
            }
        }
        __syncthreads();
        publishWords(nWords);
        return;
    }

    for (int it = 0; it < extractK; ++it)
    {
        uint32_t bestKey = regKey[0];
        int bestSlot = 0;
#pragma unroll
        for (int s = 1; s < kMaxElemsPerThread; ++s)
        {
            uint32_t const k = regKey[s];
            if (k > bestKey)
            {
                bestKey = k;
                bestSlot = s;
            }
        }
        int32_t bestId = (bestKey != 0u) ? slotToId(bestSlot) : INT32_MAX;
        int winLane = lane;
        uint32_t wk = bestKey;
        int32_t wid = bestId;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
        {
            uint32_t const ok = __shfl_xor_sync(0xffffffffu, wk, mask);
            int32_t const oid = __shfl_xor_sync(0xffffffffu, wid, mask);
            int const olane = __shfl_xor_sync(0xffffffffu, winLane, mask);
            if (ok > wk || (ok == wk && oid < wid))
            {
                wk = ok;
                wid = oid;
                winLane = olane;
            }
        }
        if (lane == 0)
        {
            shared.warpCandKey[warp][it] = wk;
            shared.warpCandId[warp][it] = wid;
        }
        if (lane == winLane)
        {
#pragma unroll
            for (int s = 0; s < kMaxElemsPerThread; ++s)
            {
                if (s == bestSlot)
                {
                    regKey[s] = 0u;
                }
            }
        }
    }
    uint32_t remKey = regKey[0];
#pragma unroll
    for (int s = 1; s < kMaxElemsPerThread; ++s)
    {
        remKey = max(remKey, regKey[s]);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
    {
        remKey = max(remKey, __shfl_xor_sync(0xffffffffu, remKey, mask));
    }
    if (lane == 0)
    {
        shared.warpCandKey[warp][extractK] = remKey;
        shared.warpCandId[warp][extractK] = INT32_MAX;
        shared.warpKey2[warp] = remKey;
    }
    __syncthreads();
    if (tid < kSplitWarps)
    {
        int ptr = 0;
        uint32_t curKey = shared.warpCandKey[tid][0];
        int32_t curId = shared.warpCandId[tid][0];
        for (int it = 0; it < extractK; ++it)
        {
            uint32_t wk = curKey;
            int32_t wid = curId;
            int winWarp = tid;
#pragma unroll
            for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
            {
                uint32_t const ok = __shfl_xor_sync(0xffu, wk, mask);
                int32_t const oid = __shfl_xor_sync(0xffu, wid, mask);
                int const ow = __shfl_xor_sync(0xffu, winWarp, mask);
                if (ok > wk || (ok == wk && oid < wid))
                {
                    wk = ok;
                    wid = oid;
                    winWarp = ow;
                }
            }
            if (tid == 0)
            {
                shared.outWords[2 + 2 * it] = __float_as_uint(orderedUintToFloat(wk));
                shared.outWords[2 + 2 * it + 1] = static_cast<uint32_t>(wid);
            }
            if (tid == winWarp)
            {
                ++ptr;
                curKey = shared.warpCandKey[tid][ptr];
                curId = shared.warpCandId[tid][ptr];
            }
        }
        uint32_t dropKey = max(curKey, shared.warpKey2[tid]);
#pragma unroll
        for (int mask = kSplitWarps / 2; mask > 0; mask >>= 1)
        {
            dropKey = max(dropKey, __shfl_xor_sync(0xffu, dropKey, mask));
        }
        if (tid == 0)
        {
            float const dropped = (dropKey != 0u) ? orderedUintToFloat(dropKey) : -INFINITY;
            shared.outWords[0] = 1u;
            shared.outWords[1] = __float_as_uint(dropped);
        }
    }
    __syncthreads();
    publishWords(nWords);
}

__device__ void fallbackGatherAndSampleShardedRow(tk::FusedSamplingParams const& params,
    ShardedFastSampleParams const& sfs, int row, int tid, int slot, uint32_t tag32,
    tkf::FusedSamplingShared<kFinalizeBlock>& stockShared)
{
    int const shardCols = sfs.shardCols;
    int const pairs = shardCols >> 1;
    uint64_t const tagHi = static_cast<uint64_t>(tag32) << 32;
    auto const* myRow = static_cast<__nv_bfloat16 const*>(params.logits) + static_cast<size_t>(row) * shardCols;
    auto const* myPairs = reinterpret_cast<uint32_t const*>(myRow);
    float* fullRow = sfs.fallbackRows + static_cast<size_t>(row) * (kShardedTpSize * shardCols);
    float* ownDst = fullRow + static_cast<size_t>(sfs.rank) * shardCols;

    for (int k = tid; k < pairs; k += kFinalizeBlock)
    {
        uint32_t const p2 = myPairs[k];
        uint64_t const pkt = tagHi | p2;
#pragma unroll
        for (int q = 0; q < kShardedTpSize; ++q)
        {
            if (q != sfs.rank)
            {
                uint64_t* dstFb = shardedFallbackRowPtr(
                    sfs.peerIpc[q], sfs.fastRegionWords, sfs.maxRows, shardCols, slot, sfs.rank, row);
                stVolatileU64(dstFb + k, pkt);
            }
        }
        ownDst[2 * k] = __uint_as_float((p2 & 0xffffu) << 16);
        ownDst[2 * k + 1] = __uint_as_float(p2 & 0xffff0000u);
    }

    uint64_t* localBase = sfs.peerIpc[sfs.rank];
    for (int q = 0; q < kShardedTpSize; ++q)
    {
        if (q != sfs.rank)
        {
            uint64_t* srcFb
                = shardedFallbackRowPtr(localBase, sfs.fastRegionWords, sfs.maxRows, shardCols, slot, q, row);
            float* peerDst = fullRow + static_cast<size_t>(q) * shardCols;
            for (int k = tid; k < pairs; k += kFinalizeBlock)
            {
                uint32_t const p2 = waitShardedPacket(srcFb + k, tag32);
                stVolatileU64(srcFb + k, 0ull);
                peerDst[2 * k] = __uint_as_float((p2 & 0xffffu) << 16);
                peerDst[2 * k + 1] = __uint_as_float(p2 & 0xffff0000u);
            }
        }
    }
    __syncthreads();

    tk::FusedSamplingParams fbParams = params;
    fbParams.vocabSize = kShardedTpSize * shardCols;
    fbParams.logits = sfs.fallbackRows;
    tkf::fusedSamplingBody<float, kFinalizeBlock, true, false>(fbParams, stockShared);
}

__global__ void __launch_bounds__(kFinalizeBlock, 1)
    finalizeTop32ShardedKernel(tk::FusedSamplingParams params, ShardedFastSampleParams sfs)
{
    __shared__ union SharedStorage
    {
        tkf::FusedSamplingShared<kFinalizeBlock> stock;

        struct
        {
            FastFinalizeShared f;
            uint32_t counter;
        } sharded;
    } uShared;

    int const row = static_cast<int>(blockIdx.x);
    int const tid = static_cast<int>(threadIdx.x);

    RowMode const mode = loadRowMode(params, row);
    float uSample = 0.0f;
    if (mode.eligible && mode.doSample && tid == 0)
    {
        curandStatePhilox4_32_10_t rng;
        tkf::initRowRng(params, row, &rng);
        uSample = curand_uniform(&rng);
    }

    pdlWait();
    if (tid == 0)
    {
        uShared.sharded.counter = ldAcquireGpuU32(sfs.state);
    }
    __syncthreads();

    uint32_t const counter = uShared.sharded.counter;
    int const slot = static_cast<int>(counter & 1u);
    uint32_t const tag32 = (counter % kShardedTagMod) + 1u;
    if (tid == 0)
    {
        uint32_t const ticket = atomicAdd(&sfs.state[1], 1u);
        if (ticket + 1u == static_cast<uint32_t>(params.numRows))
        {
            stVolatileU32(&sfs.state[1], 0u);
            uint32_t const next = (counter + 1u == kShardedCounterPeriod) ? 0u : (counter + 1u);
            stReleaseGpuU32(sfs.state, next);
        }
    }

    uint64_t* localBase = sfs.peerIpc[sfs.rank];
    if (tid < kFastSampleSplits)
    {
        uint64_t const* spPtr = shardedFastSlotPtr(localBase, sfs.maxRows, slot, row, tid);
        uint32_t const okWord = waitShardedPacket(spPtr, tag32);
        bool const ok = mode.eligible && (okWord == 1u);
        uint32_t const mask = __ballot_sync(0xffffffffu, ok);
        bool const allOk = (mask == 0xffffffffu);
        float d = allOk ? __uint_as_float(waitShardedPacket(spPtr + 1, tag32)) : FLT_MAX;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            d = fmaxf(d, __shfl_down_sync(0xffffffffu, d, offset));
        }
        if (tid == 0)
        {
            uShared.sharded.f.allOk = allOk;
            uShared.sharded.f.splitDroppedMax = d;
        }
    }
    __syncthreads();

    if (!mode.eligible || !uShared.sharded.f.allOk)
    {
        fallbackGatherAndSampleShardedRow(params, sfs, row, tid, slot, tag32, uShared.stock);
        return;
    }

    tkf::RowParams const& rp = mode.rp;
    if (!mode.doSample)
    {
        if (tid < kFastSampleSplits)
        {
            uint64_t const* spPtr = shardedFastSlotPtr(localBase, sfs.maxRows, slot, row, tid);
            float const v2 = __uint_as_float(waitShardedPacket(spPtr + 1, tag32));
            float const v1 = __uint_as_float(waitShardedPacket(spPtr + 2, tag32));
            int32_t const id1 = static_cast<int32_t>(waitShardedPacket(spPtr + 3, tag32));
            GreedyTop2 g{
                floatToOrderedUint(v1),
                id1,
                (v2 == -INFINITY) ? 0u : floatToOrderedUint(v2),
            };
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                GreedyTop2 other{
                    __shfl_xor_sync(0xffffffffu, g.key1, mask),
                    __shfl_xor_sync(0xffffffffu, g.id1, mask),
                    __shfl_xor_sync(0xffffffffu, g.key2, mask),
                };
                g = mergeGreedyTop2(g, other);
            }
            if (tid == 0)
            {
                float const globalMax1 = orderedUintToFloat(g.key1);
                float const globalMax2 = (g.key2 != 0u) ? orderedUintToFloat(g.key2) : -INFINITY;
                float const maxScaled = __fmul_rn(globalMax1, rp.tempInv);
                float const runnerUpW = __expf(__fmul_rn(globalMax2, rp.tempInv) - maxScaled);
                bool const safe
                    = isfinite(maxScaled) && ((rp.needTopK && rp.topK == 1) ? (runnerUpW < 1.0f) : (runnerUpW == 0.0f));
                uShared.sharded.f.fastValid = safe;
                if (safe)
                {
                    params.outputTokens[row] = g.id1;
                }
            }
        }
        __syncthreads();
        if (!uShared.sharded.f.fastValid)
        {
            fallbackGatherAndSampleShardedRow(params, sfs, row, tid, slot, tag32, uShared.stock);
        }
        return;
    }

    int const extractK = mode.extractK;
    if (tid < kFinalizeFastThreads)
    {
        auto loadCand = [&](int idx, uint32_t& outK, int32_t& outId)
        {
            int const splitIdx = idx >> 5;
            int const r = idx & (kFastSampleTopPerSplit - 1);
            if (r < extractK)
            {
                uint64_t const* spPtr = shardedFastSlotPtr(localBase, sfs.maxRows, slot, row, splitIdx);
                float const cVal = __uint_as_float(waitShardedPacket(spPtr + 2 + 2 * r, tag32));
                int32_t const cId = static_cast<int32_t>(waitShardedPacket(spPtr + 2 + 2 * r + 1, tag32));
                outK = floatToOrderedUint(cVal);
                outId = cId;
            }
            else
            {
                outK = 0u;
                outId = INT32_MAX;
            }
        };
        uint32_t k0, k1, k2, k3;
        int32_t id0, id1, id2, id3;
        loadCand(tid, k0, id0);
        loadCand(tid + 256, k1, id1);
        loadCand(tid + 512, k2, id2);
        loadCand(tid + 768, k3, id3);

        uint32_t const threadMax = max(max(k0, k1), max(k2, k3));
        uShared.sharded.f.sThreadMax[tid] = threadMax;
        if (tid == 0)
        {
            uShared.sharded.f.strictCount = 0;
            uShared.sharded.f.eqCount = 0;
        }
        syncFast256();

        int tRank = 0;
#pragma unroll 16
        for (int j = 0; j < kFinalizeFastThreads; ++j)
        {
            uint32_t const oj = uShared.sharded.f.sThreadMax[j];
            tRank += (oj > threadMax || (oj == threadMax && j < tid)) ? 1 : 0;
        }
        if (tRank == extractK - 1)
        {
            uShared.sharded.f.floorKey = threadMax;
        }
        syncFast256();

        uint32_t const floorKey = uShared.sharded.f.floorKey;
        uint32_t threadDroppedMax = 0u;
        auto pushCand = [&](uint32_t k, int32_t id)
        {
            if (k > floorKey)
            {
                int const pos = atomicAdd(&uShared.sharded.f.strictCount, 1);
                uShared.sharded.f.sStrictKey[pos] = k;
                uShared.sharded.f.sStrictId[pos] = id;
            }
            else if (k == floorKey && k != 0u)
            {
                int const pos = atomicAdd(&uShared.sharded.f.eqCount, 1);
                if (pos < kFinalizeFastThreads)
                {
                    uShared.sharded.f.sEqId[pos] = id;
                }
            }
            else
            {
                threadDroppedMax = max(threadDroppedMax, k);
            }
        };
        pushCand(k0, id0);
        pushCand(k1, id1);
        pushCand(k2, id2);
        pushCand(k3, id3);
        syncFast256();

        int const strictN = uShared.sharded.f.strictCount;
        int const eqN = uShared.sharded.f.eqCount;

        if (strictN >= extractK)
        {
            if (tid < strictN)
            {
                uint32_t const myK = uShared.sharded.f.sStrictKey[tid];
                int32_t const myId = uShared.sharded.f.sStrictId[tid];
                int r = 0;
                for (int j = 0; j < strictN; ++j)
                {
                    uint32_t const ok = uShared.sharded.f.sStrictKey[j];
                    int32_t const oid = uShared.sharded.f.sStrictId[j];
                    r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
                }
                if (r < extractK)
                {
                    uShared.sharded.f.topVal[r] = orderedUintToFloat(myK);
                    uShared.sharded.f.topId[r] = myId;
                }
                else if (r == extractK)
                {
                    uShared.sharded.f.candRemMax = orderedUintToFloat(myK);
                }
            }
            if (strictN == extractK && tid == 0)
            {
                uShared.sharded.f.candRemMax = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
            }
            syncFast256();
        }
        else
        {
            if (tid < strictN)
            {
                uint32_t const myK = uShared.sharded.f.sStrictKey[tid];
                int32_t const myId = uShared.sharded.f.sStrictId[tid];
                int r = 0;
                for (int j = 0; j < strictN; ++j)
                {
                    uint32_t const ok = uShared.sharded.f.sStrictKey[j];
                    int32_t const oid = uShared.sharded.f.sStrictId[j];
                    r += (ok > myK || (ok == myK && oid < myId)) ? 1 : 0;
                }
                uShared.sharded.f.topVal[r] = orderedUintToFloat(myK);
                uShared.sharded.f.topId[r] = myId;
            }
            int const needEq = extractK - strictN;
            int const cappedEq = min(eqN, kFinalizeFastThreads);
            float const floorVal = (floorKey != 0u) ? orderedUintToFloat(floorKey) : -INFINITY;
            if (tid < cappedEq)
            {
                int32_t const myId = uShared.sharded.f.sEqId[tid];
                int r = 0;
                for (int j = 0; j < cappedEq; ++j)
                {
                    int32_t const oid = uShared.sharded.f.sEqId[j];
                    r += (oid < myId || (oid == myId && j < tid)) ? 1 : 0;
                }
                if (r < needEq)
                {
                    uShared.sharded.f.topVal[strictN + r] = floorVal;
                    uShared.sharded.f.topId[strictN + r] = myId;
                }
            }
            if (strictN + eqN > extractK)
            {
                if (tid == 0)
                {
                    uShared.sharded.f.candRemMax = floorVal;
                }
                syncFast256();
            }
            else
            {
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                {
                    threadDroppedMax = max(threadDroppedMax, __shfl_xor_sync(0xffffffffu, threadDroppedMax, mask));
                }
                if ((tid & 31) == 0)
                {
                    uShared.sharded.f.warpKey[tid >> 5] = threadDroppedMax;
                }
                syncFast256();
                if (tid < kFinalizeFastWarps)
                {
                    uint32_t wk = uShared.sharded.f.warpKey[tid];
#pragma unroll
                    for (int mask = kFinalizeFastWarps / 2; mask > 0; mask >>= 1)
                    {
                        wk = max(wk, __shfl_xor_sync(0xffu, wk, mask));
                    }
                    if (tid == 0)
                    {
                        uShared.sharded.f.candRemMax = (wk != 0u) ? orderedUintToFloat(wk) : -INFINITY;
                    }
                }
                syncFast256();
            }
        }

        if (tid == 0)
        {
            float const globalRunnerUp = fmaxf(uShared.sharded.f.splitDroppedMax, uShared.sharded.f.candRemMax);
            float const maxScaled = __fmul_rn(uShared.sharded.f.topVal[0], rp.tempInv);
            float const wTopK = __expf(__fmul_rn(uShared.sharded.f.topVal[rp.topK - 1], rp.tempInv) - maxScaled);
            float const wRunnerUp = __expf(__fmul_rn(globalRunnerUp, rp.tempInv) - maxScaled);
            uShared.sharded.f.fastValid = isfinite(maxScaled) && (wRunnerUp < wTopK);
        }
    }
    __syncthreads();

    if (!uShared.sharded.f.fastValid)
    {
        fallbackGatherAndSampleShardedRow(params, sfs, row, tid, slot, tag32, uShared.stock);
        return;
    }

    if (tid < 32)
    {
        int const j = tid;
        bool const inM = (j < extractK);
        float const scaled = inM ? __fmul_rn(uShared.sharded.f.topVal[j], rp.tempInv) : -INFINITY;
        float const maxScaled = __shfl_sync(0xffffffffu, scaled, 0);
        float const w = inM ? __expf(scaled - maxScaled) : 0.0f;
        float const wTopK = __shfl_sync(0xffffffffu, w, rp.topK - 1);
        bool const keepTopK = inM && (w >= wTopK);
        float const wK = keepTopK ? w : 0.0f;

        float cumK = wK;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1)
        {
            float const prev = __shfl_up_sync(0xffffffffu, cumK, offset);
            if (j >= offset)
            {
                cumK += prev;
            }
        }
        float const survivingMass = __shfl_sync(0xffffffffu, cumK, 31);

        bool keep = keepTopK;
        float keptCum = cumK;
        float keptMass = survivingMass;
        if (rp.needTopP)
        {
            float const targetMass = rp.topP * survivingMass;
            uint32_t const exceedMask = __ballot_sync(0xffffffffu, keepTopK && (cumK > targetMass));
            if (exceedMask != 0u)
            {
                int const m = __ffs(exceedMask) - 1;
                float const floorW = __shfl_sync(0xffffffffu, wK, m);
                keep = keepTopK && (wK >= floorW);
                float c = keep ? wK : 0.0f;
#pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1)
                {
                    float const prev = __shfl_up_sync(0xffffffffu, c, offset);
                    if (j >= offset)
                    {
                        c += prev;
                    }
                }
                keptCum = c;
                keptMass = __shfl_sync(0xffffffffu, c, 31);
            }
        }

        float const uTarget = __shfl_sync(0xffffffffu, uSample, 0) * keptMass;
        uint32_t const pickMask = __ballot_sync(0xffffffffu, keep && (keptCum > uTarget));
        int const picked = (pickMask != 0u) ? (__ffs(pickMask) - 1) : 0;
        if (j == 0)
        {
            params.outputTokens[row] = uShared.sharded.f.topId[picked];
        }
    }
}

} // namespace

size_t fastSplitTopKWorkspaceBytes()
{
    return kCandLogitsBytes + kCandIdsBytes + kSplitDroppedBytes + kSplitOkBytes;
}

FastSplitTopKWorkspace sliceFastSplitTopKWorkspace(void* base)
{
    auto* ptr = static_cast<uint8_t*>(base);
    FastSplitTopKWorkspace ws;
    ws.candLogits = reinterpret_cast<float*>(ptr);
    ptr += kCandLogitsBytes;
    ws.candIds = reinterpret_cast<int32_t*>(ptr);
    ptr += kCandIdsBytes;
    ws.splitDroppedMax = reinterpret_cast<float*>(ptr);
    ptr += kSplitDroppedBytes;
    ws.splitOk = reinterpret_cast<int32_t*>(ptr);
    return ws;
}

size_t shardedFastSampleFastWords(int32_t maxRows)
{
    size_t const rawBytes = sizeof(uint64_t) * static_cast<size_t>(kShardedSlots) * static_cast<size_t>(maxRows)
        * static_cast<size_t>(kFastSampleSplits) * static_cast<size_t>(kShardedFastWordsPerSplit);
    return align256(rawBytes) / sizeof(uint64_t);
}

size_t shardedFastSampleIpcBytes(int32_t maxRows, int32_t shardCols)
{
    size_t const fastBytes = shardedFastSampleFastWords(maxRows) * sizeof(uint64_t);
    size_t const pairsPerRow = static_cast<size_t>(shardCols >> 1);
    size_t const fbBytes = align256(sizeof(uint64_t) * static_cast<size_t>(kShardedSlots)
        * static_cast<size_t>(kShardedTpSize) * static_cast<size_t>(maxRows) * pairsPerRow);
    return fastBytes + fbBytes;
}

template <typename T>
void launchFastSplitTopKSample(tk::FusedSamplingParams const& params, void* workspace, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return;
    }
    if (workspace == nullptr || params.outputProbs != nullptr || params.outputTokens == nullptr
        || params.numRows > kFastSampleMaxRows || params.vocabSize < kFastSampleMinVocab
        || params.vocabSize > kFastSampleMaxVocab)
    {
        tk::invokeFusedSampling<T>(params, stream);
        return;
    }

    FastSplitTopKWorkspace const ws = sliceFastSplitTopKWorkspace(workspace);
    dim3 const splitGrid(static_cast<uint32_t>(params.numRows), static_cast<uint32_t>(kFastSampleSplits));
    tensorrt_llm::common::launchWithPdlWhenEnabled("fastSplitTopKSample::splitTop32Kernel", splitTop32Kernel<T>,
        splitGrid, dim3(kSplitBlock), 0, stream, params, ws);
    sync_check_cuda_error(stream);

    dim3 const finalizeGrid(static_cast<uint32_t>(params.numRows));
    tensorrt_llm::common::launchWithPdlWhenEnabled("fastSplitTopKSample::finalizeTop32SampleKernel",
        finalizeTop32SampleKernel<T>, finalizeGrid, dim3(kFinalizeBlock), 0, stream, params, ws);
    sync_check_cuda_error(stream);
}

void launchShardedFastSplitTopKSample(
    tk::FusedSamplingParams const& params, ShardedFastSampleParams const& sharded, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return;
    }
    dim3 const splitGrid(static_cast<uint32_t>(params.numRows), static_cast<uint32_t>(kShardedSplitsPerRank));
    tensorrt_llm::common::launchWithPdlWhenEnabled("fastSplitTopKSample::splitTop32ShardedKernel",
        splitTop32ShardedKernel, splitGrid, dim3(kSplitBlock), 0, stream, params, sharded);
    sync_check_cuda_error(stream);

    dim3 const finalizeGrid(static_cast<uint32_t>(params.numRows));
    tensorrt_llm::common::launchWithPdlWhenEnabled("fastSplitTopKSample::finalizeTop32ShardedKernel",
        finalizeTop32ShardedKernel, finalizeGrid, dim3(kFinalizeBlock), 0, stream, params, sharded);
    sync_check_cuda_error(stream);
}

template void launchFastSplitTopKSample<float>(tk::FusedSamplingParams const&, void*, cudaStream_t);
template void launchFastSplitTopKSample<__half>(tk::FusedSamplingParams const&, void*, cudaStream_t);
template void launchFastSplitTopKSample<__nv_bfloat16>(tk::FusedSamplingParams const&, void*, cudaStream_t);

} // namespace kernels::fast_split_topk_sample

TRTLLM_MV2_NAMESPACE_END
