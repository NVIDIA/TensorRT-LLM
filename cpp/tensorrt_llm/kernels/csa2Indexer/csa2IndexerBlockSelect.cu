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

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/csa2Indexer/csa2Indexer.h"
#include "tensorrt_llm/kernels/csa2Indexer/csa2IndexerUtils.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer
{
namespace
{

constexpr int kBins = 256;
constexpr int kFirstKeys = 8192;
constexpr uint32_t kPin = 0xFFFFFFFFU;

struct Selection
{
    uint32_t floor;
    int ties;
    int count;
};

template <int kThreads, bool kPublish>
struct Shared
{
    static constexpr int kListSize = kPublish ? kBlockSelectPublishK : kBlockSelectTopK;

    int first[kListSize];
    int second[kListSize];
    uint32_t publishedKeys[kPublish ? kBlockSelectPublishK : 1];
    static constexpr int kPackedPerThread = 4;
    static constexpr int kPackedCapacity = kPackedPerThread * kThreads;
    uint32_t packedKeys[kPublish ? 1 : kPackedCapacity];
    int packedPositions[kPublish ? 1 : kPackedCapacity];
    alignas(16) int hist[2][kBins];
    int warpSums[kThreads / 32];
    uint32_t warpMin[kThreads / 32];
    uint32_t warpMax[kThreads / 32];
    uint32_t minKey;
    uint32_t maxKey;
    int live;
    int digit;
    int need;
    bool takeBin;
};

__device__ __forceinline__ uint32_t orderedKey(float value)
{
    // Reserve zero for absent entries. Normalize both signs of zero for index-order ties.
    uint32_t bits = __float_as_uint(value);
    if (bits == 0x80000000U)
    {
        bits = 0;
    }
    return bits ^ ((bits >> 31) != 0 ? 0xFFFFFFFFU : 0x80000000U);
}

__device__ __forceinline__ float maxScore(float a, float b)
{
    // Preserve subnormal scores in builds using --use_fast_math.
    float result;
    asm("max.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ int warpInclusive(int value)
{
    int const lane = threadIdx.x & 31;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2)
    {
        int const prev = __shfl_up_sync(0xFFFFFFFFU, value, delta);
        if (lane >= delta)
        {
            value += prev;
        }
    }
    return value;
}

template <int kThreads>
__device__ __forceinline__ int blockExclusive(int value, int* warpSums, int* total = nullptr)
{
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x & 31;
    int const inclusive = warpInclusive(value);
    if (lane == 31)
    {
        warpSums[warp] = inclusive;
    }
    __syncthreads();
    int before = inclusive - value;
    int sum = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w)
    {
        int const count = warpSums[w];
        before += w < warp ? count : 0;
        sum += count;
    }
    if (total != nullptr)
    {
        // The fallback selection can reuse warpSums once every warp has read it.
        __syncthreads();
        *total = sum;
    }
    return before;
}

// Find the k-th ordered FP32 key in at most four byte passes. Consecutive
// identical digits in a thread's register tile share one histogram update.
template <int kPer, int kThreads, bool kPublish>
__device__ __forceinline__ Selection select(uint32_t const (&keys)[kPer], int k, Shared<kThreads, kPublish>& sm)
{
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid / 32;
    uint32_t low = kPin;
    uint32_t high = 0;
    int localCount = 0;
#pragma unroll
    for (int i = 0; i < kPer; ++i)
    {
        uint32_t const key = keys[i];
        if (key != 0)
        {
            low = min(low, key);
            high = max(high, key);
            ++localCount;
        }
    }
    low = __reduce_min_sync(0xFFFFFFFFU, low);
    high = __reduce_max_sync(0xFFFFFFFFU, high);
    localCount = __reduce_add_sync(0xFFFFFFFFU, localCount);
    if (lane == 0)
    {
        sm.warpSums[warp] = localCount;
        sm.warpMin[warp] = low;
        sm.warpMax[warp] = high;
    }
    if (tid < kBins)
    {
        sm.hist[0][tid] = 0;
    }
    __syncthreads();

    if (warp == 0)
    {
        constexpr int kWarps = kThreads / 32;
        uint32_t const warpLow = lane < kWarps ? sm.warpMin[lane] : kPin;
        uint32_t const warpHigh = lane < kWarps ? sm.warpMax[lane] : 0;
        int const warpCount = lane < kWarps ? sm.warpSums[lane] : 0;
        low = __reduce_min_sync(0xFFFFFFFFU, warpLow);
        high = __reduce_max_sync(0xFFFFFFFFU, warpHigh);
        int const count = __reduce_add_sync(0xFFFFFFFFU, warpCount);
        if (lane == 0)
        {
            sm.minKey = low;
            sm.maxKey = high;
            sm.live = count;
        }
    }
    __syncthreads();
    int const count = sm.live;
    low = sm.minKey;
    high = sm.maxKey;
    if (count <= k)
    {
        return {0, 0, count};
    }
    if (low == high)
    {
        return {low, k, k};
    }

    // Skip bytes common to every live key. The last differing byte is
    // refined through the least significant byte for exact cutoff ties.
    int shift = (31 - __clz(low ^ high)) & ~7;
    uint32_t mask = 0xFFFFFF00U << shift;
    uint32_t prefix = low & mask;
    int need = k;
    for (int pass = 0; shift >= 0; shift -= 8, ++pass)
    {
        int* const hist = sm.hist[pass % 2];
        if (pass == 0 && (high >> shift) - (low >> shift) <= 15)
        {
            // Concentrated leading digits share one histogram update per warp and digit.
#pragma unroll
            for (int i = 0; i < kPer; ++i)
            {
                uint32_t const key = keys[i];
                bool const live = key != 0;
                uint32_t const active = __ballot_sync(0xFFFFFFFFU, live);
                if (live)
                {
                    int const digit = (key >> shift) & 255;
                    uint32_t const peers = __match_any_sync(active, digit);
                    if (__ffs(peers) == lane + 1)
                    {
                        atomicAdd(hist + digit, __popc(peers));
                    }
                }
            }
        }
        else
        {
            int previous = -1;
            int run = 0;
#pragma unroll
            for (int i = 0; i < kPer; ++i)
            {
                uint32_t const key = keys[i];
                if (key != 0 && (key & mask) == prefix)
                {
                    int const digit = (key >> shift) & 255;
                    if (digit != previous && run != 0)
                    {
                        atomicAdd(hist + previous, run);
                        run = 0;
                    }
                    previous = digit;
                    ++run;
                }
            }
            if (run != 0)
            {
                atomicAdd(hist + previous, run);
            }
        }
        __syncthreads();

        if (tid < kBins && shift != 0)
        {
            sm.hist[1 - pass % 2][tid] = 0;
        }
        if (tid < 32)
        {
            auto const* vectors = reinterpret_cast<int4 const*>(hist);
            int4 const hi = vectors[63 - 2 * lane];
            int4 const lo = vectors[62 - 2 * lane];
            int const digits[8] = {hi.w, hi.z, hi.y, hi.x, lo.w, lo.z, lo.y, lo.x};
            int const local = hi.x + hi.y + hi.z + hi.w + lo.x + lo.y + lo.z + lo.w;
            int const inclusive = warpInclusive(local);
            int remaining = need - (inclusive - local);
            if (remaining > 0 && remaining <= local)
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    if (remaining > 0 && remaining <= digits[i])
                    {
                        sm.digit = 255 - 8 * lane - i;
                        sm.need = remaining;
                        sm.takeBin = remaining == digits[i];
                    }
                    remaining -= digits[i];
                }
            }
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(sm.digit) << shift;
        mask |= 255U << shift;
        need = sm.need;
        if (shift != 0 && sm.takeBin && prefix != 0)
        {
            return {prefix - 1, 0, k};
        }
    }
    return {prefix, need, k};
}

// One packed prefix scan places winners in input (logical index) order,
// including exactly the lowest-index ties at the threshold.
template <int kPer, int kThreads, bool kPublish, typename Emit>
__device__ __forceinline__ Selection selectAndEmit(
    uint32_t const (&keys)[kPer], int k, Shared<kThreads, kPublish>& sm, Emit emit)
{
    Selection const result = select(keys, k, sm);
    int packed = 0;
#pragma unroll
    for (int i = 0; i < kPer; ++i)
    {
        uint32_t const key = keys[i];
        packed += (key > result.floor ? 1 << 16 : 0) + (key != 0 && key == result.floor);
    }
    int const before = blockExclusive<kThreads>(packed, sm.warpSums);
    int tiesBefore = before & 0xFFFF;
    int slot = (before >> 16) + min(tiesBefore, result.ties);
#pragma unroll
    for (int i = 0; i < kPer; ++i)
    {
        uint32_t const key = keys[i];
        bool const take = key > result.floor || (key != 0 && key == result.floor && tiesBefore++ < result.ties);
        if (take)
        {
            emit(slot++, kPer * threadIdx.x + i, key);
        }
    }
    __syncthreads();
    return result;
}

struct Row
{
    float const* logits;
    float const* maxima;
    uint8_t const* valid;
    int visible;
    int blocks32;
    int pin8;
    int pin32;
};

__device__ __forceinline__ void loadMaxima(Row const& row, int first, uint32_t (&keys)[4], uint32_t floor = 0)
{
    if (first >= row.blocks32)
    {
        return;
    }
    float4 const values = __ldg(reinterpret_cast<float4 const*>(row.maxima + first));
    float const maxima[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const b = first + i;
        if (b < row.blocks32)
        {
            uint32_t const key = b == row.pin32 ? kPin : (__ldg(row.valid + b / 2) ? orderedKey(maxima[i]) : 0);
            keys[i] = key >= floor ? key : 0;
        }
    }
}

template <int kPer, bool kCoarse, int kThreads, bool kPublish>
__device__ __forceinline__ Selection selectFirst(Row const& row, Shared<kThreads, kPublish>& sm)
{
    uint32_t keys[kPer]{};
    int const first = kPer * threadIdx.x;
    if constexpr (kCoarse)
    {
#pragma unroll
        for (int i = 0; i < kPer; ++i)
        {
            uint32_t child[4]{};
            loadMaxima(row, 4 * (first + i), child);
            keys[i] = max(max(child[0], child[1]), max(child[2], child[3]));
        }
        Selection const parent
            = selectAndEmit(keys, sm.kListSize, sm, [&](int slot, int b, uint32_t) { sm.second[slot] = b; });
        constexpr int kGroups = sm.kListSize / kThreads;
        uint32_t children[kGroups][4]{};
#pragma unroll
        for (int i = 0; i < kGroups; ++i)
        {
            int const p = kGroups * threadIdx.x + i;
            if (p < parent.count)
            {
                loadMaxima(row, 4 * sm.second[p], children[i], parent.floor);
            }
        }
        uint32_t flat[4 * kGroups];
#pragma unroll
        for (int i = 0; i < 4 * kGroups; ++i)
        {
            flat[i] = children[i / 4][i % 4];
        }
        return selectAndEmit(
            flat, sm.kListSize, sm, [&](int slot, int b, uint32_t) { sm.first[slot] = 4 * sm.second[b / 4] + b % 4; });
    }
    else
    {
#pragma unroll
        for (int group = 0; group < kPer / 4; ++group)
        {
            uint32_t child[4]{};
            loadMaxima(row, first + 4 * group, child);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                keys[4 * group + i] = child[i];
            }
        }
        return selectAndEmit(keys, sm.kListSize, sm, [&](int slot, int b, uint32_t) { sm.first[slot] = b; });
    }
}

__device__ __forceinline__ float4 loadFour(float const* ptr)
{
    return __ldg(reinterpret_cast<float4 const*>(ptr));
}

__device__ __forceinline__ void loadScores(Row const& row, int start, float (&scores)[8])
{
    if (start + 8 <= row.visible)
    {
        float4 const lo = loadFour(row.logits + start);
        float4 const hi = loadFour(row.logits + start + 4);
        scores[0] = lo.x;
        scores[1] = lo.y;
        scores[2] = lo.z;
        scores[3] = lo.w;
        scores[4] = hi.x;
        scores[5] = hi.y;
        scores[6] = hi.z;
        scores[7] = hi.w;
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        scores[i] = start + i < row.visible ? __ldg(row.logits + start + i) : -CUDART_INF_F;
    }
}

__device__ __forceinline__ uint32_t blockKey(Row const& row, int b)
{
    float scores[8];
    loadScores(row, 8 * b, scores);
    float best = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        best = maxScore(best, scores[i]);
    }
    return orderedKey(best);
}

template <int kThreads, bool kPublish>
__device__ __forceinline__ Selection selectBlocks8(Row const& row, Selection first, Shared<kThreads, kPublish>& sm)
{
    constexpr int kPer = 4 * sm.kListSize / kThreads;
    uint32_t keys[kPer]{};
#pragma unroll
    for (int i = 0; i < kPer / 4; ++i)
    {
        int const p = (kPer / 4) * threadIdx.x + i;
        if (p < first.count)
        {
            int const b32 = sm.first[p];
            bool const backed = !kPublish || __ldg(row.valid + b32 / 2);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int const b = 4 * b32 + j;
                uint32_t const key = b == row.pin8 ? kPin : (8 * b < row.visible && backed ? blockKey(row, b) : 0);
                keys[4 * i + j] = key >= first.floor ? key : 0;
            }
        }
    }
    return selectAndEmit(keys, sm.kListSize, sm,
        [&](int slot, int i, uint32_t key)
        {
            sm.second[slot] = 4 * sm.first[i / 4] + i % 4;
            if constexpr (kPublish)
            {
                sm.publishedKeys[slot] = key;
            }
        });
}

template <int kThreads>
__device__ __forceinline__ Selection publish(
    BlockSelectParams const& a, int r, Row const& row, Selection blocks, Shared<kThreads, true>& sm)
{
    int const last = blocks.count == 0 ? 0 : sm.second[blocks.count - 1];
    int32_t* const positions = a.published + r * a.publishedStride;
    int32_t* const ids = a.sparseIds + r * a.sparseStride;
    for (int i = threadIdx.x; i < a.publishedWidth / 8; i += kThreads)
    {
        int const first = i < blocks.count ? 8 * sm.second[i] : row.visible;
        int4 const lo = make_int4(first < row.visible ? first : -1, first + 1 < row.visible ? first + 1 : -1,
            first + 2 < row.visible ? first + 2 : -1, first + 3 < row.visible ? first + 3 : -1);
        int4 const hi = make_int4(first + 4 < row.visible ? first + 4 : -1, first + 5 < row.visible ? first + 5 : -1,
            first + 6 < row.visible ? first + 6 : -1, first + 7 < row.visible ? first + 7 : -1);
        auto* const dst = reinterpret_cast<int4*>(positions + 8 * i);
        dst[0] = lo;
        dst[1] = hi;
        ids[i] = i < blocks.count ? sm.second[i] : last;
    }
    if (threadIdx.x == 0)
    {
        a.sparseCounts[r] = blocks.count == 0 ? 0 : 8 * (blocks.count - 1) + min(8, row.visible - 8 * last);
    }

    // The source publishes the newest block even if its page is unbacked.
    // The local selection uses its real score and validity.
    constexpr int kPer = kBlockSelectPublishK / kThreads;
    uint32_t keys[kPer]{};
#pragma unroll
    for (int i = 0; i < kPer; ++i)
    {
        int const p = kPer * threadIdx.x + i;
        if (p < blocks.count)
        {
            int const b = sm.second[p];
            keys[i] = b == row.pin8 ? (__ldg(row.valid + b / 8) ? blockKey(row, b) : 0) : sm.publishedKeys[p];
        }
    }
    return selectAndEmit(keys, kBlockSelectTopK, sm, [&](int slot, int i, uint32_t) { sm.first[slot] = sm.second[i]; });
}

// A narrow row usually has few positions above the 8-position floor.
// Pack them in logical order so the final radix pass scans only live keys.
template <int kPer, int kThreads>
__device__ __forceinline__ bool selectPackedPositions(
    uint32_t const (&keys)[kPer], int const* parents, int32_t* output, Shared<kThreads, false>& sm)
{
    int live = 0;
#pragma unroll
    for (int i = 0; i < kPer; ++i)
    {
        live += keys[i] != 0;
    }
    int total;
    int slot = blockExclusive<kThreads>(live, sm.warpSums, &total);
    if (total > sm.kPackedCapacity)
    {
        return false;
    }
    if (total <= kBlockSelectTopK)
    {
#pragma unroll
        for (int i = 0; i < kPer; ++i)
        {
            if (keys[i] != 0)
            {
                int const position = kPer * threadIdx.x + i;
                output[slot++] = 8 * parents[position / 8] + position % 8;
            }
        }
        for (int i = total + threadIdx.x; i < kBlockSelectTopK; i += kThreads)
        {
            output[i] = -1;
        }
        return true;
    }
#pragma unroll
    for (int i = 0; i < kPer; ++i)
    {
        if (keys[i] != 0)
        {
            int const position = kPer * threadIdx.x + i;
            sm.packedKeys[slot] = keys[i];
            sm.packedPositions[slot++] = 8 * parents[position / 8] + position % 8;
        }
    }
    __syncthreads();
    constexpr int kPacked = sm.kPackedPerThread;
    uint32_t packed[kPacked];
#pragma unroll
    for (int i = 0; i < kPacked; ++i)
    {
        int const slot = kPacked * threadIdx.x + i;
        packed[i] = slot < total ? sm.packedKeys[slot] : 0;
    }
    selectAndEmit(
        packed, kBlockSelectTopK, sm, [&](int slot, int i, uint32_t) { output[slot] = sm.packedPositions[i]; });
    return true;
}

template <bool kNarrow, int kThreads, bool kPublish>
__device__ __forceinline__ void selectPositions(
    Row const& row, Selection blocks, int const* parents, int32_t* output, Shared<kThreads, kPublish>& sm)
{
    constexpr int kPer = 8 * kBlockSelectTopK / kThreads;
    uint32_t keys[kPer]{};
#pragma unroll
    for (int i = 0; i < kPer / 8; ++i)
    {
        int const p = (kPer / 8) * threadIdx.x + i;
        if (p < blocks.count)
        {
            int const first = 8 * parents[p];
            float scores[8];
            loadScores(row, first, scores);
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                uint32_t const key = orderedKey(scores[j]);
                keys[8 * i + j] = first + j < row.visible && key >= blocks.floor ? key : 0;
            }
        }
    }
    if constexpr (kNarrow && !kPublish)
    {
        if (selectPackedPositions(keys, parents, output, sm))
        {
            return;
        }
    }
    auto const selected = selectAndEmit(
        keys, kBlockSelectTopK, sm, [&](int slot, int i, uint32_t) { output[slot] = 8 * parents[i / 8] + i % 8; });
    for (int i = selected.count + threadIdx.x; i < kBlockSelectTopK; i += kThreads)
    {
        output[i] = -1;
    }
}

template <int kThreads, bool kPublish, bool kNarrow>
__global__ __launch_bounds__(kThreads, kNarrow && !kPublish ? 4 : 2) void blockSelectKernel(
    BlockSelectParams const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    __shared__ Shared<kThreads, kPublish> sm;
    int const r = blockIdx.x;
    detail::pdlWait(a.enablePdl);
    int const vis = max(0, min(a.width, __ldg(a.visible + r)));
    Row const row{a.logits + r * a.logitsStride, a.maxima + r * a.maximaStride, a.valid + r * a.validStride, vis,
        (vis + 31) / 32, kPublish && vis > 0 ? (vis - 1) / 8 : -1, kPublish && vis > 0 ? (vis - 1) / 32 : -1};

    Selection first;
    if constexpr (kNarrow)
    {
        first = selectFirst<8, false>(row, sm);
    }
    else if (row.blocks32 > kFirstKeys)
    {
        first = selectFirst<kFirstKeys / kThreads, true>(row, sm);
    }
    else if (row.blocks32 <= 8 * kThreads)
    {
        first = selectFirst<8, false>(row, sm);
    }
    else if constexpr (kThreads == 256)
    {
        if (row.blocks32 <= 16 * kThreads)
        {
            first = selectFirst<16, false>(row, sm);
        }
        else
        {
            first = selectFirst<32, false>(row, sm);
        }
    }
    else
    {
        first = selectFirst<16, false>(row, sm);
    }
    Selection blocks = selectBlocks8(row, first, sm);
    int const* parents = sm.second;
    if constexpr (kPublish)
    {
        blocks = publish(a, r, row, blocks, sm);
        parents = sm.first;
    }
    selectPositions<kNarrow>(row, blocks, parents, a.output + r * a.outputStride, sm);
    detail::pdlLaunchDependents(a.enablePdl);
#endif
}

// Use the short first-level tile where it covers the width. It admits four CTAs per SM without publication.
template <int kThreads, bool kPublish>
void launchBlockSelect(BlockSelectParams const& params, cudaStream_t stream)
{
    auto const kernel = params.width <= 8 * kThreads * 32 ? blockSelectKernel<kThreads, kPublish, true>
                                                          : blockSelectKernel<kThreads, kPublish, false>;
    common::launchWithPdl(
        "csa2_block_select", params.enablePdl, kernel, dim3(params.rows), dim3(kThreads), 0, stream, params);
}

} // namespace

void runBlockSelect(BlockSelectParams const& params, cudaStream_t stream)
{
    if (params.published != nullptr)
    {
        launchBlockSelect<512, true>(params, stream);
    }
    else
    {
        launchBlockSelect<256, false>(params, stream);
    }
}

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
