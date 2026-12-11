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

#include <cub/block/block_scan.cuh>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Indexer
{

namespace
{

constexpr int kThreads = 512;
constexpr int kBins = 256;
constexpr int kBucketCapacity = 2048;

#if !defined(PLACEHOLDER_KERNELS)
__device__ uint32_t orderedKey(uint32_t bits)
{
    return bits ^ ((bits & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U);
}

// Aggregate equal digits within a warp, including rows with large runs of tied scores.
__device__ void addDigit(uint32_t* histogram, uint32_t key, bool active, int shift, int lane)
{
    uint32_t const mask = __ballot_sync(0xFFFFFFFFU, active);
    if (active)
    {
        int const digit = 255 - ((key >> shift) & 255);
        uint32_t const peers = __match_any_sync(mask, digit);
        if (lane == __ffs(peers) - 1)
        {
            detail::redSmemAddU32(histogram + digit, __popc(peers));
        }
    }
}

#endif

template <int kItems>
__global__ void gb3CandBucketedTopk(CandBucketedTopkParams const __grid_constant__ a)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1030
    static_cast<void>(a);
    __trap();
#else
    using Scan = cub::BlockScan<uint32_t, kThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ alignas(16) uint32_t histogram[kBins];
    __shared__ uint32_t candidates[kBucketCapacity];
    __shared__ int cursor;
    __shared__ int remaining;
    __shared__ int bucketSize;
    __shared__ uint32_t threshold;

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const row = blockIdx.x;
    int const first = tid * kItems;
    detail::pdlWait(a.enablePdl);
    int const limit = min(a.width, a.visible[row]);
    bool const* valid = a.validPages + row * a.validStride;
    float const* logits = a.logits + row * a.logitStride;
    int32_t* out = a.out + row * a.outStride;
    if (tid == 0)
    {
        cursor = 0;
        remaining = a.topK;
        bucketSize = 0;
        threshold = 0;
    }

    uint32_t keys[kItems]{};
#pragma unroll
    for (int i = 0; i < kItems; i += 4)
    {
        int const col = first + i;
        if (col < limit && valid[col / kIndexPageRows])
        {
            uint4 const scores = detail::ldGlobalNcV4U32(logits + col);
            keys[i] = orderedKey(scores.x);
            keys[i + 1] = col + 1 < limit ? orderedKey(scores.y) : 0;
            keys[i + 2] = col + 2 < limit ? orderedKey(scores.z) : 0;
            keys[i + 3] = col + 3 < limit ? orderedKey(scores.w) : 0;
        }
    }

    // The leading digit bounds the threshold. Only that bucket can change the selection.
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        if (tid < kBins)
        {
            histogram[tid] = 0;
        }
        __syncthreads();
        uint32_t const prefix = threshold;
        uint32_t const mask = shift == 24 ? 0U : 0xFFFFFFFFU << (shift + 8);
        if (shift < 24 && bucketSize <= kBucketCapacity)
        {
            for (int i = tid; i < bucketSize; i += kThreads)
            {
                uint32_t const key = candidates[i];
                int const digit = 255 - ((key >> shift) & 255);
                if ((key & mask) == prefix)
                {
                    detail::redSmemAddU32(histogram + digit, 1);
                }
            }
        }
        else
        {
            // If the boundary bucket overflows, refine exactly from this row's original keys.
#pragma unroll
            for (int i = 0; i < kItems; ++i)
            {
                addDigit(histogram, keys[i], keys[i] != 0 && (keys[i] & mask) == prefix, shift, lane);
            }
        }
        __syncthreads();
        if (tid < 32)
        {
            int rank = remaining;
            if (shift == 24)
            {
                uint32_t local = 0;
#pragma unroll
                for (int j = 0; j < kBins / 32; ++j)
                {
                    local += histogram[lane * (kBins / 32) + j];
                }
                rank = min(rank, static_cast<int>(__reduce_add_sync(0xFFFFFFFFU, local)));
            }
            int digit = 0;
            int quota = 0;
            int exact = 0;
            if (rank > 0)
            {
                detail::warp0Scan256(histogram, rank, 0, lane, digit, quota, exact);
            }
            if (lane == 0)
            {
                threshold = prefix | (static_cast<uint32_t>(255 - digit) << shift);
                if (shift == 24)
                {
                    bucketSize = histogram[digit];
                }
                if (rank == 0)
                {
                    threshold = 0;
                }
                else if (exact)
                {
                    threshold -= threshold != 0;
                    quota = 0;
                }
                remaining = quota;
            }
        }
        __syncthreads();
        if (remaining == 0)
        {
            break;
        }
        if (shift == 24 && bucketSize <= kBucketCapacity)
        {
#pragma unroll
            for (int i = 0; i < kItems; ++i)
            {
                if ((keys[i] & 0xFF000000U) == threshold && keys[i] != 0)
                {
                    candidates[atomicAdd(&cursor, 1)] = keys[i];
                }
            }
        }
    }

    uint32_t counts = 0;
#pragma unroll
    for (int i = 0; i < kItems; ++i)
    {
        counts += (keys[i] > threshold) ? (1U << 16) : (keys[i] == threshold && keys[i] != 0);
    }
    uint32_t before;
    uint32_t total;
    Scan(scan).ExclusiveSum(counts, before, total);
    int tieRank = before & 0xFFFF;
    int slot = (before >> 16) + min(tieRank, remaining);
#pragma unroll
    for (int i = 0; i < kItems; ++i)
    {
        uint32_t const key = keys[i];
        bool const tied = key == threshold && key != 0;
        bool const take = key > threshold || (tied && tieRank < remaining);
        tieRank += tied;
        if (take)
        {
            out[slot++] = first + i;
        }
    }
    int const selected = (total >> 16) + remaining;
    for (int i = selected + tid; i < a.topK; i += kThreads)
    {
        out[i] = -1;
    }
    detail::pdlLaunchDependents(a.enablePdl);
#endif
}

} // namespace

void runCandBucketedTopk(CandBucketedTopkParams const& params, cudaStream_t stream)
{
    auto launch = [&](auto kernel)
    {
        common::launchWithPdl(
            "gb3_cand_bucketed_topk", params.enablePdl, kernel, dim3(params.rows), dim3(kThreads), 0, stream, params);
    };
    if (params.width <= kThreads * 8)
    {
        launch(gb3CandBucketedTopk<8>);
    }
    else if (params.width <= kThreads * 16)
    {
        launch(gb3CandBucketedTopk<16>);
    }
    else
    {
        launch(gb3CandBucketedTopk<32>);
    }
}

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
