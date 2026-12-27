/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "dsparkMarkovChain.h"

#include <cub/block/block_reduce.cuh>
#include <cuda/atomic>
#include <cuda/functional>
#include <cuda_runtime.h>

namespace tensorrt_llm::kernels::dspark
{
namespace
{

constexpr int kThreads = kColumnsPerBlock / kColumnsPerVector;
using Key = unsigned long long;
using BlockReduce = cub::BlockReduce<Key, kThreads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;

__device__ Key candidateKey(float score, int column)
{
    constexpr uint32_t kSignBit = 0x80000000;
    auto const bits = __float_as_uint(score == 0.0F ? 0.0F : score);
    // Canonicalize zeros and NaNs. A larger key wins, including on ties across CTAs.
    uint32_t const ordered = isnan(score) ? UINT32_MAX : (bits ^ ((bits & kSignBit) ? UINT32_MAX : kSignBit));
    return (static_cast<Key>(ordered) << 32) | (UINT32_MAX - static_cast<uint32_t>(column));
}

__device__ Key vectorCandidate(uint4 base, uint4 bias, int first)
{
    uint32_t const basePairs[] = {base.x, base.y, base.z, base.w};
    uint32_t const biasPairs[] = {bias.x, bias.y, bias.z, bias.w};
    Key best = 0;
#pragma unroll
    for (int i = 0; i < kColumnsPerVector; ++i)
    {
        int const shift = 16 * (i % 2);
        auto const a = __ushort_as_bfloat16(static_cast<uint16_t>(basePairs[i / 2] >> shift));
        auto const b = __ushort_as_bfloat16(static_cast<uint16_t>(biasPairs[i / 2] >> shift));
        best = max(best, candidateKey(__fadd_rn(__bfloat162float(a), __bfloat162float(b)), first + i));
    }
    return best;
}

__global__ void initialize(__nv_bfloat16 const* embeddings, int64_t const* bonus, int vocab, int hops,
    __nv_bfloat16* latent, int* arrivals, int32_t* nextTokens)
{
    int const thread = threadIdx.x;
    auto const anchor = bonus[0];
    latent[thread]
        = anchor >= 0 && anchor < vocab ? embeddings[anchor * kMarkovWidth + thread] : __float2bfloat16(0.0F);
    if (thread < hops)
    {
        arrivals[thread] = 0;
    }
    if (thread == 0 && nextTokens != nullptr)
    {
        nextTokens[0] = static_cast<int32_t>(anchor);
    }
}

__global__ void markovHop(uint4 const* base, uint4 const* bias, __nv_bfloat16 const* embeddings, int vocab,
    Key* candidates, int* arrivals, int32_t* token, int32_t* nextToken, __nv_bfloat16* nextLatent)
{
    int const thread = threadIdx.x;
    int const vector = blockIdx.x * kThreads + thread;
    int const first = vector * kColumnsPerVector;
    Key best = first < vocab ? vectorCandidate(base[vector], bias[vector], first) : 0;
    __shared__ BlockReduce::TempStorage reduction;
    best = BlockReduce(reduction).Reduce(best, cuda::maximum<>{});

    __shared__ bool last;
    if (thread == 0)
    {
        candidates[blockIdx.x] = best;
        // Release this partial and acquire earlier partials through the same counter.
        // The last arriving block finishes the hop. Every other block exits immediately.
        cuda::atomic_ref<int, cuda::thread_scope_device> counter(*arrivals);
        last = counter.fetch_add(1, cuda::memory_order_acq_rel) == static_cast<int>(gridDim.x) - 1;
    }
    __syncthreads();
    if (!last)
    {
        return;
    }

    best = 0;
    for (int part = thread; part < gridDim.x; part += kThreads)
    {
        best = max(best, candidates[part]);
    }
    best = BlockReduce(reduction).Reduce(best, cuda::maximum<>{});
    __shared__ int index;
    if (thread == 0)
    {
        index = static_cast<int>(UINT32_MAX - static_cast<uint32_t>(best));
        token[0] = index;
        if (nextToken != nullptr)
        {
            nextToken[0] = index;
        }
    }
    if (nextLatent != nullptr)
    {
        __syncthreads();
        for (int i = thread; i < kMarkovWidth; i += kThreads)
        {
            nextLatent[i] = embeddings[index * kMarkovWidth + i];
        }
    }
}

} // namespace

void initializeMarkovChain(__nv_bfloat16 const* embeddings, int64_t const* bonus, int vocab, int hops,
    __nv_bfloat16* latent, int* arrivals, int32_t* nextTokens, cudaStream_t stream)
{
    initialize<<<1, kMarkovWidth, 0, stream>>>(embeddings, bonus, vocab, hops, latent, arrivals, nextTokens);
}

void launchMarkovHop(__nv_bfloat16 const* base, __nv_bfloat16 const* bias, __nv_bfloat16 const* embeddings, int vocab,
    unsigned long long* candidates, int* arrivals, int32_t* token, int32_t* nextToken, __nv_bfloat16* nextLatent,
    cudaStream_t stream)
{
    int const parts = (vocab + kColumnsPerBlock - 1) / kColumnsPerBlock;
    markovHop<<<parts, kThreads, 0, stream>>>(reinterpret_cast<uint4 const*>(base),
        reinterpret_cast<uint4 const*>(bias), embeddings, vocab, candidates, arrivals, token, nextToken, nextLatent);
}

} // namespace tensorrt_llm::kernels::dspark
