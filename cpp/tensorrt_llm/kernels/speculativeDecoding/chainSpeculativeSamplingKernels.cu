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

#include "chainSpeculativeSamplingKernels.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/fusedSampling/fusedSamplingKernels.h"

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <curand_kernel.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::speculative_decoding
{

namespace
{

constexpr int32_t kBlockSize = 1024;

//! The request shape the cluster kernel serves: one request, five draft tokens, the DeepSeek-V3/V4 vocabulary.
constexpr int32_t kClusterDraftTokens = 5;
constexpr int32_t kClusterVocabSize = 129280;
constexpr int32_t kClusterSize = 8;
constexpr int32_t kClusterVecSize = 4;
constexpr int32_t kClusterTileSize = kBlockSize * kClusterVecSize;
constexpr int32_t kClusterTiles = (kClusterVocabSize + kClusterTileSize - 1) / kClusterTileSize;
//! Each cluster CTA repeats the sums of this many single-CTA threads.
constexpr int32_t kClusterChains = kBlockSize / kClusterSize;
//! The target and residual float4 of each of a CTA's chains in every tile.
constexpr int32_t kClusterStripeBytes = 2 * kClusterTiles * kClusterChains * static_cast<int32_t>(sizeof(float4));

struct Float2SumOp
{
    __device__ __forceinline__ float2 operator()(float2 a, float2 b) const
    {
        return make_float2(a.x + b.x, a.y + b.y);
    }
};

struct MaxOp
{
    __device__ __forceinline__ int32_t operator()(int32_t a, int32_t b) const
    {
        return a > b ? a : b;
    }
};

template <int32_t VEC_SIZE>
__device__ __forceinline__ void loadProbs(float const* row, uint32_t base, uint32_t vocabSize, float (&out)[VEC_SIZE])
{
    if constexpr (VEC_SIZE == 4)
    {
        if (base + VEC_SIZE <= vocabSize)
        {
            float4 const v = *reinterpret_cast<float4 const*>(row + base);
            out[0] = v.x;
            out[1] = v.y;
            out[2] = v.z;
            out[3] = v.w;
            return;
        }
    }
#pragma unroll
    for (int32_t j = 0; j < VEC_SIZE; ++j)
    {
        out[j] = base + j < vocabSize ? row[base + j] : 0.0f;
    }
}

//! One draft position's distribution: the row at `probs`, or without one a point mass at
//! `onehot` (all zeros for an `onehot` outside the vocabulary).
struct DraftRow
{
    float const* probs;
    int64_t onehot;

    template <int32_t VEC_SIZE>
    __device__ __forceinline__ void load(uint32_t base, uint32_t vocabSize, float (&out)[VEC_SIZE]) const
    {
        if (probs != nullptr)
        {
            loadProbs<VEC_SIZE>(probs, base, vocabSize, out);
            return;
        }
#pragma unroll
        for (int32_t j = 0; j < VEC_SIZE; ++j)
        {
            out[j] = base + j < vocabSize && static_cast<int64_t>(base + j) == onehot ? 1.0f : 0.0f;
        }
    }

    __device__ __forceinline__ float at(int32_t token, uint32_t vocabSize) const
    {
        if (probs != nullptr)
        {
            return probs[token];
        }
        return token >= 0 && static_cast<uint32_t>(token) < vocabSize && token == onehot ? 1.0f : 0.0f;
    }
};

//! Request `row`'s draft distribution at position `i`: its dense row, or with slots its slot row
//! (zeros for a slot out of range) or, at or past its proposal length, a point mass at its token.
template <bool SLOTS>
__device__ __forceinline__ DraftRow draftRow(ChainSpeculativeSamplingParams const& params, int64_t row, int32_t i)
{
    int32_t const numDraft = params.numDraftTokens;
    if constexpr (SLOTS)
    {
        if (params.draftProbLens != nullptr && i >= params.draftProbLens[row])
        {
            return {nullptr, params.draftTokenIds[row * numDraft + i]};
        }
        int64_t const slot = params.draftSlots[row];
        if (slot < 0 || slot >= params.numSlots)
        {
            return {nullptr, -1};
        }
        return {params.draftProbs + slot * params.draftSlotStride + i * params.draftRowStride, -1};
    }
    else
    {
        return {params.draftProbs + (row * numDraft + i) * static_cast<uint32_t>(params.vocabSize), -1};
    }
}

//! The distribution a request resamples from: max(0, target - draft) at the first rejected
//! position, or the target itself when every draft token was accepted or when the residual has
//! no mass (targetOnly).
template <int32_t VEC_SIZE>
__device__ __forceinline__ void loadResidual(float const* target, DraftRow const& draft, bool targetOnly, uint32_t base,
    uint32_t vocabSize, float (&out)[VEC_SIZE])
{
    loadProbs<VEC_SIZE>(target, base, vocabSize, out);
    if (targetOnly)
    {
        return;
    }
    float d[VEC_SIZE];
    draft.load<VEC_SIZE>(base, vocabSize, d);
#pragma unroll
    for (int32_t j = 0; j < VEC_SIZE; ++j)
    {
        out[j] = fmaxf(out[j] - d[j], 0.0f);
    }
}

template <int32_t BLOCK_SIZE, int32_t VEC_SIZE, bool SLOTS>
__global__ void __launch_bounds__(BLOCK_SIZE) chainSpeculativeSamplingKernel(ChainSpeculativeSamplingParams params)
{
    using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
    using BlockReducePair = cub::BlockReduce<float2, BLOCK_SIZE>;
    using BlockReduceInt = cub::BlockReduce<int32_t, BLOCK_SIZE>;
    using BlockScan = cub::BlockScan<float, BLOCK_SIZE>;

    __shared__ union
    {
        typename BlockReduce::TempStorage reduce;
        typename BlockReducePair::TempStorage reducePair;
        typename BlockReduceInt::TempStorage reduceInt;
        typename BlockScan::TempStorage scan;
    } tempStorage;

    __shared__ int32_t sPos;
    __shared__ float sU;
    __shared__ bool sTargetOnly;
    __shared__ float sTotal;
    __shared__ float sTileSum[2];
    __shared__ int32_t sWinner;
    __shared__ int32_t sLastValid;

    int64_t const row = blockIdx.x;
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const numDraft = params.numDraftTokens;
    uint32_t const vocabSize = static_cast<uint32_t>(params.vocabSize);
    int32_t* outTokens = params.outputTokenIds + row * (numDraft + 1);

    if (tid == 0)
    {
        curandStatePhilox4_32_10_t state;
        curand_init(static_cast<uint64_t>(params.seed[row]),
            kPerRowSubsequenceBase | static_cast<uint64_t>(params.offset[row]), 0, &state);
        int32_t pos = numDraft;
        for (int32_t i = 0; i < numDraft; ++i)
        {
            int32_t const token = params.draftTokenIds[row * numDraft + i];
            float const pTarget = params.targetProbs[(row * (numDraft + 1) + i) * vocabSize + token];
            float const pDraft = draftRow<SLOTS>(params, row, i).at(token, vocabSize);
            // curand_uniform can return exactly 1.0f, which would reject a
            // draft whose acceptance probability min(1, pTarget / pDraft) is 1.
            // Consume the draw either way so the stream does not shift.
            float const u = curand_uniform(&state);
            if ((pDraft > 0.0f && pTarget >= pDraft) || u * pDraft < pTarget)
            {
                outTokens[i] = token;
            }
            else
            {
                pos = i;
                break;
            }
        }
        sPos = pos;
        // curand_uniform is in (0, 1]; the inverse-CDF search below wants [0, 1).
        sU = 1.0f - curand_uniform(&state);
        sWinner = static_cast<int32_t>(vocabSize);
    }
    __syncthreads();

    int32_t const pos = sPos;
    float const* target = params.targetProbs + (row * (numDraft + 1) + pos) * vocabSize;
    bool const hasDraft = pos < numDraft;
    DraftRow const draft = hasDraft ? draftRow<SLOTS>(params, row, pos) : DraftRow{nullptr, -1};
    uint32_t const tileSize = BLOCK_SIZE * VEC_SIZE;

    // x: target mass, y: residual mass.
    float2 sums = make_float2(0.0f, 0.0f);
    for (uint32_t base = tid * VEC_SIZE; base < vocabSize; base += tileSize)
    {
        float t[VEC_SIZE];
        loadProbs<VEC_SIZE>(target, base, vocabSize, t);
        float d[VEC_SIZE] = {};
        if (hasDraft)
        {
            draft.load<VEC_SIZE>(base, vocabSize, d);
        }
#pragma unroll
        for (int32_t j = 0; j < VEC_SIZE; ++j)
        {
            sums.x += t[j];
            sums.y += fmaxf(t[j] - d[j], 0.0f);
        }
    }
    float2 const blockSums = BlockReducePair(tempStorage.reducePair).Reduce(sums, Float2SumOp{});
    if (tid == 0)
    {
        sTargetOnly = !hasDraft || !(blockSums.y > 0.0f);
        sTotal = sTargetOnly ? blockSums.x : blockSums.y;
    }
    __syncthreads();

    // Inverse-CDF search: every tile is only summed, and the one tile the threshold falls in is
    // scanned to find the token.
    bool const targetOnly = sTargetOnly;
    float const threshold = sU * sTotal;
    float prefix = 0.0f;
    int32_t localLastValid = -1;
    int32_t parity = 0;
    for (uint32_t tileBase = 0; tileBase < vocabSize; tileBase += tileSize, parity ^= 1)
    {
        uint32_t const base = tileBase + tid * VEC_SIZE;
        float value[VEC_SIZE];
        loadResidual<VEC_SIZE>(target, draft, targetOnly, base, vocabSize, value);
#pragma unroll
        for (int32_t j = 0; j < VEC_SIZE; ++j)
        {
            if (value[j] > 0.0f)
            {
                localLastValid = static_cast<int32_t>(base + j);
            }
        }
        float const tileSum = BlockReduce(tempStorage.reduce).Sum(value);
        if (tid == 0)
        {
            sTileSum[parity] = tileSum;
        }
        __syncthreads();
        if (prefix + sTileSum[parity] > threshold)
        {
            float inclusive[VEC_SIZE];
            BlockScan(tempStorage.scan).InclusiveSum(value, inclusive);
#pragma unroll
            for (int32_t j = 0; j < VEC_SIZE; ++j)
            {
                if (value[j] > 0.0f && prefix + inclusive[j] > threshold)
                {
                    atomicMin(&sWinner, static_cast<int32_t>(base + j));
                    break;
                }
            }
            __syncthreads();
            break;
        }
        prefix += sTileSum[parity];
    }

    if (sWinner == static_cast<int32_t>(vocabSize))
    {
        // Float rounding can leave the summed prefix just short of the threshold; the last
        // token with mass is then the one the threshold falls on.
        int32_t const lastValid = BlockReduceInt(tempStorage.reduceInt).Reduce(localLastValid, MaxOp{});
        if (tid == 0)
        {
            sLastValid = lastValid;
        }
    }

    if (tid == 0)
    {
        int32_t const token = sWinner < static_cast<int32_t>(vocabSize) ? sWinner : max(sLastValid, 0);
        outTokens[pos] = token;
        for (int32_t i = pos + 1; i <= numDraft; ++i)
        {
            outTokens[i] = -1;
        }
        params.outputNumTokens[row] = pos + 1;
    }
}

//! chainSpeculativeSamplingKernel<kBlockSize, 4> for one request, spread over the CTAs of one cluster. Each CTA
//! reduces whole tiles, and each chain repeats one single-CTA thread's sums in order, so the tokens are identical.
__global__ void __launch_bounds__(kBlockSize, 1)
    chainSpeculativeSamplingClusterKernel(ChainSpeculativeSamplingParams params)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
    using BlockReduce = cub::BlockReduce<float, kBlockSize>;
    using BlockReducePair = cub::BlockReduce<float2, kBlockSize>;
    using BlockReduceInt = cub::BlockReduce<int32_t, kBlockSize>;
    using BlockScan = cub::BlockScan<float, kBlockSize>;

    __shared__ union
    {
        typename BlockReduce::TempStorage reduce;
        typename BlockReducePair::TempStorage reducePair;
        typename BlockReduceInt::TempStorage reduceInt;
        typename BlockScan::TempStorage scan;
    } tempStorage;

    __shared__ int32_t sPos;
    __shared__ float sU;
    __shared__ float2 sChainSums[kBlockSize];
    __shared__ float2 sTileSums[kClusterTiles];
    __shared__ bool sTargetOnly;
    __shared__ float sThreshold;
    __shared__ float sPrefix;
    __shared__ int32_t sTile;
    __shared__ int32_t sWinner;
    extern __shared__ __align__(16) unsigned char sStripe[];

    auto const cluster = cooperative_groups::this_cluster();
    int32_t const rank = static_cast<int32_t>(blockIdx.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t* const outTokens = params.outputTokenIds;

    if (rank == 0 && tid == 0)
    {
        curandStatePhilox4_32_10_t state;
        curand_init(static_cast<uint64_t>(params.seed[0]),
            kPerRowSubsequenceBase | static_cast<uint64_t>(params.offset[0]), 0, &state);
        int32_t pos = kClusterDraftTokens;
#pragma unroll
        for (int32_t i = 0; i < kClusterDraftTokens; ++i)
        {
            int32_t const token = params.draftTokenIds[i];
            float const pTarget = params.targetProbs[i * kClusterVocabSize + token];
            float const pDraft = params.draftProbs[i * kClusterVocabSize + token];
            // The acceptance test and draws of chainSpeculativeSamplingKernel.
            float const u = curand_uniform(&state);
            if ((pDraft > 0.0F && pTarget >= pDraft) || u * pDraft < pTarget)
            {
                outTokens[i] = token;
            }
            else
            {
                pos = i;
                break;
            }
        }
        sU = 1.0F - curand_uniform(&state);
        sPos = pos;
        sWinner = kClusterVocabSize;
    }
    // Every CTA of the cluster is resident before any distributed shared memory access.
    cluster.sync();
    int32_t const pos = *cluster.map_shared_rank(&sPos, 0);
    float const* target = params.targetProbs + pos * kClusterVocabSize;
    float const* draft = pos < kClusterDraftTokens ? params.draftProbs + pos * kClusterVocabSize : nullptr;
    DraftRow const denseDraft{draft, -1};

    // The tile sums go to CTA 0. Each thread's values go to the CTA that owns its chain.
    float2* const rootTileSums = cluster.map_shared_rank(sTileSums, 0);
    float4* const localStripe = reinterpret_cast<float4*>(sStripe);
    float4* const ownerStripe = cluster.map_shared_rank(localStripe, tid / kClusterChains);
    int32_t const lane = tid % kClusterChains;
#pragma unroll 1
    for (int32_t tile = rank; tile < kClusterTiles; tile += kClusterSize)
    {
        uint32_t const base = tile * kClusterTileSize + tid * kClusterVecSize;
        float t[kClusterVecSize];
        float d[kClusterVecSize] = {};
        float r[kClusterVecSize];
        loadProbs<kClusterVecSize>(target, base, kClusterVocabSize, t);
        if (draft != nullptr)
        {
            loadProbs<kClusterVecSize>(draft, base, kClusterVocabSize, d);
        }
#pragma unroll
        for (int32_t j = 0; j < kClusterVecSize; ++j)
        {
            r[j] = fmaxf(t[j] - d[j], 0.0F);
        }
        int32_t const slot = tile * kClusterChains + lane;
        ownerStripe[slot] = make_float4(t[0], t[1], t[2], t[3]);
        ownerStripe[slot + kClusterTiles * kClusterChains] = make_float4(r[0], r[1], r[2], r[3]);
        float const targetSum = BlockReduce(tempStorage.reduce).Sum(t);
        __syncthreads();
        float residualSum = 0.0F;
        if (draft != nullptr)
        {
            residualSum = BlockReduce(tempStorage.reduce).Sum(r);
            __syncthreads();
        }
        if (tid == 0)
        {
            rootTileSums[tile] = make_float2(targetSum, residualSum);
        }
    }
    cluster.sync();

    // Chain c adds single-CTA thread c's target (x) and residual (y) values in that thread's order.
    if (tid < kClusterChains)
    {
        int32_t const chain = rank * kClusterChains + tid;
        float2 sums = make_float2(0.0F, 0.0F);
#pragma unroll 4
        for (int32_t tile = 0; tile < kClusterTiles; ++tile)
        {
            if (tile * kClusterTileSize + chain * kClusterVecSize < kClusterVocabSize)
            {
                int32_t const slot = tile * kClusterChains + tid;
                float4 const t = localStripe[slot];
                float4 const r = localStripe[slot + kClusterTiles * kClusterChains];
                sums.x += t.x;
                sums.y += r.x;
                sums.x += t.y;
                sums.y += r.y;
                sums.x += t.z;
                sums.y += r.z;
                sums.x += t.w;
                sums.y += r.w;
            }
        }
        cluster.map_shared_rank(sChainSums, 0)[chain] = sums;
    }
    // CTA 0 holds every sum before the other CTAs exit.
    cluster.sync();
    if (rank != 0)
    {
        return;
    }

    float2 const blockSums = BlockReducePair(tempStorage.reducePair).Reduce(sChainSums[tid], Float2SumOp{});
    if (tid == 0)
    {
        bool const targetOnly = draft == nullptr || !(blockSums.y > 0.0F);
        sTargetOnly = targetOnly;
        sThreshold = sU * (targetOnly ? blockSums.x : blockSums.y);
        // The tile search of chainSpeculativeSamplingKernel, over the tile sums.
        float prefix = 0.0F;
        int32_t hit = -1;
#pragma unroll
        for (int32_t tile = 0; tile < kClusterTiles; ++tile)
        {
            float const tileSum = targetOnly ? sTileSums[tile].x : sTileSums[tile].y;
            if (prefix + tileSum > sThreshold)
            {
                hit = tile;
                break;
            }
            prefix += tileSum;
        }
        sTile = hit;
        sPrefix = prefix;
    }
    __syncthreads();

    if (sTile >= 0)
    {
        uint32_t const base = sTile * kClusterTileSize + tid * kClusterVecSize;
        float value[kClusterVecSize];
        float inclusive[kClusterVecSize];
        loadResidual<kClusterVecSize>(target, denseDraft, sTargetOnly, base, kClusterVocabSize, value);
        BlockScan(tempStorage.scan).InclusiveSum(value, inclusive);
#pragma unroll
        for (int32_t j = 0; j < kClusterVecSize; ++j)
        {
            if (value[j] > 0.0F && sPrefix + inclusive[j] > sThreshold)
            {
                atomicMin(&sWinner, static_cast<int32_t>(base + j));
                break;
            }
        }
        __syncthreads();
    }

    if (sWinner == kClusterVocabSize)
    {
        // Float rounding can leave the threshold past the summed prefix; the last token with mass in a visited
        // tile is then the one the threshold falls on.
        int32_t localLastValid = -1;
        int32_t const visited = sTile < 0 ? kClusterTiles : sTile + 1;
        for (int32_t tile = 0; tile < visited; ++tile)
        {
            uint32_t const base = tile * kClusterTileSize + tid * kClusterVecSize;
            float value[kClusterVecSize];
            loadResidual<kClusterVecSize>(target, denseDraft, sTargetOnly, base, kClusterVocabSize, value);
#pragma unroll
            for (int32_t j = 0; j < kClusterVecSize; ++j)
            {
                if (value[j] > 0.0F)
                {
                    localLastValid = static_cast<int32_t>(base + j);
                }
            }
        }
        int32_t const lastValid = BlockReduceInt(tempStorage.reduceInt).Reduce(localLastValid, MaxOp{});
        if (tid == 0)
        {
            sWinner = max(lastValid, 0);
        }
    }

    if (tid == 0)
    {
        outTokens[pos] = sWinner;
        for (int32_t i = pos + 1; i <= kClusterDraftTokens; ++i)
        {
            outTokens[i] = -1;
        }
        params.outputNumTokens[0] = pos + 1;
    }
#endif
}

//! Sets up the cluster kernel on the current device. Returns whether one cluster fits there.
bool configureClusterKernel(cudaLaunchConfig_t const& config)
{
    if (common::getSMVersion() != 103)
    {
        return false;
    }
    cudaFuncAttributes attributes{};
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, chainSpeculativeSamplingClusterKernel));
    if (static_cast<int32_t>(attributes.sharedSizeBytes) + kClusterStripeBytes
        > common::getMaxSharedMemoryPerBlockOptin())
    {
        return false;
    }
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(
        chainSpeculativeSamplingClusterKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kClusterStripeBytes));
    int numClusters = 0;
    TLLM_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&numClusters, chainSpeculativeSamplingClusterKernel, &config));
    return numClusters > 0;
}

//! Whether the cluster kernel runs on the current device. The first call outside a stream capture decides it for
//! the device; a capture before that call keeps the single-CTA kernel.
bool clusterKernelFits(cudaLaunchConfig_t const& config)
{
    static std::mutex mutex;
    static std::unordered_map<int, bool> fitsByDevice;
    std::lock_guard<std::mutex> const lock(mutex);
    int const device = common::getDevice();
    auto it = fitsByDevice.find(device);
    if (it == fitsByDevice.end())
    {
        if (common::isCapturing(config.stream))
        {
            return false;
        }
        it = fitsByDevice.emplace(device, configureClusterKernel(config)).first;
    }
    return it->second;
}

//! Launches the cluster kernel for a request of its shape when it fits the device. Returns whether it launched.
bool tryLaunchClusterKernel(ChainSpeculativeSamplingParams const& params, cudaStream_t stream)
{
    if (params.batchSize != 1 || params.numDraftTokens != kClusterDraftTokens || params.vocabSize != kClusterVocabSize)
    {
        return false;
    }
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = kClusterSize;
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kClusterSize);
    config.blockDim = dim3(kBlockSize);
    config.dynamicSmemBytes = kClusterStripeBytes;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    if (!clusterKernelFits(config))
    {
        return false;
    }
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, chainSpeculativeSamplingClusterKernel, params));
    return true;
}

bool isAligned(void const* ptr, uintptr_t alignment)
{
    return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}

} // namespace

void invokeChainSpeculativeSampling(ChainSpeculativeSamplingParams const& params, cudaStream_t stream)
{
    if (params.batchSize == 0)
    {
        return;
    }
    dim3 const grid(params.batchSize);
    dim3 const block(kBlockSize);
    bool const slots = params.draftSlots != nullptr;
    bool const vectorized = params.vocabSize % 4 == 0 && isAligned(params.targetProbs, sizeof(float4))
        && isAligned(params.draftProbs, sizeof(float4))
        && (!slots || (params.draftSlotStride % 4 == 0 && params.draftRowStride % 4 == 0));
    // The cluster kernel reads dense draft rows only.
    if (vectorized && !slots && tryLaunchClusterKernel(params, stream))
    {
        sync_check_cuda_error(stream);
        return;
    }
    if (vectorized)
    {
        if (slots)
        {
            chainSpeculativeSamplingKernel<kBlockSize, 4, true><<<grid, block, 0, stream>>>(params);
        }
        else
        {
            chainSpeculativeSamplingKernel<kBlockSize, 4, false><<<grid, block, 0, stream>>>(params);
        }
    }
    else if (slots)
    {
        chainSpeculativeSamplingKernel<kBlockSize, 1, true><<<grid, block, 0, stream>>>(params);
    }
    else
    {
        chainSpeculativeSamplingKernel<kBlockSize, 1, false><<<grid, block, 0, stream>>>(params);
    }
    sync_check_cuda_error(stream);
}

} // namespace kernels::speculative_decoding

TRTLLM_NAMESPACE_END
