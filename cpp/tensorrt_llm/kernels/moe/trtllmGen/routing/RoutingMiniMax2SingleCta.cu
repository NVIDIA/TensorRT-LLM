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

#include "RoutingMiniMax2SingleCta.h"

#include "RoutingCustomPolicy.cuh"

#include "tensorrt_llm/common/cudaUtils.h"

#include <cuda_bf16.h>

#include <algorithm>

namespace moe::dev::routing
{
namespace routingMiniMax2SingleCta
{

namespace
{

// The routingCustom kernel parameters of MiniMax2 (SigmoidBias + ScaledSumNormalize) with fp32 logits and bf16
// weights, at this kernel's expert count and top-K.
using ExpertSelect = TopKExpertSelect<SigmoidBiasPreprocess, ScaledSumNormalizePostprocess>;
using Params = routingCustom::KernelParams<float, __nv_bfloat16, kNumExperts, kTopK, ExpertSelect>;

static constexpr int kVecSize = kNumExperts / WarpSize; // candidates per lane, expert = i * 32 + lane
static constexpr int kNumExpertWarps = kNumExperts / WarpSize;
static constexpr int kMaskWords = (kMaxNumTokens + 31) / 32;
static constexpr int kMaxNumThreads = 1024;

static_assert(kNumExperts % WarpSize == 0);
static_assert(kTopK <= WarpSize);
static_assert(kNumExperts <= kMaxNumThreads);

__global__ void __launch_bounds__(kMaxNumThreads) routingMiniMax2SingleCtaKernel(Params params)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // Expert e, token t: bit (t & 31) of word e * kMaskWords + (t >> 5).
    __shared__ uint32_t smemTokenMask[kNumExperts * kMaskWords];
    // (t, k) -> expert.
    __shared__ uint8_t smemExpertOfPair[kMaxNumTokens * kTopK];
    // Exclusive scan of the tile-padded row counts over experts.
    __shared__ int32_t smemRowOffset[kNumExperts];
    __shared__ int32_t smemWarpNumCtas[kNumExpertWarps];
    __shared__ int32_t smemWarpNumRows[kNumExpertWarps];
    // The fp32 routing bias of every expert.
    __shared__ float smemBias[kNumExperts];

    int32_t const tid = threadIdx.x;
    int32_t const numThreads = blockDim.x;
    int32_t const warpIdx = tid / WarpSize;
    int32_t const laneIdx = tid % WarpSize;
    int32_t const numWarps = numThreads / WarpSize;
    int32_t const numTokens = params.mNumTokens;
    int32_t const numTokenWords = (numTokens + 31) >> 5;
    int32_t const paddingLog2 = params.mPaddingLog2;
    auto const& preprocessParams = params.mExpertSelectParams.mPreprocessParams;
    auto const& postprocessParams = params.mExpertSelectParams.mPostprocessParams;

    // Before the PDL wait: the bias is a weight, not an output of the kernel this launch waits on, so its load
    // overlaps the producer of the logits. routingIndicesSmallTokenKernel stages the same bias in shared memory
    // before its wait for this policy pair (BiasCached), and the DeepSeek routing kernel loads its bias there too.
    for (int i = tid; i < kNumExperts * kMaskWords; i += numThreads)
    {
        smemTokenMask[i] = 0u;
    }
    if (tid < kNumExperts)
    {
        smemBias[tid] = static_cast<float const*>(preprocessParams.ptrRoutingBias)[tid];
    }
    __syncthreads();

    if (params.mUsePdl)
    {
        cudaGridDependencySynchronize();
    }

    // Top-K selection and weights: one warp per token. The routingCustom expert selection (TopKExpertSelect with
    // SigmoidBiasPreprocess and ScaledSumNormalizePostprocess) operation for operation, with the bias read from
    // shared memory and the top-K reduction instantiated at kTopK: the same values in the same order, so the same
    // experts, ties included (the lower expert index wins), and the same weight bits.
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<WarpSize>(block);
    float const minScore = float{-INFINITY};
    for (int tokenIdx = warpIdx; tokenIdx < numTokens; tokenIdx += numWarps)
    {
        float const* tokenScores = params.mPtrScores + tokenIdx * kNumExperts;
        float score[kVecSize];
        int32_t idx[kVecSize];
#pragma unroll
        for (int i = 0; i < kVecSize; ++i)
        {
            idx[i] = i * WarpSize + laneIdx;
            score[i] = sigmoid_accurate(tokenScores[idx[i]]) + smemBias[idx[i]];
        }
        float topKScore[kTopK];
        int32_t topKExpertIdx[kTopK];
        topk::reduceTopK(warp, topKScore, topKExpertIdx, score, idx, minScore, kTopK);

        // Lane k < kTopK holds the k-th selection; selecting it by compare keeps the arrays in registers.
        float laneScore = 0.f;
        int32_t expertIdx = 0;
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
        {
            if (laneIdx == k)
            {
                laneScore = topKScore[k];
                expertIdx = topKExpertIdx[k];
            }
        }
        float const sigmoidScore = laneIdx < kTopK ? laneScore - smemBias[expertIdx] : 0.f;
        float const sum = cg::reduce(warp, sigmoidScore, cg::plus<float>());
        if (laneIdx < kTopK)
        {
            if (params.mPtrTopKWeights != nullptr)
            {
                params.mPtrTopKWeights[tokenIdx * kTopK + laneIdx]
                    = __nv_bfloat16{sigmoidScore * postprocessParams.routeScale / (sum + postprocessParams.sumEpsilon)};
            }
            smemExpertOfPair[tokenIdx * kTopK + laneIdx] = static_cast<uint8_t>(expertIdx);
            atomicOr(&smemTokenMask[expertIdx * kMaskWords + (tokenIdx >> 5)], 1u << (tokenIdx & 31));
        }
    }
    __syncthreads();

    // Per-expert counts, CTA counts and offsets: one thread per expert (warps 0 .. kNumExpertWarps - 1).
    int32_t count = 0;
    int32_t numCta = 0;
    int32_t ctaOffsetInWarp = 0;
    int32_t rowOffsetInWarp = 0;
    if (tid < kNumExperts)
    {
        for (int w = 0; w < numTokenWords; ++w)
        {
            count += __popc(smemTokenMask[tid * kMaskWords + w]);
        }
        numCta = divUpLog2<int32_t>(count, paddingLog2);
        int32_t const numRows = mulLog2<int32_t>(numCta, paddingLog2);
        int32_t inclCtas = numCta;
        int32_t inclRows = numRows;
#pragma unroll
        for (int o = 1; o < WarpSize; o <<= 1)
        {
            int32_t const c = __shfl_up_sync(0xffffffffu, inclCtas, o);
            int32_t const r = __shfl_up_sync(0xffffffffu, inclRows, o);
            if (laneIdx >= o)
            {
                inclCtas += c;
                inclRows += r;
            }
        }
        if (laneIdx == WarpSize - 1)
        {
            smemWarpNumCtas[warpIdx] = inclCtas;
            smemWarpNumRows[warpIdx] = inclRows;
        }
        ctaOffsetInWarp = inclCtas - numCta;
        rowOffsetInWarp = inclRows - numRows;
    }
    __syncthreads();

    if (tid < kNumExperts)
    {
        int32_t ctaOffset = ctaOffsetInWarp;
        int32_t rowOffset = rowOffsetInWarp;
        int32_t numNonExitingCtas = 0;
#pragma unroll
        for (int w = 0; w < kNumExpertWarps; ++w)
        {
            int32_t const c = smemWarpNumCtas[w];
            if (w < warpIdx)
            {
                ctaOffset += c;
                rowOffset += smemWarpNumRows[w];
            }
            numNonExitingCtas += c;
        }
        smemRowOffset[tid] = rowOffset;

        // All experts are local, so the local expert index is the expert index.
        int32_t const mnLimit2 = mulLog2<int32_t>(ctaOffset, paddingLog2) + count;
        for (int cta = 0; cta < numCta; ++cta)
        {
            params.mPtrCtaIdxXyToBatchIdx[ctaOffset + cta] = tid;
            int32_t const mnLimit1 = mulLog2<int32_t>(ctaOffset + cta + 1, paddingLog2);
            params.mPtrCtaIdxXyToMnLimit[ctaOffset + cta] = min(mnLimit1, mnLimit2);
            fillPermutedIdxPadding(params.mPtrPermutedIdxToTokenIdx, mnLimit2, mnLimit1);
        }
        if (tid == 0)
        {
            params.mPtrPermutedIdxSize[0] = mulLog2<int32_t>(numNonExitingCtas, paddingLog2);
            params.mPtrNumNonExitingCtas[0] = numNonExitingCtas;
        }
    }
    __syncthreads();

    // Permutation: one (token, k) pair per thread; rows of one expert follow token order.
    int32_t const numPairs = numTokens * kTopK;
    for (int expandedIdx = tid; expandedIdx < numPairs; expandedIdx += numThreads)
    {
        int32_t const tokenIdx = expandedIdx / kTopK;
        int32_t const expertIdx = smemExpertOfPair[expandedIdx];
        uint32_t const* mask = &smemTokenMask[expertIdx * kMaskWords];
        int32_t const tokenWord = tokenIdx >> 5;
        int32_t rank = 0;
        for (int w = 0; w < tokenWord; ++w)
        {
            rank += __popc(mask[w]);
        }
        rank += __popc(mask[tokenWord] & ((1u << (tokenIdx & 31)) - 1u));
        int32_t const permutedIdx = smemRowOffset[expertIdx] + rank;
        if (params.mPtrExpandedIdxToPermutedIdx != nullptr)
        {
            params.mPtrExpandedIdxToPermutedIdx[expandedIdx] = permutedIdx;
        }
        if (params.mPtrPermutedIdxToExpandedIdx != nullptr)
        {
            params.mPtrPermutedIdxToExpandedIdx[permutedIdx] = expandedIdx;
        }
        if (params.mPtrPermutedIdxToTokenIdx != nullptr)
        {
            params.mPtrPermutedIdxToTokenIdx[permutedIdx] = tokenIdx;
        }
    }

    // After this thread's last global write, as in the routingCustom kernels.
    if (params.mUsePdl)
    {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

// Queried on every call: the current device can change between calls of one process.
bool isSupportedDevice()
{
    int const sm = tensorrt_llm::common::getSMVersion();
    return sm == 100 || sm == 103;
}

bool isSupportedCall(routingCustom::Data const& data, int32_t numFusedSharedExpert, int32_t nGroup)
{
    return data.mNumTokens >= kMinNumTokens && data.mNumTokens <= kMaxNumTokens
        && data.mPreprocessType == RoutingPreprocessType::SigmoidBias
        && data.mPostprocessType == RoutingPostprocessType::ScaledSumNormalize && data.mDtypeInput == tg::Dtype::Fp32
        && data.mDtypeBias == tg::Dtype::Fp32 && data.mDtypeOutput == tg::Dtype::Bfloat16
        && data.mNumExperts == kNumExperts && data.mTopK == kTopK && numFusedSharedExpert == 0 && nGroup <= 1
        && data.mLocalExpertsStartIdx == 0 && data.mLocalExpertsStrideLog2 == 0 && data.mNumLocalExperts == kNumExperts
        && data.mPtrTopKIds == nullptr && data.mPtrScores != nullptr && data.mPtrRoutingBias != nullptr
        && data.mPaddingLog2 > 0 && (1 << data.mPaddingLog2) == data.mTileTokensDim
        && data.mPtrPermutedIdxSize != nullptr && data.mPtrCtaIdxXyToBatchIdx != nullptr
        && data.mPtrCtaIdxXyToMnLimit != nullptr && data.mPtrNumNonExitingCtas != nullptr;
}

} // namespace

bool run(routingCustom::Data const& data, int32_t numFusedSharedExpert, int32_t nGroup, cudaStream_t stream)
{
    if (!isSupportedCall(data, numFusedSharedExpert, nGroup) || !isSupportedDevice())
    {
        return false;
    }

    Params const params = Params::setKernelParams(data);

    int32_t const numThreads = std::min(std::max(data.mNumTokens * WarpSize, kNumExperts), kMaxNumThreads);

    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1, 1, 1);
    config.blockDim = dim3(numThreads, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = int(data.mUsePdl);
    config.attrs = attrs;
    config.numAttrs = 1;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, routingMiniMax2SingleCtaKernel, params));
    return true;
}

} // namespace routingMiniMax2SingleCta
} // namespace moe::dev::routing
