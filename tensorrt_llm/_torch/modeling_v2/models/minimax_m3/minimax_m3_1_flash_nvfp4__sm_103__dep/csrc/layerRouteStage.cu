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

// MiniMax-M3 route staging for MegaMoE: sigmoid + bias, top-k, renormalise and scale, written as int64 ids and FP32
// weights straight into the launch bucket's staging rows, with the padding contract (-1 / 0) for rows past the
// forward's live-row count and for the bucket's tail. The routing math is TensorRT-LLM's: the code between the
// VERBATIM markers is cpp/tensorrt_llm/kernels/moeTopKFuncs.cuh and noAuxTcKernels.cu (deepseek_v3_topk_block,
// non-group path), with the index type (int64), the output row strides and the expert -> slot translation of the ids
// written as the only edits. It is compiled without fast math, as noaux_tc_op is, so the bytes match it.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/layerRouteStage.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda_fp16.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Dep
{
namespace
{

namespace reduce_topk
{
namespace cg = cooperative_groups;
static constexpr int kWARP_SIZE = 32;
// Only 2-byte types take the redux branch: float's TypeCmp is 8 bytes and always takes cg::reduce.
static constexpr bool kTLLM_GEN_HAS_FAST_REDUX = false;

// ===== VERBATIM (moeTopKFuncs.cuh) =====
template <typename T_>
struct TopKRedType
{
    using T = T_;
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, int>,
        "Top K reduction only implemented for int, float, float16");

    using TypeCmp = std::conditional_t<sizeof(T) == 4, uint64_t, uint32_t>;
    using IdxT = std::conditional_t<sizeof(T) == 4, int32_t, int16_t>;

    static constexpr int kMoveBits = (sizeof(T) == 4) ? 32 : 16;
    static constexpr int kMaxIdx = 65535;
    TypeCmp compValIdx;

    static __host__ __device__ inline TypeCmp makeCmpVal(T val, int32_t idx = 0)
    {
        auto valueBits = cub::Traits<T>::TwiddleIn(reinterpret_cast<typename cub::Traits<T>::UnsignedBits&>(val));
        TypeCmp compactTmp = valueBits;
        compactTmp = (compactTmp << kMoveBits) | (0xFFFF & (kMaxIdx - idx));
        // Use 65535 minus idx to give higher priority to elements with smaller indices.
        return compactTmp;
    }

    static __host__ __device__ void unpack(T& value, int32_t& index, TypeCmp cmp)
    {
        index = kMaxIdx - static_cast<int32_t>((cmp & 0xFFFF));

        auto compactTmp = cmp >> kMoveBits;
        auto valueBits
            = cub::Traits<T>::TwiddleOut(reinterpret_cast<typename cub::Traits<T>::UnsignedBits&>(compactTmp));
        value = reinterpret_cast<T&>(valueBits);
    }

    __host__ __device__ TopKRedType() = default;

    __host__ __device__ TopKRedType(T val, int32_t idx)
        : compValIdx(makeCmpVal(val, idx))
    {
    }

    __host__ __device__ operator TypeCmp() const noexcept
    {
        return compValIdx;
    }

    __device__ inline TypeCmp reduce(cg::thread_block_tile<kWARP_SIZE> const& warp)
    {
        if constexpr (!kTLLM_GEN_HAS_FAST_REDUX || sizeof(TypeCmp) == 8)
        {
            return cg::reduce(warp, compValIdx, cg::greater<TypeCmp>{});
        }
        else
        {
            TypeCmp result;
            asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(result) : "r"(compValIdx));
            return result;
        }
    }
};

#define TOPK_SWAP(I, J)                                                                                                \
    {                                                                                                                  \
        auto pairMin = min(topK[I].compValIdx, topK[J].compValIdx);                                                    \
        auto pairMax = max(topK[I].compValIdx, topK[J].compValIdx);                                                    \
        topK[I].compValIdx = pairMax;                                                                                  \
        topK[J].compValIdx = pairMin;                                                                                  \
    }

template <int N>
struct IsPowerOf2
{
    static constexpr bool value = (N > 0) && ((N & (N - 1)) == 0);
};

template <int N, typename RedType>
struct Sort
{
    static_assert(N > 0 && N <= 32, "Sort supports N in [1, 32]");

    static __device__ void run(RedType* topK)
    {
        if constexpr (IsPowerOf2<N>::value)
        {
#pragma unroll
            for (int k = 2; k <= N; k *= 2)
            {
#pragma unroll
                for (int j = k / 2; j > 0; j /= 2)
                {
#pragma unroll
                    for (int i = 0; i < N; ++i)
                    {
                        int ixj = i ^ j;
                        if (ixj > i)
                        {
                            if ((i & k) == 0)
                            {
                                if (topK[i].compValIdx < topK[ixj].compValIdx)
                                {
                                    auto tmp = topK[i].compValIdx;
                                    topK[i].compValIdx = topK[ixj].compValIdx;
                                    topK[ixj].compValIdx = tmp;
                                }
                            }
                            else
                            {
                                if (topK[i].compValIdx > topK[ixj].compValIdx)
                                {
                                    auto tmp = topK[i].compValIdx;
                                    topK[i].compValIdx = topK[ixj].compValIdx;
                                    topK[ixj].compValIdx = tmp;
                                }
                            }
                        }
                    }
                }
            }
        }
        else
        {
#pragma unroll
            for (int pass = 0; pass < N; ++pass)
            {
#pragma unroll
                for (int i = 0; i < N - 1; i += 2)
                {
                    TOPK_SWAP(i, i + 1);
                }
#pragma unroll
                for (int i = 1; i < N - 1; i += 2)
                {
                    TOPK_SWAP(i, i + 1);
                }
            }
        }
    }
};

template <typename RedType>
struct Sort<1, RedType>
{
    static __device__ void run(RedType* topK) {}
};

template <typename RedType>
struct Sort<2, RedType>
{
    static __device__ void run(RedType* topK)
    {
        TOPK_SWAP(0, 1);
    }
};

template <typename RedType>
struct Sort<3, RedType>
{
    static __device__ void run(RedType* topK)
    {
        TOPK_SWAP(0, 1);
        TOPK_SWAP(1, 2);
        TOPK_SWAP(0, 1);
    }
};

template <typename RedType>
struct Sort<4, RedType>
{
    static __device__ void run(RedType* topK)
    {
        TOPK_SWAP(0, 2);
        TOPK_SWAP(1, 3);
        TOPK_SWAP(0, 1);
        TOPK_SWAP(2, 3);
        TOPK_SWAP(1, 2);
    }
};

template <int K, typename Type, int N>
__forceinline__ __device__ void reduceTopK(cg::thread_block_tile<kWARP_SIZE> const& warp, Type (&out)[K],
    int32_t (&outIdx)[K], Type (&value)[N], int32_t (&idx)[N], Type const minValue, int actualK = K)
{
    static_assert(K > 0, "Top K must have K > 0");
    static_assert(K <= kWARP_SIZE, "Top K must have K <= kWARP_SIZE");
    static_assert(N > 0, "Top K must have N > 0");
    static_assert(N <= 32, "Only support candidates number less than or equal to 32*32=1024");
    using RedType = TopKRedType<Type>;
    RedType topK[N];
#pragma unroll
    for (int nn = 0; nn < N; ++nn)
    {
        topK[nn] = RedType{value[nn], idx[nn]};
    }

    Sort<N, RedType>::run(topK);

    typename RedType::TypeCmp packedMax{};
    for (int kk = 0; kk < actualK; ++kk)
    {
        bool update = kk > 0 && packedMax == topK[0].compValIdx;
#pragma unroll
        for (int nn = 0; nn < N; ++nn)
        {
            topK[nn] = update && nn == N - 1 ? RedType{minValue, idx[nn]} : update ? topK[nn + 1] : topK[nn];
        }
        packedMax = topK[0].reduce(warp);
        RedType::unpack(out[kk], outIdx[kk], packedMax);
    }
};

#undef TOPK_SWAP
// ===== END VERBATIM (moeTopKFuncs.cuh) =====
} // namespace reduce_topk

namespace cg = cooperative_groups;
static constexpr int WARP_SIZE = 32;

// ===== VERBATIM (noAuxTcKernels.cu) =====
static __device__ inline float sigmoid_accurate(float x)
{
    return 0.5f * tanhf(0.5f * x) + 0.5f;
}

// ===== END VERBATIM =====

// deepseek_v3_topk_block<InputT, BiasT, OutputT, IdxT, MaxNumExperts, UseGroups = false, MaxNumTopExperts>, non-group
// branch VERBATIM except: output row strides (valuesRowStride / indicesRowStride instead of topk), IdxT = int64_t,
// with MapSlots, the id written is slotOfExpert[expert] (an expert placement's slot; selection and weights unchanged).
template <typename InputT, typename BiasT, typename OutputT, typename IdxT, int MaxNumExperts, int MaxNumTopExperts,
    bool MapSlots>
__device__ __forceinline__ void topk_block_strided(InputT* scores, OutputT* topkValues, IdxT* topkIndices,
    BiasT* routingBias, int64_t const topk, int64_t const numExperts, double const routedScalingFactor,
    int64_t tokenIdx, int64_t const valuesRowStride, int64_t const indicesRowStride, int32_t const* slotOfExpert)
{
    __shared__ float __attribute((aligned(128))) smemScoreSigmoid[MaxNumExperts];
    __shared__ float __attribute((aligned(128))) smemScoreBias[MaxNumExperts];

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<WARP_SIZE>(block);

    int32_t laneIdx = threadIdx.x % WARP_SIZE;
    int32_t warpIdx = __shfl_sync(0xffffffff, threadIdx.x / WARP_SIZE, 0);

    static constexpr float invalidScoreFloat = float{-INFINITY};

    topkValues += tokenIdx * valuesRowStride;
    topkIndices += tokenIdx * indicesRowStride;

    for (int e = threadIdx.x; e < numExperts; e += blockDim.x)
    {
        auto scoreIdx = tokenIdx * static_cast<int64_t>(numExperts) + e;
        auto biasVal = static_cast<float>(routingBias[e]);
        float score = static_cast<float>(scores[scoreIdx]);
        auto scoreSigmoid = sigmoid_accurate(score);
        smemScoreSigmoid[e] = scoreSigmoid;
        smemScoreBias[e] = scoreSigmoid + biasVal;
    }

    __syncthreads();

    float topScores[MaxNumTopExperts];
    int32_t topExperts[MaxNumTopExperts];

    if (warpIdx == 0)
    {
        constexpr int NumChunks = (MaxNumExperts + WARP_SIZE - 1) / WARP_SIZE;
        float localScores[NumChunks];
        int32_t localIdx[NumChunks];
#pragma unroll
        for (int ii = 0; ii < NumChunks; ++ii)
        {
            auto expertIdx = ii * WARP_SIZE + laneIdx;
            localIdx[ii] = expertIdx;
            localScores[ii] = expertIdx < numExperts ? smemScoreBias[expertIdx] : invalidScoreFloat;
        }
        reduce_topk::reduceTopK(warp, topScores, topExperts, localScores, localIdx,
            /* minValue */ invalidScoreFloat, topk);

        int32_t expertIdx = laneIdx < topk ? topExperts[laneIdx] : MaxNumExperts - 1;
        float scoreNorm = laneIdx < topk ? smemScoreSigmoid[expertIdx] : 0.F;
        auto redNorm = cg::reduce(warp, scoreNorm, cg::plus<float>{});
        auto finalScore = static_cast<OutputT>(scoreNorm * routedScalingFactor / (redNorm + 1e-20));
        if (laneIdx < topk)
        {
            topkValues[laneIdx] = static_cast<OutputT>(finalScore);
            topkIndices[laneIdx] = MapSlots ? slotOfExpert[expertIdx] : expertIdx;
        }
    }
}

// The live rows of a launch over numTokens rows under the forward's live-row word (bits 0-15: real requests R, bits
// 16-31: requests P): none when P is 0, all when R >= P or P does not divide numTokens, else numTokens / P * R
// (live_rows.live_row_count).
__device__ __forceinline__ int64_t m31_live_rows(int32_t const word, int64_t const numTokens)
{
    int64_t const real = static_cast<int64_t>(static_cast<uint32_t>(word) & 0xFFFFu);
    int64_t const requests = static_cast<int64_t>((static_cast<uint32_t>(word) >> 16) & 0xFFFFu);
    if (requests == 0)
    {
        return 0;
    }
    if (real < requests && numTokens % requests == 0)
    {
        return numTokens / requests * real;
    }
    return numTokens;
}

// One CTA per staging row: rows below the live count route (the TRT-LLM block function), rows in [live, numRows) get
// the MegaMoE padding contract (ids -1, weights 0). liveWord == nullptr: every one of the numTokens rows is live.
// MapSlots: as m31_route_stage_kernel, the live rows write slotOfExpert[expert]; the padding contract's -1 is written
// as is, never mapped.
template <int MaxNumExperts, int MaxNumTopExperts, bool MapSlots>
__global__ void m31_route_stage_live_kernel(float* scores, float* topkValues, int64_t* topkIndices, float* routingBias,
    int64_t const numTokens, int64_t const numRows, int64_t const topk, int64_t const numExperts,
    double const routedScalingFactor, int64_t const valuesRowStride, int64_t const indicesRowStride,
    int32_t const* liveWord, int32_t const* slotOfExpert)
{
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    int64_t const row = blockIdx.x;
    int64_t const live = liveWord == nullptr ? numTokens : m31_live_rows(*liveWord, numTokens);
    if (row < live)
    {
        topk_block_strided<float, float, float, int64_t, MaxNumExperts, MaxNumTopExperts, MapSlots>(scores, topkValues,
            topkIndices, routingBias, topk, numExperts, routedScalingFactor, row, valuesRowStride, indicesRowStride,
            slotOfExpert);
    }
    else if (row < numRows)
    {
        for (int k = threadIdx.x; k < topk; k += blockDim.x)
        {
            topkIndices[row * indicesRowStride + k] = -1;
            topkValues[row * valuesRowStride + k] = 0.f;
        }
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

} // namespace

cudaError_t invokeRouteStage(float const* scores, float const* bias, int64_t* idxOut, float* valOut, int64_t numTokens,
    int64_t numRows, int64_t topk, int64_t numExperts, double routedScalingFactor, int64_t valuesRowStride,
    int64_t indicesRowStride, int32_t const* liveWord, int32_t const* slotOfExpert, bool enablePdl, cudaStream_t stream)
{
    if (numRows == 0)
    {
        return cudaSuccess;
    }
    cudaLaunchConfig_t config;
    config.gridDim = static_cast<unsigned int>(numRows);
    config.blockDim = 128;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = enablePdl;
    config.numAttrs = 1;
    config.attrs = attrs;
    auto kernel = slotOfExpert != nullptr
        ? &m31_route_stage_live_kernel<kRouteStageMaxExperts, kRouteStageMaxTopK, true>
        : &m31_route_stage_live_kernel<kRouteStageMaxExperts, kRouteStageMaxTopK, false>;
    return cudaLaunchKernelEx(&config, kernel, const_cast<float*>(scores), valOut, idxOut, const_cast<float*>(bias),
        numTokens, numRows, topk, numExperts, routedScalingFactor, valuesRowStride, indicesRowStride, liveWord,
        slotOfExpert);
}

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
