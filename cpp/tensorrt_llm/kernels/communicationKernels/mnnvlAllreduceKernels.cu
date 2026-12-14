/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
#include "mnnvlAllreduceKernels.h"
#include "tensorrt_llm/common/config.h"
#include <algorithm>
#include <atomic>
#include <cooperative_groups.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "tensorrt_llm/common/cudaTypeUtils.cuh"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/dataType.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/lamportUtils.cuh"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/reduceKernelUtils.cuh"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/kernels/quantization.cuh"

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mnnvl
{

using tensorrt_llm::common::isNegZero;
using tensorrt_llm::common::isLamportDirty;
using tensorrt_llm::common::LamportFlags;
using tensorrt_llm::common::cuda_cast;
using tensorrt_llm::common::getMultiProcessorCount;
using tensorrt_llm::common::getDTypeSize;
using tensorrt_llm::common::loadPackedVolatile;

// Guard the helper function used for this kernel.
namespace detail
{
template <typename PackedType, typename T>
union PackedVec
{
    PackedType packed;
    T elements[sizeof(PackedType) / sizeof(T)];

    __device__ PackedVec& operator+=(PackedVec& other)
    {
#pragma unroll
        for (int i = 0; i < sizeof(PackedType) / sizeof(T); i++)
        {
            elements[i] += other.elements[i];
        }
        return *this;
    }

    __device__ PackedVec operator+(PackedVec& other)
    {
        PackedVec result;
#pragma unroll
        for (int i = 0; i < sizeof(PackedType) / sizeof(T); i++)
        {
            result.elements[i] = elements[i] + other.elements[i];
        }
        return result;
    }
};

template <typename PackedType, typename T>
inline __device__ PackedType loadPacked(T* ptr)
{
    return *reinterpret_cast<PackedType*>(ptr);
}

template <typename PackedType, typename T>
inline __device__ const PackedType loadPacked(T const* ptr)
{
    return *reinterpret_cast<PackedType const*>(ptr);
}

template <typename T_IN>
inline __device__ void copyF4(T_IN* dst, T_IN const* src)
{
    float4* dst4 = reinterpret_cast<float4*>(dst);
    float4 const* src4 = reinterpret_cast<float4 const*>(src);
    __pipeline_memcpy_async(dst4, src4, sizeof(float4));
}

uint32_t constexpr kWARP_SIZE = 32U;
uint32_t constexpr kLOG2_WARP_SIZE = 5U;
uint32_t constexpr kLANE_ID_MASK = 0x1f;

template <typename T>
inline __device__ T warpReduceSumPartial(T val)
{
    int laneId = threadIdx.x & kLANE_ID_MASK;
    // We make sure only the last warp will call this function
    int warpSize = blockDim.x - (threadIdx.x & ~(kWARP_SIZE - 1));
    unsigned int active_mask = (1U << warpSize) - 1;

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
    {
        int targetLane = laneId ^ mask;
        auto tmp = __shfl_xor_sync(active_mask, val, mask, kWARP_SIZE);
        val += targetLane < warpSize ? tmp : 0;
    }
    return val;
}

// SYNC:
//  - True: share the sume across all threads
//  - False: only thread 0 get the sum; Other thread's value is undefined.
template <typename T, bool SYNC = false>
inline __device__ T blockReduceSumPartial(T val)
{
    __shared__ T smem[kWARP_SIZE];
    int laneId = threadIdx.x & kLANE_ID_MASK;
    int warpId = threadIdx.x >> kLOG2_WARP_SIZE;
    int warpNum = (blockDim.x + kWARP_SIZE - 1) >> kLOG2_WARP_SIZE; // Ceiling division to include partial warps

    val = (warpId == warpNum - 1) ? warpReduceSumPartial(val) : tensorrt_llm::common::warpReduceSum(val);
    if (laneId == 0)
    {
        smem[warpId] = val;
    }
    __syncthreads();

    if (warpId == 0)
    {
        val = (laneId < warpNum) ? smem[laneId] : (T) 0.f;
        // Need to consider the corner case where we only have one warp and it is partial
        val = (warpNum == 1) ? warpReduceSumPartial(val) : tensorrt_llm::common::warpReduceSum(val);

        if constexpr (SYNC)
        {
            if (laneId == 0)
            {
                smem[warpId] = val;
            }
        }
    }
    if constexpr (SYNC)
    {
        __syncthreads();
        val = smem[0];
    }
    return val;
}

// blockReduceSum in reduceKernelUtils.cuh returns result only on warp0
// So we need a duplicate implementation here where all threads get the result
template <typename T>
inline __device__ T blockReduceSumFull(T val)
{
    __shared__ T smem[kWARP_SIZE];
    int lane_id = threadIdx.x & kLANE_ID_MASK;
    int warp_id = threadIdx.x >> kLOG2_WARP_SIZE;
    int warp_num = blockDim.x >> kLOG2_WARP_SIZE;

    val = tensorrt_llm::common::warpReduceSum(val);
    if (lane_id == 0)
    {
        smem[warp_id] = val;
    }
    __syncthreads();

    val = (lane_id < warp_num) ? smem[lane_id] : (T) 0.f;
    val = tensorrt_llm::common::warpReduceSum(val);

    return val;
}

template <typename T, bool SYNC = false>
inline __device__ T blockReduceSum(T val)
{
    bool hasPartialWarp = (blockDim.x & kLANE_ID_MASK) != 0;
    if (hasPartialWarp)
    {
        return blockReduceSumPartial<T, SYNC>(val);
    }
    else
    {
        return blockReduceSumFull<T>(val);
    }
}

// We have to define this again since the one in mathUtils.h is shadowed by the one from cudaUtils.h, which is a
// host-only function!
template <typename T>
inline __device__ __host__ T divUp(T m, T n)
{
    return (m + n - 1) / n;
}

// Threads whose 16-byte accesses must stay inside one CTA: NVFP4 scale generation pairs two accesses; the FP8 1x128
// block-scale epilogue reduces the amax of a 128-element block over 16 consecutive threads with a width-16 shuffle,
// so a CTA must hold whole 16-thread groups.
inline int getAccessGroupSize(ar_fusion::AllReduceFusionPattern pattern)
{
    if (pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP4Quant
        || pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant)
    {
        return 2;
    }
    if (pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScale
        || pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScaleR128c4
        || pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4)
    {
        return 16;
    }
    return 1;
}

// A helper function to tune the grid configuration for fused oneshot and RMSNorm kernels.
// Return (block_size, cluster_size, loads_per_thread).
template <bool UseCluster>
std::tuple<int, int, int> adjustGridConfig(int numTokens, int dim, int eltsPerThread, int accessGroupSize = 1)
{
    // Step 1: Start from the widest cluster we are willing to launch. The caller can request a no-CGA
    // fallback for multi-load RMSNorm rows, in which case the cluster width stays at one CTA.
    int clusterSize = UseCluster ? 8 : 1;
    int blockSize = 128;
    int threadsNeeded = divUp(dim, eltsPerThread);
    int loadsPerThread = 1;

    blockSize = divUp(threadsNeeded, clusterSize);
    if constexpr (UseCluster)
    {
        // Step 2: Shrink the cluster until the hidden dimension partitions cleanly across CTAs
        // and each CTA contains an integral packed-access group. NVFP4 scale generation uses a
        // two-access group, so it must not straddle a CTA boundary.
        while ((threadsNeeded % clusterSize != 0 || divUp(threadsNeeded, clusterSize) % accessGroupSize != 0)
            && clusterSize > 1)
        {
            clusterSize /= 2;
        }
        int const maxDivisibleClusterSize = clusterSize;
        blockSize = divUp(threadsNeeded, clusterSize);
        // Step 3: If divisibility leaves each CTA too small, trade cluster width for at least
        // a 128-thread CTA. This improves occupancy and avoids tiny CTAs when the row is narrow.
        while (blockSize < 128 && clusterSize >= 2)
        {
            blockSize *= 2;
            clusterSize /= 2;
        }
        int smCount = getMultiProcessorCount();
        // Step 4: If the token grid already has enough CTAs to cover the GPU, reduce cluster
        // width and make CTAs larger. This avoids over-partitioning one token across too many CTAs.
        while (numTokens * clusterSize > smCount && clusterSize > 1 && blockSize <= 512)
        {
            blockSize *= 2;
            clusterSize /= 2;
        }
        // Step 5: If the token grid still underfills the GPU, restore cluster width up to the
        // divisibility limit. We accept 64-thread CTAs here to expose more CTAs per token.
        while (clusterSize < maxDivisibleClusterSize)
        {
            int const candidateClusterSize = clusterSize * 2;
            int const candidateBlockSize = divUp(threadsNeeded, candidateClusterSize);
            if (candidateBlockSize < 64 || candidateBlockSize % accessGroupSize != 0
                || numTokens * candidateClusterSize > smCount)
            {
                break;
            }
            clusterSize = candidateClusterSize;
            blockSize = candidateBlockSize;
        }
    }

    // Step 6: For very wide rows, first increase cluster width on SM90+ and then increase
    // per-thread loads. The goal is to keep block_size within CUDA's 1024-thread limit.
    while (blockSize > 1024)
    {
        if constexpr (UseCluster)
        {
            if (clusterSize < 8)
            {
                clusterSize = clusterSize << 1;
            }
            else
            {
                if (loadsPerThread < 8)
                {
                    loadsPerThread += 1;
                }
                else
                {
                    break;
                }
            }
        }
        else
        {
            if (loadsPerThread < 8)
            {
                loadsPerThread += 1;
            }
            else
            {
                break;
            }
        }
        blockSize = divUp(threadsNeeded, clusterSize * loadsPerThread);
    }

    while (blockSize % accessGroupSize != 0 && loadsPerThread < 8)
    {
        loadsPerThread += 1;
        blockSize = divUp(threadsNeeded, clusterSize * loadsPerThread);
    }

    return {blockSize, clusterSize, loadsPerThread};
}

template <typename T>
struct MnnvlAllReduceKernelParams
{
    T* outputPtr;
    T* residualOutPtr;
    T const* shardPtr;
    T const* residualInPtr;
    T const* gammaPtr;
    T** inputPtrs;
    T* bufferInputPtr;
    T* mcastPtr;
    void* quantOutPtr;
    void* scaleOutPtr;
    float const* scaleFactorPtr;
    int numTokens;
    int tokenDim;
    int nRanks;
    int rank;
    float epsilon;
    uint32_t* bufferFlags;
    bool waitForResults;
    QuantizationSFLayout layout;
    // FP8 block-scale quant: uint32 elements per packed-sf_k row (DeepGEMM layout), or the 128-row padded token
    // count of the scale buffer (R128c4 layout).
    int sfLeadingDim = 0;
    // R128c4 quant only: tokens [0, quantRows) are quantized, the others only get the residual sum. Sizes the quant
    // outputs and the scale padding; the Lamport buffer sizes stay on numTokens.
    int quantRows = 0;
    // One-shot only: trigger the dependent launch right after this rank's payload is published instead of after
    // the reduction (TRTLLM_MNNVL_AR_EARLY_TRIGGER). Dependents still wait for this grid's completion.
    bool earlyTrigger = false;
};

template <typename PackedType, typename T>
inline __device__ void sanitizeLamportPayload(PackedVec<PackedType, T>& value)
{
#pragma unroll
    for (int i = 0; i < sizeof(PackedType) / sizeof(T); i++)
    {
        if (isNegZero(value.elements[i]))
        {
            value.elements[i] = cuda_cast<T, float>(0.F);
        }
    }
}

template <int Rank, uint8_t WorldSize, uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ bool pollOneshotRemoteRank(
    PackedVec<PackedType, T>* remoteValues, T* stagePtrLocal, int token, int tokenDim, int packedIdx)
{
    if constexpr (Rank == LocalRank)
    {
        return true;
    }
    else
    {
        auto loaded = loadPackedVolatile<PackedType>(
            &stagePtrLocal[token * tokenDim * WorldSize + Rank * tokenDim + packedIdx * kELTS_PER_THREAD]);
        remoteValues[Rank].packed = loaded.packed;
        return !isLamportDirty(loaded);
    }
}

template <uint8_t WorldSize, uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD, int... Ranks>
inline __device__ bool pollOneshotRemoteRanks(PackedVec<PackedType, T>* remoteValues, T* stagePtrLocal, int token,
    int tokenDim, int packedIdx, std::integer_sequence<int, Ranks...>)
{
    bool valid = true;
    ((valid &= pollOneshotRemoteRank<Ranks, WorldSize, LocalRank, T, PackedType, kELTS_PER_THREAD>(
          remoteValues, stagePtrLocal, token, tokenDim, packedIdx)),
        ...);
    return valid;
}

template <typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ void accumulatePacked(float (&accum)[kELTS_PER_THREAD], PackedVec<PackedType, T> const& value)
{
#pragma unroll
    for (int i = 0; i < kELTS_PER_THREAD; i++)
    {
        accum[i] += cuda_cast<float, T>(value.elements[i]);
    }
}

template <uint8_t WorldSize, int kRankChunk, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ void accumulateLamportRanksChunked(
    float (&accum)[kELTS_PER_THREAD], T const* input, int token, int tokenDim, int packedIdx)
{
    static_assert(kRankChunk > 0);
    static_assert(WorldSize % kRankChunk == 0);

#pragma unroll
    for (int i = 0; i < kELTS_PER_THREAD; i++)
    {
        accum[i] = 0.F;
    }

#pragma unroll 1
    for (int rankBase = 0; rankBase < WorldSize; rankBase += kRankChunk)
    {
        float chunkAccum[kELTS_PER_THREAD];
        while (1)
        {
            bool valid = true;
#pragma unroll
            for (int i = 0; i < kELTS_PER_THREAD; i++)
            {
                chunkAccum[i] = 0.F;
            }
#pragma unroll
            for (int rr = 0; rr < kRankChunk; rr++)
            {
                int const r = rankBase + rr;
                auto loaded = loadPackedVolatile<PackedType>(
                    &input[token * tokenDim * WorldSize + r * tokenDim + packedIdx * kELTS_PER_THREAD]);
                PackedVec<PackedType, T> value;
                value.packed = loaded.packed;
                valid &= !isLamportDirty(loaded);
                accumulatePacked<T, PackedType, kELTS_PER_THREAD>(chunkAccum, value);
            }
            if (valid)
            {
                break;
            }
        }
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; i++)
        {
            accum[i] += chunkAccum[i];
        }
    }
}

template <int Rank, uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ void accumulateOneshotRank(float (&accum)[kELTS_PER_THREAD],
    PackedVec<PackedType, T> const* remoteValues, PackedVec<PackedType, T> const& localValue)
{
    if constexpr (Rank == LocalRank)
    {
        accumulatePacked<T, PackedType, kELTS_PER_THREAD>(accum, localValue);
    }
    else
    {
        accumulatePacked<T, PackedType, kELTS_PER_THREAD>(accum, remoteValues[Rank]);
    }
}

template <uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD, int... Ranks>
inline __device__ void accumulateOneshotRanks(float (&accum)[kELTS_PER_THREAD],
    PackedVec<PackedType, T> const* remoteValues, PackedVec<PackedType, T> const& localValue,
    std::integer_sequence<int, Ranks...>)
{
    (accumulateOneshotRank<Ranks, LocalRank, T, PackedType, kELTS_PER_THREAD>(accum, remoteValues, localValue), ...);
}

template <uint8_t WorldSize, uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ void waitOneshotRemoteRanks(
    PackedVec<PackedType, T>* remoteValues, T* stagePtrLocal, int token, int tokenDim, int packedIdx)
{
    static_assert(LocalRank < WorldSize);
    while (1)
    {
        bool const valid = pollOneshotRemoteRanks<WorldSize, LocalRank, T, PackedType, kELTS_PER_THREAD>(
            remoteValues, stagePtrLocal, token, tokenDim, packedIdx, std::make_integer_sequence<int, WorldSize>{});
        if (valid)
        {
            break;
        }
    }
}

template <uint8_t WorldSize, uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ PackedVec<PackedType, T> reduceOneshotDeterministic(
    PackedVec<PackedType, T> const* remoteValues, PackedVec<PackedType, T> const& localValue)
{
    static_assert(LocalRank < WorldSize);
    float accum[kELTS_PER_THREAD];
#pragma unroll
    for (int i = 0; i < kELTS_PER_THREAD; i++)
    {
        accum[i] = 0.F;
    }
    accumulateOneshotRanks<LocalRank, T, PackedType, kELTS_PER_THREAD>(
        accum, remoteValues, localValue, std::make_integer_sequence<int, WorldSize>{});

    PackedVec<PackedType, T> packedAccum;
#pragma unroll
    for (int i = 0; i < kELTS_PER_THREAD; i++)
    {
        packedAccum.elements[i] = cuda_cast<T, float>(accum[i]);
    }
    return packedAccum;
}

template <uint8_t WorldSize, uint8_t LocalRank, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ PackedVec<PackedType, T> reduceOneshotDeterministicFastPath(
    PackedVec<PackedType, T> const& localValue, T* stagePtrLocal, int token, int tokenDim, int packedIdx)
{
    PackedVec<PackedType, T> remoteValues[WorldSize];
    waitOneshotRemoteRanks<WorldSize, LocalRank, T, PackedType, kELTS_PER_THREAD>(
        remoteValues, stagePtrLocal, token, tokenDim, packedIdx);
    return reduceOneshotDeterministic<WorldSize, LocalRank, T, PackedType, kELTS_PER_THREAD>(remoteValues, localValue);
}

template <ar_fusion::AllReduceFusionPattern Pattern, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ void quantizeEpilogue(PackedVec<PackedType, T> const& value,
    MnnvlAllReduceKernelParams<T> const& params, int packedAccessIdx, int accessIdInToken, int token)
{
    if constexpr (ar_fusion::GetQuantType<Pattern> == ar_fusion::QuantType::kFP4)
    {
        static_assert(kELTS_PER_THREAD == 8, "NVFP4 quantization expects eight elements per 16-byte access.");
        constexpr int kSFVecSize = 16;
        using QuantPackedVec = tensorrt_llm::kernels::PackedVec<T>;
        QuantPackedVec packVal = *reinterpret_cast<QuantPackedVec const*>(&value.packed);
        auto* sfOut = cvt_quant_get_sf_out_offset<uint32_t, 2>(std::nullopt /* batchIdx */, token, accessIdInToken,
            std::nullopt /* numRows */, params.tokenDim / kSFVecSize, reinterpret_cast<uint32_t*>(params.scaleOutPtr),
            params.layout);
        reinterpret_cast<uint32_t*>(params.quantOutPtr)[packedAccessIdx]
            = cvt_warp_fp16_to_fp4<T, kSFVecSize, false>(packVal, *params.scaleFactorPtr, sfOut);
    }
    else if constexpr (ar_fusion::GetQuantType<Pattern> == ar_fusion::QuantType::kFP8)
    {
        float const scale = 1.F / *params.scaleFactorPtr;
        using PackedQuantizedType = std::conditional_t<std::is_same_v<T, float>, float, float2>;
        PackedQuantizedType quantized;
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; ++i)
        {
            reinterpret_cast<__nv_fp8_e4m3*>(&quantized)[i]
                = static_cast<__nv_fp8_e4m3>(static_cast<float>(value.elements[i]) * scale);
        }
        reinterpret_cast<PackedQuantizedType*>(params.quantOutPtr)[packedAccessIdx] = quantized;
    }
    else if constexpr (ar_fusion::GetQuantType<Pattern> == ar_fusion::QuantType::kFP8BlockScale
        || ar_fusion::GetQuantType<Pattern> == ar_fusion::QuantType::kFP8BlockScaleR128c4)
    {
        // 1x128 UE8M0 block scale, in deep_gemm's packed MN-major layout (kFP8BlockScale) or in the 128x4-swizzled
        // R128c4 layout of the Rubin CuTe DSL MXFP8 GEMM (kFP8BlockScaleR128c4).
        // 16 consecutive threads cover one 128-element block, which holds
        // because loadStride == blockDim.x and blockChunkSize % 128 == 0.
        static_assert(kELTS_PER_THREAD == 8, "FP8 block-scale quant expects eight elements per 16-byte access.");
        constexpr int kQuantBlock = 128;
        constexpr int kThreadsPerQuantBlock = kQuantBlock / kELTS_PER_THREAD;
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; ++i)
        {
            amax = fmaxf(amax, fabsf(cuda_cast<float, T>(value.elements[i])));
        }
#pragma unroll
        for (int off = kThreadsPerQuantBlock / 2; off > 0; off >>= 1)
        {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, kThreadsPerQuantBlock));
        }
        amax = fmaxf(amax, 1e-10f);

        float rcp448;
        asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(rcp448) : "f"(448.0f));
        __nv_fp8_e8m0 ue8m0Scale;
        ue8m0Scale.__x = __nv_cvt_float_to_e8m0(amax * rcp448, __NV_SATFINITE, cudaRoundPosInf);
        constexpr float kFp32ExponentBias = 127.f;
        float const quantScale
            = (ue8m0Scale.__x == 0) ? 1.0f : exp2f(kFp32ExponentBias - static_cast<float>(ue8m0Scale.__x));

        union StoreTrick
        {
            uint2 pack;
            __nv_fp8_e4m3 v[kELTS_PER_THREAD];
        };

        StoreTrick storeTrick;
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; ++i)
        {
            storeTrick.v[i] = __nv_fp8_e4m3(cuda_cast<float, T>(value.elements[i]) * quantScale);
        }
        reinterpret_cast<uint2*>(params.quantOutPtr)[packedAccessIdx] = storeTrick.pack;

        auto* sfBytes = reinterpret_cast<uint8_t*>(params.scaleOutPtr);
        int const numSfK = params.tokenDim / kQuantBlock;
        if constexpr (ar_fusion::GetQuantType<Pattern> == ar_fusion::QuantType::kFP8BlockScaleR128c4)
        {
            // Same bytes as fp8_quantize_1x128_cutedsl_ue8m0: one uint32 per (row, 1x128 block) holding the UE8M0
            // scale replicated over the block's four 1x32 slots, at the 128x4-swizzled offset; the rows padded up to
            // the next multiple of 128 (sfLeadingDim) read as zero. The 16 threads of a quant block share the zero
            // fill of that block's padded rows across all tokens, so no thread loops over more than a few rows.
            int const sfK = accessIdInToken / kThreadsPerQuantBlock;
            int const laneInBlock = accessIdInToken % kThreadsPerQuantBlock;
            auto const r128c4Offset = [numSfK, sfK](int row)
            {
                return static_cast<size_t>(row / 128) * numSfK * 512 + static_cast<size_t>(sfK) * 512
                    + static_cast<size_t>(row % 32) * 16 + static_cast<size_t>((row % 128) / 32) * 4;
            };
            if (laneInBlock == 0)
            {
                *reinterpret_cast<uint32_t*>(sfBytes + r128c4Offset(token))
                    = static_cast<uint32_t>(ue8m0Scale.__x) * 0x01010101u;
            }
            int const fillWorkers = params.quantRows * kThreadsPerQuantBlock;
            for (int row = params.quantRows + token * kThreadsPerQuantBlock + laneInBlock; row < params.sfLeadingDim;
                 row += fillWorkers)
            {
                *reinterpret_cast<uint32_t*>(sfBytes + r128c4Offset(row)) = 0u;
            }
            return;
        }
        if (accessIdInToken % kThreadsPerQuantBlock == 0)
        {
            int const sfK = accessIdInToken / kThreadsPerQuantBlock;
            sfBytes[(static_cast<size_t>(sfK / 4) * params.sfLeadingDim + token) * 4 + (sfK % 4)]
                = static_cast<uint8_t>(ue8m0Scale.__x);
        }
        // Bytes no real store covers but the GEMM still reads: this row's tail
        // of the last packed uint32, and the rows padded up to sfLeadingDim.
        if (accessIdInToken == 0)
        {
            int const numPackedSfK = (numSfK + 3) / 4;
            for (int sfK = numSfK; sfK < numPackedSfK * 4; ++sfK)
            {
                sfBytes[(static_cast<size_t>(sfK / 4) * params.sfLeadingDim + token) * 4 + (sfK % 4)] = 0;
            }
            if (token == 0)
            {
                for (int row = params.numTokens; row < params.sfLeadingDim; ++row)
                {
                    for (int p = 0; p < numPackedSfK; ++p)
                    {
                        reinterpret_cast<uint32_t*>(
                            params.scaleOutPtr)[static_cast<size_t>(p) * params.sfLeadingDim + row]
                            = 0u;
                    }
                }
            }
        }
    }
    else
    {
        static_assert(ar_fusion::GetQuantType<Pattern> == ar_fusion::QuantType::kNone, "Invalid quant type");
    }
}

template <ar_fusion::AllReduceFusionPattern Pattern, typename T, typename PackedType, int kELTS_PER_THREAD>
inline __device__ void writeEpilogueOutput(PackedVec<PackedType, T> const& value,
    MnnvlAllReduceKernelParams<T> const& params, int threadOffset, int packedAccessIdx, int accessIdInToken, int token)
{
    if constexpr (ar_fusion::HasAllReduceOut<Pattern> || ar_fusion::HasNormOut<Pattern>)
    {
        if (params.outputPtr != nullptr)
        {
            reinterpret_cast<PackedType*>(&params.outputPtr[threadOffset])[0] = value.packed;
        }
    }
    if constexpr (ar_fusion::GetQuantType<Pattern> != ar_fusion::QuantType::kNone)
    {
        // Only the first quantRows tokens are quantized (R128c4 patterns). The token is uniform over the CTA/cluster,
        // so the full-mask shuffles of the quant epilogue stay convergent.
        if (token < params.quantRows)
        {
            quantizeEpilogue<Pattern, T, PackedType, kELTS_PER_THREAD>(
                value, params, packedAccessIdx, accessIdInToken, token);
        }
    }
}

} // namespace detail

using detail::PackedVec;
using detail::loadPacked;
using detail::blockReduceSum;
using detail::divUp;
using detail::copyF4;
using detail::MnnvlAllReduceKernelParams;
using detail::sanitizeLamportPayload;
using detail::accumulateLamportRanksChunked;
using detail::reduceOneshotDeterministicFastPath;
using detail::writeEpilogueOutput;

template <uint8_t WorldSize, typename T,
    ar_fusion::AllReduceFusionPattern Pattern = ar_fusion::AllReduceFusionPattern::kAllReduce,
    typename PackedType = float4>
__global__ void __launch_bounds__(1024) oneshotAllreduceFusionKernel(MnnvlAllReduceKernelParams<T> params)
{
    constexpr int kELTS_PER_THREAD = sizeof(PackedType) / sizeof(T);
    constexpr uint32_t kELT_SIZE = sizeof(T);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    int packedIdx = cluster.thread_rank();
    int token = blockIdx.x;
    int threadOffset = token * params.tokenDim + packedIdx * kELTS_PER_THREAD;

    cudaGridDependencySynchronize();
#else
    int packedIdx = blockIdx.y * blockDim.x + threadIdx.x;
    int token = blockIdx.x;
    // Offset w.r.t. the input shard
    int threadOffset = token * params.tokenDim + packedIdx * kELTS_PER_THREAD;
#endif

    // We only use 1 stage for the oneshot allreduce. Arrivals are counted per CTA: the RMSNorm epilogue's cluster
    // reduction below must be each thread's only phase of the cluster barrier.
    LamportFlags<PackedType> flag(params.bufferFlags, 1);
    T* stagePtrMcast = reinterpret_cast<T*>(flag.getCurLamportBuf(params.mcastPtr, 0));
    T* stagePtrLocal = reinterpret_cast<T*>(flag.getCurLamportBuf(params.inputPtrs[params.rank], 0));
    bool const inBounds = packedIdx * kELTS_PER_THREAD < params.tokenDim;

    // ==================== Broadcast tokens to each rank =============================
    PackedVec<PackedType, T> val;
    if (inBounds)
    {
        val.packed = loadPacked<PackedType>(&params.shardPtr[threadOffset]);
        sanitizeLamportPayload(val);

        reinterpret_cast<PackedType*>(
            &stagePtrMcast[token * params.tokenDim * WorldSize + params.rank * params.tokenDim])[packedIdx]
            = val.packed;
    }

    flag.ctaArrive();
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    if (params.earlyTrigger)
    {
        // Let the dependent grid launch while this one polls (warps past the first may still be storing their
        // payload; that is fine because a PDL dependent's griddepcontrol.wait waits for this whole grid to finish).
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    // ======================= Lamport Sync and clear the output buffer from previous iteration
    // =============================
    flag.clearDirtyLamportBuf(params.inputPtrs[params.rank], -1);

    if (!inBounds)
    {
        return;
    }

    // ======================= Reduction =============================
    // Fully deterministic: every rank uses the exact same reduction order. For WorldSize <= 8, specialize the local
    // slot so the fast path reuses `val` from registers without a dynamic `remoteValues[params.rank]` store. Larger
    // world sizes use the compact fallback because the benefit is thin but specializing every rank significantly
    // increases compile time.
    PackedVec<PackedType, T> packedAccum;
    if constexpr (WorldSize <= 8)
    {
        packedAccum = val;
#define RUN_ONESHOT_LOCAL_RANK(LOCAL_RANK)                                                                             \
    case LOCAL_RANK:                                                                                                   \
        if constexpr (WorldSize > LOCAL_RANK)                                                                          \
        {                                                                                                              \
            packedAccum = reduceOneshotDeterministicFastPath<WorldSize, LOCAL_RANK, T, PackedType, kELTS_PER_THREAD>(  \
                val, stagePtrLocal, token, params.tokenDim, packedIdx);                                                \
        }                                                                                                              \
        break

        switch (params.rank)
        {
            RUN_ONESHOT_LOCAL_RANK(0);
            RUN_ONESHOT_LOCAL_RANK(1);
            RUN_ONESHOT_LOCAL_RANK(2);
            RUN_ONESHOT_LOCAL_RANK(3);
            RUN_ONESHOT_LOCAL_RANK(4);
            RUN_ONESHOT_LOCAL_RANK(5);
            RUN_ONESHOT_LOCAL_RANK(6);
            RUN_ONESHOT_LOCAL_RANK(7);
        }
#undef RUN_ONESHOT_LOCAL_RANK
    }
    else
    {
        // Chunk Lamport polling so only a bounded rank set is live at once, avoiding register spills for large
        // world sizes.
        constexpr int kRankChunk = 8;
        float accum[kELTS_PER_THREAD];
        accumulateLamportRanksChunked<WorldSize, kRankChunk, T, PackedType, kELTS_PER_THREAD>(
            accum, stagePtrLocal, token, params.tokenDim, packedIdx);
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; i++)
        {
            packedAccum.elements[i] = cuda_cast<T, float>(accum[i]);
        }
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    if (!params.earlyTrigger)
    {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    if constexpr (ar_fusion::HasResidual<Pattern>)
    {
        // =============================== Residual ===============================
        PackedVec<PackedType, T> residualIn;
        residualIn.packed = *reinterpret_cast<PackedType const*>(&params.residualInPtr[threadOffset]);
        packedAccum += residualIn;
        if constexpr (ar_fusion::HasResidualOut<Pattern>)
        {
            *reinterpret_cast<PackedType*>(&params.residualOutPtr[threadOffset]) = packedAccum.packed;
        }
    }
    if constexpr (ar_fusion::HasRMSNorm<Pattern>)
    {
        // =============================== Rmsnorm ================================
        PackedVec<PackedType, T> gamma;
        gamma.packed = *reinterpret_cast<PackedType const*>(&params.gammaPtr[packedIdx * kELTS_PER_THREAD]);

        float threadSum = 0.F;
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; i++)
        {
            // FIXME: Use float square if accuracy issue
            threadSum += cuda_cast<float, T>(packedAccum.elements[i] * packedAccum.elements[i]);
        }
        float blockSum = blockReduceSum<float, true>(threadSum);

        float fullSum = blockSum;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
        __shared__ float sharedVal[8]; // Temporary variable to share the sum within block
        namespace cg = cooperative_groups;
        cg::cluster_group cluster = cg::this_cluster();
        int const numBlocks = cluster.num_blocks();
        if (numBlocks > 1)
        {
            fullSum = 0.F;
            // Need to reduce over the entire cluster
            int const blockRank = cluster.block_rank();
            // Every CTA of the cluster must have started before another CTA writes its shared memory.
            cluster.sync();
            if (threadIdx.x < numBlocks)
            {
                cluster.map_shared_rank(&sharedVal[0], threadIdx.x)[blockRank] = blockSum;
            }
            cluster.barrier_wait(cluster.barrier_arrive());
            for (int i = 0; i < numBlocks; ++i)
            {
                fullSum += sharedVal[i];
            }
        }
#endif
        float rcpRms = rsqrtf(fullSum / params.tokenDim + params.epsilon);
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; i++)
        {
            packedAccum.elements[i] = cuda_cast<T, float>(
                cuda_cast<float, T>(packedAccum.elements[i]) * rcpRms * cuda_cast<float, T>(gamma.elements[i]));
        }
    }
    int const packedAccessIdx = threadOffset / kELTS_PER_THREAD;
    writeEpilogueOutput<Pattern, T, PackedType, kELTS_PER_THREAD>(
        packedAccum, params, threadOffset, packedAccessIdx, packedIdx, token);
    flag.waitAndUpdate({static_cast<uint32_t>(params.numTokens * params.tokenDim * WorldSize * kELT_SIZE), 0, 0, 0});
}

using detail::adjustGridConfig;
using detail::getAccessGroupSize;

namespace
{

bool isFp8BlockScalePattern(ar_fusion::AllReduceFusionPattern pattern)
{
    return pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScale
        || pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScaleR128c4
        || pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4;
}

//! TRTLLM_MNNVL_AR_NORM_MAX_CLUSTER (read once): largest thread-block cluster for the RMSNorm-fused kernels. Their
//! norm epilogue reduces the row's sum of squares across the cluster with two cluster barriers; a cluster of one
//! reduces inside the CTA. 0 (default) keeps the cluster that adjustGridConfig picks. The cluster width sets the
//! FP32 order of that sum, so a cap can change the norm output's low bits: set it identically on every rank of
//! the group, or the replicas of a tensor-parallel layer hold slightly different values.
int getNormMaxClusterSize()
{
    static int const kMaxCluster = []()
    {
        char const* env = std::getenv("TRTLLM_MNNVL_AR_NORM_MAX_CLUSTER");
        return env != nullptr ? std::max(0, std::atoi(env)) : 0;
    }();
    return kMaxCluster;
}

//! TRTLLM_MNNVL_AR_EARLY_TRIGGER=1 (read once): the one-shot kernel triggers its dependent launch as soon as its
//! payload is published rather than after the reduction. Dependents still wait for the whole grid to finish; only
//! their launch and pre-wait prologue overlap. Off by default: the gain is unmeasured end to end, and enabling it
//! needs every PDL-dependent kernel that follows a one-shot all-reduce to read only data that precedes the wait.
bool getEarlyTrigger()
{
    static bool const kEarlyTrigger = []()
    {
        char const* env = std::getenv("TRTLLM_MNNVL_AR_EARLY_TRIGGER");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return kEarlyTrigger;
}

//! Once per process: a requested cluster cap that a shape cannot honor keeps the shape's own cluster, so say so.
void warnNormClusterCapUnreachable(int tokenDim, int clusterSize, int maxCluster)
{
    static std::atomic<bool> kWarned{false};
    if (!kWarned.exchange(true))
    {
        TLLM_LOG_WARNING(
            "[MNNVL] TRTLLM_MNNVL_AR_NORM_MAX_CLUSTER=%d cannot be applied to hidden dimension %d (the row needs %d "
            "CTAs per cluster at one 16-byte load per thread and at most 1024 threads per CTA); this shape keeps its "
            "cluster. This is reported once per process.",
            maxCluster, tokenDim, clusterSize);
    }
}

//! Narrow an RMSNorm-fused kernel's cluster to getNormMaxClusterSize() CTAs when the row still fits one cluster of
//! that size with one 16-byte load per thread. Returns the (block size, cluster size, loads per thread) to launch.
std::tuple<int, int, int> capNormClusterSize(
    std::tuple<int, int, int> config, int tokenDim, int eltsPerThread, int accessGroupSize)
{
    auto const [blockSize, clusterSize, loadsPerThread] = config;
    int const maxCluster = getNormMaxClusterSize();
    if (maxCluster <= 0 || clusterSize <= maxCluster)
    {
        return config;
    }
    if (loadsPerThread == 1)
    {
        int const threadsNeeded = divUp(tokenDim, eltsPerThread);
        int cappedCluster = clusterSize;
        while (cappedCluster > maxCluster)
        {
            cappedCluster /= 2;
        }
        int const cappedBlock = divUp(threadsNeeded, cappedCluster);
        if (threadsNeeded % cappedCluster == 0 && cappedBlock <= 1024 && cappedBlock % accessGroupSize == 0)
        {
            return {cappedBlock, cappedCluster, 1};
        }
    }
    warnNormClusterCapUnreachable(tokenDim, clusterSize, maxCluster);
    return config;
}

} // namespace

void oneshotAllreduceFusionOp(AllReduceFusionParams const& params)
{
    if (isFp8BlockScalePattern(params.pattern))
    {
        TLLM_CHECK_WITH_INFO(params.tokenDim % 128 == 0 && params.sfLeadingDim > 0,
            "[MNNVL] FP8 block-scale quant needs tokenDim %% 128 == 0 and a scale leading dim");
    }
    int const quantRows = params.quantRows > 0 ? params.quantRows : params.numTokens;
    TLLM_CHECK_WITH_INFO(quantRows <= params.numTokens, "[MNNVL] quantRows must not exceed numTokens");
    TLLM_CHECK_WITH_INFO(quantRows == params.numTokens
            || params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4,
        "[MNNVL] quantRows < numTokens is only supported by the residual R128c4 pattern");

    static int const kSMVersion = tensorrt_llm::common::getSMVersion();
    TLLM_CHECK_WITH_INFO(kSMVersion >= 90, "[MNNVL AllReduceOneShot] requires SM 90 or newer.");
    int const numTokens = params.numTokens;
    int const tokenDim = params.tokenDim;
    int const eltsPerThread = sizeof(float4) / getDTypeSize(params.dType);
    int const accessGroupSize = getAccessGroupSize(params.pattern);

    auto gridConfig = adjustGridConfig<true>(numTokens, tokenDim, eltsPerThread, accessGroupSize);
    if (params.pattern != ar_fusion::AllReduceFusionPattern::kAllReduce)
    {
        gridConfig = capNormClusterSize(gridConfig, tokenDim, eltsPerThread, accessGroupSize);
    }
    auto [blockSize, clusterSize, loadsPerThread] = gridConfig;
    dim3 grid(numTokens, clusterSize, 1);

    TLLM_LOG_DEBUG(
        "[MNNVL AllReduceOneShot] Dispatch: grid size: (%d, %d, 1), block_size: %d, cluster_size: %d, "
        "loads_per_thread: %d, deterministic_reduction_order: 1, threads_needed: %d",
        numTokens, clusterSize, blockSize, clusterSize, loadsPerThread, divUp(tokenDim, eltsPerThread));

    TLLM_CHECK_WITH_INFO(blockSize <= 1024 && loadsPerThread == 1,
        "Hidden Dimension %d exceeds the maximum supported hidden dimension (%d)", tokenDim, 1024 * 8 * eltsPerThread);
    TLLM_CHECK_WITH_INFO(blockSize % accessGroupSize == 0,
        "[MNNVL AllReduceOneShot] hidden dimension %d gives %d-thread CTAs, not a multiple of the %d-thread access "
        "group "
        "of this fusion pattern",
        tokenDim, blockSize, accessGroupSize);

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL() ? 1 : 0;
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = 1;
    attrs[1].val.clusterDim.y = clusterSize;
    attrs[1].val.clusterDim.z = 1;

    cudaLaunchConfig_t config{
        .gridDim = grid,
        .blockDim = blockSize,
        .dynamicSmemBytes = 0,
        .stream = params.stream,
        .attrs = attrs,
        .numAttrs = 2U,
    };

#define LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, PATTERN)                                                                \
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, &oneshotAllreduceFusionKernel<WORLD_SIZE, T, PATTERN>, kernelParams));
#define DISPATCH_ALLREDUCE_PATTERN(WORLD_SIZE, T)                                                                      \
    if (params.pattern == ar_fusion::AllReduceFusionPattern::kAllReduce)                                               \
    {                                                                                                                  \
        LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kAllReduce);                         \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNorm)                                  \
    {                                                                                                                  \
        LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNorm);                 \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8Quant)                          \
    {                                                                                                                  \
        LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8Quant);         \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant)                       \
    {                                                                                                                  \
        LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant);      \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP4Quant)                          \
    {                                                                                                                  \
        if constexpr (!std::is_same_v<T, float>)                                                                       \
        {                                                                                                              \
            LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP4Quant);     \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceOneShot] NVFP4 quantization does not support FP32 input.");   \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant)                       \
    {                                                                                                                  \
        if constexpr (!std::is_same_v<T, float>)                                                                       \
        {                                                                                                              \
            LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant);  \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceOneShot] NVFP4 quantization does not support FP32 input.");   \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARRMSNorm)                                          \
    {                                                                                                                  \
        LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARRMSNorm);                         \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScale)                             \
    {                                                                                                                  \
        if constexpr (!std::is_same_v<T, float>)                                                                       \
        {                                                                                                              \
            LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScale);        \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceOneShot] FP8 block-scale quant needs FP16/BF16 input.");      \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScaleR128c4)                       \
    {                                                                                                                  \
        if constexpr (std::is_same_v<T, __nv_bfloat16>)                                                                \
        {                                                                                                              \
            LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScaleR128c4);  \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceOneShot] FP8 block-scale R128c4 quant needs BF16 input.");    \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4)               \
    {                                                                                                                  \
        if constexpr (std::is_same_v<T, __nv_bfloat16>)                                                                \
        {                                                                                                              \
            LAUNCH_ALLREDUCE_KERNEL(                                                                                   \
                WORLD_SIZE, T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4);              \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceOneShot] FP8 block-scale R128c4 quant needs BF16 input.");    \
        }                                                                                                              \
    }                                                                                                                  \
    else                                                                                                               \
    {                                                                                                                  \
        TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceOneShot] Unsupported fusion pattern.");                           \
    }
    // C++17 compatible alternative using a template function
    auto dispatchImpl = [&](auto* type_ptr) -> bool
    {
        using T = std::remove_pointer_t<decltype(type_ptr)>;
        T** ucPtrs = reinterpret_cast<T**>(params.bufferPtrsDev);
        T* mcPtr = reinterpret_cast<T*>(params.multicastPtr);
        T* output = reinterpret_cast<T*>(params.output);
        T* residualOut = reinterpret_cast<T*>(params.residualOut);
        T const* input = reinterpret_cast<T const*>(params.input);
        T const* residualIn = reinterpret_cast<T const*>(params.residualIn);
        T const* gamma = reinterpret_cast<T const*>(params.gamma);
        MnnvlAllReduceKernelParams<T> kernelParams{output, residualOut, input, residualIn, gamma, ucPtrs,
            reinterpret_cast<T*>(params.bufferPtrLocal), mcPtr, params.quantOut, params.scaleOut, params.scaleFactor,
            numTokens, tokenDim, params.nRanks, params.rank, static_cast<float>(params.epsilon), params.bufferFlags,
            false, params.layout, params.sfLeadingDim, quantRows};
        kernelParams.earlyTrigger = getEarlyTrigger();

        switch (params.nRanks)
        {
            // FIXME: Do we need other world sizes?
        case 2: DISPATCH_ALLREDUCE_PATTERN(2, T); return true;
        case 4: DISPATCH_ALLREDUCE_PATTERN(4, T); return true;
        case 8: DISPATCH_ALLREDUCE_PATTERN(8, T); return true;
        case 16: DISPATCH_ALLREDUCE_PATTERN(16, T); return true;
        case 32: DISPATCH_ALLREDUCE_PATTERN(32, T); return true;
        case 64: DISPATCH_ALLREDUCE_PATTERN(64, T); return true;
        }
        return false;
    };
#undef LAUNCH_ALLREDUCE_KERNEL
#undef DISPATCH_ALLREDUCE_PATTERN
    bool launched = (params.dType == tensorrt_llm::DataType::kBF16 && dispatchImpl((__nv_bfloat16*) nullptr))
        || (params.dType == tensorrt_llm::DataType::kFLOAT && dispatchImpl((float*) nullptr))
        || (params.dType == tensorrt_llm::DataType::kHALF && dispatchImpl((__nv_half*) nullptr));
    if (!launched)
    {
        TLLM_CHECK_WITH_INFO(false, "Failed to dispatch MNNVL AllReduceOneShot kernel.");
    }
}

enum MNNVLTwoShotStage : uint8_t
{
    SCATTER = 0,
    BROADCAST = 1,
    NUM_STAGES = 2,
};

template <uint8_t WorldSize, typename T, typename PackedType = float4>
__global__ __launch_bounds__(128) void twoshotAllreduceKernel(MnnvlAllReduceKernelParams<T> params)
{
    constexpr int kELTS_PER_THREAD = sizeof(PackedType) / sizeof(T);
    constexpr uint32_t kELT_SIZE = sizeof(T);

    int packedIdx = blockIdx.y * blockDim.x + threadIdx.x;
    int token = blockIdx.x;
    // Offset w.r.t. the input shard
    int threadOffset = token * params.tokenDim + packedIdx * kELTS_PER_THREAD;

    int destRank = token % WorldSize;
    int destTokenOffset = token / WorldSize;
    bool const inBounds = packedIdx * kELTS_PER_THREAD < params.tokenDim;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    LamportFlags<PackedType> flag(params.bufferFlags, MNNVLTwoShotStage::NUM_STAGES);

    T* scatterBufLocal
        = reinterpret_cast<T*>(flag.getCurLamportBuf(params.inputPtrs[params.rank], MNNVLTwoShotStage::SCATTER));
    T* scatterBufDest
        = reinterpret_cast<T*>(flag.getCurLamportBuf(params.inputPtrs[destRank], MNNVLTwoShotStage::SCATTER));
    T* broadcastBufW = reinterpret_cast<T*>(flag.getCurLamportBuf(params.mcastPtr, MNNVLTwoShotStage::BROADCAST));
    T* broadcastBufR
        = reinterpret_cast<T*>(flag.getCurLamportBuf(params.inputPtrs[params.rank], MNNVLTwoShotStage::BROADCAST));

    // =============================== Scatter ===============================

    // Load vectorized data
    PackedVec<PackedType, T> val;
    if (inBounds)
    {
        val.packed = loadPacked<PackedType>(&params.shardPtr[threadOffset]);
        sanitizeLamportPayload(val);

        // Store vectorized data
        reinterpret_cast<PackedType*>(
            &scatterBufDest[destTokenOffset * params.tokenDim * WorldSize + params.rank * params.tokenDim])[packedIdx]
            = val.packed;
    }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    flag.clearDirtyLamportBuf(params.inputPtrs[params.rank], MNNVLTwoShotStage::SCATTER);

    // =============================== Reduction and Broadcast ===============================

    if (inBounds && (token % WorldSize) == params.rank)
    {
        int localToken = token / WorldSize;

        // Store vectorized result
        PackedVec<PackedType, T> packedAccum;
        // Chunk Lamport polling so only a bounded rank set is live at once, avoiding register spills for large
        // world sizes.
        constexpr int kRankChunk = WorldSize < 16 ? WorldSize : 16;
        float accum[kELTS_PER_THREAD];
        accumulateLamportRanksChunked<WorldSize, kRankChunk, T, PackedType, kELTS_PER_THREAD>(
            accum, scatterBufLocal, localToken, params.tokenDim, packedIdx);
#pragma unroll
        for (int i = 0; i < kELTS_PER_THREAD; i++)
        {
            packedAccum.elements[i] = cuda_cast<T, float>(accum[i]);
        }
        sanitizeLamportPayload(packedAccum);
        reinterpret_cast<PackedType*>(&broadcastBufW[token * params.tokenDim])[packedIdx] = packedAccum.packed;
    }

    flag.clearDirtyLamportBuf(params.inputPtrs[params.rank], MNNVLTwoShotStage::BROADCAST);

    // Optionally wait for results if the next layer isn't doing the Lamport check
    if (params.waitForResults)
    {
        // Update the atomic counter to indicate the block has read the offsets
        flag.ctaArrive();

        if (inBounds)
        {
            auto loaded = loadPackedVolatile<PackedType>(&broadcastBufR[threadOffset]);
            while (isLamportDirty(loaded))
            {
                loaded = loadPackedVolatile<PackedType>(&broadcastBufR[threadOffset]);
            }
            if (params.outputPtr)
            {
                reinterpret_cast<PackedType*>(&params.outputPtr[threadOffset])[0] = loaded.packed;
            }
        }

        // Update the buffer flags
        flag.waitAndUpdate({static_cast<uint32_t>(divUp<uint32_t>(params.numTokens, WorldSize) * WorldSize
                                * params.tokenDim * kELT_SIZE),                    // Clear Size for scatter stage
            static_cast<uint32_t>(params.numTokens * params.tokenDim * kELT_SIZE), // Clear Size for broadcast stage
            0, 0});
        // If not wait for results, we will rely on the following kernel to update the buffer
    }
}

// This kernel works performant when loads_per_thread is 1.
// For this mode, we are able to support up to 1024 (threads) x 8 (elements) = 8192 hidden dimension.
// There are two options for further scaling up:
//      1. Use CGA if supported. It expands the hidden dimension to 8k x 8 = 64k.
//      2. Set loads_per_thread >1. Which can be used if CGA is not supported. Note that this will be limited by the
//      shared memory size and register count.
template <typename T, ar_fusion::AllReduceFusionPattern Pattern, bool UseCGA, int LoadsPerThread = 1>
__global__ __launch_bounds__(1024) void rmsNormLamport(MnnvlAllReduceKernelParams<T> params)
{
    static int const kELTS_PER_LOAD = sizeof(float4) / sizeof(T);

    uint32_t const token = blockIdx.x;
    uint32_t const blockSize = blockDim.x;
    uint32_t const threadOffset = threadIdx.x;

    uint32_t numThreads = blockSize;
    uint32_t clusterSize = 1;
    uint32_t blockOffset = 0;
    if constexpr (UseCGA)
    {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
        namespace cg = cooperative_groups;
        cg::cluster_group cluster = cg::this_cluster();
        numThreads = cluster.num_threads();
        clusterSize = cluster.num_blocks();
        blockOffset = cluster.block_rank();
#endif
    }
    uint32_t const dimPadded
        = divUp(static_cast<uint32_t>(params.tokenDim), kELTS_PER_LOAD * numThreads) * kELTS_PER_LOAD * numThreads;
    uint32_t const elemsPerThread = dimPadded / numThreads;
    uint32_t const loadStride = blockSize;

    extern __shared__ uint8_t smem[];
    float rInput[LoadsPerThread * kELTS_PER_LOAD];
    uint32_t offsets[LoadsPerThread * kELTS_PER_LOAD];

    uint32_t const smemBufferSize = blockSize * elemsPerThread * sizeof(T);
    T* smemInput = reinterpret_cast<T*>(&smem[0]);
    T* smemResidual = reinterpret_cast<T*>(&smem[smemBufferSize]);
    T* smemGamma = reinterpret_cast<T*>(&smem[2 * smemBufferSize]);

    // Arrivals are counted per CTA: with UseCGA the RMSNorm cluster reduction below must be each thread's only phase
    // of the cluster barrier.
    LamportFlags<float4> flag(params.bufferFlags, MNNVLTwoShotStage::NUM_STAGES);
    T* input = reinterpret_cast<T*>(
        flag.getCurLamportBuf(reinterpret_cast<void*>(params.bufferInputPtr), MNNVLTwoShotStage::BROADCAST));

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    // The offset that current thread should load from. Note that the hidden dimension is split by CGA size and each
    // block loads a contiguous chunk;
    // The size of chunk that each block processes
    uint32_t const blockChunkSize
        = divUp(static_cast<uint32_t>(params.tokenDim), clusterSize * kELTS_PER_LOAD) * kELTS_PER_LOAD;
    uint32_t const blockLoadOffset = token * params.tokenDim + blockOffset * blockChunkSize;

#pragma unroll
    for (uint32_t i = 0; i < LoadsPerThread; i++)
    {
        // Each block load a contiguous chunk of tokens
        uint32_t const threadLoadOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
        offsets[i] = blockLoadOffset + threadLoadOffset;
    }

    if constexpr (ar_fusion::HasResidual<Pattern>)
    {
#pragma unroll
        for (uint32_t i = 0; i < LoadsPerThread; i++)
        {
            uint32_t const threadLoadOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
            if (blockOffset * blockChunkSize + threadLoadOffset < static_cast<uint32_t>(params.tokenDim))
            {
                copyF4(&smemResidual[threadLoadOffset], &params.residualInPtr[blockLoadOffset + threadLoadOffset]);
            }
        }
        __pipeline_commit();
    }
#pragma unroll
    for (uint32_t i = 0; i < LoadsPerThread; i++)
    {
        uint32_t const threadLoadOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
        if (blockOffset * blockChunkSize + threadLoadOffset < static_cast<uint32_t>(params.tokenDim))
        {
            copyF4(&smemGamma[threadLoadOffset], &params.gammaPtr[blockOffset * blockChunkSize + threadLoadOffset]);
        }
    }
    __pipeline_commit();

    flag.ctaArrive();
    bool valid = false;
    // ACQBLK if not lamport
    while (!valid)
    {
        valid = true;
#pragma unroll
        for (uint32_t i = 0; i < LoadsPerThread; i++)
        {
            uint32_t threadLoadOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;

            if (blockOffset * blockChunkSize + threadLoadOffset < static_cast<uint32_t>(params.tokenDim))
            {

                float4* dst4 = reinterpret_cast<float4*>(&smemInput[threadLoadOffset]);
                float4 const* src4 = reinterpret_cast<float4 const*>(&input[offsets[i]]);

                auto loaded = loadPackedVolatile<float4>(src4);
                // Assume that the 16B were written atomically, so we only need to check one value
                valid &= !isLamportDirty(loaded);
                *dst4 = loaded.packed;
            }
        }
    }

    __pipeline_wait_prior(1);
    __syncthreads();

    float threadSum = 0.f;
#pragma unroll
    for (int i = 0; i < LoadsPerThread; i++)
    {
        int threadLoadOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
        if (blockOffset * blockChunkSize + threadLoadOffset < static_cast<uint32_t>(params.tokenDim))
        {
            PackedVec<float4, T> inp{.packed = loadPacked<float4>(&smemInput[threadLoadOffset])};
            PackedVec<float4, T> inpPlusRes = inp;
            if constexpr (ar_fusion::HasResidual<Pattern>)
            {
                PackedVec<float4, T> res{.packed = loadPacked<float4>(&smemResidual[threadLoadOffset])};
                inpPlusRes = inp + res;
                if constexpr (ar_fusion::HasResidualOut<Pattern>)
                {
                    *reinterpret_cast<float4*>(&params.residualOutPtr[blockLoadOffset + threadLoadOffset])
                        = inpPlusRes.packed;
                }
            }

#pragma unroll
            for (int j = 0; j < kELTS_PER_LOAD; j++)
            {
                rInput[i * kELTS_PER_LOAD + j] = cuda_cast<float, T>(inpPlusRes.elements[j]);
                threadSum += cuda_cast<float, T>(inpPlusRes.elements[j] * inpPlusRes.elements[j]);
            }
        }
    }

    __pipeline_wait_prior(0);

    float blockSum = blockReduceSum<float, true>(threadSum);

    float fullSum = blockSum;
    // Use CGA Reduction if supported
    if constexpr (UseCGA)
    {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
        __shared__ float sharedVal[8];
        namespace cg = cooperative_groups;
        cg::cluster_group cluster = cg::this_cluster();
        int const numBlocks = cluster.num_blocks();
        if (numBlocks > 1)
        {
            fullSum = 0.F;
            // Need to reduce over the entire cluster
            int const blockRank = cluster.block_rank();
            // Every CTA of the cluster must have started before another CTA writes its shared memory.
            cluster.sync();
            if (threadIdx.x < numBlocks)
            {
                cluster.map_shared_rank(&sharedVal[0], threadIdx.x)[blockRank] = blockSum;
            }
            cluster.barrier_wait(cluster.barrier_arrive());
            for (int i = 0; i < numBlocks; ++i)
            {
                fullSum += sharedVal[i];
            }
        }
#endif
    }

    float rcpRms = rsqrtf(fullSum / params.tokenDim + params.epsilon);

#pragma unroll
    for (int i = 0; i < LoadsPerThread; i++)
    {
        PackedVec<float4, T> r_out;
        uint32_t threadLoadOffset = (i * loadStride + threadOffset) * kELTS_PER_LOAD;
        if (blockOffset * blockChunkSize + threadLoadOffset < static_cast<uint32_t>(params.tokenDim))
        {
            PackedVec<float4, T> gamma = {.packed = loadPacked<float4>(&smemGamma[threadLoadOffset])};

#pragma unroll
            for (uint32_t j = 0; j < kELTS_PER_LOAD; j++)
            {
                r_out.elements[j] = cuda_cast<T, float>(
                    cuda_cast<float, T>(gamma.elements[j]) * rInput[i * kELTS_PER_LOAD + j] * rcpRms);
            }

            int const accessIdInToken = (blockOffset * blockChunkSize + threadLoadOffset) / kELTS_PER_LOAD;
            int const packedAccessIdx = (blockLoadOffset + threadLoadOffset) / kELTS_PER_LOAD;
            writeEpilogueOutput<Pattern, T, float4, kELTS_PER_LOAD>(
                r_out, params, blockLoadOffset + threadLoadOffset, packedAccessIdx, accessIdInToken, token);
        }
    }
    constexpr int kELTS_SIZE = sizeof(T);

    // Issue ACQBLK at the end. Assuming preceding kernel will not modify the buffer_flags.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif

    // Update the buffer pointers
    flag.waitAndUpdate({static_cast<uint32_t>(divUp<uint32_t>(params.numTokens, params.nRanks) * params.nRanks
                            * params.tokenDim * kELTS_SIZE),
        static_cast<uint32_t>(params.numTokens * params.tokenDim * kELTS_SIZE), 0, 0});
}

void twoshotAllreduceFusionOp(AllReduceFusionParams const& params)
{
    if (isFp8BlockScalePattern(params.pattern))
    {
        TLLM_CHECK_WITH_INFO(params.tokenDim % 128 == 0 && params.sfLeadingDim > 0,
            "[MNNVL] FP8 block-scale quant needs tokenDim %% 128 == 0 and a scale leading dim");
    }
    int const quantRows = params.quantRows > 0 ? params.quantRows : params.numTokens;
    TLLM_CHECK_WITH_INFO(quantRows <= params.numTokens, "[MNNVL] quantRows must not exceed numTokens");
    TLLM_CHECK_WITH_INFO(quantRows == params.numTokens
            || params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4,
        "[MNNVL] quantRows < numTokens is only supported by the residual R128c4 pattern");
    static int const kSMVersion = tensorrt_llm::common::getSMVersion();
    TLLM_CHECK_WITH_INFO(kSMVersion >= 90, "[MNNVL AllReduceTwoShot] requires SM 90 or newer.");
    int const numTokens = params.numTokens;
    int const tokenDim = params.tokenDim;
    int const numEltsPerThread = sizeof(float4) / getDTypeSize(params.dType);
    TLLM_CHECK_WITH_INFO(tokenDim % numEltsPerThread == 0, "[MNNVL AllReduceTwoShot] token_dim must be divisible by %d",
        numEltsPerThread);

    int const arNumThreads = divUp(tokenDim, numEltsPerThread);
    int const arNumBlocksPerToken = divUp(arNumThreads, 128);

    dim3 arGrid(numTokens, arNumBlocksPerToken);

    cudaLaunchAttribute arAttrs[1];
    arAttrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    arAttrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL() ? 1 : 0;

    cudaLaunchConfig_t arConfig{
        .gridDim = arGrid,
        .blockDim = 128,
        .dynamicSmemBytes = 0,
        .stream = params.stream,
        .attrs = arAttrs,
        .numAttrs = 1,
    };

    TLLM_LOG_DEBUG(
        "[MNNVL AllReduceTwoShot] Dispatch: grid size: (%d, %d, 1), block_size: 128", numTokens, arNumBlocksPerToken);

#define LAUNCH_ALLREDUCE_KERNEL(WORLD_SIZE, T)                                                                         \
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&arConfig, &twoshotAllreduceKernel<WORLD_SIZE, T>, kernelParams));
    auto dispatchAR = [&](auto* type_ptr) -> bool
    {
        using T = std::remove_pointer_t<decltype(type_ptr)>;
        T** ucPtrs = reinterpret_cast<T**>(params.bufferPtrsDev);
        T* mcastPtr = reinterpret_cast<T*>(params.multicastPtr);
        T* output = reinterpret_cast<T*>(params.output);
        T const* input = reinterpret_cast<T const*>(params.input);
        MnnvlAllReduceKernelParams<T> kernelParams{output, reinterpret_cast<T*>(params.residualOut), input,
            reinterpret_cast<T const*>(params.residualIn), reinterpret_cast<T const*>(params.gamma), ucPtrs,
            reinterpret_cast<T*>(params.bufferPtrLocal), mcastPtr, params.quantOut, params.scaleOut, params.scaleFactor,
            numTokens, tokenDim, params.nRanks, params.rank, static_cast<float>(params.epsilon), params.bufferFlags,
            !params.rmsNormFusion, params.layout, params.sfLeadingDim, quantRows};
        switch (params.nRanks)
        {
        case 2: LAUNCH_ALLREDUCE_KERNEL(2, T); return true;
        case 4: LAUNCH_ALLREDUCE_KERNEL(4, T); return true;
        case 8: LAUNCH_ALLREDUCE_KERNEL(8, T); return true;
        case 16: LAUNCH_ALLREDUCE_KERNEL(16, T); return true;
        case 32: LAUNCH_ALLREDUCE_KERNEL(32, T); return true;
        case 64: LAUNCH_ALLREDUCE_KERNEL(64, T); return true;
        }
        return false;
    };

#undef LAUNCH_ALLREDUCE_KERNEL

    bool launched = (params.dType == tensorrt_llm::DataType::kFLOAT && dispatchAR((float*) nullptr))
        || (params.dType == tensorrt_llm::DataType::kBF16 && dispatchAR((__nv_bfloat16*) nullptr))
        || (params.dType == tensorrt_llm::DataType::kHALF && dispatchAR((__nv_half*) nullptr));
    if (!launched)
    {
        TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] Failed to dispatch twoshotAllreduce kernel.");
    }
    // Launch the rmsnorm lamport kernel if fusion is enabled
    if (params.rmsNormFusion)
    {
        int const accessGroupSize = getAccessGroupSize(params.pattern);
        auto gridConfig
            = capNormClusterSize(adjustGridConfig<true>(numTokens, tokenDim, numEltsPerThread, accessGroupSize),
                tokenDim, numEltsPerThread, accessGroupSize);
        int rnBlockSize = std::get<0>(gridConfig);
        int rnClusterSize = std::get<1>(gridConfig);
        int rnLoadsPerThread = std::get<2>(gridConfig);
        bool rnUseCGA = rnClusterSize > 1 && rnLoadsPerThread == 1;
        if (!rnUseCGA)
        {
            gridConfig = adjustGridConfig<false>(numTokens, tokenDim, numEltsPerThread, accessGroupSize);
            rnBlockSize = std::get<0>(gridConfig);
            rnClusterSize = std::get<1>(gridConfig);
            rnLoadsPerThread = std::get<2>(gridConfig);
        }

        TLLM_CHECK_WITH_INFO(rnBlockSize % accessGroupSize == 0 && (accessGroupSize < 16 || rnLoadsPerThread == 1),
            "[MNNVL AllReduceTwoShot] hidden dimension %d gives %d-thread RMSNorm CTAs (%d loads per thread), not "
            "whole %d-thread access groups of this fusion pattern",
            tokenDim, rnBlockSize, rnLoadsPerThread, accessGroupSize);
        int rnNumThreads = rnClusterSize * rnBlockSize;
        dim3 rnGrid(numTokens, rnClusterSize, 1);
        cudaLaunchConfig_t rnConfig;
        cudaLaunchAttribute rnAttrs[2];
        rnConfig.stream = params.stream;
        rnConfig.gridDim = rnGrid;
        rnConfig.blockDim = rnBlockSize;
        rnConfig.attrs = rnAttrs;
        rnAttrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        rnAttrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL() ? 1 : 0;
        rnConfig.numAttrs = 1U;
        if (rnUseCGA)
        {
            rnAttrs[1].id = cudaLaunchAttributeClusterDimension;
            rnAttrs[1].val.clusterDim.x = 1;
            rnAttrs[1].val.clusterDim.y = rnClusterSize;
            rnAttrs[1].val.clusterDim.z = 1;
            rnConfig.numAttrs = 2U;
        }
        int const dimPadded = divUp(tokenDim, numEltsPerThread * rnNumThreads) * numEltsPerThread * rnNumThreads;
        int const iters = dimPadded / rnNumThreads;

        size_t const smemSize = 3 * rnBlockSize * iters * getDTypeSize(params.dType);

        TLLM_LOG_DEBUG(
            "[MNNVL AllReduceTwoShotRMSNorm] Dispatch: grid size: (%d, %d, 1), block_size: %d, cluster_size: %d, "
            "loads_per_thread: %d, "
            "threads_needed: %d",
            numTokens, rnClusterSize, rnBlockSize, rnClusterSize, rnLoadsPerThread, divUp(tokenDim, numEltsPerThread));

#define RUN_RMSNORM_KERNEL(T, PATTERN, USE_CGA, LOADS_PER_THREAD)                                                      \
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(&rmsNormLamport<T, PATTERN, USE_CGA, LOADS_PER_THREAD>,                       \
        cudaFuncAttributeMaxDynamicSharedMemorySize, smemSize));                                                       \
    rnConfig.dynamicSmemBytes = smemSize;                                                                              \
    TLLM_CUDA_CHECK(                                                                                                   \
        cudaLaunchKernelEx(&rnConfig, &rmsNormLamport<T, PATTERN, USE_CGA, LOADS_PER_THREAD>, kernelParams));

#define DISPATCH_RMSNORM_PATTERN(T, USE_CGA, LOADS_PER_THREAD)                                                         \
    if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNorm)                                       \
    {                                                                                                                  \
        RUN_RMSNORM_KERNEL(T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNorm, USE_CGA, LOADS_PER_THREAD);       \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8Quant)                          \
    {                                                                                                                  \
        RUN_RMSNORM_KERNEL(                                                                                            \
            T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8Quant, USE_CGA, LOADS_PER_THREAD);              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant)                       \
    {                                                                                                                  \
        RUN_RMSNORM_KERNEL(                                                                                            \
            T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant, USE_CGA, LOADS_PER_THREAD);           \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP4Quant)                          \
    {                                                                                                                  \
        if constexpr (!std::is_same_v<T, float>)                                                                       \
        {                                                                                                              \
            RUN_RMSNORM_KERNEL(                                                                                        \
                T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP4Quant, USE_CGA, LOADS_PER_THREAD);          \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] NVFP4 quantization does not support FP32 input.");   \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant)                       \
    {                                                                                                                  \
        if constexpr (!std::is_same_v<T, float>)                                                                       \
        {                                                                                                              \
            RUN_RMSNORM_KERNEL(                                                                                        \
                T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant, USE_CGA, LOADS_PER_THREAD);       \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] NVFP4 quantization does not support FP32 input.");   \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARRMSNorm)                                          \
    {                                                                                                                  \
        RUN_RMSNORM_KERNEL(T, ar_fusion::AllReduceFusionPattern::kARRMSNorm, USE_CGA, LOADS_PER_THREAD);               \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScale)                             \
    {                                                                                                                  \
        if constexpr (!std::is_same_v<T, float>)                                                                       \
        {                                                                                                              \
            RUN_RMSNORM_KERNEL(                                                                                        \
                T, ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScale, USE_CGA, LOADS_PER_THREAD);             \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] FP8 block-scale quant needs FP16/BF16 input.");      \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScaleR128c4)                       \
    {                                                                                                                  \
        if constexpr (std::is_same_v<T, __nv_bfloat16>)                                                                \
        {                                                                                                              \
            RUN_RMSNORM_KERNEL(                                                                                        \
                T, ar_fusion::AllReduceFusionPattern::kARRMSNormFP8BlockScaleR128c4, USE_CGA, LOADS_PER_THREAD);       \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] FP8 block-scale R128c4 quant needs BF16 input.");    \
        }                                                                                                              \
    }                                                                                                                  \
    else if (params.pattern == ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4)               \
    {                                                                                                                  \
        if constexpr (std::is_same_v<T, __nv_bfloat16>)                                                                \
        {                                                                                                              \
            RUN_RMSNORM_KERNEL(T, ar_fusion::AllReduceFusionPattern::kARResidualRMSNormFP8BlockScaleR128c4, USE_CGA,   \
                LOADS_PER_THREAD);                                                                                     \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] FP8 block-scale R128c4 quant needs BF16 input.");    \
        }                                                                                                              \
    }                                                                                                                  \
    else                                                                                                               \
    {                                                                                                                  \
        TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] Unsupported RMSNorm fusion pattern.");                   \
    }

        // C++ 17 does not support capturing structured bindings
        auto dispatchRN = [&, rnLoadsPerThread](auto* type_ptr)
        {
            using T = std::remove_pointer_t<decltype(type_ptr)>;
            MnnvlAllReduceKernelParams<T> kernelParams{reinterpret_cast<T*>(params.output),
                reinterpret_cast<T*>(params.residualOut), reinterpret_cast<T const*>(params.input),
                reinterpret_cast<T const*>(params.residualIn), reinterpret_cast<T const*>(params.gamma),
                reinterpret_cast<T**>(params.bufferPtrsDev), reinterpret_cast<T*>(params.bufferPtrLocal),
                reinterpret_cast<T*>(params.multicastPtr), params.quantOut, params.scaleOut, params.scaleFactor,
                numTokens, tokenDim, params.nRanks, params.rank, static_cast<float>(params.epsilon), params.bufferFlags,
                false, params.layout, params.sfLeadingDim, quantRows};
            if (rnUseCGA)
            {
                DISPATCH_RMSNORM_PATTERN(T, true, 1);
            }
            else
            {
                switch (rnLoadsPerThread)
                {
                case 1: DISPATCH_RMSNORM_PATTERN(T, false, 1); break;
                case 2: DISPATCH_RMSNORM_PATTERN(T, false, 2); break;
                case 3: DISPATCH_RMSNORM_PATTERN(T, false, 3); break;
                case 4: DISPATCH_RMSNORM_PATTERN(T, false, 4); break;
                case 5: DISPATCH_RMSNORM_PATTERN(T, false, 5); break;
                case 6: DISPATCH_RMSNORM_PATTERN(T, false, 6); break;
                case 7: DISPATCH_RMSNORM_PATTERN(T, false, 7); break;
                case 8: DISPATCH_RMSNORM_PATTERN(T, false, 8); break;
                default: return false;
                }
            }
            return true;
        };

        launched = (params.dType == tensorrt_llm::DataType::kFLOAT && dispatchRN((float*) nullptr))
            || (params.dType == tensorrt_llm::DataType::kBF16 && dispatchRN((__nv_bfloat16*) nullptr))
            || (params.dType == tensorrt_llm::DataType::kHALF && dispatchRN((__nv_half*) nullptr));
        if (!launched)
        {
            TLLM_CHECK_WITH_INFO(false, "[MNNVL AllReduceTwoShot] Failed to dispatch rmsnorm lamport kernel.");
        }
#undef RUN_RMSNORM_KERNEL
#undef DISPATCH_RMSNORM_PATTERN
    }
}

} // namespace kernels::mnnvl

TRTLLM_NAMESPACE_END
