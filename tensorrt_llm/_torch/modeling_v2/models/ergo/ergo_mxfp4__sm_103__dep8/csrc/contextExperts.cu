// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/ergo_mxfp4__sm_103__dep8/csrc/contextExperts.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <stdexcept>

// Host calls only instantiate the fixed, validated layout. Device assertions still trap.
#ifndef __CUDA_ARCH__
#define DG_UNIFIED_ASSERT(cond)                                                                                        \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            throw std::logic_error("Invalid expert workspace geometry");                                               \
        }                                                                                                              \
    } while (0)
#endif
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace
{
namespace dg = deep_gemm;
namespace layout = deep_gemm::layout;
using Workspace = layout::MegaMoEBuffer;
using PeerMap = dg::layout::SymBuffer<kRanks>;
using U64 = cuuint64_t;
constexpr int kNumSms = 152;
constexpr int kTopK = 8;
constexpr int kExperts = kRanks * kExpertsPerRank;
constexpr int kBlockM = 240;
constexpr int kStoreM = 40;
constexpr int kStages = 5;
constexpr int kTile = 128;
constexpr int kCluster = 2;
constexpr int kThreads = 512;
constexpr int kSmemBytes = 224 * 1024;

// The scheduler uses twice its intermediate width for the gated projection.
constexpr int kMaxBlocks = (kMaxRows * kTopK * kRanks + kBlockM - 1) / kBlockM + kExpertsPerRank;
constexpr int kLiveBlocks = dg::sched::get_num_max_live_pool_blocks(kMaxBlocks, kNumSms, kHidden, kIntermediate / 2);
constexpr int kAlignment = layout::kLCMCandidateBlockM;
constexpr int kRing = ((kLiveBlocks * kBlockM + kAlignment - 1) / kAlignment) * kAlignment;
constexpr int kSfRing = layout::get_num_sf_ring_tokens(kRing, kBlockM);
// Each expert sends a partial squared norm per output tile, alongside its weighted BF16 rows.
constexpr int64_t kNormBytes = kTopK * kMaxRows * (kHidden / kTile) * sizeof(float);

constexpr auto kKernel = &dg::sm100_fp8_fp4_mega_moe_impl<kMaxRows, kHidden, kIntermediate, kExperts,
    /*kNumSharedExperts=*/0, kTopK, kBlockM, kTile, kTile, kStoreM, /*SF_BLOCK_M=*/256, kTile, kRing, kSfRing, kStages,
    kHidden, /*kNumDispatchThreads=*/128, /*kNumNonEpilogueThreads=*/128, /*kNumEpilogueThreads=*/256, kNumSms, kRanks,
    /*kActivationClamp=*/1.F, /*kFastMath=*/true, /*kUseSiTU=*/false, /*kSiTUBeta=*/0.F,
    /*kSiTULinearBeta=*/0.F, cutlass::detail::float_e2m1_unpacksmem_t, /*kZeroSkip=*/false, /*kHasShared=*/false,
    /*kRelu2=*/true, /*kTrtllmWeights=*/true>;

Workspace workspace(void* ptr)
{
    return Workspace(ptr, kHidden, kIntermediate, kRanks, kExperts, kMaxRows, kTopK, kRing, kSfRing, /*with_sf=*/true);
}

template <size_t N>
bool encode(CUtensorMap& map, void const* ptr, CUtensorMapDataType type, bool swizzle, U64 const (&dims)[N],
    U64 const (&strides)[N - 1], unsigned const (&box)[N])
{
    constexpr unsigned step[]{1, 1, 1, 1};
    return cuTensorMapEncodeTiled(&map, type, N, const_cast<void*>(ptr), dims, strides, box, step,
               CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        == CUDA_SUCCESS;
}

bool activation(CUtensorMap& map, void* ptr, U64 width, unsigned rows)
{
    return encode<2>(map, ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, /*swizzle=*/true, {width, kRing}, {width}, {kTile, rows});
}

// FlashInfer stores logical row 4a+b at 8b+a within each group of 32 rows.
// The strided tensor maps undo the weight and scale shuffles during the load.
bool projection(CUtensorMap& weight, CUtensorMap& scales, void const* matrix, void const* matrixScales, U64 n, U64 k)
{
    U64 const stride = k / 2;
    return encode<4>(weight, matrix, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, /*swizzle=*/true,
               {k, 4, 8, kExpertsPerRank * n / 32}, {8 * stride, stride, 32 * stride}, {kTile, 4, 8, 4})
        && encode<4>(scales, matrixScales, CU_TENSOR_MAP_DATA_TYPE_INT32, /*swizzle=*/false,
            {4, 4, 8, kExpertsPerRank * (n / kTile) * (k / kTile)}, {128, 16, 512}, {4, 4, 8, 1});
}

bool inputMaps(CUtensorMap& input, CUtensorMap& scales, void* tokens, void* tokenScales, U64 k)
{
    return activation(input, tokens, k, kBlockM / 2)
        && encode<2>(scales, tokenScales, CU_TENSOR_MAP_DATA_TYPE_INT32, /*swizzle=*/false, {kSfRing, k / kTile},
            {4 * kSfRing}, {256, 1});
}

cudaLaunchConfig_t configure(cudaLaunchAttribute& attr, cudaStream_t stream)
{
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {kCluster, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kNumSms);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cfg.numAttrs = 1;
    cfg.attrs = &attr;
    return cfg;
}

bool probeSucceeded(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        // The fallback must not see the probe error when it checks its first launch.
        cudaGetLastError();
        return false;
    }
    return true;
}
} // namespace

ContextLayout contextLayout()
{
    auto const arena = workspace(nullptr);
    return {arena.get_num_bytes() + kNormBytes, reinterpret_cast<int64_t>(arena.input_token_buffer.base),
        reinterpret_cast<int64_t>(arena.input_sf_buffer.base),
        reinterpret_cast<int64_t>(arena.input_topk_idx_buffer.base),
        reinterpret_cast<int64_t>(arena.input_topk_weights_buffer.base)};
}

bool supportsContextExperts(void* scratch)
{
    int device;
    cudaDeviceProp prop{};
    if (!probeSucceeded(cudaGetDevice(&device)) || !probeSucceeded(cudaGetDeviceProperties(&prop, device))
        || prop.major != 10 || prop.minor != 3 || prop.multiProcessorCount != kNumSms
        || prop.sharedMemPerBlockOptin < kSmemBytes
        || !probeSucceeded(cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes)))
    {
        return false;
    }
    cudaLaunchAttribute attr{};
    auto cfg = configure(attr, nullptr);
    int clusters = 0;
    CUtensorMap weight, scales;
    if (!projection(weight, scales, scratch, scratch, kIntermediate, kHidden)
        || !projection(weight, scales, scratch, scratch, kHidden, kIntermediate))
    {
        return false;
    }
    // Every CTA has to reside at once to reach the cross-rank barrier.
    return probeSucceeded(cudaOccupancyMaxActiveClusters(&clusters, kKernel, &cfg)) && clusters >= kNumSms / kCluster;
}

cudaError_t invokeContextExperts(std::array<int64_t, kRanks> const& addresses, int rank, void const* fc1,
    void const* fc1Scales, void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon,
    unsigned timeoutSeconds, void* output, cudaStream_t stream)
{
    auto arena = workspace(reinterpret_cast<void*>(addresses[rank]));
    PeerMap peers(addresses, rank);
    CUtensorMap a1, sf1, w1, sw1, inter, a2, sf2, w2, sw2;
    if (!inputMaps(a1, sf1, arena.l1_token_buffer.base, arena.l1_sf_buffer.base, kHidden)
        || !projection(w1, sw1, fc1, fc1Scales, kIntermediate, kHidden)
        || !activation(inter, arena.l2_token_buffer.base, kIntermediate, kStoreM)
        || !inputMaps(a2, sf2, arena.l2_token_buffer.base, arena.l2_sf_buffer.base, kIntermediate)
        || !projection(w2, sw2, fc2, fc2Scales, kHidden, kIntermediate))
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr{};
    auto cfg = configure(attr, stream);
    dg::ExpertNormParams norm{gamma, epsilon};
    // Shared experts run separately. Supply valid maps for the unused operands.
    return cudaLaunchKernelEx(&cfg, kKernel, output, norm, static_cast<uint32_t>(rows), timeoutSeconds, peers, a1, sf1,
        w1, sw1, inter, a2, sf2, w2, sw2, a1, sf1, w1, sw1, inter, a2, sf2, w2, sw2);
}
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
