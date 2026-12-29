// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ergo/csrc/expertLayout.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <iterator>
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
#include "ergo/csrc/contextMegaMoe.cuh"
#include "ergo/csrc/decodeMegaMoe.cuh"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace dg = deep_gemm;
namespace layout = deep_gemm::layout;
using Workspace = layout::MegaMoEBuffer;
using U64 = cuuint64_t;

template <int Ranks, int Variant = 0>
struct Schedule;

namespace
{
template <int Ranks, int MaxRows, int Variant, int Replicas = 0>
struct Launch
{
    using Config = Schedule<Ranks, Variant>;
    using PeerMap = layout::SymBuffer<Ranks>;
    static constexpr int kRanks = Ranks;
    static constexpr int kMaxRows = MaxRows;
    static constexpr int kNumSms = 152;
    static constexpr int kExpertsPerRank = kExperts / kRanks + Replicas;
    // The kernels see slots as experts.
    static constexpr int kSlots = kRanks * kExpertsPerRank;
    static constexpr int kBlockM = Config::kBlockM;
    static constexpr int kStoreM = Config::kStoreM;
    static constexpr int kStages = Config::kStages;
    static constexpr int kSmemBytes = Config::kSmemBytes;
    static constexpr int kTile = 128;
    static constexpr int kScaleRows = (kBlockM + 127) / 128 * 128;
    static constexpr int kCluster = 2;
    static constexpr int kThreads = 512;
    static_assert(Config::kCooperative == (kRanks >= 16));
    // Variants 2 (context), 3 and 4 (decode) also run a BF16 shared expert; 3 and 4 cover both ranks of a pair, and 4
    // also stores the partner's rows of its half into the partner's partials.
    static constexpr bool kShared = Variant >= 2;
    static constexpr bool kPairReturn = Variant == 4;
    static_assert(Variant < 3 || Config::kCooperative);
    // Only the decode kernel counts the routes of more than 256 slots.
    static_assert(Replicas == 0 || Variant >= 3);

    // The scheduler uses twice its intermediate width for the gated projection.
    static constexpr int kMaxBlocks = (kMaxRows * kTopK * kRanks + kBlockM - 1) / kBlockM + kExpertsPerRank;
    static constexpr int kLiveBlocks
        = dg::sched::get_num_max_live_pool_blocks(kMaxBlocks, kNumSms, kHidden, kIntermediate / 2);
    static constexpr int kAlignment = layout::kLCMCandidateBlockM;
    static constexpr int kRing = ((kLiveBlocks * kBlockM + kAlignment - 1) / kAlignment) * kAlignment;
    static constexpr int kSfRing = layout::get_num_sf_ring_tokens(kRing, kBlockM);
    // Each expert sends a partial squared norm per output tile, alongside its weighted BF16 rows.
    static constexpr int64_t kNormBytes = kTopK * kMaxRows * (kHidden / kTile) * sizeof(float);
    // The context kernel keeps the partials per pool row, with one counter per pool block, and sends one sum.
    static constexpr int64_t kPoolTokens
        = layout::get_num_max_pool_tokens<int64_t>(kRanks, kMaxRows, kTopK, kExpertsPerRank);
    static constexpr int64_t kPartialBytes = Variant == 0 || Variant >= 3
        ? 0
        : kPoolTokens * (kHidden / kTile) * sizeof(float) + (kPoolTokens / kBlockM + 1) * sizeof(uint32_t);

    static constexpr auto kKernel = []
    {
        if constexpr (Variant == 0)
        {
            return &dg::sm100_fp8_fp4_mega_moe_impl<kMaxRows, kHidden, kIntermediate, kSlots,
                /*kNumSharedExperts=*/0, kTopK, kBlockM, kTile, kTile, kStoreM, /*SF_BLOCK_M=*/kScaleRows, kTile, kRing,
                kSfRing, kStages, kHidden, /*kNumDispatchThreads=*/128, /*kNumNonEpilogueThreads=*/128,
                /*kNumEpilogueThreads=*/256, kNumSms, kRanks,
                /*kActivationClamp=*/1.F, /*kFastMath=*/true, /*kUseSiTU=*/false, /*kSiTUBeta=*/0.F,
                /*kSiTULinearBeta=*/0.F, cutlass::detail::float_e2m1_unpacksmem_t, /*kZeroSkip=*/false,
                /*kHasShared=*/false, /*kRelu2=*/true, /*kTrtllmWeights=*/true>;
        }
        else if constexpr (Variant >= 3)
        {
            // This rank's 4096-wide half of the paired BF16 shared expert, one unit of the scheduler.
            return &dg::sm100_fp8_fp4_decode_mega_moe_impl<kMaxRows, kHidden, kIntermediate, kSlots,
                /*kNumSharedExperts=*/1, kTopK, kBlockM, kTile, kTile, kStoreM, /*SF_BLOCK_M=*/kScaleRows, kTile, kRing,
                kSfRing, kStages, kHidden, /*kNumDispatchThreads=*/128, /*kNumNonEpilogueThreads=*/128,
                /*kNumEpilogueThreads=*/256, kNumSms, kRanks,
                /*kActivationClamp=*/1.F, /*kFastMath=*/true, /*kUseSiTU=*/false, /*kSiTUBeta=*/0.F,
                /*kSiTULinearBeta=*/0.F, cutlass::detail::float_e2m1_unpacksmem_t, /*kZeroSkip=*/false,
                /*kHasShared=*/true, /*kRelu2=*/true, /*kTrtllmWeights=*/true, kPairReturn>;
        }
        else
        {
            // Variant 2 also runs the 8192-wide BF16 shared expert, as two 4096-wide units of the scheduler.
            return &dg::sm100_fp8_fp4_context_mega_moe_impl < kMaxRows, kHidden, kIntermediate, kSlots,
                   /*kNumSharedExperts=*/Variant == 2 ? 2 : 0, kTopK, kBlockM, kTile, kTile, kStoreM,
                   /*SF_BLOCK_M=*/kScaleRows, kTile, kRing, kSfRing, kStages, kHidden, /*kNumDispatchThreads=*/128,
                   /*kNumNonEpilogueThreads=*/128,
                   /*kNumEpilogueThreads=*/256, kNumSms, kRanks,
                   /*kActivationClamp=*/1.F, /*kFastMath=*/true, /*kUseSiTU=*/false, /*kSiTUBeta=*/0.F,
                   /*kSiTULinearBeta=*/0.F, cutlass::detail::float_e2m1_unpacksmem_t, /*kZeroSkip=*/false,
                   /*kHasShared=*/Variant == 2, /*kRelu2=*/true, /*kTrtllmWeights=*/true > ;
        }
    }();

    static Workspace workspace(void* ptr)
    {
        return Workspace(
            ptr, kHidden, kIntermediate, kRanks, kSlots, kMaxRows, kTopK, kRing, kSfRing, /*with_sf=*/true);
    }

    template <size_t N>
    static bool encode(CUtensorMap& map, void const* ptr, CUtensorMapDataType type, bool swizzle, U64 const (&dims)[N],
        U64 const (&strides)[N - 1], unsigned const (&box)[N])
    {
        constexpr unsigned step[]{1, 1, 1, 1};
        return cuTensorMapEncodeTiled(&map, type, N, const_cast<void*>(ptr), dims, strides, box, step,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
            == CUDA_SUCCESS;
    }

    static bool activation(CUtensorMap& map, void* ptr, U64 width, unsigned rows)
    {
        return encode<2>(
            map, ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, /*swizzle=*/true, {width, kRing}, {width}, {kTile, rows});
    }

    // FlashInfer stores logical row 4a+b at 8b+a within each group of 32 rows.
    // The strided tensor maps undo the weight and scale shuffles during the load.
    static bool projection(
        CUtensorMap& weight, CUtensorMap& scales, void const* matrix, void const* matrixScales, U64 n, U64 k)
    {
        U64 const stride = k / 2;
        return encode<4>(weight, matrix, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, /*swizzle=*/true,
                   {k, 4, 8, kExpertsPerRank * n / 32}, {8 * stride, stride, 32 * stride}, {kTile, 4, 8, 4})
            && encode<4>(scales, matrixScales, CU_TENSOR_MAP_DATA_TYPE_INT32, /*swizzle=*/false,
                {4, 4, 8, kExpertsPerRank * (n / kTile) * (k / kTile)}, {128, 16, 512}, {4, 4, 8, 1});
    }

    // BF16 [rows, cols] row-major in 64-column (128-byte) swizzled boxes of `box` rows.
    static bool bf16Rows(CUtensorMap& map, void const* ptr, U64 rows, U64 cols, unsigned box)
    {
        return encode<2>(
            map, ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, /*swizzle=*/true, {cols, rows}, {cols * 2}, {64U, box});
    }

    static bool inputMaps(CUtensorMap& input, CUtensorMap& scales, void* tokens, void* tokenScales, U64 k)
    {
        return activation(input, tokens, k, kBlockM / 2)
            && encode<2>(scales, tokenScales, CU_TENSOR_MAP_DATA_TYPE_INT32, /*swizzle=*/false, {kSfRing, k / kTile},
                {4 * kSfRing}, {kScaleRows, 1});
    }

    static cudaLaunchConfig_t configure(cudaLaunchAttribute (&attr)[2], cudaStream_t stream)
    {
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim = {kCluster, 1, 1};
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(kNumSms);
        cfg.blockDim = dim3(kThreads);
        cfg.dynamicSmemBytes = kSmemBytes;
        cfg.stream = stream;
        cfg.numAttrs = 1;
        if constexpr (Config::kCooperative)
        {
            attr[1].id = cudaLaunchAttributeCooperative;
            attr[1].val.cooperative = 1;
            cfg.numAttrs = 2;
        }
        cfg.attrs = attr;
        return cfg;
    }

    struct VerifyActMaps
    {
        CUtensorMap l1[4];
        CUtensorMap l2[4];
    };

    static bool encodePartialMaps(VerifyActMaps& maps, void* first, void* second)
    {
        static_assert(kBlockM == 128);
        for (unsigned i = 0; i < std::size(maps.l1); ++i)
        {
            constexpr unsigned sizes[] = {8U, 16U, 32U, 48U};
            unsigned const rows = sizes[i];
            if (!activation(maps.l1[i], first, kHidden, rows) || !activation(maps.l2[i], second, kIntermediate, rows))
            {
                return false;
            }
        }
        return true;
    }

    static bool probeSucceeded(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            // The fallback must not see the probe error when it checks its first launch.
            cudaGetLastError();
            return false;
        }
        return true;
    }

    static ExpertLayout getLayout()
    {
        auto const arena = workspace(nullptr);
        return {arena.get_num_bytes() + kNormBytes + kPartialBytes,
            reinterpret_cast<int64_t>(arena.input_token_buffer.base),
            reinterpret_cast<int64_t>(arena.input_sf_buffer.base),
            reinterpret_cast<int64_t>(arena.input_topk_idx_buffer.base),
            reinterpret_cast<int64_t>(arena.input_topk_weights_buffer.base)};
    }

    static bool supports(void* scratch)
    {
        int device;
        cudaDeviceProp prop{};
        if (!probeSucceeded(cudaGetDevice(&device)) || !probeSucceeded(cudaGetDeviceProperties(&prop, device))
            || (Config::kCooperative && !prop.cooperativeLaunch) || prop.major != 10 || prop.minor != 3
            || prop.multiProcessorCount != kNumSms || prop.sharedMemPerBlockOptin < kSmemBytes
            || !probeSucceeded(cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes)))
        {
            return false;
        }
        cudaLaunchAttribute attr[2]{};
        auto cfg = configure(attr, nullptr);
        int clusters = 0;
        int blocks = 0;
        VerifyActMaps maps;
        CUtensorMap weight, scales;
        if constexpr (Config::kCooperative)
        {
            if (!encodePartialMaps(maps, scratch, scratch)
                || !probeSucceeded(
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kKernel, kThreads, kSmemBytes))
                || blocks == 0)
            {
                return false;
            }
        }
        if (!projection(weight, scales, scratch, scratch, kIntermediate, kHidden)
            || !projection(weight, scales, scratch, scratch, kHidden, kIntermediate)
            || (kShared && !bf16Rows(weight, scratch, kHidden, kHidden, kTile)))
        {
            return false;
        }
        // Every CTA has to reside at once to reach the cross-rank barrier.
        return probeSucceeded(cudaOccupancyMaxActiveClusters(&clusters, kKernel, &cfg))
            && clusters >= kNumSms / kCluster;
    }

    static cudaError_t run(std::array<int64_t, kRanks> const& addresses, int rank, void const* fc1,
        void const* fc1Scales, void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon,
        unsigned timeoutSeconds, void* output, cudaStream_t stream, SharedOperands const* shared = nullptr)
    {
        // Only the shared variants take, and require, the shared expert's operands.
        if ((shared != nullptr) != kShared)
        {
            return cudaErrorInvalidValue;
        }
        auto arena = workspace(reinterpret_cast<void*>(addresses[rank]));
        PeerMap peers(addresses, rank);
        VerifyActMaps maps;
        CUtensorMap a1, sf1, w1, sw1, inter, a2, sf2, w2, sw2;
        if (!inputMaps(a1, sf1, arena.l1_token_buffer.base, arena.l1_sf_buffer.base, kHidden)
            || !projection(w1, sw1, fc1, fc1Scales, kIntermediate, kHidden)
            || !activation(inter, arena.l2_token_buffer.base, kIntermediate, kStoreM)
            || !inputMaps(a2, sf2, arena.l2_token_buffer.base, arena.l2_sf_buffer.base, kIntermediate)
            || !projection(w2, sw2, fc2, fc2Scales, kHidden, kIntermediate))
        {
            return cudaErrorInvalidValue;
        }
        cudaLaunchAttribute attr[2]{};
        auto cfg = configure(attr, stream);
        dg::ExpertNormParams norm{gamma, epsilon};
        if constexpr (Config::kCooperative)
        {
            if (!encodePartialMaps(maps, arena.l1_token_buffer.base, arena.l2_token_buffer.base))
            {
                return cudaErrorInvalidValue;
            }
            if constexpr (Variant >= 3)
            {
                // The paired shared expert covers both ranks' rows: [2 x rows, hidden] in and out, the
                // [inter, hidden] up and [hidden, inter] down halves, and the [2 x rows, inter] intermediate.
                // Variant 4 writes the output with plain stores into this rank's and the partner's pair partials.
                U64 const pairRows = 2 * static_cast<U64>(rows);
                CUtensorMap sx, sup, sstore, sload, sout, sdown;
                if (!bf16Rows(sx, shared->x, pairRows, kHidden, kBlockM / 2)
                    || !bf16Rows(sup, shared->up, kIntermediate, kHidden, kTile)
                    || !bf16Rows(sstore, shared->inter, pairRows, kIntermediate, kStoreM)
                    || !bf16Rows(sload, shared->inter, pairRows, kIntermediate, kBlockM / 2)
                    || !bf16Rows(sout, shared->out, pairRows, kHidden, kStoreM)
                    || !bf16Rows(sdown, shared->down, kHidden, kIntermediate, kTile))
                {
                    return cudaErrorInvalidValue;
                }
                return cudaLaunchKernelEx(&cfg, kKernel, output, norm, static_cast<uint32_t>(rows), timeoutSeconds,
                    peers, a1, sf1, w1, sw1, inter, a2, sf2, w2, sw2, maps.l1[0], maps.l1[1], maps.l1[2], maps.l1[3],
                    inter, maps.l2[0], maps.l2[1], maps.l2[2], maps.l2[3], sx, sup, sstore, sload, sout, sdown,
                    kPairReturn ? shared->out : nullptr);
            }
            else
            {
                // The layout uses the shared expert arguments for eight partial activation maps.
                return cudaLaunchKernelEx(&cfg, kKernel, output, norm, static_cast<uint32_t>(rows), timeoutSeconds,
                    peers, a1, sf1, w1, sw1, inter, a2, sf2, w2, sw2, maps.l1[0], maps.l1[1], maps.l1[2], maps.l1[3],
                    inter, maps.l2[0], maps.l2[1], maps.l2[2], maps.l2[3]);
            }
        }
        else
        {
            // Shared slots: input, -, up, -, intermediate store, intermediate load, output store, down, -. Without
            // a shared expert they hold valid maps that the kernel never reads.
            CUtensorMap sx = a1, sup = w1, sstore = inter, sload = a2, sout = sf2, sdown = w2;
            if (shared != nullptr
                && (!bf16Rows(sx, shared->x, rows, kHidden, kBlockM / 2)
                    || !bf16Rows(sup, shared->up, kHidden, kHidden, kTile)
                    || !bf16Rows(sstore, shared->inter, rows, kHidden, kStoreM)
                    || !bf16Rows(sload, shared->inter, rows, kHidden, kBlockM / 2)
                    || !bf16Rows(sout, shared->out, rows, kHidden, kStoreM)
                    || !bf16Rows(sdown, shared->down, kHidden, kHidden, kTile)))
            {
                return cudaErrorInvalidValue;
            }
            return cudaLaunchKernelEx(&cfg, kKernel, output, norm, static_cast<uint32_t>(rows), timeoutSeconds, peers,
                a1, sf1, w1, sw1, inter, a2, sf2, w2, sw2, sx, sf1, sup, sw1, sstore, sload, sout, sdown, sw2);
        }
    }
};
} // namespace

template <int Ranks, int MaxRows, int Variant, int Replicas>
ExpertLayout ExpertGroup<Ranks, MaxRows, Variant, Replicas>::layout()
{
    return Launch<Ranks, MaxRows, Variant, Replicas>::getLayout();
}

template <int Ranks, int MaxRows, int Variant, int Replicas>
bool ExpertGroup<Ranks, MaxRows, Variant, Replicas>::supported(void* scratch)
{
    return Launch<Ranks, MaxRows, Variant, Replicas>::supports(scratch);
}

template <int Ranks, int MaxRows, int Variant, int Replicas>
cudaError_t ExpertGroup<Ranks, MaxRows, Variant, Replicas>::launch(Peers const& addresses, int rank, void const* fc1,
    void const* fc1Scales, void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon,
    unsigned timeoutSeconds, void* output, cudaStream_t stream)
{
    return Launch<Ranks, MaxRows, Variant, Replicas>::run(
        addresses, rank, fc1, fc1Scales, fc2, fc2Scales, gamma, rows, epsilon, timeoutSeconds, output, stream);
}
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
