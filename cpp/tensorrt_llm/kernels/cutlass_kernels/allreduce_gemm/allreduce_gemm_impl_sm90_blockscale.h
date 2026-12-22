/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
#pragma once

#include "../fp8_blockscale_gemm/ada_blockwise_gemm/sm89_fp8_gemm_1d1d.cuh"
#include "../include/allreduce_gemm_runner.h"
#include "./communication/sm90_allreduce_nvls_warpspecialized.hpp"

#include <algorithm>

#include "cutlass_extensions/gemm_configs.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/runtime/ipcNvlsMemory.h"

TRTLLM_NAMESPACE_BEGIN

namespace kernels::opened_cutlass_kernels
{
namespace detail
{

template <typename GemmKernel, typename CollectiveAllReduce>
CUTLASS_GLOBAL void sm90Fp8BlockScaleGemmAllReduceKernel(uint32_t shapeM, uint32_t shapeN, uint32_t shapeK,
    void const* a, void const* b, void* d, float const* scalesA, float const* scalesB,
    typename CollectiveAllReduce::Params allReduceParams, uint32_t tilesM, uint32_t tilesN)
{
    // All ranks launch the same cooperatively resident workers. Each worker
    // visits the same ordered tile sequence, so a peer tile can never be
    // stranded behind a wave of CTAs spinning on it.
    for (uint32_t tile = blockIdx.x; tile < tilesM * tilesN; tile += gridDim.x)
    {
        uint32_t const tileM = tile % tilesM;
        uint32_t const tileN = tile / tilesM;
        GemmKernel gemm(tileM, tileN);
        gemm.invoke(shapeM, shapeN, shapeK, a, b, d, scalesA, scalesB);

        if (allReduceParams.world_size > 1)
        {
            // Publish every writer's tile stores through the leader's system release.
            __syncthreads();
            int const tileIndex = allReduceParams.tile_layout(tileM, tileN);
            using SystemBarrier = typename CollectiveAllReduce::SystemBarrier;
            SystemBarrier::template arrive_inc<cuda::thread_scope::thread_scope_system>(allReduceParams.barrier_params,
                threadIdx.x, tileIndex, allReduceParams.rank, allReduceParams.world_size);

            constexpr uint32_t kNamedBarrier = 0;
            CollectiveAllReduce collectiveAllReduce(allReduceParams, kNamedBarrier);
            auto const problemShape = cute::make_shape(shapeM, shapeN, shapeK, 1);
            auto const tileCoord = cute::make_coord(tileM, tileN, 0, 0);
            collectiveAllReduce.gather_reduce_broadcast(problemShape, tileCoord, threadIdx.x);
            collectiveAllReduce.tile_global_sync(problemShape, tileCoord, threadIdx.x);
        }
        __syncthreads();
    }
}

} // namespace detail

//! Hopper FP8 block-scaled GEMM followed by a tile-granular NVLS all-reduce.
//!
//! This consumes the existing Hopper FP8_BLOCK_SCALES representation: E4M3
//! operands, FP32 1x128 activation scales, and FP32 128x128 weight scales.
//! Hopper has no native MXFP8 block-scaled MMA, so each K=128 partial is scaled
//! before it is accumulated by AdaBlockwiseGemmKernel.
template <typename GemmTraits>
class GemmAllReduceImplBlockScaleSm90 : public GemmAllReduceImplInterface
{
public:
    using ElementA = typename GemmTraits::ElementA;
    using ElementB = typename GemmTraits::ElementB;
    using ElementD = typename GemmTraits::ElementD;
    using ElementSFA = typename GemmTraits::ElementSFA;
    using ElementSFB = typename GemmTraits::ElementSFB;
    using LayoutD = typename GemmTraits::LayoutD;
    using TileShapeMNK = typename GemmTraits::TileShape_MNK;

    static_assert(std::is_same_v<ElementA, cutlass::float_e4m3_t>);
    static_assert(std::is_same_v<ElementB, cutlass::float_e4m3_t>);
    static_assert(std::is_same_v<ElementD, cutlass::bfloat16_t>);
    static_assert(std::is_same_v<ElementSFA, float>);
    static_assert(std::is_same_v<ElementSFB, float>);
    static_assert(std::is_same_v<LayoutD, cutlass::layout::RowMajor>);

    static constexpr int kTileM = cute::size<0>(TileShapeMNK{});
    static constexpr int kTileN = cute::size<1>(TileShapeMNK{});
    static constexpr int kTileK = cute::size<2>(TileShapeMNK{});
    static constexpr int kStages = 3;

    using BlockScaleTraits
        = ada_blockwise_gemm::AdaBlockwiseGemmTraits<ElementA, ElementD, float, float, kStages, kTileM, kTileN, kTileK>;
    using BlockScaleGemm = ada_blockwise_gemm::AdaBlockwiseGemmKernel<BlockScaleTraits>;
    using StrideD = cutlass::gemm::TagToStrideC_t<LayoutD>;
    using TileBarrier = cutlass::MulticastSystemBarrier<cutlass::detail::SyncNoOp, true>;
    using CollectiveAllReduce
        = cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized<ElementD,
            BlockScaleTraits::kThreadCount, 4, TileShapeMNK, StrideD, TileBarrier, LayoutD, false /* OneShot */,
            true /* SyncTwoRankTileReuse */>;

    class PersistentWorkspace : public PersistentWorkspaceInterface
    {
    public:
        using BarrierT = typename TileBarrier::T;

        PersistentWorkspace(int64_t m, int64_t n, runtime::IpcNvlsRendezvousPtr rendezvous)
            : mRendezvous(std::move(rendezvous))
            , mNumElements(m * n)
            , mNumTileBarriers(CollectiveAllReduce::get_num_barrier_flags(m, n))
            , mNumCompletionBarriers(mNumTileBarriers)
        {
            TLLM_CHECK_WITH_INFO(m > 0 && n > 0, "GEMM dimensions must be positive");
            TLLM_CHECK_WITH_INFO(mRendezvous != nullptr, "NVLS rendezvous must not be null");
        }

        void allocate() override
        {
            auto kernel = detail::sm90Fp8BlockScaleGemmAllReduceKernel<BlockScaleGemm, CollectiveAllReduce>;
            int device = 0, multiprocessors = 0, cooperative = 0, blocksPerSm = 0;
            mRendezvous->runLocalSetup("FP8 GEMM+allreduce launch setup",
                [&]
                {
                    TLLM_CUDA_CHECK(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BlockScaleTraits::kSmemSize));
                    TLLM_CUDA_CHECK(cudaGetDevice(&device));
                    TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
                    TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
                    TLLM_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &blocksPerSm, kernel, BlockScaleTraits::kThreadCount, BlockScaleTraits::kSmemSize));
                });
            auto capacities = mRendezvous->allGather({cooperative ? blocksPerSm * multiprocessors : 0});
            mWorkerCount = *std::min_element(capacities.begin(), capacities.end());
            TLLM_CHECK_WITH_INFO(
                mWorkerCount > 0, "SM90 FP8 block-scaled GEMM requires cooperative launch support on every rank");
            mTileBarriers.reset(mNumTileBarriers, mRendezvous);
            mCompletionBarriers.reset(mNumCompletionBarriers, mRendezvous);
            if (mRendezvous->size() == 2)
            {
                mStageBuffer.reset(mNumElements, mRendezvous);
            }

            mRendezvous->runLocalSetup("GEMM+allreduce barrier initialization",
                [&]
                {
                    TLLM_CUDA_CHECK(cudaMemset(
                        mTileBarriers.getUnicastPointer(), 0, mTileBarriers.getCapacity() * sizeof(BarrierT)));
                    TLLM_CUDA_CHECK(cudaMemset(mCompletionBarriers.getUnicastPointer(), 0,
                        mCompletionBarriers.getCapacity() * sizeof(BarrierT)));
                    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
                });
        }

        int free() override
        {
            mTileBarriers.free();
            mCompletionBarriers.free();
            mStageBuffer.free();
            return 0;
        }

        size_t size() override
        {
            size_t bytes = (mNumTileBarriers + mNumCompletionBarriers) * sizeof(BarrierT);
            if (mRendezvous->size() == 2)
            {
                bytes += mNumElements * sizeof(ElementD);
            }
            return bytes;
        }

        auto getTileBarrierParams()
        {
            return typename TileBarrier::Params{mTileBarriers.getMulticastPointer(), mTileBarriers.getUnicastPointer()};
        }

        auto getCompletionBarrierParams()
        {
            return typename TileBarrier::Params{
                mCompletionBarriers.getMulticastPointer(), mCompletionBarriers.getUnicastPointer()};
        }

        runtime::IpcNvlsRendezvousPtr mRendezvous;
        int mWorkerCount{0};
        size_t mNumElements;
        size_t mNumTileBarriers;
        size_t mNumCompletionBarriers;
        runtime::DeviceAllocationNvls<BarrierT> mTileBarriers;
        runtime::DeviceAllocationNvls<BarrierT> mCompletionBarriers;
        runtime::DeviceAllocationNvls<ElementD> mStageBuffer;
    };

    explicit GemmAllReduceImplBlockScaleSm90(runtime::IpcNvlsRendezvousPtr rendezvous = nullptr)
        : mRendezvous(std::move(rendezvous))
    {
    }

    std::shared_ptr<PersistentWorkspaceInterface> getPersistentWorkspace(ProblemArgs const& maxProblem) override
    {
        auto const [m, n, k, l] = maxProblem.problem_size;
        TLLM_CHECK_WITH_INFO(l == 1, "Batched GEMM is not supported");
        auto rendezvous = mRendezvous ? mRendezvous : runtime::makeMpiIpcNvlsRendezvous(maxProblem.ranks);
        return std::make_shared<PersistentWorkspace>(m, n, std::move(rendezvous));
    }

    int run(ProblemArgs const& problem, cudaStream_t stream) override
    {
        auto const [m, n, k, l] = problem.problem_size;
        TLLM_CHECK_WITH_INFO(l == 1, "Batched GEMM is not supported");
        auto const worldSize = static_cast<int>(problem.ranks.size());
        TLLM_CHECK_WITH_INFO(worldSize >= 1 && worldSize <= CollectiveAllReduce::MaxRanksPerCollective,
            "SM90 FP8 block-scaled GEMM+allreduce supports between 1 and %d ranks",
            CollectiveAllReduce::MaxRanksPerCollective);
        TLLM_CHECK_WITH_INFO(m >= 0 && n > 0 && k > 0, "Invalid GEMM dimensions");
        if (m == 0)
        {
            return 0;
        }
        TLLM_CHECK_WITH_INFO(n % 8 == 0, "SM90 FP8 block-scaled GEMM requires N to be a multiple of 8");
        TLLM_CHECK_WITH_INFO(problem.A != nullptr && problem.B != nullptr && problem.D != nullptr,
            "SM90 FP8 block-scaled GEMM requires A, B, and D");
        TLLM_CHECK_WITH_INFO(
            reinterpret_cast<uintptr_t>(problem.A) % 16 == 0 && reinterpret_cast<uintptr_t>(problem.B) % 16 == 0,
            "SM90 FP8 block-scaled GEMM operands must be 16-byte aligned");
        TLLM_CHECK_WITH_INFO(problem.A_scale != nullptr && problem.B_scale != nullptr,
            "SM90 FP8 block-scaled GEMM requires A and B scales");
        TLLM_CHECK_WITH_INFO(problem.C == nullptr && problem.alpha == 1.0F && problem.beta == 0.0F
                && problem.alpha_ptr == nullptr && problem.bias == nullptr,
            "SM90 FP8 block-scaled GEMM supports only D = GEMM(A, B)");
        TLLM_CHECK_WITH_INFO(k % BlockScaleTraits::ScaleGranularityK == 0,
            "SM90 FP8 block-scaled GEMM requires K to be a multiple of %d", BlockScaleTraits::ScaleGranularityK);

        TLLM_CHECK_WITH_INFO(
            worldSize != 2 || problem.D_ipc != nullptr, "SM90 FP8 block-scaled GEMM requires D_ipc for two ranks");
        TLLM_CHECK_WITH_INFO(worldSize <= 2 || problem.D_mc != nullptr,
            "SM90 FP8 block-scaled GEMM requires D_mc for more than two ranks");

        auto* workspace = static_cast<PersistentWorkspace*>(problem.workspace);
        TLLM_CHECK_WITH_INFO(worldSize == 1 || workspace != nullptr, "Persistent workspace must not be null");

        if (worldSize > 1)
        {
            size_t const numTiles
                = static_cast<size_t>(cute::ceil_div(m, kTileM)) * static_cast<size_t>(cute::ceil_div(n, kTileN));
            TLLM_CHECK_WITH_INFO(
                numTiles <= workspace->mNumTileBarriers && numTiles <= workspace->mNumCompletionBarriers,
                "SM90 FP8 block-scaled GEMM exceeds workspace barrier capacity");
            TLLM_CHECK_WITH_INFO(static_cast<size_t>(m) * static_cast<size_t>(n) <= workspace->mNumElements,
                "SM90 FP8 block-scaled GEMM exceeds workspace element capacity");
        }

        ElementD* gemmOutput = reinterpret_cast<ElementD*>(problem.D);
        ElementD* multicastGemmOutput = reinterpret_cast<ElementD*>(problem.D_mc);
        ElementD** ipcGemmOutput = reinterpret_cast<ElementD**>(problem.D_ipc);
        if (worldSize > 1 && workspace->mStageBuffer.getCapacity() > 0)
        {
            gemmOutput = workspace->mStageBuffer.getUnicastPointer();
            multicastGemmOutput = workspace->mStageBuffer.getMulticastPointer();
            ipcGemmOutput = workspace->mStageBuffer.getIpcUnicastPointers();
        }

        TLLM_CHECK_WITH_INFO(
            reinterpret_cast<uintptr_t>(gemmOutput) % 16 == 0 && reinterpret_cast<uintptr_t>(problem.D) % 16 == 0,
            "SM90 FP8 block-scaled GEMM output must be 16-byte aligned");

        auto const strideD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
        typename CollectiveAllReduce::Arguments allReduceArguments{multicastGemmOutput,
            reinterpret_cast<ElementD*>(problem.D_mc), ipcGemmOutput, reinterpret_cast<ElementD**>(problem.D_ipc),
            strideD, worldSize > 1 ? workspace->getTileBarrierParams() : typename TileBarrier::Params{},
            worldSize > 1 ? workspace->getCompletionBarrierParams() : typename TileBarrier::Params{}, problem.rank,
            static_cast<int>(problem.ranks.size())};
        auto const allReduceParams
            = CollectiveAllReduce::to_underlying_arguments(cute::make_shape(m, n, k, 1), allReduceArguments);

        uint32_t tilesM = cute::ceil_div(m, kTileM);
        uint32_t tilesN = cute::ceil_div(n, kTileN);
        uint32_t const workers
            = worldSize > 1 ? std::min<uint32_t>(tilesM * tilesN, workspace->mWorkerCount) : tilesM * tilesN;
        dim3 const grid(workers, 1, 1);
        dim3 const block(BlockScaleTraits::kThreadCount, 1, 1);
        constexpr int kSmemSize = BlockScaleTraits::kSmemSize;
        auto kernel = detail::sm90Fp8BlockScaleGemmAllReduceKernel<BlockScaleGemm, CollectiveAllReduce>;
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSize));
        if (worldSize > 1)
        {
            uint32_t shapeM = m, shapeN = n, shapeK = k;
            void const* a = problem.A;
            void const* b = problem.B;
            void* d = gemmOutput;
            auto scalesA = reinterpret_cast<float const*>(problem.A_scale);
            auto scalesB = reinterpret_cast<float const*>(problem.B_scale);
            auto params = allReduceParams;
            void* args[]{&shapeM, &shapeN, &shapeK, &a, &b, &d, &scalesA, &scalesB, &params, &tilesM, &tilesN};
            TLLM_CUDA_CHECK(cudaLaunchCooperativeKernel(
                reinterpret_cast<void const*>(kernel), grid, block, args, kSmemSize, stream));
        }
        else
        {
            kernel<<<grid, block, kSmemSize, stream>>>(m, n, k, problem.A, problem.B, gemmOutput,
                reinterpret_cast<float const*>(problem.A_scale), reinterpret_cast<float const*>(problem.B_scale),
                allReduceParams, tilesM, tilesN);
        }
        TLLM_CUDA_CHECK(cudaGetLastError());
        return 0;
    }

private:
    runtime::IpcNvlsRendezvousPtr mRendezvous;
};

} // namespace kernels::opened_cutlass_kernels

TRTLLM_NAMESPACE_END
