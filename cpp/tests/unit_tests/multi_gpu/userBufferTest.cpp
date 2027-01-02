/*
 * Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.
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

#include "tensorrt_llm/kernels/userbuffers/ub_interface.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#if ENABLE_MULTI_DEVICE
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <vector>
#endif

namespace mpi = tensorrt_llm::mpi;
namespace tr = tensorrt_llm::runtime;

namespace
{
struct ProcessLifetimeUbBuffers
{
    tr::ub::UBBuffer first;
    tr::ub::UBBuffer second;
    size_t capacityBytes{0};
};

ProcessLifetimeUbBuffers& getSharedTestUbBuffers(size_t requiredBytes)
{
    static ProcessLifetimeUbBuffers shared;
    if (shared.first.invalid() || shared.second.invalid() || shared.capacityBytes < requiredBytes)
    {
        size_t const allocBytes = std::max<size_t>(requiredBytes, 256 * 1024);
        shared.first = tr::ub::ub_allocate(allocBytes);
        shared.second = tr::ub::ub_allocate(allocBytes);
        shared.capacityBytes = allocBytes;
    }
    return shared;
}
} // namespace

TEST(UserBuffer, basic)
{
    if (!tr::ub::ub_supported())
    {
        GTEST_SKIP() << "UserBuffer is not supported";
    }
    if (!tr::ub::ub_is_initialized())
    {
        EXPECT_FALSE(tr::ub::ub_mc_supported());
    }
    auto& comm = mpi::MpiComm::world();
    auto world_size = comm.getSize();
    auto rank = comm.getRank();
    ASSERT_EQ(world_size % 2, 0) << "Requires even world size (got " << world_size << ")";
    int deviceCount = 0;
    ASSERT_EQ(cudaGetDeviceCount(&deviceCount), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(rank % deviceCount), cudaSuccess);

    tr::ub::ub_initialize(world_size);
    EXPECT_EQ(tr::ub::ub_is_initialized(), true);
    EXPECT_NE(tr::ub::ub_comm(), nullptr);
    auto& sharedBuffers = getSharedTestUbBuffers(1024);
    void* p0 = sharedBuffers.first.addr;
    void* p1 = sharedBuffers.second.addr;
    EXPECT_NE(p0, nullptr);
    EXPECT_NE(p1, nullptr);
    EXPECT_EQ(tr::ub::ub_get(0).invalid(), false);
    EXPECT_EQ(tr::ub::ub_get(1).invalid(), false);

#if ENABLE_MULTI_DEVICE
    auto* ubComm = tr::ub::ub_comm();
    int const originalUseMc = ubComm->use_mc;
    bool const expectedMc = originalUseMc != 0;
    EXPECT_EQ(tr::ub::ub_mc_supported(), expectedMc);
    ubComm->use_mc = 0;
    EXPECT_TRUE(tr::ub::ub_supported());
    EXPECT_FALSE(tr::ub::ub_mc_supported());
    ubComm->use_mc = originalUseMc;
    EXPECT_EQ(tr::ub::ub_mc_supported(), expectedMc);
#endif

    tr::ub::ub_deallocate(p0);
    tr::ub::ub_deallocate(p1);
}

#if ENABLE_MULTI_DEVICE
namespace
{
namespace tk = tensorrt_llm::kernels;

bool withinTolerance(float actual, float expected, float tolerance)
{
    return std::fabs(actual - expected) <= tolerance;
}

float fp8E4m3StepTolerance(float expectedRaw, float scaleVal)
{
    float const absRaw = std::fabs(expectedRaw);
    float const step
        = (absRaw >= std::ldexp(1.0f, -6)) ? std::ldexp(1.0f, std::ilogb(absRaw) - 3) : std::ldexp(1.0f, -9);
    return step * scaleVal * 1.01f + 1e-5f;
}

bool allRanksTrue(mpi::MpiComm const& mpiComm, bool localVal)
{
    int const local = localVal ? 1 : 0;
    int global = 0;
    mpiComm.allreduce(&local, &global, 1, mpi::MpiType::kINT32, mpi::MpiOp::MIN);
    return global != 0;
}

void selectWorkerDevice(int worldSize, int rank)
{
    int numDevices = 0;
    TLLM_CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices > 1)
    {
        tr::WorldConfig const worldConfig(worldSize, 1, 1, rank, numDevices);
        TLLM_CUDA_CHECK(cudaSetDevice(worldConfig.getDevice()));
    }
}

int runNarrowFusedRmsNormChecks(tr::ub::communicator* activeComm, tr::ub::UBBuffer const& ubIn,
    tr::ub::UBBuffer const& ubOut, int rank, int numTokens, int hiddenSize, int oneshotMode)
{
    constexpr int kIters = 10;
    size_t const elements = static_cast<size_t>(numTokens) * hiddenSize;
    size_t const bytes = elements * sizeof(half);
    float const eps = 1e-6f;
    float const scaleVal = 0.1f;

    half* devResidualIn = nullptr;
    half* devResidualOut = nullptr;
    half* devGamma = nullptr;
    float* devScale = nullptr;
    half* devScratch = nullptr;
    size_t const delayBytes = 16 * 1024 * 1024;
    TLLM_CUDA_CHECK(cudaMalloc(&devResidualIn, bytes));
    TLLM_CUDA_CHECK(cudaMalloc(&devResidualOut, bytes));
    TLLM_CUDA_CHECK(cudaMalloc(&devGamma, hiddenSize * sizeof(half)));
    TLLM_CUDA_CHECK(cudaMalloc(&devScale, sizeof(float)));
    if (rank == 1)
    {
        TLLM_CUDA_CHECK(cudaMalloc(&devScratch, delayBytes));
    }

    std::vector<half> hostRank0(elements);
    std::vector<half> hostRank1(elements);
    std::vector<half> hostPoison(elements, __float2half(-7.0f));
    std::vector<half> hostResidual(elements);
    std::vector<half> hostGamma(hiddenSize);
    std::vector<half> hostExpectedSum(elements);
    for (size_t idx = 0; idx < elements; ++idx)
    {
        int const col = static_cast<int>(idx % static_cast<size_t>(hiddenSize));
        float const v0 = (col >= 256) ? 4.0f : static_cast<float>((static_cast<int>(idx) % 7) - 3) * 0.25f;
        float const v1 = static_cast<float>((static_cast<int>(idx) % 5) - 2) * 0.35f;
        float const vr = static_cast<float>((static_cast<int>(idx) % 9) - 4) * 0.2f;
        hostRank0[idx] = __float2half(v0);
        hostRank1[idx] = __float2half(v1);
        hostResidual[idx] = __float2half(vr);
        hostExpectedSum[idx] = __float2half(__half2float(__hadd(hostRank0[idx], hostRank1[idx])) + vr);
    }
    for (int col = 0; col < hiddenSize; ++col)
    {
        hostGamma[col] = __float2half(0.75f + 0.05f * static_cast<float>(col % 5));
    }

    std::vector<float> refNorm(elements);
    for (int tok = 0; tok < numTokens; ++tok)
    {
        float var = 0.0f;
        for (int col = 0; col < hiddenSize; ++col)
        {
            float const val = __half2float(hostExpectedSum[tok * hiddenSize + col]);
            var += val * val;
        }
        float const invRms = 1.0f / std::sqrt(var / static_cast<float>(hiddenSize) + eps);
        for (int col = 0; col < hiddenSize; ++col)
        {
            float const val = __half2float(hostExpectedSum[tok * hiddenSize + col]);
            refNorm[tok * hiddenSize + col] = val * invRms * __half2float(hostGamma[col]);
        }
    }

    TLLM_CUDA_CHECK(cudaMemcpy(devResidualIn, hostResidual.data(), bytes, cudaMemcpyHostToDevice));
    TLLM_CUDA_CHECK(cudaMemcpy(devGamma, hostGamma.data(), hiddenSize * sizeof(half), cudaMemcpyHostToDevice));
    TLLM_CUDA_CHECK(cudaMemcpy(devScale, &scaleVal, sizeof(float), cudaMemcpyHostToDevice));

    std::vector<half> hostGotRes(elements);
    std::vector<half> hostGotGatheredRes(elements);
    std::vector<half> hostGotNorm(elements);
    std::vector<__nv_fp8_e4m3> hostGotQuant(elements);

    auto const& localInput = (rank == 0) ? hostRank0 : hostRank1;
    auto prepareInput = [&]()
    {
        TLLM_CUDA_CHECK(cudaMemsetAsync(ubOut.addr, 0x5a, bytes, nullptr));
        TLLM_CUDA_CHECK(cudaMemsetAsync(devResidualOut, 0x5a, bytes, nullptr));
        if (rank == 1)
        {
            TLLM_CUDA_CHECK(cudaMemcpy(ubIn.addr, hostPoison.data(), bytes, cudaMemcpyHostToDevice));
            TLLM_CUDA_CHECK(cudaMemsetAsync(devScratch, 0xa5, delayBytes, nullptr));
        }
        TLLM_CUDA_CHECK(cudaMemcpyAsync(ubIn.addr, localInput.data(), bytes, cudaMemcpyHostToDevice, nullptr));
    };

    int const origOneshot = activeComm->oneshot;
    activeComm->oneshot = oneshotMode;
    int mismatches = 0;

    for (int iter = 0; iter < kIters; ++iter)
    {
        prepareInput();
        tk::ub::allreduce2_userbuff_rmsnorm_launcher(ubIn.handle, 0, ubOut.handle, 0, elements, hiddenSize, nullptr,
            devGamma, eps, devResidualIn, devResidualOut, tensorrt_llm::DataType::kHALF, activeComm, nullptr);
        tk::ub::allgather2_userbuff_residual_launcher(
            ubIn.handle, 0, elements, hiddenSize, devResidualOut, tensorrt_llm::DataType::kHALF, activeComm, nullptr);
        TLLM_CUDA_CHECK(cudaDeviceSynchronize());

        TLLM_CUDA_CHECK(cudaMemcpy(hostGotRes.data(), devResidualOut, bytes, cudaMemcpyDeviceToHost));
        TLLM_CUDA_CHECK(cudaMemcpy(hostGotGatheredRes.data(), ubIn.addr, bytes, cudaMemcpyDeviceToHost));
        TLLM_CUDA_CHECK(cudaMemcpy(hostGotNorm.data(), ubOut.addr, bytes, cudaMemcpyDeviceToHost));
        for (size_t idx = 0; idx < elements; ++idx)
        {
            bool const ownsRow = (oneshotMode == 1)
                || ((idx / hiddenSize) / (numTokens / activeComm->tp_size) == static_cast<size_t>(rank));
            if (ownsRow && !withinTolerance(__half2float(hostGotRes[idx]), __half2float(hostExpectedSum[idx]), 2e-2f))
            {
                ++mismatches;
            }
            if (!withinTolerance(__half2float(hostGotGatheredRes[idx]), __half2float(hostExpectedSum[idx]), 2e-2f))
            {
                ++mismatches;
            }
            if (!withinTolerance(__half2float(hostGotNorm[idx]), refNorm[idx], 5e-2f))
            {
                ++mismatches;
            }
        }

        prepareInput();
        tk::ub::allreduce2_userbuff_inplace_rmsnorm_quant_launcher(ubIn.handle, 0, ubOut.handle, 0, elements,
            hiddenSize, nullptr, devGamma, eps, devScale, devResidualIn, devResidualOut, tensorrt_llm::DataType::kHALF,
            activeComm, nullptr);
        tk::ub::allgather2_userbuff_residual_launcher(
            ubIn.handle, 0, elements, hiddenSize, devResidualOut, tensorrt_llm::DataType::kHALF, activeComm, nullptr);
        TLLM_CUDA_CHECK(cudaDeviceSynchronize());

        TLLM_CUDA_CHECK(cudaMemcpy(hostGotRes.data(), devResidualOut, bytes, cudaMemcpyDeviceToHost));
        TLLM_CUDA_CHECK(cudaMemcpy(hostGotGatheredRes.data(), ubIn.addr, bytes, cudaMemcpyDeviceToHost));
        TLLM_CUDA_CHECK(
            cudaMemcpy(hostGotQuant.data(), ubOut.addr, elements * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToHost));
        for (size_t idx = 0; idx < elements; ++idx)
        {
            bool const ownsRow = (oneshotMode == 1)
                || ((idx / hiddenSize) / (numTokens / activeComm->tp_size) == static_cast<size_t>(rank));
            if (ownsRow && !withinTolerance(__half2float(hostGotRes[idx]), __half2float(hostExpectedSum[idx]), 2e-2f))
            {
                ++mismatches;
            }
            if (!withinTolerance(__half2float(hostGotGatheredRes[idx]), __half2float(hostExpectedSum[idx]), 2e-2f))
            {
                ++mismatches;
            }
            float const expectedRaw = static_cast<float>(__nv_fp8_e4m3(refNorm[idx] / scaleVal));
            float const expectedQuant = expectedRaw * scaleVal;
            float const quantTol = fp8E4m3StepTolerance(expectedRaw, scaleVal);
            if (!withinTolerance(static_cast<float>(hostGotQuant[idx]) * scaleVal, expectedQuant, quantTol))
            {
                ++mismatches;
            }
        }
    }

    activeComm->oneshot = origOneshot;
    if (devScratch != nullptr)
    {
        TLLM_CUDA_CHECK(cudaFree(devScratch));
    }
    TLLM_CUDA_CHECK(cudaFree(devScale));
    TLLM_CUDA_CHECK(cudaFree(devGamma));
    TLLM_CUDA_CHECK(cudaFree(devResidualOut));
    TLLM_CUDA_CHECK(cudaFree(devResidualIn));
    return mismatches;
}
} // namespace

TEST(UserBuffer, launchSmsFlagCapacity)
{
    constexpr int kFlagCapacity = 2 * MAX_NVLINK * MAX_SMS;

    EXPECT_EQ(tk::ub::compute_launch_sms(2, 16), 16);
    EXPECT_EQ(tk::ub::compute_launch_sms(2, 64), MAX_SMS);

    int const tp72Sms = tk::ub::compute_launch_sms(72, MAX_SMS);
    EXPECT_EQ(tp72Sms, 28);
    EXPECT_LE(72 * tp72Sms, kFlagCapacity);
}

TEST(UserBuffer, narrowHiddenStridedBarrier)
{
    auto& mpiComm = mpi::MpiComm::world();
    int const worldSize = mpiComm.getSize();
    int const rank = mpiComm.getRank();
    if (worldSize != 2)
    {
        GTEST_SKIP() << "Requires 2 ranks (got " << worldSize << ")";
    }
    selectWorkerDevice(worldSize, rank);
    if (!allRanksTrue(mpiComm, tr::ub::ub_supported()))
    {
        GTEST_SKIP() << "UserBuffer is not supported";
    }

    tr::ub::ub_initialize(worldSize);
    auto* comm = tr::ub::ub_comm();
    ASSERT_NE(comm, nullptr);
    if (!allRanksTrue(mpiComm, comm->use_mc != 0))
    {
        GTEST_SKIP() << "Requires multicast UserBuffer communicator";
    }

    constexpr int kNumTokens = 16;
    constexpr int kHiddenSize = 8;
    constexpr int kMixedWarpHiddenSize = 272;
    constexpr size_t kBytes = static_cast<size_t>(kNumTokens) * kMixedWarpHiddenSize * sizeof(half);
    auto& sharedBuffers = getSharedTestUbBuffers(kBytes);
    auto const& ubIn = sharedBuffers.first;
    auto const& ubOut = sharedBuffers.second;
    ASSERT_FALSE(ubIn.invalid());
    ASSERT_FALSE(ubOut.invalid());

    // Narrow hidden (hiddenSize = 8 -> blockDim.x = 1 < RANKS = 2) exercises strided peer sync and single-thread
    // reduction; hiddenSize = 272 (blockDim.x = 34) exercises a full warp plus a 2-thread trailing warp.
    int const narrowOneshotMismatches
        = runNarrowFusedRmsNormChecks(comm, ubIn, ubOut, rank, kNumTokens, kHiddenSize, 1);
    int const narrowTwoshotMismatches
        = runNarrowFusedRmsNormChecks(comm, ubIn, ubOut, rank, kNumTokens, kHiddenSize, 0);
    int const mixedWarpOneshotMismatches
        = runNarrowFusedRmsNormChecks(comm, ubIn, ubOut, rank, kNumTokens, kMixedWarpHiddenSize, 1);
    int const mixedWarpTwoshotMismatches
        = runNarrowFusedRmsNormChecks(comm, ubIn, ubOut, rank, kNumTokens, kMixedWarpHiddenSize, 0);

    EXPECT_EQ(narrowOneshotMismatches, 0);
    EXPECT_EQ(narrowTwoshotMismatches, 0);
    EXPECT_EQ(mixedWarpOneshotMismatches, 0);
    EXPECT_EQ(mixedWarpTwoshotMismatches, 0);
}

TEST(UserBuffer, nonMulticastInplaceRwAndRr)
{
    auto& mpiComm = mpi::MpiComm::world();
    int const worldSize = mpiComm.getSize();
    int const rank = mpiComm.getRank();
    if (worldSize != 2)
    {
        GTEST_SKIP() << "Requires 2 ranks (got " << worldSize << ")";
    }
    selectWorkerDevice(worldSize, rank);
    if (!allRanksTrue(mpiComm, tr::ub::ub_supported()))
    {
        GTEST_SKIP() << "UserBuffer is not supported";
    }

    tr::ub::ub_initialize(worldSize);
    auto* comm = tr::ub::ub_comm();
    ASSERT_NE(comm, nullptr);

    size_t const tileLines = static_cast<size_t>(std::max(comm->threads / 32, worldSize)) * 32;
    size_t const totalElements = std::max<size_t>(32768, tileLines * static_cast<size_t>(worldSize) * 8);
    size_t const partialTileElements = (tileLines + tileLines / 2 + 1) * 8;
    size_t const bytes = totalElements * sizeof(half);
    auto& sharedBuffers = getSharedTestUbBuffers(bytes);
    auto const& ubBuf = sharedBuffers.first;
    ASSERT_FALSE(ubBuf.invalid());

    std::vector<half> hostRank0(totalElements);
    std::vector<half> hostRank1(totalElements);
    std::vector<half> hostExpected(totalElements);
    std::vector<half> hostLocalInput(totalElements);
    std::vector<half> hostGot(totalElements);
    for (size_t idx = 0; idx < totalElements; ++idx)
    {
        hostRank0[idx] = __float2half(static_cast<float>((static_cast<int>(idx) % 7) - 3) * 0.25f);
        hostRank1[idx] = __float2half(static_cast<float>((static_cast<int>(idx) % 5) - 2) * 0.35f);
        hostExpected[idx] = __hadd(hostRank0[idx], hostRank1[idx]);
    }

    half const guardSentinel = __float2half(rank == 0 ? 7.5f : -9.25f);
    int const origUseMc = comm->use_mc;
    int const origUseRr = comm->use_rr_kernel;
    int mismatches = 0;
    auto runInplaceMode = [&](size_t sliceElements)
    {
        auto const& baseInput = (rank == 0) ? hostRank0 : hostRank1;
        std::copy(baseInput.begin(), baseInput.begin() + sliceElements, hostLocalInput.begin());
        std::fill(hostLocalInput.begin() + sliceElements, hostLocalInput.end(), guardSentinel);
        for (int iter = 0; iter < 10; ++iter)
        {
            TLLM_CUDA_CHECK(cudaMemcpy(ubBuf.addr, hostLocalInput.data(), bytes, cudaMemcpyHostToDevice));
            tk::ub::allreduce2_userbuff_inplace_launcher(
                ubBuf.handle, 0, sliceElements, tensorrt_llm::DataType::kHALF, comm, nullptr);
            TLLM_CUDA_CHECK(cudaDeviceSynchronize());

            TLLM_CUDA_CHECK(cudaMemcpy(hostGot.data(), ubBuf.addr, bytes, cudaMemcpyDeviceToHost));
            for (size_t idx = 0; idx < sliceElements; ++idx)
            {
                if (!withinTolerance(__half2float(hostGot[idx]), __half2float(hostExpected[idx]), 2e-2f))
                {
                    ++mismatches;
                }
            }
            for (size_t idx = sliceElements; idx < totalElements; ++idx)
            {
                if (!withinTolerance(__half2float(hostGot[idx]), __half2float(guardSentinel), 0.0f))
                {
                    ++mismatches;
                }
            }
        }
    };

    comm->use_mc = 0;
    for (int rrMode : {0, 1})
    {
        comm->use_rr_kernel = rrMode;
        runInplaceMode(totalElements);
        if (rrMode == 1)
        {
            runInplaceMode(partialTileElements);
        }
    }
    if (allRanksTrue(mpiComm, origUseMc != 0 && (comm->memflags[ubBuf.handle] & UB_MEM_MC_CREATED) != 0))
    {
        comm->use_mc = 1;
        runInplaceMode(totalElements);
    }

    comm->use_mc = origUseMc;
    comm->use_rr_kernel = origUseRr;
    EXPECT_EQ(mismatches, 0);
}
#endif
