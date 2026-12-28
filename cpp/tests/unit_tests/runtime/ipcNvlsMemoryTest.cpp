/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "tensorrt_llm/runtime/ipcNvlsMemory.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace tr = tensorrt_llm::runtime;

namespace
{
struct SetupGatherState
{
    std::mutex mutex;
    std::condition_variable ready;
    std::array<std::vector<int64_t>, 2> outcomes;
    std::array<int, 2> exchanges{};
    int arrivals = 0;
};

class SetupTestRendezvous : public tr::IpcNvlsRendezvous
{
public:
    SetupTestRendezvous(int rank, SetupGatherState& state)
        : mRank(rank)
        , mState(state)
    {
    }

    tr::IpcNvlsHandle* allocate(size_t) const override
    {
        throw std::logic_error("Unexpected allocation during local setup");
    }

    void barrier() const override
    {
        throw std::logic_error("Unexpected barrier during local setup");
    }

    std::vector<int64_t> allGather(std::vector<int64_t> const& values) const override
    {
        std::unique_lock<std::mutex> lock(mState.mutex);
        mState.outcomes.at(mRank) = values;
        ++mState.exchanges.at(mRank);
        ++mState.arrivals;
        mState.ready.notify_all();
        if (!mState.ready.wait_for(lock, std::chrono::seconds(5), [&] { return mState.arrivals == size(); }))
        {
            throw std::runtime_error("A rank skipped the setup outcome exchange");
        }
        std::vector<int64_t> result;
        for (auto const& outcome : mState.outcomes)
        {
            result.insert(result.end(), outcome.begin(), outcome.end());
        }
        return result;
    }

    int rank() const override
    {
        return mRank;
    }

    int size() const override
    {
        return 2;
    }

    uintptr_t identity() const override
    {
        return reinterpret_cast<uintptr_t>(&mState);
    }

    tr::IpcNvlsRendezvousKind kind() const override
    {
        return tr::IpcNvlsRendezvousKind::kMPI;
    }

    std::string describe() const override
    {
        return "setup fault injection";
    }

private:
    int mRank;
    SetupGatherState& mState;
};

TEST(IpcNvlsRendezvousTest, LocalSetupFailureReachesEveryRank)
{
    // -1 is the successful control; either rank can fail before the next collective.
    for (int failingRank : {-1, 0, 1})
    {
        SCOPED_TRACE(failingRank);
        SetupGatherState state;
        std::array<std::string, 2> errors;
        std::array<bool, 2> continued{};
        std::array<std::thread, 2> workers;
        for (int rank = 0; rank < 2; ++rank)
        {
            workers[rank] = std::thread(
                [&, rank]
                {
                    SetupTestRendezvous rendezvous(rank, state);
                    try
                    {
                        rendezvous.runLocalSetup("barrier initialization",
                            [&]
                            {
                                if (rank == failingRank)
                                {
                                    throw std::runtime_error("Injected CUDA setup failure");
                                }
                            });
                        continued[rank] = true;
                    }
                    catch (std::exception const& error)
                    {
                        errors[rank] = error.what();
                    }
                });
        }
        for (auto& worker : workers)
        {
            worker.join();
        }
        EXPECT_EQ(state.arrivals, 2);
        for (int rank = 0; rank < 2; ++rank)
        {
            EXPECT_EQ(state.exchanges[rank], 1);
            EXPECT_EQ(continued[rank], failingRank < 0);
            std::string const expected = failingRank < 0 ? ""
                : rank == failingRank
                ? "Injected CUDA setup failure"
                : "NVLS barrier initialization failed on group rank " + std::to_string(failingRank);
            EXPECT_EQ(errors[rank], expected);
        }
    }
}

TEST(IpcNvlsRendezvousTest, AllocationResultAgreesBeforeContinuation)
{
    struct TestCase
    {
        std::array<CUresult, 2> results;
        CUresult expected;
        std::array<std::vector<int64_t>, 2> metadata{};
    };

    constexpr int64_t kPosixHandle = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    constexpr int64_t kFabricHandle = CU_MEM_HANDLE_TYPE_FABRIC;
    // The caller validates handle compatibility after allocation succeeds.
    std::array<TestCase, 8> const cases{{
        {{CUDA_SUCCESS, CUDA_SUCCESS}, CUDA_SUCCESS, {{{kPosixHandle}, {kPosixHandle}}}},
        {{CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS}, CUDA_ERROR_OUT_OF_MEMORY},
        {{CUDA_SUCCESS, CUDA_ERROR_OUT_OF_MEMORY}, CUDA_ERROR_OUT_OF_MEMORY, {{{kPosixHandle}, {kFabricHandle}}}},
        {{CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_INVALID_VALUE}, CUDA_ERROR_INVALID_VALUE,
            {{{kPosixHandle}, {kFabricHandle}}}},
        {{CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_OUT_OF_MEMORY}, CUDA_ERROR_INVALID_VALUE,
            {{{kFabricHandle}, {kPosixHandle}}}},
        {{CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_SUPPORTED}, CUDA_ERROR_INVALID_VALUE},
        {{CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_INVALID_VALUE}, CUDA_ERROR_NOT_SUPPORTED},
        {{CUDA_SUCCESS, CUDA_SUCCESS}, CUDA_SUCCESS, {{{kPosixHandle}, {kFabricHandle}}}},
    }};
    for (auto const& testCase : cases)
    {
        SCOPED_TRACE(::testing::PrintToString(testCase.results));
        SetupGatherState state;
        std::array<CUresult, 2> errors{CUDA_SUCCESS, CUDA_SUCCESS};
        std::array<bool, 2> continued{};
        std::array<bool, 2> unexpectedErrors{};
        std::array<std::vector<int64_t>, 2> gathered;
        std::array<std::thread, 2> workers;
        for (int rank = 0; rank < 2; ++rank)
        {
            workers[rank] = std::thread(
                [&, rank]
                {
                    SetupTestRendezvous rendezvous(rank, state);
                    try
                    {
                        gathered[rank]
                            = rendezvous.checkAllocationResult(testCase.results[rank], testCase.metadata[rank]);
                        continued[rank] = true;
                    }
                    catch (tr::IpcNvlsAllocationError const& error)
                    {
                        errors[rank] = error.result();
                    }
                    catch (std::exception const&)
                    {
                        unexpectedErrors[rank] = true;
                    }
                });
        }
        for (auto& worker : workers)
        {
            worker.join();
        }
        EXPECT_EQ(state.arrivals, 2);
        std::vector<int64_t> expectedPayload;
        if (testCase.expected == CUDA_SUCCESS)
        {
            for (int rank = 0; rank < 2; ++rank)
            {
                expectedPayload.push_back(CUDA_SUCCESS);
                auto const& metadata = testCase.metadata[rank];
                expectedPayload.insert(expectedPayload.end(), metadata.begin(), metadata.end());
            }
        }
        for (int rank = 0; rank < 2; ++rank)
        {
            EXPECT_EQ(state.exchanges[rank], 1);
            EXPECT_EQ(continued[rank], testCase.expected == CUDA_SUCCESS);
            EXPECT_EQ(errors[rank], testCase.expected);
            EXPECT_EQ(gathered[rank], expectedPayload);
            EXPECT_FALSE(unexpectedErrors[rank]);
        }
    }
}

#if ENABLE_MULTI_DEVICE
// Recompute the static NVLS multicast capability exactly as ipcNvlsSupported()
// must: CUDA driver >= 12010 and CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED on the
// device. Deliberately does NO fabric/IMEX probe -- that is what
// ipcNvlsFabricUsable() adds on top.
bool computeStaticNvlsCapability()
{
    int driverVersion = -1;
    TLLM_CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    if (driverVersion < 12010)
    {
        return false;
    }
    int cudaDev = -1;
    TLLM_CUDA_CHECK(cudaGetDevice(&cudaDev));
    CUdevice device{};
    EXPECT_EQ(cuDeviceGet(&device, cudaDev), CUDA_SUCCESS);
    int multicastSupported = 0;
    EXPECT_EQ(cuDeviceGetAttribute(&multicastSupported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device), CUDA_SUCCESS);
    return multicastSupported != 0;
}
#endif // ENABLE_MULTI_DEVICE

class IpcNvlsMemoryTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
#if !ENABLE_MULTI_DEVICE
        GTEST_SKIP() << "ipcNvls* helpers require ENABLE_MULTI_DEVICE.";
#else
        int deviceCount = 0;
        TLLM_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount == 0)
        {
            GTEST_SKIP() << "No CUDA devices available.";
        }
        // Ensure the CUDA runtime (and primary context) is initialized so the
        // driver-API device attribute query below is valid.
        TLLM_CUDA_CHECK(cudaFree(nullptr));
#endif // ENABLE_MULTI_DEVICE
    }
};

// Regression guard for https://nvbugs/6396420.
//
// ipcNvlsSupported() must report only the *static* multicast capability
// (driver + CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED). It must NOT depend on
// whether the NVLink fabric/IMEX plane is provisioned: single-node NVLS is
// allocated over a POSIX-FD handle and does not need the fabric plane.
//
// PR #15302 folded a fabric probe into ipcNvlsSupported(), which on a
// multicast-capable but fabric-unprovisioned node made it return false. That
// wrongly disabled the single-node NVLS allocator (ipcNvlsAllocate) and fused
// GEMM-allreduce. The fabric probe now lives in ipcNvlsFabricUsable(); if it
// leaks back into ipcNvlsSupported() this assertion fails on such nodes.
TEST_F(IpcNvlsMemoryTest, SupportedReflectsStaticCapabilityOnly)
{
#if ENABLE_MULTI_DEVICE
    EXPECT_EQ(tr::ipcNvlsSupported(), computeStaticNvlsCapability());
#endif // ENABLE_MULTI_DEVICE
}

// Fabric usability is a strict refinement of static capability, so it must
// never be reported as usable when NVLS is not even statically supported.
TEST_F(IpcNvlsMemoryTest, FabricUsableImpliesSupported)
{
#if ENABLE_MULTI_DEVICE
    if (tr::ipcNvlsFabricUsable())
    {
        EXPECT_TRUE(tr::ipcNvlsSupported());
    }
#endif // ENABLE_MULTI_DEVICE
}
} // namespace
