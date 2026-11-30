/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <torch/library.h>

#undef TORCH_LIBRARY_FRAGMENT
#define TORCH_LIBRARY_FRAGMENT(namespaceName, libraryName)                                                             \
    [[maybe_unused]] static void defineReduceScatterSchemas(torch::Library& libraryName)
#undef TORCH_LIBRARY_IMPL
#define TORCH_LIBRARY_IMPL(namespaceName, dispatchKey, libraryName)                                                    \
    [[maybe_unused]] static void defineReduceScatterImplementations(torch::Library& libraryName)

#include "tensorrt_llm/thop/reducescatterOp.cpp"

#undef TORCH_LIBRARY_FRAGMENT
#undef TORCH_LIBRARY_IMPL

#include "tensorrt_llm/common/nativeMemory.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <optional>
#include <string>

namespace
{

std::atomic<int> sReportedRuntime{0};
using VersionFunction = ncclResult_t (*)(int*);

VersionFunction realVersionFunction()
{
    static auto const function = reinterpret_cast<VersionFunction>(dlsym(RTLD_NEXT, "ncclGetVersion"));
    return function;
}

std::int64_t communicatorCount(int device)
{
    for (auto const& [label, usage] : tensorrt_llm::common::getNativeMemoryUsage(device))
    {
        if (label == tensorrt_llm::common::nativeMemoryLabels::kNcclCommunicators)
        {
            return usage.count;
        }
    }
    return 0;
}

class ReduceScatterPrefillTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(::testing::UnitTest::GetInstance()->test_to_run_count(), 1)
            << "Each guard case must run in a fresh MPI process group";
        auto const& session = tensorrt_llm::mpi::MpiComm::session();
        ASSERT_EQ(session.getSize(), kGroupSize);
        mRank = session.getRank();
        ASSERT_EQ(cudaSetDevice(mRank), cudaSuccess);
        auto const* properties = at::cuda::getCurrentDeviceProperties();
        ASSERT_EQ(properties->major, 10);
        ASSERT_EQ(properties->minor, 3);
        ASSERT_NE(realVersionFunction(), nullptr);
        int realVersion = 0;
        ASSERT_EQ(realVersionFunction()(&realVersion), ncclSuccess);
        ASSERT_GE(realVersion, NCCL_VERSION(2, 31, 2));
        if (auto const* previous = std::getenv("TRTLLM_ENABLE_PREFILL_REDUCESCATTER"))
        {
            mPreviousFlag = previous;
        }
        std::set<int> ranks;
        for (int groupRank = 0; groupRank < kGroupSize; ++groupRank)
        {
            ranks.insert(groupRank);
            mGroup.push_back(groupRank);
        }
        mBaseComm = tensorrt_llm::getComm(ranks);
        ASSERT_NE(mBaseComm, nullptr);
        mBaseCount = communicatorCount(mRank);
        ASSERT_GT(mBaseCount, 0);
    }

    void TearDown() override
    {
        sReportedRuntime.store(0);
        if (mPreviousFlag)
        {
            setenv("TRTLLM_ENABLE_PREFILL_REDUCESCATTER", mPreviousFlag->c_str(), 1);
        }
        else
        {
            unsetenv("TRTLLM_ENABLE_PREFILL_REDUCESCATTER");
        }
    }

    void checkGuard(char const* enabled, int reportedVersion, std::int64_t additionalCommunicators)
    {
        if (enabled)
        {
            ASSERT_EQ(setenv("TRTLLM_ENABLE_PREFILL_REDUCESCATTER", enabled, 1), 0);
        }
        else
        {
            ASSERT_EQ(unsetenv("TRTLLM_ENABLE_PREFILL_REDUCESCATTER"), 0);
        }
        sReportedRuntime.store(reportedVersion);
        constexpr std::int64_t kOutputElements = 2 * 1024 * 1024;
        auto input = torch::full({kGroupSize * kOutputElements}, mRank + 1,
            torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, mRank));
        for (int increment = 0; increment < 2; ++increment)
        {
            auto output = tensorrt_llm::torch_ext::reducescatter(input, std::nullopt, mGroup);
            auto const expected = kGroupSize * (kGroupSize + 1) / 2 + kGroupSize * increment;
            EXPECT_EQ(output.numel(), kOutputElements);
            EXPECT_TRUE(output.eq(expected).all().item<bool>());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(communicatorCount(mRank), mBaseCount + additionalCommunicators);
            input.add_(1);
        }
    }

    static constexpr int kGroupSize = 8;
    int mRank{0};
    std::int64_t mBaseCount{0};
    torch::List<std::int64_t> mGroup;
    std::shared_ptr<ncclComm_t> mBaseComm;
    std::optional<std::string> mPreviousFlag;
};

TEST_F(ReduceScatterPrefillTest, DisabledByDefault)
{
    checkGuard(nullptr, NCCL_VERSION(2, 31, 99), 0);
}

TEST_F(ReduceScatterPrefillTest, DisabledExplicitly)
{
    checkGuard("0", NCCL_VERSION(2, 31, 99), 0);
}

TEST_F(ReduceScatterPrefillTest, EnabledBelowUpperBound)
{
    checkGuard("1", NCCL_VERSION(2, 31, 99), 1);
}

TEST_F(ReduceScatterPrefillTest, DisabledAtUpperBound)
{
    checkGuard("1", NCCL_VERSION(2, 32, 0), 0);
}

} // namespace

extern "C" ncclResult_t ncclGetVersion(int* version)
{
    auto const reported = sReportedRuntime.load();
    if (reported != 0 && version != nullptr)
    {
        *version = reported;
        return ncclSuccess;
    }
    auto const function = realVersionFunction();
    return function ? function(version) : ncclSystemError;
}
