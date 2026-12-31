/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <initializer_list>
#include <optional>
#include <utility>

namespace
{

std::atomic<int> sReportedRuntime{0};
using VersionFunction = ncclResult_t (*)(int*);

std::vector<ncclComm_t>& observedCommunicators()
{
    static std::vector<ncclComm_t> communicators;
    return communicators;
}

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
        auto const& session = tensorrt_llm::mpi::MpiComm::session();
        if (session.getSize() != kGroupSize)
        {
            GTEST_SKIP() << "Requires eight MPI ranks on one SM103 node";
        }
        ASSERT_EQ(::testing::UnitTest::GetInstance()->test_to_run_count(), 1)
            << "Each guard case must run in a fresh MPI process group";
        mRank = session.getRank();
        ASSERT_EQ(cudaSetDevice(mRank), cudaSuccess);
        if (tensorrt_llm::common::getSMVersion() != 103)
        {
            GTEST_SKIP() << "Requires SM103 GPUs";
        }
        ASSERT_NE(realVersionFunction(), nullptr);
        int realVersion = 0;
        ASSERT_EQ(realVersionFunction()(&realVersion), ncclSuccess);
        if (realVersion < NCCL_VERSION(2, 31, 2))
        {
            GTEST_SKIP() << "Requires an NCCL runtime supporting the tuned communicator";
        }
        std::set<int> ranks;
        for (int groupRank = 0; groupRank < kGroupSize; ++groupRank)
        {
            ranks.insert(groupRank);
            mGroup.push_back(groupRank);
        }
        mBaseComm = tensorrt_llm::getComm(ranks);
        ASSERT_NE(mBaseComm, nullptr);
        ASSERT_EQ(mBaseComm, tensorrt_llm::getComm(ranks, 0));
        auto warmup = torch::ones({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, mRank));
        NCCLCHECK_THROW(ncclAllReduce(warmup.data_ptr(), warmup.mutable_data_ptr(), 1, ncclInt32, ncclSum, *mBaseComm,
            at::cuda::getCurrentCUDAStream()));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        mBaseCount = communicatorCount(mRank);
        ASSERT_GT(mBaseCount, 0);
    }

    torch::Tensor makeInput(std::int64_t outputElements = kOutputElements, at::ScalarType dtype = at::kBFloat16)
    {
        return torch::full(
            {kGroupSize * outputElements}, mRank + 1, torch::TensorOptions().dtype(dtype).device(torch::kCUDA, mRank));
    }

    void checkCommunicators(std::initializer_list<bool> tuned)
    {
        ASSERT_EQ(observedCommunicators().size(), tuned.size());
        size_t index = 0;
        for (bool const expected : tuned)
        {
            EXPECT_EQ(observedCommunicators()[index++] != *mBaseComm, expected);
        }
    }

    void checkGuard(int reportedVersion, std::int64_t additionalCommunicators)
    {
        sReportedRuntime.store(reportedVersion);
        auto input = makeInput();
        for (int increment = 0; increment < 2; ++increment)
        {
            observedCommunicators().clear();
            auto output = tensorrt_llm::torch_ext::reducescatter(input, std::nullopt, mGroup);
            auto const expected = kGroupSize * (kGroupSize + 1) / 2 + kGroupSize * increment;
            EXPECT_EQ(output.numel(), kOutputElements);
            EXPECT_TRUE(output.eq(expected).all().item<bool>());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(communicatorCount(mRank), mBaseCount + additionalCommunicators);
            checkCommunicators({additionalCommunicators != 0});
            input.add_(1);
        }
    }

    void checkGraph(bool tuned)
    {
        auto input = makeInput();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto const stream = at::cuda::getStreamFromPool();
        at::cuda::CUDAGraph graph;
        torch::Tensor output;
        observedCommunicators().clear();
        {
            c10::cuda::CUDAStreamGuard const guard(stream);
            graph.capture_begin();
            output = tensorrt_llm::torch_ext::reducescatter(input, std::nullopt, mGroup);
            graph.capture_end();
        }
        graph.replay();
        EXPECT_TRUE(output.eq(kGroupSize * (kGroupSize + 1) / 2).all().item<bool>());
        EXPECT_EQ(communicatorCount(mRank), mBaseCount + (tuned ? 1 : 0));
        checkCommunicators({tuned});
    }

    void checkRouting()
    {
        auto const inside = makeInput();
        auto const outside = makeInput(kOutputElements / 4);
        auto const half = makeInput(kOutputElements, at::kHalf);
        for (auto const& [input, tuned] :
            std::vector<std::pair<torch::Tensor, bool>>{{inside, true}, {outside, false}, {half, false}})
        {
            observedCommunicators().clear();
            auto const output = tensorrt_llm::torch_ext::reducescatter(input, std::nullopt, mGroup);
            EXPECT_TRUE(output.eq(kGroupSize * (kGroupSize + 1) / 2).all().item<bool>());
            checkCommunicators({tuned});
        }
        observedCommunicators().clear();
        auto const outputs = tensorrt_llm::torch_ext::reducescatter_list({inside, half}, std::nullopt, mGroup);
        for (auto const& output : outputs)
        {
            EXPECT_TRUE(output.eq(kGroupSize * (kGroupSize + 1) / 2).all().item<bool>());
        }
        checkCommunicators({true, false});
    }

    static constexpr int kGroupSize = 8;
    static constexpr std::int64_t kOutputElements = 2 * 1024 * 1024;
    int mRank{0};
    std::int64_t mBaseCount{0};
    torch::List<std::int64_t> mGroup;
    std::shared_ptr<ncclComm_t> mBaseComm;
};

TEST_F(ReduceScatterPrefillTest, DisabledByDefault)
{
    checkGuard(NCCL_VERSION(2, 32, 6), 0);
}

TEST_F(ReduceScatterPrefillTest, DisabledBelowLowerBound)
{
    checkGuard(NCCL_VERSION(2, 30, 99), 0);
}

TEST_F(ReduceScatterPrefillTest, DisabledWithoutLaunchOrdering)
{
    checkGuard(NCCL_VERSION(2, 32, 6), 0);
}

TEST_F(ReduceScatterPrefillTest, EnabledBelowUpperBound)
{
    sReportedRuntime.store(NCCL_VERSION(2, 32, 6));
    checkGraph(false);
    checkGuard(NCCL_VERSION(2, 32, 6), 1);
    checkRouting();
    checkGraph(true);
}

TEST_F(ReduceScatterPrefillTest, DisabledAtUpperBound)
{
    checkGuard(mRank == 0 ? NCCL_VERSION(2, 32, 7) : NCCL_VERSION(2, 32, 6), 0);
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

extern "C" ncclResult_t ncclReduceScatter(void const* sendbuff, void* recvbuff, size_t recvcount,
    ncclDataType_t datatype, ncclRedOp_t operation, ncclComm_t communicator, cudaStream_t stream)
{
    observedCommunicators().push_back(communicator);
    static auto const function = reinterpret_cast<decltype(&ncclReduceScatter)>(dlsym(RTLD_NEXT, "ncclReduceScatter"));
    return function ? function(sendbuff, recvbuff, recvcount, datatype, operation, communicator, stream)
                    : ncclSystemError;
}
