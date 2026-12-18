/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/executor/transferAgent.h"
#include "tensorrt_llm/executor/dataTransceiverState.h"
#include "tensorrt_llm/executor/serialization.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#ifdef TEST_NIXL_BACKEND
#include "directPeerCopy/vmmPool.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"
#include <cuda.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

using namespace tensorrt_llm::executor::kv_cache;

std::vector<std::string> getAvailableBackends()
{
    std::vector<std::string> backends;

#ifdef TEST_NIXL_BACKEND
    backends.push_back("nixl");
#endif

#ifdef TEST_MOONCAKE_BACKEND
    backends.push_back("mooncake");
#endif

    return backends;
}

class RegisteredHostMemory
{
public:
    RegisteredHostMemory(MemoryDescs mems, BaseTransferAgent* agent)
        : mDescs{std::move(mems)}
        , mAgentPtr{agent}
    {
        TLLM_CHECK(mAgentPtr);
        mAgentPtr->registerMemory(mDescs);
    }

    ~RegisteredHostMemory()
    {
        TLLM_CHECK(mAgentPtr);
        mAgentPtr->deregisterMemory(mDescs);
    }

    [[nodiscard]] MemoryDescs const& getDescs() const noexcept
    {
        return mDescs;
    }

private:
    MemoryDescs mDescs;
    BaseTransferAgent* mAgentPtr{};
};

class TransferAgentTest : public ::testing::TestWithParam<std::string> // NOLINT(cppcoreguidelines-pro-type-member-init)
{
public:
    void SetUp() override
    {
        backend = GetParam();
    }

    void TearDown() override {}

    [[nodiscard]] std::unique_ptr<BaseTransferAgent> makeTransferAgent(BaseAgentConfig const& config)
    {
        return tensorrt_llm::executor::kv_cache::makeTransferAgent(backend, &config);
    }

    std::string backend;
};

TEST_P(TransferAgentTest, Basic)
{

    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);

    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);

    std::vector<char> memory0(100, 10);
    std::vector<char> memory1(100, 1);

    RegisteredHostMemory regMem0(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory0}}}, xferAgent0.get());
    RegisteredHostMemory regMem1(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory1}}}, xferAgent1.get());

    // xferAgent0->loadRemoteAgent(agent1);
    auto connectionInfo = xferAgent1->getLocalConnectionInfo();
    xferAgent0->loadRemoteAgent(agent1, connectionInfo);
    bool checked = false;
    do
    {
        checked = xferAgent0->checkRemoteDescs(agent1, regMem1.getDescs());
        // wait for regMem is unpacked by xferAgent0
    } while (!checked);

    TransferRequest writeReq{TransferOp::kWRITE, regMem0.getDescs(), regMem1.getDescs(), agent1};
    auto status = xferAgent0->submitTransferRequests(writeReq);
    TLLM_CHECK(status->wait() == TransferState::kSUCCESS);

    if (backend == "mooncake")
    {
        // Mooncake TcpTransport may signal sender completion before the receiver thread
        // finishes copying into memory1.
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (memory0 != memory1 && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    TLLM_CHECK(memory0 == memory1);
    xferAgent0->invalidateRemoteAgent(agent1);
}

TEST_P(TransferAgentTest, CheckRemoteDescriptorRanges)
{
    if (backend != "nixl")
    {
        GTEST_SKIP() << "NIXL metadata validation";
    }
    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);
    std::vector<char> source(64, 10);
    std::vector<char> destination(128, 1);
    RegisteredHostMemory regSource(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{source}}}, xferAgent0.get());
    RegisteredHostMemory regDestination(
        MemoryDescs{MemoryType::kDRAM, {MemoryDesc{destination.data(), source.size(), 0}}}, xferAgent1.get());
    xferAgent0->loadRemoteAgent(agent1, xferAgent1->getLocalAgentDesc());
    ASSERT_TRUE(xferAgent0->checkRemoteDescs(agent1, regDestination.getDescs()));

    // The backing allocation is large enough, but the requested range exceeds its registration.
    MemoryDescs const overrun{MemoryType::kDRAM, {MemoryDesc{destination.data() + 32, source.size(), 0}}};
    EXPECT_FALSE(xferAgent0->checkRemoteDescs(agent1, overrun));
    EXPECT_EQ(destination, std::vector<char>(128, 1));

    EXPECT_FALSE(xferAgent0->checkRemoteDescs("unknown-agent", regDestination.getDescs()));

    MemoryDescs const subSource{MemoryType::kDRAM, {MemoryDesc{source.data(), 16, 0}}};
    MemoryDescs const subDestination{MemoryType::kDRAM, {MemoryDesc{destination.data() + 16, 16, 0}}};
    EXPECT_TRUE(xferAgent0->checkRemoteDescs(agent1, subDestination));
    TransferRequest const validWrite{TransferOp::kWRITE, subSource, subDestination, agent1};
    auto status = xferAgent0->submitTransferRequests(validWrite);
    ASSERT_EQ(status->wait(), TransferState::kSUCCESS);
    auto expected = std::vector<char>(128, 1);
    std::fill(expected.begin() + 16, expected.begin() + 32, 10);
    EXPECT_EQ(destination, expected);
    xferAgent0->invalidateRemoteAgent(agent1);
}

TEST_P(TransferAgentTest, CheckRemoteDescriptorsAcrossVmmChunks)
{
    if (backend != "nixl")
    {
        GTEST_SKIP() << "NIXL metadata validation";
    }
    constexpr size_t kChunkSize = 64;
    constexpr size_t kTotalSize = 2 * kChunkSize;
    char* destination = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&destination, kTotalSize));
    std::unique_ptr<char, decltype(&cudaFree)> allocation{destination, &cudaFree};
    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);
    RegisteredHostMemory registered(
        MemoryDescs{MemoryType::kVRAM,
            {MemoryDesc{destination, kChunkSize, 0}, MemoryDesc{destination + kChunkSize, kChunkSize, 0}}},
        xferAgent1.get());
    // Advertise a chunked region over two real registrations without requiring a VMM allocator.
    auto const metadata = xferAgent1->getLocalAgentDesc();
    AgentDesc const chunked{
        metadata.getBackendAgentDesc(), {{reinterpret_cast<uintptr_t>(destination), kTotalSize, kChunkSize}}};
    xferAgent0->loadRemoteAgent(agent1, chunked);
    EXPECT_TRUE(
        xferAgent0->checkRemoteDescs(agent1, MemoryDescs{MemoryType::kVRAM, {MemoryDesc{destination, kTotalSize, 0}}}));
    EXPECT_FALSE(xferAgent0->checkRemoteDescs(
        agent1, MemoryDescs{MemoryType::kVRAM, {MemoryDesc{destination, kTotalSize + 1, 0}}}));
    xferAgent0->invalidateRemoteAgent(agent1);
}

TEST_P(TransferAgentTest, Basic2)
{

    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);

    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);

    std::vector<char> memory0(100, 10);
    std::vector<char> memory1(100, 1);

    RegisteredHostMemory regMem0(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory0}}}, xferAgent0.get());
    RegisteredHostMemory regMem1(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory1}}}, xferAgent1.get());

    // xferAgent0->loadRemoteAgent(agent1);
    auto connectionInfo = xferAgent1->getLocalConnectionInfo();
    xferAgent0->loadRemoteAgent(agent1, connectionInfo);
    bool checked = false;
    do
    {
        checked = xferAgent0->checkRemoteDescs(agent1, regMem1.getDescs());
    } while (!checked);

    TransferRequest readReq{TransferOp::kREAD, regMem0.getDescs(), regMem1.getDescs(), agent1};
    auto status = xferAgent0->submitTransferRequests(readReq);
    TLLM_CHECK(status->wait() == TransferState::kSUCCESS);

    TLLM_CHECK(memory0 == memory1);

    xferAgent0->invalidateRemoteAgent(agent1);
}

TEST_P(TransferAgentTest, DeviceMemory)
{

    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);

    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);
    char* dev_ptr0;
    char* dev_ptr1;
    size_t size = 100;
    uint32_t deviceId = 0;
    cudaMalloc(&dev_ptr0, size);
    cudaMalloc(&dev_ptr1, size);
    std::vector<char> memory0(size, 10);
    std::vector<char> memory1(size, 1);
    TLLM_CUDA_CHECK(cudaMemcpy(dev_ptr0, memory0.data(), size, cudaMemcpyHostToDevice));
    TLLM_CUDA_CHECK(cudaMemcpy(dev_ptr1, memory1.data(), size, cudaMemcpyHostToDevice));
    RegisteredHostMemory regMem0(
        MemoryDescs{MemoryType::kVRAM, {MemoryDesc{dev_ptr0, size, deviceId}}}, xferAgent0.get());
    RegisteredHostMemory regMem1(
        MemoryDescs{MemoryType::kVRAM, {MemoryDesc{dev_ptr1, size, deviceId}}}, xferAgent1.get());

    // xferAgent0->loadRemoteAgent(agent1);
    auto connectionInfo = xferAgent1->getLocalConnectionInfo();
    xferAgent0->loadRemoteAgent(agent1, connectionInfo);
    bool checked = false;
    do
    {
        checked = xferAgent0->checkRemoteDescs(agent1, regMem1.getDescs());
    } while (!checked);
    TransferRequest writeReq{TransferOp::kWRITE, regMem0.getDescs(), regMem1.getDescs(), agent1};
    auto status = xferAgent0->submitTransferRequests(writeReq);
    TLLM_CHECK(status->wait() == TransferState::kSUCCESS);

    TLLM_CUDA_CHECK(cudaMemcpy(memory0.data(), dev_ptr0, size, cudaMemcpyDeviceToHost));
    TLLM_CUDA_CHECK(cudaMemcpy(memory1.data(), dev_ptr1, size, cudaMemcpyDeviceToHost));

    TLLM_CHECK(memory0 == memory1);

    TLLM_CUDA_CHECK(cudaFree(dev_ptr0));
    TLLM_CUDA_CHECK(cudaFree(dev_ptr1));
    xferAgent0->invalidateRemoteAgent(agent1);
}

TEST_P(TransferAgentTest, Connect)
{

    std::string const agent0{"agent0"}, agent1{"agent1"}, agent2{"agent2"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true},
        config2{agent2, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);
    auto xferAgent2 = makeTransferAgent(config2);

    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);

    std::vector<char> memory0(100, 10);
    std::vector<char> memory1(100, 1);
    MemoryDescs memDescs0{MemoryType::kDRAM, {MemoryDesc{memory0}}};
    MemoryDescs memDescs1{MemoryType::kDRAM, {MemoryDesc{memory1}}};

    xferAgent0->registerMemory(memDescs0);
    xferAgent1->registerMemory(memDescs1);
    xferAgent2->registerMemory(memDescs0);

    // xferAgent0->loadRemoteAgent(agent1);
    auto connectionInfo = xferAgent1->getLocalConnectionInfo();
    xferAgent0->loadRemoteAgent(agent1, connectionInfo);
    bool checked = false;
    do
    {
        checked = xferAgent0->checkRemoteDescs(agent1, memDescs1);
    } while (!checked);
    TransferRequest writeReq{TransferOp::kWRITE, memDescs0, memDescs1, agent1};
    auto status = xferAgent0->submitTransferRequests(writeReq);
    TLLM_CHECK(status->wait() == TransferState::kSUCCESS);

    TLLM_CHECK(memory0 == memory1);
    xferAgent2->loadRemoteAgent(agent1, connectionInfo);
    checked = false;
    do
    {
        checked = xferAgent2->checkRemoteDescs(agent1, memDescs1);
    } while (!checked);
    TransferRequest writeReq2{TransferOp::kWRITE, memDescs0, memDescs1, agent1};
    auto status2 = xferAgent2->submitTransferRequests(writeReq2);
    TLLM_CHECK(status2->wait() == TransferState::kSUCCESS);
    TLLM_CHECK(memory0 == memory1);
    xferAgent0->invalidateRemoteAgent(agent1);
    xferAgent2->invalidateRemoteAgent(agent1);
    xferAgent0->deregisterMemory(memDescs0);
    xferAgent1->deregisterMemory(memDescs1);
    xferAgent2->deregisterMemory(memDescs0);
}

TEST_P(TransferAgentTest, SyncMessage)
{
    constexpr std::size_t MAX_QUERY_TIMES = std::numeric_limits<size_t>::max();
    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);

    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);

    std::vector<char> memory0(100, 10);
    std::vector<char> memory1(100, 1);

    RegisteredHostMemory regMem0(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory0}}}, xferAgent0.get());
    RegisteredHostMemory regMem1(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory1}}}, xferAgent0.get());

    RegisteredHostMemory regMem2(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory0}}}, xferAgent1.get());
    RegisteredHostMemory regMem3(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory1}}}, xferAgent1.get());

    // xferAgent0->loadRemoteAgent(agent1);
    auto connectionInfo = xferAgent1->getLocalConnectionInfo();
    xferAgent0->loadRemoteAgent(agent1, connectionInfo);
    bool checked = false;
    do
    {
        checked = xferAgent0->checkRemoteDescs(agent1, regMem3.getDescs());
    } while (!checked);
    auto syncMessage = std::string("agent_sync_message");
    TransferRequest writeReq{TransferOp::kWRITE, regMem0.getDescs(), regMem3.getDescs(), agent1};
    auto status = xferAgent0->submitTransferRequests(writeReq);
    xferAgent0->notifySyncMessage(agent1, syncMessage);

    auto notif = xferAgent1->getNotifiedSyncMessages();
    for (std::size_t i = 0; i < MAX_QUERY_TIMES && notif.size() == 0; i++)
    {
        notif = xferAgent1->getNotifiedSyncMessages();
    }
    TLLM_CHECK(status->wait() == TransferState::kSUCCESS);
    TLLM_CHECK(status->isCompleted());
    TLLM_CHECK(notif.size() == 1);
    TLLM_CHECK(notif[agent0].size() == 1);
    TLLM_CHECK(notif[agent0][0] == syncMessage);

    TLLM_CHECK(memory0 == memory1);

    std::string syncMessage2 = "two_agent_sync_message";
    xferAgent0->notifySyncMessage(agent1, syncMessage2);
    auto notif2 = xferAgent1->getNotifiedSyncMessages();
    for (std::size_t i = 0; i < MAX_QUERY_TIMES && notif2.size() == 0; i++)
    {
        notif2 = xferAgent1->getNotifiedSyncMessages();
    }
    TLLM_CHECK(notif2.size() == 1);
    TLLM_CHECK(notif2[agent0].size() == 1);
    TLLM_CHECK(notif2[agent0][0] == syncMessage2);

    // xferAgent1->loadRemoteAgent(agent0);
    auto connectionInfo2 = xferAgent0->getLocalConnectionInfo();
    xferAgent1->loadRemoteAgent(agent0, connectionInfo2);
    std::string syncMessage3 = "three_agent_sync_message";
    xferAgent1->notifySyncMessage(agent0, syncMessage3);
    auto notif3 = xferAgent0->getNotifiedSyncMessages();
    for (std::size_t i = 0; i < MAX_QUERY_TIMES && notif3.size() == 0; i++)
    {
        notif3 = xferAgent0->getNotifiedSyncMessages();
    }
    TLLM_CHECK(notif3.size() == 1);
    TLLM_CHECK(notif3[agent1].size() == 1);
    TLLM_CHECK(notif3[agent1][0] == syncMessage3);

    bool checked2 = false;
    do
    {
        checked2 = xferAgent0->checkRemoteDescs(agent1, regMem1.getDescs());
    } while (!checked2);

    std::string syncMessage4 = "four_agent_sync_message";
    TransferRequest writeReq1{TransferOp::kWRITE, regMem2.getDescs(), regMem1.getDescs(), agent0};
    auto status1 = xferAgent1->submitTransferRequests(writeReq1);
    xferAgent1->notifySyncMessage(agent0, syncMessage4);

    auto notif4 = xferAgent0->getNotifiedSyncMessages();
    for (std::size_t i = 0; i < MAX_QUERY_TIMES && notif4.size() == 0; i++)
    {
        notif4 = xferAgent0->getNotifiedSyncMessages();
    }
    TLLM_CHECK(status1->wait() == TransferState::kSUCCESS);
    TLLM_CHECK(status1->isCompleted());
    TLLM_CHECK(notif4.size() == 1);
    TLLM_CHECK(notif4[agent1].size() == 1);
    TLLM_CHECK(notif4[agent1][0] == syncMessage4);

    TLLM_CHECK(memory0 == memory1);

    // serialization

    CommState state{std::vector<SocketState>{SocketState{1234, "127.0.0.1"}}, 0};
    using namespace tensorrt_llm::executor;
    std::stringstream ss;
    Serialization::serialize(state, ss);
    std::string serializedState = ss.str();
    xferAgent0->notifySyncMessage(agent1, serializedState);
    auto notif5 = xferAgent1->getNotifiedSyncMessages();
    for (size_t i = 0; i < MAX_QUERY_TIMES && notif5.size() == 0; i++)
    {
        notif5 = xferAgent1->getNotifiedSyncMessages();
    }
    TLLM_CHECK(notif5.size() == 1);
    TLLM_CHECK(notif5[agent0].size() == 1);
    TLLM_CHECK(notif5[agent0][0] == serializedState);
    std::stringstream ss2(notif5[agent0][0]);
    auto state2 = Serialization::deserializeCommState(ss2);
    TLLM_CHECK(state2 == state);

    xferAgent0->invalidateRemoteAgent(agent1);
    xferAgent1->invalidateRemoteAgent(agent0);
}

// A status whose transfer completed successfully must remain safe to query and destroy
// after its owning agent is destroyed.
TEST_P(TransferAgentTest, StatusOutlivesAgent)
{
    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);
    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);

    std::vector<char> memory0(100, 10);
    std::vector<char> memory1(100, 1);

    // RegisteredHostMemory holds a raw agent pointer and deregisters in its
    // dtor, so it must NOT outlive its agent. Scope it (and the transfer) so it
    // deregisters while both agents are alive; only `status` is kept past here.
    std::unique_ptr<TransferStatus> status;
    {
        RegisteredHostMemory regMem0(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory0}}}, xferAgent0.get());
        RegisteredHostMemory regMem1(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory1}}}, xferAgent1.get());

        auto connectionInfo = xferAgent1->getLocalConnectionInfo();
        xferAgent0->loadRemoteAgent(agent1, connectionInfo);
        while (!xferAgent0->checkRemoteDescs(agent1, regMem1.getDescs()))
        {
        }

        TransferRequest writeReq{TransferOp::kWRITE, regMem0.getDescs(), regMem1.getDescs(), agent1};
        status = xferAgent0->submitTransferRequests(writeReq);
        TLLM_CHECK(status->wait() == TransferState::kSUCCESS);
    }

    // Destroy the owning agent BEFORE the status.
    xferAgent0.reset();

    if (backend == "mooncake")
    {
        // The successful wait() above freed the batch and cached success in mBatchFreed, so
        // these queries do not touch the destroyed engine. An unfinished Mooncake status
        // must not be queried after its agent is destroyed.
        EXPECT_TRUE(status->isCompleted());
        EXPECT_EQ(status->wait(0), TransferState::kSUCCESS);
    }
    else
    {
        // The NIXL status's weak_ptr<nixlAgent> expires on reset, so queries report
        // failure and its destructor skips releaseXferReq.
        EXPECT_FALSE(status->isCompleted());
        EXPECT_EQ(status->wait(0), TransferState::kFAILURE);
    }
}

// Concurrent submitTransferRequests (#14137): submit holds a std::shared_lock and
// copies reqParams per-request, so many threads can submit at once without racing
// a shared mExtraParams. All concurrently-submitted transfers must still succeed.
TEST_P(TransferAgentTest, ConcurrentSubmit)
{
    std::string const agent0{"agent0"}, agent1{"agent1"};
    BaseAgentConfig config0{agent0, true, false, true}, config1{agent1, true, false, true};
    auto xferAgent0 = makeTransferAgent(config0);
    auto xferAgent1 = makeTransferAgent(config1);
    TLLM_CHECK(xferAgent0);
    TLLM_CHECK(xferAgent1);

    std::vector<char> memory0(100, 10);
    std::vector<char> memory1(100, 1);
    RegisteredHostMemory regMem0(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory0}}}, xferAgent0.get());
    RegisteredHostMemory regMem1(MemoryDescs{MemoryType::kDRAM, {MemoryDesc{memory1}}}, xferAgent1.get());

    auto connectionInfo = xferAgent1->getLocalConnectionInfo();
    xferAgent0->loadRemoteAgent(agent1, connectionInfo);
    while (!xferAgent0->checkRemoteDescs(agent1, regMem1.getDescs()))
    {
    }

    constexpr int kNumThreads = 8;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<TransferStatus>> statuses(kNumThreads);
    std::atomic<int> ready{0};
    for (int i = 0; i < kNumThreads; ++i)
    {
        threads.emplace_back(
            [&, i]()
            {
                TransferRequest writeReq{TransferOp::kWRITE, regMem0.getDescs(), regMem1.getDescs(), agent1};
                ready.fetch_add(1);
                while (ready.load() < kNumThreads)
                {
                    // Align thread starts to maximize submit contention.
                }
                statuses[i] = xferAgent0->submitTransferRequests(writeReq);
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    for (auto& status : statuses)
    {
        TLLM_CHECK(status);
        EXPECT_EQ(status->wait(), TransferState::kSUCCESS);
    }
    TLLM_CHECK(memory0 == memory1);
    xferAgent0->invalidateRemoteAgent(agent1);
}

INSTANTIATE_TEST_SUITE_P(AvailableBackends, TransferAgentTest, ::testing::ValuesIn(getAvailableBackends()),
    [](::testing::TestParamInfo<TransferAgentTest::ParamType> const& info) { return info.param; });

#ifdef TEST_NIXL_BACKEND

using tensorrt_llm::executor::kv_cache::direct::test::VmmPool;

namespace
{

bool hasGpu()
{
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

} // namespace

// With the default configuration, direct peer copy is off: no export, no submission, nothing to stop.
TEST(NixlDirectPeerCopyTest, IsOffByDefault)
{
    if (!hasGpu())
    {
        GTEST_SKIP() << "no GPU";
    }
    TLLM_CUDA_CHECK(cudaSetDevice(0));
    auto agent = std::make_unique<NixlTransferAgent>(BaseAgentConfig{"dpc-default", true});
    EXPECT_FALSE(agent->isDirectPeerCopyEnabled());
    VmmPool pool(1);
    MemoryDescs const poolDescs{MemoryType::kVRAM, {MemoryDesc{pool.data(), pool.bytes(), 0}}};
    agent->registerMemory(poolDescs);
    EXPECT_TRUE(agent->getLocalAgentDesc().getDirectPeerCopyExport().empty());
    EXPECT_TRUE(agent->stopDirectPeerCopy());
    auto const stats = agent->getDirectPeerCopyStats();
    EXPECT_EQ(stats.smKernelSubmits + stats.copyEngineSubmits, 0U);
    EXPECT_EQ(stats.mappedPeers, 0U);
    EXPECT_EQ(stats.fallbacks, 0U);
    agent->deregisterMemory(poolDescs);
    agent->shutdown();
}

// Only the sender enables direct peer copy: the receiver exports nothing, so the write goes through NIXL.
TEST(NixlDirectPeerCopyTest, AReceiverWithoutDirectPeerCopyGetsNixlWrites)
{
    if (!hasGpu())
    {
        GTEST_SKIP() << "no GPU";
    }
    TLLM_CUDA_CHECK(cudaSetDevice(0));
    BaseAgentConfig senderConfig{"dpc-mixed-sender", true};
    senderConfig.directPeerCopy.enable = true;
    auto sender = std::make_unique<NixlTransferAgent>(senderConfig);
    auto receiver = std::make_unique<NixlTransferAgent>(BaseAgentConfig{"dpc-mixed-receiver", true});
    if (!sender->isDirectPeerCopyEnabled())
    {
        GTEST_SKIP() << "direct peer copy is not available on this device";
    }
    std::size_t const bytes = 1 << 20;
    char* source = nullptr;
    char* destination = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&source, bytes));
    TLLM_CUDA_CHECK(cudaMalloc(&destination, bytes));
    std::vector<char> expected(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
    {
        expected[i] = static_cast<char>((i * 7) % 253);
    }
    TLLM_CUDA_CHECK(cudaMemcpy(source, expected.data(), bytes, cudaMemcpyHostToDevice));
    TLLM_CUDA_CHECK(cudaMemset(destination, 0, bytes));
    MemoryDescs const sourceDescs{MemoryType::kVRAM, {MemoryDesc{source, bytes, 0}}};
    MemoryDescs const destinationDescs{MemoryType::kVRAM, {MemoryDesc{destination, bytes, 0}}};
    sender->registerMemory(sourceDescs);
    receiver->registerMemory(destinationDescs);
    auto const receiverDesc = receiver->getLocalAgentDesc();
    EXPECT_TRUE(receiverDesc.getDirectPeerCopyExport().empty());
    sender->loadRemoteAgent("dpc-mixed-receiver", AgentDesc::deserialize(receiverDesc.serialize()));

    TransferRequest const request{TransferOp::kWRITE, sourceDescs, destinationDescs, "dpc-mixed-receiver"};
    auto status = sender->submitTransferRequests(request);
    ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS);
    std::vector<char> written(bytes);
    TLLM_CUDA_CHECK(cudaMemcpy(written.data(), destination, bytes, cudaMemcpyDeviceToHost));
    EXPECT_TRUE(written == expected);
    auto const stats = sender->getDirectPeerCopyStats();
    EXPECT_EQ(stats.smKernelSubmits + stats.copyEngineSubmits, 0U);
    EXPECT_EQ(stats.fallbacks, 1U);

    sender->invalidateRemoteAgent("dpc-mixed-receiver");
    sender->deregisterMemory(sourceDescs);
    receiver->deregisterMemory(destinationDescs);
    sender->shutdown();
    receiver->shutdown();
    TLLM_CUDA_CHECK(cudaFree(source));
    TLLM_CUDA_CHECK(cudaFree(destination));
}

// Both agents enable direct peer copy: the receiver exports its VMM memory in its AgentDesc, the sender maps it in
// the background and then writes it without NIXL. Both agents live in this process on GPU 0.
TEST(NixlDirectPeerCopyTest, WritesGoDirectOnceThePeerIsMapped)
{
    if (!hasGpu())
    {
        GTEST_SKIP() << "no GPU";
    }
    TLLM_CUDA_CHECK(cudaSetDevice(0));
    BaseAgentConfig config0{"dpc-sender", true};
    BaseAgentConfig config1{"dpc-receiver", true};
    config0.directPeerCopy.enable = true;
    config1.directPeerCopy.enable = true;
    auto sender = std::make_unique<NixlTransferAgent>(config0);
    auto receiver = std::make_unique<NixlTransferAgent>(config1);
    if (!sender->isDirectPeerCopyEnabled() || !receiver->isDirectPeerCopyEnabled())
    {
        GTEST_SKIP() << "direct peer copy is not available on this device";
    }

    std::size_t const bytes = 1 << 20;
    VmmPool pool(1);
    char* source = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&source, bytes));
    std::vector<char> expected(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
    {
        expected[i] = static_cast<char>((i * 131) % 251);
    }
    TLLM_CUDA_CHECK(cudaMemcpy(source, expected.data(), bytes, cudaMemcpyHostToDevice));
    TLLM_CUDA_CHECK(cudaMemset(pool.data(), 0, pool.bytes()));
    MemoryDescs const sourceDescs{MemoryType::kVRAM, {MemoryDesc{source, bytes, 0}}};
    MemoryDescs const poolDescs{MemoryType::kVRAM, {MemoryDesc{pool.data(), pool.bytes(), 0}}};
    sender->registerMemory(sourceDescs);
    receiver->registerMemory(poolDescs);

    auto const receiverDesc = receiver->getLocalAgentDesc();
    ASSERT_FALSE(receiverDesc.getDirectPeerCopyExport().empty());
    sender->loadRemoteAgent("dpc-receiver", AgentDesc::deserialize(receiverDesc.serialize()));
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (sender->getDirectPeerCopyStats().mappedPeers < 1 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_EQ(sender->getDirectPeerCopyStats().mappedPeers, 1U);

    // 64 slices of 8 KiB to every other 8 KiB of the pool (they cannot merge): the SM kernel copies them.
    std::vector<MemoryDesc> srcs;
    std::vector<MemoryDesc> dsts;
    std::vector<char> poolExpected(pool.bytes(), 0);
    for (std::size_t i = 0; i < 64; ++i)
    {
        srcs.emplace_back(source + i * 8192, 8192, 0);
        dsts.emplace_back(pool.data() + i * 16384, 8192, 0);
        std::copy_n(expected.begin() + i * 8192, 8192, poolExpected.begin() + i * 16384);
    }
    TransferRequest const request{
        TransferOp::kWRITE, MemoryDescs{MemoryType::kVRAM, srcs}, MemoryDescs{MemoryType::kVRAM, dsts}, "dpc-receiver"};
    auto status = sender->submitTransferRequests(request);
    ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS);
    EXPECT_TRUE(status->release());
    auto const stats = sender->getDirectPeerCopyStats();
    EXPECT_EQ(stats.smKernelSubmits, 1U);
    EXPECT_EQ(stats.smKernelBytes, 64U * 8192U);
    EXPECT_EQ(stats.mappedPeers, 1U);
    std::vector<char> written(pool.bytes());
    TLLM_CUDA_CHECK(cudaMemcpy(written.data(), pool.data(), pool.bytes(), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(written == poolExpected);

    // After stop, writes take NIXL again.
    EXPECT_TRUE(sender->stopDirectPeerCopy());
    status = sender->submitTransferRequests(request);
    ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS);
    EXPECT_EQ(sender->getDirectPeerCopyStats().fallbacks, 1U);
    EXPECT_EQ(sender->getDirectPeerCopyStats().mappedPeers, 0U);

    sender->invalidateRemoteAgent("dpc-receiver");
    sender->deregisterMemory(sourceDescs);
    receiver->deregisterMemory(poolDescs);
    sender->shutdown();
    receiver->shutdown();
    TLLM_CUDA_CHECK(cudaFree(source));
}

// Only a VRAM-to-VRAM write without a sync message is a candidate for direct peer copy or bounce. Other requests go to
// NIXL, and bounce does not count them as rejects.
TEST(NixlDirectPeerCopyTest, RequestsThatNoFastPathTakesAreNotBounceRejects)
{
    if (!hasGpu())
    {
        GTEST_SKIP() << "no GPU";
    }
    TLLM_CUDA_CHECK(cudaSetDevice(0));
    BaseAgentConfig senderConfig{"fast-path-sender", true, false, true};
    senderConfig.agentBufferSizeMb = 2;
    auto sender = std::make_unique<NixlTransferAgent>(senderConfig);
    if (!sender->isBounceEnabled())
    {
        GTEST_SKIP() << "bounce is not built or not available";
    }
    auto receiver = std::make_unique<NixlTransferAgent>(BaseAgentConfig{"fast-path-receiver", true, false, true});
    std::size_t const bytes = 4096;
    char* deviceSource = nullptr;
    char* deviceDestination = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&deviceSource, bytes));
    TLLM_CUDA_CHECK(cudaMalloc(&deviceDestination, bytes));
    std::vector<char> hostSource(bytes, 1);
    std::vector<char> hostDestination(bytes, 2);
    MemoryDescs const vramSource{MemoryType::kVRAM, {MemoryDesc{deviceSource, bytes, 0}}};
    MemoryDescs const vramDestination{MemoryType::kVRAM, {MemoryDesc{deviceDestination, bytes, 0}}};
    MemoryDescs const dramSource{MemoryType::kDRAM, {MemoryDesc{hostSource}}};
    MemoryDescs const dramDestination{MemoryType::kDRAM, {MemoryDesc{hostDestination}}};
    sender->registerMemory(vramSource);
    sender->registerMemory(dramSource);
    receiver->registerMemory(vramDestination);
    receiver->registerMemory(dramDestination);
    std::string const peer = "fast-path-receiver";
    sender->loadRemoteAgent(peer, AgentDesc::deserialize(receiver->getLocalAgentDesc().serialize()));

    std::vector<TransferRequest> const requests{
        TransferRequest{TransferOp::kREAD, vramSource, vramDestination, peer},
        TransferRequest{TransferOp::kWRITE, dramSource, dramDestination, peer},
        TransferRequest{TransferOp::kWRITE, vramSource, vramDestination, peer, SyncMessage{"written"}},
    };
    for (auto const& request : requests)
    {
        auto status = sender->submitTransferRequests(request);
        EXPECT_EQ(status->wait(10000), TransferState::kSUCCESS);
    }
    EXPECT_EQ(sender->getBounceRejectCount(), 0U);
    EXPECT_EQ(sender->getBounceSubmitCount(), 0U);

    sender->invalidateRemoteAgent(peer);
    sender->deregisterMemory(vramSource);
    sender->deregisterMemory(dramSource);
    receiver->deregisterMemory(vramDestination);
    receiver->deregisterMemory(dramDestination);
    sender->shutdown();
    receiver->shutdown();
    TLLM_CUDA_CHECK(cudaFree(deviceSource));
    TLLM_CUDA_CHECK(cudaFree(deviceDestination));
}

#endif

// Skip LoopbackAgentTest for mooncake backend for now
#ifdef TEST_NIXL_BACKEND

class LoopbackAgentTest : public ::testing::Test,
                          public ::testing::WithParamInterface<bool> // NOLINT(cppcoreguidelines-pro-type-member-init)
{
public:
    void SetUp() override
    {
        static int file_num = 0;
        std::string filename = std::string("test_agent") + std::to_string(file_num++);
        auto dirPath = fs::absolute(filename);
        std::error_code ec;
        fs::create_directories(dirPath, ec);
        TLLM_CHECK_WITH_INFO(!ec, "Failed to create test directory: %s", ec.message().c_str());
        mDirectory = dirPath.string();
    }

    void TearDown() override
    {
        std::error_code ec;
        fs::remove_all(mDirectory, ec);
        if (ec)
            std::cerr << "Warning: Failed to clean up test directory: " << ec.message() << std::endl;
    }

    [[nodiscard]] std::shared_ptr<BaseLoopbackAgent> makeLoopbackAgent(BaseAgentConfig const& config)
    {
        return tensorrt_llm::executor::kv_cache::makeLoopbackAgent("nixl", &config);
    }

    [[nodiscard]] std::string getDirectory() const
    {
        return mDirectory;
    }

private:
    std::string mDirectory;
};

TEST_P(LoopbackAgentTest, FileToGpu)
{
    std::string const agentName{"loopbackAgent"};
    BaseAgentConfig config{agentName, true, GetParam()};
    auto loopbackAgent = makeLoopbackAgent(config);

    TLLM_CHECK(loopbackAgent);

    std::vector<char> memory(100, 1);
    char* cuda_mem;
    TLLM_CUDA_CHECK(cudaMalloc(&cuda_mem, 100));
    TLLM_CUDA_CHECK(cudaMemcpy(cuda_mem, memory.data(), 100, cudaMemcpyHostToDevice));
    std::string filename = getDirectory() + std::string("/file2gpu.bin");

    int fd = ::open(filename.c_str(), O_CREAT | O_WRONLY, 0664);
    TLLM_CHECK_WITH_INFO(fd >= 0, "Failed to open '%s' for writing", filename.c_str());

    std::vector<char> fileData(100, 10);
    ssize_t bytesWritten = ::write(fd, fileData.data(), fileData.size());
    TLLM_CHECK_WITH_INFO(bytesWritten == static_cast<ssize_t>(fileData.size()), "Failed to write to file");
    ::close(fd);

    {
        MemoryDesc mem_desc(cuda_mem, 100, 0);
        MemoryDescs memDescs{MemoryType::kVRAM, {mem_desc}};

        std::vector<FileDesc> fileDescVec;
        fileDescVec.emplace_back(filename, O_RDONLY, 0664, 100);
        FileDescs fileDescs{std::move(fileDescVec)};

        loopbackAgent->executeLoopbackRequest(memDescs, fileDescs, false);
    }

    TLLM_CUDA_CHECK(cudaMemcpy(memory.data(), cuda_mem, 100, cudaMemcpyDeviceToHost));

    TLLM_CHECK(memory == fileData);
    TLLM_CUDA_CHECK(cudaFree(cuda_mem));
}

TEST_P(LoopbackAgentTest, GpuToFile)
{
    std::string const agentName{"loopbackAgent"};
    BaseAgentConfig config{agentName, true, GetParam()};
    auto loopbackAgent = makeLoopbackAgent(config);

    TLLM_CHECK(loopbackAgent);

    std::vector<char> memory(100, 1);
    char* cuda_mem;
    TLLM_CUDA_CHECK(cudaMalloc(&cuda_mem, 100));
    TLLM_CUDA_CHECK(cudaMemcpy(cuda_mem, memory.data(), 100, cudaMemcpyHostToDevice));
    std::string filename = getDirectory() + std::string("/gpu2file.bin");

    {
        MemoryDesc mem_desc(cuda_mem, 100, 0);
        MemoryDescs memDescs{MemoryType::kVRAM, {mem_desc}};

        std::vector<FileDesc> fileDescVec;
        fileDescVec.emplace_back(filename, O_CREAT | O_WRONLY, 0664, 100);
        FileDescs fileDescs{std::move(fileDescVec)};

        loopbackAgent->executeLoopbackRequest(memDescs, fileDescs, true);
    }

    int fd = ::open(filename.c_str(), O_RDONLY, 0664);
    TLLM_CHECK_WITH_INFO(fd >= 0, "Failed to open '%s' for reading", filename.c_str());

    std::vector<char> fileData(100);
    ssize_t bytesRead = ::read(fd, fileData.data(), fileData.size());
    TLLM_CHECK_WITH_INFO(bytesRead == static_cast<ssize_t>(fileData.size()), "Failed to read from file");
    ::close(fd);

    TLLM_CHECK(fileData == memory);
    TLLM_CUDA_CHECK(cudaFree(cuda_mem));
}

INSTANTIATE_TEST_SUITE_P(, LoopbackAgentTest, ::testing::Values(true, false));

#endif // TEST_NIXL_BACKEND
