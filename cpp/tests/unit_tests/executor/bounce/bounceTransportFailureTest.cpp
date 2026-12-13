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

// Boundary / failure-path tests for BounceTransport: the reactor must always resolve a request
// (SUCCESS or FAILURE) and never hang — including when the peer never grants, the transfer engine
// fails, forgetPeer() drops a peer mid-transfer, or shutdown races in-flight requests. Plus a
// multi-threaded concurrent-submit test.
// The data plane is real NIXL (via bounceTestNixlNode helpers); the one exception is the
// transfer-failure path, which uses a FakeXferAgent (a NixlTransferAgent subclass overriding the
// postXferRequest primitive) because real NIXL cannot be made to deterministically fail a write.
//
// The happy-path / concurrency / bidirectional / multi-agent coverage lives in bounceAgentE2ETest,
// which drives the SAME pipeline through the production entry point (NixlTransferAgent::
// submitTransferRequests) with one-directional AgentDesc bootstrap, so it is not duplicated here.

#include "bounceTestNixlNode.h"

#include "tensorrt_llm/common/tllmException.h"
#include "tensorrt_llm/runtime/cudaStream.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <future>
#include <memory>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace b = tensorrt_llm::executor::kv_cache::bounce;
namespace kvc = tensorrt_llm::executor::kv_cache;

namespace
{
// Test-controlled behavior for every write a FakeXferAgent posts. Shared by the agent and all the
// statuses it hands out.
struct XferControls
{
    std::atomic<bool> failWrites{false};     // every posted write polls as FAILURE
    std::atomic<bool> allowTerminal{true};   // false -> posted writes stay IN_PROGRESS
    std::atomic<bool> releaseSucceeds{true}; // false -> release() fails (handle retained)
    std::atomic<std::uint64_t> postCount{0};
    std::atomic<std::uint64_t> releaseCount{0};
    std::promise<void> postEntered;
    std::shared_future<void> resumePost;
};

// A TransferStatus driven by XferControls instead of a real backend handle. Unlike
// NixlTransferStatus it does NOT release in its destructor, keeping releaseCount deterministic.
class FakeXferStatus final : public kvc::TransferStatus
{
public:
    explicit FakeXferStatus(std::shared_ptr<XferControls> ctl)
        : mCtl(std::move(ctl))
    {
    }

    [[nodiscard]] bool isCompleted() const override
    {
        return wait(0) != kvc::TransferState::kIN_PROGRESS;
    }

    [[nodiscard]] kvc::TransferState wait(int64_t) const override
    {
        if (mCtl->failWrites.load(std::memory_order_acquire))
        {
            return kvc::TransferState::kFAILURE;
        }
        return mCtl->allowTerminal.load(std::memory_order_acquire) ? kvc::TransferState::kSUCCESS
                                                                   : kvc::TransferState::kIN_PROGRESS;
    }

    [[nodiscard]] bool release() override
    {
        if (mReleased)
        {
            return true;
        }
        mCtl->releaseCount.fetch_add(1, std::memory_order_relaxed);
        if (!mCtl->releaseSucceeds.load(std::memory_order_acquire))
        {
            return false;
        }
        mReleased = true;
        return true;
    }

private:
    std::shared_ptr<XferControls> mCtl;
    bool mReleased{false};
};

// The fault-injection seam: a REAL NixlTransferAgent (control plane / metadata untouched) whose
// low-level write primitive is overridden per XferControls — real NIXL cannot be coerced into a
// deterministic write failure.
class FakeXferAgent final : public kvc::NixlTransferAgent
{
public:
    FakeXferAgent(kvc::BaseAgentConfig const& config, std::shared_ptr<XferControls> ctl)
        : kvc::NixlTransferAgent(config)
        , mCtl(std::move(ctl))
    {
    }

    [[nodiscard]] std::unique_ptr<kvc::TransferStatus> postXferRequest(kvc::TransferOp, kvc::TransferDescs const&,
        kvc::TransferDescs const&, std::string const&, std::optional<kvc::SyncMessage> const&) override
    {
        mCtl->postCount.fetch_add(1, std::memory_order_relaxed);
        if (mCtl->resumePost.valid())
        {
            mCtl->postEntered.set_value();
            mCtl->resumePost.wait();
        }
        return std::make_unique<FakeXferStatus>(mCtl);
    }

private:
    std::shared_ptr<XferControls> mCtl;
};

std::pair<kvc::FileDesc, kvc::FileDesc> makePipe()
{
    std::array<int, 2> descriptors;
    TLLM_CHECK(::pipe(descriptors.data()) == 0);
    kvc::FileDesc reader{"/proc/self/fd/" + std::to_string(descriptors[0]), O_RDONLY, 0, 1};
    kvc::FileDesc writer{"/proc/self/fd/" + std::to_string(descriptors[1]), O_WRONLY | O_NONBLOCK, 0, 1};
    ::close(descriptors[0]);
    ::close(descriptors[1]);
    return {std::move(reader), std::move(writer)};
}

template <typename Probe>
bool waitForShutdownRejection(Probe probe, std::future<void> const& shutdown, std::vector<std::future<bool>>& pending,
    std::chrono::milliseconds budget = std::chrono::seconds(10))
{
    auto const deadline = std::chrono::steady_clock::now() + budget;
    auto const readyRejection = [&pending]
    {
        for (auto& result : pending)
        {
            if (result.valid() && result.wait_for(std::chrono::seconds(0)) == std::future_status::ready && result.get())
            {
                return true;
            }
        }
        return false;
    };
    while (std::chrono::steady_clock::now() < deadline)
    {
        pending.emplace_back(std::async(std::launch::async, probe));
        if (readyRejection())
        {
            return true;
        }
        if (shutdown.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready)
        {
            break;
        }
    }
    return readyRejection();
}

b::BounceConfig cfg(int timeoutMs)
{
    b::BounceConfig c;
    c.maxChunkSizeBytes = 4096;
    c.maxInflightChunksPerRequest = 2;
    c.scatterWorkerCount = 2;
    c.arenaAllocationGranularityBytes = 256;
    c.arenaSizeBytes = 1ULL << 20;
    c.requestTimeoutMs = timeoutMs;
    return c;
}

// Shrink the arena to exactly `regionCap` max-size regions. Matching the allocation granularity to
// the maximum chunk size makes every region one buddy block.
void capRegions(b::BounceConfig& c, std::uint32_t regionCap)
{
    c.arenaAllocationGranularityBytes = c.maxChunkSizeBytes;
    std::size_t arenaSizeBytes = c.arenaAllocationGranularityBytes;
    while (arenaSizeBytes < static_cast<std::size_t>(regionCap) * c.maxChunkSizeBytes)
    {
        arenaSizeBytes <<= 1;
    }
    c.arenaSizeBytes = arenaSizeBytes;
}

// makeNode with a FakeXferAgent wired to `ctl`.
std::unique_ptr<bounce_test::Node> makeFakeNode(
    std::string const& name, b::BounceConfig const& c, std::shared_ptr<XferControls> ctl)
{
    return bounce_test::makeNode(name, c, 1024,
        [&ctl](kvc::BaseAgentConfig const& agentConfig) { return std::make_unique<FakeXferAgent>(agentConfig, ctl); });
}

// Poll `ch` until `budget` elapses, invoking `onMsg(header, blob)` for each decoded message;
// stops early when onMsg returns true (returns whether it did).
template <typename Fn>
bool pumpChannel(b::ZmqControlChannel& ch, std::chrono::milliseconds budget, Fn&& onMsg)
{
    auto const deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline)
    {
        std::string peer;
        std::string blob;
        b::BounceMsgHeader h{};
        if (ch.recv(peer, blob, 20) && b::decodeHeader(blob, h) && onMsg(h, blob))
        {
            return true;
        }
    }
    return false;
}

// Wait up to `budget` for a GRANT for `rid`, decoding its credits into `out`.
bool waitGrant(b::ZmqControlChannel& ch, std::uint64_t rid, std::chrono::milliseconds budget,
    std::vector<b::BounceCreditEntry>& out)
{
    return pumpChannel(ch, budget,
        [&](b::BounceMsgHeader const& h, std::string const& blob)
        {
            if (static_cast<b::BounceMsgType>(h.msgType) != b::BounceMsgType::kGRANT || h.requestId != rid)
            {
                return false;
            }
            EXPECT_TRUE(b::decodeCredits(blob, h, out));
            return !out.empty();
        });
}

// Wait up to `budget` for a NACK for `rid`.
bool waitNack(b::ZmqControlChannel& ch, std::uint64_t rid, std::chrono::milliseconds budget)
{
    return pumpChannel(ch, budget,
        [&](b::BounceMsgHeader const& h, std::string const&)
        { return static_cast<b::BounceMsgType>(h.msgType) == b::BounceMsgType::kNACK && h.requestId == rid; });
}

// Count ACKs for `rid` over the FULL `budget` window (a negative-assertion helper: always runs to
// the deadline so extra/duplicate ACKs have time to show up).
int countAcks(b::ZmqControlChannel& ch, std::chrono::milliseconds budget, std::uint64_t rid)
{
    int n = 0;
    pumpChannel(ch, budget,
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (static_cast<b::BounceMsgType>(h.msgType) == b::BounceMsgType::kACK && h.requestId == rid)
            {
                ++n;
            }
            return false;
        });
    return n;
}
} // namespace

TEST(BounceTransportFailure, ShutdownRejectionReadyAtDeadline)
{
    std::promise<bool> rejection;
    std::vector<std::future<bool>> pending;
    pending.emplace_back(rejection.get_future());
    rejection.set_value(true);
    std::promise<void> shutdown;
    auto shutdownResult = shutdown.get_future();
    EXPECT_TRUE(waitForShutdownRejection([] { return false; }, shutdownResult, pending, std::chrono::milliseconds(0)));
}

TEST(BounceTransportFailure, ShutdownClosesAdmissionBeforeDraining)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    tensorrt_llm::runtime::CudaStream orderStream;
    auto controls = std::make_shared<XferControls>();
    kvc::BaseAgentConfig config{"shutdownAgent", true, false, true};
    config.agentBufferSizeMb = 2;
    config.bounceParams["scatter_on_order_stream"] = "1";
    auto agent = std::make_unique<FakeXferAgent>(config, controls);
    config.mName = "shutdownPeer";
    kvc::NixlTransferAgent peer{config};
    agent->loadRemoteAgent("shutdownPeer", peer.getLocalAgentDesc());
    ASSERT_TRUE(agent->peerSupportsBounce("shutdownPeer"));
    ASSERT_TRUE(agent->setScatterOrderStream(reinterpret_cast<std::uintptr_t>(orderStream.get())));
    auto const agentDesc = agent->getLocalAgentDesc();
    auto const connectionInfo = agent->getLocalConnectionInfo();
    std::vector<char> source(16, 1);
    std::vector<char> destination(16, 0);
    kvc::MemoryDescs sourceDescs{kvc::MemoryType::kDRAM, {kvc::MemoryDesc{source}}};
    kvc::MemoryDescs destinationDescs{kvc::MemoryType::kDRAM, {kvc::MemoryDesc{destination}}};
    kvc::TransferRequest request{kvc::TransferOp::kWRITE, sourceDescs, destinationDescs, "shutdownPeer"};
    auto const waitBudget = std::chrono::seconds(10);
    std::promise<void> firstShutdownEntered;
    std::promise<void> secondShutdownEntered;
    std::promise<void> streamControlEntered;
    std::promise<bool> repeatedRegistration;
    std::promise<void> invalidationEntered;
    auto firstEntered = firstShutdownEntered.get_future();
    auto secondEntered = secondShutdownEntered.get_future();
    auto streamEntered = streamControlEntered.get_future();
    auto registrationResult = repeatedRegistration.get_future();
    auto invalidateEntered = invalidationEntered.get_future();
    std::future<std::unique_ptr<kvc::TransferStatus>> submission;
    std::future<void> firstShutdown;
    std::future<void> secondShutdown;
    std::vector<std::future<bool>> admissionProbes;
    std::future<bool> clearing;
    std::future<void> invalidation;
    std::promise<void> resumeSubmission;
    controls->resumePost = resumeSubmission.get_future().share();
    auto posted = controls->postEntered.get_future();
    submission = std::async(std::launch::async, [&] { return agent->submitTransferRequests(request); });
    ASSERT_EQ(posted.wait_for(waitBudget), std::future_status::ready);
    firstShutdown = std::async(std::launch::async,
        [&]
        {
            firstShutdownEntered.set_value();
            agent->shutdown();
        });
    secondShutdown = std::async(std::launch::async,
        [&]
        {
            secondShutdownEntered.set_value();
            agent->shutdown();
        });
    EXPECT_EQ(firstEntered.wait_for(waitBudget), std::future_status::ready);
    EXPECT_EQ(secondEntered.wait_for(waitBudget), std::future_status::ready);
    bool const admissionClosed = waitForShutdownRejection(
        [&]
        {
            try
            {
                (void) agent->getLocalAgentDesc();
            }
            catch (tensorrt_llm::common::TllmException const& exception)
            {
                return std::string(exception.what()).find("getLocalAgentDesc called after shutdown")
                    != std::string::npos;
            }
            return false;
        },
        firstShutdown, admissionProbes);
    EXPECT_TRUE(admissionClosed);
    clearing = std::async(std::launch::async,
        [&]
        {
            streamControlEntered.set_value();
            repeatedRegistration.set_value(
                agent->setScatterOrderStream(reinterpret_cast<std::uintptr_t>(orderStream.get())));
            return agent->setScatterOrderStream(0);
        });
    invalidation = std::async(std::launch::async,
        [&]
        {
            invalidationEntered.set_value();
            agent->invalidateRemoteAgent("shutdownPeer");
        });
    EXPECT_EQ(streamEntered.wait_for(waitBudget), std::future_status::ready);
    EXPECT_EQ(invalidateEntered.wait_for(waitBudget), std::future_status::ready);
    if (registrationResult.wait_for(std::chrono::seconds(1)) == std::future_status::ready)
    {
        EXPECT_TRUE(registrationResult.get());
    }
    if (clearing.wait_for(std::chrono::seconds(1)) == std::future_status::ready)
    {
        EXPECT_TRUE(clearing.get());
    }
    EXPECT_EQ(invalidation.wait_for(std::chrono::seconds(1)), std::future_status::timeout);
    EXPECT_EQ(firstShutdown.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    EXPECT_EQ(secondShutdown.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    resumeSubmission.set_value();
    EXPECT_NE(submission.get(), nullptr);
    firstShutdown.get();
    secondShutdown.get();
    if (clearing.valid())
    {
        EXPECT_NO_THROW((void) clearing.get());
    }
    EXPECT_NO_THROW(invalidation.get());
    for (auto& probe : admissionProbes)
    {
        if (probe.valid())
        {
            (void) probe.get();
        }
    }
    EXPECT_NO_THROW(agent->shutdown());
    EXPECT_NO_THROW(agent->invalidateRemoteAgent("shutdownPeer"));
    EXPECT_FALSE(agent->setScatterOrderStream(0));
    EXPECT_FALSE(agent->peerSupportsBounce("shutdownPeer"));
    EXPECT_THROW(agent->getLocalAgentDesc(), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->registerMemory(sourceDescs), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->deregisterMemory(sourceDescs), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->loadRemoteAgent("shutdownPeer", agentDesc), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->loadRemoteAgent("shutdownPeer", connectionInfo), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->submitTransferRequests(request), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->notifySyncMessage("shutdownPeer", "ready"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->getNotifiedSyncMessages(), tensorrt_llm::common::TllmException);
    EXPECT_THROW(agent->checkRemoteDescs("shutdownPeer", destinationDescs), tensorrt_llm::common::TllmException);
}

TEST(BounceTransportFailure, LoopbackShutdownClosesAdmissionBeforeDraining)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    {
        nixlAgent prerequisite{"loopbackPrerequisite", nixlAgentConfig{true}};
        nixl_b_params_t options;
        nixlBackendH* backend = nullptr;
        auto const status = prerequisite.createBackend("GDS", options, backend);
        if (status != NIXL_SUCCESS || !backend)
        {
            GTEST_SKIP() << "NIXL GDS backend unavailable, status=" << status;
        }
    }
    kvc::BaseAgentConfig config{"loopbackShutdownAgent", true, false, true};
    kvc::NixlLoopbackAgent agent{config};
    void* deviceMemory = nullptr;
    ASSERT_EQ(cudaMalloc(&deviceMemory, 2), cudaSuccess);
    std::unique_ptr<void, decltype(&cudaFree)> memoryOwner{deviceMemory, cudaFree};
    kvc::MemoryDescs memory{
        kvc::MemoryType::kVRAM, {{deviceMemory, 1, 0}, {static_cast<char*>(deviceMemory) + 1, 1, 0}}};
    auto firstInput = makePipe();
    auto secondInput = makePipe();
    std::vector<kvc::FileDesc> descriptors;
    descriptors.emplace_back(std::move(firstInput.first));
    descriptors.emplace_back(std::move(secondInput.first));
    kvc::FileDescs files{std::move(descriptors)};
    kvc::MemoryDescs emptyMemory{kvc::MemoryType::kDRAM, {}};
    kvc::FileDescs emptyFiles{{}};
    EXPECT_NO_THROW(agent.executeLoopbackRequest(emptyMemory, emptyFiles, false));
    char const byte = 1;
    ASSERT_EQ(::write(static_cast<int>(firstInput.second.getFd()), &byte, 1), 1);
    auto const waitBudget = std::chrono::seconds(10);
    std::promise<void> shutdownEntered;
    auto entered = shutdownEntered.get_future();
    std::future<void> submission;
    std::future<void> shutdown;
    std::vector<std::future<bool>> admissionProbes;
    {
        auto releaseInput = std::move(secondInput.second);
        submission = std::async(std::launch::async, [&] { agent.executeLoopbackRequest(memory, files, false); });
        int unread = 1;
        int readStatus = 0;
        auto const deadline = std::chrono::steady_clock::now() + waitBudget;
        while (unread != 0 && submission.wait_for(std::chrono::seconds(0)) != std::future_status::ready
            && std::chrono::steady_clock::now() < deadline)
        {
            readStatus = ::ioctl(static_cast<int>(files.getDescs().front().getFd()), FIONREAD, &unread);
            if (readStatus != 0)
            {
                break;
            }
            std::this_thread::yield();
        }
        EXPECT_EQ(readStatus, 0);
        EXPECT_EQ(unread, 0);
        EXPECT_EQ(submission.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
        shutdown = std::async(std::launch::async,
            [&]
            {
                shutdownEntered.set_value();
                agent.shutdown();
            });
        EXPECT_EQ(entered.wait_for(waitBudget), std::future_status::ready);
        bool const admissionClosed = waitForShutdownRejection(
            [&]
            {
                try
                {
                    agent.executeLoopbackRequest(emptyMemory, emptyFiles, false);
                }
                catch (tensorrt_llm::common::TllmException const& exception)
                {
                    return std::string(exception.what()).find("executeLoopbackRequest called after shutdown")
                        != std::string::npos;
                }
                return false;
            },
            shutdown, admissionProbes);
        EXPECT_TRUE(admissionClosed);
        EXPECT_EQ(shutdown.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
        EXPECT_EQ(::write(static_cast<int>(releaseInput.getFd()), &byte, 1), 1);
    }
    EXPECT_NO_THROW(submission.get());
    EXPECT_NO_THROW(shutdown.get());
    for (auto& probe : admissionProbes)
    {
        if (probe.valid())
        {
            (void) probe.get();
        }
    }
    EXPECT_NO_THROW(agent.shutdown());
    EXPECT_THROW(agent.executeLoopbackRequest(emptyMemory, emptyFiles, false), tensorrt_llm::common::TllmException);
}

// A peer that never GRANTs must fail the request on requestTimeoutMs, not hang. The WANT is
// DELIVERED to a live ROUTER that no transport ever recv()s on (a "ghost"), so this covers the
// stronger case (WANT accepted, nobody grants) as well as the weaker unknown-peer one (WANT
// dropped at send) — checkTimeouts must resolve the future kFAILURE either way.
TEST(BounceTransportFailure, NoGrantTimesOutNotHang)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/500);
    auto t = bounce_test::makeNode("ngSolo", c, 1024);
    if (!t)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    // A bound ROUTER that no transport ever recv()s on -> the WANT is delivered but never granted.
    b::ZmqControlChannel ghost("ghostPeer");
    t->tx->addPeer("ghostPeer", ghost.localEndpoint());

    auto bufs = bounce_test::makeXferBufs(8, 256, /*seed=*/1);
    auto fut = t->tx->submit(bufs.srcDescs, bufs.dstDescs, "ghostPeer");
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready) << "request hung with no grant";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kNoProgressTimeout);

    t->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// The posted write reports failure -> the request must FAIL (not hang, not falsely succeed).
// The sender is a FakeXferAgent whose writes always poll as FAILURE.
TEST(BounceTransportFailure, WriteFailureFailsRequest)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    auto ctl = std::make_shared<XferControls>();
    ctl->failWrites.store(true, std::memory_order_release);
    auto A = makeFakeNode("feA", c, ctl);
    auto B = bounce_test::makeNode("feB", c, 1024);
    if (!A || !B)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    A->tx->addPeer("feB", B->ch->localEndpoint());
    B->tx->addPeer("feA", A->ch->localEndpoint());

    auto bufs = bounce_test::makeXferBufs(8, 256, /*seed=*/1);
    auto fut = A->tx->submit(bufs.srcDescs, bufs.dstDescs, "feB");
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(10)), std::future_status::ready) << "write failure hung";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kWriteFailed);
    EXPECT_GE(ctl->postCount.load(std::memory_order_acquire), 1u);

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

TEST(BounceTransportFailure, FailedWriteWaitsForDestinationScatter)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/1500);
    auto sender = bounce_test::makeNode("drainA", c, 1024);
    auto receiver = bounce_test::makeNode("drainB", c, 1024);
    if (!sender || !receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    bounce_test::wirePair(*sender, *receiver);

    auto bufs = bounce_test::makeXferBufs(8, 256, /*seed=*/7);
    std::vector<b::ExecCtx*> held;
    while (auto* ctx = receiver->exec->tryAcquire())
    {
        held.push_back(ctx);
    }
    auto result = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "drainB");
    std::shared_future<bool> drain;
    if (result.wait_for(std::chrono::seconds(10)) == std::future_status::ready)
    {
        EXPECT_EQ(result.get().state, kvc::TransferState::kFAILURE);
        EXPECT_EQ(result.get().reason, b::BounceFailReason::kNoProgressTimeout);
        EXPECT_FALSE(result.get().remoteDrained);
        if (result.get().remoteDrain)
        {
            drain = result.get().remoteDrain->result;
        }
    }
    EXPECT_TRUE(drain.valid());
    if (drain.valid())
    {
        EXPECT_EQ(drain.wait_for(std::chrono::milliseconds(c.requestTimeoutMs + 100)), std::future_status::timeout);
    }
    EXPECT_FALSE(bounce_test::verifyXferBufs(bufs));
    for (auto* ctx : held)
    {
        receiver->exec->release(ctx);
    }
    if (drain.valid())
    {
        auto const ready = drain.wait_for(std::chrono::seconds(5));
        EXPECT_EQ(ready, std::future_status::ready);
        if (ready == std::future_status::ready)
        {
            EXPECT_TRUE(drain.get());
            EXPECT_TRUE(bounce_test::verifyXferBufs(bufs));
        }
    }
    sender->tx->shutdown();
    receiver->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A receiver that KNOWS a request cannot complete NACKs it, so the sender fails right away
// (kPeerNack) instead of waiting out requestTimeoutMs (kNoProgressTimeout). Provoked via the WANT
// chunk-size rejection — the request-level NACK source (a rejected WANT): the sender's chunk cap
// exceeds the receiver's, so the single 8 KiB chunk is outside the receiver's (0, 4 KiB]. The
// cap-equality handshake gate lives in
// NixlTransferAgent::shouldUseBounce, which BounceTransport::submit never consults (wirePair only does
// loadRemoteAgent + addPeer), so the mismatched WANT reaches onWant directly.
TEST(BounceTransportFailure, ReceiverNackFailsSenderBeforeTimeout)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    constexpr int kTimeoutMs = 20000; // generous: the NACK bound below is timeout/2, the hang guard is 10 s
    auto senderCfg = cfg(kTimeoutMs);
    senderCfg.maxChunkSizeBytes = 8192;
    auto receiverCfg = cfg(kTimeoutMs); // maxChunkSizeBytes = 4096
    auto A = bounce_test::makeNode("nackA", senderCfg, 1024);
    auto B = bounce_test::makeNode("nackB", receiverCfg, 1024);
    if (!A || !B)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    bounce_test::wirePair(*A, *B);

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/8192, /*seed=*/12);
    auto const execBaseline = A->exec->freeCount(); // every gather ctx idle before submit
    auto const start = std::chrono::steady_clock::now();
    auto fut = A->tx->submit(bufs.srcDescs, bufs.dstDescs, "nackB");
    // Hang guard = the full request timeout, so a slow NACK fails the timing bound below, not this.
    ASSERT_EQ(fut.wait_for(std::chrono::milliseconds(kTimeoutMs)), std::future_status::ready) << "NACKed request hung";
    auto const elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kPeerNack);
    EXPECT_LT(elapsed, std::chrono::milliseconds(kTimeoutMs / 2)) << "NACK did not short-circuit the timeout";

    // The eager gather of the failed chunk holds an ExecCtx + staging region until failRequest (or,
    // for a still-running gather, the IO loop's drainOrphanGather()) releases both in one step. The
    // ctx assertion is a leak guard, not parked-branch coverage: it cannot tell the parked
    // (Gathering) branch from the immediate (Gathered) one — an 8 KiB eager gather finishes before
    // the ZMQ round trip, and if the NACK wins the race nothing was posted at all — so the
    // parked-gather branch is not deterministically exercised here (it would need a gather-stall
    // hook).
    auto const releaseDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (A->exec->freeCount() != execBaseline && std::chrono::steady_clock::now() < releaseDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(A->exec->freeCount(), execBaseline) << "orphaned gather ctx/staging not released after NACK";

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// DATA has no retransmission path in this protocol. Receiving it twice for one granted region must
// therefore produce one scatter and one ACK, rather than adding replay state for an impossible
// normal-flow event.
TEST(BounceTransportFailure, DuplicateDataProducesOneScatterAndAck)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel sender("dupDataSender");
    auto receiver = bounce_test::makeNode("dupDataReceiver", c, 1024); // receiver posts no writes
    if (!receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender.addPeer("dupDataReceiver", receiver->ch->localEndpoint()));

    // Hold every context so both DATA messages reach the reactor before the first scatter can finish.
    std::vector<b::ExecCtx*> heldExecContexts;
    while (auto* ctx = receiver->exec->tryAcquire())
    {
        heldExecContexts.push_back(ctx);
    }
    ASSERT_EQ(heldExecContexts.size(), receiver->exec->size());

    constexpr std::uint64_t rid = 17;
    sender.sendTo("dupDataReceiver", b::encodeWant(rid, {256}, sender.localEndpoint()));

    std::vector<b::BounceCreditEntry> credits;
    ASSERT_TRUE(waitGrant(sender, rid, std::chrono::seconds(5), credits));
    ASSERT_EQ(credits.size(), 1);

    void* dst = nullptr;
    ASSERT_EQ(cudaMalloc(&dst, 256), cudaSuccess);
    b::BounceScatterRun run{0, reinterpret_cast<std::uintptr_t>(dst), 0, 0, 256, 1};
    auto const data = b::encodeData(rid, /*chunkIdx=*/0, /*numChunks=*/1, credits.front().regionHandle, {run});
    sender.sendTo("dupDataReceiver", data);
    sender.sendTo("dupDataReceiver", data);
    // FIFO sentinel instead of a sleep: the reactor is a single FIFO consumer, so a GRANT for a
    // fresh rid sent after both DATA messages proves it already consumed them (the second region is
    // free under capRegions(2), so the sentinel WANT is grantable while rid=17 holds its region).
    constexpr std::uint64_t sentinelRid = 18;
    sender.sendTo("dupDataReceiver", b::encodeWant(sentinelRid, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> sentinelCredits;
    ASSERT_TRUE(waitGrant(sender, sentinelRid, std::chrono::seconds(5), sentinelCredits))
        << "sentinel WANT never granted; DATA messages may not have reached the reactor";
    for (auto* ctx : heldExecContexts)
    {
        receiver->exec->release(ctx);
    }

    EXPECT_EQ(countAcks(sender, std::chrono::seconds(2), rid), 1);

    receiver->tx->shutdown();
    EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

// A non-empty WANT has no retransmission path either (submit() sends it exactly once per fresh
// rid), so a replayed one for a live flow must be dropped: re-queueing would grant fresh regions
// over the still-held ones — the sender never writes the extras, so they leak — and the lease
// refresh would keep the flow off staleFlows() forever, defeating the reclaim that exists for
// exactly this state.
TEST(BounceTransportFailure, DuplicateWantIsDroppedWithoutRegrant)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel sender("dupWantSender");
    auto receiver = bounce_test::makeNode("dupWantReceiver", c, 1024); // receiver posts no writes
    if (!receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender.addPeer("dupWantReceiver", receiver->ch->localEndpoint()));

    constexpr std::uint64_t rid = 23;
    sender.sendTo("dupWantReceiver", b::encodeWant(rid, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> credits;
    ASSERT_TRUE(waitGrant(sender, rid, std::chrono::seconds(5), credits));
    ASSERT_EQ(credits.size(), 1u);

    // Replay the same WANT. The arena and the per-request cap both have room for a second region,
    // so a re-queue WOULD be granted — the negative assertion below therefore fails pre-fix.
    sender.sendTo("dupWantReceiver", b::encodeWant(rid, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> extra;
    EXPECT_FALSE(waitGrant(sender, rid, std::chrono::milliseconds(500), extra)) << "duplicate WANT was re-granted";

    receiver->tx->shutdown();
}

// WANT chunk sizes are untrusted peer input, and each of the two out-of-contract shapes is its own
// DoS pre-fix: a chunk of 0 can never be allocated, so the flow blocks forever, and once
// maybeActivateDrain() latches it as the drain flow, schedule() short-circuits before sweeping any
// other flow — every grant to every peer stops with no reclaim path (a pending-only flow holds no
// regions, so the lease sweep skips it). A chunk above the handshake-pinned maxChunkSizeBytes
// instead buddy-rounds up to the WHOLE usable arena (test config: 4097 -> 8192 = capacity), gets
// granted, and squats on it, starving all peers until the lease sweep. The receiver must reject
// both up front. The test drives each mode separately: park the zero-size flow, push the grant
// sequence past the drain bypass threshold with legitimate traffic, require fresh demand to still
// be granted; then send the oversized WANT and require the same.
TEST(BounceTransportFailure, MalformedWantChunkSizeIsRejectedNotWedged)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel sender("badWantSender");
    auto receiver = bounce_test::makeNode("badWantReceiver", c, 1024); // receiver posts no writes
    if (!receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender.addPeer("badWantReceiver", receiver->ch->localEndpoint()));

    sender.sendTo("badWantReceiver", b::encodeWant(/*rid=*/1, {0}, sender.localEndpoint()));

    // Drive enough legitimate grant/cancel cycles to push mGrantSequence past the drain bypass
    // threshold (max(kMinimumBypassGrants, kBypassRounds * ringSize) = 8 here); pre-fix this
    // latches rid=1 as the drain flow and the cycle after the eighth grant starves.
    for (std::uint64_t rid = 100; rid < 112; ++rid)
    {
        sender.sendTo("badWantReceiver", b::encodeWant(rid, {256}, sender.localEndpoint()));
        std::vector<b::BounceCreditEntry> credits;
        ASSERT_TRUE(waitGrant(sender, rid, std::chrono::seconds(5), credits)) << "legit WANT starved, rid=" << rid;
        // Cancel to release the granted region and drop the flow from the ring.
        sender.sendTo("badWantReceiver", b::encodeWant(rid, {}, sender.localEndpoint()));
    }

    // The receiver must still grant fresh legitimate demand — pre-fix the drain latch wedges this.
    sender.sendTo("badWantReceiver", b::encodeWant(/*rid=*/200, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> credits;
    EXPECT_TRUE(waitGrant(sender, 200, std::chrono::seconds(5), credits)) << "receiver wedged after zero-size WANT";
    sender.sendTo("badWantReceiver", b::encodeWant(200, {}, sender.localEndpoint()));

    // Oversized mode: pre-fix this grant monopolizes the whole arena, so the follow-up legitimate
    // WANT starves.
    sender.sendTo("badWantReceiver",
        b::encodeWant(/*rid=*/2, {static_cast<std::uint32_t>(c.maxChunkSizeBytes) + 1}, sender.localEndpoint()));
    sender.sendTo("badWantReceiver", b::encodeWant(/*rid=*/201, {256}, sender.localEndpoint()));
    credits.clear();
    EXPECT_TRUE(waitGrant(sender, 201, std::chrono::seconds(5), credits)) << "arena monopolized by oversized WANT";

    // The malformed flows themselves must never have been granted. The reactor is a single FIFO
    // consumer, so the completed rid=200/201 grants above prove both malformed WANTs were already
    // processed — these are not timing-window assertions.
    std::vector<b::BounceCreditEntry> badCredits;
    EXPECT_FALSE(waitGrant(sender, 1, std::chrono::milliseconds(200), badCredits)) << "zero-size WANT was granted";
    EXPECT_FALSE(waitGrant(sender, 2, std::chrono::milliseconds(200), badCredits)) << "oversized WANT was granted";

    receiver->tx->shutdown();
}

// The scatter worker sizes its plan by iterating the DATA run list; a hostile/corrupt run whose
// count is near 2^32 (bounceStride 0 keeps the span check happy) must be rejected up front, not
// counted piece by piece — pre-fix the worker (and the flow's region) is pinned for the whole
// count, which the rid=2 re-grant deadline below catches.
TEST(BounceTransportFailure, OversizedScatterRunListIsRejectedNotCounted)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/30000);
    capRegions(c, /*regionCap=*/1);                                   // arena holds exactly ONE region
    b::ZmqControlChannel sender("bigRunSender");
    auto receiver = bounce_test::makeNode("bigRunReceiver", c, 1024); // receiver posts no writes
    if (!receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender.addPeer("bigRunReceiver", receiver->ch->localEndpoint()));

    sender.sendTo("bigRunReceiver", b::encodeWant(/*rid=*/1, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> credits;
    ASSERT_TRUE(waitGrant(sender, 1, std::chrono::seconds(5), credits));
    ASSERT_EQ(credits.size(), 1u);

    void* dst = nullptr;
    ASSERT_EQ(cudaMalloc(&dst, 256), cudaSuccess);
    // count=2^32-1 with bounceStride=0: every piece reads the same 256 in-bounds bytes, so the
    // span check alone admits it; only the piece-count guard can reject it cheaply.
    b::BounceScatterRun run{/*bounceOffset=*/0, reinterpret_cast<std::uintptr_t>(dst), /*dstStride=*/0,
        /*bounceStride=*/0, /*pieceSize=*/256, /*count=*/0xFFFFFFFFu};
    sender.sendTo("bigRunReceiver",
        b::encodeData(/*rid=*/1, /*chunkIdx=*/0, /*numChunks=*/1, credits.front().regionHandle, {run}));

    // The rejected scatter must NACK the chunk (so a real sender fails at once) and never ACK it.
    // One full-window pump covers both: the NACK must arrive, and no ACK may show up afterwards.
    int acks = 0;
    bool nacked = false;
    pumpChannel(sender, std::chrono::seconds(2),
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (h.requestId != 1)
            {
                return false;
            }
            auto const type = static_cast<b::BounceMsgType>(h.msgType);
            if (type == b::BounceMsgType::kACK)
            {
                ++acks;
            }
            if (type == b::BounceMsgType::kNACK)
            {
                nacked = true;
                EXPECT_EQ(h.chunkIdx, 0u);
                EXPECT_EQ(h.regionHandle, credits.front().regionHandle);
            }
            return false;
        });
    EXPECT_TRUE(nacked) << "plan overflow was not NACKed";
    EXPECT_EQ(acks, 0);
    // The rejection must also release the single region promptly: rid=2 can only be granted once rid=1's
    // region is freed, which a worker stuck counting 2^32 pieces cannot do within the deadline.
    sender.sendTo("bigRunReceiver", b::encodeWant(/*rid=*/2, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> credits2;
    EXPECT_TRUE(waitGrant(sender, 2, std::chrono::seconds(5), credits2)) << "region pinned by oversized run list";

    receiver->tx->shutdown();
    EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

// A sender that takes a GRANT and then dies emits neither DATA nor a cancel, so nothing
// event-driven can ever reclaim its region — the receiver's grant lease must. After
// receiverFlowTimeoutMs of silence the flow is reclaimed and its region quarantined for
// quarantineMs, after which it must serve the next waiting flow; a late DATA for the expired
// grant must be dropped (no scatter, no ACK).
TEST(BounceTransportFailure, GrantLeaseExpiryReclaimsSilentSendersRegion)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/30000); // sender-side request timeout: irrelevant here
    c.receiverFlowTimeoutMs = 400;
    c.quarantineMs = 200;
    capRegions(c, /*regionCap=*/1);                               // arena holds exactly ONE region
    b::ZmqControlChannel sender("glSender");
    auto receiver = bounce_test::makeNode("glReceiver", c, 1024); // receiver posts no writes
    if (!receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender.addPeer("glReceiver", receiver->ch->localEndpoint()));

    // rid=1 takes the single region... and goes silent (models a dead/unreachable sender).
    sender.sendTo("glReceiver", b::encodeWant(/*rid=*/1, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> credit1;
    ASSERT_TRUE(waitGrant(sender, 1, std::chrono::seconds(5), credit1));
    ASSERT_EQ(credit1.size(), 1u);

    // rid=2 wants the region too. Before the lease (400ms) + quarantine (200ms) can possibly have
    // elapsed, it must NOT be granted (premature reclaim would race rid=1's hypothetical write).
    sender.sendTo("glReceiver", b::encodeWant(/*rid=*/2, {256}, sender.localEndpoint()));
    std::vector<b::BounceCreditEntry> credit2;
    EXPECT_FALSE(waitGrant(sender, 2, std::chrono::milliseconds(200), credit2))
        << "region re-granted before lease expiry";
    // ...but once the silent flow's lease expires and the quarantine passes, it must be.
    ASSERT_TRUE(waitGrant(sender, 2, std::chrono::seconds(10), credit2)) << "silent sender's region never reclaimed";
    ASSERT_EQ(credit2.size(), 1u);
    EXPECT_EQ(credit2.front().regionHandle, credit1.front().regionHandle); // the one region, recycled

    // Late DATA for the EXPIRED grant must be dropped (flow reclaimed -> heldByFlow false): exactly
    // one ACK total, and it belongs to rid=2's legitimate DATA.
    void* dst = nullptr;
    ASSERT_EQ(cudaMalloc(&dst, 256), cudaSuccess);
    b::BounceScatterRun run{0, reinterpret_cast<std::uintptr_t>(dst), 0, 0, 256, 1};
    sender.sendTo("glReceiver", b::encodeData(/*rid=*/1, 0, 1, credit1.front().regionHandle, {run}));
    sender.sendTo("glReceiver", b::encodeData(/*rid=*/2, 0, 1, credit2.front().regionHandle, {run}));
    int ackRid1 = 0;
    int ackRid2 = 0;
    pumpChannel(sender, std::chrono::seconds(2),
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (static_cast<b::BounceMsgType>(h.msgType) == b::BounceMsgType::kACK)
            {
                ackRid1 += h.requestId == 1 ? 1 : 0;
                ackRid2 += h.requestId == 2 ? 1 : 0;
            }
            return false;
        });
    EXPECT_EQ(ackRid1, 0) << "late DATA for an expired grant was scattered/ACKed";
    EXPECT_EQ(ackRid2, 1);

    receiver->tx->shutdown();
    EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

// GRANT and ACK messages carry peer-owned capabilities. Only the intended peer may grant, and an
// ACK is valid only for the matching region after that chunk has reached Sent.
TEST(BounceTransportFailure, RejectsWrongPeerGrantAndInvalidAcks)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel legitimate("validateLegitimate");
    b::ZmqControlChannel attacker("validateAttacker");
    auto ctl = std::make_shared<XferControls>(); // defaults: writes complete instantly
    auto sender = makeFakeNode("validateSender", c, ctl);
    if (!sender)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender->tx->addPeer("validateLegitimate", legitimate.localEndpoint()));
    ASSERT_TRUE(legitimate.addPeer("validateSender", sender->ch->localEndpoint()));
    ASSERT_TRUE(attacker.addPeer("validateSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/4);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "validateLegitimate");
    b::BounceCreditEntry credit{/*addr=*/0, /*len=*/256, /*devId=*/0, /*regionHandle=*/77};

    attacker.sendTo("validateSender", b::encodeGrant(/*requestId=*/1, {credit}));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(ctl->postCount.load(std::memory_order_acquire), 0u);

    // A wrong-peer NACK (and one for an unknown rid) must not kill the request: still in flight.
    attacker.sendTo("validateSender", b::encodeNack(/*requestId=*/1, /*chunkIdx=*/0, credit.regionHandle));
    legitimate.sendTo("validateSender", b::encodeNack(/*requestId=*/999, /*chunkIdx=*/0, 0));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);

    legitimate.sendTo("validateSender", b::encodeAck(/*requestId=*/1, /*chunkIdx=*/0, credit.regionHandle));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    legitimate.sendTo("validateSender", b::encodeGrant(/*requestId=*/1, {credit}));

    // Seeing DATA guarantees the matching sender chunk has transitioned to Sent.
    ASSERT_TRUE(pumpChannel(legitimate, std::chrono::seconds(5),
        [](b::BounceMsgHeader const& h, std::string const&)
        { return static_cast<b::BounceMsgType>(h.msgType) == b::BounceMsgType::kDATA; }));
    EXPECT_EQ(ctl->postCount.load(std::memory_order_acquire), 1u);

    attacker.sendTo("validateSender", b::encodeAck(/*requestId=*/1, /*chunkIdx=*/0, credit.regionHandle));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    legitimate.sendTo("validateSender", b::encodeAck(/*requestId=*/1, /*chunkIdx=*/0, credit.regionHandle + 1));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    legitimate.sendTo("validateSender", b::encodeAck(/*requestId=*/1, /*chunkIdx=*/0, credit.regionHandle));
    legitimate.sendTo("validateSender", b::encodeAck(/*requestId=*/1, /*chunkIdx=*/0, credit.regionHandle));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(fut.get().state, kvc::TransferState::kSUCCESS);

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A GRANT whose credit is smaller than its chunk (mispair/reorder) abandons the flow. Abandon must
// be terminal: pumpRequest ignores the request from then on, so (a) a LATER well-formed GRANT must
// not resurrect it — pre-fix it would attach, post the RDMA write, and refresh lastProgress, pushing
// the failure out by one extra timeout period per revived chunk (up to numChunks periods on a
// multi-chunk request with a peer that keeps granting) — and (b) checkTimeouts resolves the future
// kFAILURE with the abandon reason (kProtocolError, not the generic timeout).
TEST(BounceTransportFailure, CreditMispairAbandonIsTerminalAndIgnoresLaterGrants)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    // Generous timeout: the mispair GRANT must be DELIVERED and dispatched before checkTimeouts
    // can fire kNoProgressTimeout, or the reason assertion below flakes on a loaded machine.
    auto c = cfg(/*timeoutMs=*/2000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel peer("mispairPeer");
    auto ctl = std::make_shared<XferControls>(); // defaults: writes complete instantly
    auto sender = makeFakeNode("mispairSender", c, ctl);
    if (!sender)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender->tx->addPeer("mispairPeer", peer.localEndpoint()));
    ASSERT_TRUE(peer.addPeer("mispairSender", sender->ch->localEndpoint()));

    // One 256-byte chunk (packedBytes = 256).
    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/6);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "mispairPeer");

    // Undersized credit (128 < 256) -> mispair -> abandon; then a well-formed one that pre-fix
    // would attach and post. FIFO ordering to the single reactor consumer guarantees the mispair
    // is processed first.
    peer.sendTo(
        "mispairSender", b::encodeGrant(/*requestId=*/1, {{/*addr=*/0, /*len=*/128, /*devId=*/0, /*regionHandle=*/7}}));
    peer.sendTo(
        "mispairSender", b::encodeGrant(/*requestId=*/1, {{/*addr=*/0, /*len=*/256, /*devId=*/0, /*regionHandle=*/8}}));

    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready) << "abandoned flow never resolved";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kProtocolError);
    // The later valid GRANT must not have resurrected the abandoned flow into posting a write.
    EXPECT_EQ(ctl->postCount.load(std::memory_order_acquire), 0u) << "abandoned flow posted an RDMA write";

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// shutdown() with an in-flight (stuck) request must resolve its future FAILURE, never leave wait() hanging.
TEST(BounceTransportFailure, ShutdownFailsInflight)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/0); // timeout disabled -> only shutdown can resolve it
    auto t = bounce_test::makeNode("sdSolo", c, 1024);
    if (!t)
        GTEST_SKIP() << "NIXL agent/backend unavailable";

    auto bufs = bounce_test::makeXferBufs(8, 256, /*seed=*/1);
    auto fut = t->tx->submit(bufs.srcDescs, bufs.dstDescs, "nobody"); // stuck (no grant, no timeout)
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout); // still pending
    t->tx->shutdown();
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready) << "shutdown left request hanging";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kShutdown);

    bounce_test::freeXferBufs(bufs);
}

// Shutdown uses the status object's bounded release instead of polling forever. If the backend
// cannot abort, the future still fails promptly; the release is attempted once in failAll and once
// in its retry pass (the production NixlTransferStatus destructor makes a final attempt).
TEST(BounceTransportFailure, ShutdownReleaseFailureDoesNotHangOrLoseHandle)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/0);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel peer("shutdownReleasePeer");
    auto ctl = std::make_shared<XferControls>();
    ctl->allowTerminal.store(false, std::memory_order_release);
    ctl->releaseSucceeds.store(false, std::memory_order_release);
    auto sender = makeFakeNode("shutdownReleaseSender", c, ctl);
    if (!sender)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(sender->tx->addPeer("shutdownReleasePeer", peer.localEndpoint()));
    ASSERT_TRUE(peer.addPeer("shutdownReleaseSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/5);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "shutdownReleasePeer");
    b::BounceCreditEntry credit{/*addr=*/0, /*len=*/256, /*devId=*/0, /*regionHandle=*/91};
    peer.sendTo("shutdownReleaseSender", b::encodeGrant(/*requestId=*/1, {credit}));

    auto const postDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < postDeadline && ctl->postCount.load(std::memory_order_acquire) == 0)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(ctl->postCount.load(std::memory_order_acquire), 1u);

    auto const start = std::chrono::steady_clock::now();
    sender->tx->shutdown();
    // A write that never completes is drained for the fixed kShutdownWriteDrainMs (5 s) — intended
    // teardown behaviour — so the bound only asserts "bounded, no hang", not "instant".
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kShutdown);
    // failAll attempts the failed release exactly twice (initial + bounded retry), never spins.
    EXPECT_EQ(ctl->releaseCount.load(std::memory_order_acquire), 2u);
    bounce_test::freeXferBufs(bufs);
}

// forgetPeer() (the invalidateRemoteAgent path) must fail any in-flight request to the gone peer,
// even with the request timeout disabled, modeling a peer that drops out mid-transfer.
TEST(BounceTransportFailure, ForgetPeerFailsInflightRequest)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/0); // timeout disabled -> only forgetPeer can resolve it
    auto t = bounce_test::makeNode("fpSolo", c, 1024);
    if (!t)
        GTEST_SKIP() << "NIXL agent/backend unavailable";

    auto bufs = bounce_test::makeXferBufs(8, 256, /*seed=*/1);
    auto fut = t->tx->submit(bufs.srcDescs, bufs.dstDescs, "gonePeer");                   // stuck: never granted
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout); // still pending
    t->tx->forgetPeer("gonePeer");
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready) << "forgetPeer left request hanging";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kPeerDropped);

    // forgetPeer for an unrelated/unknown peer must be a harmless no-op (no crash).
    t->tx->forgetPeer("someoneElse");
    t->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// forgetPeer() while a transfer is in flight over REAL RDMA must not hang, leak, or corrupt. We
// submit then immediately forgetPeer the target; the request must RESOLVE (SUCCESS if it beat the
// queued reclaim, else FAILURE) — never hang. Then several FRESH transfers to the same peer must
// still complete byte-exact, proving forgetPeer's reclaim returned the regions to the arena and
// left the reactor healthy (a small arena would quickly expose a leaked allocation).
TEST(BounceTransportFailure, ForgetPeerInFlightRecovers)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/5000);
    std::size_t const maxDescs = std::max<std::size_t>(1024ULL, c.maxChunkSizeBytes / 256ULL);
    auto A = bounce_test::makeNode("fpA", c, maxDescs);
    auto B = bounce_test::makeNode("fpB", c, maxDescs);
    if (!A || !B)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    bounce_test::wirePair(*A, *B);

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/1);
    auto fut = A->tx->submit(bufs.srcDescs, bufs.dstDescs, "fpB");
    A->tx->forgetPeer("fpB"); // drop the peer (queued; applied on A's IO thread)
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(10)), std::future_status::ready) << "request hung after forgetPeer";
    auto const res = fut.get();
    EXPECT_TRUE(res.state == kvc::TransferState::kSUCCESS || res.state == kvc::TransferState::kFAILURE)
        << "unexpected state " << static_cast<int>(res.state);
    if (res.state == kvc::TransferState::kFAILURE)
    {
        EXPECT_EQ(res.reason, b::BounceFailReason::kPeerDropped);
    }
    bounce_test::freeXferBufs(bufs);

    // Recovery + no-leak: forgetPeer is a one-shot event; the scheduler/request reclaim is drained by
    // the time fut resolved, so these new flows aren't reclaimed. forgetPeer ALSO drops the
    // control-channel DEALER to fpB synchronously (on this thread), so re-establish it with addPeer
    // before recovering — deterministic because forgetPeer's removePeer happens-before this addPeer
    // (no async removePeer can race/erase the freshly re-added dealer). NIXL metadata persists, so
    // only the dealer is re-added (no loadRemoteAgent / full re-wire).
    A->tx->addPeer("fpB", B->ch->localEndpoint());
    for (int k = 0; k < 5; ++k)
    {
        auto rb
            = bounce_test::makeXferBufs(/*nDescs=*/20, /*descBytes=*/600, /*seed=*/static_cast<std::uint32_t>(50 + k));
        auto rf = A->tx->submit(rb.srcDescs, rb.dstDescs, "fpB");
        ASSERT_EQ(rf.wait_for(std::chrono::seconds(30)), std::future_status::ready)
            << "post-forget transfer hung k=" << k;
        EXPECT_EQ(rf.get().state, kvc::TransferState::kSUCCESS) << "post-forget transfer failed k=" << k;
        EXPECT_TRUE(bounce_test::verifyXferBufs(rb)) << "post-forget byte mismatch k=" << k;
        bounce_test::freeXferBufs(rb);
    }

    A->tx->shutdown();
    B->tx->shutdown();
}

// forget() must drop the gone peer's flows BEFORE freeing the orphaned regions of its queued (not yet
// started) scatter jobs: freeOrphanRegion() runs schedule(), so with free-first the region is
// granted straight back to a pending flow of the very peer being forgotten, and the reclaim that
// follows then quarantines it (quarantineMs) instead of returning it to the arena. Setup: the
// receiver's ExecPool is drained from the test so the single scatter worker spins in tryAcquire on
// job A while job B stays queued (mScattering set for both); a cancel flags both regions orphaned; a
// second WANT from the same peer is left pending (arena full); then forgetPeer. Correct order: the
// pending flow is gone before region B is freed, so a second peer's WANT gets it at once. Old order:
// region B goes to the forgotten peer's pending flow and is quarantined for 30 s, so the second peer
// starves (and the forgotten peer sees a GRANT after forgetPeer).
TEST(BounceTransportFailure, ForgetPeerFreesOrphanedRegionsToOtherPeersOnly)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/30000);
    c.scatterWorkerCount = 1;                     // exactly one job can be dequeued; the other must stay in mJobs
    c.quarantineMs = 30000;                       // the old-order symptom: the mis-granted region is parked this long
    capRegions(c, c.maxInflightChunksPerRequest); // arena holds exactly TWO regions
    b::ZmqControlChannel gone("fgGone");
    b::ZmqControlChannel other("fgOther");
    auto receiver = bounce_test::makeNode("fgReceiver", c, 1024); // receiver posts no writes
    if (!receiver)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    ASSERT_TRUE(gone.addPeer("fgReceiver", receiver->ch->localEndpoint()));
    ASSERT_TRUE(other.addPeer("fgReceiver", receiver->ch->localEndpoint()));
    // A zero-size WANT is NACKed inline by dispatch(); on the same DEALER it proves every earlier
    // message was processed, and the tick that dispatched it runs drainForgets() before recv()ing again.
    auto syncReactor = [&](std::uint64_t rid)
    {
        gone.sendTo("fgReceiver", b::encodeWant(rid, {0}, gone.localEndpoint()));
        return waitNack(gone, rid, std::chrono::seconds(5));
    };

    std::vector<b::ExecCtx*> heldExecContexts;
    while (auto* ctx = receiver->exec->tryAcquire())
    {
        heldExecContexts.push_back(ctx);
    }
    ASSERT_EQ(heldExecContexts.size(), receiver->exec->size());

    auto const chunk = static_cast<std::uint32_t>(c.maxChunkSizeBytes);
    gone.sendTo("fgReceiver", b::encodeWant(/*rid=*/1, {chunk, chunk}, gone.localEndpoint()));
    std::vector<b::BounceCreditEntry> credits;
    while (credits.size() < 2)
    {
        std::vector<b::BounceCreditEntry> more;
        ASSERT_TRUE(waitGrant(gone, 1, std::chrono::seconds(5), more));
        credits.insert(credits.end(), more.begin(), more.end());
    }
    ASSERT_EQ(credits.size(), 2u);

    void* dst = nullptr;
    ASSERT_EQ(cudaMalloc(&dst, 256), cudaSuccess);
    b::BounceScatterRun run{0, reinterpret_cast<std::uintptr_t>(dst), 0, 0, 256, 1};
    for (std::uint32_t i = 0; i < 2; ++i)
    {
        gone.sendTo("fgReceiver", b::encodeData(/*rid=*/1, i, /*numChunks=*/2, credits[i].regionHandle, {run}));
    }
    gone.sendTo("fgReceiver", b::encodeWant(/*rid=*/1, {}, gone.localEndpoint()));             // cancel -> orphans
    gone.sendTo("fgReceiver", b::encodeWant(/*rid=*/2, {chunk, chunk}, gone.localEndpoint())); // pending: arena full
    ASSERT_TRUE(syncReactor(/*rid=*/3)) << "cancel / pending WANT not processed";

    receiver->tx->forgetPeer("fgGone");
    ASSERT_TRUE(syncReactor(/*rid=*/4)) << "forget not applied"; // also re-adds fgGone's DEALER: a mis-grant is visible

    other.sendTo("fgReceiver", b::encodeWant(/*rid=*/10, {chunk}, other.localEndpoint()));
    std::vector<b::BounceCreditEntry> otherCredits;
    EXPECT_TRUE(waitGrant(other, 10, std::chrono::seconds(2), otherCredits))
        << "orphaned region not returned to the arena by forgetPeer (granted back to the forgotten peer?)";
    std::vector<b::BounceCreditEntry> stray;
    EXPECT_FALSE(waitGrant(gone, 2, std::chrono::milliseconds(200), stray)) << "forgotten peer was granted a region";

    for (auto* ctx : heldExecContexts)
    {
        receiver->exec->release(ctx);
    }
    receiver->tx->shutdown();
    EXPECT_EQ(cudaFree(dst), cudaSuccess);
}

// One sender -> TWO receivers sharing ONE small outgoing arena, deliberately oversubscribed: B and C
// can each grant up to their per-request limit, so aggregate grants exceed sender staging capacity.
// The IO thread must NOT block in acquireLocal (it would deadlock: posted chunks could never send
// DATA -> no ACK -> no region freed). With non-blocking acquire + parked credits, both transfers
// must still complete. (Models KV_TRANSFER_NUM_THREADS>1 fanning out to many peers.)
TEST(BounceTransportFailure, MultiPeerSharedOutgoingPoolNoDeadlock)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/15000);
    c.maxChunkSizeBytes = 4096;
    c.maxInflightChunksPerRequest = 2;
    // Arena holds only 2 max-size regions on every node: the sender's gather arena (2) is
    // oversubscribed by B+C's aggregate grants (up to 4).
    c.arenaAllocationGranularityBytes = c.maxChunkSizeBytes;
    c.arenaSizeBytes = 2ULL * c.maxChunkSizeBytes; // exactly 2 regions (power of two)
    std::size_t const maxDescs = std::max<std::size_t>(1024ULL, c.maxChunkSizeBytes / 256ULL);

    auto A = bounce_test::makeNode("mpA", c, maxDescs);
    auto B = bounce_test::makeNode("mpB", c, maxDescs);
    auto C = bounce_test::makeNode("mpC", c, maxDescs);
    if (!A || !B || !C)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    bounce_test::wirePair(*A, *B);
    bounce_test::wirePair(*A, *C);

    // 48 descs * 512B = 24KiB -> ~6 chunks of 4KiB each, so each transfer needs many credits.
    auto toB = bounce_test::makeXferBufs(48, 512, /*seed=*/2);
    auto toC = bounce_test::makeXferBufs(48, 512, /*seed=*/3);
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    threads.emplace_back(
        [&]
        {
            auto fut = A->tx->submit(toB.srcDescs, toB.dstDescs, B->name);
            if (fut.wait_for(std::chrono::seconds(40)) == std::future_status::ready
                && fut.get().state == kvc::TransferState::kSUCCESS)
                ok.fetch_add(1);
        });
    threads.emplace_back(
        [&]
        {
            auto fut = A->tx->submit(toC.srcDescs, toC.dstDescs, C->name);
            if (fut.wait_for(std::chrono::seconds(40)) == std::future_status::ready
                && fut.get().state == kvc::TransferState::kSUCCESS)
                ok.fetch_add(1);
        });
    for (auto& th : threads)
        th.join();
    EXPECT_EQ(ok.load(), 2) << "multi-peer oversubscribed outgoing arena did not both complete (deadlock?)";
    EXPECT_TRUE(bounce_test::verifyXferBufs(toB)) << "byte mismatch to B";
    EXPECT_TRUE(bounce_test::verifyXferBufs(toC)) << "byte mismatch to C";

    A->tx->shutdown();
    B->tx->shutdown();
    C->tx->shutdown();
    bounce_test::freeXferBufs(toB);
    bounce_test::freeXferBufs(toC);
}

// Many threads submit concurrently to the same transport pair -> all complete (thread-safety).
TEST(BounceTransportFailure, ConcurrentMultiThreadedSubmit)
{
    if (!bounce_test::hasCuda())
        GTEST_SKIP() << "no CUDA device";
    auto c = cfg(/*timeoutMs=*/10000);
    c.maxInflightChunksPerRequest = 4;
    std::size_t const maxDescs = std::max<std::size_t>(1024ULL, c.maxChunkSizeBytes / 256ULL);

    auto A = bounce_test::makeNode("cmtA", c, maxDescs);
    auto B = bounce_test::makeNode("cmtB", c, maxDescs);
    if (!A || !B)
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    bounce_test::wirePair(*A, *B);

    constexpr int kThreads = 8;
    std::vector<bounce_test::XferBufs> bufs(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        bufs[i] = bounce_test::makeXferBufs(6, 300, /*seed=*/static_cast<std::uint32_t>(10 + i));
    }
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
    {
        threads.emplace_back(
            [&, i]
            {
                auto fut = A->tx->submit(bufs[i].srcDescs, bufs[i].dstDescs, B->name);
                if (fut.wait_for(std::chrono::seconds(30)) == std::future_status::ready
                    && fut.get().state == kvc::TransferState::kSUCCESS)
                {
                    ok.fetch_add(1);
                }
            });
    }
    for (auto& th : threads)
    {
        th.join();
    }
    EXPECT_EQ(ok.load(), kThreads) << "not all concurrent submits succeeded";
    for (auto& bb : bufs)
    {
        EXPECT_TRUE(bounce_test::verifyXferBufs(bb));
    }

    A->tx->shutdown();
    B->tx->shutdown();
    for (auto& bb : bufs)
    {
        bounce_test::freeXferBufs(bb);
    }
}
