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
// Also: scatter destinations are bounded to registered VRAM, and control messages are authorized by tokens.
// The data plane is real NIXL (via bounceTestNixlNode helpers); NixlTransferAgent subclasses fake only
// the write primitive (FakeXferAgent, since real NIXL cannot be made to deterministically fail a write),
// count registry admissions (AdmissionObservingAgent) or substitute the registry (RecordedVramAgent).
//
// The happy-path / concurrency / bidirectional / multi-agent coverage lives in bounceAgentE2ETest,
// which drives the SAME pipeline through the production entry point (NixlTransferAgent::
// submitTransferRequests) with one-directional AgentDesc bootstrap, so it is not duplicated here.

#include "bounceTestNixlNode.h"

#include "tensorrt_llm/common/tllmException.h"
#include "tensorrt_llm/runtime/cudaStream.h"

#include <cuda.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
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
    std::promise<void> postEntered;            //!< One-shot signal from the held submission.
    std::shared_future<void> resumePost;       //!< Releases the held submission, including on a broken promise.
    std::atomic<bool> deregisterHeld{false};
    std::promise<void> deregisterEntered;      //!< One-shot signal while shutdown holds the exclusive lifecycle lock.
    std::shared_future<void> resumeDeregister; //!< Releases the first deregistration before real backend cleanup.

    // Wait up to `timeout` until `count` writes in total were posted.
    [[nodiscard]] bool waitForPosts(std::uint64_t count, std::chrono::milliseconds timeout) const
    {
        auto const deadline = std::chrono::steady_clock::now() + timeout;
        while (postCount.load(std::memory_order_acquire) < count)
        {
            if (std::chrono::steady_clock::now() >= deadline)
            {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    }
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

    void deregisterRegionImpl(void* base, std::size_t bytes, int deviceId) override
    {
        if (mCtl->resumeDeregister.valid() && !mCtl->deregisterHeld.exchange(true))
        {
            mCtl->deregisterEntered.set_value();
            mCtl->resumeDeregister.wait();
        }
        kvc::NixlTransferAgent::deregisterRegionImpl(base, bytes, deviceId);
    }

private:
    std::shared_ptr<XferControls> mCtl;
};

//! Observe ready public-call rejections without waiting on probes queued behind the lifecycle lock.
template <typename Probe>
bool waitForShutdownRejection(Probe probe, std::future<void> const& shutdown, std::vector<std::future<bool>>& pending,
    std::chrono::milliseconds budget)
{
    auto constexpr kPollInterval = std::chrono::milliseconds(100);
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
        if (shutdown.wait_for(kPollInterval) == std::future_status::ready)
        {
            break;
        }
    }
    return readyRejection();
}

// A REAL NixlTransferAgent that counts the scatters that took its registered-VRAM guard (see
// NixlTransferAgent::lockRegisteredVram). A scatter takes the guard before it checks its sources and
// destinations, so the count tells a test that a scatter reached its checks, not that it passed them.
class AdmissionObservingAgent final : public kvc::NixlTransferAgent
{
public:
    explicit AdmissionObservingAgent(kvc::BaseAgentConfig const& config)
        : kvc::NixlTransferAgent(config)
    {
    }

    [[nodiscard]] kvc::RegisteredVram::ReadGuard lockRegisteredVram() const override
    {
        auto guard = kvc::NixlTransferAgent::lockRegisteredVram();
        {
            std::lock_guard<std::mutex> lock(mMutex);
            ++mAdmissions;
        }
        mAdmitted.notify_all();
        return guard;
    }

    // Wait up to `timeout` until `count` scatters in total have taken the guard.
    [[nodiscard]] bool waitForAdmissions(std::size_t count, std::chrono::milliseconds timeout) const
    {
        std::unique_lock<std::mutex> lock(mMutex);
        return mAdmitted.wait_for(lock, timeout, [&] { return mAdmissions >= count; });
    }

private:
    mutable std::mutex mMutex;
    mutable std::condition_variable mAdmitted;
    mutable std::size_t mAdmissions{0};
};

// A REAL NixlTransferAgent whose scatters check their destinations against a registry the test fills
// directly, instead of the one registerMemory maintains.
class RecordedVramAgent final : public kvc::NixlTransferAgent
{
public:
    explicit RecordedVramAgent(kvc::BaseAgentConfig const& config)
        : kvc::NixlTransferAgent(config)
    {
    }

    [[nodiscard]] kvc::RegisteredVram::ReadGuard lockRegisteredVram() const override
    {
        return mRecorded.read();
    }

    [[nodiscard]] kvc::RegisteredVram& recorded()
    {
        return mRecorded;
    }

private:
    kvc::RegisteredVram mRecorded;
};

// Why a test skips when makeReceiver, makeRecordedNode or makeObservedNode returns nullptr.
constexpr char const* kNoNode = "no CUDA device, or the NIXL agent/backend is unavailable";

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

// makeNode for a node the test drives by hand, or nullptr without CUDA or a NIXL agent. `makeAgent`
// substitutes a NixlTransferAgent subclass.
std::unique_ptr<bounce_test::Node> makeReceiver(
    std::string const& name, b::BounceConfig const& c, bounce_test::AgentFactory const& makeAgent = nullptr)
{
    if (!bounce_test::hasCuda())
    {
        return nullptr;
    }
    return bounce_test::makeNode(name, c, 1024, makeAgent);
}

// makeReceiver with a RecordedVramAgent; `recorder` points at it.
std::unique_ptr<bounce_test::Node> makeRecordedNode(
    std::string const& name, b::BounceConfig const& c, RecordedVramAgent*& recorder)
{
    return makeReceiver(name, c,
        [&recorder](kvc::BaseAgentConfig const& agentConfig)
        {
            auto agent = std::make_unique<RecordedVramAgent>(agentConfig);
            recorder = agent.get();
            return agent;
        });
}

// makeReceiver with an AdmissionObservingAgent; `observer` points at it.
std::unique_ptr<bounce_test::Node> makeObservedNode(
    std::string const& name, b::BounceConfig const& c, AdmissionObservingAgent*& observer)
{
    return makeReceiver(name, c,
        [&observer](kvc::BaseAgentConfig const& agentConfig)
        {
            auto agent = std::make_unique<AdmissionObservingAgent>(agentConfig);
            observer = agent.get();
            return agent;
        });
}

// The request token the hand-driven senders below use for `rid`.
b::RequestToken requestTokenFor(std::uint64_t rid)
{
    b::RequestToken token{};
    token.bytes.fill(0xC5);
    std::memcpy(token.bytes.data(), &rid, sizeof(rid));
    return token;
}

b::BounceMsgType typeOf(b::BounceMsgHeader const& h)
{
    return static_cast<b::BounceMsgType>(h.msgType);
}

// A reply of `type` to the hand-driven request `rid`: it must carry requestTokenFor(rid).
bool repliesTo(b::BounceMsgHeader const& h, b::BounceMsgType type, std::uint64_t rid)
{
    return typeOf(h) == type && h.requestId == rid && h.requestToken == requestTokenFor(rid);
}

// The predicate form of repliesTo, for waitFor.
auto isReplyTo(b::BounceMsgType type, std::uint64_t rid)
{
    return [type, rid](b::BounceMsgHeader const& h) { return repliesTo(h, type, rid); };
}

bool isWant(b::BounceMsgHeader const& h)
{
    return typeOf(h) == b::BounceMsgType::kWANT && h.count > 0;
}

bool isCancel(b::BounceMsgHeader const& h)
{
    return typeOf(h) == b::BounceMsgType::kWANT && h.count == 0;
}

bool isData(b::BounceMsgHeader const& h)
{
    return typeOf(h) == b::BounceMsgType::kDATA;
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

// The header of the first message on `ch` within `budget` that `matches`, or nullopt.
template <typename Pred>
std::optional<b::BounceMsgHeader> waitFor(b::ZmqControlChannel& ch, std::chrono::milliseconds budget, Pred&& matches)
{
    std::optional<b::BounceMsgHeader> found;
    pumpChannel(ch, budget,
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (!matches(h))
            {
                return false;
            }
            found = h;
            return true;
        });
    return found;
}

// Wait up to `budget` for a GRANT for `rid`, decoding its credits into `out`.
bool waitGrant(b::ZmqControlChannel& ch, std::uint64_t rid, std::chrono::milliseconds budget,
    std::vector<b::BounceCreditEntry>& out)
{
    return pumpChannel(ch, budget,
        [&](b::BounceMsgHeader const& h, std::string const& blob)
        {
            if (!repliesTo(h, b::BounceMsgType::kGRANT, rid))
            {
                return false;
            }
            EXPECT_TRUE(b::decodeCredits(blob, h, out));
            return !out.empty();
        });
}

// The byte the scatter helpers below fill a granted region with before sending DATA.
constexpr unsigned char kRegionFill = 0x5A;

// Fill the first `bytes` of the region `credit` grants with kRegionFill, and wait for it, since the
// scatter reads the region on a non-blocking stream.
[[nodiscard]] bool fillRegion(b::BounceCreditEntry const& credit, std::uint32_t bytes)
{
    return cudaMemset(reinterpret_cast<void*>(credit.addr), kRegionFill, bytes) == cudaSuccess
        && cudaDeviceSynchronize() == cudaSuccess;
}

// Copy `bytes` of device memory at `ptr` to the host.
std::vector<unsigned char> readDevice(void const* ptr, std::size_t bytes)
{
    std::vector<unsigned char> host(bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), ptr, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    return host;
}

// Whether NIXL has a VRAM registration starting at `base`, as the agent's metadata shows.
bool nixlHasRegistered(kvc::NixlTransferAgent& agent, void const* base)
{
    auto const desc = agent.getLocalAgentDesc();
    auto const& regions = desc.getVramRegions();
    return std::any_of(regions.begin(), regions.end(),
        [base](kvc::VramRegionMeta const& region)
        { return region.baseAddr == reinterpret_cast<std::uintptr_t>(base); });
}

// A bare control channel that drives `receiver` as a bounce sender would: its WANT, DATA and cancel
// carry the receiver's receive token and requestTokenFor(rid).
class HandDrivenSender
{
public:
    HandDrivenSender(std::string const& name, bounce_test::Node const& receiver)
        : mChannel(name)
        , mReceiverName(receiver.name)
        , mReceiveToken(bounce_test::receiveTokenOf(receiver))
    {
        EXPECT_TRUE(mChannel.addPeer(receiver.name, receiver.ch->localEndpoint()));
    }

    // Without chunk sizes it is a cancel.
    void want(std::uint64_t rid, std::vector<std::uint32_t> const& chunkBytes)
    {
        send(b::encodeWant(rid, mReceiveToken, requestTokenFor(rid), chunkBytes, mChannel.localEndpoint()));
    }

    void cancel(std::uint64_t rid)
    {
        want(rid, {});
    }

    // A DATA for the flow that want(rid, ...) created.
    void data(std::uint64_t rid, std::uint64_t regionHandle, std::vector<b::BounceScatterRun> const& runs,
        std::uint32_t chunkIdx = 0, std::uint32_t numChunks = 1)
    {
        send(b::encodeData(rid, mReceiveToken, requestTokenFor(rid), chunkIdx, numChunks, regionHandle, runs));
    }

    void send(std::string const& blob)
    {
        mChannel.sendTo(mReceiverName, blob);
    }

    // WANT one chunk of `bytes` for `rid` and return the credit its GRANT carries, or nullopt.
    std::optional<b::BounceCreditEntry> requestGrant(
        std::uint64_t rid, std::uint32_t bytes, std::chrono::milliseconds budget = std::chrono::seconds(5))
    {
        want(rid, {bytes});
        std::vector<b::BounceCreditEntry> credits;
        if (!waitGrant(mChannel, rid, budget, credits) || credits.size() != 1)
        {
            return std::nullopt;
        }
        return credits.front();
    }

    // requestGrant() one chunk of pieceSize * count bytes, fill its region with kRegionFill, send one scatter run
    // of `count` pieces to dstAddr + p * dstStride, and return the reply to that DATA (ACK or NACK), or
    // nullopt on timeout.
    std::optional<b::BounceMsgType> scatterOnce(std::uint64_t rid, std::uint64_t dstAddr, std::uint32_t pieceSize,
        std::uint32_t count = 1, std::uint64_t dstStride = 0)
    {
        auto const credit = requestGrant(rid, pieceSize * count);
        if (!credit || !fillRegion(*credit, pieceSize * count))
        {
            return std::nullopt;
        }
        data(rid, credit->regionHandle, {b::BounceScatterRun{0, dstAddr, dstStride, pieceSize, pieceSize, count}});
        auto const reply = waitFor(mChannel, std::chrono::seconds(5),
            [rid](b::BounceMsgHeader const& h)
            { return repliesTo(h, b::BounceMsgType::kACK, rid) || repliesTo(h, b::BounceMsgType::kNACK, rid); });
        if (!reply)
        {
            return std::nullopt;
        }
        return typeOf(*reply);
    }

    [[nodiscard]] b::ZmqControlChannel& channel()
    {
        return mChannel;
    }

    [[nodiscard]] b::ReceiveToken const& receiveToken() const
    {
        return mReceiveToken;
    }

private:
    b::ZmqControlChannel mChannel;
    std::string mReceiverName;
    b::ReceiveToken mReceiveToken;
};

// Holds back the work queued on CUDA streams behind blockStream() until open() is called. Each blocked
// stream waits on the device for a host-mapped flag, so no host thread or CUDA call is held up
// meanwhile. The destructor opens the gate and waits for the blocked streams, so a failed assertion
// cannot leave a stream blocked.
class StreamGate
{
public:
    StreamGate()
    {
        void* flag = nullptr;
        EXPECT_EQ(cudaHostAlloc(&flag, sizeof(std::uint32_t), cudaHostAllocMapped), cudaSuccess);
        if (flag != nullptr)
        {
            mFlag = static_cast<std::uint32_t volatile*>(flag);
            *mFlag = 0;
            EXPECT_EQ(cudaHostGetDevicePointer(&mDeviceFlag, flag, 0), cudaSuccess);
        }
    }

    StreamGate(StreamGate const&) = delete;
    StreamGate& operator=(StreamGate const&) = delete;

    ~StreamGate()
    {
        open();
        for (auto stream : mBlocked)
        {
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
        if (mFlag != nullptr)
        {
            EXPECT_EQ(cudaFreeHost(const_cast<std::uint32_t*>(mFlag)), cudaSuccess);
        }
    }

    // Hold back `stream` until open(). CUDA_ERROR_NOT_SUPPORTED: the device cannot wait on host memory.
    [[nodiscard]] CUresult blockStream(cudaStream_t stream)
    {
        if (mDeviceFlag == nullptr)
        {
            return CUDA_ERROR_INVALID_VALUE;
        }
        auto const result = cuStreamWaitValue32(
            stream, reinterpret_cast<CUdeviceptr>(mDeviceFlag), /*value=*/1, CU_STREAM_WAIT_VALUE_GEQ);
        if (result == CUDA_SUCCESS)
        {
            mBlocked.push_back(stream);
        }
        return result;
    }

    void open()
    {
        if (mFlag != nullptr)
        {
            *mFlag = 1;
        }
    }

private:
    std::uint32_t volatile* mFlag{nullptr};
    void* mDeviceFlag{nullptr};
    std::vector<cudaStream_t> mBlocked;
};

// Hold back every scatter stream of `receiver` behind `gate`; returns the first failure.
CUresult blockScatterStreams(bounce_test::Node& receiver, StreamGate& gate)
{
    CUresult result = CUDA_SUCCESS;
    std::vector<b::ExecCtx*> contexts;
    while (auto* ctx = receiver.exec->tryAcquire())
    {
        contexts.push_back(ctx);
        if (result == CUDA_SUCCESS)
        {
            result = gate.blockStream(ctx->stream);
        }
    }
    for (auto* ctx : contexts)
    {
        receiver.exec->release(ctx);
    }
    return result;
}

// The request id of the scatter warmUpThenRequestGrant runs before the gated one.
constexpr std::uint64_t kWarmUpRid = 1;

// Scatter once into `dst` before any stream is gated, so the scatter kernel is loaded and a later
// launch does not wait for the blocked streams; then zero `dst` again, and return the credit for
// `rid` with its region filled.
std::optional<b::BounceCreditEntry> warmUpThenRequestGrant(
    HandDrivenSender& sender, std::uint64_t rid, void* dst, std::uint32_t bytes)
{
    if (sender.scatterOnce(kWarmUpRid, reinterpret_cast<std::uintptr_t>(dst), bytes) != b::BounceMsgType::kACK
        || cudaMemset(dst, 0, bytes) != cudaSuccess)
    {
        return std::nullopt;
    }
    auto const credit = sender.requestGrant(rid, bytes);
    if (!credit || !fillRegion(*credit, bytes))
    {
        return std::nullopt;
    }
    return credit;
}

// Count ACKs for `rid` over the FULL `budget` window (a negative-assertion helper: always runs to
// the deadline so extra/duplicate ACKs have time to show up).
int countAcks(b::ZmqControlChannel& ch, std::chrono::milliseconds budget, std::uint64_t rid)
{
    int n = 0;
    pumpChannel(ch, budget,
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (repliesTo(h, b::BounceMsgType::kACK, rid))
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
    auto const controls = std::make_shared<XferControls>();
    kvc::BaseAgentConfig config{
        "shutdownAgent", /*useProgThread=*/true, /*multiThread=*/false, /*useListenThread=*/true};
    config.agentBufferSizeMb = 2;
    config.bounceParams["scatter_on_order_stream"] = "1";
    auto const agent = std::make_unique<FakeXferAgent>(config, controls);
    config.mName = "shutdownPeer";
    kvc::NixlTransferAgent peer{config};
    agent->loadRemoteAgent("shutdownPeer", peer.getLocalAgentDesc());
    ASSERT_TRUE(agent->peerSupportsBounce("shutdownPeer"));
    ASSERT_TRUE(agent->setScatterOrderStream(reinterpret_cast<std::uintptr_t>(orderStream.get())));
    auto const agentDesc = agent->getLocalAgentDesc();
    auto const connectionInfo = agent->getLocalConnectionInfo();
    std::vector<char> source(16, 1);
    std::vector<char> destination(16, 0);
    kvc::MemoryDescs const sourceDescs{kvc::MemoryType::kDRAM, {kvc::MemoryDesc{source}}};
    kvc::MemoryDescs const destinationDescs{kvc::MemoryType::kDRAM, {kvc::MemoryDesc{destination}}};
    kvc::TransferRequest const request{kvc::TransferOp::kWRITE, sourceDescs, destinationDescs, "shutdownPeer"};
    std::vector<char> laterBuffer(16, 2);
    kvc::MemoryDescs const laterDescs{kvc::MemoryType::kDRAM, {kvc::MemoryDesc{laterBuffer}}};
    auto const rejectedAfterShutdown = [](auto const& call)
    {
        try
        {
            call();
        }
        catch (tensorrt_llm::common::TllmException const& exception)
        {
            return std::string(exception.what()).find("called after shutdown") != std::string::npos;
        }
        return false;
    };
    auto const rejectsRegistration = [&] { return rejectedAfterShutdown([&] { agent->registerMemory(laterDescs); }); };
    auto const rejectsDeregistration
        = [&] { return rejectedAfterShutdown([&] { agent->deregisterMemory(laterDescs); }); };
    auto constexpr kWaitBudget = std::chrono::seconds(10);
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
    std::future<bool> teardownProbe;
    std::future<bool> queuedRegistration;
    std::future<bool> registrationProbe;
    std::future<bool> deregistrationProbe;
    std::promise<void> resumeSubmission;
    std::promise<void> resumeTeardown;
    controls->resumePost = resumeSubmission.get_future().share();
    controls->resumeDeregister = resumeTeardown.get_future().share();
    auto posted = controls->postEntered.get_future();
    auto deregistered = controls->deregisterEntered.get_future();
    auto const rejectsDescription = [&agent]
    {
        try
        {
            (void) agent->getLocalAgentDesc();
        }
        catch (tensorrt_llm::common::TllmException const& exception)
        {
            return std::string(exception.what()).find("getLocalAgentDesc called after shutdown") != std::string::npos;
        }
        return false;
    };
    submission = std::async(std::launch::async, [&] { return agent->submitTransferRequests(request); });
    ASSERT_EQ(posted.wait_for(kWaitBudget), std::future_status::ready);
    // Admitted before shutdown, this registration holds the registration mutex while it waits behind the
    // posted write for the lifecycle lock. Registration calls made during the drain must not queue behind it.
    queuedRegistration = std::async(std::launch::async, rejectsRegistration);
    EXPECT_EQ(queuedRegistration.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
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
    EXPECT_EQ(firstEntered.wait_for(kWaitBudget), std::future_status::ready);
    EXPECT_EQ(secondEntered.wait_for(kWaitBudget), std::future_status::ready);
    bool const admissionClosed
        = waitForShutdownRejection(rejectsDescription, firstShutdown, admissionProbes, kWaitBudget);
    EXPECT_TRUE(admissionClosed);
    registrationProbe = std::async(std::launch::async, rejectsRegistration);
    deregistrationProbe = std::async(std::launch::async, rejectsDeregistration);
    EXPECT_EQ(registrationProbe.wait_for(kWaitBudget), std::future_status::ready);
    EXPECT_EQ(deregistrationProbe.wait_for(kWaitBudget), std::future_status::ready);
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
    EXPECT_EQ(streamEntered.wait_for(kWaitBudget), std::future_status::ready);
    EXPECT_EQ(invalidateEntered.wait_for(kWaitBudget), std::future_status::ready);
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
    EXPECT_EQ(deregistered.wait_for(kWaitBudget), std::future_status::ready);
    teardownProbe = std::async(std::launch::async, rejectsDescription);
    auto const probeStatus = teardownProbe.wait_for(kWaitBudget);
    EXPECT_EQ(probeStatus, std::future_status::ready);
    if (probeStatus == std::future_status::ready)
    {
        EXPECT_TRUE(teardownProbe.get());
    }
    EXPECT_EQ(firstShutdown.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    EXPECT_EQ(secondShutdown.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    resumeTeardown.set_value();
    firstShutdown.get();
    secondShutdown.get();
    EXPECT_TRUE(queuedRegistration.get());
    EXPECT_TRUE(registrationProbe.get());
    EXPECT_TRUE(deregistrationProbe.get());
    if (teardownProbe.valid())
    {
        EXPECT_TRUE(teardownProbe.get());
    }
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
    ASSERT_TRUE(bounce_test::registerRawPeer(*t, "ghostPeer", ghost.localEndpoint(), b::ReceiveToken{}));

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
    ASSERT_TRUE(A->tx->registerPeerHandshake("feB", B->tx->localHandshakeBlob()));
    ASSERT_TRUE(B->tx->registerPeerHandshake("feA", A->tx->localHandshakeBlob()));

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
    ASSERT_TRUE(bounce_test::wirePair(*sender, *receiver));

    auto bufs = bounce_test::makeXferBufs(8, 256, /*seed=*/7);
    bounce_test::registerDst(*receiver->agent, bufs);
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
// sender registers the receiver with its own settings (registerRawPeer), bypassing the cap-equality
// handshake check, so the mismatched WANT reaches onWant directly. dst is registered, so a scatter
// would be accepted: the WANT rejection is the only source of the NACK.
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
    A->agent->loadRemoteAgent(B->name, B->agent->getLocalAgentDesc());
    B->agent->loadRemoteAgent(A->name, A->agent->getLocalAgentDesc());
    ASSERT_TRUE(bounce_test::registerRawPeer(*A, B->name, B->ch->localEndpoint(), bounce_test::receiveTokenOf(*B)));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/8192, /*seed=*/12);
    bounce_test::registerDst(*B->agent, bufs);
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
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    auto receiver = makeReceiver("dupDataReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("dupDataSender", *receiver);

    // Hold every context so both DATA messages reach the reactor before the first scatter can finish.
    std::vector<b::ExecCtx*> heldExecContexts;
    while (auto* ctx = receiver->exec->tryAcquire())
    {
        heldExecContexts.push_back(ctx);
    }
    ASSERT_EQ(heldExecContexts.size(), receiver->exec->size());

    constexpr std::uint64_t rid = 17;
    auto const credit = sender.requestGrant(rid, 256);
    ASSERT_TRUE(credit);

    bounce_test::DeviceBuffer const dst(256);
    ASSERT_NE(dst.get(), nullptr);
    bounce_test::ScopedRegistration const registration(*receiver->agent, dst.get(), 256);
    b::BounceScatterRun const run{0, reinterpret_cast<std::uintptr_t>(dst.get()), 0, 0, 256, 1};
    sender.data(rid, credit->regionHandle, {run});
    sender.data(rid, credit->regionHandle, {run});
    // FIFO sentinel instead of a sleep: the reactor is a single FIFO consumer, so a GRANT for a
    // fresh rid sent after both DATA messages proves it already consumed them (the second region is
    // free under capRegions(2), so the sentinel WANT is grantable while rid=17 holds its region).
    constexpr std::uint64_t sentinelRid = 18;
    ASSERT_TRUE(sender.requestGrant(sentinelRid, 256))
        << "sentinel WANT never granted; DATA messages may not have reached the reactor";
    for (auto* ctx : heldExecContexts)
    {
        receiver->exec->release(ctx);
    }

    EXPECT_EQ(countAcks(sender.channel(), std::chrono::seconds(2), rid), 1);

    receiver->tx->shutdown();
}

// A scatter writes only VRAM the receiver registered through registerMemory, in one registration or
// across several, and every piece of a run is checked. Each row scatters one run into a fresh zeroed
// pool with its own registrations: an ACKed run writes exactly its pieces, a NACKed one writes nothing.
// (Address-overflow runs are covered on synthetic addresses by registeredVramTest.)
TEST(BounceTransportFailure, ScatterDestinationsMustBeRegistered)
{
    auto receiver = makeReceiver("destReceiver", cfg(/*timeoutMs=*/5000));
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("destSender", *receiver);

    struct DestinationCase
    {
        char const* what;
        std::vector<std::pair<std::size_t, std::size_t>> registered; // (offset, bytes) within the pool
        std::size_t offset;                                          // the run's first piece
        std::uint32_t pieceSize;
        std::uint32_t count;
        std::uint64_t dstStride;
        b::BounceMsgType reply;
    };

    using b::BounceMsgType::kACK;
    using b::BounceMsgType::kNACK;
    std::vector<DestinationCase> const cases{
        {"below a registration", {{512, 256}}, 0, 256, 1, 0, kNACK},
        {"one byte past a registration", {{0, 256}}, 1, 256, 1, 0, kNACK},
        {"a second piece past a registration", {{0, 256}}, 0, 128, 2, 512, kNACK},
        {"inside a registration", {{0, 256}}, 0, 256, 1, 0, kACK},
        {"across adjacent registrations", {{0, 256}, {256, 256}}, 128, 256, 1, 0, kACK},
        {"pieces in separate registrations", {{0, 256}, {512, 256}}, 0, 256, 2, 512, kACK},
        {"contiguous over an unregistered gap", {{0, 256}, {512, 512}}, 0, 768, 1, 0, kNACK},
        {"inside the registration after a gap", {{0, 256}, {512, 512}}, 512, 512, 1, 0, kACK},
        {"after a registration nested in another", {{256, 128}, {0, 1024}}, 512, 256, 1, 0, kACK},
    };
    constexpr std::size_t kPoolBytes = 1024;
    std::uint64_t rid = 0;
    for (auto const& row : cases)
    {
        SCOPED_TRACE(row.what);
        bounce_test::DeviceBuffer const pool(kPoolBytes);
        ASSERT_NE(pool.get(), nullptr);
        auto* const base = static_cast<char*>(pool.get());
        std::vector<kvc::MemoryDesc> registered;
        for (auto const& [offset, bytes] : row.registered)
        {
            registered.emplace_back(base + offset, bytes, bounce_test::kNodeDevice);
        }
        bounce_test::ScopedRegistration const registration(
            *receiver->agent, kvc::RegisterDescs{kvc::MemoryType::kVRAM, std::move(registered)});

        EXPECT_EQ(sender.scatterOnce(++rid, reinterpret_cast<std::uintptr_t>(base + row.offset), row.pieceSize,
                      row.count, row.dstStride),
            row.reply);
        std::vector<unsigned char> expected(kPoolBytes, 0);
        for (std::uint32_t piece = 0; row.reply == kACK && piece < row.count; ++piece)
        {
            auto const first = expected.begin() + static_cast<std::ptrdiff_t>(row.offset + piece * row.dstStride);
            std::fill(first, first + row.pieceSize, kRegionFill);
        }
        EXPECT_EQ(readDevice(pool.get(), kPoolBytes), expected);
    }

    receiver->tx->shutdown();
}

// A destination stays one only while it is registered: once deregisterMemory returns, a scatter into
// it gets a NACK and writes nothing.
TEST(BounceTransportFailure, ScatterAfterDeregistrationIsNacked)
{
    auto receiver = makeReceiver("deregScatterReceiver", cfg(/*timeoutMs=*/5000));
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("deregScatterSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dst(kBytes);
    ASSERT_NE(dst.get(), nullptr);
    auto const dstAddr = reinterpret_cast<std::uintptr_t>(dst.get());
    std::optional<bounce_test::ScopedRegistration> registration;
    registration.emplace(*receiver->agent, dst.get(), kBytes);
    EXPECT_EQ(sender.scatterOnce(/*rid=*/1, dstAddr, kBytes), b::BounceMsgType::kACK);
    EXPECT_EQ(readDevice(dst.get(), kBytes), std::vector<unsigned char>(kBytes, kRegionFill));

    ASSERT_EQ(cudaMemset(dst.get(), 0, kBytes), cudaSuccess);
    registration.reset();
    EXPECT_EQ(sender.scatterOnce(/*rid=*/2, dstAddr, kBytes), b::BounceMsgType::kNACK);
    EXPECT_EQ(readDevice(dst.get(), kBytes), std::vector<unsigned char>(kBytes, 0));

    receiver->tx->shutdown();
}

namespace
{
// Whether cudaMemcpy3DBatchAsync, which copy-engine scatters use, runs on this device and driver.
bool copyEngineBatchSupported()
{
    bounce_test::DeviceBuffer const buffer(2);
    if (buffer.get() == nullptr)
    {
        return false;
    }
    cudaMemcpy3DBatchOp op{};
    op.src.type = cudaMemcpyOperandTypePointer;
    op.src.op.ptr.ptr = buffer.get();
    op.dst.type = cudaMemcpyOperandTypePointer;
    op.dst.op.ptr.ptr = static_cast<char*>(buffer.get()) + 1;
    op.extent = cudaExtent{/*width=*/1, /*height=*/1, /*depth=*/1};
    op.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    bool const supported = cudaMemcpy3DBatchAsync(1, &op, 0, cudaStreamPerThread) == cudaSuccess
        && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    (void) cudaGetLastError();
    return supported;
}

// Scatters a two-piece strided run into a registered destination, which the path `pathScatters` counts
// ACKs and writes, and the same run into an unregistered destination, which is NACKed, left untouched
// and never reaches that path.
void expectOnlyRegisteredDestinationsAreWritten(
    bounce_test::Node& receiver, HandDrivenSender& sender, std::function<std::uint64_t()> const& pathScatters)
{
    constexpr std::uint32_t kPieceBytes = 128;
    constexpr std::uint32_t kPieces = 2;
    constexpr std::uint64_t kDstStride = 256;
    constexpr std::size_t kDstBytes = 512;
    bounce_test::DeviceBuffer const registeredDst(kDstBytes);
    bounce_test::DeviceBuffer const unregisteredDst(kDstBytes);
    ASSERT_NE(registeredDst.get(), nullptr);
    ASSERT_NE(unregisteredDst.get(), nullptr);
    bounce_test::ScopedRegistration const registration(*receiver.agent, registeredDst.get(), kDstBytes);

    EXPECT_EQ(sender.scatterOnce(
                  /*rid=*/1, reinterpret_cast<std::uintptr_t>(registeredDst.get()), kPieceBytes, kPieces, kDstStride),
        b::BounceMsgType::kACK);
    EXPECT_EQ(pathScatters(), 1u) << "the scatter ran on another path";
    std::vector<unsigned char> expected(kDstBytes, 0);
    for (std::uint32_t piece = 0; piece < kPieces; ++piece)
    {
        auto const first = expected.begin() + static_cast<std::ptrdiff_t>(piece * kDstStride);
        std::fill(first, first + kPieceBytes, kRegionFill);
    }
    EXPECT_EQ(readDevice(registeredDst.get(), kDstBytes), expected);

    EXPECT_EQ(sender.scatterOnce(
                  /*rid=*/2, reinterpret_cast<std::uintptr_t>(unregisteredDst.get()), kPieceBytes, kPieces, kDstStride),
        b::BounceMsgType::kNACK);
    EXPECT_EQ(readDevice(unregisteredDst.get(), kDstBytes), std::vector<unsigned char>(kDstBytes, 0));
    EXPECT_EQ(pathScatters(), 1u) << "the NACKed scatter reached the path";
}
} // namespace

// A receiver without an order stream scatters with the copy engines (scatter_copy_engine), which take
// the same destination checks as the kernel scatter.
TEST(BounceTransportFailure, CopyEngineScatterWritesOnlyRegisteredDestinations)
{
    if (!bounce_test::hasCuda() || !copyEngineBatchSupported())
    {
        GTEST_SKIP() << "no CUDA device, or the device cannot run batched copy-engine copies";
    }
    auto c = cfg(/*timeoutMs=*/5000);
    c.scatterCopyEngine = true;
    auto receiver = makeReceiver("ceReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("ceSender", *receiver);
    expectOnlyRegisteredDestinationsAreWritten(
        *receiver, sender, [&] { return receiver->tx->copyEngineScatterCount(); });

    receiver->tx->shutdown();
}

// A receiver with an order stream (scatter_on_order_stream) scatters on it, with the same destination
// checks as the kernel scatter on a private stream; a NACKed scatter launches nothing there.
TEST(BounceTransportFailure, OrderStreamScatterWritesOnlyRegisteredDestinations)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << kNoNode;
    }
    // Declared before the receiver, so the receiver's workers are joined before the stream goes away.
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> const orderStream(stream, cudaStreamDestroy);
    auto c = cfg(/*timeoutMs=*/5000);
    c.scatterOnOrderStream = true;
    auto receiver = makeReceiver("osReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    ASSERT_TRUE(receiver->tx->setScatterOrderStream(orderStream.get()));
    HandDrivenSender sender("osSender", *receiver);
    expectOnlyRegisteredDestinationsAreWritten(*receiver, sender, [&] { return receiver->tx->orderedScatterCount(); });

    receiver->tx->shutdown();
}

// An admitted scatter on the order stream holds the registry guard, so deregisterMemory() waits, and sends
// no ACK until the order stream has run it. The order stream is held behind a gate, so the scatter is
// admitted and enqueued but cannot run until the gate opens.
TEST(BounceTransportFailure, OrderStreamScatterHoldsItsDestinationUntilItRuns)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << kNoNode;
    }
    // Declared before the receiver, so the receiver's workers are joined before the stream goes away.
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> const orderStream(stream, cudaStreamDestroy);
    auto c = cfg(/*timeoutMs=*/30000);
    c.scatterOnOrderStream = true;
    AdmissionObservingAgent* observer = nullptr;
    auto receiver = makeObservedNode("osGateReceiver", c, observer);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    ASSERT_TRUE(receiver->tx->setScatterOrderStream(orderStream.get()));
    HandDrivenSender sender("osGateSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dstBuffer(kBytes);
    ASSERT_NE(dstBuffer.get(), nullptr);
    void* const dst = dstBuffer.get();
    auto const dstRegion = bounce_test::vramRegion(dst, kBytes);
    receiver->agent->registerMemory(dstRegion);
    constexpr std::uint64_t rid = 2;
    auto const credit = warmUpThenRequestGrant(sender, rid, dst, kBytes);
    ASSERT_TRUE(credit);

    // Declared before the gate, so on an early return the gate opens before this waits for the
    // deregistration that the gate holds up.
    std::future<void> deregistered;
    StreamGate gate;
    auto const blocked = gate.blockStream(orderStream.get());
    if (blocked == CUDA_ERROR_NOT_SUPPORTED)
    {
        GTEST_SKIP() << "the device cannot make a stream wait on host memory";
    }
    ASSERT_EQ(blocked, CUDA_SUCCESS);
    b::BounceScatterRun const run{0, reinterpret_cast<std::uintptr_t>(dst), 0, 0, kBytes, 1};
    sender.data(rid, credit->regionHandle, {run});
    // The warm-up scatter was the first to take the guard.
    ASSERT_TRUE(observer->waitForAdmissions(/*count=*/2, std::chrono::seconds(5))) << "the scatter was never admitted";

    deregistered = std::async(std::launch::async, [&] { receiver->agent->deregisterMemory(dstRegion); });
    ASSERT_EQ(deregistered.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout)
        << "deregisterMemory returned while the scatter on the order stream could still write the range";
    EXPECT_FALSE(waitFor(sender.channel(), std::chrono::milliseconds(200), isReplyTo(b::BounceMsgType::kACK, rid)))
        << "the scatter was ACKed before the order stream ran it";

    gate.open();
    EXPECT_TRUE(waitFor(sender.channel(), std::chrono::seconds(5), isReplyTo(b::BounceMsgType::kACK, rid)));
    ASSERT_EQ(deregistered.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    EXPECT_EQ(readDevice(dst, kBytes), std::vector<unsigned char>(kBytes, kRegionFill));
    EXPECT_EQ(receiver->tx->orderedScatterCount(), 2u) << "the scatters ran other than on the order stream";

    receiver->tx->shutdown();
}

// The bounce arena is registered with NIXL through registerRegionImpl, as NixlTransferAgent registers
// it, but it is not a scatter destination: a scatter into it gets a NACK and leaves it unchanged.
TEST(BounceTransportFailure, ScatterIntoTheArenaIsNacked)
{
    auto receiver = makeReceiver("arenaReceiver", cfg(/*timeoutMs=*/5000));
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("arenaSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    // The upper half of the arena, away from the one region this test's WANT is granted.
    auto* const arenaTarget = static_cast<char*>(receiver->arena->base()) + receiver->arena->bytes() / 2;
    ASSERT_EQ(cudaMemset(arenaTarget, 0, kBytes), cudaSuccess);
    EXPECT_EQ(
        sender.scatterOnce(/*rid=*/1, reinterpret_cast<std::uintptr_t>(arenaTarget), kBytes), b::BounceMsgType::kNACK);
    EXPECT_EQ(readDevice(arenaTarget, kBytes), std::vector<unsigned char>(kBytes, 0));

    receiver->tx->shutdown();
}

// Only VRAM is a scatter destination: host memory registered with the receiver is rejected, though
// a standard NIXL peer could write it and the GPU could reach it.
TEST(BounceTransportFailure, ScatterIntoRegisteredHostMemoryIsNacked)
{
    auto receiver = makeReceiver("dramReceiver", cfg(/*timeoutMs=*/5000));
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("dramSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    void* host = nullptr;
    ASSERT_EQ(cudaHostAlloc(&host, kBytes, cudaHostAllocDefault), cudaSuccess);
    auto* const hostBytes = static_cast<unsigned char*>(host);
    std::fill(hostBytes, hostBytes + kBytes, 0);
    {
        bounce_test::ScopedRegistration const registration(
            *receiver->agent, kvc::RegisterDescs{kvc::MemoryType::kDRAM, {kvc::MemoryDesc{host, kBytes, 0}}});
        EXPECT_EQ(
            sender.scatterOnce(/*rid=*/1, reinterpret_cast<std::uintptr_t>(host), kBytes), b::BounceMsgType::kNACK);
        EXPECT_EQ(std::vector<unsigned char>(hostBytes, hostBytes + kBytes), std::vector<unsigned char>(kBytes, 0));
        receiver->tx->shutdown();
    }
    EXPECT_EQ(cudaFreeHost(host), cudaSuccess);
}

// deregisterMemory() does not return, nor deregister the range with NIXL, while an admitted scatter
// into the range may still write it. Meanwhile it holds up no agent call but registerMemory, which
// waits for it before reaching NIXL, so a register and a deregister cannot interleave their NIXL calls
// and registry updates. Every scatter stream is held behind a gate, so the scatter is admitted (it
// holds the registry guard) but cannot run until the gate opens.
TEST(BounceTransportFailure, DeregisterWaitsForAdmittedScatter)
{
    AdmissionObservingAgent* observer = nullptr;
    auto receiver = makeObservedNode("deregReceiver", cfg(/*timeoutMs=*/30000), observer);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("deregSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dstBuffer(kBytes);
    ASSERT_NE(dstBuffer.get(), nullptr);
    void* const dst = dstBuffer.get();
    auto const dstRegion = bounce_test::vramRegion(dst, kBytes);
    receiver->agent->registerMemory(dstRegion);
    constexpr std::uint64_t rid = 2;
    auto const credit = warmUpThenRequestGrant(sender, rid, dst, kBytes);
    ASSERT_TRUE(credit);

    // A second buffer, registered while the deregistration below is in progress.
    bounce_test::DeviceBuffer const other(kBytes);
    ASSERT_NE(other.get(), nullptr);
    auto const otherRegion = bounce_test::vramRegion(other.get(), kBytes);

    // Declared before the gate, so on an early return the gate opens before these wait for the agent
    // calls that the gate holds up.
    std::future<void> deregistered;
    std::future<kvc::AgentDesc> described;
    std::future<void> registered;
    StreamGate gate;
    auto const blocked = blockScatterStreams(*receiver, gate);
    if (blocked == CUDA_ERROR_NOT_SUPPORTED)
    {
        GTEST_SKIP() << "the device cannot make a stream wait on host memory";
    }
    ASSERT_EQ(blocked, CUDA_SUCCESS);
    b::BounceScatterRun const run{0, reinterpret_cast<std::uintptr_t>(dst), 0, 0, kBytes, 1};
    sender.data(rid, credit->regionHandle, {run});
    // The warm-up scatter was the first to take the guard.
    ASSERT_TRUE(observer->waitForAdmissions(/*count=*/2, std::chrono::seconds(5))) << "the scatter was never admitted";

    deregistered = std::async(std::launch::async, [&] { receiver->agent->deregisterMemory(dstRegion); });
    ASSERT_EQ(deregistered.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout)
        << "deregisterMemory returned while the scatter could still write the range";
    // Waiting for the scatter blocks no call that only reads the agent's state. (The bound only guards
    // against a hang: such a call would wait until the gate opens.)
    described = std::async(std::launch::async, [&] { return receiver->agent->getLocalAgentDesc(); });
    ASSERT_EQ(described.wait_for(std::chrono::seconds(30)), std::future_status::ready)
        << "getLocalAgentDesc waited for the deregistration";
    EXPECT_TRUE(nixlHasRegistered(*receiver->agent, dst))
        << "NIXL dropped the range while the scatter could still write it";
    // A registration waits for the deregistration in progress, before it reaches NIXL.
    registered = std::async(std::launch::async, [&] { receiver->agent->registerMemory(otherRegion); });
    ASSERT_EQ(registered.wait_for(std::chrono::milliseconds(300)), std::future_status::timeout);
    EXPECT_FALSE(nixlHasRegistered(*receiver->agent, other.get()))
        << "registerMemory reached NIXL during a deregistration";

    gate.open();
    ASSERT_EQ(deregistered.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    ASSERT_EQ(registered.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    EXPECT_TRUE(waitFor(sender.channel(), std::chrono::seconds(5), isReplyTo(b::BounceMsgType::kACK, rid)));
    EXPECT_EQ(readDevice(dst, kBytes), std::vector<unsigned char>(kBytes, kRegionFill));
    EXPECT_FALSE(nixlHasRegistered(*receiver->agent, dst));
    EXPECT_TRUE(nixlHasRegistered(*receiver->agent, other.get()));
    b::BounceScatterRun const otherRun{0, reinterpret_cast<std::uintptr_t>(other.get()), 0, 0, kBytes, 1};
    EXPECT_TRUE(receiver->agent->lockRegisteredVram().covers(otherRun, bounce_test::kNodeDevice));
    receiver->agent->deregisterMemory(otherRegion);

    receiver->tx->shutdown();
}

// registerMemory() records a range only after it registered it with NIXL and released the agent's
// lock, so while it waits for an admitted scatter to finish it holds up no call that only reads the
// agent's state. Every scatter stream is held behind a gate, as in DeregisterWaitsForAdmittedScatter.
TEST(BounceTransportFailure, RegisterDuringAnAdmittedScatterBlocksNoReader)
{
    AdmissionObservingAgent* observer = nullptr;
    auto receiver = makeObservedNode("regReceiver", cfg(/*timeoutMs=*/30000), observer);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("regSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dst(kBytes);
    bounce_test::DeviceBuffer const other(kBytes);
    ASSERT_NE(dst.get(), nullptr);
    ASSERT_NE(other.get(), nullptr);
    bounce_test::ScopedRegistration const dstRegistration(*receiver->agent, dst.get(), kBytes);
    constexpr std::uint64_t rid = 2;
    auto const credit = warmUpThenRequestGrant(sender, rid, dst.get(), kBytes);
    ASSERT_TRUE(credit);

    // Declared before the gate, so on an early return the gate opens before these wait for the agent
    // calls that the gate holds up.
    std::future<void> registered;
    std::future<kvc::AgentDesc> described;
    StreamGate gate;
    auto const blocked = blockScatterStreams(*receiver, gate);
    if (blocked == CUDA_ERROR_NOT_SUPPORTED)
    {
        GTEST_SKIP() << "the device cannot make a stream wait on host memory";
    }
    ASSERT_EQ(blocked, CUDA_SUCCESS);
    b::BounceScatterRun const run{0, reinterpret_cast<std::uintptr_t>(dst.get()), 0, 0, kBytes, 1};
    sender.data(rid, credit->regionHandle, {run});
    // The warm-up scatter was the first to take the guard.
    ASSERT_TRUE(observer->waitForAdmissions(/*count=*/2, std::chrono::seconds(5))) << "the scatter was never admitted";

    auto const otherRegion = bounce_test::vramRegion(other.get(), kBytes);
    registered = std::async(std::launch::async, [&] { receiver->agent->registerMemory(otherRegion); });
    ASSERT_EQ(registered.wait_for(std::chrono::milliseconds(300)), std::future_status::timeout)
        << "registerMemory recorded a range while a scatter held the registry";
    // The bound only guards against a hang: a call blocked by the registration would wait for the gate.
    described = std::async(std::launch::async, [&] { return receiver->agent->getLocalAgentDesc(); });
    ASSERT_EQ(described.wait_for(std::chrono::seconds(30)), std::future_status::ready)
        << "getLocalAgentDesc waited for the registration";
    auto const nixlDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!nixlHasRegistered(*receiver->agent, other.get()) && std::chrono::steady_clock::now() < nixlDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(nixlHasRegistered(*receiver->agent, other.get()))
        << "registerMemory waits for the scatter before it registers the range with NIXL";

    gate.open();
    ASSERT_EQ(registered.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    EXPECT_TRUE(waitFor(sender.channel(), std::chrono::seconds(5), isReplyTo(b::BounceMsgType::kACK, rid)));
    b::BounceScatterRun const otherRun{0, reinterpret_cast<std::uintptr_t>(other.get()), 0, 0, kBytes, 1};
    EXPECT_TRUE(receiver->agent->lockRegisteredVram().covers(otherRun, bounce_test::kNodeDevice));
    receiver->agent->deregisterMemory(otherRegion);

    receiver->tx->shutdown();
}

// A non-empty WANT has no retransmission path either (submit() sends it exactly once per fresh
// rid), so a replayed one for a live flow must be dropped: re-queueing would grant fresh regions
// over the still-held ones — the sender never writes the extras, so they leak — and the lease
// refresh would keep the flow off staleFlows() forever, defeating the reclaim that exists for
// exactly this state.
TEST(BounceTransportFailure, DuplicateWantIsDroppedWithoutRegrant)
{
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    auto receiver = makeReceiver("dupWantReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("dupWantSender", *receiver);

    constexpr std::uint64_t rid = 23;
    ASSERT_TRUE(sender.requestGrant(rid, 256));

    // Replay the same WANT. The arena and the per-request cap both have room for a second region,
    // so a re-queue WOULD be granted — the negative assertion below therefore fails pre-fix.
    sender.want(rid, {256});
    std::vector<b::BounceCreditEntry> extra;
    EXPECT_FALSE(waitGrant(sender.channel(), rid, std::chrono::milliseconds(500), extra))
        << "duplicate WANT was re-granted";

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
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    auto receiver = makeReceiver("badWantReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("badWantSender", *receiver);

    sender.want(/*rid=*/1, {0});

    // Drive enough legitimate grant/cancel cycles to push mGrantSequence past the drain bypass
    // threshold (max(kMinimumBypassGrants, kBypassRounds * ringSize) = 8 here); pre-fix this
    // latches rid=1 as the drain flow and the cycle after the eighth grant starves.
    for (std::uint64_t rid = 100; rid < 112; ++rid)
    {
        ASSERT_TRUE(sender.requestGrant(rid, 256)) << "legit WANT starved, rid=" << rid;
        // Cancel to release the granted region and drop the flow from the ring.
        sender.cancel(rid);
    }

    // The receiver must still grant fresh legitimate demand — pre-fix the drain latch wedges this.
    EXPECT_TRUE(sender.requestGrant(/*rid=*/200, 256)) << "receiver wedged after zero-size WANT";
    sender.cancel(200);

    // Oversized mode: pre-fix this grant monopolizes the whole arena, so the follow-up legitimate
    // WANT starves.
    sender.want(/*rid=*/2, {static_cast<std::uint32_t>(c.maxChunkSizeBytes) + 1});
    EXPECT_TRUE(sender.requestGrant(/*rid=*/201, 256)) << "arena monopolized by oversized WANT";

    // The malformed flows themselves must never have been granted. The reactor is a single FIFO
    // consumer, so the completed rid=200/201 grants above prove both malformed WANTs were already
    // processed — these are not timing-window assertions.
    std::vector<b::BounceCreditEntry> badCredits;
    EXPECT_FALSE(waitGrant(sender.channel(), 1, std::chrono::milliseconds(200), badCredits))
        << "zero-size WANT was granted";
    EXPECT_FALSE(waitGrant(sender.channel(), 2, std::chrono::milliseconds(200), badCredits))
        << "oversized WANT was granted";

    receiver->tx->shutdown();
}

// The scatter worker sizes its plan by iterating the DATA run list; a hostile/corrupt run list whose
// counts are near 2^32 (bounceStride 0 keeps the span check happy) must be rejected up front, not
// counted piece by piece. Counting would pin the worker (and the flow's region) far beyond the NACK
// window and the rid=2 re-grant deadline below.
TEST(BounceTransportFailure, OversizedScatterRunListIsRejectedNotCounted)
{
    auto c = cfg(/*timeoutMs=*/30000);
    capRegions(c, /*regionCap=*/1); // arena holds exactly ONE region
    auto receiver = makeReceiver("bigRunReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("bigRunSender", *receiver);

    auto const credit = sender.requestGrant(/*rid=*/1, 256);
    ASSERT_TRUE(credit);

    bounce_test::DeviceBuffer const dst(256);
    ASSERT_NE(dst.get(), nullptr);
    bounce_test::ScopedRegistration const registration(*receiver->agent, dst.get(), 256);
    // Each run has count=2^32-1 with bounceStride=0 and dstStride=0: every piece reads the same 256
    // in-bounds bytes and writes the same registered 256 bytes, so the source and destination checks
    // admit it; only the piece-count guard can reject it cheaply. One such run can be counted within
    // the deadlines on a fast host; 64 of them (2^38 pieces) cannot.
    b::BounceScatterRun const run{/*bounceOffset=*/0, reinterpret_cast<std::uintptr_t>(dst.get()), /*dstStride=*/0,
        /*bounceStride=*/0, /*pieceSize=*/256, /*count=*/0xFFFFFFFFu};
    std::vector<b::BounceScatterRun> const runs(64, run);
    sender.data(/*rid=*/1, credit->regionHandle, runs);

    // The rejected scatter must NACK the chunk (so a real sender fails at once) and never ACK it.
    // One full-window pump covers both: the NACK must arrive, and no ACK may show up afterwards.
    int acks = 0;
    bool nacked = false;
    pumpChannel(sender.channel(), std::chrono::seconds(2),
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (h.requestId != 1)
            {
                return false;
            }
            if (typeOf(h) == b::BounceMsgType::kACK)
            {
                ++acks;
            }
            if (repliesTo(h, b::BounceMsgType::kNACK, 1))
            {
                nacked = true;
                EXPECT_EQ(h.chunkIdx, 0u);
                EXPECT_EQ(h.regionHandle, credit->regionHandle);
            }
            return false;
        });
    EXPECT_TRUE(nacked) << "plan overflow was not NACKed";
    EXPECT_EQ(acks, 0);
    // The rejection must also release the single region promptly: rid=2 can only be granted once rid=1's
    // region is freed, which a worker stuck counting 2^32 pieces cannot do within the deadline.
    EXPECT_TRUE(sender.requestGrant(/*rid=*/2, 256)) << "region pinned by oversized run list";

    receiver->tx->shutdown();
}

// A sender that takes a GRANT and then dies emits neither DATA nor a cancel, so nothing
// event-driven can ever reclaim its region — the receiver's grant lease must. After
// receiverFlowTimeoutMs of silence the flow is reclaimed and its region quarantined for
// quarantineMs, after which it must serve the next waiting flow; a late DATA for the expired
// grant must be dropped (no scatter, no ACK).
TEST(BounceTransportFailure, GrantLeaseExpiryReclaimsSilentSendersRegion)
{
    auto c = cfg(/*timeoutMs=*/30000); // sender-side request timeout: irrelevant here
    c.receiverFlowTimeoutMs = 400;
    c.quarantineMs = 200;
    capRegions(c, /*regionCap=*/1); // arena holds exactly ONE region
    auto receiver = makeReceiver("glReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("glSender", *receiver);

    // rid=1 takes the single region... and goes silent (models a dead/unreachable sender).
    auto const credit1 = sender.requestGrant(/*rid=*/1, 256);
    ASSERT_TRUE(credit1);

    // rid=2 wants the region too. Before the lease (400ms) + quarantine (200ms) can possibly have
    // elapsed, it must NOT be granted (premature reclaim would race rid=1's hypothetical write).
    sender.want(/*rid=*/2, {256});
    std::vector<b::BounceCreditEntry> credit2;
    EXPECT_FALSE(waitGrant(sender.channel(), 2, std::chrono::milliseconds(200), credit2))
        << "region re-granted before lease expiry";
    // ...but once the silent flow's lease expires and the quarantine passes, it must be.
    ASSERT_TRUE(waitGrant(sender.channel(), 2, std::chrono::seconds(10), credit2))
        << "silent sender's region never reclaimed";
    ASSERT_EQ(credit2.size(), 1u);
    EXPECT_EQ(credit2.front().regionHandle, credit1->regionHandle); // the one region, recycled

    // Late DATA for the EXPIRED grant must be dropped (flow reclaimed -> heldByFlow false): exactly
    // one ACK total, and it belongs to rid=2's legitimate DATA.
    bounce_test::DeviceBuffer const dst(256);
    ASSERT_NE(dst.get(), nullptr);
    bounce_test::ScopedRegistration const registration(*receiver->agent, dst.get(), 256);
    b::BounceScatterRun const run{0, reinterpret_cast<std::uintptr_t>(dst.get()), 0, 0, 256, 1};
    sender.data(/*rid=*/1, credit1->regionHandle, {run});
    sender.data(/*rid=*/2, credit2.front().regionHandle, {run});
    int ackRid1 = 0;
    int ackRid2 = 0;
    pumpChannel(sender.channel(), std::chrono::seconds(2),
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (typeOf(h) == b::BounceMsgType::kACK)
            {
                ackRid1 += h.requestId == 1 ? 1 : 0;
                ackRid2 += repliesTo(h, b::BounceMsgType::kACK, 2) ? 1 : 0;
            }
            return false;
        });
    EXPECT_EQ(ackRid1, 0) << "late DATA for an expired grant was scattered/ACKed";
    EXPECT_EQ(ackRid2, 1);

    receiver->tx->shutdown();
}

// GRANT and ACK messages carry peer-owned capabilities. Only the request's receiver may grant, even
// with the request token (which an observer of the control network can read), and an ACK is valid
// only for the matching region after that chunk has reached Sent.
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
    ASSERT_TRUE(
        bounce_test::registerRawPeer(*sender, "validateLegitimate", legitimate.localEndpoint(), b::ReceiveToken{}));
    ASSERT_TRUE(legitimate.addPeer("validateSender", sender->ch->localEndpoint()));
    ASSERT_TRUE(attacker.addPeer("validateSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/4);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "validateLegitimate");
    auto const want = waitFor(legitimate, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value());
    auto const rid = want->requestId;
    auto const token = want->requestToken;
    b::BounceCreditEntry credit{/*addr=*/0, /*len=*/256, /*devId=*/0, /*regionHandle=*/77};

    attacker.sendTo("validateSender", b::encodeGrant(rid, token, {credit}));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(ctl->postCount.load(std::memory_order_acquire), 0u);

    // A wrong-peer NACK (and one for an unknown rid) must not kill the request: still in flight.
    attacker.sendTo("validateSender", b::encodeNack(rid, token, /*chunkIdx=*/0, credit.regionHandle));
    legitimate.sendTo("validateSender", b::encodeNack(/*requestId=*/999, token, /*chunkIdx=*/0, 0));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);

    legitimate.sendTo("validateSender", b::encodeAck(rid, token, /*chunkIdx=*/0, credit.regionHandle));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    legitimate.sendTo("validateSender", b::encodeGrant(rid, token, {credit}));

    // Seeing DATA guarantees the matching sender chunk has transitioned to Sent.
    ASSERT_TRUE(waitFor(legitimate, std::chrono::seconds(5), isData));
    EXPECT_EQ(ctl->postCount.load(std::memory_order_acquire), 1u);

    attacker.sendTo("validateSender", b::encodeAck(rid, token, /*chunkIdx=*/0, credit.regionHandle));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    legitimate.sendTo("validateSender", b::encodeAck(rid, token, /*chunkIdx=*/0, credit.regionHandle + 1));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    legitimate.sendTo("validateSender", b::encodeAck(rid, token, /*chunkIdx=*/0, credit.regionHandle));
    legitimate.sendTo("validateSender", b::encodeAck(rid, token, /*chunkIdx=*/0, credit.regionHandle));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(fut.get().state, kvc::TransferState::kSUCCESS);

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// Every WANT, DATA and cancel must carry the receiver's receive token, and a DATA or cancel for a
// flow also the request token of the WANT that created the flow, which only the flow's sender knows.
// One that lacks either is dropped: the WANT is not granted, the DATA scatters nothing and the cancel
// neither reclaims the flow nor gets a DRAIN_ACK, while a cancel with the flow's token is answered.
// The reactor consumes one peer's messages in order, so the reply to a later valid message proves
// that the forged ones before it were processed.
TEST(BounceTransportFailure, ReceiverDropsMessagesWithForgedTokens)
{
    auto receiver = makeReceiver("ftReceiver", cfg(/*timeoutMs=*/5000));
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("ftSender", *receiver);
    auto const& receiveToken = sender.receiveToken();
    auto wrongReceiveToken = receiveToken;
    wrongReceiveToken.bytes.back() ^= 0x01;
    auto const endpoint = sender.channel().localEndpoint();

    // WANT: only the one with the receive token is granted.
    sender.send(b::encodeWant(1, b::ReceiveToken{}, requestTokenFor(1), {256}, endpoint));
    sender.send(b::encodeWant(2, wrongReceiveToken, requestTokenFor(2), {256}, endpoint));
    sender.want(3, {256});
    std::vector<std::uint64_t> granted;
    ASSERT_TRUE(pumpChannel(sender.channel(), std::chrono::seconds(5),
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            if (typeOf(h) != b::BounceMsgType::kGRANT)
            {
                return false;
            }
            granted.push_back(h.requestId);
            return repliesTo(h, b::BounceMsgType::kGRANT, 3);
        }));
    EXPECT_EQ(granted, std::vector<std::uint64_t>{3});

    // Each forged DATA or cancel is followed by a valid DATA into the second half of `dst`; only that one
    // may land and be ACKed.
    struct Forgery
    {
        char const* what;
        b::ReceiveToken receiveToken;
        std::uint64_t requestTokenRidOffset; // the forgery carries requestTokenFor(rid + offset)
    };

    std::vector<Forgery> const forgeries{
        {"no receive token", b::ReceiveToken{}, 0},
        {"a wrong receive token", wrongReceiveToken, 0},
        {"another request's token", receiveToken, 1},
    };
    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dst(2 * kBytes);
    ASSERT_NE(dst.get(), nullptr);
    bounce_test::ScopedRegistration const registration(*receiver->agent, dst.get(), 2 * kBytes);
    auto const first = reinterpret_cast<std::uintptr_t>(dst.get());
    b::BounceScatterRun const toFirst{0, first, 0, 0, kBytes, 1};
    b::BounceScatterRun const toSecond{0, first + kBytes, 0, 0, kBytes, 1};
    using Forge = std::function<std::string(Forgery const&, std::uint64_t rid, std::uint64_t regionHandle)>;
    std::vector<std::pair<char const*, Forge>> const forgedMessages{
        {"DATA",
            [&](Forgery const& forgery, std::uint64_t rid, std::uint64_t regionHandle)
            {
                return b::encodeData(rid, forgery.receiveToken, requestTokenFor(rid + forgery.requestTokenRidOffset), 0,
                    1, regionHandle, {toFirst});
            }},
        {"cancel",
            [&](Forgery const& forgery, std::uint64_t rid, std::uint64_t) {
                return b::encodeCancel(
                    rid, forgery.receiveToken, requestTokenFor(rid + forgery.requestTokenRidOffset), endpoint);
            }},
    };
    std::vector<unsigned char> secondHalfFilled(2 * kBytes, 0);
    std::fill(secondHalfFilled.begin() + kBytes, secondHalfFilled.end(), kRegionFill);
    // The DRAIN_ACKs for `rid`, whatever their token, up to and including the first message that `stops`
    // matches, or -1 when none does within 5 s.
    auto const drainAcksUntil = [&](std::uint64_t rid, auto const& stops)
    {
        int drainAcks = 0;
        bool const stopped = pumpChannel(sender.channel(), std::chrono::seconds(5),
            [&](b::BounceMsgHeader const& h, std::string const&)
            {
                drainAcks += typeOf(h) == b::BounceMsgType::kDRAIN_ACK && h.requestId == rid ? 1 : 0;
                return stops(h);
            });
        return stopped ? drainAcks : -1;
    };
    std::uint64_t rid = 10;
    for (auto const& forgery : forgeries)
    {
        for (auto const& [message, forge] : forgedMessages)
        {
            SCOPED_TRACE(std::string(message) + " with " + forgery.what);
            ++rid;
            ASSERT_EQ(cudaMemset(dst.get(), 0, 2 * kBytes), cudaSuccess);
            auto const credit = sender.requestGrant(rid, kBytes);
            ASSERT_TRUE(credit);
            ASSERT_TRUE(fillRegion(*credit, kBytes));
            sender.send(forge(forgery, rid, credit->regionHandle));
            sender.data(rid, credit->regionHandle, {toSecond});
            // A DRAIN_ACK for the forged message would precede the ACK: both go over the one reply route.
            EXPECT_EQ(drainAcksUntil(rid, isReplyTo(b::BounceMsgType::kACK, rid)), 0);
            EXPECT_EQ(readDevice(dst.get(), 2 * kBytes), secondHalfFilled);
            // A cancel with the flow's own token is still answered, with that token (the flow has usually
            // finished by now).
            sender.cancel(rid);
            EXPECT_EQ(drainAcksUntil(rid, isReplyTo(b::BounceMsgType::kDRAIN_ACK, rid)), 1);
        }
    }

    receiver->tx->shutdown();
}

// A sender accepts a GRANT, NACK or ACK only with the token of the request it answers. A reply with
// another token is ignored, so the request times out instead of completing, and its DATA and cancel
// carry the receiver's receive token and the request's token.
TEST(BounceTransportFailure, SenderIgnoresRepliesWithoutTheRequestToken)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto c = cfg(/*timeoutMs=*/1500);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel receiver("rqReceiver");
    auto ctl = std::make_shared<XferControls>(); // defaults: writes complete instantly
    auto sender = makeFakeNode("rqSender", c, ctl);
    if (!sender)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    b::ReceiveToken receiveToken{};
    receiveToken.bytes.fill(0x3C);
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "rqReceiver", receiver.localEndpoint(), receiveToken));
    ASSERT_TRUE(receiver.addPeer("rqSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/8);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "rqReceiver");
    auto const want = waitFor(receiver, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value());
    EXPECT_EQ(want->receiveToken, receiveToken);
    auto const rid = want->requestId;
    auto const requestToken = want->requestToken;
    auto otherToken = requestToken;
    otherToken.bytes.back() ^= 0x01;

    // The GRANT with another token is ignored: the DATA names the region of the one with the request's.
    receiver.sendTo("rqSender", b::encodeGrant(rid, otherToken, {{/*addr=*/0, 256, 0, /*regionHandle=*/7}}));
    receiver.sendTo("rqSender", b::encodeGrant(rid, requestToken, {{/*addr=*/0, 256, 0, /*regionHandle=*/8}}));
    auto const data = waitFor(receiver, std::chrono::seconds(5), isData);
    ASSERT_TRUE(data.has_value());
    EXPECT_EQ(data->regionHandle, 8u);
    EXPECT_EQ(data->receiveToken, receiveToken);
    EXPECT_EQ(data->requestToken, requestToken);

    // Neither the NACK nor the ACK with another token resolves the request.
    receiver.sendTo("rqSender", b::encodeNack(rid, otherToken, 0, 8));
    receiver.sendTo("rqSender", b::encodeAck(rid, otherToken, 0, 8));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kNoProgressTimeout);

    auto const cancel = waitFor(receiver, std::chrono::seconds(5), isCancel);
    ASSERT_TRUE(cancel.has_value());
    EXPECT_EQ(cancel->requestId, rid);
    EXPECT_EQ(cancel->receiveToken, receiveToken);
    EXPECT_EQ(cancel->requestToken, requestToken);

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A DRAIN_ACK tells a sender that the receiver has finished scattering for one failed request. Requests
// of two senders can have the same rid at the same receiver, so a DRAIN_ACK for the rid that carries
// another request's token (as when another sender's DRAIN_ACK reaches this one) must not complete the
// drain.
TEST(BounceTransportFailure, DrainAckIsBoundToItsRequest)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto c = cfg(/*timeoutMs=*/5000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel receiver("daReceiver");
    b::ReceiveToken receiveToken{};
    receiveToken.bytes.fill(0x6B);
    auto ctl = std::make_shared<XferControls>(); // defaults: writes complete instantly
    auto sender = makeFakeNode("daSender", c, ctl);
    if (!sender)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "daReceiver", receiver.localEndpoint(), receiveToken));
    ASSERT_TRUE(receiver.addPeer("daSender", sender->ch->localEndpoint()));

    // The one-chunk request reaches Sent and is then NACKed, so it waits for a DRAIN_ACK.
    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/9);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "daReceiver");
    auto const want = waitFor(receiver, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value());
    receiver.sendTo("daSender", b::encodeGrant(want->requestId, want->requestToken, {{0, 256, 0, 5}}));
    ASSERT_TRUE(waitFor(receiver, std::chrono::seconds(5), isData));
    receiver.sendTo("daSender", b::encodeNack(want->requestId, want->requestToken, 0, 5));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto const result = fut.get(); // holds the drain, which the sender tracks only while it is held
    EXPECT_EQ(result.reason, b::BounceFailReason::kPeerNack);
    ASSERT_NE(result.remoteDrain, nullptr) << "the request does not wait for a DRAIN_ACK";
    auto const& drain = result.remoteDrain->result;

    auto otherToken = want->requestToken; // differs from the request's token in every byte
    for (auto& byte : otherToken.bytes)
    {
        byte = static_cast<std::uint8_t>(~byte);
    }
    receiver.sendTo("daSender", b::encodeDrainAck(want->requestId, otherToken));
    EXPECT_EQ(drain.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout)
        << "a DRAIN_ACK with another request's token completed the drain";
    receiver.sendTo("daSender", b::encodeDrainAck(want->requestId, want->requestToken));
    ASSERT_EQ(drain.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(drain.get());

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A request that fails while its RDMA write is still in flight defers its cancel until the write ends
// (drainOrphanLocal). The deferred cancel still carries the receiver's receive token and the
// request's token.
TEST(BounceTransportFailure, DeferredCancelCarriesTheTokens)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto c = cfg(/*timeoutMs=*/10000);
    capRegions(c, c.maxInflightChunksPerRequest);
    b::ZmqControlChannel receiver("dcReceiver");
    b::ReceiveToken receiveToken{};
    receiveToken.bytes.fill(0x4D);
    auto ctl = std::make_shared<XferControls>();
    ctl->allowTerminal.store(false, std::memory_order_release); // posted writes stay in flight
    auto sender = makeFakeNode("dcSender", c, ctl);
    if (!sender)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "dcReceiver", receiver.localEndpoint(), receiveToken));
    ASSERT_TRUE(receiver.addPeer("dcSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/11);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "dcReceiver");
    auto const want = waitFor(receiver, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value());
    receiver.sendTo("dcSender", b::encodeGrant(want->requestId, want->requestToken, {{0, 256, 0, 6}}));
    ASSERT_TRUE(ctl->waitForPosts(1, std::chrono::seconds(5))) << "the write was never posted";
    ASSERT_EQ(ctl->postCount.load(), 1u);
    receiver.sendTo("dcSender", b::encodeNack(want->requestId, want->requestToken, 0, 6));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kPeerNack);

    EXPECT_FALSE(waitFor(receiver, std::chrono::milliseconds(500), isCancel))
        << "the cancel was sent while the write was in flight";
    ctl->allowTerminal.store(true, std::memory_order_release);
    auto const cancel = waitFor(receiver, std::chrono::seconds(5), isCancel);
    ASSERT_TRUE(cancel.has_value()) << "the deferred cancel was never sent";
    EXPECT_EQ(cancel->requestId, want->requestId);
    EXPECT_EQ(cancel->receiveToken, receiveToken);
    EXPECT_EQ(cancel->requestToken, want->requestToken);

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A cancel for a flow the receiver holds nothing for reclaims nothing and is answered at once with a
// DRAIN_ACK that carries the cancel's own token.
TEST(BounceTransportFailure, CancelOfAnUnknownFlowIsAnsweredWithItsToken)
{
    auto receiver = makeReceiver("ufReceiver", cfg(/*timeoutMs=*/5000));
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("ufSender", *receiver);
    sender.cancel(/*rid=*/7);
    EXPECT_TRUE(waitFor(sender.channel(), std::chrono::seconds(5), isReplyTo(b::BounceMsgType::kDRAIN_ACK, 7)));

    receiver->tx->shutdown();
}

// Once its own cancel has reclaimed a flow, a later cancel of the flow passes the token check whatever
// request token it carries. While a scatter of the flow still runs, the later cancel must not replace
// the DRAIN_ACK the flow's sender waits for: each cancel is answered with its own token once the
// scatter ends.
TEST(BounceTransportFailure, LaterCancelDoesNotReplaceTheFlowsDrainAck)
{
    AdmissionObservingAgent* observer = nullptr;
    auto receiver = makeObservedNode("lcReceiver", cfg(/*timeoutMs=*/30000), observer);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("lcSender", *receiver);

    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dst(kBytes);
    ASSERT_NE(dst.get(), nullptr);
    bounce_test::ScopedRegistration const registration(*receiver->agent, dst.get(), kBytes);
    constexpr std::uint64_t rid = 2;
    auto const credit = warmUpThenRequestGrant(sender, rid, dst.get(), kBytes);
    ASSERT_TRUE(credit);

    StreamGate gate;
    auto const blocked = blockScatterStreams(*receiver, gate);
    if (blocked == CUDA_ERROR_NOT_SUPPORTED)
    {
        GTEST_SKIP() << "the device cannot make a stream wait on host memory";
    }
    ASSERT_EQ(blocked, CUDA_SUCCESS);
    sender.data(rid, credit->regionHandle,
        {b::BounceScatterRun{0, reinterpret_cast<std::uintptr_t>(dst.get()), 0, 0, kBytes, 1}});
    // The warm-up scatter was the first to take the guard.
    ASSERT_TRUE(observer->waitForAdmissions(/*count=*/2, std::chrono::seconds(5))) << "the scatter was never admitted";

    sender.cancel(rid);
    auto otherToken = requestTokenFor(rid);
    otherToken.bytes.back() ^= 0xFF;
    sender.send(b::encodeCancel(rid, sender.receiveToken(), otherToken, sender.channel().localEndpoint()));
    auto const isDrainAckOfRid = [rid](b::BounceMsgHeader const& h)
    { return typeOf(h) == b::BounceMsgType::kDRAIN_ACK && h.requestId == rid; };
    EXPECT_FALSE(waitFor(sender.channel(), std::chrono::milliseconds(300), isDrainAckOfRid))
        << "a DRAIN_ACK was sent while the scatter could still write";

    gate.open();
    bool ownAnswered = false;
    bool otherAnswered = false;
    waitFor(sender.channel(), std::chrono::seconds(5),
        [&](b::BounceMsgHeader const& h)
        {
            if (isDrainAckOfRid(h))
            {
                ownAnswered |= h.requestToken == requestTokenFor(rid);
                otherAnswered |= h.requestToken == otherToken;
            }
            return ownAnswered && otherAnswered;
        });
    EXPECT_TRUE(ownAnswered) << "the later cancel replaced the DRAIN_ACK of the flow's own cancel";
    EXPECT_TRUE(otherAnswered) << "the later cancel was not answered";

    receiver->tx->shutdown();
}

// The piece cap is checked before the destinations. The run below has 2^32 - 1 one-byte pieces two
// bytes apart. The recorded VRAM, 1023 registrations 8 MiB apart, each ending one byte (at an odd
// offset no piece touches) before the next, stays 1023 separate regions and covers all but the run's
// last 4 Mi pieces. So a check of its destinations looks up nearly 2^32 pieces among 1023 regions
// before it finds an uncovered one, far longer than the 5 s bound below, while the capped run is
// NACKed at once. No destination is written: the recorded range is never allocated.
TEST(BounceTransportFailure, PieceCapIsCheckedBeforeDestinations)
{
    RecordedVramAgent* recorder = nullptr;
    auto receiver = makeRecordedNode("pcReceiver", cfg(/*timeoutMs=*/30000), recorder);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("pcSender", *receiver);
    auto const credit = sender.requestGrant(/*rid=*/1, 256, std::chrono::seconds(10));
    ASSERT_TRUE(credit);

    constexpr std::uintptr_t kDst = 1ULL << 44;
    constexpr std::size_t kRegistrationStride = 8ULL << 20;
    std::vector<kvc::MemoryDesc> recorded;
    for (std::size_t i = 0; i < 1023; ++i)
    {
        recorded.emplace_back(kDst + i * kRegistrationStride, kRegistrationStride - 1, bounce_test::kNodeDevice);
    }
    recorder->recorded().add(kvc::RegisterDescs{kvc::MemoryType::kVRAM, std::move(recorded)});
    b::BounceScatterRun const run{/*bounceOffset=*/0, kDst, /*dstStride=*/2, /*bounceStride=*/0, /*pieceSize=*/1,
        /*count=*/0xFFFFFFFFu};
    auto const sent = std::chrono::steady_clock::now();
    sender.data(/*rid=*/1, credit->regionHandle, {run});
    // Long enough for a worker that checks the destinations first to finish, so the bound below
    // reports it and shutdown does not hang; it stays within the 300 s per-case ctest TIMEOUT set in
    // CMakeLists.txt.
    constexpr auto kUncappedCheckBudget = std::chrono::seconds(240);
    ASSERT_TRUE(waitFor(sender.channel(), kUncappedCheckBudget, isReplyTo(b::BounceMsgType::kNACK, 1)));
    auto const nackMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - sent).count();
    EXPECT_LT(nackMs, 5000) << "the destinations were checked before the piece cap";

    receiver->tx->shutdown();
}

// A scatter checks its destinations against registrations on the receiver's own device: VRAM recorded
// on another device is not a destination.
TEST(BounceTransportFailure, ScatterChecksTheReceiversDevice)
{
    RecordedVramAgent* recorder = nullptr;
    auto receiver = makeRecordedNode("devReceiver", cfg(/*timeoutMs=*/5000), recorder);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender sender("devSender", *receiver);
    constexpr std::uint32_t kBytes = 256;
    bounce_test::DeviceBuffer const dst(kBytes);
    ASSERT_NE(dst.get(), nullptr);
    auto const dstAddr = reinterpret_cast<std::uintptr_t>(dst.get());

    recorder->recorded().add(bounce_test::vramRegion(dst.get(), kBytes, bounce_test::kNodeDevice + 1));
    EXPECT_EQ(sender.scatterOnce(/*rid=*/1, dstAddr, kBytes), b::BounceMsgType::kNACK);
    recorder->recorded().add(bounce_test::vramRegion(dst.get(), kBytes));
    EXPECT_EQ(sender.scatterOnce(/*rid=*/2, dstAddr, kBytes), b::BounceMsgType::kACK);

    receiver->tx->shutdown();
}

// A message that carries a peer's receive token goes only over the route that the peer's current
// handshake registration installed. An impostor holding the sender's receive token claims the peer's
// name with WANTs of its own, which bootstrap a reply route to it when the name has none: (a) before
// the peer is registered, (b) while it is registered, and (c) after forgetPeer, when a deferred cancel
// to the peer becomes due. Registration replaces the impostor's route, a WANT never replaces the
// registration's, and nothing carrying the peer's receive token reaches the impostor.
TEST(BounceTransportFailure, ImpostorRouteNeverCarriesTheReceiveToken)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto ctl = std::make_shared<XferControls>(); // defaults: writes complete instantly
    auto sender = makeFakeNode("irSender", cfg(/*timeoutMs=*/10000), ctl);
    if (!sender)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    // The real peer and the impostor are hand-driven channels with the same name.
    b::ZmqControlChannel peer("irPeer");
    b::ZmqControlChannel impostor("irPeer");
    b::ReceiveToken peerToken{};
    peerToken.bytes.fill(0x7E);
    auto const senderEndpoint = sender->ch->localEndpoint();
    auto const senderReceiveToken = bounce_test::receiveTokenOf(*sender);

    std::size_t leaked = 0;
    // Pump the impostor's channel for `budget`, counting what carries the peer's receive token; returns
    // whether a GRANT for `grantRid` arrived (which stops the pump).
    auto const pumpImpostor = [&](std::chrono::milliseconds budget, std::optional<std::uint64_t> grantRid)
    {
        return pumpChannel(impostor, budget,
            [&](b::BounceMsgHeader const& h, std::string const&)
            {
                leaked += h.receiveToken == peerToken ? 1 : 0;
                return grantRid && repliesTo(h, b::BounceMsgType::kGRANT, *grantRid);
            });
    };
    // The impostor sends a WANT under the peer's name; returns whether the sender routed its GRANT to
    // the impostor.
    auto const claimRoute = [&](std::uint64_t rid, std::chrono::milliseconds budget)
    {
        EXPECT_TRUE(impostor.addPeer("irSender", senderEndpoint));
        impostor.sendTo(
            "irSender", b::encodeWant(rid, senderReceiveToken, requestTokenFor(rid), {256}, impostor.localEndpoint()));
        bool const routed = pumpImpostor(budget, rid);
        impostor.removePeer("irSender");
        return routed;
    };
    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/12);

    // (a) The impostor claims the name first; the registration replaces its route.
    ASSERT_TRUE(claimRoute(100, std::chrono::seconds(5))) << "the impostor's WANT installed no route";
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "irPeer", peer.localEndpoint(), peerToken));
    // (b) A WANT while the peer is registered does not replace the peer's route.
    EXPECT_FALSE(claimRoute(101, std::chrono::milliseconds(500))) << "a WANT replaced the registered route";
    ASSERT_TRUE(peer.addPeer("irSender", senderEndpoint));
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "irPeer");
    auto const want = waitFor(peer, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value()) << "the WANT did not reach the registered peer";
    EXPECT_EQ(want->receiveToken, peerToken);
    peer.sendTo("irSender", b::encodeGrant(want->requestId, want->requestToken, {{0, 256, 0, 5}}));
    auto const data = waitFor(peer, std::chrono::seconds(5), isData);
    ASSERT_TRUE(data.has_value()) << "the DATA did not reach the registered peer";
    EXPECT_EQ(data->receiveToken, peerToken);
    peer.sendTo("irSender", b::encodeAck(want->requestId, want->requestToken, 0, 5));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(fut.get().state, kvc::TransferState::kSUCCESS);
    pumpImpostor(std::chrono::milliseconds(300), std::nullopt);
    EXPECT_EQ(leaked, 0u) << "(a)/(b): a message carrying the peer's receive token reached the impostor";

    // (c) A request fails with its write in flight, so its cancel is deferred; the peer is forgotten and
    // the impostor claims the name before the cancel becomes due.
    ctl->allowTerminal.store(false, std::memory_order_release);
    auto const postsBefore = ctl->postCount.load();
    auto failing = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "irPeer");
    auto const failingWant = waitFor(peer, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(failingWant.has_value());
    peer.sendTo("irSender", b::encodeGrant(failingWant->requestId, failingWant->requestToken, {{0, 256, 0, 6}}));
    ASSERT_TRUE(ctl->waitForPosts(postsBefore + 1, std::chrono::seconds(5))) << "the write was never posted";
    peer.sendTo("irSender", b::encodeNack(failingWant->requestId, failingWant->requestToken, 0, 6));
    ASSERT_EQ(failing.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(failing.get().reason, b::BounceFailReason::kPeerNack);
    peer.removePeer("irSender");
    sender->tx->forgetPeer("irPeer");
    ASSERT_TRUE(claimRoute(102, std::chrono::seconds(5))) << "the impostor's WANT installed no route";
    ctl->allowTerminal.store(true, std::memory_order_release); // the deferred cancel becomes due
    pumpImpostor(std::chrono::seconds(1), std::nullopt);
    EXPECT_EQ(leaked, 0u) << "(c): a message carrying the forgotten peer's receive token reached the impostor";

    sender->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A peer re-registered under another receive token gets nothing that carries the old one. The peer
// is first registered at one endpoint with one token; its request is granted and its write held in
// flight; the peer is then re-registered at a second endpoint with a second token. When the write
// ends, the DATA, which carries the old token, is refused, so the request fails at once with
// kPeerDropped and no chunk awaits a DRAIN_ACK; its cancel, which carries the old token too, is
// refused as well.
TEST(BounceTransportFailure, ReRegistrationRefusesTheOldReceiveToken)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto ctl = std::make_shared<XferControls>();
    ctl->allowTerminal.store(false, std::memory_order_release); // posted writes stay in flight
    auto sender = makeFakeNode("rrSender", cfg(/*timeoutMs=*/60000), ctl);
    if (!sender)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    // Two hand-driven channels with the peer's name: its endpoint before and after re-registration.
    b::ZmqControlChannel before("rrPeer");
    b::ZmqControlChannel after("rrPeer");
    b::ReceiveToken oldToken{};
    oldToken.bytes.fill(0x11);
    b::ReceiveToken newToken{};
    newToken.bytes.fill(0x22);
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "rrPeer", before.localEndpoint(), oldToken));
    ASSERT_TRUE(before.addPeer("rrSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/13);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "rrPeer");
    auto const want = waitFor(before, std::chrono::seconds(10), isWant);
    ASSERT_TRUE(want.has_value());
    before.sendTo("rrSender", b::encodeGrant(want->requestId, want->requestToken, {{0, 256, 0, 5}}));
    ASSERT_TRUE(ctl->waitForPosts(1, std::chrono::seconds(10))) << "the write was never posted";
    ASSERT_EQ(ctl->postCount.load(), 1u);

    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "rrPeer", after.localEndpoint(), newToken));
    ctl->allowTerminal.store(true, std::memory_order_release); // the write ends; its DATA becomes due
    // The bound only guards against a hang: the refusal fails the request on the reactor's next pass.
    // Whatever reached the new endpoint before then stays queued for the drain below.
    bool const failed = fut.wait_for(std::chrono::seconds(30)) == std::future_status::ready;
    std::size_t carryingOldToken = 0;
    pumpChannel(after, std::chrono::seconds(1),
        [&](b::BounceMsgHeader const& h, std::string const&)
        {
            carryingOldToken += h.receiveToken == oldToken ? 1 : 0;
            return false;
        });
    EXPECT_EQ(carryingOldToken, 0u) << "a message carrying the old receive token reached the new endpoint";
    ASSERT_TRUE(failed) << "the request did not fail";
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kPeerDropped);
    EXPECT_TRUE(fut.get().remoteDrained) << "a chunk whose DATA was refused awaits a DRAIN_ACK";
    EXPECT_FALSE(pumpChannel(
        before, std::chrono::seconds(1), [](b::BounceMsgHeader const&, std::string const&) { return true; }))
        << "a message reached the old endpoint after the re-registration";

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
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "mispairPeer", peer.localEndpoint(), b::ReceiveToken{}));
    ASSERT_TRUE(peer.addPeer("mispairSender", sender->ch->localEndpoint()));

    // One 256-byte chunk (packedBytes = 256).
    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/6);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "mispairPeer");
    auto const want = waitFor(peer, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value());

    // Undersized credit (128 < 256) -> mispair -> abandon; then a well-formed one that pre-fix
    // would attach and post. FIFO ordering to the single reactor consumer guarantees the mispair
    // is processed first.
    peer.sendTo("mispairSender",
        b::encodeGrant(
            want->requestId, want->requestToken, {{/*addr=*/0, /*len=*/128, /*devId=*/0, /*regionHandle=*/7}}));
    peer.sendTo("mispairSender",
        b::encodeGrant(
            want->requestId, want->requestToken, {{/*addr=*/0, /*len=*/256, /*devId=*/0, /*regionHandle=*/8}}));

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
    b::ZmqControlChannel nobody("nobody"); // never recv()s: the WANT is never granted
    ASSERT_TRUE(bounce_test::registerRawPeer(*t, "nobody", nobody.localEndpoint(), b::ReceiveToken{}));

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
    ASSERT_TRUE(bounce_test::registerRawPeer(*sender, "shutdownReleasePeer", peer.localEndpoint(), b::ReceiveToken{}));
    ASSERT_TRUE(peer.addPeer("shutdownReleaseSender", sender->ch->localEndpoint()));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/1, /*descBytes=*/256, /*seed=*/5);
    auto fut = sender->tx->submit(bufs.srcDescs, bufs.dstDescs, "shutdownReleasePeer");
    auto const want = waitFor(peer, std::chrono::seconds(5), isWant);
    ASSERT_TRUE(want.has_value());
    b::BounceCreditEntry credit{/*addr=*/0, /*len=*/256, /*devId=*/0, /*regionHandle=*/91};
    peer.sendTo("shutdownReleaseSender", b::encodeGrant(want->requestId, want->requestToken, {credit}));

    ASSERT_TRUE(ctl->waitForPosts(1, std::chrono::seconds(5))) << "the write was never posted";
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
    b::ZmqControlChannel gone("gonePeer"); // never recv()s: the WANT is never granted
    ASSERT_TRUE(bounce_test::registerRawPeer(*t, "gonePeer", gone.localEndpoint(), b::ReceiveToken{}));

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
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));

    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/1);
    bounce_test::registerDst(*B->agent, bufs);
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

    // forgetPeer is a one-shot event whose reclaim was drained by the time fut resolved, so these new flows
    // are not reclaimed. It also unregistered fpB (route and receive token) before returning, so register its
    // handshake again; NIXL metadata persists, so no loadRemoteAgent is needed.
    ASSERT_TRUE(A->tx->registerPeerHandshake("fpB", B->tx->localHandshakeBlob()));
    for (int k = 0; k < 5; ++k)
    {
        auto rb
            = bounce_test::makeXferBufs(/*nDescs=*/20, /*descBytes=*/600, /*seed=*/static_cast<std::uint32_t>(50 + k));
        bounce_test::registerDst(*B->agent, rb);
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
    auto c = cfg(/*timeoutMs=*/30000);
    c.scatterWorkerCount = 1;                     // exactly one job can be dequeued; the other must stay in mJobs
    c.quarantineMs = 30000;                       // the old-order symptom: the mis-granted region is parked this long
    capRegions(c, c.maxInflightChunksPerRequest); // arena holds exactly TWO regions
    auto receiver = makeReceiver("fgReceiver", c);
    if (!receiver)
    {
        GTEST_SKIP() << kNoNode;
    }
    HandDrivenSender gone("fgGone", *receiver);
    HandDrivenSender other("fgOther", *receiver);
    // A zero-size WANT is NACKed inline by dispatch(); on the same DEALER it proves every earlier
    // message was processed, and the tick that dispatched it runs drainForgets() before recv()ing again.
    auto syncReactor = [&](std::uint64_t rid)
    {
        gone.want(rid, {0});
        return waitFor(gone.channel(), std::chrono::seconds(5), isReplyTo(b::BounceMsgType::kNACK, rid)).has_value();
    };

    std::vector<b::ExecCtx*> heldExecContexts;
    while (auto* ctx = receiver->exec->tryAcquire())
    {
        heldExecContexts.push_back(ctx);
    }
    ASSERT_EQ(heldExecContexts.size(), receiver->exec->size());

    auto const chunk = static_cast<std::uint32_t>(c.maxChunkSizeBytes);
    gone.want(/*rid=*/1, {chunk, chunk});
    std::vector<b::BounceCreditEntry> credits;
    while (credits.size() < 2)
    {
        std::vector<b::BounceCreditEntry> more;
        ASSERT_TRUE(waitGrant(gone.channel(), 1, std::chrono::seconds(5), more));
        credits.insert(credits.end(), more.begin(), more.end());
    }
    ASSERT_EQ(credits.size(), 2u);

    bounce_test::DeviceBuffer const dst(256);
    ASSERT_NE(dst.get(), nullptr);
    b::BounceScatterRun const run{0, reinterpret_cast<std::uintptr_t>(dst.get()), 0, 0, 256, 1};
    for (std::uint32_t i = 0; i < 2; ++i)
    {
        gone.data(/*rid=*/1, credits[i].regionHandle, {run}, /*chunkIdx=*/i, /*numChunks=*/2);
    }
    gone.cancel(/*rid=*/1);               // orphans both regions
    gone.want(/*rid=*/2, {chunk, chunk}); // pending: arena full
    ASSERT_TRUE(syncReactor(/*rid=*/3)) << "cancel / pending WANT not processed";

    receiver->tx->forgetPeer("fgGone");
    ASSERT_TRUE(syncReactor(/*rid=*/4)) << "forget not applied"; // also re-adds fgGone's DEALER: a mis-grant is visible

    other.want(/*rid=*/10, {chunk});
    std::vector<b::BounceCreditEntry> otherCredits;
    EXPECT_TRUE(waitGrant(other.channel(), 10, std::chrono::seconds(2), otherCredits))
        << "orphaned region not returned to the arena by forgetPeer (granted back to the forgotten peer?)";
    std::vector<b::BounceCreditEntry> stray;
    EXPECT_FALSE(waitGrant(gone.channel(), 2, std::chrono::milliseconds(200), stray))
        << "forgotten peer was granted a region";

    for (auto* ctx : heldExecContexts)
    {
        receiver->exec->release(ctx);
    }
    receiver->tx->shutdown();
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
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));
    ASSERT_TRUE(bounce_test::wirePair(*A, *C));

    // 48 descs * 512B = 24KiB -> ~6 chunks of 4KiB each, so each transfer needs many credits.
    auto toB = bounce_test::makeXferBufs(48, 512, /*seed=*/2);
    auto toC = bounce_test::makeXferBufs(48, 512, /*seed=*/3);
    bounce_test::registerDst(*B->agent, toB);
    bounce_test::registerDst(*C->agent, toC);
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
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));

    constexpr int kThreads = 8;
    std::vector<bounce_test::XferBufs> bufs(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        bufs[i] = bounce_test::makeXferBufs(6, 300, /*seed=*/static_cast<std::uint32_t>(10 + i));
        bounce_test::registerDst(*B->agent, bufs[i]);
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
