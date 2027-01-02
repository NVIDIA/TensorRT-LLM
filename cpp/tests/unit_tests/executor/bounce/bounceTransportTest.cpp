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

// End-to-end transport tests over REAL NIXL RDMA (two in-process agents, real UCX backend): drive
// the full bounce pipeline (gather -> RDMA write -> scatter + credit recycling) and verify every
// byte arrives. Sizing is chosen so the chunk count exceeds the per-request in-flight limit,
// forcing credit recycling. Skips if no CUDA device or the NIXL backend cannot initialize.

#include "bounceTestNixlNode.h"

#include "tensorrt_llm/runtime/cudaStream.h"

#include <gtest/gtest.h>

#include <cuda.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kvc = tensorrt_llm::executor::kv_cache;
namespace b = tensorrt_llm::executor::kv_cache::bounce;

namespace
{
// One end-to-end transfer of `nDescs` x `descBytes` through the bounce pipeline between two real
// NIXL nodes: a sender built from `senderCfg` and a receiver built from `receiverCfg` (asymmetric
// configs let a test pin clamping/backpressure to one side). `tag` gives the two agents unique names.
void runTransfer(std::string const& tag, std::uint32_t nDescs, std::uint32_t descBytes,
    b::BounceConfig const& senderCfg, b::BounceConfig const& receiverCfg, std::uint32_t seed)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::size_t const maxDescs
        = std::max<std::size_t>(1024ULL, std::max(senderCfg.maxChunkSizeBytes, receiverCfg.maxChunkSizeBytes) / 256ULL);

    auto A = bounce_test::makeNode(tag + "A", senderCfg, maxDescs);
    auto B = bounce_test::makeNode(tag + "B", receiverCfg, maxDescs);
    if (!A || !B)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));

    auto bufs = bounce_test::makeXferBufs(nDescs, descBytes, seed);
    bounce_test::registerDst(*B->agent, bufs);
    auto fut = A->tx->submit(bufs.srcDescs, bufs.dstDescs, B->name);
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready) << "transfer hung";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kSUCCESS);
    EXPECT_TRUE(bounce_test::verifyXferBufs(bufs)) << "byte mismatch";

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// Thin wrapper: the same config on both ends, with maxChunkSizeBytes/maxInflightChunksPerRequest
// chosen so the chunk count exceeds the in-flight limit (forcing credit recycling).
void runTransfer(std::string const& tag, std::uint32_t nDescs, std::uint32_t descBytes, std::size_t maxChunkSizeBytes,
    std::uint32_t maxInflightChunksPerRequest)
{
    b::BounceConfig cfg;
    cfg.maxChunkSizeBytes = maxChunkSizeBytes;
    cfg.maxInflightChunksPerRequest = maxInflightChunksPerRequest;
    cfg.scatterWorkerCount = 2;
    cfg.arenaAllocationGranularityBytes = 256; // matches the 256-aligned desc layout
    // Arena large enough for the configured in-flight chunk count in both roles, with headroom for
    // buddy rounding. A power-of-two size lets BuddyAllocator use the whole allocation.
    std::size_t arenaSizeBytes = 1ULL << 20;
    while (arenaSizeBytes < static_cast<std::size_t>(maxInflightChunksPerRequest) * maxChunkSizeBytes * 4ULL)
    {
        arenaSizeBytes <<= 1;
    }
    cfg.arenaSizeBytes = arenaSizeBytes;
    runTransfer(tag, nDescs, descBytes, cfg, cfg, /*seed=*/1);
}
} // namespace

TEST(BounceTransport, SmallTransferFitsInflightLimit)
{
    // Four descriptors fit within the configured in-flight chunk limit.
    runTransfer("btSmall", /*nDescs=*/4, /*descBytes=*/512, /*maxChunkSizeBytes=*/8192, /*maxInflightChunks=*/4);
}

TEST(BounceTransport, LargeTransferRecyclesCredits)
{
    // Forty descriptors produce more chunks than the limit of two, forcing credit recycling.
    runTransfer("btLarge", /*nDescs=*/40, /*descBytes=*/700, /*maxChunkSizeBytes=*/4096, /*maxInflightChunks=*/2);
}

TEST(BounceTransport, ManySmallDescs)
{
    // Closer to the real KV pattern: many tiny descs.
    runTransfer("btMany", /*nDescs=*/500, /*descBytes=*/256, /*maxChunkSizeBytes=*/16384, /*maxInflightChunks=*/4);
}

TEST(BounceTransport, ConcurrentRequestsToSameReceiver)
{
    // Two independent transfers (distinct rids) over ONE transport pair, both submitted before
    // either future is waited on, so the flows are truly concurrent on the same A->B connection.
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.maxChunkSizeBytes = 8192;
    cfg.maxInflightChunksPerRequest = 3;
    cfg.scatterWorkerCount = 2;
    cfg.arenaAllocationGranularityBytes = 256;
    cfg.arenaSizeBytes = 1ULL << 20;
    std::size_t const maxDescs = std::max<std::size_t>(1024ULL, cfg.maxChunkSizeBytes / 256ULL);

    auto A = bounce_test::makeNode("btConcA", cfg, maxDescs);
    auto B = bounce_test::makeNode("btConcB", cfg, maxDescs);
    if (!A || !B)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));

    // Seed-distinct payloads so any cross-talk between the two in-flight flows fails verification.
    auto bufs1 = bounce_test::makeXferBufs(/*nDescs=*/8, /*descBytes=*/1024, /*seed=*/1);
    auto bufs2 = bounce_test::makeXferBufs(/*nDescs=*/8, /*descBytes=*/1024, /*seed=*/2);
    bounce_test::registerDst(*B->agent, bufs1);
    bounce_test::registerDst(*B->agent, bufs2);
    auto fut1 = A->tx->submit(bufs1.srcDescs, bufs1.dstDescs, B->name);
    auto fut2 = A->tx->submit(bufs2.srcDescs, bufs2.dstDescs, B->name);
    ASSERT_EQ(fut1.wait_for(std::chrono::seconds(30)), std::future_status::ready) << "first transfer hung";
    ASSERT_EQ(fut2.wait_for(std::chrono::seconds(30)), std::future_status::ready) << "second transfer hung";
    EXPECT_EQ(fut1.get().state, kvc::TransferState::kSUCCESS);
    EXPECT_EQ(fut2.get().state, kvc::TransferState::kSUCCESS);
    EXPECT_TRUE(bounce_test::verifyXferBufs(bufs1)) << "byte mismatch (first flow)";
    EXPECT_TRUE(bounce_test::verifyXferBufs(bufs2)) << "byte mismatch (second flow)";

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(bufs1);
    bounce_test::freeXferBufs(bufs2);
}

TEST(BounceTransport, ReplacementHandshakeClearsStaleCompatibility)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 1ULL << 20;
    cfg.maxChunkSizeBytes = 4096;
    cfg.arenaAllocationGranularityBytes = 256;
    auto node = bounce_test::makeNode("btHandshake", cfg, /*maxDescs=*/1024);
    if (!node)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }

    auto compatible = node->tx->localHandshakeBlob();
    ASSERT_TRUE(node->tx->registerPeerHandshake("peer", compatible));
    EXPECT_TRUE(node->tx->hasPeerHandshake("peer"));

    b::BounceHandshake incompatible;
    ASSERT_TRUE(b::decodeHandshake(compatible, incompatible));
    incompatible.maxChunkSizeBytes += 1;
    EXPECT_FALSE(node->tx->registerPeerHandshake("peer", b::encodeHandshake(incompatible)));
    EXPECT_FALSE(node->tx->hasPeerHandshake("peer"));

    // request_timeout_ms is handshake-enforced too (receiver lease/quarantine derive from it).
    b::BounceHandshake timeoutMismatch;
    ASSERT_TRUE(b::decodeHandshake(compatible, timeoutMismatch));
    EXPECT_EQ(timeoutMismatch.requestTimeoutMs, cfg.requestTimeoutMs);
    timeoutMismatch.requestTimeoutMs += 1;
    ASSERT_TRUE(node->tx->registerPeerHandshake("peer", compatible));
    EXPECT_FALSE(node->tx->registerPeerHandshake("peer", b::encodeHandshake(timeoutMismatch)));
    EXPECT_FALSE(node->tx->hasPeerHandshake("peer"));

    ASSERT_TRUE(node->tx->registerPeerHandshake("peer", compatible));
    EXPECT_FALSE(node->tx->registerPeerHandshake("peer", {}));
    EXPECT_FALSE(node->tx->hasPeerHandshake("peer"));

    // Peer input must never throw out of the metadata-exchange path: a decodable handshake with an
    // empty or un-connectable endpoint just disables bounce for that peer.
    b::BounceHandshake invalidEndpoint;
    ASSERT_TRUE(b::decodeHandshake(compatible, invalidEndpoint));
    invalidEndpoint.endpoint.clear();
    bool registered = true;
    EXPECT_NO_THROW(registered = node->tx->registerPeerHandshake("peer", b::encodeHandshake(invalidEndpoint)));
    EXPECT_FALSE(registered);
    EXPECT_FALSE(node->tx->hasPeerHandshake("peer"));

    invalidEndpoint.endpoint = "not-a-zmq-endpoint";
    registered = true;
    EXPECT_NO_THROW(registered = node->tx->registerPeerHandshake("peer", b::encodeHandshake(invalidEndpoint)));
    EXPECT_FALSE(registered);
    EXPECT_FALSE(node->tx->hasPeerHandshake("peer"));
    node->tx->shutdown();
}

// A submit to a peer that was never registered, or was forgotten, resolves kPeerDropped at once: no
// WANT is sent, so nothing waits for requestTimeoutMs.
TEST(BounceTransport, SubmitToAnUnregisteredPeerFailsAtOnce)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 1ULL << 20;
    cfg.maxChunkSizeBytes = 4096;
    cfg.arenaAllocationGranularityBytes = 256;
    cfg.requestTimeoutMs = 30000;
    auto A = bounce_test::makeNode("btUnregA", cfg, /*maxDescs=*/1024);
    auto B = bounce_test::makeNode("btUnregB", cfg, /*maxDescs=*/1024);
    if (!A || !B)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/4, /*descBytes=*/256, /*seed=*/3);
    auto expectDroppedAtOnce = [&](std::string const& peer)
    {
        auto fut = A->tx->submit(bufs.srcDescs, bufs.dstDescs, peer);
        ASSERT_EQ(fut.wait_for(std::chrono::milliseconds(0)), std::future_status::ready) << peer;
        EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE) << peer;
        EXPECT_EQ(fut.get().reason, b::BounceFailReason::kPeerDropped) << peer;
    };
    expectDroppedAtOnce("btNeverRegistered");

    ASSERT_TRUE(bounce_test::wirePair(*A, *B));
    A->tx->forgetPeer(B->name);
    expectDroppedAtOnce(B->name);

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// A real sender writing to a destination the receiver did not register gets a NACK and fails with
// kPeerNack long before its request timeout.
TEST(BounceTransport, UnregisteredDestinationFailsWithPeerNack)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 1ULL << 20;
    cfg.maxChunkSizeBytes = 4096;
    cfg.arenaAllocationGranularityBytes = 256;
    cfg.requestTimeoutMs = 30000;
    auto A = bounce_test::makeNode("btNackA", cfg, /*maxDescs=*/1024);
    auto B = bounce_test::makeNode("btNackB", cfg, /*maxDescs=*/1024);
    if (!A || !B)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));
    auto bufs = bounce_test::makeXferBufs(/*nDescs=*/8, /*descBytes=*/256, /*seed=*/4);
    auto fut = A->tx->submit(bufs.srcDescs, bufs.dstDescs, B->name);
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready) << "no NACK";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(fut.get().reason, b::BounceFailReason::kPeerNack);
    EXPECT_TRUE(bounce_test::dstUntouched(bufs)) << "a NACKed scatter wrote part of its destination";

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(bufs);
}

// Regression: maxChunkSizeBytes is clamped to half the buddy allocator's usable capacity whenever
// at least two buddy blocks fit, which may be smaller than arenaSizeBytes. A 96 KiB arena with
// 256-byte granularity has 64 KiB usable capacity, so the effective chunk cap becomes 32 KiB.
TEST(BounceTransport, MaxChunkSizeBytesClampedToUsableArena)
{
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 96 * 1024;    // buddy usable rounds DOWN to 64KiB (256<<8)
    cfg.maxChunkSizeBytes = 96 * 1024; // exceeds the 32KiB half-arena cap -> clamped to 32KiB
    cfg.arenaAllocationGranularityBytes = 256;
    cfg.maxInflightChunksPerRequest = 2;
    cfg.scatterWorkerCount = 2;
    // 4 x 20KiB = 80KiB total > 64KiB usable. Unclamped, the planner packs all 80KiB into ONE chunk
    // (<= 96KiB cap) that can never be allocated (rounds to 128KiB > 64KiB usable) -> hang. Clamped to
    // 32KiB, it splits into chunks that each leave local-reserve headroom and recycle through.
    runTransfer("btClamp", /*nDescs=*/4, /*descBytes=*/20480, cfg, cfg, /*seed=*/9);
}

// Sender-side arena backpressure: the receiver's arena and in-flight limit are generous
// credit up front) but the SENDER's arena only fits a few concurrent gather regions, so most
// credits get parked in pendingCredits and drain via drainPendingPosts as ACKs free regions. The
// transfer must still complete byte-exact (parked != dropped). This is also the path the
// `arenaStarved` NVTX span instruments.
TEST(BounceTransport, SenderArenaBackpressureParksCredits)
{
    b::BounceConfig small; // sender: 64KiB usable -> at most 4 in-flight 16KiB gather regions
    small.maxChunkSizeBytes = 16 * 1024;
    small.arenaAllocationGranularityBytes = 256;
    small.maxInflightChunksPerRequest = 8;
    small.scatterWorkerCount = 2;
    small.arenaSizeBytes = 64 * 1024;
    b::BounceConfig big = small; // receiver: room to grant all eight allowed credits at once
    big.arenaSizeBytes = 1ULL << 20;
    // 32 x 4KiB = 128KiB in ~8 chunks of 16KiB: double the sender's usable arena, so at least half
    // the granted credits must park and retry.
    runTransfer("btPark", /*nDescs=*/32, /*descBytes=*/4096, small, big, /*seed=*/11);
}

namespace
{
// Two nodes (A sends, B receives) sized like the many-small-descriptor KV pattern, plus a
// non-blocking stream standing in for the receiver's forward stream.
struct OrderFixture
{
    std::unique_ptr<bounce_test::Node> A;
    std::unique_ptr<bounce_test::Node> B;
    cudaStream_t stream{nullptr};

    ~OrderFixture()
    {
        if (A)
        {
            A->tx->shutdown();
        }
        if (B)
        {
            B->tx->shutdown();
        }
        if (stream != nullptr)
        {
            cudaStreamDestroy(stream);
        }
    }
};

constexpr std::uint32_t kOrderDescs = 1200; // above the default min_descriptor_count admission gate
constexpr std::uint32_t kOrderDescBytes = 256;

b::BounceConfig orderTestConfig()
{
    b::BounceConfig cfg;
    cfg.maxChunkSizeBytes = 64 << 10;
    cfg.maxInflightChunksPerRequest = 4;
    cfg.scatterWorkerCount = 2;
    cfg.arenaAllocationGranularityBytes = 256;
    cfg.arenaSizeBytes = 4ULL << 20;
    cfg.scatterOnOrderStream = true;
    return cfg;
}

// Builds the fixture's nodes; false when CUDA or NIXL is unavailable.
bool makeOrderNodes(OrderFixture& f, std::string const& tag)
{
    if (!bounce_test::hasCuda())
    {
        return false;
    }
    auto const cfg = orderTestConfig();
    std::size_t const maxDescs = std::max<std::size_t>(1024ULL, cfg.maxChunkSizeBytes / 256ULL);
    f.A = bounce_test::makeNode(tag + "A", cfg, maxDescs);
    f.B = bounce_test::makeNode(tag + "B", cfg, maxDescs);
    return f.A && f.B;
}

// Runs one transfer between the wired nodes, so lazy transport setup (connections, registration caches)
// is done, then creates the order stream; false on any failure.
bool warmUpOrderFixture(OrderFixture& f)
{
    auto warm = bounce_test::makeXferBufs(64, kOrderDescBytes, /*seed=*/3);
    bounce_test::registerDst(*f.B->agent, warm);
    auto warmFut = f.A->tx->submit(warm.srcDescs, warm.dstDescs, f.B->name);
    bool const warmOk = warmFut.wait_for(std::chrono::seconds(30)) == std::future_status::ready
        && warmFut.get().state == kvc::TransferState::kSUCCESS;
    if (!warmOk)
    {
        // Drain the warm-up transfer still in flight before its buffers are freed.
        f.A->tx->shutdown();
        f.B->tx->shutdown();
    }
    bounce_test::freeXferBufs(warm);
    return warmOk && cudaStreamCreateWithFlags(&f.stream, cudaStreamNonBlocking) == cudaSuccess;
}

// Submits one transfer of kOrderDescs descriptors and checks it completes byte-exact.
void transferExact(OrderFixture& f, std::uint32_t seed)
{
    auto bufs = bounce_test::makeXferBufs(kOrderDescs, kOrderDescBytes, seed);
    bounce_test::registerDst(*f.B->agent, bufs);
    auto fut = f.A->tx->submit(bufs.srcDescs, bufs.dstDescs, f.B->name);
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready) << "transfer hung";
    EXPECT_EQ(fut.get().state, kvc::TransferState::kSUCCESS);
    EXPECT_TRUE(bounce_test::verifyXferBufs(bufs)) << "byte mismatch";
    bounce_test::freeXferBufs(bufs);
}

// Submits one transfer while the order stream is being captured and checks that the captured graph
// holds only the test's own node and the data is exact.
void transferExactWhileCapturing(OrderFixture& f, std::uint32_t seed)
{
    auto bufs = bounce_test::makeXferBufs(kOrderDescs, kOrderDescBytes, seed);
    bounce_test::registerDst(*f.B->agent, bufs);
    void* scratch = nullptr;
    ASSERT_EQ(cudaMalloc(&scratch, 256), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(scratch, 0, 256, f.stream), cudaSuccess); // the test's one captured node
    auto fut = f.A->tx->submit(bufs.srcDescs, bufs.dstDescs, f.B->name);
    auto const status = fut.wait_for(std::chrono::seconds(30));
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(f.stream, &graph), cudaSuccess);
    ASSERT_EQ(status, std::future_status::ready) << "transfer hung";
    std::size_t numNodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &numNodes), cudaSuccess);
    EXPECT_EQ(numNodes, 1u) << "a scatter was captured into the graph";
    cudaGraphDestroy(graph);
    EXPECT_EQ(fut.get().state, kvc::TransferState::kSUCCESS);
    EXPECT_TRUE(bounce_test::verifyXferBufs(bufs)) << "byte mismatch";
    cudaFree(scratch);
    bounce_test::freeXferBufs(bufs);
}

} // namespace

// With an order stream registered, the receive scatter is enqueued on it (behind the receiver's forward) and the
// transfer completes byte-exact. While that stream is being captured, scatters fall back to the private copy streams:
// nothing is captured into the graph, and the transfer neither hangs nor corrupts the destination.
TEST(BounceTransport, ScatterOnRegisteredOrderStream)
{
    OrderFixture f;
    if (!makeOrderNodes(f, "btOrd"))
    {
        GTEST_SKIP() << "CUDA or NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::wirePair(*f.A, *f.B));
    ASSERT_TRUE(warmUpOrderFixture(f)) << "the warm-up transfer or the order stream creation failed";
    ASSERT_TRUE(f.B->tx->setScatterOrderStream(f.stream));
    transferExact(f, /*seed=*/11);
    auto const ordered = f.B->tx->orderedScatterCount();
    EXPECT_GT(ordered, 0u);
    transferExactWhileCapturing(f, /*seed=*/14);
    EXPECT_EQ(f.B->tx->orderedScatterCount(), ordered);
    ASSERT_TRUE(f.B->tx->setScatterOrderStream(nullptr));
    transferExact(f, /*seed=*/17);
    EXPECT_EQ(f.B->tx->orderedScatterCount(), ordered);
}

namespace
{
// A device-side wait keeps legacy work pending without occupying an SM. Release before joining
// transport workers or freeing CUDA allocations, including when an ASSERT returns from the test.
class LegacyDefaultGate
{
public:
    LegacyDefaultGate() = default;
    LegacyDefaultGate(LegacyDefaultGate const&) = delete;
    LegacyDefaultGate& operator=(LegacyDefaultGate const&) = delete;

    void hold()
    {
        ASSERT_EQ(cudaHostAlloc(&mFlag, sizeof(*mFlag), cudaHostAllocMapped), cudaSuccess);
        *mFlag = 0;
        void* deviceFlag = nullptr;
        ASSERT_EQ(cudaHostGetDevicePointer(&deviceFlag, mFlag, 0), cudaSuccess);
        ASSERT_EQ(cudaEventCreateWithFlags(&mDone, cudaEventDisableTiming), cudaSuccess);
        // Materialize the event before the gate so first-record setup cannot synchronize the hold.
        ASSERT_EQ(cudaEventRecord(mDone, cudaStreamLegacy), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(mDone), cudaSuccess);
        mWatchdog = std::thread(
            [this]
            {
                std::unique_lock<std::mutex> lock(mMutex);
                if (!mReleased.wait_for(lock, std::chrono::seconds(120), [this] { return mRelease; }))
                {
                    mWatchdogFired.store(true);
                    *static_cast<std::uint32_t volatile*>(mFlag) = 1;
                }
            });
        ASSERT_EQ(cuStreamWaitValue32(
                      CU_STREAM_LEGACY, reinterpret_cast<CUdeviceptr>(deviceFlag), 1, CU_STREAM_WAIT_VALUE_GEQ),
            CUDA_SUCCESS);
        mHeld = true;
        ASSERT_EQ(cudaEventRecord(mDone, cudaStreamLegacy), cudaSuccess);
        expectPending();
    }

    void expectPending() const
    {
        EXPECT_FALSE(mWatchdogFired.load()) << "cleanup watchdog released unrelated legacy work";
        EXPECT_EQ(cudaEventQuery(mDone), cudaErrorNotReady) << "unrelated legacy work completed";
    }

    ~LegacyDefaultGate()
    {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mFlag)
            {
                *static_cast<std::uint32_t volatile*>(mFlag) = 1;
            }
            mRelease = true;
        }
        mReleased.notify_one();
        if (mWatchdog.joinable())
        {
            mWatchdog.join();
        }
        // The mapped flag must stay alive until the device wait has retired.
        if (mHeld)
        {
            EXPECT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);
        }
        if (mDone)
        {
            EXPECT_EQ(cudaEventDestroy(mDone), cudaSuccess);
        }
        if (mFlag)
        {
            EXPECT_EQ(cudaFreeHost(mFlag), cudaSuccess);
        }
        EXPECT_FALSE(mWatchdogFired.load()) << "cleanup watchdog released unrelated legacy work";
    }

private:
    std::uint32_t* mFlag{nullptr};
    cudaEvent_t mDone{};
    bool mHeld{false};
    bool mRelease{false};
    std::atomic<bool> mWatchdogFired{false};
    std::mutex mMutex;
    std::condition_variable mReleased;
    std::thread mWatchdog;
};

class BounceStreamDependencies : public ::testing::TestWithParam<std::uint32_t>
{
};
} // namespace

TEST_P(BounceStreamDependencies, RoundTripSettlesWhileUnrelatedLegacyWorkIsPending)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 1ULL << 20;
    cfg.maxChunkSizeBytes = 4096;
    cfg.arenaAllocationGranularityBytes = 256;
    cfg.maxInflightChunksPerRequest = 2;
    cfg.scatterWorkerCount = 1;
    auto const freeBuffers = [](bounce_test::XferBufs* buffers)
    {
        bounce_test::freeXferBufs(*buffers);
        delete buffers;
    };
    using Buffers = std::unique_ptr<bounce_test::XferBufs, decltype(freeBuffers)>;
    // Separate buffers and payloads ensure the warmup cannot satisfy the gated transfer's check.
    Buffers warmup(new bounce_test::XferBufs(bounce_test::makeXferBufs(4, GetParam(), 1)), freeBuffers);
    Buffers payload(new bounce_test::XferBufs(bounce_test::makeXferBufs(4, GetParam(), 2)), freeBuffers);
    std::unique_ptr<void, decltype(&cudaFreeHost)> readback(nullptr, cudaFreeHost);
    void* pinned = nullptr;
    ASSERT_EQ(cudaHostAlloc(&pinned, payload->total, cudaHostAllocDefault), cudaSuccess);
    readback.reset(pinned);
    tensorrt_llm::runtime::CudaStream reader(cudaStreamNonBlocking);

    // Destroy the transports before their buffers on every return, including timeout failures.
    auto sender = bounce_test::makeNode("btStreamSender", cfg, 1024);
    auto receiver = bounce_test::makeNode("btStreamReceiver", cfg, 1024);
    // The H100 executor_bounce CI group requires the real NIXL tier; losing its backend must fail.
    ASSERT_NE(sender, nullptr) << "NIXL agent/backend unavailable";
    ASSERT_NE(receiver, nullptr) << "NIXL agent/backend unavailable";
    ASSERT_TRUE(bounce_test::wirePair(*sender, *receiver));
    bounce_test::ScopedRegistration warmupDst(*receiver->agent, warmup->dst, warmup->total);
    bounce_test::ScopedRegistration payloadDst(*receiver->agent, payload->dst, payload->total);

    auto warmupDone = sender->tx->submit(warmup->srcDescs, warmup->dstDescs, receiver->name);
    ASSERT_EQ(warmupDone.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    ASSERT_EQ(warmupDone.get().state, kvc::TransferState::kSUCCESS);
    ASSERT_EQ(
        cudaMemcpyAsync(readback.get(), warmup->dst, warmup->total, cudaMemcpyDeviceToHost, reader.get()), cudaSuccess);
    reader.synchronize();

    // Declared last: fatal assertions release the gate before other CUDA resources are destroyed.
    LegacyDefaultGate gate;
    gate.hold();
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto done = sender->tx->submit(payload->srcDescs, payload->dstDescs, receiver->name);
    ASSERT_EQ(done.wait_for(std::chrono::seconds(30)), std::future_status::ready) << "bounce transfer hung";
    ASSERT_EQ(done.get().state, kvc::TransferState::kSUCCESS);
    gate.expectPending();
    ASSERT_EQ(cudaMemcpyAsync(readback.get(), payload->dst, payload->total, cudaMemcpyDeviceToHost, reader.get()),
        cudaSuccess);
    reader.synchronize();
    gate.expectPending();
    auto const* actual = static_cast<unsigned char const*>(readback.get());
    for (std::uint32_t fragment = 0; fragment < payload->nDescs; ++fragment)
    {
        for (std::uint32_t byte = 0; byte < payload->descBytes; ++byte)
        {
            ASSERT_EQ(actual[payload->off[fragment] + byte], bounce_test::patSeed(2, fragment, byte))
                << "fragment=" << fragment << " byte=" << byte;
        }
    }
    gate.expectPending();
}

INSTANTIATE_TEST_SUITE_P(AlignedAndUnaligned, BounceStreamDependencies, ::testing::Values(32U, 19U));

namespace
{

// Contiguous host mmap registered in separate cuMemHostRegister(..., CU_MEMHOSTREGISTER_DEVICEMAP)
// chunks (mirroring multi-registration HostMemBacking).
struct ChunkedHostMmap
{
    void* base{nullptr};
    std::size_t chunkBytes{0};
    std::size_t numChunks{0};
    std::vector<void*> registeredChunks;

    bool init(std::size_t perChunkBytes, std::size_t count)
    {
        chunkBytes = perChunkBytes;
        numChunks = count;
        if (cudaSetDevice(0) != cudaSuccess)
        {
            return false;
        }
        std::size_t const total = chunkBytes * numChunks;
        void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
        {
            return false;
        }
        base = p;
        std::memset(base, 0, total);
        for (std::size_t c = 0; c < numChunks; ++c)
        {
            void* chunkPtr = static_cast<std::uint8_t*>(base) + c * chunkBytes;
            if (cuMemHostRegister(chunkPtr, chunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP) != CUDA_SUCCESS)
            {
                reset();
                return false;
            }
            registeredChunks.push_back(chunkPtr);
        }
        return true;
    }

    void reset()
    {
        for (void* chunkPtr : registeredChunks)
        {
            (void) cuMemHostUnregister(chunkPtr);
        }
        registeredChunks.clear();
        if (base != nullptr)
        {
            (void) munmap(base, chunkBytes * numChunks);
            base = nullptr;
        }
    }

    ~ChunkedHostMmap()
    {
        reset();
    }
};

} // namespace

// Multi-registration DEVICEMAP host destination: coalesced scatter runs that cross 2 or 3 adjacent
// cuMemHostRegister boundaries must split cleanly and land bit-exact under BOTH Copy-Engine DMA
// and batched-copy kernel modes, and deregistering the outer slab must reject later scatters.
TEST(BounceTransport, HostDstStraddlingCuMemHostRegisterBoundaryDmaAndKernel)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }

    for (bool const useDma : {true, false})
    {
        SCOPED_TRACE(useDma ? "mode=DMA" : "mode=Kernel");

        b::BounceConfig cfg;
        cfg.arenaSizeBytes = 16ULL << 20;
        cfg.maxChunkSizeBytes = 4ULL << 20;
        cfg.arenaAllocationGranularityBytes = 4096;
        cfg.maxInflightChunksPerRequest = 2;
        cfg.scatterWorkerCount = 2;
        cfg.hostScatterCopyEngine = useDma;
        std::size_t const maxDescs = std::max<std::size_t>(1024ULL, cfg.maxChunkSizeBytes / 256ULL);

        auto sender = bounce_test::makeNode(useDma ? "btHostDmaS" : "btHostKernS", cfg, maxDescs);
        auto receiver = bounce_test::makeNode(useDma ? "btHostDmaR" : "btHostKernR", cfg, maxDescs);
        if (!sender || !receiver)
        {
            GTEST_SKIP() << "NIXL agent/backend unavailable";
        }
        ASSERT_TRUE(bounce_test::wirePair(*sender, *receiver));

        constexpr std::size_t kChunkBytes = 1ULL << 20; // 1 MiB (multiple of 4 KiB and 64 KiB pages)
        constexpr std::size_t kNumChunks = 3;
        constexpr std::size_t kTotalHostBytes = kChunkBytes * kNumChunks;
        ChunkedHostMmap hostDst;
        ASSERT_TRUE(hostDst.init(kChunkBytes, kNumChunks));
        auto const baseAddr = reinterpret_cast<std::uint64_t>(hostDst.base);
        receiver->tx->registerVerifiedDramSlab(baseAddr, kTotalHostBytes);

        // Case 1: 2-chunk straddle (64 x 4 KiB = 256 KiB centered across chunk 0 | chunk 1).
        {
            constexpr std::size_t kCount = 64;
            constexpr std::size_t kPiece = 4096;
            constexpr std::size_t kTotal = kCount * kPiece;
            constexpr std::size_t kStartOff = kChunkBytes - (kTotal / 2);

            std::vector<std::uint8_t> hSrc(kTotal);
            for (std::size_t i = 0; i < kTotal; ++i)
            {
                hSrc[i] = static_cast<std::uint8_t>((i * 37 + (useDma ? 11 : 73)) & 0xFF);
            }
            void* dSrc = nullptr;
            ASSERT_EQ(cudaMalloc(&dSrc, kTotal), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kTotal, cudaMemcpyHostToDevice), cudaSuccess);

            std::vector<kvc::MemoryDesc> srcList;
            std::vector<kvc::MemoryDesc> dstList;
            srcList.reserve(kCount);
            dstList.reserve(kCount);
            for (std::size_t i = 0; i < kCount; ++i)
            {
                srcList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrc) + i * kPiece, kPiece, 0);
                dstList.emplace_back(static_cast<std::uintptr_t>(baseAddr + kStartOff + i * kPiece), kPiece, 0);
            }
            kvc::TransferDescs srcDescs{kvc::MemoryType::kVRAM, std::move(srcList)};
            kvc::TransferDescs dstDescs{kvc::MemoryType::kDRAM, std::move(dstList)};

            auto fut = sender->tx->submit(srcDescs, dstDescs, receiver->name);
            ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready);
            auto const res = fut.get();
            EXPECT_EQ(res.state, kvc::TransferState::kSUCCESS) << b::toString(res.reason);
            auto const* got = static_cast<std::uint8_t const*>(hostDst.base) + kStartOff;
            EXPECT_EQ(std::memcmp(got, hSrc.data(), kTotal), 0);
            EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
        }

        // Case 2: 3-chunk straddle (36 x 64 KiB = 2.25 MiB spanning chunk 0 | chunk 1 | chunk 2).
        {
            constexpr std::size_t kCount = 36;
            constexpr std::size_t kPiece = 64ULL << 10;
            constexpr std::size_t kTotal = kCount * kPiece;
            constexpr std::size_t kStartOff = kChunkBytes / 2;

            std::vector<std::uint8_t> hSrc(kTotal);
            for (std::size_t i = 0; i < kTotal; ++i)
            {
                hSrc[i] = static_cast<std::uint8_t>((i * 53 + (useDma ? 29 : 97)) & 0xFF);
            }
            void* dSrc = nullptr;
            ASSERT_EQ(cudaMalloc(&dSrc, kTotal), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kTotal, cudaMemcpyHostToDevice), cudaSuccess);

            std::vector<kvc::MemoryDesc> srcList;
            std::vector<kvc::MemoryDesc> dstList;
            srcList.reserve(kCount);
            dstList.reserve(kCount);
            for (std::size_t i = 0; i < kCount; ++i)
            {
                srcList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrc) + i * kPiece, kPiece, 0);
                dstList.emplace_back(static_cast<std::uintptr_t>(baseAddr + kStartOff + i * kPiece), kPiece, 0);
            }
            kvc::TransferDescs srcDescs{kvc::MemoryType::kVRAM, std::move(srcList)};
            kvc::TransferDescs dstDescs{kvc::MemoryType::kDRAM, std::move(dstList)};

            auto fut = sender->tx->submit(srcDescs, dstDescs, receiver->name);
            ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready);
            auto const res = fut.get();
            EXPECT_EQ(res.state, kvc::TransferState::kSUCCESS) << b::toString(res.reason);
            auto const* got = static_cast<std::uint8_t const*>(hostDst.base) + kStartOff;
            EXPECT_EQ(std::memcmp(got, hSrc.data(), kTotal), 0);
            EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
        }

        if (!useDma)
        {
            EXPECT_EQ(receiver->tx->dmaCopyOps(), 0u);
        }
#if CUDA_VERSION >= 12080
        else
        {
            int driverVer = 0;
            if (cudaDriverGetVersion(&driverVer) == cudaSuccess && driverVer >= 12080)
            {
                EXPECT_GE(receiver->tx->dmaCopyOps(), 2u);
            }
        }
#endif

        // Case 3: Deregistering the outer slab removes all split sub-slabs and causes subsequent
        // scatters to NACK without writing to host memory.
        {
            receiver->tx->deregisterVerifiedDramSlab(baseAddr, kTotalHostBytes);
            constexpr std::size_t kBytes = 8192;
            constexpr std::uint8_t kSentinel = 0xA5;
            std::memset(hostDst.base, kSentinel, kBytes);

            std::vector<std::uint8_t> hSrc(kBytes, 0x5A);
            void* dSrc = nullptr;
            ASSERT_EQ(cudaMalloc(&dSrc, kBytes), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kBytes, cudaMemcpyHostToDevice), cudaSuccess);

            kvc::TransferDescs srcDescs{
                kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kBytes, 0}}};
            kvc::TransferDescs dstDescs{
                kvc::MemoryType::kDRAM, {kvc::MemoryDesc{static_cast<std::uintptr_t>(baseAddr), kBytes, 0}}};

            auto fut = sender->tx->submit(srcDescs, dstDescs, receiver->name);
            ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready);
            auto const res = fut.get();
            EXPECT_EQ(res.state, kvc::TransferState::kFAILURE);
            EXPECT_EQ(res.reason, b::BounceFailReason::kPeerNack);
            auto const* dstBytes = static_cast<std::uint8_t const*>(hostDst.base);
            for (std::size_t i = 0; i < kBytes; ++i)
            {
                ASSERT_EQ(dstBytes[i], kSentinel) << "deregistered DRAM was overwritten at byte " << i;
            }
            EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
        }

        sender->tx->shutdown();
        receiver->tx->shutdown();
    }
}

// When boundary splitting turns a single coalesced run into more sub-pieces than the receiver's
// exec plan capacity, the receiver must reject and NACK cleanly without overflowing scratch.
TEST(BounceTransport, HostDstStraddleFallsBackCleanlyWhenSplitExceedsPlanCap)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }

    for (bool const useDma : {true, false})
    {
        SCOPED_TRACE(useDma ? "mode=DMA" : "mode=Kernel");

        b::BounceConfig cfg;
        cfg.arenaSizeBytes = 2ULL << 20;
        cfg.maxChunkSizeBytes = 512ULL << 10;
        cfg.arenaAllocationGranularityBytes = 4096;
        cfg.maxInflightChunksPerRequest = 2;
        cfg.scatterWorkerCount = 1;
        cfg.hostScatterCopyEngine = useDma;

        auto sender = bounce_test::makeNode(useDma ? "btCapDmaS" : "btCapKernS", cfg, /*maxDescs=*/64);
        // Tight receiver plan cap of 2 entries: splitting a 256 KiB run across 4 chunks yields 4 > 2.
        auto receiver = bounce_test::makeNode(useDma ? "btCapDmaR" : "btCapKernR", cfg, /*maxDescs=*/2);
        if (!sender || !receiver)
        {
            GTEST_SKIP() << "NIXL agent/backend unavailable";
        }
        ASSERT_TRUE(bounce_test::wirePair(*sender, *receiver));

        constexpr std::size_t kChunkBytes = 64ULL << 10; // 64 KiB (multiple of 4 KiB and 64 KiB pages)
        constexpr std::size_t kNumChunks = 4;
        constexpr std::size_t kTotalBytes = kChunkBytes * kNumChunks;
        ChunkedHostMmap hostDst;
        ASSERT_TRUE(hostDst.init(kChunkBytes, kNumChunks));
        constexpr std::uint8_t kSentinel = 0xCC;
        std::memset(hostDst.base, kSentinel, kTotalBytes);
        auto const baseAddr = reinterpret_cast<std::uint64_t>(hostDst.base);
        receiver->tx->registerVerifiedDramSlab(baseAddr, kTotalBytes);

        std::vector<std::uint8_t> hSrc(kTotalBytes, 0x33);
        void* dSrc = nullptr;
        ASSERT_EQ(cudaMalloc(&dSrc, kTotalBytes), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kTotalBytes, cudaMemcpyHostToDevice), cudaSuccess);

        kvc::TransferDescs srcDescs{
            kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kTotalBytes, 0}}};
        kvc::TransferDescs dstDescs{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{static_cast<std::uintptr_t>(baseAddr), kTotalBytes, 0}}};

        auto fut = sender->tx->submit(srcDescs, dstDescs, receiver->name);
        ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready);
        auto const res = fut.get();
        EXPECT_EQ(res.state, kvc::TransferState::kFAILURE);
        EXPECT_EQ(res.reason, b::BounceFailReason::kPeerNack);
        auto const* dstBytes = static_cast<std::uint8_t const*>(hostDst.base);
        for (std::size_t i = 0; i < kTotalBytes; ++i)
        {
            ASSERT_EQ(dstBytes[i], kSentinel) << "overflowing split modified destination at byte " << i;
        }

        EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
        sender->tx->shutdown();
        receiver->tx->shutdown();
    }
}

// A contiguous scatter spanning two registered DEVICEMAP chunks separated by an unregistered middle
// chunk must NACK atomically before launch, leaving the destination untouched and CUDA clean.
TEST(BounceTransport, HostDstMultiRegistrationUnregisteredGapNacksCleanly)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }

    for (bool const useDma : {true, false})
    {
        SCOPED_TRACE(useDma ? "mode=DMA" : "mode=Kernel");

        b::BounceConfig cfg;
        cfg.arenaSizeBytes = 4ULL << 20;
        cfg.maxChunkSizeBytes = 1ULL << 20;
        cfg.arenaAllocationGranularityBytes = 4096;
        cfg.maxInflightChunksPerRequest = 2;
        cfg.scatterWorkerCount = 1;
        cfg.hostScatterCopyEngine = useDma;

        auto sender = bounce_test::makeNode(useDma ? "btGapDmaS" : "btGapKernS", cfg, /*maxDescs=*/256);
        auto receiver = bounce_test::makeNode(useDma ? "btGapDmaR" : "btGapKernR", cfg, /*maxDescs=*/256);
        if (!sender || !receiver)
        {
            GTEST_SKIP() << "NIXL agent/backend unavailable";
        }
        ASSERT_TRUE(bounce_test::wirePair(*sender, *receiver));

        constexpr std::size_t kChunkBytes = 256ULL << 10; // 256 KiB (multiple of 4 KiB and 64 KiB pages)
        constexpr std::size_t kNumChunks = 3;
        constexpr std::size_t kTotalBytes = kChunkBytes * kNumChunks;
        void* raw = mmap(nullptr, kTotalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(raw, MAP_FAILED);
        constexpr std::uint8_t kSentinel = 0xEE;
        std::memset(raw, kSentinel, kTotalBytes);

        // Register ONLY chunk 0 and chunk 2 with CUDA DEVICEMAP + BounceReceiver; leave chunk 1
        // completely unregistered as a hostile gap.
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        void* chunk0 = raw;
        void* chunk2 = static_cast<std::uint8_t*>(raw) + 2 * kChunkBytes;
        ASSERT_EQ(cuMemHostRegister(chunk0, kChunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP), CUDA_SUCCESS);
        ASSERT_EQ(cuMemHostRegister(chunk2, kChunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP), CUDA_SUCCESS);
        receiver->tx->registerVerifiedDramSlab(reinterpret_cast<std::uint64_t>(chunk0), kChunkBytes);
        receiver->tx->registerVerifiedDramSlab(reinterpret_cast<std::uint64_t>(chunk2), kChunkBytes);

        std::vector<std::uint8_t> hSrc(kTotalBytes, 0x11);
        void* dSrc = nullptr;
        ASSERT_EQ(cudaMalloc(&dSrc, kTotalBytes), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kTotalBytes, cudaMemcpyHostToDevice), cudaSuccess);

        kvc::TransferDescs srcDescs{
            kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kTotalBytes, 0}}};
        kvc::TransferDescs dstDescs{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(raw), kTotalBytes, 0}}};

        auto fut = sender->tx->submit(srcDescs, dstDescs, receiver->name);
        ASSERT_EQ(fut.wait_for(std::chrono::seconds(30)), std::future_status::ready);
        auto const res = fut.get();
        EXPECT_EQ(res.state, kvc::TransferState::kFAILURE);
        EXPECT_EQ(res.reason, b::BounceFailReason::kPeerNack);

        auto const* dstBytes = static_cast<std::uint8_t const*>(raw);
        for (std::size_t i = 0; i < kTotalBytes; ++i)
        {
            ASSERT_EQ(dstBytes[i], kSentinel) << "gap-spanning scatter modified destination at byte " << i;
        }
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);

        EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
        sender->tx->shutdown();
        receiver->tx->shutdown();
        (void) cuMemHostUnregister(chunk2);
        (void) cuMemHostUnregister(chunk0);
        (void) munmap(raw, kTotalBytes);
    }
}

// Reciprocal multi-chunk sends exceeding the entire arena on both sides simultaneously must not
// deadlock: maxChunkSizeBytes is clamped to half the usable arena and active local sends preserve
// one staging block on each node.
TEST(BounceTransport, ReciprocalMultiChunkSendsDoNotDeadlock)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 256ULL << 10;    // 256 KiB arena
    cfg.maxChunkSizeBytes = 256ULL << 10; // intentionally equal to arena -> clamped to 128 KiB
    cfg.arenaAllocationGranularityBytes = 4096;
    cfg.maxInflightChunksPerRequest = 4;
    cfg.scatterWorkerCount = 2;
    cfg.requestTimeoutMs = 15000;

    auto A = bounce_test::makeNode("btRecipA", cfg, /*maxDescs=*/1024);
    auto B = bounce_test::makeNode("btRecipB", cfg, /*maxDescs=*/1024);
    if (!A || !B)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    EXPECT_EQ(A->tx->maxChunkSizeBytes(), 128ULL << 10);
    EXPECT_EQ(B->tx->maxChunkSizeBytes(), 128ULL << 10);
    ASSERT_TRUE(bounce_test::wirePair(*A, *B));

    // 512 KiB each way (2x arena size, 4 chunks each) launched simultaneously in both directions.
    auto ab = bounce_test::makeXferBufs(/*nDescs=*/16, /*descBytes=*/32ULL << 10, /*seed=*/31);
    auto ba = bounce_test::makeXferBufs(/*nDescs=*/16, /*descBytes=*/32ULL << 10, /*seed=*/67);
    bounce_test::registerDst(*B->agent, ab);
    bounce_test::registerDst(*A->agent, ba);

    auto futAB = A->tx->submit(ab.srcDescs, ab.dstDescs, B->name);
    auto futBA = B->tx->submit(ba.srcDescs, ba.dstDescs, A->name);

    ASSERT_EQ(futAB.wait_for(std::chrono::seconds(20)), std::future_status::ready);
    ASSERT_EQ(futBA.wait_for(std::chrono::seconds(20)), std::future_status::ready);
    auto const resAB = futAB.get();
    auto const resBA = futBA.get();
    EXPECT_EQ(resAB.state, kvc::TransferState::kSUCCESS) << b::toString(resAB.reason);
    EXPECT_EQ(resBA.state, kvc::TransferState::kSUCCESS) << b::toString(resBA.reason);
    EXPECT_TRUE(bounce_test::verifyXferBufs(ab));
    EXPECT_TRUE(bounce_test::verifyXferBufs(ba));

    A->tx->shutdown();
    B->tx->shutdown();
    bounce_test::freeXferBufs(ab);
    bounce_test::freeXferBufs(ba);
}

TEST(BounceTransport, FaultedDramPinDoesNotDeadlockDeregistrationAndShutdown)
{
    if (!bounce_test::hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    b::BounceConfig cfg;
    cfg.arenaSizeBytes = 256ULL << 10;
    cfg.maxChunkSizeBytes = 128ULL << 10;
    cfg.arenaAllocationGranularityBytes = 4096;
    cfg.maxInflightChunksPerRequest = 4;
    cfg.scatterWorkerCount = 1;
    cfg.requestTimeoutMs = 5000;

    auto sender = bounce_test::makeNode("btFaultS", cfg, /*maxDescs=*/1024);
    auto receiver = bounce_test::makeNode("btFaultR", cfg, /*maxDescs=*/1024);
    if (!sender || !receiver)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable";
    }
    ASSERT_TRUE(bounce_test::wirePair(*sender, *receiver));

    constexpr std::size_t kBytes = 64ULL << 10;
    void* dSrc = nullptr;
    void* hDst = nullptr;
    ASSERT_EQ(cudaMalloc(&dSrc, kBytes), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&hDst, kBytes, cudaHostAllocMapped), cudaSuccess);
    ASSERT_EQ(cudaMemset(dSrc, 0x3C, kBytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    struct Cleanup
    {
        bounce_test::Node *sender, *receiver;
        void *dSrc, *hDst;

        ~Cleanup()
        {
            sender->tx->shutdown();
            receiver->tx->shutdown();
            (void) cudaFreeHost(hDst);
            (void) cudaFree(dSrc);
        }
    } cleanup{sender.get(), receiver.get(), dSrc, hDst};

    auto const hAddr = reinterpret_cast<std::uint64_t>(hDst);
    receiver->tx->registerVerifiedDramSlab(hAddr, kBytes);
    receiver->tx->retainFaultedDramPinForTest();
    EXPECT_EQ(receiver->tx->verifiedDramRegistry()->faultedPinCountForTest(), 1u);

    // Deregistration must drain the fault pin on the device without waiting for shutdown() (matches
    // the same-thread deregister_memory -> shutdown teardown sequence in native/transfer.py).
    receiver->tx->deregisterVerifiedDramSlab(hAddr, kBytes);
    EXPECT_TRUE(receiver->tx->verifiedDramRegistry()->snapshotSubSlabs().empty());
    EXPECT_EQ(receiver->tx->verifiedDramRegistry()->faultedPinCountForTest(), 0u);

    // Deregistering with a fault pin from a thread with no current CUDA context must synchronize
    // the device and restore the caller's null context instead of binding GPU 0's primary context.
    receiver->tx->registerVerifiedDramSlab(hAddr, kBytes);
    receiver->tx->retainFaultedDramPinForTest();
    EXPECT_EQ(receiver->tx->verifiedDramRegistry()->faultedPinCountForTest(), 1u);
    CUresult ctxBeforeRes = CUDA_ERROR_UNKNOWN;
    CUresult ctxAfterRes = CUDA_ERROR_UNKNOWN;
    CUcontext ctxBefore = reinterpret_cast<CUcontext>(0x1);
    CUcontext ctxAfter = reinterpret_cast<CUcontext>(0x1);
    std::thread(
        [&]()
        {
            ctxBeforeRes = cuCtxGetCurrent(&ctxBefore);
            receiver->tx->deregisterVerifiedDramSlab(hAddr, kBytes);
            ctxAfterRes = cuCtxGetCurrent(&ctxAfter);
        })
        .join();
    EXPECT_EQ(ctxBeforeRes, CUDA_SUCCESS);
    EXPECT_EQ(ctxBefore, nullptr);
    EXPECT_EQ(ctxAfterRes, CUDA_SUCCESS);
    EXPECT_EQ(ctxAfter, nullptr);
    EXPECT_TRUE(receiver->tx->verifiedDramRegistry()->snapshotSubSlabs().empty());
    EXPECT_EQ(receiver->tx->verifiedDramRegistry()->faultedPinCountForTest(), 0u);

    kvc::TransferDescs const srcDescs{
        kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kBytes, 0}}};
    kvc::TransferDescs const dstDescs{
        kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(hDst), kBytes, 0}}};
    auto fut = sender->tx->submit(srcDescs, dstDescs, receiver->name);
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto const res = fut.get();
    EXPECT_EQ(res.state, kvc::TransferState::kFAILURE);
    EXPECT_EQ(res.reason, b::BounceFailReason::kPeerNack);

    receiver->tx->shutdown();
    EXPECT_EQ(receiver->tx->verifiedDramRegistry()->faultedPinCountForTest(), 0u);
}
