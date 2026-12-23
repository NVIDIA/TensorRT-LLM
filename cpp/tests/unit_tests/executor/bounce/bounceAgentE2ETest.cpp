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

// Production-path e2e: bounce engaged transparently through NixlTransferAgent::submitTransferRequests
// with BaseAgentConfig::agentBufferSizeMb > 0. Real agents (2..N), real RDMA, wired exactly as production disagg
// does (tensorrt_llm/_torch/disaggregation/native/transfer.py): one-directional AgentDesc exchange
// (senders load the receiver, never the reverse) and the receiver self-bootstraps each sender from
// its WANT; no connection-info path. NOTE: the KV src buffers are
// intentionally NOT NIXL-registered, so the standard path's createXferReq would fail on them --
// a SUCCESS here proves the bounce fast path was taken. dst is registered with the receiver
// (registerDst) because a bounce scatter writes only VRAM registered there.

#include "../directPeerCopy/vmmPool.h"
#include "bounceTestNixlNode.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace kvc = tensorrt_llm::executor::kv_cache;

using bounce_test::freeXferBufs;
using bounce_test::hasCuda;
using bounce_test::makeXferBufs;
using bounce_test::registerDst;
using bounce_test::verifyXferBufs;
using bounce_test::XferBufs;
using tensorrt_llm::executor::kv_cache::direct::test::VmmPool;

namespace
{
kvc::TransferRequest makeReq(XferBufs const& x, char const* dstPeer)
{
    return kvc::TransferRequest{kvc::TransferOp::kWRITE, x.srcDescs, x.dstDescs, dstPeer, std::nullopt};
}

// Poll a transfer status to a terminal state (bounce futures resolve once all chunks are
// scattered+ACKed); returns the last observed state (kIN_PROGRESS on deadline).
template <typename StatusPtr>
kvc::TransferState waitTerminal(StatusPtr& status, int seconds)
{
    auto st = kvc::TransferState::kIN_PROGRESS;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < deadline)
    {
        st = status->wait(100);
        if (st != kvc::TransferState::kIN_PROGRESS)
        {
            break;
        }
    }
    return st;
}

// Fan out one transfer per (sender agent, dst peer) route, each on its own thread, and return how
// many completed SUCCESS. bufs[i] backs routes[i].
int runConcurrentFlows(
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> const& routes, std::vector<XferBufs> const& bufs)
{
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    threads.reserve(routes.size());
    for (std::size_t i = 0; i < routes.size(); ++i)
    {
        threads.emplace_back(
            [&, i]
            {
                auto req = makeReq(bufs[i], routes[i].second);
                auto status = routes[i].first->submitTransferRequests(req);
                if (status == nullptr)
                {
                    return;
                }
                if (waitTerminal(status, 60) == kvc::TransferState::kSUCCESS)
                {
                    ok.fetch_add(1);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    return ok.load();
}

// Bounce-enabled agent config: agentBufferSizeMb switches bounce on, and the expert knobs ride
// bounceParams (dict > env > default) with thresholds tuned so a modest transfer engages bounce
// (small regions -> recycling). sizeMb == 0 keeps bounce off (no knobs attached).
kvc::BaseAgentConfig makeBounceConfig(
    std::string name, std::size_t arenaSizeMb = 2, char const* granularityBytes = "256")
{
    kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
    cfg.agentBufferSizeMb = arenaSizeMb;
    if (arenaSizeMb > 0)
    {
        cfg.bounceParams = {
            {"min_descriptor_count", "4"},
            {"max_chunk_size", "4096"},
            {"arena_allocation_granularity", granularityBytes},
            {"max_inflight_chunks_per_request", "2"},
        };
    }
    return cfg;
}

// Construct a NixlTransferAgent, returning nullptr (with the failure reason in skipMsg) when the
// NIXL agent/backend is unavailable — callers GTEST_SKIP on nullptr, mirroring makeNode().
std::unique_ptr<kvc::NixlTransferAgent> tryMakeAgent(kvc::BaseAgentConfig cfg, std::string& skipMsg)
{
    try
    {
        return std::make_unique<kvc::NixlTransferAgent>(std::move(cfg));
    }
    catch (std::exception const& e)
    {
        skipMsg = e.what();
        return nullptr;
    }
}
} // namespace

// BaseAgentConfig::agentBufferSizeMb (CacheTransceiverConfig.kv_cache_bounce_size_mb, passed
// through) is the ONLY on/off switch: 0 keeps bounce disabled, >0 enables it.
TEST(BounceAgentE2E, AgentBufferSizeControlsBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    try
    {
        EXPECT_FALSE(std::make_unique<kvc::NixlTransferAgent>(makeBounceConfig("cfgOffAgent", 0))->isBounceEnabled());
        EXPECT_TRUE(std::make_unique<kvc::NixlTransferAgent>(makeBounceConfig("cfgOnAgent", 2))->isBounceEnabled());
        // size 0 + non-empty params: the params must be ignored (warned about, not honored) and
        // bounce must stay off. (The llm_args validator rejects this combination upfront; this
        // covers the direct BaseAgentConfig entry point.)
        auto orphanParams = makeBounceConfig("cfgOrphanAgent", 0);
        orphanParams.bounceParams = {{"copy_stream_count", "2"}};
        EXPECT_FALSE(std::make_unique<kvc::NixlTransferAgent>(orphanParams)->isBounceEnabled());
    }
    catch (std::exception const& e)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << e.what();
    }
}

TEST(BounceAgentE2E, SubmitTransferRequestsUsesBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto a = tryMakeAgent(makeBounceConfig("bAgentA", /*arenaSizeMb=*/1, /*granularityBytes=*/"4096"), skipMsg);
    auto b = a ? tryMakeAgent(makeBounceConfig("bAgentB", /*arenaSizeMb=*/1, /*granularityBytes=*/"4096"), skipMsg)
               : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // Connect exactly as production disagg does (tensorrt_llm/_torch/disaggregation/native/transfer.py):
    // the metadata exchange is ONE-DIRECTIONAL — only the KV sender loads the receiver's AgentDesc
    // (get_local_agent_desc / loadRemoteAgent(AgentDesc)); the receiver never loads the sender. The
    // bounce control endpoint rides inside that AgentDesc. B's reverse control path (GRANT/ACK back
    // to A) is self-bootstrapped from A's WANT (BounceReceiver::onWant) — exercising it
    // here is the whole point. (We deliberately do NOT touch the connection-info path.)
    a->loadRemoteAgent("bAgentB", b->getLocalAgentDesc());

    auto bufs = makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/7);
    registerDst(*b, bufs);
    auto req = makeReq(bufs, "bAgentB");
    auto status = a->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS)
        << "bounce transfer via submitTransferRequests did not succeed";
    EXPECT_TRUE(verifyXferBufs(bufs));

    freeXferBufs(bufs);
    a->shutdown();
    b->shutdown();
}

// A non-power-of-two arena can clamp the effective chunk cap below the configured cap. A descriptor
// between those limits must use ordinary NIXL instead of entering bounce and failing plan creation.
TEST(BounceAgentE2E, EffectiveChunkCapFallsBackToStandardNixl)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    // 3 MiB arena (non-power-of-two) -> buddy capacity is 2 MiB, below the configured 3 MiB chunk
    // cap. The descriptor below sits between the two limits.
    auto makeCapConfig = [](char const* name)
    {
        kvc::BaseAgentConfig cfg{name, true, false, true};
        cfg.agentBufferSizeMb = 3;
        cfg.bounceParams = {
            {"min_descriptor_count", "1"},
            {"max_chunk_size", "3145728"}, // configured 3 MiB
            {"arena_allocation_granularity", "256"},
            {"max_average_descriptor_size", "8MB"},
        };
        return cfg;
    };

    std::string skipMsg;
    auto a = tryMakeAgent(makeCapConfig("capAgentA"), skipMsg);
    auto b = a ? tryMakeAgent(makeCapConfig("capAgentB"), skipMsg) : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // 2.5 MiB: above the effective (buddy) 2 MiB cap, below the configured 3 MiB cap.
    auto bufs = makeXferBufs(/*nDescs=*/1, /*descBytes=*/2560 * 1024, /*seed=*/8);
    auto req = makeReq(bufs, "capAgentB");
    a->registerMemory(req.getSrcDescs());
    b->registerMemory(req.getDstDescs());
    a->loadRemoteAgent("capAgentB", b->getLocalAgentDesc());

    auto status = a->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS);
    EXPECT_EQ(a->getBounceSubmitCount(), 0);
    // The one declined request is counted per reason (descriptor_shape: len > effective chunk cap),
    // so a deployment can tell "bounce silently bypassed" from "bounce engaged" without log parsing.
    EXPECT_EQ(a->getBounceRejectCount(), 1u);
    auto const bucket = static_cast<std::size_t>(kvc::bounce::BounceRejectReason::kDescriptorShape);
    EXPECT_EQ(a->getBounceRejectCounts()[bucket], 1u);
    EXPECT_TRUE(verifyXferBufs(bufs));
    EXPECT_TRUE(status->release());
    status.reset();

    a->deregisterMemory(req.getSrcDescs());
    b->deregisterMemory(req.getDstDescs());
    a->shutdown();
    b->shutdown();
    freeXferBufs(bufs);
}

// Production-path CONCURRENCY: many threads call submitTransferRequests on the SAME sender agent at
// once (mirrors transfer.py's KV_TRANSFER_NUM_THREADS>1 worker pool fanning out to one receiver).
// Each gets its own seeded buffers; all must complete SUCCESS + land byte-exact with no cross-talk,
// no hang/deadlock — the production-API counterpart of the transport-level concurrency tests.
TEST(BounceAgentE2E, ConcurrentSubmitUsesBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto a = tryMakeAgent(makeBounceConfig("cAgentA"), skipMsg);
    auto b = a ? tryMakeAgent(makeBounceConfig("cAgentB"), skipMsg) : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // One-directional bootstrap, exactly like transfer.py: only the sender (A) loads the receiver
    // (B); B self-bootstraps A from the first WANT (BounceReceiver::onWant). The agent's own
    // bounce transport is wired through loadRemoteAgent(AgentDesc).
    a->loadRemoteAgent("cAgentB", b->getLocalAgentDesc());

    constexpr int kThreads = 8;
    std::vector<XferBufs> bufs;
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> routes;
    bufs.reserve(kThreads);
    routes.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        bufs.push_back(makeXferBufs(/*nDescs=*/16, /*descBytes=*/500, /*seed=*/static_cast<std::uint32_t>(i + 1)));
        registerDst(*b, bufs.back());
        routes.emplace_back(a.get(), "cAgentB");
    }

    EXPECT_EQ(runConcurrentFlows(routes, bufs), kThreads) << "not all concurrent submitTransferRequests completed";
    for (auto const& x : bufs)
    {
        EXPECT_TRUE(verifyXferBufs(x)) << "byte mismatch / cross-talk for seed=" << x.seed;
    }

    for (auto& x : bufs)
    {
        freeXferBufs(x);
    }
    a->shutdown();
    b->shutdown();
}

// Production-path BIDIRECTIONAL concurrency: two bounce-enabled agents each submit to the OTHER at
// once, so both arenas serve sender (gather) AND receiver (scatter) roles simultaneously. Both are
// senders here, so — exactly like transfer.py when two ranks each write to each other — each loads
// the other's AgentDesc (loadRemoteAgent wires each agent's own
// bounce transport). Every transfer must land byte-exact with no cross-talk or hang over the
// production API.
TEST(BounceAgentE2E, ConcurrentBidirectionalUsesBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto a = tryMakeAgent(makeBounceConfig("biAgentA"), skipMsg);
    auto b = a ? tryMakeAgent(makeBounceConfig("biAgentB"), skipMsg) : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // Both agents send, so both load the other's AgentDesc (each direction's WANT self-bootstraps
    // the reverse control path anyway; the redundant load is harmless and mirrors a two-way flow).
    a->loadRemoteAgent("biAgentB", b->getLocalAgentDesc());
    b->loadRemoteAgent("biAgentA", a->getLocalAgentDesc());

    constexpr int kThreads = 8; // 4 flows A->B + 4 flows B->A, all concurrent
    std::vector<XferBufs> bufs;
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> routes;
    bufs.reserve(kThreads);
    routes.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        bufs.push_back(makeXferBufs(/*nDescs=*/16, /*descBytes=*/500, /*seed=*/static_cast<std::uint32_t>(i + 1)));
        // Even threads send A->B; odd threads send B->A (both arenas act as both roles).
        bool const a2b = (i % 2 == 0);
        registerDst(a2b ? *b : *a, bufs.back());
        routes.emplace_back(a2b ? a.get() : b.get(), a2b ? "biAgentB" : "biAgentA");
    }

    EXPECT_EQ(runConcurrentFlows(routes, bufs), kThreads) << "not all bidirectional submitTransferRequests completed";
    for (auto const& x : bufs)
    {
        EXPECT_TRUE(verifyXferBufs(x)) << "byte mismatch / cross-talk for seed=" << x.seed;
    }

    for (auto& x : bufs)
    {
        freeXferBufs(x);
    }
    a->shutdown();
    b->shutdown();
}

// Production-path MULTI-AGENT (N>2): 1 receiver + S sender agents, every sender writing to the one
// receiver concurrently (the disagg "many context workers -> one gen" shape). This is the REAL
// one-directional bootstrap that transfer.py uses: each sender loads the receiver's AgentDesc; the
// receiver loads NOBODY and self-bootstraps every sender from its WANT (BounceReceiver::onWant) —
// so the reverse-control self-bootstrap is exercised across N distinct peers at once.
// Seed-distinct patterns -> any cross-talk fails; all must complete SUCCESS + land byte-exact.
TEST(BounceAgentE2E, MultiAgentManySendersToOneReceiver)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    constexpr int kSenders = 3; // total agents = 1 receiver + 3 senders
    std::string const recvName = "mnAgentR";

    std::string skipMsg;
    auto recv = tryMakeAgent(makeBounceConfig(recvName), skipMsg);
    std::vector<std::unique_ptr<kvc::NixlTransferAgent>> senders;
    for (int i = 1; recv && i <= kSenders; ++i)
    {
        auto s = tryMakeAgent(makeBounceConfig("mnAgentS" + std::to_string(i)), skipMsg);
        if (!s)
        {
            break;
        }
        senders.push_back(std::move(s));
    }
    if (!recv || senders.size() != static_cast<std::size_t>(kSenders))
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // One-directional wiring: each sender loads the receiver; the receiver loads NOBODY. The
    // receiver only ever hears about a sender when that sender's WANT arrives (self-bootstrap).
    for (auto& s : senders)
    {
        s->loadRemoteAgent(recvName, recv->getLocalAgentDesc());
    }

    std::vector<XferBufs> bufs;
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> routes;
    bufs.reserve(kSenders);
    routes.reserve(kSenders);
    for (int i = 0; i < kSenders; ++i)
    {
        bufs.push_back(makeXferBufs(/*nDescs=*/16, /*descBytes=*/500, /*seed=*/static_cast<std::uint32_t>(100 + i)));
        registerDst(*recv, bufs.back());
        routes.emplace_back(senders[i].get(), recvName.c_str());
    }

    EXPECT_EQ(runConcurrentFlows(routes, bufs), kSenders) << "not all senders completed to the shared receiver";
    for (auto const& x : bufs)
    {
        EXPECT_TRUE(verifyXferBufs(x)) << "byte mismatch / cross-talk for seed=" << x.seed;
    }

    for (auto& x : bufs)
    {
        freeXferBufs(x);
    }
    for (auto& s : senders)
    {
        s->shutdown();
    }
    recv->shutdown();
}

// The receiver drops a WANT without its current receive token, which a sender learns only from the
// receiver's AgentDesc: a stale AgentDesc fails at the request timeout and writes nothing.
TEST(BounceAgentE2E, BounceNeedsTheReceiversCurrentAgentDesc)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto const shortTimeoutConfig = [](std::string name)
    {
        auto cfg = makeBounceConfig(std::move(name));
        cfg.bounceParams["request_timeout_ms"] = "2000";
        return cfg;
    };
    std::string skipMsg;
    auto staleSender = tryMakeAgent(shortTimeoutConfig("tokenAgentStale"), skipMsg);
    auto currentSender = staleSender ? tryMakeAgent(shortTimeoutConfig("tokenAgentCurrent"), skipMsg) : nullptr;
    auto receiver = currentSender ? tryMakeAgent(shortTimeoutConfig("tokenAgentRecv"), skipMsg) : nullptr;
    if (!staleSender || !currentSender || !receiver)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    auto const current = receiver->getLocalAgentDesc();
    kvc::bounce::BounceHandshake staleHandshake;
    ASSERT_TRUE(kvc::bounce::decodeHandshake(current.getBounceHandshake(), staleHandshake));
    staleHandshake.receiveToken.bytes.back() ^= 0x01;
    kvc::AgentDesc const stale{
        current.getBackendAgentDesc(), current.getVramRegions(), kvc::bounce::encodeHandshake(staleHandshake)};
    staleSender->loadRemoteAgent("tokenAgentRecv", stale);
    currentSender->loadRemoteAgent("tokenAgentRecv", current);
    EXPECT_TRUE(staleSender->peerSupportsBounce("tokenAgentRecv"));

    auto bufs = makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/9);
    registerDst(*receiver, bufs);
    auto staleReq = makeReq(bufs, "tokenAgentRecv");
    auto staleStatus = staleSender->submitTransferRequests(staleReq);
    ASSERT_NE(staleStatus, nullptr);
    EXPECT_EQ(waitTerminal(staleStatus, 30), kvc::TransferState::kFAILURE);
    EXPECT_TRUE(dstUntouched(bufs)) << "a WANT with a stale receive token led to a write";
    EXPECT_EQ(staleSender->getBounceSubmitCount(), 1U);

    auto req = makeReq(bufs, "tokenAgentRecv");
    auto status = currentSender->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS);
    EXPECT_TRUE(verifyXferBufs(bufs));
    EXPECT_EQ(currentSender->getBounceSubmitCount(), 1U);

    freeXferBufs(bufs);
    staleSender->shutdown();
    currentSender->shutdown();
    receiver->shutdown();
}

// Direct peer copy, bounce and NIXL on one sender. A peer that exports its KV pool gets direct writes once the sender
// maps it, and a peer with bounce only gets bounce writes. After stopDirectPeerCopy, the exporting peer, which has no
// bounce, gets NIXL writes.
TEST(BounceAgentE2E, WritesGoDirectOnceThePeerIsMapped)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto senderConfig = makeBounceConfig("dpcSender");
    senderConfig.directPeerCopy.enable = true;
    kvc::BaseAgentConfig exporterConfig{"dpcExporter", true, false, true};
    exporterConfig.directPeerCopy.enable = true;
    std::string skipMsg;
    auto sender = tryMakeAgent(senderConfig, skipMsg);
    auto exporter = sender ? tryMakeAgent(exporterConfig, skipMsg) : nullptr;
    auto bounceOnly = exporter ? tryMakeAgent(makeBounceConfig("dpcBounceOnly"), skipMsg) : nullptr;
    if (!sender || !exporter || !bounceOnly)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }
    if (!sender->isDirectPeerCopyEnabled() || !exporter->isDirectPeerCopyEnabled())
    {
        GTEST_SKIP() << "direct peer copy is not available on this device";
    }

    // The exporter receives into a VMM pool like a KV pool. makeXferBufs gives cudaMalloc memory, which no peer maps.
    VmmPool pool(1);
    auto toExporter = makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/11);
    ASSERT_LE(toExporter.total, pool.bytes());
    ASSERT_EQ(cudaFree(toExporter.dst), cudaSuccess);
    toExporter.dst = pool.data();
    std::vector<kvc::MemoryDesc> poolDescs;
    for (std::uint32_t i = 0; i < toExporter.nDescs; ++i)
    {
        poolDescs.emplace_back(
            reinterpret_cast<std::uintptr_t>(pool.data() + toExporter.off[i]), toExporter.descBytes, 0);
    }
    toExporter.dstDescs = kvc::TransferDescs{kvc::MemoryType::kVRAM, std::move(poolDescs)};
    auto const poolRegion = bounce_test::vramRegion(pool.data(), pool.bytes());
    exporter->registerMemory(poolRegion);
    auto toBounceOnly = makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/12);
    registerDst(*bounceOnly, toBounceOnly);
    // Direct peer copy and NIXL read only memory registered with the sender.
    auto const exporterSources = bounce_test::vramRegion(toExporter.src, toExporter.total);
    sender->registerMemory(exporterSources);

    sender->loadRemoteAgent("dpcExporter", kvc::AgentDesc::deserialize(exporter->getLocalAgentDesc().serialize()));
    sender->loadRemoteAgent("dpcBounceOnly", bounceOnly->getLocalAgentDesc());
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (sender->getDirectPeerCopyStats().mappedPeers < 1 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_EQ(sender->getDirectPeerCopyStats().mappedPeers, 1U);

    auto const writeToExporter = [&]
    {
        ASSERT_EQ(cudaMemset(toExporter.dst, 0, toExporter.total), cudaSuccess);
        // Direct peer copy writes on non-blocking streams, so the clear must be complete before the write starts.
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto const request = makeReq(toExporter, "dpcExporter");
        auto status = sender->submitTransferRequests(request);
        ASSERT_NE(status, nullptr);
        EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS);
        EXPECT_TRUE(verifyXferBufs(toExporter));
        // The failure path of the sender waits for a bounce scatter drain: a direct status has none to wait for.
        EXPECT_TRUE(status->waitForBounceScatterDrain(0));
    };
    writeToExporter();
    auto stats = sender->getDirectPeerCopyStats();
    EXPECT_EQ(stats.smKernelSubmits + stats.copyEngineSubmits, 1U);
    EXPECT_EQ(stats.smKernelBytes + stats.copyEngineBytes, toExporter.nDescs * toExporter.descBytes);
    EXPECT_EQ(sender->getBounceSubmitCount(), 0U);

    auto const bounceRequest = makeReq(toBounceOnly, "dpcBounceOnly");
    auto bounced = sender->submitTransferRequests(bounceRequest);
    ASSERT_NE(bounced, nullptr);
    EXPECT_EQ(waitTerminal(bounced, 30), kvc::TransferState::kSUCCESS);
    EXPECT_TRUE(verifyXferBufs(toBounceOnly));
    EXPECT_EQ(sender->getDirectPeerCopyStats().fallbacks, 1U);
    EXPECT_EQ(sender->getBounceSubmitCount(), 1U);

    EXPECT_TRUE(sender->stopDirectPeerCopy());
    EXPECT_EQ(sender->getDirectPeerCopyStats().mappedPeers, 0U);
    writeToExporter();
    stats = sender->getDirectPeerCopyStats();
    EXPECT_EQ(stats.smKernelSubmits + stats.copyEngineSubmits, 1U);
    EXPECT_EQ(stats.fallbacks, 2U);
    EXPECT_EQ(sender->getBounceSubmitCount(), 1U);

    bounced.reset();
    sender->deregisterMemory(exporterSources);
    exporter->deregisterMemory(poolRegion);
    toExporter.dst = nullptr; // The pool owns it.
    freeXferBufs(toExporter);
    freeXferBufs(toBounceOnly);
    sender->shutdown();
    exporter->shutdown();
    bounceOnly->shutdown();
}

// setScatterOrderStream racing shutdown(): it holds the agent's lifecycle lock across its bounce-state check and
// the transport call, shared before shutdown intent and exclusive afterward. After teardown it reports bounce gone.
TEST(BounceAgentE2E, OrderStreamCallsRaceShutdown)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto raceConfig = makeBounceConfig("bAgentRace");
    raceConfig.bounceParams["scatter_on_order_stream"] = "1"; // the transport accepts the stream
    auto a = tryMakeAgent(raceConfig, skipMsg);
    if (!a)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    // The live agent accepts the stream, so the racing calls below reach the transport.
    ASSERT_TRUE(a->setScatterOrderStream(reinterpret_cast<std::uintptr_t>(stream)));
    ASSERT_TRUE(a->setScatterOrderStream(0));
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> calls{0};
    std::vector<std::thread> callers;
    for (int i = 0; i < 4; ++i)
    {
        callers.emplace_back(
            [&]
            {
                while (!stop.load())
                {
                    (void) a->setScatterOrderStream(reinterpret_cast<std::uintptr_t>(stream));
                    (void) a->setScatterOrderStream(0);
                    calls.fetch_add(1);
                }
            });
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (calls.load() < 1000 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
    EXPECT_GE(calls.load(), 1000u);
    a->shutdown();
    auto const atShutdown = calls.load();
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (calls.load() < atShutdown + 1000 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
    EXPECT_GE(calls.load(), atShutdown + 1000);
    stop.store(true);
    for (auto& t : callers)
    {
        t.join();
    }
    EXPECT_FALSE(a->setScatterOrderStream(reinterpret_cast<std::uintptr_t>(stream)));
    cudaStreamDestroy(stream);
}
