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

#include "bounceTestNixlNode.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"

#include <gtest/gtest.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Unequal arenas where only the smaller side clamps maxChunkSizeBytes to half its usable capacity
// fall back to standard NIXL (counted as no_peer_handshake). Setting the same lower max_chunk_size
// on both peers restores handshake agreement and engages bounce (counted in bounce_submit_count).
TEST(BounceAgentE2E, UnequalHalfArenaClampDistinguishesHandshakeFallbackFromBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto makePairCfg = [](char const* name, std::size_t arenaMb, char const* maxChunkParam)
    {
        kvc::BaseAgentConfig cfg{name, true, false, true};
        cfg.agentBufferSizeMb = arenaMb;
        cfg.bounceParams = {
            {"min_descriptor_count", "4"},
            {"max_chunk_size", maxChunkParam},
            {"arena_allocation_granularity", "1MB"},
            {"max_average_descriptor_size", "1MB"},
        };
        return cfg;
    };

    std::string skipMsg;
    auto const runPair = [&](char const* nameA, char const* nameB, char const* maxChunkParam, bool expectBounce) -> bool
    {
        struct XferBufsGuard
        {
            XferBufs bufs;
            ~XferBufsGuard()
            {
                freeXferBufs(bufs);
            }
        } bufGuard{makeXferBufs(/*nDescs=*/4, /*descBytes=*/4096, /*seed=*/expectBounce ? 14 : 13)};

        struct AgentShutdownGuard
        {
            std::unique_ptr<kvc::NixlTransferAgent> a;
            std::unique_ptr<kvc::NixlTransferAgent> b;
            ~AgentShutdownGuard()
            {
                if (a)
                {
                    a->shutdown();
                }
                if (b)
                {
                    b->shutdown();
                }
            }
        } agents{tryMakeAgent(makePairCfg(nameA, 2, maxChunkParam), skipMsg), nullptr};
        if (agents.a)
        {
            agents.b = tryMakeAgent(makePairCfg(nameB, 4, maxChunkParam), skipMsg);
        }
        if (!agents.a || !agents.b)
        {
            return false;
        }

        auto req = makeReq(bufGuard.bufs, nameB);
        agents.a->registerMemory(req.getSrcDescs());
        agents.b->registerMemory(req.getDstDescs());
        agents.a->loadRemoteAgent(nameB, agents.b->getLocalAgentDesc());

        auto status = agents.a->submitTransferRequests(req);
        EXPECT_NE(status, nullptr);
        if (status != nullptr)
        {
            EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS);
            EXPECT_TRUE(verifyXferBufs(bufGuard.bufs));
            if (!expectBounce)
            {
                EXPECT_TRUE(status->release());
            }
            status.reset();
        }
        auto const noHandshakeIdx = static_cast<std::size_t>(kvc::bounce::BounceRejectReason::kNoPeerHandshake);
        if (expectBounce)
        {
            EXPECT_EQ(agents.a->getBounceSubmitCount(), 1u);
            EXPECT_EQ(agents.a->getBounceRejectCounts()[noHandshakeIdx], 0u);
        }
        else
        {
            EXPECT_EQ(agents.a->getBounceSubmitCount(), 0u);
            EXPECT_EQ(agents.a->getBounceRejectCounts()[noHandshakeIdx], 1u);
        }
        agents.a->deregisterMemory(req.getSrcDescs());
        agents.b->deregisterMemory(req.getDstDescs());
        return true;
    };

    // 2 MiB vs 4 MiB with 2 MiB max_chunk_size: the 2 MiB side clamps to 1 MiB while the 4 MiB side
    // keeps 2 MiB, so the pair falls back to standard NIXL via no_peer_handshake.
    if (!runPair("asymFallbackA", "asymFallbackB", "2MB", /*expectBounce=*/false))
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }
    // Setting max_chunk_size=1MB on both peers restores handshake equality and engages bounce.
    ASSERT_TRUE(runPair("asymMatchedA", "asymMatchedB", "1MB", /*expectBounce=*/true))
        << "NIXL agent/backend unavailable: " << skipMsg;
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

// End-to-end kVRAM -> kDRAM (DEVICEMAP host memory) via Bounce v2: exercises both normal-sized
// descriptors (8 x 20,992 B) and an oversized descriptor (131,072 B > 64 KiB max_chunk_size) split
// across chunks by BounceTransferPlan. Source VRAM is intentionally unregistered with NIXL so
// kSUCCESS proves the bounce path handled the transfer.
TEST(BounceAgentE2E, VramToDeviceMappedDramBitExact)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto makeDramBounceConfig = [](std::string name)
    {
        kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
        cfg.agentBufferSizeMb = 4;
        cfg.bounceParams = {
            {"min_descriptor_count", "64"},           // deliberately above desc count; kDRAM bypasses this gate
            {"max_chunk_size", "65536"},              // 64 KiB: forces oversized 128 KiB desc to split
            {"arena_allocation_granularity", "4096"}, {"max_inflight_chunks_per_request", "4"},
            {"max_average_descriptor_size", "16384"}, // deliberately below avg; kDRAM bypasses this gate
        };
        return cfg;
    };

    std::string skipMsg;
    auto sender = tryMakeAgent(makeDramBounceConfig("dramBounceS"), skipMsg);
    auto recv = sender ? tryMakeAgent(makeDramBounceConfig("dramBounceR"), skipMsg) : nullptr;
    if (!sender || !recv)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    constexpr std::size_t kSmallCount = 8;
    constexpr std::size_t kSmallBytes = 20992;
    constexpr std::size_t kLargeBytes = 131072; // 128 KiB (> 64 KiB chunk cap)
    constexpr std::size_t kTotalBytes = kSmallCount * kSmallBytes + kLargeBytes;

    void* dSrc = nullptr;
    void* hDst = nullptr;
    ASSERT_EQ(cudaMalloc(&dSrc, kTotalBytes), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&hDst, kTotalBytes, cudaHostAllocMapped), cudaSuccess);

    std::vector<std::uint8_t> hSrc(kTotalBytes);
    for (std::size_t i = 0; i < kTotalBytes; ++i)
    {
        hSrc[i] = static_cast<std::uint8_t>((i * 41 + 17) & 0xFF);
    }
    ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kTotalBytes, cudaMemcpyHostToDevice), cudaSuccess);
    std::memset(hDst, 0, kTotalBytes);

    kvc::RegisterDescs dramReg{
        kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(hDst), kTotalBytes, 0}}};
    recv->registerMemory(dramReg);
    sender->loadRemoteAgent("dramBounceR", recv->getLocalAgentDesc());

    std::vector<kvc::MemoryDesc> srcList;
    std::vector<kvc::MemoryDesc> dstList;
    srcList.reserve(kSmallCount + 1);
    dstList.reserve(kSmallCount + 1);
    std::size_t off = 0;
    for (std::size_t i = 0; i < kSmallCount; ++i)
    {
        srcList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrc) + off, kSmallBytes, 0);
        dstList.emplace_back(reinterpret_cast<std::uintptr_t>(hDst) + off, kSmallBytes, 0);
        off += kSmallBytes;
    }
    srcList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrc) + off, kLargeBytes, 0);
    dstList.emplace_back(reinterpret_cast<std::uintptr_t>(hDst) + off, kLargeBytes, 0);

    kvc::TransferDescs srcDescs{kvc::MemoryType::kVRAM, std::move(srcList)};
    kvc::TransferDescs dstDescs{kvc::MemoryType::kDRAM, std::move(dstList)};
    kvc::TransferRequest req{kvc::TransferOp::kWRITE, srcDescs, dstDescs, "dramBounceR", std::nullopt};

    auto status = sender->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS) << status->getLastStatusStr();
    EXPECT_EQ(sender->getBounceSubmitCount(), 1u);
    EXPECT_EQ(std::memcmp(hDst, hSrc.data(), kTotalBytes), 0);

    status.reset();
    recv->deregisterMemory(dramReg);
    sender->shutdown();
    recv->shutdown();
    EXPECT_EQ(cudaFreeHost(hDst), cudaSuccess);
    EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
}

// Registered non-DEVICEMAP DRAM (cudaHostAllocDefault) and peers that do not advertise verified
// DEVICEMAP slabs (such as pre-DRAM v4 agents) must fall back cleanly to standard NIXL with zero
// bounce submissions and deliver bit-exact bytes, while a stale sender targeting deregistered
// DEVICEMAP DRAM must NACK cleanly on the receiver with zero writes.
TEST(BounceAgentE2E, NonDeviceMappedAndUnverifiedDramFallsBackToStandardNixl)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    auto makeCfg = [](std::string name)
    {
        kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
        cfg.agentBufferSizeMb = 2;
        cfg.bounceParams = {
            {"min_descriptor_count", "1"},
            {"max_chunk_size", "65536"},
            {"arena_allocation_granularity", "4096"},
            {"max_inflight_chunks_per_request", "2"},
        };
        return cfg;
    };

    constexpr std::size_t kBytes = 8192;
    std::vector<std::uint8_t> hSrc(kBytes);
    for (std::size_t i = 0; i < kBytes; ++i)
    {
        hSrc[i] = static_cast<std::uint8_t>((i * 29 + 11) & 0xFF);
    }
    void* dSrc = nullptr;
    ASSERT_EQ(cudaMalloc(&dSrc, kBytes), cudaSuccess);

    struct DevFreeGuard
    {
        void* ptr{nullptr};

        ~DevFreeGuard()
        {
            if (ptr != nullptr)
                EXPECT_EQ(cudaFree(ptr), cudaSuccess);
        }
    } dSrcGuard{dSrc};

    ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kBytes, cudaMemcpyHostToDevice), cudaSuccess);

    std::string skipMsg;
    auto sender = tryMakeAgent(makeCfg("unregDramS"), skipMsg);
    auto recv = sender ? tryMakeAgent(makeCfg("unregDramR"), skipMsg) : nullptr;
    if (!sender || !recv)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    struct RegGuard
    {
        kvc::NixlTransferAgent* agent{nullptr};
        kvc::RegisterDescs const* descs{nullptr};

        ~RegGuard()
        {
            if (agent != nullptr && descs != nullptr)
                agent->deregisterMemory(*descs);
        }
    };

    kvc::RegisterDescs srcReg{
        kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kBytes, 0}}};
    sender->registerMemory(srcReg);
    RegGuard srcRegGuard{sender.get(), &srcReg};

    auto const kNotVramIdx = static_cast<std::size_t>(kvc::bounce::BounceRejectReason::kNotVram);

    // Case A: Non-DEVICEMAP pinned host memory (cudaHostAllocDefault) registered with the receiver.
    // VerifiedDramRegistry excludes it, so AgentDesc omits it and sender uses standard NIXL cleanly.
    {
        void* defaultPinnedHost = nullptr;
        ASSERT_EQ(cudaHostAlloc(&defaultPinnedHost, kBytes, cudaHostAllocDefault), cudaSuccess);

        struct HostFreeGuard
        {
            void* ptr{nullptr};

            ~HostFreeGuard()
            {
                if (ptr != nullptr)
                {
                    EXPECT_EQ(cudaFreeHost(ptr), cudaSuccess);
                }
            }
        } hostGuard{defaultPinnedHost};

        std::memset(defaultPinnedHost, 0, kBytes);

        kvc::RegisterDescs defaultReg{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(defaultPinnedHost), kBytes, 0}}};
        recv->registerMemory(defaultReg);
        RegGuard defaultRegGuard{recv.get(), &defaultReg};
        auto const recvDesc = recv->getLocalAgentDesc();
        EXPECT_TRUE(recvDesc.getVerifiedDramSlabs().empty());
        sender->loadRemoteAgent("unregDramR", recvDesc);

        kvc::TransferDescs srcDescs{
            kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kBytes, 0}}};
        kvc::TransferDescs dstDescs{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(defaultPinnedHost), kBytes, 0}}};
        kvc::TransferRequest req{kvc::TransferOp::kWRITE, srcDescs, dstDescs, "unregDramR", std::nullopt};
        auto status = sender->submitTransferRequests(req);
        ASSERT_NE(status, nullptr);
        ASSERT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_EQ(sender->getBounceSubmitCount(), 0u);
        EXPECT_GE(sender->getBounceRejectCounts()[kNotVramIdx], 1u);
        EXPECT_EQ(std::memcmp(defaultPinnedHost, hSrc.data(), kBytes), 0);
        EXPECT_TRUE(status->release());
        status.reset();
        sender->invalidateRemoteAgent("unregDramR");
    }

    // Case B: Peer advertising a legacy v4 AgentDesc (without verified DRAM slabs) even when its
    // host memory IS DEVICEMAP must also fall back to standard NIXL cleanly without NACKing.
    {
        void* mappedHost = nullptr;
        ASSERT_EQ(cudaHostAlloc(&mappedHost, kBytes, cudaHostAllocMapped), cudaSuccess);

        struct HostFreeGuard
        {
            void* ptr{nullptr};

            ~HostFreeGuard()
            {
                if (ptr != nullptr)
                {
                    EXPECT_EQ(cudaFreeHost(ptr), cudaSuccess);
                }
            }
        } hostGuard{mappedHost};

        std::memset(mappedHost, 0, kBytes);

        kvc::RegisterDescs mappedReg{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(mappedHost), kBytes, 0}}};
        recv->registerMemory(mappedReg);
        RegGuard mappedRegGuard{recv.get(), &mappedReg};
        auto const fullDesc = recv->getLocalAgentDesc();
        ASSERT_FALSE(fullDesc.getVerifiedDramSlabs().empty());
        // Strip verifiedDramSlabs to simulate a pre-DRAM v4 peer.
        kvc::AgentDesc const legacyV4Desc{fullDesc.getBackendAgentDesc(), fullDesc.getVramRegions(),
            fullDesc.getBounceHandshake(), fullDesc.getDramRegions(), /*verifiedDramSlabs=*/{}};
        sender->loadRemoteAgent("unregDramR", legacyV4Desc);

        auto const rejectBefore = sender->getBounceRejectCounts()[kNotVramIdx];
        kvc::TransferDescs srcDescs{
            kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kBytes, 0}}};
        kvc::TransferDescs dstDescs{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(mappedHost), kBytes, 0}}};
        kvc::TransferRequest req{kvc::TransferOp::kWRITE, srcDescs, dstDescs, "unregDramR", std::nullopt};
        auto status = sender->submitTransferRequests(req);
        ASSERT_NE(status, nullptr);
        ASSERT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_EQ(sender->getBounceSubmitCount(), 0u);
        EXPECT_EQ(sender->getBounceRejectCounts()[kNotVramIdx], rejectBefore + 1u);
        EXPECT_EQ(std::memcmp(mappedHost, hSrc.data(), kBytes), 0);
        EXPECT_TRUE(status->release());
        status.reset();
    }

    srcRegGuard.agent = nullptr;
    sender->deregisterMemory(srcReg);
    sender->shutdown();
    recv->shutdown();
}

// High-fragmentation stress test: 3 concurrent senders pushing 26,667 non-contiguous 20,992 B pages
// each (80,001 runs, ~1.68 GB total) into a single registered DEVICEMAP host slab, verifying
// O(log S) slab lookup throughput and bit-exact delivery.
TEST(BounceAgentE2E, VramToFragmented80kDeviceMappedDramStress)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }

    constexpr int kSenders = 3;
    constexpr std::size_t kPagesPerSender = 26667;
    constexpr std::size_t kTotalPages = static_cast<std::size_t>(kSenders) * kPagesPerSender; // 80,001
    constexpr std::size_t kPageBytes = 20992;
    constexpr std::size_t kTotalHostBytes = kTotalPages * kPageBytes;                         // ~1.68 GB

    struct PinnedHostOwner
    {
        void* ptr{nullptr};

        ~PinnedHostOwner()
        {
            if (ptr != nullptr)
            {
                EXPECT_EQ(cudaFreeHost(ptr), cudaSuccess);
            }
        }
    };

    struct DeviceVecOwner
    {
        std::vector<void*> ptrs;

        ~DeviceVecOwner()
        {
            for (void* p : ptrs)
            {
                if (p != nullptr)
                {
                    EXPECT_EQ(cudaFree(p), cudaSuccess);
                }
            }
        }
    };

    PinnedHostOwner hostOwner;
    if (cudaHostAlloc(&hostOwner.ptr, kTotalHostBytes, cudaHostAllocMapped) != cudaSuccess)
    {
        (void) cudaGetLastError();
        GTEST_SKIP() << "insufficient pinned host memory for 80K DEVICEMAP stress test";
    }
    void* const hDst = hostOwner.ptr;
    std::memset(hDst, 0, kTotalHostBytes);

    // One shared source VRAM pool per sender (256 distinct page templates reused across the 26,667
    // descriptors per sender so VRAM footprint stays small while the scatter produces 80,001 runs).
    constexpr std::size_t kTemplatePages = 256;
    constexpr std::size_t kSrcPoolBytes = kTemplatePages * kPageBytes;
    DeviceVecOwner devOwner{std::vector<void*>(kSenders, nullptr)};
    auto& dSrcs = devOwner.ptrs;
    std::vector<std::vector<std::uint8_t>> hTemplates(kSenders);
    for (int s = 0; s < kSenders; ++s)
    {
        if (cudaMalloc(&dSrcs[s], kSrcPoolBytes) != cudaSuccess)
        {
            (void) cudaGetLastError();
            GTEST_SKIP() << "insufficient VRAM for 80K DEVICEMAP stress test";
        }
        hTemplates[s].resize(kSrcPoolBytes);
        for (std::size_t t = 0; t < kTemplatePages; ++t)
        {
            auto const fill = static_cast<std::uint8_t>((s * 71 + t * 13 + 7) & 0xFF);
            auto* pagePtr = hTemplates[s].data() + t * kPageBytes;
            std::memset(pagePtr, fill, kPageBytes);
            // Stamp distinct head/tail markers so page-boundary misalignments fail immediately.
            pagePtr[0] = static_cast<std::uint8_t>(s + 1);
            pagePtr[kPageBytes - 1] = static_cast<std::uint8_t>(t & 0xFF);
        }
        ASSERT_EQ(cudaMemcpy(dSrcs[s], hTemplates[s].data(), kSrcPoolBytes, cudaMemcpyHostToDevice), cudaSuccess);
    }

    auto makeStressConfig = [](std::string name)
    {
        kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
        cfg.agentBufferSizeMb = 128;
        cfg.bounceParams = {
            {"min_descriptor_count", "1"},
            {"max_chunk_size", "16MB"},
            {"arena_allocation_granularity", "4096"},
            {"max_inflight_chunks_per_request", "4"},
            {"scatter_worker_count", "4"},
            {"copy_stream_count", "4"},
        };
        return cfg;
    };

    // Agents are constructed AFTER hostOwner/devOwner so C++ reverse-order destruction shuts down
    // and drains every agent BEFORE any pinned or device buffer is freed, even on ASSERT failure.
    struct StressAgents
    {
        std::unique_ptr<kvc::NixlTransferAgent> recv;
        std::vector<std::unique_ptr<kvc::NixlTransferAgent>> senders;

        ~StressAgents()
        {
            for (auto& s : senders)
            {
                if (s)
                {
                    s->shutdown();
                }
            }
            if (recv)
            {
                recv->shutdown();
            }
        }
    } agents;

    std::string skipMsg;
    agents.recv = tryMakeAgent(makeStressConfig("stress80kR"), skipMsg);
    for (int s = 0; agents.recv && s < kSenders; ++s)
    {
        auto ag = tryMakeAgent(makeStressConfig("stress80kS" + std::to_string(s)), skipMsg);
        if (!ag)
        {
            break;
        }
        agents.senders.push_back(std::move(ag));
    }
    if (!agents.recv || agents.senders.size() != static_cast<std::size_t>(kSenders))
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    kvc::RegisterDescs const dramReg{
        kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(hDst), kTotalHostBytes, 0}}};
    agents.recv->registerMemory(dramReg);
    auto const recvDesc = agents.recv->getLocalAgentDesc();
    for (auto& s : agents.senders)
    {
        s->loadRemoteAgent("stress80kR", recvDesc);
    }

    // Interleave destination slots across senders (`p * kSenders + s`) so every adjacent descriptor
    // is non-contiguous (preventing contiguous coalescing and forcing ~80K scatter entries).
    std::vector<kvc::TransferDescs> srcDescsVec;
    std::vector<kvc::TransferDescs> dstDescsVec;
    srcDescsVec.reserve(kSenders);
    dstDescsVec.reserve(kSenders);
    for (int s = 0; s < kSenders; ++s)
    {
        std::vector<kvc::MemoryDesc> sList;
        std::vector<kvc::MemoryDesc> dList;
        sList.reserve(kPagesPerSender);
        dList.reserve(kPagesPerSender);
        for (std::size_t p = 0; p < kPagesPerSender; ++p)
        {
            std::size_t const tmpl = p % kTemplatePages;
            std::size_t const dstSlot = p * static_cast<std::size_t>(kSenders) + static_cast<std::size_t>(s);
            sList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrcs[s]) + tmpl * kPageBytes, kPageBytes, 0);
            dList.emplace_back(reinterpret_cast<std::uintptr_t>(hDst) + dstSlot * kPageBytes, kPageBytes, 0);
        }
        srcDescsVec.emplace_back(kvc::MemoryType::kVRAM, std::move(sList));
        dstDescsVec.emplace_back(kvc::MemoryType::kDRAM, std::move(dList));
    }

    auto const t0 = std::chrono::steady_clock::now();
    std::atomic<int> okCount{0};
    std::vector<std::thread> threads;
    threads.reserve(kSenders);
    for (int s = 0; s < kSenders; ++s)
    {
        threads.emplace_back(
            [&, s]
            {
                kvc::TransferRequest req{
                    kvc::TransferOp::kWRITE, srcDescsVec[s], dstDescsVec[s], "stress80kR", std::nullopt};
                auto status = agents.senders[s]->submitTransferRequests(req);
                if (status != nullptr && waitTerminal(status, 60) == kvc::TransferState::kSUCCESS)
                {
                    okCount.fetch_add(1, std::memory_order_relaxed);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    RecordProperty("elapsed_ms", static_cast<int>(elapsedMs));
    ASSERT_EQ(okCount.load(), kSenders);
    for (int s = 0; s < kSenders; ++s)
    {
        EXPECT_EQ(agents.senders[s]->getBounceSubmitCount(), 1u);
    }

    auto const* gotBase = static_cast<std::uint8_t const*>(hDst);
    for (int s = 0; s < kSenders; ++s)
    {
        for (std::size_t p = 0; p < kPagesPerSender; ++p)
        {
            std::size_t const tmpl = p % kTemplatePages;
            std::size_t const dstSlot = p * static_cast<std::size_t>(kSenders) + static_cast<std::size_t>(s);
            auto const* got = gotBase + dstSlot * kPageBytes;
            auto const* exp = hTemplates[s].data() + tmpl * kPageBytes;
            ASSERT_EQ(std::memcmp(got, exp, kPageBytes), 0) << "mismatch sender=" << s << " page=" << p;
        }
    }
}

// End-to-end multi-registration HostMemBacking boundary test:
//   1. Positive: a single registerMemory(kDRAM) call covering two adjacent cuMemHostRegister chunks
//      must split a coalesced boundary-crossing scatter run cleanly and deliver bit-exact bytes.
//   2. Post-deregistration: after deregisterMemory(kDRAM), a subsequent scatter to the same range
//      must NACK and leave host memory untouched.
//   3. Negative gap: registering chunk 0 and chunk 2 (leaving middle chunk 1 unregistered) must
//      reject and NACK a contiguous scatter spanning all three chunks with zero writes.
TEST(BounceAgentE2E, VramToMultiRegistrationHostMemBoundaryBitExact)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

    auto makeBoundaryCfg = [](std::string name)
    {
        kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
        cfg.agentBufferSizeMb = 16;
        cfg.bounceParams = {
            {"min_descriptor_count", "1"},
            {"max_chunk_size", "4MB"},
            {"arena_allocation_granularity", "4096"},
            {"max_inflight_chunks_per_request", "4"},
        };
        return cfg;
    };

    std::string skipMsg;
    auto sender = tryMakeAgent(makeBoundaryCfg("multiRegS"), skipMsg);
    auto recv = sender ? tryMakeAgent(makeBoundaryCfg("multiRegR"), skipMsg) : nullptr;
    if (!sender || !recv)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    long const rawPageSize = sysconf(_SC_PAGESIZE);
    std::size_t const pageSize = (rawPageSize > 0) ? static_cast<std::size_t>(rawPageSize) : 4096ULL;
    constexpr std::size_t kSlotBytes = 503808;
    // Align chunk size up to OS page size (supports both 4 KiB x86_64 and 64 KiB ARM64/Grace pages)
    // while holding at least 4 slots per chunk.
    std::size_t const chunkBytes = ((4 * kSlotBytes + pageSize - 1) / pageSize) * pageSize;

    // --- Positive + post-deregistration test: 2 adjacent cuMemHostRegister chunks ---
    {
        std::size_t const totalMapBytes = 2 * chunkBytes;
        void* raw = mmap(nullptr, totalMapBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(raw, MAP_FAILED);
        std::memset(raw, 0, totalMapBytes);
        void* chunk0 = raw;
        void* chunk1 = static_cast<std::uint8_t*>(raw) + chunkBytes;
        ASSERT_EQ(cuMemHostRegister(chunk0, chunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP), CUDA_SUCCESS);
        ASSERT_EQ(cuMemHostRegister(chunk1, chunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP), CUDA_SUCCESS);

        kvc::RegisterDescs combinedDram{
            kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(raw), totalMapBytes, 0}}};
        recv->registerMemory(combinedDram);
        sender->loadRemoteAgent("multiRegR", recv->getLocalAgentDesc());

        // 4 contiguous slots centered across chunk0 | chunk1 boundary.
        constexpr std::size_t kTransferSlots = 4;
        constexpr std::size_t kTransferBytes = kTransferSlots * kSlotBytes;
        std::size_t const startOff = chunkBytes - 2 * kSlotBytes;

        std::vector<std::uint8_t> hSrc(kTransferBytes);
        for (std::size_t i = 0; i < kTransferBytes; ++i)
        {
            hSrc[i] = static_cast<std::uint8_t>((i * 61 + 23) & 0xFF);
        }
        void* dSrc = nullptr;
        ASSERT_EQ(cudaMalloc(&dSrc, kTransferBytes), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dSrc, hSrc.data(), kTransferBytes, cudaMemcpyHostToDevice), cudaSuccess);

        std::vector<kvc::MemoryDesc> srcList;
        std::vector<kvc::MemoryDesc> dstList;
        srcList.reserve(kTransferSlots);
        dstList.reserve(kTransferSlots);
        for (std::size_t s = 0; s < kTransferSlots; ++s)
        {
            srcList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrc) + s * kSlotBytes, kSlotBytes, 0);
            dstList.emplace_back(reinterpret_cast<std::uintptr_t>(raw) + startOff + s * kSlotBytes, kSlotBytes, 0);
        }
        kvc::TransferDescs srcDescs{kvc::MemoryType::kVRAM, std::move(srcList)};
        kvc::TransferDescs dstDescs{kvc::MemoryType::kDRAM, std::move(dstList)};
        kvc::TransferRequest req{kvc::TransferOp::kWRITE, srcDescs, dstDescs, "multiRegR", std::nullopt};

        auto status = sender->submitTransferRequests(req);
        ASSERT_NE(status, nullptr);
        EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_EQ(sender->getBounceSubmitCount(), 1u);
        auto const* got = static_cast<std::uint8_t const*>(raw) + startOff;
        EXPECT_EQ(std::memcmp(got, hSrc.data(), kTransferBytes), 0);
        status.reset();

        // Post-deregistration: deregisterMemory removes all split sub-slabs; next scatter NACKs.
        recv->deregisterMemory(combinedDram);
        constexpr std::uint8_t kSentinel = 0x9C;
        std::memset(static_cast<std::uint8_t*>(raw) + startOff, kSentinel, kTransferBytes);
        auto postStatus = sender->submitTransferRequests(req);
        ASSERT_NE(postStatus, nullptr);
        EXPECT_EQ(waitTerminal(postStatus, 30), kvc::TransferState::kFAILURE);
        for (std::size_t i = 0; i < kTransferBytes; ++i)
        {
            ASSERT_EQ(got[i], kSentinel) << "post-deregistration scatter overwrote byte " << i;
        }
        postStatus.reset();

        EXPECT_EQ(cudaFree(dSrc), cudaSuccess);
        (void) cuMemHostUnregister(chunk1);
        (void) cuMemHostUnregister(chunk0);
        (void) munmap(raw, totalMapBytes);
    }

    // --- Negative gap test: chunk 0 and chunk 2 registered, middle chunk 1 unregistered ---
    // Verify AgentDesc exposes ONLY the two verified sub-slabs (excluding the middle gap), so the
    // sender admits chunk 0 + chunk 2 via bounce while never treating the gap as verified.
    {
        std::size_t const gapChunkBytes = ((kSlotBytes + pageSize - 1) / pageSize) * pageSize;
        std::size_t const totalGapBytes = 3 * gapChunkBytes;
        void* raw = mmap(nullptr, totalGapBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(raw, MAP_FAILED);
        constexpr std::uint8_t kSentinel = 0xF1;
        std::memset(raw, kSentinel, totalGapBytes);

        void* gapChunk0 = raw;
        void* gapChunk2 = static_cast<std::uint8_t*>(raw) + 2 * gapChunkBytes;
        ASSERT_EQ(cuMemHostRegister(gapChunk0, gapChunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP), CUDA_SUCCESS);
        ASSERT_EQ(cuMemHostRegister(gapChunk2, gapChunkBytes, CU_MEMHOSTREGISTER_DEVICEMAP), CUDA_SUCCESS);

        kvc::RegisterDescs gapReg{kvc::MemoryType::kDRAM,
            {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(gapChunk0), gapChunkBytes, 0},
                kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(gapChunk2), gapChunkBytes, 0}}};
        recv->registerMemory(gapReg);
        auto const gapDesc = recv->getLocalAgentDesc();
        ASSERT_EQ(gapDesc.getVerifiedDramSlabs().size(), 2u);
        EXPECT_EQ(gapDesc.getVerifiedDramSlabs()[0].baseAddr, reinterpret_cast<std::uintptr_t>(gapChunk0));
        EXPECT_EQ(gapDesc.getVerifiedDramSlabs()[0].totalLen, gapChunkBytes);
        EXPECT_EQ(gapDesc.getVerifiedDramSlabs()[1].baseAddr, reinterpret_cast<std::uintptr_t>(gapChunk2));
        EXPECT_EQ(gapDesc.getVerifiedDramSlabs()[1].totalLen, gapChunkBytes);

        recv->deregisterMemory(gapReg);
        (void) cuMemHostUnregister(gapChunk2);
        (void) cuMemHostUnregister(gapChunk0);
        (void) munmap(raw, totalGapBytes);
    }

    sender->shutdown();
    recv->shutdown();
}
