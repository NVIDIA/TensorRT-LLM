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

#pragma once

// Shared helpers for the bounce v2 tests that drive the FULL pipeline over REAL NIXL RDMA: a "node"
// is a complete agent stack (NixlTransferAgent as the data plane + arena + exec + zmq control
// channel + BounceTransport), plus seeded device buffers and a byte-exact verifier. Used by
// bounceTransportTest, bounceTransportFailureTest, and bounceAgentE2ETest so they share one NIXL
// setup (no per-file copy, and no LocalCopy loopback fake — the data plane is always real NIXL).

#include "bounceTestUtils.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceArena.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceConfig.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceTransport.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ExecPool.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ZmqControlChannel.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"

#include <gtest/gtest.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace bounce_test
{

namespace b = tensorrt_llm::executor::kv_cache::bounce;
namespace kvc = tensorrt_llm::executor::kv_cache;

// A `seed`-distinct byte pattern so concurrent transfers can't masquerade as each other.
inline unsigned char patSeed(std::uint32_t seed, std::size_t d, std::size_t i)
{
    return static_cast<unsigned char>((seed * 131 + d * 191 + i * 23 + 5) & 0xFF);
}

// makeNode builds every node on this device.
constexpr int kNodeDevice = 0;

// One transfer's src (gather source) + dst (scatter target) device buffers + descriptor lists.
// makeXferBufs registers neither src nor dst. A bounce scatter writes only VRAM registered with the
// receiving agent, so register dst (registerDst or ScopedRegistration) before a transfer that
// should succeed.
struct XferBufs
{
    void* src{nullptr};
    void* dst{nullptr};
    std::uint32_t nDescs{};
    std::uint32_t descBytes{};
    std::uint32_t seed{};
    std::vector<std::uint64_t> off;
    std::uint64_t total{};
    kvc::TransferDescs srcDescs{kvc::MemoryType::kVRAM, {}};
    kvc::TransferDescs dstDescs{kvc::MemoryType::kVRAM, {}};
    kvc::NixlTransferAgent* dstAgent{nullptr}; // the agent dst is registered with, if any
};

// `bytes` at `ptr` as one VRAM registration on `deviceId`.
inline kvc::RegisterDescs vramRegion(void* ptr, std::size_t bytes, std::uint32_t deviceId = kNodeDevice)
{
    return kvc::RegisterDescs{kvc::MemoryType::kVRAM, {kvc::MemoryDesc{ptr, bytes, deviceId}}};
}

// Register x.dst with the receiving agent, as the KV cache registers its pools. freeXferBufs
// deregisters it, so free the buffers before the agent shuts down.
inline void registerDst(kvc::NixlTransferAgent& agent, XferBufs& x)
{
    agent.registerMemory(vramRegion(x.dst, x.total));
    x.dstAgent = &agent;
}

// A zero-filled device allocation that is freed on destruction; get() is nullptr when the allocation or
// the zero fill failed. Declare it before any registration of it, so the registration is dropped first.
class DeviceBuffer
{
public:
    explicit DeviceBuffer(std::size_t bytes)
    {
        if (cudaMalloc(&mPtr, bytes) != cudaSuccess || cudaMemset(mPtr, 0, bytes) != cudaSuccess)
        {
            cudaFree(mPtr);
            mPtr = nullptr;
        }
    }

    ~DeviceBuffer()
    {
        if (mPtr != nullptr)
        {
            cudaFree(mPtr);
        }
    }

    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;

    [[nodiscard]] void* get() const
    {
        return mPtr;
    }

private:
    void* mPtr{nullptr};
};

// Registers `descs` with `agent` for the guard's lifetime. Declare it after the node that owns the
// agent, so it deregisters while the agent is still up.
class ScopedRegistration
{
public:
    ScopedRegistration(kvc::NixlTransferAgent& agent, kvc::RegisterDescs descs)
        : mTransferAgent(agent)
        , mRegion(std::move(descs))
    {
        mTransferAgent.registerMemory(mRegion);
    }

    ScopedRegistration(kvc::NixlTransferAgent& agent, void* ptr, std::size_t bytes)
        : ScopedRegistration(agent, vramRegion(ptr, bytes))
    {
    }

    ~ScopedRegistration()
    {
        mTransferAgent.deregisterMemory(mRegion);
    }

    ScopedRegistration(ScopedRegistration const&) = delete;
    ScopedRegistration& operator=(ScopedRegistration const&) = delete;

private:
    kvc::NixlTransferAgent& mTransferAgent;
    kvc::RegisterDescs mRegion;
};

inline XferBufs makeXferBufs(std::uint32_t nDescs, std::uint32_t descBytes, std::uint32_t seed)
{
    XferBufs x;
    x.nDescs = nDescs;
    x.descBytes = descBytes;
    x.seed = seed;
    x.off.resize(nDescs);
    std::uint64_t cur = 0;
    for (std::uint32_t i = 0; i < nDescs; ++i)
    {
        x.off[i] = cur;
        cur = alignUp(cur + descBytes, 256);
    }
    x.total = cur;
    EXPECT_EQ(cudaMalloc(&x.src, x.total), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&x.dst, x.total), cudaSuccess);
    std::vector<unsigned char> h(x.total, 0);
    for (std::uint32_t i = 0; i < nDescs; ++i)
    {
        for (std::uint32_t j = 0; j < descBytes; ++j)
        {
            h[x.off[i] + j] = patSeed(seed, i, j);
        }
    }
    EXPECT_EQ(cudaMemcpy(x.src, h.data(), x.total, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemset(x.dst, 0, x.total), cudaSuccess);
    auto a2 = [](void* p, std::uint64_t o) { return reinterpret_cast<std::uintptr_t>(static_cast<char*>(p) + o); };
    std::vector<kvc::MemoryDesc> sd;
    std::vector<kvc::MemoryDesc> dd;
    for (std::uint32_t i = 0; i < nDescs; ++i)
    {
        sd.emplace_back(a2(x.src, x.off[i]), descBytes, 0);
        dd.emplace_back(a2(x.dst, x.off[i]), descBytes, 0);
    }
    x.srcDescs = kvc::TransferDescs{kvc::MemoryType::kVRAM, std::move(sd)};
    x.dstDescs = kvc::TransferDescs{kvc::MemoryType::kVRAM, std::move(dd)};
    return x;
}

inline bool verifyXferBufs(XferBufs const& x)
{
    std::vector<unsigned char> got(x.total, 0xEE);
    if (cudaMemcpy(got.data(), x.dst, x.total, cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        return false;
    }
    for (std::uint32_t i = 0; i < x.nDescs; ++i)
    {
        for (std::uint32_t j = 0; j < x.descBytes; ++j)
        {
            if (got[x.off[i] + j] != patSeed(x.seed, i, j))
            {
                return false;
            }
        }
    }
    return true;
}

/// Whether no byte of dst was written since makeXferBufs zero-filled it.
inline bool dstUntouched(XferBufs const& x)
{
    std::vector<unsigned char> got(x.total, 0xEE);
    if (cudaMemcpy(got.data(), x.dst, x.total, cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        return false;
    }
    return std::all_of(got.begin(), got.end(), [](unsigned char byte) { return byte == 0; });
}

inline void freeXferBufs(XferBufs& x)
{
    if (x.dstAgent)
    {
        x.dstAgent->deregisterMemory(vramRegion(x.dst, x.total));
        x.dstAgent = nullptr;
    }
    if (x.src)
    {
        cudaFree(x.src);
        x.src = nullptr;
    }
    if (x.dst)
    {
        cudaFree(x.dst);
        x.dst = nullptr;
    }
}

// One bounce node = a full agent stack (agent + arena + exec + control channel + transport). The
// data plane is the agent itself (postXferRequest / registerRegionImpl); `agent` may be a test
// subclass of NixlTransferAgent that overrides postXferRequest to inject transfer faults.
struct Node
{
    std::string name;
    std::unique_ptr<kvc::NixlTransferAgent> agent;
    std::unique_ptr<b::BounceArena> arena;
    std::unique_ptr<b::ExecPool> exec;
    std::unique_ptr<b::ZmqControlChannel> ch;
    std::unique_ptr<b::BounceTransport> tx;

    ~Node()
    {
        tx.reset(); // join the transport threads before the arena/agent go away
        if (agent && arena)
        {
            agent->deregisterRegionImpl(arena->base(), arena->bytes(), kNodeDevice);
        }
    }
};

// Builds the NixlTransferAgent of a node; makeNode's `makeAgent` substitutes a subclass with it.
using AgentFactory = std::function<std::unique_ptr<kvc::NixlTransferAgent>(kvc::BaseAgentConfig const&)>;

// Build one full bounce node (agent+arena+exec+channel+transport). Returns nullptr if the NIXL
// agent/backend can't init or the arena can't be registered (caller GTEST_SKIPs). `cfg` supplies
// arenaSizeBytes/arenaAllocationGranularityBytes/maxInflightChunksPerRequest etc., so callers
// control the scheduler/arena sizing. `makeAgent` lets failure tests substitute a fault-injecting
// NixlTransferAgent subclass.
inline std::unique_ptr<Node> makeNode(
    std::string const& name, b::BounceConfig const& cfg, std::size_t maxDescs, AgentFactory const& makeAgent = nullptr)
{
    auto n = std::make_unique<Node>();
    n->name = name;
    try
    {
        kvc::BaseAgentConfig c{name, /*useProgThread=*/true, /*multiThread=*/false, /*useListenThread=*/true};
        n->agent = makeAgent ? makeAgent(c) : std::make_unique<kvc::NixlTransferAgent>(c);
    }
    catch (std::exception const&)
    {
        return nullptr;
    }
    n->arena = std::make_unique<b::BounceArena>(cfg.arenaSizeBytes, kNodeDevice, /*allowFabric=*/false);
    n->exec = std::make_unique<b::ExecPool>(
        cfg.maxInflightChunksPerRequest + 4, maxDescs, kNodeDevice, cfg.useZeroCopyArguments);
    if (!n->agent->registerRegionImpl(n->arena->base(), n->arena->bytes(), kNodeDevice))
    {
        return nullptr;
    }
    n->ch = std::make_unique<b::ZmqControlChannel>(name);
    n->tx = std::make_unique<b::BounceTransport>(
        n->name, cfg, kNodeDevice, n->ch.get(), *n->agent, n->arena.get(), n->exec.get());
    return n;
}

// Bidirectional connect for the white-box harness. Two SEPARATE wirings are needed here because the
// transport under test is hand-built (b::BounceTransport with its own b::ZmqControlChannel) and lives
// OUTSIDE the agent, so loadRemoteAgent cannot wire this standalone transport:
//   - loadRemoteAgent(AgentDesc) exchanges only the NIXL metadata layer (so createXferReq can resolve
//     the remote arena). The connection-info overload would not carry the structured metadata.
//   - registerPeerHandshake() wires the bounce layer (the control route and the peer's receive token)
//     on the standalone transport, as NixlTransferAgent::loadRemoteAgent does for its own transport.
// Returns whether both handshake registrations succeeded.
[[nodiscard]] inline bool wirePair(Node& a, Node& b)
{
    a.agent->loadRemoteAgent(b.name, b.agent->getLocalAgentDesc());
    b.agent->loadRemoteAgent(a.name, a.agent->getLocalAgentDesc());
    return a.tx->registerPeerHandshake(b.name, b.tx->localHandshakeBlob())
        && b.tx->registerPeerHandshake(a.name, a.tx->localHandshakeBlob());
}

// The receive token `node` advertises in its handshake: a WANT, DATA or cancel to it must carry it.
inline b::ReceiveToken receiveTokenOf(Node const& node)
{
    b::BounceHandshake handshake;
    EXPECT_TRUE(b::decodeHandshake(node.tx->localHandshakeBlob(), handshake));
    return handshake.receiveToken;
}

// Make `node` treat a hand-driven channel at `endpoint` as the bounce peer `peer` with receive token
// `receiveToken`: the handshake `node` would accept from a compatible peer.
inline bool registerRawPeer(
    Node& node, std::string const& peer, std::string const& endpoint, b::ReceiveToken const& receiveToken)
{
    b::BounceHandshake handshake;
    EXPECT_TRUE(b::decodeHandshake(node.tx->localHandshakeBlob(), handshake));
    handshake.endpoint = endpoint;
    handshake.receiveToken = receiveToken;
    return node.tx->registerPeerHandshake(peer, b::encodeHandshake(handshake));
}

} // namespace bounce_test
