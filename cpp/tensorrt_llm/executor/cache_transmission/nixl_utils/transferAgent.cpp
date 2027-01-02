/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/ipUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/nvtxUtils.h"
#include "tensorrt_llm/executor/transferAgent.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <nixl_types.h>
#include <numeric>
#include <shared_mutex>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#ifdef TLLM_BOUNCE_V2
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceArena.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceConfig.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceTransport.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ExecPool.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ZmqControlChannel.h"
#include <future>
#endif

namespace tensorrt_llm::executor::kv_cache
{

// ============================================================================
// Bounce v2 integration (opt-in via CacheTransceiverConfig.kv_cache_bounce_size_mb > 0). When disabled,
// transfers remain on the standard NIXL path.
// ============================================================================
#ifdef TLLM_BOUNCE_V2
namespace bounce
{
struct NixlBounceState
{
    BounceConfig cfg;
    int deviceId{};
    NixlTransferAgent* owner{nullptr};       // the agent this state belongs to (owns this state)
    bool arenaRegistered{false};             // arena was NIXL-registered -> dtor must deregister it
    std::unique_ptr<ControlChannel> channel; // ZmqControlChannel
    std::unique_ptr<BounceArena> arena;      // ONE shared buffer: receiver targets + local gather staging
    std::unique_ptr<ExecPool> exec;          // gather/scatter exec contexts (streams/scratch)
    std::atomic<bool> dramSubmitLogged{false};
    // Declared last -> destroyed first: BounceTransport::~ joins its threads (which use the
    // agent/channel/arena/exec) before those are torn down.
    std::unique_ptr<BounceTransport> transport;

    ~NixlBounceState()
    {
        transport.reset(); // join the IO/worker threads before anything they use goes away
        if (owner != nullptr && arenaRegistered && arena)
        {
            // Deregister the arena from NIXL while its memory is still alive (cudaFree follows).
            owner->deregisterRegionImpl(arena->base(), arena->bytes(), deviceId);
        }
    }
};
} // namespace bounce

namespace
{
/// TransferStatus over the bounce transport's completion future (the value Python's wait() reads).
class BounceTransferStatus final : public TransferStatus
{
public:
    explicit BounceTransferStatus(std::shared_future<bounce::BounceResult> fut)
        : mFut(std::move(fut))
    {
    }

    [[nodiscard]] bool isCompleted() const override
    {
        // Success only (TransferStatus contract, mirrors NixlTransferStatus): a failed transfer never
        // reports completed; callers poll wait()/getLastStatusStr for the outcome. get() cannot throw:
        // the promise is only ever resolved with set_value, and every erase/shutdown path resolves it
        // first, so broken_promise is unreachable.
        return mFut.valid() && mFut.wait_for(std::chrono::seconds(0)) == std::future_status::ready
            && mFut.get().state == TransferState::kSUCCESS;
    }

    [[nodiscard]] TransferState wait(int64_t timeoutMs) const override
    {
        if (!mFut.valid())
        {
            return TransferState::kFAILURE;
        }
        if (timeoutMs < 0)
        {
            return mFut.get().state;
        }
        if (mFut.wait_for(std::chrono::milliseconds(timeoutMs)) == std::future_status::ready)
        {
            return mFut.get().state;
        }
        return TransferState::kIN_PROGRESS;
    }

    [[nodiscard]] bool waitForBounceScatterDrain(int64_t timeoutMs) const override
    {
        if (!mFut.valid() || mFut.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        {
            return false;
        }
        auto const& result = mFut.get();
        return result.state == TransferState::kSUCCESS || result.remoteDrained
            || (result.remoteDrain != nullptr
                && result.remoteDrain->result.wait_for(std::chrono::milliseconds(timeoutMs))
                    == std::future_status::ready
                && result.remoteDrain->result.get());
    }

    /// Failure cause recorded by the bounce transport (empty while in flight / on success).
    [[nodiscard]] std::string getLastStatusStr() const override
    {
        if (!mFut.valid() || mFut.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        {
            return {};
        }
        auto const& result = mFut.get();
        return result.reason == bounce::BounceFailReason::kNone ? std::string{} : bounce::toString(result.reason);
    }

private:
    std::shared_future<bounce::BounceResult> mFut;
};
} // namespace

void NixlTransferAgent::maybeInitBounce(
    std::size_t agentBufferSizeMb, std::unordered_map<std::string, std::string> const& bounceParams)
{
    // The size doubles as the on/off switch (CacheTransceiverConfig.kv_cache_bounce_size_mb): 0
    // keeps bounce disabled, >0 enables it at that arena capacity. The expert knobs resolve as
    // agent_bounce_params dict > TRTLLM_NIXL_BOUNCE_* env var > built-in default.
    if (agentBufferSizeMb == 0)
    {
        if (!bounceParams.empty())
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): agent_bounce_params set but the bounce arena size is 0 "
                "(kv_cache_bounce_size_mb 0) -> bounce stays disabled and the params are ignored",
                mName.c_str());
        }
        return;
    }
    auto cfg = bounce::BounceConfig::fromParams(bounceParams, bounce::BounceConfig::fromEnv());
    cfg.arenaSizeBytes = agentBufferSizeMb << 20;
    // A single chunk must fit a fresh arena; otherwise its request cannot make progress before
    // requestTimeoutMs. Clamp the per-chunk cap to the configured arena size first. BounceTransport
    // applies a second clamp to the buddy allocator's smaller usable capacity when necessary.
    if (cfg.maxChunkSizeBytes > cfg.arenaSizeBytes)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): maxChunkSizeBytes (%zu) > arenaSizeBytes (%zu) -> clamping to arena",
            mName.c_str(), cfg.maxChunkSizeBytes, cfg.arenaSizeBytes);
        cfg.maxChunkSizeBytes = cfg.arenaSizeBytes;
    }
    // A chunk's packed size travels in 32-bit wire fields, so it must fit in 32 bits even though the
    // arena (and thus region offsets) may exceed 4 GiB. Clamp rather than abort on a large config.
    if (cfg.maxChunkSizeBytes > std::numeric_limits<std::uint32_t>::max())
    {
        TLLM_LOG_WARNING(
            "NixlTransferAgent(%s): maxChunkSizeBytes (%zu) > 4 GiB -> clamping "
            "(chunk size is 32-bit)",
            mName.c_str(), cfg.maxChunkSizeBytes);
        cfg.maxChunkSizeBytes = std::numeric_limits<std::uint32_t>::max();
    }
    // Contract: an explicit opt-in on a build without libzmq fails at agent construction (see the
    // !TLLM_BOUNCE_V2 stub); runtime setup failures (cudaMalloc / registerMem / ZMQ bind) on a bounce
    // build degrade to standard NIXL with a WARNING. So catch here, warn, and leave mBounce null so the
    // agent runs the standard per-desc NIXL path unchanged.
    try
    {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess)
        {
            // Don't silently bind the arena/exec to device 0 on a multi-GPU host — warn and clear the
            // sticky error; the enclosing try still proceeds (best-effort) with dev=0.
            (void) cudaGetLastError();
            TLLM_LOG_WARNING("NixlTransferAgent(%s): cudaGetDevice failed; bounce assuming device 0", mName.c_str());
        }
        auto st = std::make_unique<bounce::NixlBounceState>();
        st->cfg = cfg;
        st->deviceId = dev;
        // Bind the control channel to a ROUTABLE interface (not loopback) so peers on OTHER nodes can
        // reach it — the bounce endpoint is advertised cross-node via AgentDesc and the receiver
        // self-bootstraps a DEALER to it from WANT. Pick the IP the same way the NIXL agent does
        // (TRTLLM_NIXL_INTERFACE NIC if set, else auto-detect via outbound route / hostname; the
        // shared common::getLocalIp util). IPv6 needs brackets in a zmq tcp endpoint.
        std::string const localIp = common::getLocalIp(common::getEnvNixlInterface(), mpi::MpiComm::world().getRank());
        std::string const bindAddr
            = (localIp.find(':') != std::string::npos) ? "tcp://[" + localIp + "]:*" : "tcp://" + localIp + ":*";
        std::size_t const maxDescs = std::max<std::size_t>(1024ULL, cfg.maxChunkSizeBytes / 256ULL);
        // ROUTER frame cap: the largest legitimate DATA carries up to maxDescs scatter runs (+ header);
        // 2x headroom, never below 64 MiB. A cap below a real DATA would silently disconnect the peer.
        std::size_t const maxMsgBytes
            = std::max<std::size_t>(64ULL << 20, 2 * maxDescs * sizeof(bounce::BounceScatterRun) + 4096);
        st->channel = std::make_unique<bounce::ZmqControlChannel>(mName, bindAddr, maxMsgBytes);
        std::string const controlDesc = st->channel->localEndpoint();
        st->owner = this;
        // ONE shared arena for both roles (receiver RDMA-write targets + local gather staging),
        // carved into variable-size regions by the scheduler. Register it ONCE NOW (before any
        // metadata exchange) so peers' loaded MD includes it. Exec contexts (streams/scratch) are a
        // separate small pool borrowed per gather/scatter kernel.
        st->arena = std::make_unique<bounce::BounceArena>(cfg.arenaSizeBytes, dev, !cfg.disableFabricMemory);
        if (!registerRegionImpl(st->arena->base(), st->arena->bytes(), dev))
        {
            // Arena couldn't be NIXL-registered -> bounce can't move data. Leave mBounce null so the
            // agent falls back transparently to the standard per-desc NIXL path (no partial enable).
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): bounce arena registerMem failed -> bounce disabled "
                "(NIXL fallback)",
                mName.c_str());
            return;
        }
        st->arenaRegistered = true;
        st->exec = std::make_unique<bounce::ExecPool>(cfg.copyStreamCount, maxDescs, dev, cfg.useZeroCopyArguments,
            cfg.copyStreamPriority, cfg.scatterOnOrderStream && cfg.scatterBlockingSync);
        st->transport = std::make_unique<bounce::BounceTransport>(
            mName, cfg, dev, st->channel.get(), *this, st->arena.get(), st->exec.get());
        // Log EVERY resolved knob so a mis-tuned deployment can tell which of dict/env/default won. The
        // chunk cap is printed as the transport's EFFECTIVE value (after its clamp to the usable arena
        // capacity — the one advertised in the handshake) next to the configured one.
        TLLM_LOG_INFO(
            "NixlTransferAgent(%s): bounce v2 enabled (arenaSizeBytes=%zu arenaAllocationGranularityBytes=%zu "
            "maxChunkSizeBytes(effective)=%zu (before the buddy usable-capacity clamp: %zu) "
            "maxInflightChunksPerRequest=%u "
            "copyStreamCount=%u scatterWorkerCount=%u minDescriptorCount=%zu maxAverageDescriptorSizeBytes=%zu "
            "requestTimeoutMs=%d receiverFlowTimeoutMs=%d quarantineMs=%d disableFabricMemory=%d "
            "enableEagerGather=%d useZeroCopyArguments=%d scatterCopyEngine=%d gatherCopyEngine=%d "
            "hostScatterCopyEngine=%d control=%s)",
            mName.c_str(), cfg.arenaSizeBytes, cfg.arenaAllocationGranularityBytes, st->transport->maxChunkSizeBytes(),
            cfg.maxChunkSizeBytes, static_cast<unsigned>(cfg.maxInflightChunksPerRequest),
            static_cast<unsigned>(cfg.copyStreamCount), static_cast<unsigned>(cfg.scatterWorkerCount),
            cfg.minDescriptorCount, cfg.maxAverageDescriptorSizeBytes, cfg.requestTimeoutMs, cfg.receiverFlowTimeoutMs,
            cfg.quarantineMs, static_cast<int>(cfg.disableFabricMemory), static_cast<int>(cfg.enableEagerGather),
            static_cast<int>(cfg.useZeroCopyArguments), static_cast<int>(cfg.scatterCopyEngine),
            static_cast<int>(cfg.gatherCopyEngine), static_cast<int>(cfg.hostScatterCopyEngine), controlDesc.c_str());
        if (cfg.maxAverageDescriptorSizeBytes == 0)
        {
            // Make "enabled but nothing routed" visible once; the per-rejection log stays DEBUG-only.
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): bounce gate disabled by max_average_descriptor_size=0: no outbound write "
                "will use bounce; arena/handshake still active",
                mName.c_str());
        }
        mBounce = std::move(st);
    }
    catch (std::exception const& e)
    {
        mBounce.reset();
        TLLM_LOG_WARNING("NixlTransferAgent(%s): bounce init failed (%s) -> bounce disabled (NIXL fallback)",
            mName.c_str(), e.what());
    }
}

std::optional<bounce::BounceRejectReason> NixlTransferAgent::bounceRejectReason(TransferRequest const& request) const
{
    using bounce::BounceRejectReason;
    auto const& cfg = mBounce->cfg;
    if (request.getOp() != TransferOp::kWRITE)
    {
        return BounceRejectReason::kNotWrite;
    }
    auto const dstType = request.getDstDescs().getType();
    bool const dstIsDram = (dstType == MemoryType::kDRAM);
    if (request.getSrcDescs().getType() != MemoryType::kVRAM || (dstType != MemoryType::kVRAM && !dstIsDram))
    {
        return BounceRejectReason::kNotVram;
    }
    if (request.getSyncMessage().has_value())
    {
        return BounceRejectReason::kSyncMessage; // sync message rides the standard notif path
    }
    if (!mBounce->transport->hasPeerHandshake(request.getRemoteName()))
    {
        // The peer did not advertise a compatible bounce handshake (bounce disabled, missing or
        // malformed handshake, or version/control-kind/chunk-size/timeout mismatch). Without a
        // compatible receiver, WANT would remain unanswered until requestTimeoutMs, so use standard NIXL.
        return BounceRejectReason::kNoPeerHandshake;
    }
    auto const& srcs = request.getSrcDescs().getDescs();
    auto const& dsts = request.getDstDescs().getDescs();
    // kVRAM -> kDRAM transfers benefit from bounce even for small descriptor counts (GPU Copy-Engine
    // DMA scatter avoids per-descriptor UCX overhead on host DRAM), so only VRAM->VRAM enforces
    // minDescriptorCount.
    if (srcs.empty() || srcs.size() != dsts.size() || (!dstIsDram && srcs.size() < cfg.minDescriptorCount))
    {
        return BounceRejectReason::kDescriptorCount;
    }
    auto const sourceDeviceId = srcs.front().getDeviceId();
    auto const destinationDeviceId = dsts.front().getDeviceId();
    if (sourceDeviceId != static_cast<std::uint32_t>(mBounce->deviceId))
    {
        return BounceRejectReason::kSourceDevice;
    }
    // max_average_descriptor_size = 0 disables outbound routing (gate off): reject before walking
    // descriptors or peer verified slabs.
    if (cfg.maxAverageDescriptorSizeBytes == 0)
    {
        return BounceRejectReason::kAverageDescriptorSize;
    }
    // Screen every precondition BounceTransferPlan::build enforces with TLLM_CHECK and, for kDRAM
    // destinations, prove that the peer advertised verified GPU-writable DEVICEMAP sub-slabs covering
    // every destination byte AND that post-split sub-pieces and total chunks fit the receiver's
    // ExecPool plan cap and control-frame floor. An admitted request must never throw or fail with a
    // preventable NACK — ineligible requests stay on standard NIXL.
    std::vector<VramRegionMeta> const* peerVerifiedSlabs = nullptr;
    if (dstIsDram)
    {
        auto const slabIt = mRemoteVerifiedDramSlabs.find(request.getRemoteName());
        if (slabIt == mRemoteVerifiedDramSlabs.end() || slabIt->second.empty())
        {
            // Peer is either a pre-DRAM v4 agent (no verified-slab tag) or registered no GPU-writable
            // DEVICEMAP DRAM; stay on standard NIXL.
            return BounceRejectReason::kNotVram;
        }
        peerVerifiedSlabs = &slabIt->second;
    }

    auto const maxChunkSizeBytes = mBounce->transport->maxChunkSizeBytes();
    auto const vramDescriptorCapBytes = mBounce->transport->vramDescriptorCapBytes();
    if (maxChunkSizeBytes == 0 || maxChunkSizeBytes > std::numeric_limits<std::uint32_t>::max())
    {
        return BounceRejectReason::kDescriptorShape;
    }
    std::size_t const maxDescsPerChunk = std::max<std::size_t>(1024ULL, maxChunkSizeBytes / 256ULL);
    constexpr std::size_t kMaxChunks = bounce::kMaxChunksPerPlan;
    constexpr std::uint64_t kAlign = 32ULL;
    auto const alignUp32
        = [](std::uint64_t v) noexcept -> std::uint64_t { return (v + kAlign - 1ULL) / kAlign * kAlign; };
    auto const findVerifiedSlab = [&](std::uint64_t addr) noexcept -> std::size_t
    {
        auto const& slabs = *peerVerifiedSlabs;
        auto const it = std::upper_bound(slabs.begin(), slabs.end(), addr,
            [](std::uint64_t a, VramRegionMeta const& s) { return a < static_cast<std::uint64_t>(s.baseAddr); });
        if (it == slabs.begin())
        {
            return slabs.size();
        }
        auto const prev = std::prev(it);
        auto const lo = static_cast<std::uint64_t>(prev->baseAddr);
        auto const hi = lo + static_cast<std::uint64_t>(prev->totalLen);
        return (addr >= lo && addr < hi) ? static_cast<std::size_t>(prev - slabs.begin()) : slabs.size();
    };

    std::uint64_t totalBytes = 0;
    std::size_t chunksUsed = 0;
    std::uint64_t cursor = 0;
    std::size_t chunkRawDescs = 0;
    std::size_t chunkSubPieces = 0;
    bool hasPrev = false;
    std::uint64_t prevSrcEnd = 0;
    std::uint64_t prevDstEnd = 0;
    std::uint64_t prevBounceEnd = 0;
    std::uint32_t prevSize = 0;
    std::size_t prevEndSlabIdx = 0;

    auto const flushSimulatedChunk = [&]() -> bool
    {
        if (chunkRawDescs == 0)
        {
            return true;
        }
        if (chunksUsed >= kMaxChunks)
        {
            return false;
        }
        ++chunksUsed;
        cursor = 0;
        chunkRawDescs = 0;
        chunkSubPieces = 0;
        hasPrev = false;
        return true;
    };

    for (std::size_t i = 0; i < srcs.size(); ++i)
    {
        auto const len = srcs[i].getLen();
        auto const srcBase = static_cast<std::uint64_t>(srcs[i].getAddr());
        auto const dstBase = static_cast<std::uint64_t>(dsts[i].getAddr());
        if (len != dsts[i].getLen() || len >= (1ULL << 32U) || (!dstIsDram && len > vramDescriptorCapBytes)
            || srcs[i].getDeviceId() != sourceDeviceId || dsts[i].getDeviceId() != destinationDeviceId
            || len > std::numeric_limits<std::uint64_t>::max() - srcBase
            || len > std::numeric_limits<std::uint64_t>::max() - dstBase
            || len > std::numeric_limits<std::uint64_t>::max() - totalBytes)
        {
            return BounceRejectReason::kDescriptorShape;
        }
        totalBytes += len;
        if (len == 0)
        {
            if (dstIsDram && findVerifiedSlab(dstBase) == peerVerifiedSlabs->size())
            {
                return BounceRejectReason::kNotVram;
            }
            continue;
        }

        // O(1) lower-bound chunk check before walking slices (blocks tiny maxChunkSizeBytes DoS).
        std::size_t const minSlicesForDesc = (len - 1) / maxChunkSizeBytes + 1;
        if (minSlicesForDesc > kMaxChunks - chunksUsed)
        {
            return BounceRejectReason::kDescriptorShape;
        }

        std::size_t slabIdx = 0;
        if (dstIsDram)
        {
            auto const& slabs = *peerVerifiedSlabs;
            slabIdx = findVerifiedSlab(dstBase);
            // Prove every byte of [dstBase, dstBase + len) lies inside contiguous verified slabs.
            std::uint64_t cur = dstBase;
            std::uint64_t const descEnd = dstBase + len;
            std::size_t checkIdx = slabIdx;
            while (cur < descEnd)
            {
                if (checkIdx >= slabs.size())
                {
                    return BounceRejectReason::kNotVram;
                }
                auto const lo = static_cast<std::uint64_t>(slabs[checkIdx].baseAddr);
                auto const hi = lo + static_cast<std::uint64_t>(slabs[checkIdx].totalLen);
                if (cur < lo || cur >= hi)
                {
                    return BounceRejectReason::kNotVram;
                }
                cur = std::min(descEnd, hi);
                if (cur < descEnd)
                {
                    ++checkIdx;
                }
            }
        }

        std::size_t offset = 0;
        while (offset < len)
        {
            std::size_t const sliceLen = std::min(len - offset, maxChunkSizeBytes);
            std::uint64_t const sliceSrc = srcBase + offset;
            std::uint64_t const sliceDst = dstBase + offset;

            std::size_t sliceSlabs = 1;
            std::size_t sliceStartSlab = slabIdx;
            std::size_t sliceEndSlab = slabIdx;
            if (dstIsDram)
            {
                auto const& slabs = *peerVerifiedSlabs;
                std::uint64_t cur = sliceDst;
                std::uint64_t const sliceEnd = sliceDst + sliceLen;
                while (slabIdx < slabs.size()
                    && cur >= static_cast<std::uint64_t>(slabs[slabIdx].baseAddr)
                            + static_cast<std::uint64_t>(slabs[slabIdx].totalLen))
                {
                    ++slabIdx;
                }
                sliceStartSlab = slabIdx;
                sliceSlabs = 0;
                while (cur < sliceEnd)
                {
                    auto const hi = static_cast<std::uint64_t>(slabs[slabIdx].baseAddr)
                        + static_cast<std::uint64_t>(slabs[slabIdx].totalLen);
                    ++sliceSlabs;
                    sliceEndSlab = slabIdx;
                    if (sliceSlabs > maxDescsPerChunk)
                    {
                        return BounceRejectReason::kDescriptorShape;
                    }
                    cur = std::min(sliceEnd, hi);
                    if (cur < sliceEnd)
                    {
                        ++slabIdx;
                    }
                }
            }

            bool const overflow = (cursor + sliceLen > maxChunkSizeBytes);
            bool const tooManyDescs = (chunkRawDescs >= maxDescsPerChunk);
            bool const srcDstContig = hasPrev && !overflow && sliceSrc == prevSrcEnd && sliceDst == prevDstEnd
                && cursor == prevBounceEnd
                && static_cast<std::uint64_t>(prevSize) + sliceLen <= std::numeric_limits<std::uint32_t>::max();
            if (srcDstContig)
            {
                if (dstIsDram)
                {
                    // Extending the previous contiguous run within the same slab adds 0 new sub-pieces;
                    // crossing into a new slab adds sliceSlabs (or sliceSlabs - 1 if starting in prevEndSlab).
                    std::size_t const addedSubPieces
                        = (sliceStartSlab == prevEndSlabIdx) ? (sliceSlabs - 1) : sliceSlabs;
                    if (addedSubPieces > maxDescsPerChunk - chunkSubPieces)
                    {
                        return BounceRejectReason::kDescriptorShape;
                    }
                    chunkSubPieces += addedSubPieces;
                    prevEndSlabIdx = sliceEndSlab;
                }
                prevSize += static_cast<std::uint32_t>(sliceLen);
                prevSrcEnd = sliceSrc + sliceLen;
                prevDstEnd = sliceDst + sliceLen;
                prevBounceEnd += sliceLen;
                cursor = alignUp32(prevBounceEnd);
                offset += sliceLen;
                continue;
            }

            if (overflow || tooManyDescs)
            {
                if (!flushSimulatedChunk())
                {
                    return BounceRejectReason::kDescriptorShape;
                }
            }
            if (dstIsDram)
            {
                if (sliceSlabs > maxDescsPerChunk - chunkSubPieces)
                {
                    return BounceRejectReason::kDescriptorShape;
                }
                chunkSubPieces += sliceSlabs;
                prevEndSlabIdx = sliceEndSlab;
            }
            ++chunkRawDescs;
            hasPrev = true;
            prevSrcEnd = sliceSrc + sliceLen;
            prevDstEnd = sliceDst + sliceLen;
            prevBounceEnd = cursor + sliceLen;
            prevSize = static_cast<std::uint32_t>(sliceLen);
            cursor = alignUp32(prevBounceEnd);
            offset += sliceLen;
        }
    }
    if (!flushSimulatedChunk())
    {
        return BounceRejectReason::kDescriptorShape;
    }
    // kDRAM destinations bypass the VRAM average-size ceiling so large verified DEVICEMAP host
    // slabs still ride the bounce DMA path (the zero-gate case was rejected above).
    std::uint64_t const avg = totalBytes / srcs.size();
    if (!dstIsDram && avg > cfg.maxAverageDescriptorSizeBytes)
    {
        return BounceRejectReason::kAverageDescriptorSize;
    }
    return std::nullopt;
}

bool NixlTransferAgent::shouldUseBounce(TransferRequest const& request) const
{
    if (!mBounce)
    {
        return false; // disabled, not a rejection
    }
    auto const reason = bounceRejectReason(request);
    if (!reason.has_value())
    {
        return true;
    }
    auto const idx = static_cast<std::size_t>(*reason);
    mBounceRejectCounts[idx].fetch_add(1, std::memory_order_relaxed);
    auto const& srcs = request.getSrcDescs().getDescs();
    // Structural reasons (not a VRAM write, sync message) or ones already warned about at
    // loadRemoteAgent (no peer handshake) never deserve a WARNING here — DEBUG only. Likewise every
    // rejection while the operator has disabled the gate (max_average_descriptor_size = 0, the kill
    // switch), whichever reason happened to fire first.
    bool const killSwitch = mBounce->cfg.maxAverageDescriptorSizeBytes == 0;
    bool const quiet = killSwitch || *reason == bounce::BounceRejectReason::kNotWrite
        || *reason == bounce::BounceRejectReason::kNotVram || *reason == bounce::BounceRejectReason::kSyncMessage
        || *reason == bounce::BounceRejectReason::kNoPeerHandshake;
    // First occurrence per reason is a WARNING (a silently-bypassed bounce is the most common
    // deployment surprise); later ones are DEBUG. Programmatic view: getBounceRejectCounts().
    // Rejection is the steady state for many layouts, so only the one-shot WARNING pays for the
    // descriptor sweep that computes the average size. Quiet reasons never consume the warned flag.
    bool const firstOccurrence = !quiet && !mBounceRejectWarned[idx].exchange(true, std::memory_order_relaxed);
    if (firstOccurrence)
    {
        std::uint64_t totalBytes = 0;
        for (auto const& d : srcs)
        {
            totalBytes += d.getLen();
        }
        std::uint64_t const avg = srcs.empty() ? 0 : totalBytes / srcs.size();
        // The tuning hint only makes sense for the two configurable gates.
        bool const tunable = *reason == bounce::BounceRejectReason::kDescriptorCount
            || *reason == bounce::BounceRejectReason::kAverageDescriptorSize;
        if (tunable)
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): bounce declined a write to %s (reason=%s, descs=%zu, avgDescBytes=%llu; gate: "
                "min_descriptor_count=%zu, max_average_descriptor_size=%zu) -> standard NIXL path. Further rejections "
                "for this reason are logged at DEBUG; tune agent_bounce_params min_descriptor_count / "
                "max_average_descriptor_size if bounce was expected to engage",
                mName.c_str(), request.getRemoteName().c_str(), bounceRejectReasonName(*reason), srcs.size(),
                static_cast<unsigned long long>(avg), mBounce->cfg.minDescriptorCount,
                mBounce->cfg.maxAverageDescriptorSizeBytes);
        }
        else
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): bounce declined a write to %s (reason=%s, descs=%zu, "
                "avgDescBytes=%llu) -> standard NIXL path. Further rejections for this reason are "
                "logged at DEBUG",
                mName.c_str(), request.getRemoteName().c_str(), bounceRejectReasonName(*reason), srcs.size(),
                static_cast<unsigned long long>(avg));
        }
    }
    else
    {
        TLLM_LOG_DEBUG("NixlTransferAgent(%s): bounce declined request to %s (reason=%s, descs=%zu)", mName.c_str(),
            request.getRemoteName().c_str(), bounceRejectReasonName(*reason), srcs.size());
    }
    return false;
}

bool NixlTransferAgent::setScatterOrderStream(std::uintptr_t stream)
{
    if (mShutdown.load())
    {
        std::unique_lock<std::shared_mutex> lock(mLock);
        return mBounce && mBounce->transport
            && mBounce->transport->setScatterOrderStream(reinterpret_cast<cudaStream_t>(stream));
    }
    // shutdown() resets mBounce under the exclusive lock: hold the shared one across the check and the call.
    std::shared_lock<std::shared_mutex> lock(mLock);
    if (!mBounce || !mBounce->transport)
    {
        return false;
    }
    return mBounce->transport->setScatterOrderStream(reinterpret_cast<cudaStream_t>(stream));
}
#else  // !TLLM_BOUNCE_V2 — bounce not built; the member stays null; the stubs warn or throw as documented.
namespace bounce
{
struct NixlBounceState
{
};
} // namespace bounce

void NixlTransferAgent::maybeInitBounce(
    std::size_t agentBufferSizeMb, std::unordered_map<std::string, std::string> const& bounceParams)
{
    // Contract: an explicit opt-in on a build without libzmq fails at agent construction; only runtime
    // setup failures (cudaMalloc / registerMem / ZMQ bind) on a BOUNCE build degrade to standard NIXL
    // with a WARNING.
    if (agentBufferSizeMb > 0)
    {
        TLLM_THROW(
            "kv_cache_bounce_size_mb > 0 requests the transfer-agent bounce buffer, but this build has no bounce "
            "support (built without libzmq); set kv_cache_bounce_size_mb to 0 or use a build with libzmq");
    }
    // Same diagnostic as the bounce build for params without an arena.
    if (!bounceParams.empty())
    {
        TLLM_LOG_WARNING(
            "NixlTransferAgent(%s): agent_bounce_params set but the bounce arena size is 0 "
            "(kv_cache_bounce_size_mb 0) -> bounce stays disabled and the params are ignored",
            mName.c_str());
    }
}

std::optional<bounce::BounceRejectReason> NixlTransferAgent::bounceRejectReason(TransferRequest const&) const
{
    return std::nullopt;
}

bool NixlTransferAgent::shouldUseBounce(TransferRequest const&) const
{
    return false;
}

bool NixlTransferAgent::setScatterOrderStream(std::uintptr_t)
{
    return false;
}
#endif // TLLM_BOUNCE_V2

char const* NixlTransferAgent::bounceRejectReasonName(bounce::BounceRejectReason reason) noexcept
{
    using bounce::BounceRejectReason;
    switch (reason)
    {
    case BounceRejectReason::kNotWrite: return "not_write";
    case BounceRejectReason::kNotVram: return "not_vram";
    case BounceRejectReason::kSyncMessage: return "sync_message";
    case BounceRejectReason::kNoPeerHandshake: return "no_peer_handshake";
    case BounceRejectReason::kDescriptorCount: return "descriptor_count";
    case BounceRejectReason::kSourceDevice: return "source_device";
    case BounceRejectReason::kDescriptorShape: return "descriptor_shape";
    case BounceRejectReason::kAverageDescriptorSize: return "average_descriptor_size";
    case BounceRejectReason::kCount: break;
    }
    return "unknown";
}

class FileLock
{
private:
    int fd_;
    std::string lockFile_;
    bool locked_;

public:
    explicit FileLock(std::string const& lockFile)
        : fd_(-1)
        , lockFile_(lockFile)
        , locked_(false)
    {
    }

    ~FileLock()
    {
        unlock();
    }

    bool lock()
    {
        if (locked_)
            return true;

        size_t pos = lockFile_.find_last_of('/');
        if (pos != std::string::npos)
        {
            std::string dir = lockFile_.substr(0, pos);
            mkdir(dir.c_str(), 0755);
        }

        fd_ = open(lockFile_.c_str(), O_CREAT | O_WRONLY, 0644);
        if (fd_ == -1)
        {
            TLLM_LOG_ERROR("Failed to open lock file: %s", lockFile_.c_str());
            return false;
        }

        if (flock(fd_, LOCK_EX) == -1)
        {
            TLLM_LOG_ERROR("Failed to acquire file lock: %s", lockFile_.c_str());
            close(fd_);
            fd_ = -1;
            return false;
        }

        locked_ = true;
        return true;
    }

    void unlock()
    {
        if (locked_ && fd_ != -1)
        {
            flock(fd_, LOCK_UN);
            close(fd_);
            fd_ = -1;
            locked_ = false;
        }
    }
};

uint16_t getAvailablePort(std::string const& ip = "0.0.0.0")
{
    struct addrinfo hints
    {
    };

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    struct addrinfo* res;
    int ret = getaddrinfo(ip.c_str(), "0", &hints, &res);
    TLLM_CHECK(ret == 0);

    int sockfd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    TLLM_CHECK(sockfd != -1);

    ret = bind(sockfd, res->ai_addr, res->ai_addrlen);
    TLLM_CHECK(ret == 0);

    struct sockaddr_in addr;
    socklen_t addrlen = sizeof(addr);
    ret = getsockname(sockfd, (struct sockaddr*) &addr, &addrlen);
    TLLM_CHECK(ret == 0);

    uint16_t port = ntohs(addr.sin_port);
    close(sockfd);
    freeaddrinfo(res);

    return port;
}

namespace
{

constexpr int kMaxParsedCpuId = 65535;
constexpr uint64_t kDefaultListenerThreadDelayUs = 10000;

[[nodiscard]] bool parsePositiveDecimalUint32(std::string const& text, uint32_t& out) noexcept
{
    if (text.empty())
    {
        return false;
    }
    for (unsigned char const ch : text)
    {
        if (!std::isdigit(ch))
        {
            return false;
        }
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long const parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end != text.c_str() + text.size() || parsed == 0 || parsed > std::numeric_limits<uint32_t>::max())
    {
        return false;
    }
    out = static_cast<uint32_t>(parsed);
    return true;
}

[[nodiscard]] uint32_t resolveNumWorkers(BaseAgentConfig const& config)
{
    if (config.numWorkers > 0)
    {
        return config.numWorkers;
    }
    auto const it = config.backendParams.find("num_workers");
    if (it == config.backendParams.end())
    {
        return 1U;
    }
    uint32_t parsed = 1U;
    if (!parsePositiveDecimalUint32(it->second, parsed))
    {
        TLLM_LOG_WARNING(
            "NixlTransferAgent(%s): ignoring invalid num_workers='%s' in backendParams "
            "(expected positive integer); defaulting to 1",
            config.mName.c_str(), it->second.c_str());
        return 1U;
    }
    return parsed;
}

[[nodiscard]] std::optional<int> detectActiveCudaDeviceNumaNode()
{
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount <= 0)
    {
        (void) cudaGetLastError();
        return std::nullopt;
    }
    int deviceId = -1;
    if (cudaGetDevice(&deviceId) != cudaSuccess || deviceId < 0)
    {
        (void) cudaGetLastError();
        return std::nullopt;
    }
    int hostNumaId = -1;
    if (cudaDeviceGetAttribute(&hostNumaId, cudaDevAttrHostNumaId, deviceId) == cudaSuccess && hostNumaId >= 0)
    {
        return hostNumaId;
    }
    (void) cudaGetLastError();
#if defined(__linux__)
    char pciBusId[64]{};
    if (cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), deviceId) == cudaSuccess)
    {
        std::string busId(pciBusId);
        std::transform(busId.begin(), busId.end(), busId.begin(),
            [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        std::ifstream numaFile("/sys/bus/pci/devices/" + busId + "/numa_node");
        int pciNumaId = -1;
        if (numaFile >> pciNumaId && pciNumaId >= 0)
        {
            return pciNumaId;
        }
    }
    else
    {
        (void) cudaGetLastError();
    }
#endif
    return std::nullopt;
}

[[nodiscard]] std::optional<int> resolveTargetNumaNode(BaseAgentConfig const& config)
{
    if (!config.enableNumaAffinity)
    {
        return std::nullopt;
    }
    if (config.numaNode.has_value())
    {
        if (*config.numaNode < 0)
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): ignoring negative numaNode=%d", config.mName.c_str(), *config.numaNode);
            return std::nullopt;
        }
        return config.numaNode;
    }
    return detectActiveCudaDeviceNumaNode();
}

#if defined(__linux__)
class DynamicCpuSet final
{
public:
    DynamicCpuSet() = default;

    explicit DynamicCpuSet(size_t numCpus)
        : mNumCpus{numCpus}
        , mBytes{numCpus > 0 ? CPU_ALLOC_SIZE(numCpus) : 0}
        , mSet{numCpus > 0 ? CPU_ALLOC(numCpus) : nullptr}
    {
        if (mSet != nullptr)
        {
            CPU_ZERO_S(mBytes, mSet);
        }
    }

    ~DynamicCpuSet() noexcept
    {
        if (mSet != nullptr)
        {
            CPU_FREE(mSet);
        }
    }

    DynamicCpuSet(DynamicCpuSet const&) = delete;
    DynamicCpuSet& operator=(DynamicCpuSet const&) = delete;

    DynamicCpuSet& operator=(DynamicCpuSet&& other) noexcept
    {
        if (this != &other)
        {
            if (mSet != nullptr)
            {
                CPU_FREE(mSet);
            }
            mNumCpus = other.mNumCpus;
            mBytes = other.mBytes;
            mSet = other.mSet;
            other.mNumCpus = 0;
            other.mBytes = 0;
            other.mSet = nullptr;
        }
        return *this;
    }

    [[nodiscard]] bool valid() const noexcept
    {
        return mSet != nullptr;
    }

    [[nodiscard]] cpu_set_t* get() noexcept
    {
        return mSet;
    }

    [[nodiscard]] size_t bytes() const noexcept
    {
        return mBytes;
    }

    [[nodiscard]] size_t numCpus() const noexcept
    {
        return mNumCpus;
    }

    [[nodiscard]] int count() const noexcept
    {
        return mSet != nullptr ? CPU_COUNT_S(mBytes, mSet) : 0;
    }

    void set(int cpu) noexcept
    {
        if (mSet != nullptr && cpu >= 0 && static_cast<size_t>(cpu) < mNumCpus)
        {
            CPU_SET_S(static_cast<size_t>(cpu), mBytes, mSet);
        }
    }

private:
    size_t mNumCpus{0};
    size_t mBytes{0};
    cpu_set_t* mSet{nullptr};
};

/// Temporarily pins the calling thread's CPU affinity to the intersection of its current allowed
/// CPUs and the target NUMA node's CPU list so threads spawned by nixlAgent/createBackend inherit
/// local-socket placement. Restores the exact original affinity mask on scope exit.
class ScopedNumaAffinity final
{
public:
    ScopedNumaAffinity(std::optional<int> targetNode, std::string const& agentName)
    {
        if (!targetNode.has_value() || *targetNode < 0)
        {
            return;
        }
        std::string const path = "/sys/devices/system/node/node" + std::to_string(*targetNode) + "/cpulist";
        std::ifstream file(path);
        std::string line;
        if (!std::getline(file, line))
        {
            TLLM_LOG_DEBUG(
                "NixlTransferAgent(%s): cannot read %s; skipping NUMA affinity", agentName.c_str(), path.c_str());
            return;
        }
        auto const cpus = NixlTransferAgent::parseCpuList(line);
        if (cpus.empty())
        {
            TLLM_LOG_DEBUG("NixlTransferAgent(%s): empty/invalid cpulist in %s; skipping NUMA affinity",
                agentName.c_str(), path.c_str());
            return;
        }

        long const nprocs = ::sysconf(_SC_NPROCESSORS_CONF);
        size_t numCpus = std::max<size_t>({static_cast<size_t>(CPU_SETSIZE),
            static_cast<size_t>(std::max<long>(1, nprocs)), static_cast<size_t>(cpus.back()) + 1U});
        numCpus = ((numCpus + 63U) / 64U) * 64U;

        constexpr size_t kMaxCpuSetCapacity = 65536U;
        while (numCpus <= kMaxCpuSetCapacity)
        {
            DynamicCpuSet candidate(numCpus);
            if (!candidate.valid())
            {
                return;
            }
            if (::sched_getaffinity(0, candidate.bytes(), candidate.get()) == 0)
            {
                mOriginal = std::move(candidate);
                break;
            }
            if (errno != EINVAL)
            {
                TLLM_LOG_DEBUG("NixlTransferAgent(%s): sched_getaffinity failed (errno=%d); skipping NUMA affinity",
                    agentName.c_str(), errno);
                return;
            }
            numCpus *= 2U;
        }
        if (!mOriginal.valid())
        {
            return;
        }

        DynamicCpuSet nodeMask(mOriginal.numCpus());
        DynamicCpuSet effectiveMask(mOriginal.numCpus());
        if (!nodeMask.valid() || !effectiveMask.valid())
        {
            return;
        }
        for (int const cpu : cpus)
        {
            nodeMask.set(cpu);
        }
        CPU_AND_S(mOriginal.bytes(), effectiveMask.get(), mOriginal.get(), nodeMask.get());

        int const effectiveCount = effectiveMask.count();
        if (effectiveCount == 0)
        {
            TLLM_LOG_DEBUG(
                "NixlTransferAgent(%s): current CPU affinity is disjoint from NUMA node %d; "
                "preserving caller affinity",
                agentName.c_str(), *targetNode);
            return;
        }
        if (CPU_EQUAL_S(mOriginal.bytes(), effectiveMask.get(), mOriginal.get()))
        {
            mAppliedNumaNode = *targetNode;
            return;
        }
        if (::sched_setaffinity(0, effectiveMask.bytes(), effectiveMask.get()) != 0)
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): sched_setaffinity for NUMA node %d failed (errno=%d); "
                "continuing with default affinity",
                agentName.c_str(), *targetNode, errno);
            return;
        }
        mRestoreOnExit = true;
        mAppliedNumaNode = *targetNode;
        TLLM_LOG_INFO("NixlTransferAgent(%s): pinned NIXL initialization threads to NUMA node %d (%d/%d CPUs)",
            agentName.c_str(), *targetNode, effectiveCount, mOriginal.count());
    }

    ~ScopedNumaAffinity() noexcept
    {
        if (mRestoreOnExit && mOriginal.valid())
        {
            (void) ::sched_setaffinity(0, mOriginal.bytes(), mOriginal.get());
        }
    }

    ScopedNumaAffinity(ScopedNumaAffinity const&) = delete;
    ScopedNumaAffinity& operator=(ScopedNumaAffinity const&) = delete;

    [[nodiscard]] std::optional<int> appliedNumaNode() const noexcept
    {
        return mAppliedNumaNode;
    }

private:
    DynamicCpuSet mOriginal;
    bool mRestoreOnExit{false};
    std::optional<int> mAppliedNumaNode{std::nullopt};
};
#else
class ScopedNumaAffinity final
{
public:
    ScopedNumaAffinity(std::optional<int> /*targetNode*/, std::string const& /*agentName*/) {}

    [[nodiscard]] std::optional<int> appliedNumaNode() const noexcept
    {
        return std::nullopt;
    }
};
#endif

} // namespace

[[nodiscard]] nixl_mem_t NixlHelper::convert(MemoryType type)
{
    switch (type)
    {
    case MemoryType::kDRAM: return DRAM_SEG;
    case MemoryType::kVRAM: return VRAM_SEG;
    case MemoryType::kBLK: return BLK_SEG;
    case MemoryType::kOBJ: return OBJ_SEG;
    case MemoryType::kFILE: return FILE_SEG;
    default: TLLM_THROW("Unknown MemoryType value");
    }
}

[[nodiscard]] nixlBasicDesc NixlHelper::convert(MemoryDesc const& desc)
{
    return nixlBasicDesc{desc.getAddr(), desc.getLen(), desc.getDeviceId()};
}

[[nodiscard]] nixl_reg_dlist_t NixlHelper::convertRegDlist(RegisterDescs const& descs)
{
    nixl_reg_dlist_t list{convert(descs.getType())};
    for (auto const& desc : descs.getDescs())
    {
        list.addDesc(nixlBlobDesc{desc.getAddr(), desc.getLen(), desc.getDeviceId()});
    }
    return list;
}

[[nodiscard]] nixl_reg_dlist_t NixlHelper::convertRegDlist(FileDescs const& descs)
{
    nixl_reg_dlist_t list(FILE_SEG);
    for (auto const& desc : descs.getDescs())
    {
        list.addDesc(nixlBlobDesc{0, desc.getLen(), desc.getFd()});
    }
    return list;
}

[[nodiscard]] nixl_xfer_op_t NixlHelper::convert(TransferOp const& op)
{
    switch (op)
    {
    case TransferOp::kREAD: return NIXL_READ;
    case TransferOp::kWRITE: return NIXL_WRITE;
    default: TLLM_THROW("Unknown TransferOp value");
    }
}

[[nodiscard]] nixl_xfer_dlist_t NixlHelper::convertXferDist(TransferDescs const& descs)
{
    nixl_xfer_dlist_t list{convert(descs.getType())};
    for (auto const& desc : descs.getDescs())
    {
        list.addDesc(nixlBasicDesc{desc.getAddr(), desc.getLen(), desc.getDeviceId()});
    }
    return list;
}

[[nodiscard]] nixl_xfer_dlist_t NixlHelper::convertXferDist(FileDescs const& descs)
{
    nixl_xfer_dlist_t list{FILE_SEG};
    for (auto const& desc : descs.getDescs())
    {
        list.addDesc(nixlBasicDesc{0, desc.getLen(), desc.getFd()});
    }
    return list;
}

void NixlHelper::posixGpuToFileFallback(MemoryDescs const& memoryDescs, FileDescs const& fileDescs)
{
    auto const& memVec = memoryDescs.getDescs();
    auto const& fileVec = fileDescs.getDescs();
    std::size_t i;

    for (i = 0; i < std::min(memVec.size(), fileVec.size()); i++)
    {
        auto& memDesc = memVec[i];
        auto& fileDesc = fileVec[i];

        ssize_t numBytes = static_cast<ssize_t>(memDesc.getLen());
        std::vector<uint8_t> hostBuffer(numBytes);

        cudaError_t cpyErr = cudaMemcpy(
            hostBuffer.data(), reinterpret_cast<void*>(memDesc.getAddr()), numBytes, cudaMemcpyDeviceToHost);
        TLLM_CHECK_WITH_INFO(cpyErr == cudaSuccess, "cudaMemcpy to host failed, error=%d", cpyErr);

        ssize_t written = ::write(fileDesc.getFd(), hostBuffer.data(), numBytes);
        TLLM_CHECK_WITH_INFO(written >= 0, "POSIX write error=%zd", written);
    }
}

void NixlHelper::posixFileToGpuFallback(MemoryDescs const& memoryDescs, FileDescs const& fileDescs)
{
    auto const& memVec = memoryDescs.getDescs();
    auto const& fileVec = fileDescs.getDescs();
    std::size_t i;

    for (i = 0; i < std::min(memVec.size(), fileVec.size()); i++)
    {
        auto& memDesc = memVec[i];
        auto& fileDesc = fileVec[i];

        ssize_t numBytes = static_cast<ssize_t>(memDesc.getLen());
        std::vector<uint8_t> hostBuffer(numBytes);

        ssize_t bytesRead = ::read(fileDesc.getFd(), hostBuffer.data(), numBytes);
        TLLM_CHECK_WITH_INFO(bytesRead == numBytes, "POSIX read error=%zd", bytesRead);

        cudaError_t cpyErr = cudaMemcpy(
            reinterpret_cast<void*>(memDesc.getAddr()), hostBuffer.data(), numBytes, cudaMemcpyHostToDevice);
        TLLM_CHECK_WITH_INFO(cpyErr == cudaSuccess, "cudaMemcpy to device failed, error=%d", cpyErr);
    }
}

NixlTransferStatus::NixlTransferStatus(std::weak_ptr<nixlAgent> agent, nixlXferReqH* handle)
    : mWeakAgent{std::move(agent)}
    , mHandle{handle}
    , mSynchronizeHandleAccess{common::getEnvDisaggEnableInflightCancel()}
{
    TLLM_CHECK(!mWeakAgent.expired());
    TLLM_CHECK(mHandle);
}

NixlTransferStatus::~NixlTransferStatus() noexcept
{
    try
    {
        if (!release())
        {
            TLLM_LOG_WARNING(
                "NIXL transfer handle release failed during destruction; backend handle may remain active");
        }
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING("~NixlTransferStatus: releaseXferReq threw: %s", e.what());
    }
    catch (...)
    {
        TLLM_LOG_WARNING("~NixlTransferStatus: releaseXferReq threw unknown exception");
    }
}

TransferState NixlTransferStatus::wait(int64_t timeout_ms) const
{
    auto startTime = std::chrono::steady_clock::now();

    while (true)
    {
        auto const status = queryStatus();
        if (status == NIXL_SUCCESS)
        {
            return TransferState::kSUCCESS;
        }
        else if (status != NIXL_IN_PROG)
        {
            return TransferState::kFAILURE;
        }

        // If timeout_ms < 0, wait indefinitely until status is not NIXL_IN_PROG
        if (timeout_ms < 0)
        {
            std::this_thread::yield();
            continue;
        }

        // Check if timeout has elapsed
        auto elapsed
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime)
                  .count();
        if (elapsed >= timeout_ms)
        {
            return TransferState::kIN_PROGRESS;
        }

        std::this_thread::yield();
    }
}

int NixlTransferStatus::getLastStatus() const noexcept
{
    return mLastStatus.load(std::memory_order_relaxed);
}

std::string NixlTransferStatus::getLastStatusStr() const
{
    return nixlEnumStrings::statusStr(static_cast<nixl_status_t>(getLastStatus()));
}

[[nodiscard]] bool NixlTransferStatus::isCompleted() const
{
    return queryStatus() == NIXL_SUCCESS;
}

nixl_status_t NixlTransferStatus::queryStatus() const
{
    auto const query = [this]()
    {
        if (mHandle == nullptr)
        {
            mLastStatus.store(static_cast<int>(NIXL_ERR_INVALID_PARAM), std::memory_order_relaxed);
            return NIXL_ERR_INVALID_PARAM;
        }
        auto agent = mWeakAgent.lock();
        if (!agent)
        {
            // Owning agent was reset; report failure so callers don't deref a null status.
            mLastStatus.store(static_cast<int>(NIXL_ERR_INVALID_PARAM), std::memory_order_relaxed);
            return NIXL_ERR_INVALID_PARAM;
        }
        auto const status = agent->getXferStatus(mHandle);
        mLastStatus.store(static_cast<int>(status), std::memory_order_relaxed);
        return status;
    };

    if (mSynchronizeHandleAccess)
    {
        std::lock_guard<std::mutex> lock(mHandleMutex);
        return query();
    }
    return query();
}

[[nodiscard]] bool NixlTransferStatus::release()
{
    std::lock_guard<std::mutex> lock(mHandleMutex);
    if (mHandle == nullptr)
    {
        return true;
    }

    auto agent = mWeakAgent.lock();
    if (!agent)
    {
        mHandle = nullptr;
        mLastStatus.store(static_cast<int>(NIXL_ERR_INVALID_PARAM), std::memory_order_relaxed);
        return true;
    }

    auto status = agent->releaseXferReq(mHandle);
    mLastStatus.store(static_cast<int>(status), std::memory_order_relaxed);
    if (status == NIXL_SUCCESS)
    {
        mHandle = nullptr;
        return true;
    }

    TLLM_LOG_WARNING("NIXL releaseXferReq failed with status: %s", nixlEnumStrings::statusStr(status).c_str());
    return false;
}

NixlTransferAgent::NixlTransferAgent(BaseAgentConfig const& config)
    : mName{config.mName}
    , mProgressThreadDelayUs{config.progressThreadDelayUs}
    , mNumWorkers{0}
{
    // NIXL's UCX progress thread (nixlUcxSharedThread) casts pthrDelay to int before poll(), so
    // values above INT_MAX would turn negative and make poll() block indefinitely.
    TLLM_CHECK_WITH_INFO(mProgressThreadDelayUs <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
        "NIXL progressThreadDelayUs must be <= %d, got %llu", std::numeric_limits<int>::max(),
        static_cast<unsigned long long>(mProgressThreadDelayUs));
    uint32_t const requestedNumWorkers = resolveNumWorkers(config);
    bool const numWorkersRequested
        = (config.numWorkers > 0 || config.backendParams.find("num_workers") != config.backendParams.end());
    bool const mpiEnabled = !common::getBoolEnv("TLLM_DISABLE_MPI");
    TLLM_CHECK_WITH_INFO(config.rank.has_value() == config.worldSize.has_value(),
        "NIXL agent config fields 'rank' and 'worldSize' must be specified together");

    if (config.rank.has_value())
    {
        mRank = config.rank.value();
        mWorldSize = config.worldSize.value();
        TLLM_CHECK_WITH_INFO(mWorldSize > 0, "NIXL world size must be positive, got %d", mWorldSize);
        TLLM_CHECK_WITH_INFO(
            mRank >= 0 && mRank < mWorldSize, "NIXL rank must be in [0, %d), got %d", mWorldSize, mRank);
    }
    else if (config.useListenThread && mpiEnabled)
    {
        mRank = mpi::MpiComm::session().getRank();
        mWorldSize = mpi::MpiComm::session().getSize();
    }
    else if (config.useListenThread)
    {
        TLLM_LOG_WARNING("NIXL rank parameters are not configured; defaulting to one process");
    }

    auto const targetNumaNode = resolveTargetNumaNode(config);
    {
        // Scope NUMA pinning strictly to nixlAgent + createBackend initialization so spawned NIXL
        // progress, listener, and UCX threads inherit local-socket affinity without narrowing
        // subsequent bounce v2 initialization or caller threads.
        ScopedNumaAffinity const numaAffinity(targetNumaNode, mName);
        mNumaNode = numaAffinity.appliedNumaNode();

        nixl_status_t status;
        if (config.useListenThread)
        {
            FileLock lock("/tmp/trtllm_nixl_port.lock");
            if (!lock.lock())
            {
                TLLM_THROW("Failed to lock /tmp/trtllm_nixl_port.lock");
            }
            uint16_t const port = getAvailablePort();
            nixlAgentConfig nixlConfig{config.useProgThread, true, port, nixl_thread_sync_t::NIXL_THREAD_SYNC_RW,
                requestedNumWorkers, mProgressThreadDelayUs, kDefaultListenerThreadDelayUs, config.enableTelemetry};
            std::string localIp = common::getLocalIp(common::getEnvNixlInterface(), mRank);
            // Bracket IPv6 literals (RFC 3986) so the last ':' always separates the port;
            // IPv4 keeps the legacy "ip:port" format for cross-version compatibility.
            if (localIp.find(':') != std::string::npos)
            {
                localIp = "[" + localIp + "]";
            }
            mAddress = localIp + ":" + std::to_string(port);
            mRawAgent = std::make_shared<nixlAgent>(config.mName, std::move(nixlConfig));
        }
        else
        {
            mAddress.clear();
            nixlAgentConfig nixlConfig{config.useProgThread, false, 0, nixl_thread_sync_t::NIXL_THREAD_SYNC_RW,
                requestedNumWorkers, mProgressThreadDelayUs, kDefaultListenerThreadDelayUs, config.enableTelemetry};
            mRawAgent = std::make_shared<nixlAgent>(config.mName, std::move(nixlConfig));
        }

        auto const requestedBackend = common::getEnvNixlBackend();
        auto const nixlBackend = normalizeBackend(requestedBackend);
        if (nixlBackend != requestedBackend)
        {
            TLLM_LOG_WARNING("Unsupported NIXL backend: %s, fallback to UCX", requestedBackend.c_str());
        }

        // Get default plugin params first, then override with user-provided backendParams
        // NOTE: getPluginParams overwrites init1, so we must call it BEFORE setting user params
        nixl_b_params_t init1;
        nixl_mem_list_t mems1;
        status = mRawAgent->getPluginParams(nixlBackend.c_str(), mems1, init1);
        TLLM_CHECK(status == NIXL_SUCCESS);

        bool const pluginSupportsNumWorkers = init1.find("num_workers") != init1.end();
        // Override default params with user-provided backendParams (num_workers is handled below
        // after validation so raw/invalid strings are neither logged nor forwarded to non-UCX plugins).
        for (auto const& [key, value] : config.backendParams)
        {
            if (key == "num_workers")
            {
                continue;
            }
            init1[key] = value;
            TLLM_LOG_INFO("NixlTransferAgent::NixlTransferAgent backendParams: %s: %s", key.c_str(), value.c_str());
        }
        if (pluginSupportsNumWorkers)
        {
            if (numWorkersRequested)
            {
                init1["num_workers"] = std::to_string(requestedNumWorkers);
            }
            // Mirror NIXL UCX plugin's worker-split calculation (nixlUcxEngine): dedicated
            // num_threads workers come first, and total workers are bumped to at least
            // num_threads + 1 so at least one shared worker exists.
            uint32_t effectiveTotalWorkers = 1U;
            if (auto const it = init1.find("num_workers"); it != init1.end())
            {
                (void) parsePositiveDecimalUint32(it->second, effectiveTotalWorkers);
            }
            uint32_t dedicatedWorkers = 0U;
            if (auto const it = init1.find("num_threads"); it != init1.end())
            {
                (void) parsePositiveDecimalUint32(it->second, dedicatedWorkers);
            }
            if (effectiveTotalWorkers <= dedicatedWorkers)
            {
                effectiveTotalWorkers = dedicatedWorkers + 1U;
            }
            mNumWorkers = effectiveTotalWorkers - dedicatedWorkers;
        }
        else
        {
            mNumWorkers = 0U;
            if (numWorkersRequested)
            {
                TLLM_LOG_WARNING_ONCE("nixl_backend_ignores_num_workers",
                    "NixlTransferAgent: backend %s does not expose a num_workers parameter; ignoring requested "
                    "num_workers=%u",
                    nixlBackend.c_str(), requestedNumWorkers);
            }
        }

        // Preserve "using NIXL backend: <backend>" verbatim (asserted by EFA validation tests).
        TLLM_LOG_INFO(
            "NixlTransferAgent::NixlTransferAgent using NIXL backend: %s (name=%s sharedWorkers=%u "
            "progressThreadDelayUs=%llu numaNode=%d)",
            nixlBackend.c_str(), mName.c_str(), mNumWorkers, static_cast<unsigned long long>(mProgressThreadDelayUs),
            mNumaNode.value_or(-1));

        status = mRawAgent->createBackend(nixlBackend.c_str(), init1, mRawBackend);
        if (status != NIXL_SUCCESS || !mRawBackend)
        {
            TLLM_THROW("Failed to create NIXL backend: %s", nixlBackend.c_str());
        }
        mExtraParams.backends.push_back(mRawBackend);
        TLLM_LOG_INFO("NixlTransferAgent::NixlTransferAgent mAddress: %s", mAddress.c_str());
    }

    // Bring up bounce v2 now, if enabled, so its shared arena is registered before any peer fetches
    // our metadata. This is a no-op when bounce is disabled or not built.
    maybeInitBounce(config.agentBufferSizeMb, config.bounceParams);
}

std::string NixlTransferAgent::normalizeBackend(std::string const& backend)
{
    return backend == "LIBFABRIC" ? "LIBFABRIC" : "UCX";
}

std::vector<int> NixlTransferAgent::parseCpuList(std::string_view cpuList)
{
    while (!cpuList.empty() && std::isspace(static_cast<unsigned char>(cpuList.front())))
    {
        cpuList.remove_prefix(1);
    }
    while (!cpuList.empty() && std::isspace(static_cast<unsigned char>(cpuList.back())))
    {
        cpuList.remove_suffix(1);
    }
    if (cpuList.empty())
    {
        return {};
    }

    auto const parseNonNegInt = [](std::string_view token, int& out) noexcept -> bool
    {
        if (token.empty())
        {
            return false;
        }
        int val = 0;
        for (char const ch : token)
        {
            if (ch < '0' || ch > '9')
            {
                return false;
            }
            val = val * 10 + (ch - '0');
            if (val > kMaxParsedCpuId)
            {
                return false;
            }
        }
        out = val;
        return true;
    };

    std::vector<int> cpus;
    size_t pos = 0;
    while (pos < cpuList.size())
    {
        size_t const comma = cpuList.find(',', pos);
        std::string_view const part
            = (comma == std::string_view::npos) ? cpuList.substr(pos) : cpuList.substr(pos, comma - pos);
        if (part.empty())
        {
            return {};
        }
        size_t const dash = part.find('-');
        if (dash == std::string_view::npos)
        {
            int cpu = 0;
            if (!parseNonNegInt(part, cpu))
            {
                return {};
            }
            cpus.push_back(cpu);
        }
        else
        {
            int lo = 0;
            int hi = 0;
            if (part.find('-', dash + 1) != std::string_view::npos || !parseNonNegInt(part.substr(0, dash), lo)
                || !parseNonNegInt(part.substr(dash + 1), hi) || lo > hi)
            {
                return {};
            }
            cpus.reserve(cpus.size() + static_cast<size_t>(hi - lo + 1));
            for (int cpu = lo; cpu <= hi; ++cpu)
            {
                cpus.push_back(cpu);
            }
        }
        if (comma == std::string_view::npos)
        {
            break;
        }
        pos = comma + 1;
        if (pos == cpuList.size())
        {
            return {};
        }
    }

    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    return cpus;
}

void NixlTransferAgent::registerMemory(RegisterDescs const& descs)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::registerMemory called after shutdown");
    std::lock_guard<std::mutex> registration(mRegistrationMutex);
#ifdef TLLM_BOUNCE_V2
    std::shared_ptr<bounce::VerifiedDramRegistry> dramRegistry;
    std::vector<VramRegionMeta> nextVerifiedDramSlabs;
    bool dramCommitted = false;

    struct DramRollbackGuard
    {
        std::shared_ptr<bounce::VerifiedDramRegistry> registry;
        RegisterDescs const* descs{nullptr};
        bool active{false};

        DramRollbackGuard() = default;
        DramRollbackGuard(DramRollbackGuard const&) = delete;
        DramRollbackGuard& operator=(DramRollbackGuard const&) = delete;

        ~DramRollbackGuard()
        {
            if (active && registry != nullptr && descs != nullptr)
            {
                registry->removeNoSnapshot(*descs);
            }
        }
    } dramRollback;

    if (descs.getType() == MemoryType::kDRAM)
    {
        int bounceDeviceId = 0;
        {
            std::shared_lock<std::shared_mutex> sharedLock(mLock);
            TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::registerMemory called after shutdown");
            if (mBounce && mBounce->transport)
            {
                dramRegistry = mBounce->transport->verifiedDramRegistry();
                bounceDeviceId = mBounce->deviceId;
            }
        }
        if (dramRegistry)
        {
            // Verify DEVICEMAP / cuMemHostRegister sub-slabs and commit into VerifiedDramRegistry
            // BEFORE acquiring mLock so: (a) CUDA pointer queries never stall readers, (b) shutdown()
            // can never deadlock behind a faulted DRAM guard, and (c) once mLock updates
            // mLocalVerifiedDramSlabs below, both NIXL metadata and receiver verification are live
            // atomically for any subsequent getLocalAgentDesc().
            auto verified = bounce::VerifiedDramRegistry::verify(descs, bounceDeviceId);
            dramRegistry->commitVerified(std::move(verified));
            dramRollback.registry = dramRegistry;
            dramRollback.descs = &descs;
            dramRollback.active = true;
            nextVerifiedDramSlabs = dramRegistry->snapshotSubSlabs();
            dramCommitted = true;
        }
    }
#endif
    std::unique_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::registerMemory called after shutdown");
    // Split VRAM descriptors at VMM chunk boundaries so each sub-descriptor
    // falls within a single cuMemCreate allocation (required by gdr_copy / cuda_ipc).
    size_t detectedChunkSize = 0;
    auto splitDescs = VmmDescSplitter::splitVmmDescs(descs, detectedChunkSize);

    // Record per-desc VMM chunk info for use in deregisterMemory / submitTransferRequests
    auto detectedRegionMap = VmmDescSplitter::detectVramRegionMap(descs);
    mLocalVramRegionInfo.merge(detectedRegionMap);

    nixl_status_t status;
    status = mRawAgent->registerMem(NixlHelper::convertRegDlist(splitDescs), &mExtraParams);
    TLLM_CHECK(status == NIXL_SUCCESS);

    if (descs.getType() == MemoryType::kDRAM)
    {
        for (auto const& desc : descs.getDescs())
        {
            if (desc.getLen() > 0)
            {
                mLocalDramRegionInfo[desc.getAddr()] = {desc.getLen(), 0};
            }
        }
    }

    std::string localMD;
    status = mRawAgent->getLocalMD(localMD);
    TLLM_CHECK(status == NIXL_SUCCESS);
#ifdef TLLM_BOUNCE_V2
    if (dramCommitted)
    {
        mLocalVerifiedDramSlabs = std::move(nextVerifiedDramSlabs);
        dramRollback.active = false;
    }
#endif
    lock.unlock();
    mRegisteredVram.add(descs);
}

void NixlTransferAgent::deregisterMemory(RegisterDescs const& descs)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::deregisterMemory called after shutdown");
    std::lock_guard<std::mutex> registration(mRegistrationMutex);
    mRegisteredVram.remove(descs);
#ifdef TLLM_BOUNCE_V2
    std::vector<VramRegionMeta> nextVerifiedDramSlabs;
    bool dramRemoved = false;
    if (descs.getType() == MemoryType::kDRAM)
    {
        std::shared_ptr<bounce::VerifiedDramRegistry> dramRegistry;
        {
            std::shared_lock<std::shared_mutex> sharedLock(mLock);
            TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::deregisterMemory called after shutdown");
            if (mBounce && mBounce->transport)
            {
                dramRegistry = mBounce->transport->verifiedDramRegistry();
            }
        }
        if (dramRegistry)
        {
            // Wait for any already-admitted DRAM scatter holding a ReadGuard before releasing the
            // underlying NIXL registration, without holding mLock across the wait.
            nextVerifiedDramSlabs = dramRegistry->remove(descs);
            dramRemoved = true;
        }
    }
#endif
    std::unique_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::deregisterMemory called after shutdown");
#ifdef TLLM_BOUNCE_V2
    if (dramRemoved)
    {
        // Publish revocation before deregisterMem so even a deregisterMem failure conservatively
        // keeps revoked ranges out of advertised bounce eligibility.
        mLocalVerifiedDramSlabs = std::move(nextVerifiedDramSlabs);
    }
#endif
    // Split using per-region registry info to match what was registered
    auto splitDescs = VmmDescSplitter::splitDescsWithRegionMap(descs, mLocalVramRegionInfo);

    nixl_status_t status;
    status = mRawAgent->deregisterMem(NixlHelper::convertRegDlist(splitDescs), &mExtraParams);
    TLLM_CHECK(status == NIXL_SUCCESS);

    // Remove entries from registry
    if (descs.getType() == MemoryType::kVRAM)
    {
        for (auto const& desc : descs.getDescs())
        {
            mLocalVramRegionInfo.erase(desc.getAddr());
        }
    }
    else if (descs.getType() == MemoryType::kDRAM)
    {
        for (auto const& desc : descs.getDescs())
        {
            mLocalDramRegionInfo.erase(desc.getAddr());
        }
    }
}

void NixlTransferAgent::loadRemoteAgent(std::string const& name, AgentDesc const& agentDesc)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::loadRemoteAgent called after shutdown");
    std::unique_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::loadRemoteAgent called after shutdown");
    nixl_status_t status;
    std::string remoteName;
    status = mRawAgent->loadRemoteMD(agentDesc.getBackendAgentDesc(), remoteName);
    TLLM_CHECK(status == NIXL_SUCCESS);
    TLLM_CHECK_WITH_INFO(
        name == remoteName, "loadRemoteAgent gets error agent name: %s != %s", name.c_str(), remoteName.c_str());
    bool peerBounceEnabled = false;
#ifdef TLLM_BOUNCE_V2
    // Validate the peer's bounce capability handshake from AgentDesc and register its control
    // channel. Only peers with the same wire version, control kind, effective maxChunkSizeBytes and
    // requestTimeoutMs pass; missing or incompatible handshakes leave the peer on standard NIXL.
    if (mBounce)
    {
        peerBounceEnabled = mBounce->transport->registerPeerHandshake(name, agentDesc.getBounceHandshake());
    }
#endif

    // Replace per-peer VRAM, DRAM, and verified DRAM slab tables wholesale so reloading a peer with
    // fewer, moved, or empty regions never leaves stale coalescing, splitting, or bounce bounds behind.
    auto const& regions = agentDesc.getVramRegions();
    if (regions.empty())
    {
        mRemoteVramRegionInfo.erase(name);
    }
    else
    {
        VramRegionMap remoteMap;
        for (auto const& r : regions)
        {
            remoteMap[r.baseAddr] = {r.totalLen, r.chunkSize};
        }
        mRemoteVramRegionInfo[name] = std::move(remoteMap);
    }
    auto const& dramRegions = agentDesc.getDramRegions();
    if (dramRegions.empty())
    {
        mRemoteDramRegionInfo.erase(name);
    }
    else
    {
        VramRegionMap remoteDramMap;
        for (auto const& r : dramRegions)
        {
            remoteDramMap[r.baseAddr] = {r.totalLen, r.chunkSize};
        }
        mRemoteDramRegionInfo[name] = std::move(remoteDramMap);
    }
    auto const& verifiedDramSlabs = agentDesc.getVerifiedDramSlabs();
    if (!peerBounceEnabled || verifiedDramSlabs.empty())
    {
        mRemoteVerifiedDramSlabs.erase(name);
    }
    else
    {
        // Defensive sort + validate in case a caller built AgentDesc directly in memory without
        // passing through AgentDesc::deserialize().
        std::vector<VramRegionMeta> sortedSlabs;
        sortedSlabs.reserve(verifiedDramSlabs.size());
        for (auto const& s : verifiedDramSlabs)
        {
            if (s.totalLen > 0 && s.totalLen <= std::numeric_limits<std::uintptr_t>::max() - s.baseAddr)
            {
                sortedSlabs.push_back(VramRegionMeta{s.baseAddr, s.totalLen, 0});
            }
        }
        std::sort(sortedSlabs.begin(), sortedSlabs.end(),
            [](VramRegionMeta const& a, VramRegionMeta const& b) { return a.baseAddr < b.baseAddr; });
        // Reject overlapping in-memory slabs defensively; deserialized slabs are already non-overlapping.
        bool validSlabs = !sortedSlabs.empty();
        for (std::size_t i = 1; i < sortedSlabs.size() && validSlabs; ++i)
        {
            if (sortedSlabs[i].baseAddr < sortedSlabs[i - 1].baseAddr + sortedSlabs[i - 1].totalLen)
            {
                validSlabs = false;
            }
        }
        if (validSlabs)
        {
            mRemoteVerifiedDramSlabs[name] = std::move(sortedSlabs);
        }
        else
        {
            mRemoteVerifiedDramSlabs.erase(name);
        }
    }
}

AgentDesc NixlTransferAgent::getLocalAgentDesc()
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::getLocalAgentDesc called after shutdown");
    std::shared_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::getLocalAgentDesc called after shutdown");
    nixl_blob_t nixlBlob;
    nixl_status_t status = mRawAgent->getLocalMD(nixlBlob);
    TLLM_CHECK(status == NIXL_SUCCESS);

    // Pack ALL local region info (VMM multi-chunk and single-allocation alike) so remote agents can
    // compute chunk boundaries and never coalesce transfer descs across separately registered regions.
    std::vector<VramRegionMeta> regions;
    regions.reserve(mLocalVramRegionInfo.size());
    for (auto const& [base, info] : mLocalVramRegionInfo)
    {
        regions.push_back({base, info.totalLen, info.chunkSize});
    }

    std::vector<VramRegionMeta> dramRegions;
    dramRegions.reserve(mLocalDramRegionInfo.size());
    for (auto const& [base, info] : mLocalDramRegionInfo)
    {
        dramRegions.push_back({base, info.totalLen, info.chunkSize});
    }

    std::string bounceHandshake;
    std::vector<VramRegionMeta> verifiedDramSlabs;
#ifdef TLLM_BOUNCE_V2
    // Include the capability handshake and verified DEVICEMAP DRAM sub-slabs in the structured
    // AgentDesc. Callers must exchange the full AgentDesc serialization for the peer to receive
    // and validate them.
    if (mBounce)
    {
        bounceHandshake = mBounce->transport->localHandshakeBlob();
        verifiedDramSlabs = mLocalVerifiedDramSlabs;
    }
#endif
    return AgentDesc{
        nixlBlob, std::move(regions), std::move(bounceHandshake), std::move(dramRegions), std::move(verifiedDramSlabs)};
}

void NixlTransferAgent::invalidateRemoteAgent(std::string const& name)
{
    std::unique_lock<std::shared_mutex> lock(mLock);
    if (!mRawAgent)
    {
        // shutdown() already cleaned everything; treat as no-op for late callers.
        return;
    }
    // Clean up remote region info before invalidating the remote agent.
    mRemoteVramRegionInfo.erase(name);
    mRemoteDramRegionInfo.erase(name);
    mRemoteVerifiedDramSlabs.erase(name);
#ifdef TLLM_BOUNCE_V2
    // Drop bounce credits and in-flight requests tied to this peer so it cannot retain receiver
    // allocations or leave a sender request pending. forgetPeer also removes the handshake record;
    // bounce re-engages only after a fresh loadRemoteAgent validates new metadata.
    if (mBounce && mBounce->transport)
    {
        mBounce->transport->forgetPeer(name);
    }
#endif
    mRawAgent->invalidateRemoteMD(name);
}

bool NixlTransferAgent::peerSupportsBounce(std::string const& name) const
{
#ifdef TLLM_BOUNCE_V2
    if (mShutdown.load())
    {
        return false;
    }
    std::shared_lock<std::shared_mutex> lock(mLock);
    return mBounce && mBounce->transport && mBounce->transport->hasPeerHandshake(name);
#else
    return false;
#endif
}

[[nodiscard]] std::unique_ptr<TransferStatus> NixlTransferAgent::submitTransferRequests(TransferRequest const& request)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::submitTransferRequests called after shutdown");
    std::shared_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::submitTransferRequests called after shutdown");

#ifdef TLLM_BOUNCE_V2
    // Bounce fast path for many-small-desc VRAM writes (opt-in). Falls through to the standard
    // NIXL path for everything else. The returned future resolves once every chunk is
    // scattered+ACKed at the peer (or FAILURE) — never hangs. Admission is final: once a request
    // enters bounce, a failure (peer loss / requestTimeoutMs) fails the transfer with no automatic
    // fallback to the standard path — the dominant failure causes (dead peer, partition) would fail
    // there too, and silent fallback would mask bounce-layer faults. Fallbacks happen only at
    // admission time (this gate, unhandshaked peer, disabled/failed arena setup).
    if (shouldUseBounce(request))
    {
        mBounceSubmitCount.fetch_add(1, std::memory_order_relaxed);
        // Debug-level so it's silent by default but lets ops confirm the bounce fast path actually
        // engaged for a given write (enable via TLLM_LOG_LEVEL_BY_MODULE "debug:executor").
        // Programmatic check: getBounceSubmitCount() / bounce_submit_count on the Python binding.
        TLLM_LOG_DEBUG("NixlTransferAgent(%s): bounce path engaged for write to %s (%zu descs)", mName.c_str(),
            request.getRemoteName().c_str(), request.getSrcDescs().getDescs().size());
        if (request.getDstDescs().getType() == MemoryType::kDRAM
            && !mBounce->dramSubmitLogged.exchange(true, std::memory_order_relaxed))
        {
            TLLM_LOG_INFO("NixlTransferAgent(%s): bounce v2 engaged for kVRAM->kDRAM write to %s (%zu descs)",
                mName.c_str(), request.getRemoteName().c_str(), request.getSrcDescs().getDescs().size());
        }
        auto fut = mBounce->transport->submit(request.getSrcDescs(), request.getDstDescs(), request.getRemoteName());
        return std::make_unique<BounceTransferStatus>(std::move(fut));
    }
#endif

    // Split transfer descriptors at VMM chunk boundaries to match registered memory, then coalesce
    // contiguous pieces. A coalesced descriptor never crosses a chunk boundary or a registered
    // region boundary on either side, so every descriptor still falls within a single registered
    // memory region on both local and remote sides. Set TRTLLM_NIXL_DISABLE_COALESCE=1 to fall back
    // to split-only descriptors. Find remote agent's region map (empty map if not found — e.g. the
    // peer's AgentDesc carried no region info; addresses missing from a map are never coalesced,
    // so an empty remote map degrades to split-only rather than risking merges across unknown
    // remote chunk/registration boundaries).
    static VramRegionMap const kEmptyMap;
    bool const isDramPair = (request.getSrcDescs().getType() == MemoryType::kDRAM
        && request.getDstDescs().getType() == MemoryType::kDRAM);
    auto const& localRegionMap = isDramPair ? mLocalDramRegionInfo : mLocalVramRegionInfo;
    auto const& remoteRegionTable = isDramPair ? mRemoteDramRegionInfo : mRemoteVramRegionInfo;
    auto remoteIt = remoteRegionTable.find(request.getRemoteName());
    auto const& remoteRegionMap = (remoteIt != remoteRegionTable.end()) ? remoteIt->second : kEmptyMap;

    auto [xferSrc, xferDst] = VmmDescSplitter::splitAndCoalesceTransferDescs(request.getSrcDescs(),
        request.getDstDescs(), localRegionMap, remoteRegionMap, !common::getEnvNixlDisableCoalesce());

    mLastSubmittedDescCount.store(xferSrc.getDescs().size(), std::memory_order_relaxed);
    auto status = postXferRequest(request.getOp(), xferSrc, xferDst, request.getRemoteName(), request.getSyncMessage());
    TLLM_CHECK_WITH_INFO(status != nullptr,
        " rank: %d createXferReq failed (see warning above) selfname: %s remoteAgent name: %s", mRank, mName.c_str(),
        request.getRemoteName().c_str());
    return status;
}

std::unique_ptr<TransferStatus> NixlTransferAgent::postXferRequest(TransferOp op, TransferDescs const& srcDescs,
    TransferDescs const& dstDescs, std::string const& remoteName, std::optional<SyncMessage> const& syncMessage)
{
    // No mLock and no shutdown gate here: the public path already holds the shared lock, and the
    // bounce IO thread (the other caller) is joined before agent teardown. mExtraParams is set once
    // at construction and only read afterwards — its hasNotif is never set, so the no-notif case
    // (every bounce chunk write, on the sub-ms pipeline) passes it directly without a copy. Only a
    // notif-carrying call takes a local copy (hasNotif / notifMsg vary per call; mutating the shared
    // mExtraParams would race between concurrent submits even under shared_lock).
    nixl_opt_args_t notifParams;
    nixl_opt_args_t const* reqParams = &mExtraParams;
    if (syncMessage.has_value())
    {
        notifParams = mExtraParams;
        notifParams.hasNotif = true;
        notifParams.notifMsg = syncMessage.value();
        reqParams = &notifParams;
    }

    nixl_status_t status;
    nixlXferReqH* handle = nullptr;
    {
        NVTX3_SCOPED_RANGE(createXferReq);
        status = mRawAgent->createXferReq(NixlHelper::convert(op), NixlHelper::convertXferDist(srcDescs),
            NixlHelper::convertXferDist(dstDescs), remoteName, handle, reqParams);
    }
    if (status != NIXL_SUCCESS)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): createXferReq to %s failed: %s", mName.c_str(), remoteName.c_str(),
            nixlEnumStrings::statusStr(status).c_str());
        if (handle != nullptr)
        {
            (void) mRawAgent->releaseXferReq(handle);
        }
        return nullptr;
    }
    // Allocate the owning status object before posting so std::bad_alloc cannot strand an active backend handle.
    std::unique_ptr<NixlTransferStatus> transferStatus;
    try
    {
        transferStatus = std::make_unique<NixlTransferStatus>(std::weak_ptr<nixlAgent>(mRawAgent), handle);
    }
    catch (...)
    {
        (void) mRawAgent->releaseXferReq(handle);
        throw;
    }
    {
        NVTX3_SCOPED_RANGE(postXferReq);
        status = mRawAgent->postXferReq(handle, reqParams);
    }
    if (status != NIXL_SUCCESS && status != NIXL_IN_PROG)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): postXferReq to %s failed: %s", mName.c_str(), remoteName.c_str(),
            nixlEnumStrings::statusStr(status).c_str());
        // The status object still owns the handle; its release()/dtor retries the backend release.
    }
    return transferStatus;
}

bool NixlTransferAgent::registerRegionImpl(void* base, std::size_t bytes, int deviceId)
{
    nixl_reg_dlist_t list{VRAM_SEG};
    list.addDesc(nixlBlobDesc{reinterpret_cast<uintptr_t>(base), bytes, static_cast<uint64_t>(deviceId)});
    // Pass &mExtraParams so NIXL binds the arena to this agent's configured backend explicitly.
    nixl_status_t const st = mRawAgent->registerMem(list, &mExtraParams);
    if (st != NIXL_SUCCESS)
    {
        TLLM_LOG_WARNING(
            "NixlTransferAgent(%s): registerMem failed: %s", mName.c_str(), nixlEnumStrings::statusStr(st).c_str());
        return false;
    }
    return true;
}

void NixlTransferAgent::deregisterRegionImpl(void* base, std::size_t bytes, int deviceId)
{
    try
    {
        nixl_reg_dlist_t list{VRAM_SEG};
        list.addDesc(nixlBlobDesc{reinterpret_cast<uintptr_t>(base), bytes, static_cast<uint64_t>(deviceId)});
        nixl_status_t const st = mRawAgent->deregisterMem(list, &mExtraParams);
        if (st != NIXL_SUCCESS)
        {
            TLLM_LOG_WARNING("NixlTransferAgent(%s): deregisterMem failed: %s", mName.c_str(),
                nixlEnumStrings::statusStr(st).c_str());
        }
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): deregisterMem threw: %s", mName.c_str(), e.what());
    }
}

void NixlTransferAgent::notifySyncMessage(std::string const& name, SyncMessage const& syncMessage)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::notifySyncMessage called after shutdown");
    std::shared_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::notifySyncMessage called after shutdown");
    auto status = mRawAgent->genNotif(name, syncMessage);
    TLLM_CHECK_WITH_INFO(
        status == NIXL_SUCCESS, "genNotif failed with status: %s", nixlEnumStrings::statusStr(status).c_str());
}

[[nodiscard]] std::unordered_map<std::string, std::vector<SyncMessage>> NixlTransferAgent::getNotifiedSyncMessages()
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::getNotifiedSyncMessages called after shutdown");
    std::shared_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::getNotifiedSyncMessages called after shutdown");
    nixl_notifs_t notifs;
    auto status = mRawAgent->getNotifs(notifs);
    TLLM_CHECK_WITH_INFO(
        status == NIXL_SUCCESS, "getNotifs failed with status: %s", nixlEnumStrings::statusStr(status).c_str());

    return notifs;
}

ConnectionInfoType NixlTransferAgent::getLocalConnectionInfo()
{
    // mAddress is set in ctor and never mutated; no lock needed. This connection-info string does
    // not contain the bounce handshake; callers that need bounce must also exchange AgentDesc.
    return mAddress;
}

void NixlTransferAgent::loadRemoteAgent(std::string const& name, ConnectionInfoType const& connectionInfo)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::loadRemoteAgent called after shutdown");
    std::unique_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::loadRemoteAgent called after shutdown");
    // Bounce bootstrap is handled on the AgentDesc overload, which is the production path.
    auto const separator = connectionInfo.rfind(':');
    TLLM_CHECK_WITH_INFO(separator != std::string::npos,
        "Invalid NIXL connection info, expected 'ip:port' or '[ipv6]:port': %s", connectionInfo.c_str());
    std::string ip = connectionInfo.substr(0, separator);
    std::string port = connectionInfo.substr(separator + 1);
    if (ip.size() >= 2 && ip.front() == '[' && ip.back() == ']')
    {
        ip = ip.substr(1, ip.size() - 2);
    }
    TLLM_LOG_DEBUG(mRank, "NixlTransferAgent::loadRemoteAgent loadRemoteAgent to %s remoteagent name: %s",
        connectionInfo.c_str(), name.c_str());
    TLLM_CHECK_WITH_INFO(!ip.empty() && !port.empty(), "loadRemoteAgent get empty ip or port, connectionInfo: %s",
        connectionInfo.c_str());
    nixl_opt_args_t md_extra_params;
    md_extra_params.ipAddr = ip;
    md_extra_params.port = std::stoi(port);
    auto status = mRawAgent->fetchRemoteMD(name, &md_extra_params);
    TLLM_CHECK_WITH_INFO(
        status == NIXL_SUCCESS, "fetchRemoteMD failed with status: %s", nixlEnumStrings::statusStr(status).c_str());
    // status = mRawAgent->sendLocalMD(&md_extra_params);
    // TLLM_CHECK_WITH_INFO(
    //     status == NIXL_SUCCESS, "sendLocalMD failed with status: %s", nixlEnumStrings::statusStr(status).c_str());

    status = NIXL_ERR_NOT_FOUND;
    nixl_xfer_dlist_t descs{DRAM_SEG};
    while (status == NIXL_ERR_NOT_FOUND)
    {
        status = mRawAgent->checkRemoteMD(name, descs);
        TLLM_CHECK_WITH_INFO(status == NIXL_SUCCESS || status == NIXL_ERR_NOT_FOUND,
            "checkRemoteMD failed with status: %s", nixlEnumStrings::statusStr(status).c_str());
        if (status == NIXL_ERR_NOT_FOUND)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    TLLM_LOG_DEBUG(mRank,
        "NixlTransferAgent::loadRemoteAgent loadRemoteAgent to %s remoteagent name: %s success status: %s",
        connectionInfo.c_str(), name.c_str(), nixlEnumStrings::statusStr(status).c_str());
}

bool NixlTransferAgent::checkRemoteDescs(std::string const& name, MemoryDescs const& memoryDescs)
{
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::checkRemoteDescs called after shutdown");
    std::shared_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlTransferAgent::checkRemoteDescs called after shutdown");
    static VramRegionMap const kEmptyMap;
    auto const remoteIt = mRemoteVramRegionInfo.find(name);
    auto const& remoteRegionMap = (remoteIt != mRemoteVramRegionInfo.end()) ? remoteIt->second : kEmptyMap;
    auto const splitDescs = VmmDescSplitter::splitDescsWithRegionMap(memoryDescs, remoteRegionMap);
    auto status = mRawAgent->checkRemoteMD(name, NixlHelper::convertXferDist(splitDescs));
    TLLM_CHECK_WITH_INFO(status == NIXL_SUCCESS || status == NIXL_ERR_NOT_FOUND, "checkRemoteMD failed with status: %s",
        nixlEnumStrings::statusStr(status).c_str());
    return status == NIXL_SUCCESS;
}

void NixlTransferAgent::shutdown() noexcept
{
    mShutdown.store(true);
    // Public calls check intent before locking so they cannot replenish readers while this drains.
    // Concurrent shutdown callers wait here and observe mRawAgent reset after teardown completes.
    std::unique_lock<std::shared_mutex> lock(mLock);
    if (!mRawAgent)
    {
        return;
    }
    TLLM_LOG_DEBUG("NixlTransferAgent::shutdown");

#ifdef TLLM_BOUNCE_V2
    // Stop the bounce transport first: its IO/scatter threads poll mRawAgent (getXferStatus),
    // so they must be joined before the agent is torn down. Failing pending futures here means
    // no submit() waiter hangs across shutdown.
    if (mBounce && mBounce->transport)
    {
        mBounce->transport->shutdown();
    }
    mBounce.reset();
#endif

    if (mRawAgent)
    {
        // Inline invalidate: invalidateRemoteAgent() would re-enter the non-recursive lock.
        auto const invalidatePeer = [this](std::string const& name)
        {
            try
            {
                mRawAgent->invalidateRemoteMD(name);
            }
            catch (std::exception const& e)
            {
                TLLM_LOG_WARNING(
                    "NixlTransferAgent::shutdown: invalidateRemoteMD(%s) threw: %s", name.c_str(), e.what());
            }
            catch (...)
            {
            }
        };
        for (auto const& [name, _] : mRemoteVramRegionInfo)
        {
            invalidatePeer(name);
        }
        for (auto const& [name, _] : mRemoteDramRegionInfo)
        {
            if (mRemoteVramRegionInfo.find(name) == mRemoteVramRegionInfo.end())
            {
                invalidatePeer(name);
            }
        }
    }

    mExtraParams.backends.clear();
    mRawBackend = nullptr;
    try
    {
        mRawAgent.reset();
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING("NixlTransferAgent::shutdown: ~nixlAgent threw: %s", e.what());
    }
    catch (...)
    {
        TLLM_LOG_WARNING("NixlTransferAgent::shutdown: ~nixlAgent threw unknown exception");
    }
    mLocalVramRegionInfo.clear();
    mRemoteVramRegionInfo.clear();
    mLocalDramRegionInfo.clear();
    mRemoteDramRegionInfo.clear();
    mLocalVerifiedDramSlabs.clear();
    mRemoteVerifiedDramSlabs.clear();
}

NixlTransferAgent::~NixlTransferAgent()
{
    TLLM_LOG_DEBUG("NixlTransferAgent::~NixlTransferAgent");
    shutdown();
}

NixlLoopbackAgent::NixlLoopbackAgent(BaseAgentConfig const& config)
    : mName{config.mName}
{
    nixlAgentConfig nixlConfig{config.useProgThread};
    nixlBackendH* backend;
    nixl_status_t status;
    nixl_b_params_t init;

    mRawAgent = std::make_shared<nixlAgent>(config.mName, std::move(nixlConfig));
    init["batch_pool_size"] = std::to_string(8);
    init["batch_limit"] = std::to_string(128);
    init["max_request_size"] = std::to_string(16 * 1024 * 1024);

    if (config.multiThread)
    {
        status = mRawAgent->createBackend("GDS_MT", init, backend);
        if (status != NIXL_SUCCESS || !backend)
            TLLM_THROW("Failed to create NIXL GDS_MT backend, status = %d", status);
    }
    else
    {
        status = mRawAgent->createBackend("GDS", init, backend);
        if (status != NIXL_SUCCESS || !backend)
            TLLM_THROW("Failed to create NIXL GDS backend, status = %d", status);
    }
}

void NixlLoopbackAgent::shutdown() noexcept
{
    // unique_lock drains all in-flight shared_lock holders before destroying the agent.
    std::unique_lock<std::shared_mutex> lock(mLock);
    if (mShutdown.exchange(true))
    {
        return;
    }
    try
    {
        mRawAgent.reset();
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING("NixlLoopbackAgent::shutdown: ~nixlAgent threw: %s", e.what());
    }
    catch (...)
    {
        TLLM_LOG_WARNING("NixlLoopbackAgent::shutdown: ~nixlAgent threw unknown exception");
    }
}

NixlLoopbackAgent::~NixlLoopbackAgent()
{
    shutdown();
}

int NixlLoopbackAgent::registerMemory(MemoryDescs const& descs)
{
    nixl_status_t status = mRawAgent->registerMem(NixlHelper::convertRegDlist(descs));
    if (status != NIXL_SUCCESS)
        return -1;

    return 0;
}

int NixlLoopbackAgent::deregisterMemory(MemoryDescs const& descs)
{
    nixl_status_t status = mRawAgent->deregisterMem(NixlHelper::convertRegDlist(descs));
    if (status != NIXL_SUCCESS)
        return -1;

    return 0;
}

int NixlLoopbackAgent::registerFiles(FileDescs const& descs)
{
    nixl_status_t status = mRawAgent->registerMem(NixlHelper::convertRegDlist(descs));
    if (status != NIXL_SUCCESS)
        return -1;

    return 0;
}

int NixlLoopbackAgent::deregisterFiles(FileDescs const& descs)
{
    nixl_status_t status = mRawAgent->deregisterMem(NixlHelper::convertRegDlist(descs));
    if (status != NIXL_SUCCESS)
        return -1;

    return 0;
}

std::unique_ptr<TransferStatus> NixlLoopbackAgent::submitLoopbackRequests(
    MemoryDescs const& memoryDescs, FileDescs const& fileDescs, bool isOffload)
{
    nixl_xfer_dlist_t vram_seg = NixlHelper::convertXferDist(memoryDescs);
    nixl_xfer_dlist_t file_seg = NixlHelper::convertXferDist(fileDescs);
    nixl_xfer_dlist_t& src = isOffload ? vram_seg : file_seg;
    nixl_xfer_dlist_t& dst = isOffload ? file_seg : vram_seg;
    nixl_xfer_op_t op = isOffload ? NIXL_WRITE : NIXL_READ;
    nixlXferReqH* handle = nullptr;

    nixl_status_t status = mRawAgent->createXferReq(op, src, dst, mName, handle);
    TLLM_CHECK(status == NIXL_SUCCESS && handle);
    status = mRawAgent->postXferReq(handle);
    TLLM_CHECK(status == NIXL_IN_PROG);

    return std::make_unique<NixlTransferStatus>(std::weak_ptr<nixlAgent>(mRawAgent), handle);
}

void NixlLoopbackAgent::executeLoopbackRequest(
    MemoryDescs const& memoryDescs, FileDescs const& fileDescs, bool isOffload)
{
    std::shared_lock<std::shared_mutex> lock(mLock);
    TLLM_CHECK_WITH_INFO(!mShutdown.load(), "NixlLoopbackAgent::executeLoopbackRequest called after shutdown");
    bool fallback = false;
    int ret;

    ret = this->registerFiles(fileDescs);
    if (ret < 0)
    { // register can fail if no GDS support
        TLLM_LOG_DEBUG("NIXL GDS register files failed, using POSIX fallback");
        fallback = true;
    }
    else
    {
        ret = this->registerMemory(memoryDescs);
        if (ret < 0)
        { // register can fail if no GDS support
            TLLM_LOG_DEBUG("NIXL GDS register memory failed, using POSIX fallback");
            this->deregisterFiles(fileDescs);
            fallback = true;
        }
    }

    if (fallback)
    {
        if (isOffload)
        {
            NixlHelper::posixGpuToFileFallback(memoryDescs, fileDescs);
        }
        else
        {
            NixlHelper::posixFileToGpuFallback(memoryDescs, fileDescs);
        }

        return;
    }

    std::unique_ptr<TransferStatus> status = this->submitLoopbackRequests(memoryDescs, fileDescs, isOffload);
    TLLM_CHECK_WITH_INFO(status != nullptr, "submitLoopbackRequests failed");
    TransferState transferState = status->wait();
    TLLM_CHECK_WITH_INFO(transferState == TransferState::kSUCCESS, "submitLoopbackRequests failed");

    this->deregisterMemory(memoryDescs);
    this->deregisterFiles(fileDescs);
}

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type-c-linkage"
#endif

extern "C"
{
    std::unique_ptr<BaseTransferAgent> createNixlTransferAgent(BaseAgentConfig const* config)
    {
        TLLM_CHECK(config);
        return std::make_unique<NixlTransferAgent>(*config);
    }
}

extern "C"
{
    std::shared_ptr<BaseLoopbackAgent> createNixlLoopbackAgent(BaseAgentConfig const* config)
    {
        TLLM_CHECK(config);
        return std::make_shared<NixlLoopbackAgent>(*config);
    }

    bool initNixlWrapperThreadLoggerWithoutCuda(int level, int rank) noexcept
    {
        try
        {
            common::Logger::ThreadInitConfig cfg{};
            cfg.level = static_cast<common::Logger::Level>(level);
            cfg.rank = rank;
            common::Logger::ensureCurrentThreadInitializedWithoutCuda(cfg);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

} // namespace tensorrt_llm::executor::kv_cache
