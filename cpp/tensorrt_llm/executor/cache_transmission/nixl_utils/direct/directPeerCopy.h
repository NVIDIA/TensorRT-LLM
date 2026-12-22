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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <cuda.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

class HandleServer;
struct FdRequest;

//! Counters of one DirectPeerCopy, for logs and tests.
struct DirectPeerCopyStats
{
    std::uint64_t smKernelSubmits{0};
    std::uint64_t smKernelBytes{0};
    std::uint64_t copyEngineSubmits{0};
    std::uint64_t copyEngineBytes{0};
    //! Candidate requests that direct peer copy did not take. The first one for each reason logs a WARNING that names
    //! the reason.
    std::uint64_t fallbacks{0};
    std::uint32_t mappedPeers{0};
};

//! Why direct peer copy did not take a candidate request. The request then uses bounce or NIXL.
enum class FallbackReason
{
    kShuttingDown,
    kPeerUnknown,
    kPeerImporting,
    //! The peer was unmapped after idle time. The write starts a new import.
    kPeerIdle,
    kImportFailed,
    kMalformedRequest,
    kSrcNotRegistered,
    kDstNotMapped,
    kEnqueueFailed,
};

//! The direct peer copy transport of one NixlTransferAgent. It exports the registered VRAM of the agent and maps the
//! VRAM that peers export. It writes eligible requests with an SM kernel or the copy engine. All methods are
//! thread-safe.
//!
//! Each peer has one mapping of all the regions that it exports. onLoadRemoteAgent queues the import, and one worker
//! thread maps the regions and publishes the mapping. When a region does not map, the import unmaps the other regions,
//! and the writes to the peer use bounce or NIXL. A changed export, onInvalidateRemoteAgent, idle time and stop()
//! retire the mapping under the exclusive lock. trySubmit holds the shared lock from the lookup to its last stream
//! operation. Thus each copy that uses a retired mapping is on a copy stream before the retirement. The worker unmaps
//! the mapping after the copy streams complete the work that is on them at that time. When that is not proven, the
//! worker does not unmap it.
class DirectPeerCopy
{
public:
    //! How long stop() waits for the copies in flight unless the caller says otherwise.
    static constexpr std::chrono::milliseconds kStopTimeout{5000};

    //! Start the transport on device `deviceId`. Returns nullptr, after a WARNING that tells why, when the device
    //! cannot run it. The agent then works as without direct peer copy.
    [[nodiscard]] static std::unique_ptr<DirectPeerCopy> create(
        DirectPeerCopyConfig const& config, std::string agentName, int deviceId);

    //! Calls stop(). When stop() cannot prove that the copies are complete, the peers stay mapped: a copy can still
    //! use them.
    ~DirectPeerCopy();
    DirectPeerCopy(DirectPeerCopy const&) = delete;
    DirectPeerCopy& operator=(DirectPeerCopy const&) = delete;

    //! Memory was registered with the agent. Its VRAM regions on this device become copy sources and go into the
    //! export when they are exportable.
    void onRegisterMemory(RegisterDescs const& descs);

    //! Memory will be deregistered: remove the VRAM regions that it overlaps. The caller first ends the transfers that
    //! read them, as NIXL requires.
    void onDeregisterMemory(RegisterDescs const& descs);

    //! The export for the AgentDesc of the agent. Empty when no region is exportable.
    [[nodiscard]] std::string localExport() const;

    //! The AgentDesc of peer `name` was loaded. A changed export retires the old mapping before this returns and
    //! queues an import of the new one. An empty or unreadable export removes the peer.
    void onLoadRemoteAgent(std::string const& name, std::string const& peerExport);

    //! Remove peer `name` and retire its mapping before this returns.
    void onInvalidateRemoteAgent(std::string const& name);

    //! Write `request`, a VRAM-to-VRAM write without a sync message, directly. nullptr: nothing was enqueued, and the
    //! caller uses bounce or NIXL. Otherwise the returned status owns the write, and the caller must not submit the
    //! request elsewhere.
    [[nodiscard]] std::unique_ptr<TransferStatus> trySubmit(TransferRequest const& request);

    //! Stop direct peer copy for good: refuse later requests and loads, and stop the handle server. Then wait up to
    //! `timeout` until the copy streams are empty, and unmap every peer. Returns true when that is proven. A later
    //! call returns the same result at once.
    bool stop(std::chrono::milliseconds timeout = kStopTimeout);

    [[nodiscard]] DirectPeerCopyStats stats() const;

private:
    //! The primary context, the streams, the plan pool and the copy kernel of the device.
    struct DeviceResources;

    //! A VRAM region registered with the agent: a copy source, and its export when it has one.
    struct LocalRegion
    {
        std::uint64_t base{0};
        std::uint64_t size{0};
        std::optional<ExportedRegion> exported;
    };

    //! One exported region of a peer, mapped into this process. Chunk 0 is at `va`.
    struct MappedRegion
    {
        std::uint64_t base{0};
        std::uint64_t size{0};
        std::uint64_t chunkBase{0};
        CUdeviceptr va{0};
        std::size_t reservedBytes{0};
        //! Bytes mapped from `va` on.
        std::size_t mappedBytes{0};
    };

    enum class PeerState
    {
        kImporting,
        kReady,
        //! Unmapped after idle time. The next write starts a new import.
        kIdle,
        //! A region did not map. The peer stays on bounce or NIXL until it loads a different export.
        kFailed,
    };

    struct Peer
    {
        //! The export as the AgentDesc of the peer carries it.
        std::string encodedExport;
        std::shared_ptr<PeerExport const> exported;
        //! Identifies the latest import. The worker drops an import of an older generation.
        std::uint64_t generation{0};
        PeerState state{PeerState::kImporting};
        std::vector<MappedRegion> mapping;
        std::atomic<std::int64_t> lastWriteNs{0};
        //! Set by the first direct write that is on its stream. That write logs an INFO.
        std::atomic<bool> wroteDirectly{false};
    };

    struct ImportJob
    {
        std::string peer;
        std::uint64_t generation{0};
        std::shared_ptr<PeerExport const> exported;
    };

    //! The merged copies of a request with local addresses, or why the request cannot go direct.
    struct WritePlan
    {
        CopySegments segments;
        std::uint64_t bytes{0};
        std::optional<FallbackReason> rejected;
    };

    //! The result of submitLocked: the status of an enqueued write, or why nothing was enqueued.
    struct Submission
    {
        std::unique_ptr<TransferStatus> status;
        FallbackReason fallback{FallbackReason::kEnqueueFailed};
    };

    DirectPeerCopy(DirectPeerCopyConfig const& config, std::string agentName, int deviceId,
        std::unique_ptr<DeviceResources> device);

    //! Why a write to `peer` (nullptr: an unknown peer) cannot go direct now, or nullopt when it can.
    [[nodiscard]] std::optional<FallbackReason> peerRejectReasonLocked(Peer const* peer) const;
    //! The part of trySubmit under the shared lock, for a peer that can take the write.
    [[nodiscard]] Submission submitLocked(TransferRequest const& request, Peer& peer);
    [[nodiscard]] WritePlan planWriteLocked(TransferRequest const& request, Peer const& peer) const;
    //! Count a write that is on its stream. Log the first write to the peer whose stream calls all succeeded.
    void countSubmit(Peer& peer, std::string const& name, bool useSmKernel, std::uint64_t bytes, bool enqueued);
    //! Start a new import of `name` when it is still idle.
    void remapIdlePeer(std::string const& name);
    void logFallback(FallbackReason reason, std::string const& peer);
    //! The export of [base, base + size), or nullopt with `reason` set.
    [[nodiscard]] std::optional<ExportedRegion> probeExport(
        std::uint64_t base, std::uint64_t size, std::string& reason) const;
    //! The handle server asks for the file descriptors of `request`.
    [[nodiscard]] std::vector<int> exportFds(FdRequest const& request) const;
    void queueImportLocked(std::string const& name, Peer& peer);
    void retireLocked(Peer& peer);
    [[nodiscard]] bool waitStreamsEmpty(std::chrono::milliseconds timeout) const;

    // The worker thread.
    void runWorker();
    //! Tell the worker to exit, and join it. The worker leaves the retired regions as they are.
    void stopWorker();
    //! Wait until the copy streams complete the work that is on them now. Returns CUDA_SUCCESS, or the error that
    //! prevents the proof.
    [[nodiscard]] CUresult waitQueuedCopies() const;
    //! Unmap `regions` after the copy streams complete the work that is on them now. When that is not proven, the
    //! regions stay mapped.
    void unmapAfterCopies(std::vector<MappedRegion> const& regions) const;
    void importPeer(ImportJob const& job);
    //! Map every chunk of `region`. Returns an empty string, or what failed. `mapped` tells what to undo.
    [[nodiscard]] std::string mapRegion(ImportJob const& job, ExportedRegion const& region, MappedRegion& mapped) const;
    [[nodiscard]] bool isCurrent(ImportJob const& job) const;
    void unmapIdlePeers();
    static void unmap(MappedRegion const& region) noexcept;

    DirectPeerCopyConfig const mConfig;
    std::string const mAgentName;
    int const mDeviceId;
    std::unique_ptr<DeviceResources const> const mDevice;
    //! Random. It names the handle server of this agent.
    std::uint64_t const mExporterId;
    //! Random. The handle server and its clients prove with it that they hold the export.
    ExportSecret const mSecret;
    std::atomic<std::size_t> mNextCopyEngineStream{0};

    //! Guards the local regions, the peers and the handle server. trySubmit holds it shared.
    mutable std::shared_mutex mMutex;
    std::vector<LocalRegion> mLocal;
    std::uint64_t mNextEpoch{0};
    std::unordered_map<std::string, Peer> mPeers;
    std::uint64_t mNextGeneration{0};
    std::unique_ptr<HandleServer> mHandleServer;
    //! Set by stop() under mMutex.
    std::atomic<bool> mStopped{false};

    //! Serializes stop().
    std::mutex mStopMutex;
    //! The result of the first stop(): whether it proved every copy complete.
    std::optional<bool> mStopResult;

    std::mutex mWorkerMutex;
    std::condition_variable mWorkerCv;
    std::deque<ImportJob> mJobs;
    std::vector<MappedRegion> mRetired;
    bool mExitWorker{false};
    std::thread mWorker;

    std::atomic<std::uint64_t> mSmKernelSubmits{0};
    std::atomic<std::uint64_t> mSmKernelBytes{0};
    std::atomic<std::uint64_t> mCopyEngineSubmits{0};
    std::atomic<std::uint64_t> mCopyEngineBytes{0};
    std::atomic<std::uint64_t> mFallbacks{0};
};

} // namespace tensorrt_llm::executor::kv_cache::direct
