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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopyStats.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fallbackReason.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/reaper.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/regionMapping.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Where the remote descriptors of a request lie in this process, with a pin on every mapping they touch.
struct ResolvedRemote
{
    //! Local address of each remote descriptor (unset for zero-length ones).
    std::vector<std::uint64_t> local;
    //! The mapping of each remote descriptor (nullptr for zero-length ones).
    std::vector<RegionMapping const*> mappingOfDesc;
    //! One pin per mapping that the descriptors touch.
    std::vector<std::shared_ptr<RegionMapping>> pins;
    //! The peer entry the pins came from; a copy failure disables that entry only.
    std::uint64_t generation{0};
};

//! The peers this agent copies to, and their mappings, per (peer, region).
//!
//! Region states: IMPORTING (one background thread maps it), READY (mapped; requests can use it) and DORMANT. A
//! DORMANT region was unmapped after the peer was idle; the next request to the peer imports it again. A peer is
//! usable or blocked: blocked after an import failed (peer_failed) or a copy failed (peer_disabled), until it
//! publishes a different export. Every mapping that leaves READY is retired. Retirement removes it from the table
//! under the lock that requests hold when they pin it. The reaper then unmaps it when no request references it.
class PeerTable
{
public:
    struct Options
    {
        std::string agentName;
        //! The export header of this agent. A POSIX_FD peer must run on its host, as its user, on a GPU that NVLink
        //! connects to its GPU.
        ExportHeader localHeader;
        double idleUnmapTimeoutS;
        //! How often the import thread looks for idle peers.
        std::chrono::milliseconds idleScanPeriod;
        std::chrono::milliseconds fdFetchTimeout;
    };

    PeerTable(Options options, std::shared_ptr<DeviceContext> device, std::shared_ptr<Reaper> reaper);
    ~PeerTable();
    PeerTable(PeerTable const&) = delete;
    PeerTable& operator=(PeerTable const&) = delete;

    //! A peer's AgentDesc was loaded with this export (empty: the peer has no export). Retires changed and removed
    //! regions before it returns and queues the import of new and changed ones.
    void load(std::string const& peer, std::string const& blob);

    //! Remove the peer and retire all of its mappings.
    void invalidate(std::string const& peer);

    //! Translate the remote descriptors of a request to `peer` and pin the mappings they touch. Returns kNone on
    //! success, else the fallback reason.
    [[nodiscard]] FallbackReason resolve(
        std::string const& peer, std::vector<MemoryDesc> const& remoteDescs, ResolvedRemote& out);

    //! A copy to the peer entry `generation` of `peer` failed: block the peer.
    void disable(std::string const& peer, std::uint64_t generation, std::string const& reason);

    //! The background import pauses between chunks while a NIXL remote load is in progress (see
    //! DirectPeerCopy::remoteLoadScope()).
    void remoteLoadStarted();
    void remoteLoadFinished();

    //! Stop the import thread (pending imports are dropped).
    void stopImports();

    //! Remove every peer and retire every mapping.
    void retireAll();

    [[nodiscard]] bool peerReady(std::string const& peer) const;
    void addStats(DirectPeerCopyStats& stats) const;

private:
    enum class RegionState
    {
        kImporting,
        kReady,
        kDormant,
    };

    using Key = std::pair<std::uint64_t, std::uint64_t>;

    struct RegionSlot
    {
        ExportedRegion region;
        RegionState state{RegionState::kImporting};
        //! Identifies the import job that can publish this slot. Every retire takes a new one.
        std::uint64_t ticket{0};
        std::shared_ptr<RegionMapping> mapping;
    };

    struct PeerEntry
    {
        std::uint64_t generation{0};
        std::string blob;
        ExportHeader header;
        //! kNone while the peer is usable, else the fallback reason of its writes: kPeerFailed or kPeerDisabled.
        FallbackReason blocked{FallbackReason::kNone};
        std::map<Key, RegionSlot> slots;
        std::atomic<std::int64_t> lastUseNs{0};
        std::chrono::steady_clock::time_point importStarted;
        bool readyLogged{false};
    };

    struct ImportJob
    {
        std::string peer;
        std::uint64_t ticket{0};
        Key key;
        ExportHeader header;
        ExportedRegion region;
    };

    //! Runs the queued imports, and the idle scan every idleScanPeriod.
    void runImports();
    void importOne(ImportJob const& job);
    [[nodiscard]] bool isCurrent(ImportJob const& job) const;
    [[nodiscard]] bool isCurrentLocked(ImportJob const& job) const;
    void publish(ImportJob const& job, ImportOutcome outcome);
    void fail(ImportJob const& job, ImportOutcome const& outcome);
    void wakeDormant(std::string const& peer);
    void yieldToRemoteLoads(std::function<bool()> const& cancelled);
    //! Retire the mappings of peers that no copy used for the idle timeout.
    void scanIdle();

    //! Retire the mapping of `slot` and cancel its import (caller holds mMutex exclusively). The last reference to
    //! the mapping can go under the lock: while the reaper runs, the deleter only queues the mapping. No retire runs
    //! after Reaper::stop(): shutdown() retires every mapping first.
    void retireSlotLocked(RegionSlot& slot);
    //! Retire every slot of `entry` and remove them.
    void retirePeerLocked(PeerEntry& entry);
    //! Queue an import for `slot` of `entry` (caller holds mMutex exclusively).
    void queueImportLocked(
        std::string const& peer, PeerEntry& entry, Key const& key, RegionSlot& slot, std::vector<ImportJob>& jobs);
    //! Keep the slots whose region is unchanged, queue imports for new and changed regions, and retire the other slots
    //! (caller holds mMutex exclusively).
    void diffRegionsLocked(std::string const& peer, PeerEntry& entry, std::vector<ExportedRegion> regions,
        bool sameExporter, std::vector<ImportJob>& jobs);
    void enqueue(std::vector<ImportJob> jobs);

    Options mOptions;
    std::shared_ptr<DeviceContext> mDevice;
    std::shared_ptr<Reaper> mReaper;

    //! Guards the table and the import failure counts. resolve() holds it shared while it pins mappings; every
    //! retire path holds it exclusively.
    mutable std::shared_mutex mMutex;
    std::unordered_map<std::string, std::unique_ptr<PeerEntry>> mPeers;
    std::uint64_t mNextGeneration{0};
    std::uint64_t mNextTicket{0};
    std::set<std::string> mWarnedWithoutExport;
    std::map<std::string, std::uint64_t> mImportFailures;

    std::mutex mQueueMutex;
    std::condition_variable mQueueCv;
    std::deque<ImportJob> mQueue;
    std::atomic<bool> mStopping{false};
    std::thread mImportThread;

    std::mutex mRemoteLoadMutex;
    std::condition_variable mRemoteLoadCv;
    int mRemoteLoads{0};
};

} // namespace tensorrt_llm::executor::kv_cache::direct
