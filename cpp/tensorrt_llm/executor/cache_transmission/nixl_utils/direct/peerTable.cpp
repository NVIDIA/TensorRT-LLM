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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/peerTable.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/addressRanges.h"

#include <algorithm>
#include <array>
#include <exception>
#include <optional>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

using Clock = std::chrono::steady_clock;

constexpr std::chrono::milliseconds kRemoteLoadPoll{5};
//! 100 years: beyond the life of any process. A larger idle timeout would overflow its count of nanoseconds.
constexpr double kMaxIdleUnmapTimeoutS = 100.0 * 365 * 24 * 3600;

std::int64_t nowNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

bool sameGpu(ExportHeader const& a, ExportHeader const& b)
{
    static std::array<std::uint8_t, 16> const kNoUuid{};
    return a.gpuUuid != kNoUuid && a.gpuUuid == b.gpuUuid;
}

double gib(std::uint64_t bytes)
{
    return static_cast<double>(bytes) / static_cast<double>(1ULL << 30);
}

//! Why this process cannot map the POSIX_FD regions of `peer`, or nullopt when it can. The peer must run on this host
//! as this user, with a handle server. Its GPU must be this GPU or a GPU that NVLink connects to it.
std::optional<ImportFailure> posixFdIneligibility(
    ExportHeader const& local, ExportHeader const& peer, CudaDriverOps const& ops)
{
    if (peer.bootId.empty() || peer.bootId != local.bootId)
    {
        return ImportFailure{"posix_fd_other_host", "the peer runs on another host"};
    }
    if (peer.uid != local.uid)
    {
        return ImportFailure{"posix_fd_other_user", "the peer runs as uid " + std::to_string(peer.uid)};
    }
    if (peer.socketAddress.empty())
    {
        return ImportFailure{"posix_fd_no_handle_server", "the peer has no handle server"};
    }
    if (sameGpu(local, peer)
        || (ops.nvlinkConnected != nullptr && ops.nvlinkConnected(local.pciBusId.c_str(), peer.pciBusId.c_str())))
    {
        return std::nullopt;
    }
    return ImportFailure{
        "posix_fd_no_nvlink", "NVML reports no NVLink path from GPU " + local.pciBusId + " to GPU " + peer.pciBusId};
}

} // namespace

PeerTable::PeerTable(Options options, std::shared_ptr<DeviceContext> device, std::shared_ptr<Reaper> reaper)
    : mOptions{std::move(options)}
    , mDevice{std::move(device)}
    , mReaper{std::move(reaper)}
{
    mImportThread = std::thread([this] { runImports(); });
}

PeerTable::~PeerTable()
{
    stopImports();
}

void PeerTable::stopImports()
{
    {
        std::lock_guard<std::mutex> lock(mQueueMutex);
        mStopping.store(true, std::memory_order_release);
        mQueue.clear();
    }
    mQueueCv.notify_all();
    mRemoteLoadCv.notify_all();
    if (mImportThread.joinable())
    {
        mImportThread.join();
    }
}

void PeerTable::retireSlotLocked(RegionSlot& slot)
{
    if (slot.mapping)
    {
        slot.mapping->markRetired();
        slot.mapping.reset();
    }
    // A new ticket makes any import job of this slot stale.
    slot.ticket = ++mNextTicket;
}

void PeerTable::retirePeerLocked(PeerEntry& entry)
{
    for (auto& [key, slot] : entry.slots)
    {
        retireSlotLocked(slot);
    }
    entry.slots.clear();
}

void PeerTable::queueImportLocked(
    std::string const& peer, PeerEntry& entry, Key const& key, RegionSlot& slot, std::vector<ImportJob>& jobs)
{
    slot.state = RegionState::kImporting;
    slot.ticket = ++mNextTicket;
    if (jobs.empty())
    {
        entry.importStarted = Clock::now();
        entry.readyLogged = false;
    }
    jobs.push_back(ImportJob{peer, slot.ticket, key, entry.header, slot.region});
}

void PeerTable::enqueue(std::vector<ImportJob> jobs)
{
    if (jobs.empty())
    {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mQueueMutex);
        if (mStopping.load(std::memory_order_acquire))
        {
            return;
        }
        for (auto& job : jobs)
        {
            mQueue.push_back(std::move(job));
        }
    }
    mQueueCv.notify_one();
}

void PeerTable::load(std::string const& peer, std::string const& blob)
{
    std::optional<PeerExport> exported;
    if (!blob.empty())
    {
        exported = decodeExport(blob);
    }
    std::optional<ImportFailure> ineligible;
    if (exported
        && std::any_of(exported->regions.begin(), exported->regions.end(),
            [](ExportedRegion const& region) { return region.handleType == HandleType::kPosixFd; }))
    {
        ineligible = posixFdIneligibility(mOptions.localHeader, exported->header, mDevice->ops());
    }

    std::vector<ImportJob> jobs;
    {
        std::unique_lock<std::shared_mutex> lock(mMutex);
        if (!exported)
        {
            if (auto it = mPeers.find(peer); it != mPeers.end())
            {
                retirePeerLocked(*it->second);
                mPeers.erase(it);
            }
            if (mWarnedWithoutExport.insert(peer).second)
            {
                if (blob.empty())
                {
                    TLLM_LOG_WARNING(
                        "DirectPeerCopy(%s): peer %s exports no KV memory for direct peer copy; its writes use bounce "
                        "or NIXL. Turn on direct peer copy on the peer. If it is on, find 'is not exported' in the "
                        "peer's log.",
                        mOptions.agentName.c_str(), peer.c_str());
                }
                else
                {
                    TLLM_LOG_WARNING(
                        "DirectPeerCopy(%s): peer %s has a direct peer copy export that this build cannot read; its "
                        "writes use bounce or NIXL",
                        mOptions.agentName.c_str(), peer.c_str());
                }
            }
            return;
        }
        // A new peer on the GPU of a known peer replaces it: the old one is gone, for example restarted on that GPU.
        for (auto it = mPeers.begin(); it != mPeers.end();)
        {
            if (it->first != peer && sameGpu(it->second->header, exported->header))
            {
                TLLM_LOG_INFO("DirectPeerCopy(%s): peer %s uses the GPU of peer %s; unmapping %s",
                    mOptions.agentName.c_str(), peer.c_str(), it->first.c_str(), it->first.c_str());
                retirePeerLocked(*it->second);
                it = mPeers.erase(it);
            }
            else
            {
                ++it;
            }
        }
        auto& owner = mPeers[peer];
        if (owner && owner->blob == blob)
        {
            return;
        }
        // A blocked peer starts over with a new export.
        if (!owner || owner->blocked != FallbackReason::kNone)
        {
            if (owner)
            {
                retirePeerLocked(*owner);
            }
            owner = std::make_unique<PeerEntry>();
            owner->generation = ++mNextGeneration;
        }
        auto& entry = *owner;
        bool const sameExporter = entry.header.exporterId == exported->header.exporterId;
        entry.blob = blob;
        entry.header = exported->header;
        if (ineligible)
        {
            retirePeerLocked(entry);
            entry.blocked = FallbackReason::kPeerFailed;
            TLLM_LOG_INFO("DirectPeerCopy(%s): peer %s is not mapped (%s: %s); its writes use bounce or NIXL",
                mOptions.agentName.c_str(), peer.c_str(), ineligible->key.c_str(), ineligible->detail.c_str());
            ++mImportFailures[ineligible->key];
            return;
        }
        diffRegionsLocked(peer, entry, std::move(exported->regions), sameExporter, jobs);
    }
    enqueue(std::move(jobs));
}

void PeerTable::diffRegionsLocked(std::string const& peer, PeerEntry& entry, std::vector<ExportedRegion> regions,
    bool sameExporter, std::vector<ImportJob>& jobs)
{
    std::map<Key, RegionSlot> slots;
    for (auto& region : regions)
    {
        Key const key{region.base, region.size};
        // A registration never changes, so one exporter and one epoch mean the same physical memory.
        if (auto old = entry.slots.find(key);
            sameExporter && old != entry.slots.end() && old->second.region.epoch == region.epoch)
        {
            slots.emplace(key, std::move(old->second));
            entry.slots.erase(old);
            continue;
        }
        auto& slot = slots[key];
        slot.region = std::move(region);
        queueImportLocked(peer, entry, key, slot, jobs);
    }
    // What is left changed or disappeared.
    retirePeerLocked(entry);
    entry.slots = std::move(slots);
}

void PeerTable::invalidate(std::string const& peer)
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    if (auto it = mPeers.find(peer); it != mPeers.end())
    {
        retirePeerLocked(*it->second);
        mPeers.erase(it);
    }
}

FallbackReason PeerTable::resolve(
    std::string const& peer, std::vector<MemoryDesc> const& remoteDescs, ResolvedRemote& out)
{
    out.local.assign(remoteDescs.size(), 0);
    out.mappingOfDesc.assign(remoteDescs.size(), nullptr);
    out.pins.clear();
    bool dormant = false;
    FallbackReason reason = FallbackReason::kNone;
    {
        std::shared_lock<std::shared_mutex> lock(mMutex);
        auto it = mPeers.find(peer);
        if (it == mPeers.end())
        {
            return FallbackReason::kPeerUnknown;
        }
        auto& entry = *it->second;
        if (entry.blocked != FallbackReason::kNone)
        {
            return entry.blocked;
        }
        RegionSlot const* slot = nullptr;
        for (std::size_t i = 0; i < remoteDescs.size(); ++i)
        {
            std::uint64_t const address = remoteDescs[i].getAddr();
            std::uint64_t const length = remoteDescs[i].getLen();
            if (length == 0)
            {
                continue;
            }
            if (slot == nullptr || !rangeContains(slot->region.base, slot->region.size, address, length))
            {
                auto const found = findContaining(entry.slots, address, length);
                slot = found == entry.slots.end() ? nullptr : &found->second;
                if (slot == nullptr)
                {
                    reason = FallbackReason::kRemoteNotMapped;
                    break;
                }
                if (slot->state != RegionState::kReady)
                {
                    dormant = slot->state == RegionState::kDormant;
                    reason = FallbackReason::kPeerImporting;
                    break;
                }
                addPinOnce(out.pins, slot->mapping);
            }
            out.mappingOfDesc[i] = slot->mapping.get();
            out.local[i] = slot->mapping->translate(address);
        }
        if (reason == FallbackReason::kNone)
        {
            entry.lastUseNs.store(nowNanos(), std::memory_order_relaxed);
            out.generation = entry.generation;
            return FallbackReason::kNone;
        }
    }
    out.pins.clear();
    if (dormant)
    {
        wakeDormant(peer);
    }
    return reason;
}

void PeerTable::wakeDormant(std::string const& peer)
{
    std::vector<ImportJob> jobs;
    {
        std::unique_lock<std::shared_mutex> lock(mMutex);
        auto it = mPeers.find(peer);
        if (it == mPeers.end() || it->second->blocked != FallbackReason::kNone)
        {
            return;
        }
        auto& entry = *it->second;
        for (auto& [key, slot] : entry.slots)
        {
            if (slot.state == RegionState::kDormant)
            {
                queueImportLocked(peer, entry, key, slot, jobs);
            }
        }
        if (!jobs.empty())
        {
            TLLM_LOG_INFO("DirectPeerCopy(%s): peer %s is written again; importing %zu idle-unmapped regions",
                mOptions.agentName.c_str(), peer.c_str(), jobs.size());
        }
    }
    enqueue(std::move(jobs));
}

void PeerTable::disable(std::string const& peer, std::uint64_t generation, std::string const& reason)
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    auto it = mPeers.find(peer);
    if (it == mPeers.end() || it->second->generation != generation || it->second->blocked != FallbackReason::kNone)
    {
        return;
    }
    retirePeerLocked(*it->second);
    it->second->blocked = FallbackReason::kPeerDisabled;
    TLLM_LOG_WARNING(
        "DirectPeerCopy(%s): a copy to peer %s failed (%s); its writes use bounce or NIXL until it publishes a new "
        "export",
        mOptions.agentName.c_str(), peer.c_str(), reason.c_str());
}

void PeerTable::scanIdle()
{
    // Also refuses NaN, which no cast to an integer count can take.
    if (!(mOptions.idleUnmapTimeoutS > 0.0))
    {
        return;
    }
    auto const idleNs = static_cast<std::int64_t>(std::min(mOptions.idleUnmapTimeoutS, kMaxIdleUnmapTimeoutS) * 1e9);
    auto const now = nowNanos();
    std::unique_lock<std::shared_mutex> lock(mMutex);
    for (auto& [peer, entry] : mPeers)
    {
        if (entry->blocked != FallbackReason::kNone || now - entry->lastUseNs.load(std::memory_order_relaxed) < idleNs)
        {
            continue;
        }
        std::size_t unmapped = 0;
        for (auto& [key, slot] : entry->slots)
        {
            if (slot.state == RegionState::kReady)
            {
                retireSlotLocked(slot);
                slot.state = RegionState::kDormant;
                ++unmapped;
            }
        }
        if (unmapped > 0)
        {
            TLLM_LOG_INFO(
                "DirectPeerCopy(%s): peer %s was not written for %.0f s; unmapping %zu regions until its "
                "next write",
                mOptions.agentName.c_str(), peer.c_str(), mOptions.idleUnmapTimeoutS, unmapped);
        }
    }
}

void PeerTable::retireAll()
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    for (auto& [peer, entry] : mPeers)
    {
        retirePeerLocked(*entry);
    }
    mPeers.clear();
}

void PeerTable::remoteLoadStarted()
{
    std::lock_guard<std::mutex> lock(mRemoteLoadMutex);
    ++mRemoteLoads;
}

void PeerTable::remoteLoadFinished()
{
    {
        std::lock_guard<std::mutex> lock(mRemoteLoadMutex);
        --mRemoteLoads;
    }
    mRemoteLoadCv.notify_all();
}

void PeerTable::yieldToRemoteLoads(std::function<bool()> const& cancelled)
{
    std::unique_lock<std::mutex> lock(mRemoteLoadMutex);
    while (mRemoteLoads > 0 && !mStopping.load(std::memory_order_acquire) && !cancelled())
    {
        mRemoteLoadCv.wait_for(lock, kRemoteLoadPoll);
    }
}

bool PeerTable::isCurrentLocked(ImportJob const& job) const
{
    auto it = mPeers.find(job.peer);
    if (it == mPeers.end())
    {
        return false;
    }
    auto slot = it->second->slots.find(job.key);
    return slot != it->second->slots.end() && slot->second.ticket == job.ticket;
}

bool PeerTable::isCurrent(ImportJob const& job) const
{
    std::shared_lock<std::shared_mutex> lock(mMutex);
    return isCurrentLocked(job);
}

void PeerTable::runImports()
{
    auto nextScan = Clock::now() + mOptions.idleScanPeriod;
    while (true)
    {
        std::optional<ImportJob> job;
        {
            std::unique_lock<std::mutex> lock(mQueueMutex);
            mQueueCv.wait_until(
                lock, nextScan, [this] { return mStopping.load(std::memory_order_acquire) || !mQueue.empty(); });
            if (mStopping.load(std::memory_order_acquire))
            {
                return;
            }
            if (!mQueue.empty())
            {
                job = std::move(mQueue.front());
                mQueue.pop_front();
            }
        }
        if (Clock::now() >= nextScan)
        {
            try
            {
                scanIdle();
            }
            catch (std::exception const& e)
            {
                TLLM_LOG_ERROR("DirectPeerCopy(%s): the idle scan threw: %s", mOptions.agentName.c_str(), e.what());
            }
            nextScan = Clock::now() + mOptions.idleScanPeriod;
        }
        if (!job)
        {
            continue;
        }
        try
        {
            importOne(*job);
        }
        catch (std::exception const& e)
        {
            ImportOutcome outcome;
            outcome.failure = ImportFailure{"exception", e.what()};
            fail(*job, outcome);
        }
    }
}

void PeerTable::importOne(ImportJob const& job)
{
    auto const cancelled = [this, &job] { return mStopping.load(std::memory_order_acquire) || !isCurrent(job); };
    if (cancelled())
    {
        return;
    }
    ImportContext context;
    context.device = mDevice;
    context.cancelled = cancelled;
    context.yieldToRemoteLoads = [this, &cancelled] { yieldToRemoteLoads(cancelled); };
    context.fdFetchTimeout = mOptions.fdFetchTimeout;
    auto outcome = importRegion(context, job.header, job.region);
    if (outcome.cancelled)
    {
        return;
    }
    if (outcome.mapping)
    {
        publish(job, std::move(outcome));
        return;
    }
    fail(job, outcome);
}

void PeerTable::publish(ImportJob const& job, ImportOutcome outcome)
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    if (!isCurrentLocked(job))
    {
        lock.unlock();
        // Never published, so nothing references it: destroying it unmaps it.
        outcome.mapping.reset();
        return;
    }
    auto& entry = *mPeers.at(job.peer);
    auto& slot = entry.slots.at(job.key);
    slot.mapping = mReaper->track(std::move(outcome.mapping));
    slot.state = RegionState::kReady;
    entry.lastUseNs.store(nowNanos(), std::memory_order_relaxed);
    TLLM_LOG_DEBUG("DirectPeerCopy(%s): peer %s region 0x%llx mapped via %s (%zu chunks, %.3f GiB) in %.1f ms",
        mOptions.agentName.c_str(), job.peer.c_str(), static_cast<unsigned long long>(job.key.first),
        handleTypeName(job.region.handleType), slot.mapping->chunks(), gib(slot.mapping->length()),
        outcome.milliseconds);
    bool const everyRegionReady = std::all_of(entry.slots.begin(), entry.slots.end(),
        [](auto const& item) { return item.second.state == RegionState::kReady; });
    if (everyRegionReady && !entry.readyLogged)
    {
        entry.readyLogged = true;
        std::size_t chunks = 0;
        std::uint64_t bytes = 0;
        for (auto const& [key, ready] : entry.slots)
        {
            chunks += ready.mapping->chunks();
            bytes += ready.mapping->length();
        }
        double const ms = std::chrono::duration<double, std::milli>(Clock::now() - entry.importStarted).count();
        TLLM_LOG_INFO("DirectPeerCopy(%s): peer %s mapped via %s: %zu regions, %zu chunks, %.2f GiB in %.0f ms",
            mOptions.agentName.c_str(), job.peer.c_str(), handleTypeName(job.region.handleType), entry.slots.size(),
            chunks, gib(bytes), ms);
    }
}

void PeerTable::fail(ImportJob const& job, ImportOutcome const& outcome)
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    if (!isCurrentLocked(job))
    {
        return;
    }
    auto& entry = *mPeers.at(job.peer);
    retirePeerLocked(entry);
    entry.blocked = FallbackReason::kPeerFailed;
    ++mImportFailures[outcome.failure.key];
    bool const otherChannel = outcome.failure.key == "CUDA_ERROR_NOT_PERMITTED";
    TLLM_LOG_WARNING(
        "DirectPeerCopy(%s): importing peer %s via %s failed (%s: %s)%s; its writes use bounce or NIXL until it "
        "publishes a new export",
        mOptions.agentName.c_str(), job.peer.c_str(), handleTypeName(job.region.handleType),
        outcome.failure.key.c_str(), outcome.failure.detail.c_str(),
        otherChannel ? "; the peer is outside the IMEX channel of this process" : "");
}

bool PeerTable::peerReady(std::string const& peer) const
{
    std::shared_lock<std::shared_mutex> lock(mMutex);
    auto it = mPeers.find(peer);
    return it != mPeers.end() && it->second->blocked == FallbackReason::kNone && !it->second->slots.empty()
        && std::all_of(it->second->slots.begin(), it->second->slots.end(),
            [](auto const& item) { return item.second.state == RegionState::kReady; });
}

void PeerTable::addStats(DirectPeerCopyStats& stats) const
{
    std::shared_lock<std::shared_mutex> lock(mMutex);
    for (auto const& [peer, entry] : mPeers)
    {
        bool mapped = false;
        for (auto const& [key, slot] : entry->slots)
        {
            if (slot.state == RegionState::kReady)
            {
                mapped = true;
                stats.mappedBytes += slot.mapping->length();
            }
        }
        stats.mappedPeers += mapped ? 1 : 0;
    }
    stats.importFailures = mImportFailures;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
