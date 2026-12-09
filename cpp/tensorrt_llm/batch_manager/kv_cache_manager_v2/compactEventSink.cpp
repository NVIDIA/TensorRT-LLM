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

#include "kv_cache_manager_v2/compactEventSink.h"
#include "kv_cache_manager_v2/page.h"
#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

size_t nextPowerOfTwo(size_t value) noexcept
{
    if (value <= 2)
    {
        return 2;
    }
    size_t p = 1;
    while (p < value && p < (size_t{1} << 62))
    {
        p <<= 1;
    }
    return p;
}

uint64_t steadyNowNs() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

uint32_t computeExactEnd(Block const& block, CommittedPage const& page) noexcept
{
    int64_t const start = static_cast<int64_t>(block.ordinal().value()) * static_cast<int64_t>(block.tokensPerBlock());
    int64_t const end = std::max<int64_t>(0, start + static_cast<int64_t>(page.numTokensInBlock));
    return static_cast<uint32_t>(std::min<int64_t>(end, std::numeric_limits<uint32_t>::max()));
}

} // namespace

std::vector<uint8_t> CompactEventBatch::serialize() const
{
    size_t const payloadBytes = events.size() * sizeof(CompactKvEvent);
    std::vector<uint8_t> out(sizeof(CompactEventBatchHeader) + payloadBytes);
    std::memcpy(out.data(), &header, sizeof(CompactEventBatchHeader));
    if (payloadBytes > 0)
    {
        std::memcpy(out.data() + sizeof(CompactEventBatchHeader), events.data(), payloadBytes);
    }
    return out;
}

CompactEventSink::CompactEventSink(CompactEventSinkConfig config)
    : mConfig(config)
{
    TLLM_CHECK_WITH_INFO(mConfig.ringCapacity > 0, "CompactEventSink: ringCapacity must be positive");
    TLLM_CHECK_WITH_INFO(mConfig.maxBatchEvents > 0, "CompactEventSink: maxBatchEvents must be positive");
    mConfig.ringCapacity = nextPowerOfTwo(mConfig.ringCapacity);
    mConfig.maxReplayBytes = std::min(mConfig.maxReplayBytes, kMaxReplayBytesLimit);
    mMask = mConfig.ringCapacity - 1;
    mRing.resize(mConfig.ringCapacity);
}

CompactEventSink::~CompactEventSink()
{
    stopBackgroundPublisher();
}

void CompactEventSink::setWatermarkProvider(WatermarkProvider provider)
{
    std::lock_guard<std::mutex> lock(mConsumerMutex);
    mWatermarkProvider = std::move(provider);
}

void CompactEventSink::startBackgroundPublisher(BatchCallback callback)
{
    TLLM_CHECK_WITH_INFO(static_cast<bool>(callback), "CompactEventSink: batch callback must not be empty");
    stopBackgroundPublisher();
    mBatchCallback = std::move(callback);
    mStopRequested.store(false, std::memory_order_release);
    mPublisherRunning.store(true, std::memory_order_release);
    mPublisherThread = std::thread([this]() { backgroundLoop(); });
}

void CompactEventSink::stopBackgroundPublisher()
{
    if (mPublisherThread.joinable())
    {
        mStopRequested.store(true, std::memory_order_release);
        mPublisherThread.join();
    }
    mPublisherRunning.store(false, std::memory_order_release);
}

bool CompactEventSink::backgroundPublisherRunning() const noexcept
{
    return mPublisherRunning.load(std::memory_order_acquire);
}

void CompactEventSink::pushEvent(CompactKvEvent const& ev) noexcept
{
    uint64_t const w = mWritePos.load(std::memory_order_relaxed);
    uint64_t const r = mReadPos.load(std::memory_order_acquire);
    if (w - r >= mConfig.ringCapacity)
    {
        mDroppedEvents.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    mRing[w & mMask] = ev;
    mWritePos.store(w + 1, std::memory_order_release);
    mEmittedEvents.fetch_add(1, std::memory_order_relaxed);
}

void CompactEventSink::addStoredBlock(Block const& block)
{
    for (LifeCycleId lc{0}; lc < block.storage.size(); ++lc)
    {
        CommittedPage const* const page = block.getPage(lc);
        if (page == nullptr)
        {
            continue;
        }
        CompactKvEvent ev{};
        ev.setBlockKey(block.key);
        ev.op = static_cast<uint8_t>(CompactEventOp::kBlockStored);
        ev.tier = static_cast<uint8_t>(page->cacheLevel.value());
        ev.priority = static_cast<uint8_t>(page->priority());
        ev.group = static_cast<uint8_t>(lc.value());
        ev.exactEnd = computeExactEnd(block, *page);
        pushEvent(ev);
    }
}

void CompactEventSink::addStoredLifeCycle(Block const& block, LifeCycleId lifeCycle)
{
    if (lifeCycle.value() < 0 || lifeCycle >= block.storage.size())
    {
        return;
    }
    CommittedPage const* const page = block.getPage(lifeCycle);
    if (page == nullptr)
    {
        return;
    }
    CompactKvEvent ev{};
    ev.setBlockKey(block.key);
    ev.op = static_cast<uint8_t>(CompactEventOp::kBlockStored);
    ev.tier = static_cast<uint8_t>(page->cacheLevel.value());
    ev.priority = static_cast<uint8_t>(page->priority());
    ev.group = static_cast<uint8_t>(lifeCycle.value());
    ev.exactEnd = computeExactEnd(block, *page);
    pushEvent(ev);
}

void CompactEventSink::addRemovedBlock(Digest const& blockKey)
{
    CompactKvEvent ev{};
    ev.setBlockKey(blockKey);
    ev.op = static_cast<uint8_t>(CompactEventOp::kBlockRemoved);
    ev.tier = 0;
    ev.priority = 0;
    ev.group = kAllGroupsSentinel;
    ev.exactEnd = 0;
    pushEvent(ev);
}

void CompactEventSink::addRemovedLifeCycle(Digest const& blockKey, LifeCycleId lifeCycle)
{
    CompactKvEvent ev{};
    ev.setBlockKey(blockKey);
    ev.op = static_cast<uint8_t>(CompactEventOp::kBlockRemoved);
    ev.tier = 0;
    ev.priority = 0;
    ev.group = static_cast<uint8_t>(lifeCycle.value());
    ev.exactEnd = 0;
    pushEvent(ev);
}

void CompactEventSink::addCacheLevelUpdated(
    Digest const& blockKey, CacheLevel oldLevel, CacheLevel newLevel, LifeCycleId lifeCycle)
{
    CompactKvEvent ev{};
    ev.setBlockKey(blockKey);
    ev.op = static_cast<uint8_t>(CompactEventOp::kCacheLevelUpdated);
    ev.tier = static_cast<uint8_t>(newLevel.value());
    ev.priority = 0;
    ev.group = static_cast<uint8_t>(lifeCycle.value());
    ev.exactEnd = static_cast<uint32_t>(oldLevel.value());
    pushEvent(ev);
}

void CompactEventSink::addPriorityUpdated(
    Digest const& blockKey, Priority oldPriority, Priority newPriority, LifeCycleId lifeCycle)
{
    CompactKvEvent ev{};
    ev.setBlockKey(blockKey);
    ev.op = static_cast<uint8_t>(CompactEventOp::kPriorityUpdated);
    ev.tier = 0;
    ev.priority = static_cast<uint8_t>(newPriority);
    ev.group = static_cast<uint8_t>(lifeCycle.value());
    ev.exactEnd = static_cast<uint32_t>(oldPriority);
    pushEvent(ev);
}

void CompactEventSink::addAllBlocksCleared()
{
    CompactKvEvent ev{};
    ev.op = static_cast<uint8_t>(CompactEventOp::kAllBlocksCleared);
    ev.group = kAllGroupsSentinel;
    pushEvent(ev);
}

std::vector<CompactKvEvent> CompactEventSink::drainEvents(size_t maxEvents)
{
    std::lock_guard<std::mutex> lock(mConsumerMutex);
    uint64_t const r = mReadPos.load(std::memory_order_relaxed);
    uint64_t const w = mWritePos.load(std::memory_order_acquire);
    size_t const avail = static_cast<size_t>(w - r);
    size_t const take = (maxEvents == 0 || maxEvents > avail) ? avail : maxEvents;
    std::vector<CompactKvEvent> out(take);
    for (size_t i = 0; i < take; ++i)
    {
        out[i] = mRing[(r + i) & mMask];
    }
    mReadPos.store(r + take, std::memory_order_release);
    return out;
}

std::vector<uint8_t> CompactEventSink::drainRawBytes(size_t maxEvents)
{
    auto const events = drainEvents(maxEvents);
    std::vector<uint8_t> raw(events.size() * sizeof(CompactKvEvent));
    if (!events.empty())
    {
        std::memcpy(raw.data(), events.data(), raw.size());
    }
    return raw;
}

CompactEventWatermark CompactEventSink::sampleWatermark() const
{
    if (mWatermarkProvider)
    {
        return mWatermarkProvider();
    }
    return CompactEventWatermark{};
}

void CompactEventSink::appendReplayUnlocked(CompactEventBatch const& batch)
{
    if (mConfig.maxReplayBytes == 0)
    {
        return;
    }
    size_t const batchBytes = sizeof(CompactEventBatchHeader) + batch.events.size() * sizeof(CompactKvEvent);
    if (batchBytes > mConfig.maxReplayBytes)
    {
        return;
    }
    while (!mReplayRing.empty() && mReplayBytes + batchBytes > mConfig.maxReplayBytes)
    {
        size_t const frontBytes
            = sizeof(CompactEventBatchHeader) + mReplayRing.front().events.size() * sizeof(CompactKvEvent);
        mReplayBytes -= frontBytes;
        mReplayRing.pop_front();
    }
    mReplayRing.push_back(batch);
    mReplayBytes += batchBytes;
}

std::optional<CompactEventBatch> CompactEventSink::drainBatch(bool emitEmptyHeartbeat)
{
    std::lock_guard<std::mutex> lock(mConsumerMutex);
    uint64_t const r = mReadPos.load(std::memory_order_relaxed);
    uint64_t const w = mWritePos.load(std::memory_order_acquire);
    size_t const avail = static_cast<size_t>(w - r);
    size_t const take = std::min<size_t>(avail, static_cast<size_t>(mConfig.maxBatchEvents));
    if (take == 0 && !emitEmptyHeartbeat)
    {
        return std::nullopt;
    }
    CompactEventBatch batch{};
    batch.events.resize(take);
    for (size_t i = 0; i < take; ++i)
    {
        batch.events[i] = mRing[(r + i) & mMask];
    }
    mReadPos.store(r + take, std::memory_order_release);

    CompactEventWatermark const wm = sampleWatermark();
    batch.header.workerId = mConfig.workerId;
    batch.header.bootId = mConfig.bootId;
    batch.header.seqNo = mNextSeqNo++;
    batch.header.dpRank = mConfig.dpRank;
    batch.header.role = mConfig.role;
    batch.header.eventCount = static_cast<uint16_t>(take);
    batch.header.timestampNs = steadyNowNs();
    batch.header.freeHotSlots = wm.freeHotSlots;
    batch.header.freeColdSlots = wm.freeColdSlots;
    batch.header.queuedDemandSlots = wm.queuedDemandSlots;
    batch.header.transientSlots = wm.transientSlots;

    if (take == 0)
    {
        ++mHeartbeatsPublished;
    }
    else
    {
        ++mBatchesPublished;
    }
    appendReplayUnlocked(batch);
    return batch;
}

std::vector<CompactEventBatch> CompactEventSink::replayFrom(uint64_t fromSeqNo) const
{
    std::lock_guard<std::mutex> lock(mConsumerMutex);
    std::vector<CompactEventBatch> out;
    for (auto const& batch : mReplayRing)
    {
        if (batch.header.seqNo >= fromSeqNo)
        {
            out.push_back(batch);
        }
    }
    return out;
}

CompactEventSinkStats CompactEventSink::getStats() const
{
    std::lock_guard<std::mutex> lock(mConsumerMutex);
    uint64_t const w = mWritePos.load(std::memory_order_acquire);
    uint64_t const r = mReadPos.load(std::memory_order_acquire);
    return CompactEventSinkStats{
        .emittedEvents = mEmittedEvents.load(std::memory_order_relaxed),
        .droppedEvents = mDroppedEvents.load(std::memory_order_relaxed),
        .batchesPublished = mBatchesPublished,
        .heartbeatsPublished = mHeartbeatsPublished,
        .replayBytes = mReplayBytes,
        .lastSeqNo = mNextSeqNo > 1 ? mNextSeqNo - 1 : 0,
        .ringCapacity = mConfig.ringCapacity,
        .pendingEvents = static_cast<size_t>(w - r),
    };
}

void CompactEventSink::backgroundLoop()
{
    auto const flushPeriod = std::chrono::microseconds(std::max<uint32_t>(1, mConfig.flushIntervalUs));
    auto const heartbeatPeriod = std::chrono::milliseconds(std::max<uint32_t>(1, mConfig.heartbeatIntervalMs));
    auto lastHeartbeat = std::chrono::steady_clock::now();

    while (!mStopRequested.load(std::memory_order_acquire))
    {
        bool drainedAny = false;
        while (auto batch = drainBatch(/*emitEmptyHeartbeat=*/false))
        {
            drainedAny = true;
            mBatchCallback(*batch);
        }
        auto const now = std::chrono::steady_clock::now();
        if (mConfig.heartbeatIntervalMs > 0 && now - lastHeartbeat >= heartbeatPeriod)
        {
            lastHeartbeat = now;
            if (auto hb = drainBatch(/*emitEmptyHeartbeat=*/true))
            {
                mBatchCallback(*hb);
            }
        }
        if (!drainedAny)
        {
            std::this_thread::sleep_for(flushPeriod);
        }
    }
    // Final drain on shutdown so no trailing events are lost.
    while (auto batch = drainBatch(/*emitEmptyHeartbeat=*/false))
    {
        mBatchCallback(*batch);
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
