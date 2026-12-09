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

#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/eventSink.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Operation code encoded in CompactKvEvent::op (1 byte).
enum class CompactEventOp : uint8_t
{
    kBlockStored = 1,
    kBlockRemoved = 2,
    kCacheLevelUpdated = 3,
    kPriorityUpdated = 4,
    kAllBlocksCleared = 5,
};

//! Fixed 40-byte wire event for zero-GIL lock-free KV event streaming (E6).
//!
//! Layout (40 bytes, zero padding):
//!   [0..31]  blockKey  : full 256-bit v2 SHA-256 BlockKey
//!   [32]     op        : CompactEventOp
//!   [33]     tier      : CacheLevel value (destination level for kCacheLevelUpdated)
//!   [34]     priority  : retention priority [0..100] (new priority for kPriorityUpdated)
//!   [35]     group     : CacheGroupId value (0xFF for block-wide removal / clear)
//!   [36..39] exactEnd  : exact token end for kBlockStored (incl. partial & SSM checkpoints),
//!                        old CacheLevel for kCacheLevelUpdated, old Priority for kPriorityUpdated
struct CompactKvEvent
{
    std::array<std::byte, kDIGEST_LEN> blockKeyBytes{};
    uint8_t op = 0;
    uint8_t tier = 0;
    uint8_t priority = 0;
    uint8_t group = 0;
    uint32_t exactEnd = 0;

    [[nodiscard]] BlockKey blockKey() const noexcept
    {
        BlockKey key{};
        std::memcpy(key.data(), blockKeyBytes.data(), kDIGEST_LEN);
        return key;
    }

    void setBlockKey(BlockKey const& key) noexcept
    {
        std::memcpy(blockKeyBytes.data(), key.data(), kDIGEST_LEN);
    }
};

static_assert(sizeof(CompactKvEvent) == 40, "CompactKvEvent must be exactly 40 bytes");
static_assert(std::is_trivially_copyable_v<CompactKvEvent>, "CompactKvEvent must be trivially copyable");

//! Snapshot of local worker slot watermarks carried in batch headers and periodic heartbeats.
struct CompactEventWatermark
{
    uint64_t freeHotSlots = 0;
    uint64_t freeColdSlots = 0;
    uint64_t queuedDemandSlots = 0;
    uint64_t transientSlots = 0;
};

//! Batch header prepended to each drained / published compact event batch.
struct CompactEventBatchHeader
{
    uint64_t workerId = 0;
    uint64_t bootId = 0;
    uint64_t seqNo = 0;
    uint32_t dpRank = 0;
    uint16_t role = 0; //!< 0 = aggregate, 1 = context, 2 = generation
    uint16_t eventCount = 0;
    uint64_t timestampNs = 0;
    uint64_t freeHotSlots = 0;
    uint64_t freeColdSlots = 0;
    uint64_t queuedDemandSlots = 0;
    uint64_t transientSlots = 0;
};

static_assert(sizeof(CompactEventBatchHeader) == 72, "CompactEventBatchHeader must be exactly 72 bytes");
static_assert(std::is_trivially_copyable_v<CompactEventBatchHeader>);

//! One sequenced batch of 40-byte CompactKvEvents (empty `events` = watermark heartbeat).
struct CompactEventBatch
{
    CompactEventBatchHeader header{};
    std::vector<CompactKvEvent> events;

    //! Serialize header + packed 40B event payload into a contiguous wire buffer.
    [[nodiscard]] std::vector<uint8_t> serialize() const;
};

struct CompactEventSinkConfig
{
    uint64_t workerId = 0;
    uint64_t bootId = 0;
    uint32_t dpRank = 0;
    uint16_t role = 0;
    //! SPSC lock-free ring capacity in events (rounded up to a power of two).
    size_t ringCapacity = 65536;
    //! Bounded replay buffer budget in bytes (strictly capped <= 128 MiB).
    size_t maxReplayBytes = 64ULL << 20;
    //! Background publisher flush cadence in microseconds (default 200 us).
    uint32_t flushIntervalUs = 200;
    //! Periodic watermark heartbeat interval in milliseconds (default 1000 ms).
    uint32_t heartbeatIntervalMs = 1000;
    //! Maximum events packed into a single batch (0xFFFF fits uint16_t header::eventCount).
    uint16_t maxBatchEvents = 4096;
};

struct CompactEventSinkStats
{
    uint64_t emittedEvents = 0;
    uint64_t droppedEvents = 0;
    uint64_t batchesPublished = 0;
    uint64_t heartbeatsPublished = 0;
    uint64_t replayBytes = 0;
    uint64_t lastSeqNo = 0;
    size_t ringCapacity = 0;
    size_t pendingEvents = 0;
};

//! Zero-GIL C++ EventSink writing fixed 40B binary events into a lock-free SPSC ring buffer,
//! with bounded (<128 MiB) replay history and optional background batch/heartbeat publishing (E6).
class CompactEventSink final : public EventSink
{
public:
    static constexpr size_t kMaxReplayBytesLimit = 128ULL << 20;
    static constexpr uint8_t kAllGroupsSentinel = 0xFF;

    using WatermarkProvider = std::function<CompactEventWatermark()>;
    using BatchCallback = std::function<void(CompactEventBatch const&)>;

    explicit CompactEventSink(CompactEventSinkConfig config = {});
    ~CompactEventSink() override;

    CompactEventSink(CompactEventSink const&) = delete;
    CompactEventSink& operator=(CompactEventSink const&) = delete;

    //! Register an optional watermark callback invoked when building batches / heartbeats.
    void setWatermarkProvider(WatermarkProvider provider);

    //! Start a dedicated C++ background thread that drains the SPSC ring every flushIntervalUs
    //! and emits periodic watermark heartbeats every heartbeatIntervalMs without acquiring the GIL.
    void startBackgroundPublisher(BatchCallback callback);
    void stopBackgroundPublisher();
    [[nodiscard]] bool backgroundPublisherRunning() const noexcept;

    // ---- EventSink callbacks (lock-free, zero-GIL, zero-allocation hot path) ----
    [[nodiscard]] bool emitsSsmSnapshotEvents() const override
    {
        return true;
    }

    void setBootId(uint64_t bootId) noexcept override
    {
        uint64_t expected = 0;
        mBootId.compare_exchange_strong(expected, bootId, std::memory_order_acq_rel);
    }

    void addStoredBlock(Block const& block) override;
    void addStoredLifeCycle(Block const& block, LifeCycleId lifeCycle) override;
    void addRemovedBlock(Digest const& blockKey) override;
    void addRemovedLifeCycle(Digest const& blockKey, LifeCycleId lifeCycle) override;
    void addCacheLevelUpdated(
        Digest const& blockKey, CacheLevel oldLevel, CacheLevel newLevel, LifeCycleId lifeCycle) override;
    void addPriorityUpdated(
        Digest const& blockKey, Priority oldPriority, Priority newPriority, LifeCycleId lifeCycle) override;
    void addAllBlocksCleared() override;

    // ---- Consumer APIs ----------------------------------------------------------
    //! Drain up to `maxEvents` (0 = all pending) directly into a vector of 40B CompactKvEvents.
    [[nodiscard]] std::vector<CompactKvEvent> drainEvents(size_t maxEvents = 0);

    //! Drain up to `maxEvents` (0 = all pending) as a tightly packed contiguous byte buffer (N * 40 bytes).
    [[nodiscard]] std::vector<uint8_t> drainRawBytes(size_t maxEvents = 0);

    //! Drain pending events into a sequenced CompactEventBatch and append it to the bounded replay ring.
    //! If `emitEmptyHeartbeat` is false and no events are pending, returns std::nullopt.
    [[nodiscard]] std::optional<CompactEventBatch> drainBatch(bool emitEmptyHeartbeat = false);

    //! Replay all retained batches with `header.seqNo >= fromSeqNo`.
    [[nodiscard]] std::vector<CompactEventBatch> replayFrom(uint64_t fromSeqNo) const;

    [[nodiscard]] CompactEventSinkStats getStats() const;

    [[nodiscard]] CompactEventSinkConfig const& config() const noexcept
    {
        return mConfig;
    }

private:
    void pushEvent(CompactKvEvent const& ev) noexcept;
    void appendReplayUnlocked(CompactEventBatch const& batch);
    void backgroundLoop();

    CompactEventSinkConfig mConfig;
    std::atomic<uint64_t> mBootId{0};
    size_t mMask = 0;
    std::vector<CompactKvEvent> mRing;
    alignas(64) std::atomic_flag mProducerLock = ATOMIC_FLAG_INIT;
    alignas(64) std::atomic<uint64_t> mWritePos{0};
    alignas(64) std::atomic<uint64_t> mReadPos{0};
    std::atomic<uint64_t> mEmittedEvents{0};
    std::atomic<uint64_t> mDroppedEvents{0};

    std::mutex mDrainMutex;
    mutable std::mutex mConsumerMutex;
    uint64_t mNextSeqNo = 1;
    uint64_t mBatchesPublished = 0;
    uint64_t mHeartbeatsPublished = 0;
    uint64_t mReplayBytes = 0;
    std::deque<CompactEventBatch> mReplayRing;
    WatermarkProvider mWatermarkProvider;

    std::mutex mPublisherLifecycleMutex;
    std::mutex mStopMutex;
    std::condition_variable mStopCv;
    std::atomic<bool> mStopRequested{false};
    std::atomic<bool> mPublisherRunning{false};
    BatchCallback mBatchCallback;
    std::thread mPublisherThread;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
