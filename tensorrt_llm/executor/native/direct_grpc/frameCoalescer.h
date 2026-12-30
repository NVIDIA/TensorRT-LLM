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

#include "direct_grpc/protocolValidator.h"
#include "direct_grpc/ringBridge.h"
#include "engine/v1/session.pb.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::executor::direct_grpc
{

//! Configuration governing per-session columnar frame coalescing and flow control.
struct CoalescerConfig
{
    uint32_t maxRowsPerFrame = 256U;
    uint64_t maxFrameBytes = uint64_t{4U} << 20U;
    uint64_t mergeUnconsumedBytes = uint64_t{1U} << 20U;
    uint64_t softUnconsumedBytes = kDefaultSoftBytes;
    uint64_t hardUnconsumedBytes = kDefaultHardBytes;
    uint32_t stallTimeoutMs = 30000U;
};

//! Result status returned when building the next outbound ServerMessage for a session.
enum class CoalesceStatus : uint8_t
{
    kEmpty = 0,            //!< No rows or pending acks available to send.
    kMessageReady = 1,     //!< Outbound serialized ServerMessage is ready in out.wireBytes.
    kSlowConsumerHard = 2, //!< Hard byte limit tripped; close only this session with UNAVAILABLE.
    kSlowConsumerStall = 3 //!< Stall timeout expired; close only this session with UNAVAILABLE.
};

//! One outbound serialized ServerMessage produced by FrameCoalescer.
struct CoalescedMessage
{
    CoalesceStatus status = CoalesceStatus::kEmpty;
    bool isFrame = false;                //!< True for ServerMessage.frame; false for standalone submit_ack.
    uint64_t frameSeq = 0U;              //!< Assigned frame_seq when isFrame == true.
    uint32_t rowCount = 0U;              //!< Number of output rows packed in this frame.
    uint64_t accountedBytes = 0U;        //!< Sum of EgressRow::accountedBytes packed in this frame.
    std::string wireBytes{};             //!< Pre-serialized trtllm.engine.v1.ServerMessage bytes.
    std::string errorDetails{};          //!< Diagnostic details containing "slow consumer"/"stall" on hard close.
    std::vector<uint64_t> doneHandles{}; //!< Handles whose ROW_FLAG_REQUEST_DONE row was emitted in this frame.
};

//! Observable counters for FrameCoalescer tests and diagnostics.
struct CoalescerStats
{
    uint64_t emittedFrameSeq = 0U;
    uint64_t consumedFrameSeq = 0U;
    uint64_t unackedAccountedBytes = 0U;
    uint64_t unackedWireBytes = 0U;
    size_t bufferedRows = 0U;
    size_t pendingAcks = 0U;
    uint64_t droppedDuplicateSeqFinal = 0U;
    BackpressureLevel backpressure = BackpressureLevel::kNormal;
};

//! Zero-GIL per-session columnar Frame builder, piggyback SubmitAck merger, and slow-consumer guard.
//!
//! Each session owns one FrameCoalescer instance accessed under that session's serialization lock.
class FrameCoalescer
{
public:
    explicit FrameCoalescer(CoalescerConfig config = {});
    FrameCoalescer(FrameCoalescer const&) = delete;
    FrameCoalescer& operator=(FrameCoalescer const&) = delete;
    FrameCoalescer(FrameCoalescer&&) = default;
    FrameCoalescer& operator=(FrameCoalescer&&) = default;

    //! Queue a serialized trtllm.engine.v1.SubmitAck (in ascending batch_seq order) to piggyback on the next Frame.
    void enqueueSerializedAck(std::string serializedAck);

    //! Convenience overload accepting a proto SubmitAck.
    void enqueueAck(::trtllm::engine::v1::SubmitAck const& ack);

    //! Record frontend consumption progress and release accounted bytes on outbox via ackBytes().
    //! Returns the number of accounted bytes released to outbox.
    uint64_t onProgress(uint64_t consumedFrameSeq, SessionOutbox& outbox,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

    //! Evaluate current backpressure level using outbox and unacknowledged byte tracking.
    [[nodiscard]] BackpressureLevel backpressureLevel(SessionOutbox const& outbox) const noexcept;

    //! Check whether the slow-consumer stall timeout has expired (honoring session.proto empty-outbox exemption).
    [[nodiscard]] bool isStalled(SessionOutbox const& outbox,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) const noexcept;

    //! Drain all currently available rows from outbox into mBufferedRows and update the stall anchor.
    void drainOutboxIntoBuffer(SessionOutbox& outbox);

    //! Drain rows from outbox (plus any queued acks) and serialize the next ServerMessage without touching the GIL.
    [[nodiscard]] CoalescedMessage buildNextMessage(
        SessionOutbox& outbox, std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

    //! Return true when buffered rows, pending acks, or outbox rows await serialization.
    [[nodiscard]] bool hasPendingWork(SessionOutbox const& outbox) const noexcept;

    //! Return current coalescer statistics.
    [[nodiscard]] CoalescerStats stats(SessionOutbox const& outbox) const noexcept;

    //! Return bounded set of recently-completed handles (for ProtocolValidator admission alignment).
    [[nodiscard]] HandleSet const& doneHandles() const noexcept
    {
        return mDoneHandles;
    }

    //! Collect handles whose REQUEST_DONE row is still buffered/in-outbox or in an unacknowledged frame
    //! (used on session disconnect to reclaim undelivered CONTEXT_DONE handoffs while preserving delivered ones).
    [[nodiscard]] std::vector<uint64_t> collectUndeliveredDoneHandles(SessionOutbox* outbox);

private:
    static constexpr size_t kMaxRetainedDoneHandles = 16384U;

    struct PendingFrameAck
    {
        uint64_t frameSeq = 0U;
        uint64_t accountedBytes = 0U;
        uint64_t wireBytes = 0U;
        std::vector<uint64_t> doneHandles{};
    };

    size_t drainOutboxRows(SessionOutbox& outbox);
    uint64_t expandStepSeq(uint32_t stepSeq32) noexcept;
    void trackStallAnchor(bool active, std::chrono::steady_clock::time_point now) noexcept;
    [[nodiscard]] bool isBacklogged(SessionStats const& st) const noexcept;
    void recordDoneHandle(uint64_t handle);
    [[nodiscard]] bool isSeqFinalized(uint64_t handle, uint32_t seq) const noexcept;

    CoalescerConfig mConfig;
    uint64_t mNextFrameSeq = 1U;
    uint64_t mEmittedFrameSeq = 0U;
    uint64_t mConsumedFrameSeq = 0U;
    uint64_t mIterEpoch = 0U;
    uint32_t mLastStepSeq32 = 0U;
    bool mHasStepSeq = false;
    uint64_t mUnackedAccountedBytes = 0U;
    uint64_t mUnackedWireBytes = 0U;
    uint64_t mPendingAckBytes = 0U;
    uint64_t mDroppedDuplicateSeqFinal = 0U;
    bool mStallTimerActive = false;
    std::chrono::steady_clock::time_point mStallAnchor{};
    std::deque<EgressRow> mBufferedRows;
    std::deque<std::string> mPendingAcks;
    std::deque<PendingFrameAck> mUnackedFrames;
    std::unordered_map<uint64_t, std::vector<uint32_t>, SplitMix64Hash> mFinalizedSeqsByHandle;
    HandleSet mDoneHandles;
    std::deque<uint64_t> mDoneHandleOrder;
};

} // namespace tensorrt_llm::executor::direct_grpc
