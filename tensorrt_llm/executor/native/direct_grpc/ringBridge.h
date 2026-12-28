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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
#include <nanobind/nanobind.h>

namespace tensorrt_llm::nanobind::direct_ring
{
struct DirectRingBindingAccess;
} // namespace tensorrt_llm::nanobind::direct_ring
#endif

namespace tensorrt_llm::executor::direct_grpc
{

constexpr size_t kCacheLineBytes = 64U;
constexpr size_t kInlineTokenCapacity = 8U;
constexpr uint32_t kNoReplaceFrom = 0xFFFFFFFFU;
constexpr int32_t kNoStopIndex = -1;
constexpr size_t kDefaultRingCapacity = 4096U;
constexpr uint64_t kDefaultSoftBytes = uint64_t{4U} << 20U;
constexpr uint64_t kDefaultHardBytes = uint64_t{16U} << 20U;

//! RowFlag bitmask values matching contracts/engine/v1/common.proto (RowFlag).
constexpr uint16_t kRowFlagNone = 0U;
constexpr uint16_t kRowFlagFirstRow = 1U;
constexpr uint16_t kRowFlagSeqFinal = 2U;
constexpr uint16_t kRowFlagRequestDone = 4U;
constexpr uint16_t kRowFlagHasExtra = 8U;
constexpr uint16_t kRowFlagHasLogprobs = 16U;
constexpr uint16_t kRowFlagOmitFirstLogprob = 32U;
constexpr uint16_t kRowFlagHasCumLogprob = 64U;

//! Non-blocking push status. kFull is retryable on the MPSC ingress RingBridge; on SessionOutbox (egress),
//! kFull (when a push exceeds available slots), kBackpressureHard, kClosed, and kTooLarge close the session.
enum class PushStatus : uint8_t
{
    kOk = 0,
    kFull = 1,
    kClosed = 2,
    kBackpressureHard = 3,
    kTooLarge = 4
};

//! MPSC ingress message kind.
enum class IngressKind : uint8_t
{
    kSubmit = 0,
    kCancel = 1,
    kRelease = 2
};

//! Backpressure tier derived from unacknowledged bytes against soft/hard watermarks.
enum class BackpressureLevel : uint8_t
{
    kNormal = 0,
    kSoftOverloaded = 1,
    kHardSlowConsumer = 2
};

//! Bounded MPSC ingress item; aux holds max_tokens (Submit), CancelReason (Cancel), or handoff_id (Release).
struct IngressItem
{
    IngressKind kind = IngressKind::kSubmit;                    //!< Message kind.
    uint64_t sessionId = 0U;                                    //!< Originating session ID.
    uint64_t handle = 0U;                                       //!< Per-session request handle.
    uint64_t aux = 0U;                                          //!< Per-kind auxiliary scalar.
    std::shared_ptr<std::vector<int32_t> const> promptTokens{}; //!< Immutable shared prompt tokens (Submit only).
    std::string payload{};                                      //!< Serialized request/control metadata.
};

static_assert(std::is_nothrow_default_constructible_v<IngressItem> && std::is_nothrow_move_constructible_v<IngressItem>
    && std::is_nothrow_move_assignable_v<IngressItem>);

//! Single-cache-line (64B) egress header aligned with contracts/engine/v1/output.proto.
struct alignas(kCacheLineBytes) FrameRow
{
    uint64_t handle = 0U;                            //!< Request handle (Frame.handle).
    uint32_t seq = 0U;                               //!< Sequence or beam index (Frame.seq).
    uint32_t stepSeq = 0U;                           //!< Engine iteration ordinal.
    uint32_t numTokens = 0U;                         //!< Token count (<= 8 inline, > 8 overflow).
    uint32_t replaceFrom = kNoReplaceFrom;           //!< Beam overwrite start (kNoReplaceFrom = append).
    int32_t stopIndex = kNoStopIndex;                //!< Matched stop sequence index (-1 = none).
    uint16_t rowFlags = kRowFlagNone;                //!< Bitwise OR of kRowFlag* bits.
    uint8_t finishReason = 0U;                       //!< FinishReason value (common.proto).
    uint8_t reserved = 0U;                           //!< Reserved zero byte; aligns inlineTokens to +32B.
    int32_t inlineTokens[kInlineTokenCapacity] = {}; //!< Inline tokens when numTokens <= 8.
};

static_assert(sizeof(FrameRow) == kCacheLineBytes && alignof(FrameRow) == kCacheLineBytes
    && std::is_trivially_copyable_v<FrameRow>);

//! Optional out-of-line columnar scalars and logprobs carried alongside 64B FrameRow when requested.
struct RowSidecar
{
    double cumLogprob
        = std::numeric_limits<double>::quiet_NaN(); //!< Cumulative logprob (valid with kRowFlagHasCumLogprob).
    float avgDecodedTokensPerIter
        = std::numeric_limits<float>::quiet_NaN();  //!< Avg decoded tokens/iter (NaN = omitted).
    std::vector<float> lpSampled{};                 //!< Sampled token logprobs (len == numTokens when HAS_LOGPROBS).
    std::vector<uint32_t> lpRank{};                 //!< 1-based token ranks (optional, len == numTokens or empty).
    std::vector<uint32_t> lpTopkOffsets{};          //!< CSR offsets into topk arrays (len == numTokens + 1 or empty).
    std::vector<int32_t> lpTopkIds{};               //!< Candidate token IDs.
    std::vector<float> lpTopkLogprobs{};            //!< Candidate logprobs.
};

//! Non-owning row input passed to SessionOutbox::tryPushBatch(); kRowFlagHasExtra is set iff rowExtra is non-empty.
struct RowInput
{
    uint64_t handle = 0U;                  //!< Request handle.
    uint32_t seq = 0U;                     //!< Sequence or beam index.
    uint32_t stepSeq = 0U;                 //!< Engine iteration ordinal.
    std::span<int32_t const> tokens{};     //!< Generated token IDs.
    uint8_t finishReason = 0U;             //!< FinishReason value.
    uint16_t rowFlags = kRowFlagNone;      //!< Bitwise OR of kRowFlag* bits.
    uint32_t replaceFrom = kNoReplaceFrom; //!< Beam overwrite start position.
    int32_t stopIndex = kNoStopIndex;      //!< Matched stop sequence index.
    std::span<uint8_t const> rowExtra{};   //!< Optional serialized RowExtra bytes.
    uint32_t decodingIter = 0U;            //!< Request decoding iteration count.
    uint32_t cachedTokens = 0U;            //!< Prompt tokens served from prefix cache.
    RowSidecar const* sidecar = nullptr;   //!< Optional logprobs and scalar metadata sidecar.
};

//! Owned egress row popped from SessionOutbox; pass accountedBytes to ackBytes() once acknowledged.
struct EgressRow
{
    FrameRow frame{};                            //!< 64B header (and inline tokens when numTokens <= 8).
    std::vector<uint8_t> rowExtra{};             //!< Optional serialized trtllm.engine.v1.RowExtra bytes.
    uint64_t accountedBytes = 0U;                //!< Byte charge held in pendingBytes until ackBytes().
    std::unique_ptr<int32_t[]> overflowTokens{}; //!< Heap token array of length frame.numTokens when > 8.
    std::unique_ptr<RowSidecar> sidecar{};       //!< Optional out-of-line logprobs/metrics sidecar (null when absent).
    uint32_t decodingIter = 0U;                  //!< Request decoding iteration count.
    uint32_t cachedTokens = 0U;                  //!< Prompt tokens served from prefix cache.
};

static_assert(sizeof(EgressRow) == 2U * kCacheLineBytes && alignof(EgressRow) == kCacheLineBytes
    && std::is_nothrow_default_constructible_v<EgressRow> && std::is_nothrow_move_constructible_v<EgressRow>
    && std::is_nothrow_move_assignable_v<EgressRow>);

//! Point-in-time snapshot of SessionOutbox byte accounting, queue depth, and close state.
struct SessionStats
{
    uint64_t pendingBytes = 0U;                                  //!< Unacknowledged bytes (queued + awaiting ackBytes).
    size_t pendingCount = 0U;                                    //!< Rows currently queued in the ring.
    BackpressureLevel backpressure = BackpressureLevel::kNormal; //!< Backpressure tier from pendingBytes.
    bool slowConsumerTripped = false;                            //!< Sticky latch when pendingBytes reaches hardBytes.
    bool closed = false;                                         //!< True after close().
    bool drained = false;                                        //!< True when closed and pendingCount == 0.
};

//! Per-session lock-free SPSC egress ring with per-slot owned payloads and ack-driven byte watermarks.
//! Concurrent entry on a single-producer or single-consumer endpoint throws std::runtime_error.
class SessionOutbox
{
public:
    //! Construct an SPSC outbox (egressCap pow2 in [2, 1<<20], 0 < softBytes < hardBytes, hardBytes >
    //! sizeof(FrameRow)).
    explicit SessionOutbox(size_t egressCap = kDefaultRingCapacity, uint64_t softBytes = kDefaultSoftBytes,
        uint64_t hardBytes = kDefaultHardBytes);

    //! Atomically fence mWritePos so any later tryPushBatch() returns PushStatus::kClosed.
    void close() noexcept;

    //! Return configured power-of-two ring slot capacity.
    [[nodiscard]] size_t capacity() const noexcept
    {
        return mCapacity;
    }

    //! Return true once close() has been called.
    [[nodiscard]] bool isClosed() const noexcept;
    //! Return true once close() has been called and all published rows have been popped.
    [[nodiscard]] bool isDrained() const noexcept;
    //! Single-producer batch push acquiring mPushBusy once; returns (pushedCount, finalStatus).
    //! Returns kTooLarge without tripping slowConsumerTripped if a row's bytes >= hardBytes.
    [[nodiscard]] std::pair<size_t, PushStatus> tryPushBatch(std::span<RowInput const> rows);
    //! Single-consumer pop of one row; leaves pendingBytes charged until ackBytes().
    [[nodiscard]] bool tryPopRow(EgressRow& out);
    //! Single-consumer batch drain (reserves before popping; leaves pendingBytes charged until ackBytes()).
    size_t drainFrames(std::vector<EgressRow>& out, size_t maxRows);
    //! Decrement pendingBytes after consumer acknowledgment; returns false without mutation on underflow.
    [[nodiscard]] bool ackBytes(uint64_t bytes) noexcept;
    //! Return an approximate observation of outbox counters (fields are read from independent atomics, not a
    //! cross-field linearizable snapshot; pendingBytes may briefly stay non-zero after isDrained() until ackBytes()).
    [[nodiscard]] SessionStats stats() const noexcept;

private:
#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
    friend struct tensorrt_llm::nanobind::direct_ring::DirectRingBindingAccess;
#endif
    [[nodiscard]] PushStatus tryPushRowLocked(RowInput const& input);
    void popSlotUnchecked(uint64_t pos, EgressRow& out) noexcept;
    template <typename AllocFn>
    size_t drainCore(size_t maxRows, AllocFn&& allocTargets);

    size_t mCapacity;
    uint64_t mSoftBytes;
    uint64_t mHardBytes;
    std::vector<EgressRow> mSlots;
    alignas(kCacheLineBytes) std::atomic<uint64_t> mWritePos{0U};
    std::atomic<bool> mPushBusy{false};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mReadPos{0U};
    std::atomic<bool> mPopBusy{false};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mPendingBytes{0U};
    alignas(kCacheLineBytes) std::atomic<bool> mHardTripped{false};
};

//! Bounded lock-free MPSC ingress ring preserving cross-kind FIFO order with zero-copy prompt ownership.
//! Concurrent drainIngress() calls throw std::runtime_error.
class RingBridge
{
public:
    //! Construct an MPSC ingress ring (ingressCap pow2 in [2, 1<<20]).
    explicit RingBridge(size_t ingressCap = kDefaultRingCapacity);

    //! Atomically fence mIngressEnqPos; drain until isDrained() is true to observe every kOk push.
    void close() noexcept;
    //! Return true once close() has been called.
    [[nodiscard]] bool isClosed() const noexcept;
    //! Return true once close() has been called and all kOk-claimed items have been drained.
    [[nodiscard]] bool isDrained() const noexcept;
    //! Return monotonic ingress enqueue / dequeue cursors (masked of closed flag) for cancel watermarks.
    [[nodiscard]] uint64_t ingressEnqueuePos() const noexcept;
    [[nodiscard]] uint64_t ingressDequeuePos() const noexcept;
    //! Non-blocking multi-producer push; returns kOk, kFull (retryable), or kClosed (terminal).
    [[nodiscard]] PushStatus tryPushIngress(IngressItem&& item) noexcept;
    //! Single-consumer FIFO batch drain (reserves before recycling slots so bad_alloc leaves ring intact).
    size_t drainIngress(std::vector<IngressItem>& out, size_t maxItems);

private:
#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
    friend struct tensorrt_llm::nanobind::direct_ring::DirectRingBindingAccess;
#endif
    struct alignas(kCacheLineBytes) MpscSlot
    {
        std::atomic<uint64_t> sequence{0U};
        IngressItem data;
    };

    template <typename AllocFn>
    size_t drainCore(size_t maxItems, AllocFn&& allocTargets);

    size_t mIngressCapacity;
    std::vector<MpscSlot> mIngressSlots;
    alignas(kCacheLineBytes) std::atomic<uint64_t> mIngressEnqPos{0U};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mIngressDeqPos{0U};
    std::atomic<bool> mDrainBusy{false};
};

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_ring
{
//! Register the tensorrt_llm.bindings.internal._direct_ring nanobind submodule.
void initDirectRingBindings(::nanobind::module_& m);
} // namespace tensorrt_llm::nanobind::direct_ring
#endif
