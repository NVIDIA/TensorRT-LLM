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
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
#include <nanobind/nanobind.h>
#endif

namespace tensorrt_llm::executor::direct_grpc
{

constexpr size_t kCacheLineBytes = 64U;
constexpr size_t kInlineTokenCapacity = 8U;
constexpr uint32_t kInvalidArenaIndex = 0xFFFFFFFFU;

enum class PushStatus : uint8_t
{
    kOk = 0,
    kFull = 1,
    kClosed = 2,
    kBackpressureHard = 3,
    kArenaFull = 4
};

enum class IngressKind : uint8_t
{
    kSubmit = 0,
    kCancel = 1,
    kRelease = 2
};

enum class BackpressureLevel : uint8_t
{
    kNormal = 0,
    kSoftOverloaded = 1,
    kHardSlowConsumer = 2
};

//! MPSC ingress item; aux carries max_tokens (Submit), reason (Cancel), or handoff_id (Release).
struct IngressItem
{
    IngressKind kind = IngressKind::kSubmit;
    uint64_t sessionId = 0U;
    uint64_t handle = 0U;
    uint64_t aux = 0U;
    std::shared_ptr<std::vector<int32_t>> promptTokens;
    std::string payload;
};

static_assert(std::is_nothrow_move_constructible_v<IngressItem> && std::is_nothrow_move_assignable_v<IngressItem>);

//! Single-cache-line (64B) egress row: <= 8 tokens inline, > 8 in handoff arena via generation-tagged overflowIdx.
struct alignas(kCacheLineBytes) FrameRow
{
    uint64_t handle = 0U;
    uint32_t stepSeq = 0U;
    uint32_t rowFlags = 0U; //!< Reserved for direct-gRPC row flags; aligns inlineTokens to +32B.
    uint32_t handoffIdx = kInvalidArenaIndex;
    uint32_t overflowIdx = kInvalidArenaIndex;
    uint32_t numTokens = 0U;
    uint8_t finishReason = 0U;
    int32_t inlineTokens[kInlineTokenCapacity] = {};
};

static_assert(sizeof(FrameRow) == kCacheLineBytes && alignof(FrameRow) == kCacheLineBytes
    && std::is_trivially_copyable_v<FrameRow>);

struct SessionStats
{
    uint64_t pendingBytes = 0U;
    size_t pendingCount = 0U;
    uint64_t arenaBytes = 0U;
    size_t arenaInUse = 0U;
    BackpressureLevel backpressure = BackpressureLevel::kNormal;
    bool slowConsumerTripped = false;
    bool closed = false;
};

//! Per-session lock-free SPSC egress ring with generation-tagged handoff arena and atomic byte watermarks.
class SessionOutbox
{
public:
    explicit SessionOutbox(size_t egressCap = 4096U, size_t arenaCap = 1024U, uint64_t softBytes = uint64_t{4U} << 20U,
        uint64_t hardBytes = uint64_t{16U} << 20U);

    void close() noexcept
    {
        mClosed.store(true, std::memory_order_release);
    }

    [[nodiscard]] PushStatus tryPushRow(uint64_t handle, std::span<int32_t const> tokens, uint8_t finishReason = 0U,
        uint32_t stepSeq = 0U, std::string_view handoff = {});
    [[nodiscard]] bool tryPopRow(FrameRow& out) noexcept;
    size_t drainFrames(std::vector<FrameRow>& out, size_t maxRows);
    [[nodiscard]] std::vector<uint8_t> readArena(uint32_t handle);
    [[nodiscard]] bool releaseArenaSlot(uint32_t handle) noexcept;
    [[nodiscard]] SessionStats stats() const noexcept;

private:
    struct alignas(kCacheLineBytes) ArenaSlot
    {
        std::mutex mu;
        uint32_t gen{0U};
        bool inUse{false};
        std::vector<uint8_t> buffer;
    };

    [[nodiscard]] uint32_t allocArena(void const* data, size_t size);

    size_t mCapacity;
    size_t mArenaCap;
    uint64_t mSoftBytes;
    uint64_t mHardBytes;
    std::vector<FrameRow> mRing;
    std::unique_ptr<ArenaSlot[]> mArena;
    alignas(kCacheLineBytes) std::atomic<uint64_t> mWritePos{0U};
    size_t mArenaCursor{0U};
    std::atomic<bool> mPushBusy{false};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mReadPos{0U};
    std::atomic<bool> mPopBusy{false};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mPendingBytes{0U};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mArenaBytes{0U};
    alignas(kCacheLineBytes) std::atomic<size_t> mArenaInUse{0U};
    alignas(kCacheLineBytes) std::atomic<bool> mHardTripped{false};
    std::atomic<bool> mClosed{false};
};

//! Bounded lock-free MPSC ingress ring (Submit / Cancel / Release) with zero-copy prompt ownership.
class RingBridge
{
public:
    explicit RingBridge(size_t ingressCap = 4096U);

    void close() noexcept
    {
        mClosed.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool isClosed() const noexcept
    {
        return mClosed.load(std::memory_order_acquire);
    }

    [[nodiscard]] PushStatus tryPushIngress(IngressItem&& item) noexcept;
    size_t drainIngress(std::vector<IngressItem>& out, size_t maxItems);

private:
    struct alignas(kCacheLineBytes) MpscSlot
    {
        std::atomic<uint64_t> sequence{0U};
        IngressItem data;
    };

    size_t mIngressCapacity;
    std::vector<MpscSlot> mIngressSlots;
    alignas(kCacheLineBytes) std::atomic<uint64_t> mIngressEnqPos{0U};
    alignas(kCacheLineBytes) std::atomic<uint64_t> mIngressDeqPos{0U};
    std::atomic<bool> mDrainBusy{false};
    alignas(kCacheLineBytes) std::atomic<bool> mClosed{false};
};

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_ring
{
void initDirectRingBindings(::nanobind::module_& m);
} // namespace tensorrt_llm::nanobind::direct_ring
#endif
