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

#include "direct_grpc/ringBridge.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>
#endif

static_assert(std::endian::native == std::endian::little, "ringBridge requires little-endian host");

namespace
{

using MO = std::memory_order;
constexpr size_t kMinRingCapacity = 2U;
constexpr size_t kMaxRingCapacity = size_t{1U} << 20U;
constexpr uint64_t kClosedBit = uint64_t{1U} << 63U;
constexpr uint64_t kPosMask = ~kClosedBit;

template <typename F>
struct Defer
{
    F fn;

    ~Defer() noexcept
    {
        fn();
    }
};

auto acquireBusy(std::atomic<bool>& flag)
{
    if (flag.exchange(true, MO::acquire))
    {
        throw std::runtime_error("concurrent call on single-producer/single-consumer endpoint");
    }
    return Defer{[&flag]() noexcept { flag.store(false, MO::release); }};
}

size_t checkPow2(size_t cap, char const* name)
{
    if (cap < kMinRingCapacity || cap > kMaxRingCapacity || !std::has_single_bit(cap))
    {
        throw std::invalid_argument(std::string(name) + " must be a power of two in [2, 1048576]");
    }
    return cap;
}

uint64_t checkWatermarks(uint64_t softBytes, uint64_t hardBytes)
{
    if (softBytes == 0U || softBytes >= hardBytes || hardBytes <= sizeof(tensorrt_llm::executor::direct_grpc::FrameRow))
    {
        throw std::invalid_argument("watermark requires 0 < soft_bytes < hard_bytes and hard_bytes > FRAME_ROW_SIZE");
    }
    return hardBytes;
}

bool checkedAddU64(uint64_t lhs, uint64_t rhs, uint64_t& out) noexcept
{
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs)
    {
        return false;
    }
    out = lhs + rhs;
    return true;
}

bool sidecarBytes(tensorrt_llm::executor::direct_grpc::RowSidecar const& sc, uint64_t& out) noexcept
{
    uint64_t total = sizeof(tensorrt_llm::executor::direct_grpc::RowSidecar);
    auto addVec = [&total](size_t count, size_t elemSize) noexcept -> bool
    {
        if (count > std::numeric_limits<uint64_t>::max() / elemSize)
        {
            return false;
        }
        return checkedAddU64(total, static_cast<uint64_t>(count) * elemSize, total);
    };
    if (!addVec(sc.lpSampled.size(), sizeof(float)) || !addVec(sc.lpRank.size(), sizeof(uint32_t))
        || !addVec(sc.lpTopkOffsets.size(), sizeof(uint32_t)) || !addVec(sc.lpTopkIds.size(), sizeof(int32_t))
        || !addVec(sc.lpTopkLogprobs.size(), sizeof(float)))
    {
        return false;
    }
    out = total;
    return true;
}

bool reachesHard(uint64_t bytes, uint64_t hard) noexcept
{
    return bytes >= hard;
}

struct ReserveOutcome
{
    bool reserved = false;
    bool reachedHard = false;
};

ReserveOutcome reserveBytes(std::atomic<uint64_t>& pending, uint64_t hard, uint64_t delta) noexcept
{
    uint64_t cur = pending.load(MO::acquire);
    while (delta <= hard && cur <= hard - delta)
    {
        uint64_t const next = cur + delta;
        if (pending.compare_exchange_weak(cur, next, MO::acq_rel, MO::acquire))
        {
            return ReserveOutcome{.reserved = true, .reachedHard = reachesHard(next, hard)};
        }
    }
    return ReserveOutcome{.reserved = false, .reachedHard = true};
}

void releaseBytesClamped(std::atomic<uint64_t>& pending, uint64_t delta) noexcept
{
    for (uint64_t cur = pending.load(MO::acquire); delta > 0U;)
    {
        uint64_t const next = (cur >= delta) ? (cur - delta) : 0U;
        if (pending.compare_exchange_weak(cur, next, MO::acq_rel, MO::acquire))
        {
            return;
        }
    }
}

} // namespace

namespace tensorrt_llm::executor::direct_grpc
{

SessionOutbox::SessionOutbox(size_t egressCap, uint64_t softBytes, uint64_t hardBytes)
    : mCapacity(checkPow2(egressCap, "egress_capacity"))
    , mSoftBytes(softBytes)
    , mHardBytes(checkWatermarks(softBytes, hardBytes))
    , mSlots(mCapacity)
{
    static_assert(alignof(EgressRow) == kCacheLineBytes, "EgressRow slots must be cache-line aligned");
}

void SessionOutbox::close() noexcept
{
    mWritePos.fetch_or(kClosedBit, MO::acq_rel);
}

bool SessionOutbox::isClosed() const noexcept
{
    return (mWritePos.load(MO::acquire) & kClosedBit) != 0U;
}

bool SessionOutbox::isDrained() const noexcept
{
    uint64_t const wRaw = mWritePos.load(MO::acquire);
    return ((wRaw & kClosedBit) != 0U) && (mReadPos.load(MO::acquire) == (wRaw & kPosMask));
}

void SessionOutbox::popSlotUnchecked(uint64_t pos, EgressRow& out) noexcept
{
    size_t const idx = static_cast<size_t>(pos & (mCapacity - 1U));
    EgressRow& slot = mSlots[idx];
    out = std::move(slot);
    slot = EgressRow{};
}

template <typename AllocFn>
size_t SessionOutbox::drainCore(size_t maxRows, AllocFn&& allocTargets)
{
    auto const guard = acquireBusy(mPopBusy);
    size_t const lim = std::min(maxRows, mCapacity);
    uint64_t const r = mReadPos.load(MO::relaxed);
    uint64_t const w = mWritePos.load(MO::acquire) & kPosMask;
    size_t const count = std::min(lim, (w > r) ? static_cast<size_t>(w - r) : 0U);
    if (count == 0U)
    {
        return 0U;
    }
    auto getTarget = allocTargets(count);
    for (size_t i = 0U; i < count; ++i)
    {
        popSlotUnchecked(r + i, getTarget(i));
    }
    mReadPos.store(r + count, MO::release);
    return count;
}

std::pair<size_t, PushStatus> SessionOutbox::tryPushBatch(std::span<RowInput const> rows)
{
    auto const guard = acquireBusy(mPushBusy);
    if (isClosed())
    {
        return {0U, PushStatus::kClosed};
    }
    for (size_t i = 0U; i < rows.size(); ++i)
    {
        PushStatus const st = tryPushRowLocked(rows[i]);
        if (st != PushStatus::kOk)
        {
            return {i, st};
        }
    }
    return {rows.size(), PushStatus::kOk};
}

PushStatus SessionOutbox::tryPushRowLocked(RowInput const& input)
{
    if (input.tokens.size() > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error("token count exceeds uint32_t");
    }
    uint64_t const wRaw = mWritePos.load(MO::acquire);
    if ((wRaw & kClosedBit) != 0U)
    {
        return PushStatus::kClosed;
    }
    bool const isOv = input.tokens.size() > kInlineTokenCapacity;
    uint64_t const ovBytes = isOv ? static_cast<uint64_t>(input.tokens.size()) * sizeof(int32_t) : 0U;
    uint64_t rowBytes = sizeof(FrameRow);
    if (!checkedAddU64(rowBytes, ovBytes, rowBytes) || !checkedAddU64(rowBytes, input.rowExtra.size(), rowBytes))
    {
        return PushStatus::kTooLarge;
    }
    if (input.sidecar != nullptr)
    {
        uint64_t scBytes = 0U;
        if (!sidecarBytes(*input.sidecar, scBytes) || !checkedAddU64(rowBytes, scBytes, rowBytes))
        {
            return PushStatus::kTooLarge;
        }
    }
    if (reachesHard(rowBytes, mHardBytes))
    {
        return PushStatus::kTooLarge;
    }
    if ((wRaw - mReadPos.load(MO::acquire)) >= mCapacity)
    {
        return PushStatus::kFull;
    }
    ReserveOutcome const res = reserveBytes(mPendingBytes, mHardBytes, rowBytes);
    if (!res.reserved)
    {
        if (isClosed())
        {
            return PushStatus::kClosed;
        }
        mHardTripped.store(true, MO::release);
        return PushStatus::kBackpressureHard;
    }
    bool committed = false;
    Defer const rollbackBytes{[this, rowBytes, &committed]() noexcept
        {
            if (!committed)
            {
                releaseBytesClamped(mPendingBytes, rowBytes);
            }
        }};
    std::unique_ptr<int32_t[]> ovToks;
    if (isOv)
    {
        ovToks = std::make_unique<int32_t[]>(input.tokens.size());
        std::copy(input.tokens.begin(), input.tokens.end(), ovToks.get());
    }
    std::vector<uint8_t> extra(input.rowExtra.begin(), input.rowExtra.end());
    std::unique_ptr<RowSidecar> sidecar
        = (input.sidecar != nullptr) ? std::make_unique<RowSidecar>(*input.sidecar) : nullptr;
    uint16_t const flags = extra.empty() ? static_cast<uint16_t>(input.rowFlags & ~kRowFlagHasExtra)
                                         : static_cast<uint16_t>(input.rowFlags | kRowFlagHasExtra);
    FrameRow frame{.handle = input.handle,
        .seq = input.seq,
        .stepSeq = input.stepSeq,
        .numTokens = static_cast<uint32_t>(input.tokens.size()),
        .replaceFrom = input.replaceFrom,
        .stopIndex = input.stopIndex,
        .rowFlags = flags,
        .finishReason = input.finishReason,
        .reserved = 0U,
        .inlineTokens = {}};
    if (!isOv)
    {
        std::copy_n(input.tokens.data(), input.tokens.size(), frame.inlineTokens);
    }
    size_t const idx = static_cast<size_t>(wRaw & (mCapacity - 1U));
    mSlots[idx] = EgressRow{.frame = frame,
        .rowExtra = std::move(extra),
        .accountedBytes = rowBytes,
        .overflowTokens = std::move(ovToks),
        .sidecar = std::move(sidecar),
        .decodingIter = input.decodingIter,
        .cachedTokens = input.cachedTokens};
    uint64_t expected = wRaw;
    if (!mWritePos.compare_exchange_strong(expected, wRaw + 1U, MO::acq_rel, MO::acquire))
    {
        mSlots[idx] = EgressRow{};
        return PushStatus::kClosed;
    }
    committed = true;
    if (res.reachedHard)
    {
        mHardTripped.store(true, MO::release);
    }
    return PushStatus::kOk;
}

bool SessionOutbox::tryPopRow(EgressRow& out)
{
    auto const guard = acquireBusy(mPopBusy);
    uint64_t const r = mReadPos.load(MO::relaxed);
    if (r == (mWritePos.load(MO::acquire) & kPosMask))
    {
        return false;
    }
    popSlotUnchecked(r, out);
    mReadPos.store(r + 1U, MO::release);
    return true;
}

size_t SessionOutbox::drainFrames(std::vector<EgressRow>& out, size_t maxRows)
{
    out.clear();
    return drainCore(maxRows,
        [&out](size_t count)
        {
            out.resize(count);
            return [&out](size_t i) noexcept -> EgressRow& { return out[i]; };
        });
}

bool SessionOutbox::ackBytes(uint64_t bytes) noexcept
{
    if (bytes == 0U)
    {
        return true;
    }
    for (uint64_t cur = mPendingBytes.load(MO::acquire);;)
    {
        if (cur < bytes)
        {
            return false;
        }
        if (mPendingBytes.compare_exchange_weak(cur, cur - bytes, MO::acq_rel, MO::acquire))
        {
            return true;
        }
    }
}

SessionStats SessionOutbox::stats() const noexcept
{
    uint64_t const pb = mPendingBytes.load(MO::acquire);
    uint64_t const wRaw = mWritePos.load(MO::acquire);
    uint64_t const r = mReadPos.load(MO::acquire);
    bool const closed = (wRaw & kClosedBit) != 0U;
    uint64_t const w = wRaw & kPosMask;
    size_t const cnt = (w >= r) ? static_cast<size_t>(w - r) : 0U;
    BackpressureLevel const bp = reachesHard(pb, mHardBytes) ? BackpressureLevel::kHardSlowConsumer
        : (pb >= mSoftBytes)                                 ? BackpressureLevel::kSoftOverloaded
                                                             : BackpressureLevel::kNormal;
    return SessionStats{.pendingBytes = pb,
        .pendingCount = cnt,
        .backpressure = bp,
        .slowConsumerTripped = mHardTripped.load(MO::acquire),
        .closed = closed,
        .drained = closed && (cnt == 0U)};
}

RingBridge::RingBridge(size_t ingressCap)
    : mIngressCapacity(checkPow2(ingressCap, "ingress_capacity"))
    , mIngressSlots(mIngressCapacity)
{
    for (size_t i = 0U; i < mIngressCapacity; ++i)
    {
        mIngressSlots[i].sequence.store(i, MO::relaxed);
    }
}

void RingBridge::close() noexcept
{
    mIngressEnqPos.fetch_or(kClosedBit, MO::acq_rel);
}

bool RingBridge::isClosed() const noexcept
{
    return (mIngressEnqPos.load(MO::acquire) & kClosedBit) != 0U;
}

bool RingBridge::isDrained() const noexcept
{
    uint64_t const enq = mIngressEnqPos.load(MO::acquire);
    return ((enq & kClosedBit) != 0U) && (mIngressDeqPos.load(MO::acquire) == (enq & kPosMask));
}

uint64_t RingBridge::ingressEnqueuePos() const noexcept
{
    return mIngressEnqPos.load(MO::acquire) & kPosMask;
}

uint64_t RingBridge::ingressDequeuePos() const noexcept
{
    return mIngressDeqPos.load(MO::acquire);
}

PushStatus RingBridge::tryPushIngress(IngressItem&& item) noexcept
{
    for (uint64_t pos = mIngressEnqPos.load(MO::acquire);;)
    {
        if ((pos & kClosedBit) != 0U)
        {
            return PushStatus::kClosed;
        }
        MpscSlot& slot = mIngressSlots[pos & (mIngressCapacity - 1U)];
        int64_t const diff = static_cast<int64_t>(slot.sequence.load(MO::acquire) - pos);
        if (diff < 0)
        {
            return PushStatus::kFull;
        }
        if (diff == 0)
        {
            if (mIngressEnqPos.compare_exchange_weak(pos, pos + 1U, MO::acq_rel, MO::acquire))
            {
                slot.data = std::move(item);
                slot.sequence.store(pos + 1U, MO::release);
                return PushStatus::kOk;
            }
            continue;
        }
        pos = mIngressEnqPos.load(MO::acquire);
    }
}

template <typename AllocFn>
size_t RingBridge::drainCore(size_t maxItems, AllocFn&& allocTargets)
{
    auto const guard = acquireBusy(mDrainBusy);
    size_t const lim = std::min(maxItems, mIngressCapacity);
    uint64_t const startPos = mIngressDeqPos.load(MO::relaxed);
    size_t readyCount = 0U;
    while (readyCount < lim)
    {
        uint64_t const p = startPos + readyCount;
        if (mIngressSlots[p & (mIngressCapacity - 1U)].sequence.load(MO::acquire) != p + 1U)
        {
            break;
        }
        ++readyCount;
    }
    if (readyCount == 0U)
    {
        return 0U;
    }
    auto getTarget = allocTargets(readyCount);
    for (size_t i = 0U; i < readyCount; ++i)
    {
        uint64_t const p = startPos + i;
        MpscSlot& slot = mIngressSlots[p & (mIngressCapacity - 1U)];
        getTarget(i) = std::move(slot.data);
        slot.data = IngressItem{};
        slot.sequence.store(p + mIngressCapacity, MO::release);
    }
    mIngressDeqPos.store(startPos + readyCount, MO::release);
    return readyCount;
}

size_t RingBridge::drainIngress(std::vector<IngressItem>& out, size_t maxItems)
{
    out.clear();
    return drainCore(maxItems,
        [&out](size_t count)
        {
            out.resize(count);
            return [&out](size_t i) noexcept -> IngressItem& { return out[i]; };
        });
}

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_ring
{

namespace nb = ::nanobind;
using namespace tensorrt_llm::executor::direct_grpc;

namespace
{

constexpr size_t kDefaultDrainBatch = 256U;
using PromptArray = nb::ndarray<nb::numpy, int32_t const, nb::ndim<1>, nb::c_contig>;

struct StepRow
{
    uint64_t handle = 0U;
    std::vector<int32_t> tokens;
    uint8_t finishReason = 0U;
    uint32_t seq = 0U;
    uint16_t rowFlags = kRowFlagNone;
    std::vector<uint8_t> rowExtra;
    uint32_t replaceFrom = kNoReplaceFrom;
    int32_t stopIndex = kNoStopIndex;
    uint32_t decodingIter = 0U;
    uint32_t cachedTokens = 0U;
    std::optional<RowSidecar> sidecar;
};

PromptArray promptArray(IngressItem const& item)
{
    static int32_t const kEmpty = 0;
    if (!item.promptTokens || item.promptTokens->empty())
    {
        nb::capsule owner(&kEmpty, [](void*) noexcept {});
        return PromptArray(&kEmpty, {0U}, owner);
    }
    auto holder = std::make_unique<std::shared_ptr<std::vector<int32_t> const>>(item.promptTokens);
    auto* const raw = holder.get();
    nb::capsule owner(
        raw, [](void* p) noexcept { delete static_cast<std::shared_ptr<std::vector<int32_t> const>*>(p); });
    holder.release();
    return PromptArray((*raw)->data(), {(*raw)->size()}, owner);
}

std::vector<int32_t> egressRowTokens(EgressRow const& row)
{
    if (row.frame.numTokens <= kInlineTokenCapacity)
    {
        return std::vector<int32_t>(row.frame.inlineTokens, row.frame.inlineTokens + row.frame.numTokens);
    }
    if (row.overflowTokens == nullptr)
    {
        return {};
    }
    return std::vector<int32_t>(row.overflowTokens.get(), row.overflowTokens.get() + row.frame.numTokens);
}

PushStatus pushIngressPy(RingBridge& self, IngressKind kind, uint64_t sessionId, uint64_t handle,
    std::vector<int32_t> const& promptTokens, uint64_t aux, nb::bytes payload)
{
    if (self.isClosed())
    {
        return PushStatus::kClosed;
    }
    IngressItem item{.kind = kind,
        .sessionId = sessionId,
        .handle = handle,
        .aux = aux,
        .promptTokens = promptTokens.empty() ? nullptr : std::make_shared<std::vector<int32_t> const>(promptTokens),
        .payload = std::string(payload.c_str(), payload.size())};
    nb::gil_scoped_release release;
    return self.tryPushIngress(std::move(item));
}

} // namespace

struct DirectRingBindingAccess
{
    static std::pair<size_t, PushStatus> pushStepRowsPy(SessionOutbox& self, nb::sequence const& rows, uint32_t stepSeq)
    {
        if (nb::isinstance<nb::str>(rows) || nb::isinstance<nb::bytes>(rows))
        {
            throw nb::type_error("rows must be a sequence of StepRow, not str or bytes");
        }
        size_t const len = nb::len(rows);
        // Keep strong Python references alive across gil_scoped_release so neither temporary
        // Sequence wrappers nor concurrent list mutations can destroy StepRow objects while read.
        std::vector<nb::object> keepAlive;
        std::vector<RowInput> inputs;
        keepAlive.reserve(len);
        inputs.reserve(len);
        for (nb::handle h : rows)
        {
            if (h.is_none())
            {
                throw std::invalid_argument("rows must not contain None");
            }
            nb::object obj = nb::borrow<nb::object>(h);
            StepRow const* ptr = nullptr;
            if (!nb::try_cast<StepRow const*>(obj, ptr) || ptr == nullptr)
            {
                throw nb::type_error("rows elements must be StepRow instances");
            }
            StepRow const& r = *ptr;
            inputs.push_back(RowInput{.handle = r.handle,
                .seq = r.seq,
                .stepSeq = stepSeq,
                .tokens = r.tokens,
                .finishReason = r.finishReason,
                .rowFlags = r.rowFlags,
                .replaceFrom = r.replaceFrom,
                .stopIndex = r.stopIndex,
                .rowExtra = r.rowExtra,
                .decodingIter = r.decodingIter,
                .cachedTokens = r.cachedTokens,
                .sidecar = r.sidecar ? &(*r.sidecar) : nullptr});
            keepAlive.push_back(std::move(obj));
        }
        nb::gil_scoped_release release;
        return self.tryPushBatch(inputs);
    }

    template <typename RowT, typename RingT>
    static nb::list drainPy(RingT& self, size_t maxItems)
    {
        nb::list result;
        self.drainCore(maxItems,
            [&result](size_t count)
            {
                std::vector<RowT*> targets;
                targets.reserve(count);
                for (size_t i = 0U; i < count; ++i)
                {
                    nb::object obj = nb::cast(RowT{}, nb::rv_policy::move);
                    targets.push_back(nb::cast<RowT*>(obj));
                    result.append(std::move(obj));
                }
                return [targets = std::move(targets)](size_t i) noexcept -> RowT& { return *targets[i]; };
            });
        return result;
    }
};

void initDirectRingBindings(nb::module_& m)
{
    m.attr("FRAME_ROW_SIZE") = sizeof(FrameRow);
    m.attr("FRAME_ROW_ALIGN") = alignof(FrameRow);
    m.attr("INLINE_TOKEN_CAPACITY") = kInlineTokenCapacity;
    m.attr("NO_REPLACE_FROM") = kNoReplaceFrom;
    m.attr("NO_STOP_INDEX") = kNoStopIndex;
    m.attr("ROW_FLAG_NONE") = kRowFlagNone;
    m.attr("ROW_FLAG_FIRST_ROW") = kRowFlagFirstRow;
    m.attr("ROW_FLAG_SEQ_FINAL") = kRowFlagSeqFinal;
    m.attr("ROW_FLAG_REQUEST_DONE") = kRowFlagRequestDone;
    m.attr("ROW_FLAG_HAS_EXTRA") = kRowFlagHasExtra;
    m.attr("ROW_FLAG_HAS_LOGPROBS") = kRowFlagHasLogprobs;
    m.attr("ROW_FLAG_OMIT_FIRST_LOGPROB") = kRowFlagOmitFirstLogprob;
    m.attr("ROW_FLAG_HAS_CUM_LOGPROB") = kRowFlagHasCumLogprob;

    nb::enum_<PushStatus>(m, "PushStatus",
        "Non-blocking push status. FULL is retryable on RingBridge (ingress); on SessionOutbox (egress), FULL, "
        "BACKPRESSURE_HARD, CLOSED, and TOO_LARGE are terminal for the session.")
        .value("OK", PushStatus::kOk)
        .value("FULL", PushStatus::kFull)
        .value("CLOSED", PushStatus::kClosed)
        .value("BACKPRESSURE_HARD", PushStatus::kBackpressureHard)
        .value("TOO_LARGE", PushStatus::kTooLarge);
    nb::enum_<IngressKind>(m, "IngressKind", "MPSC ingress message kind.")
        .value("SUBMIT", IngressKind::kSubmit)
        .value("CANCEL", IngressKind::kCancel)
        .value("RELEASE", IngressKind::kRelease);
    nb::enum_<BackpressureLevel>(m, "BackpressureLevel", "Session backpressure level from unacknowledged bytes.")
        .value("NORMAL", BackpressureLevel::kNormal)
        .value("SOFT_OVERLOADED", BackpressureLevel::kSoftOverloaded)
        .value("HARD_SLOW_CONSUMER", BackpressureLevel::kHardSlowConsumer);

    nb::class_<IngressItem>(m, "IngressItem", "Ingress item drained in arrival FIFO order.")
        .def_ro("kind", &IngressItem::kind)
        .def_ro("session_id", &IngressItem::sessionId)
        .def_ro("handle", &IngressItem::handle)
        .def_ro("aux", &IngressItem::aux, "max_tokens (SUBMIT), CancelReason (CANCEL), or handoff_id (RELEASE).")
        .def_prop_ro("prompt_tokens", &promptArray, nb::rv_policy::automatic, "Zero-copy read-only int32 NumPy view.")
        .def_prop_ro("payload", [](IngressItem const& i) { return nb::bytes(i.payload.data(), i.payload.size()); });

    nb::class_<StepRow>(m, "StepRow", "Immutable egress row input for SessionOutbox.push_step_rows.")
        .def(nb::new_(
                 [](uint64_t handle, std::vector<int32_t> tokens, uint8_t finishReason, uint32_t seq, uint16_t rowFlags,
                     nb::bytes rowExtra, uint32_t replaceFrom, int32_t stopIndex, std::optional<double> cumLogprob,
                     uint32_t decodingIter, uint32_t cachedTokens, std::optional<float> avgDecodedTokensPerIter,
                     std::vector<float> lpSampled, std::vector<uint32_t> lpRank, std::vector<uint32_t> lpTopkOffsets,
                     std::vector<int32_t> lpTopkIds, std::vector<float> lpTopkLogprobs)
                 {
                     auto const* const raw = static_cast<uint8_t const*>(rowExtra.data());
                     bool const hasSidecar = cumLogprob.has_value() || avgDecodedTokensPerIter.has_value()
                         || !lpSampled.empty() || !lpRank.empty() || !lpTopkOffsets.empty() || !lpTopkIds.empty()
                         || !lpTopkLogprobs.empty();
                     std::optional<RowSidecar> sidecar;
                     uint16_t effFlags = rowFlags;
                     if (hasSidecar)
                     {
                         RowSidecar sc{};
                         if (cumLogprob.has_value())
                         {
                             sc.cumLogprob = *cumLogprob;
                             effFlags = static_cast<uint16_t>(effFlags | kRowFlagHasCumLogprob);
                         }
                         if (avgDecodedTokensPerIter.has_value())
                         {
                             sc.avgDecodedTokensPerIter = *avgDecodedTokensPerIter;
                         }
                         if (!lpSampled.empty())
                         {
                             effFlags = static_cast<uint16_t>(effFlags | kRowFlagHasLogprobs);
                         }
                         sc.lpSampled = std::move(lpSampled);
                         sc.lpRank = std::move(lpRank);
                         sc.lpTopkOffsets = std::move(lpTopkOffsets);
                         sc.lpTopkIds = std::move(lpTopkIds);
                         sc.lpTopkLogprobs = std::move(lpTopkLogprobs);
                         sidecar = std::move(sc);
                     }
                     return StepRow{.handle = handle,
                         .tokens = std::move(tokens),
                         .finishReason = finishReason,
                         .seq = seq,
                         .rowFlags = effFlags,
                         .rowExtra = std::vector<uint8_t>(raw, raw + rowExtra.size()),
                         .replaceFrom = replaceFrom,
                         .stopIndex = stopIndex,
                         .decodingIter = decodingIter,
                         .cachedTokens = cachedTokens,
                         .sidecar = std::move(sidecar)};
                 }),
            nb::arg("handle"), nb::arg("tokens") = std::vector<int32_t>{}, nb::arg("finish_reason") = 0U,
            nb::arg("seq") = 0U, nb::arg("row_flags") = kRowFlagNone, nb::arg("row_extra") = nb::bytes(""),
            nb::arg("replace_from") = kNoReplaceFrom, nb::arg("stop_index") = kNoStopIndex,
            nb::arg("cum_logprob") = std::nullopt, nb::arg("decoding_iter") = 0U, nb::arg("cached_tokens") = 0U,
            nb::arg("avg_decoded_tokens_per_iter") = std::nullopt, nb::arg("lp_sampled") = std::vector<float>{},
            nb::arg("lp_rank") = std::vector<uint32_t>{}, nb::arg("lp_topk_offsets") = std::vector<uint32_t>{},
            nb::arg("lp_topk_ids") = std::vector<int32_t>{}, nb::arg("lp_topk_logprobs") = std::vector<float>{})
        .def_ro("handle", &StepRow::handle)
        .def_ro("tokens", &StepRow::tokens)
        .def_ro("finish_reason", &StepRow::finishReason)
        .def_ro("seq", &StepRow::seq)
        .def_ro("row_flags", &StepRow::rowFlags)
        .def_prop_ro("row_extra", [](StepRow const& r) { return nb::bytes(r.rowExtra.data(), r.rowExtra.size()); })
        .def_ro("replace_from", &StepRow::replaceFrom)
        .def_ro("stop_index", &StepRow::stopIndex);

    nb::class_<EgressRow>(m, "EgressRow", "Owned egress row popped from SessionOutbox.drain_egress.")
        .def_prop_ro("handle", [](EgressRow const& r) { return r.frame.handle; })
        .def_prop_ro("seq", [](EgressRow const& r) { return r.frame.seq; })
        .def_prop_ro("step_seq", [](EgressRow const& r) { return r.frame.stepSeq; })
        .def_prop_ro("tokens", &egressRowTokens)
        .def_prop_ro("finish_reason", [](EgressRow const& r) { return r.frame.finishReason; })
        .def_prop_ro("row_flags", [](EgressRow const& r) { return r.frame.rowFlags; })
        .def_prop_ro("replace_from", [](EgressRow const& r) { return r.frame.replaceFrom; })
        .def_prop_ro("stop_index", [](EgressRow const& r) { return r.frame.stopIndex; })
        .def_prop_ro("row_extra", [](EgressRow const& r) { return nb::bytes(r.rowExtra.data(), r.rowExtra.size()); })
        .def_prop_ro("accounted_bytes", [](EgressRow const& r) { return r.accountedBytes; })
        .def_prop_ro("cum_logprob",
            [](EgressRow const& r) -> std::optional<double>
            {
                if (r.sidecar != nullptr && (r.frame.rowFlags & kRowFlagHasCumLogprob) != 0U)
                {
                    return r.sidecar->cumLogprob;
                }
                return std::nullopt;
            })
        .def_prop_ro("decoding_iter", [](EgressRow const& r) { return r.decodingIter; })
        .def_prop_ro("cached_tokens", [](EgressRow const& r) { return r.cachedTokens; });

    nb::class_<SessionStats>(m, "SessionStats",
        "Approximate observation of SessionOutbox counters read from independent atomics (not linearizable across "
        "fields).")
        .def_ro("pending_bytes", &SessionStats::pendingBytes)
        .def_ro("pending_count", &SessionStats::pendingCount)
        .def_ro("backpressure", &SessionStats::backpressure)
        .def_ro("slow_consumer_tripped", &SessionStats::slowConsumerTripped)
        .def_ro("closed", &SessionStats::closed)
        .def_ro("drained", &SessionStats::drained);

    nb::class_<SessionOutbox>(m, "SessionOutbox", "Lock-free SPSC egress ring with ack-driven byte watermarks.")
        .def(nb::init<size_t, uint64_t, uint64_t>(), nb::arg("egress_capacity") = kDefaultRingCapacity,
            nb::arg("soft_bytes") = kDefaultSoftBytes, nb::arg("hard_bytes") = kDefaultHardBytes)
        .def("close", &SessionOutbox::close, "Atomically fence write cursor so later pushes return CLOSED.")
        .def_prop_ro("capacity", &SessionOutbox::capacity)
        .def_prop_ro("is_closed", &SessionOutbox::isClosed)
        .def_prop_ro("is_drained", &SessionOutbox::isDrained)
        .def("push_step_rows", &DirectRingBindingAccess::pushStepRowsPy, nb::arg("rows"), nb::arg("step_seq") = 0U,
            "Push StepRow batch under one producer busy guard; returns (pushed, status). Raises on concurrent entry.")
        .def("drain_egress", &DirectRingBindingAccess::drainPy<EgressRow, SessionOutbox>,
            nb::arg("max_rows") = kDefaultDrainBatch,
            "Pop up to min(max_rows, cap) EgressRows; call ack_bytes() later. Raises on concurrent consumer.")
        .def("ack_bytes", &SessionOutbox::ackBytes, nb::arg("n_bytes"),
            "Decrement pending_bytes after acknowledgment; returns False without mutation on underflow.")
        .def("stats", &SessionOutbox::stats,
            "Return an approximate SessionStats observation (independent atomic loads, not cross-field linearizable).");

    nb::class_<RingBridge>(m, "RingBridge", "Lock-free MPSC ingress ring preserving cross-kind FIFO order.")
        .def(nb::init<size_t>(), nb::arg("ingress_capacity") = kDefaultRingCapacity)
        .def("close", &RingBridge::close, "Atomically fence enqueue cursor; drain until is_drained is True.")
        .def_prop_ro("is_closed", &RingBridge::isClosed)
        .def_prop_ro("is_drained", &RingBridge::isDrained)
        .def_prop_ro("ingress_dequeue_pos", &RingBridge::ingressDequeuePos)
        .def("push_ingress", &pushIngressPy, nb::arg("kind"), nb::arg("session_id"), nb::arg("handle"),
            nb::arg("prompt_tokens") = std::vector<int32_t>{}, nb::arg("aux") = 0U, nb::arg("payload") = nb::bytes(""),
            "Multi-producer push; returns OK, FULL (retryable), or CLOSED (terminal).")
        .def("drain_ingress", &DirectRingBindingAccess::drainPy<IngressItem, RingBridge>,
            nb::arg("max_items") = kDefaultDrainBatch,
            "Pop up to min(max_items, cap) IngressItems in FIFO order. Raises on concurrent consumer.");
}

} // namespace tensorrt_llm::nanobind::direct_ring

#if defined(TRTLLM_DIRECT_RING_STANDALONE_MODULE)
NB_MODULE(direct_ring_standalone, m)
{
    tensorrt_llm::nanobind::direct_ring::initDirectRingBindings(m);
}
#endif
#endif
