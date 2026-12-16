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

#include "direct_grpc/ring_bridge.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#endif

static_assert(std::endian::native == std::endian::little, "ring_bridge requires little-endian host");

namespace
{

using MO = std::memory_order;
constexpr uint32_t kIdxMask = 0xFFFFFU, kMaxGen = 4094U;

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
    if (cap < 2U || cap > (size_t{1U} << 20U) || !std::has_single_bit(cap))
    {
        throw std::invalid_argument(std::string(name) + " must be a power of two in [2, 1048576]");
    }
    return cap;
}

bool reserveBytes(std::atomic<uint64_t>& pending, std::atomic<bool>& tripped, uint64_t hard, uint64_t delta) noexcept
{
    uint64_t cur = pending.load(MO::acquire);
    while (delta <= hard && cur <= hard - delta)
    {
        if (pending.compare_exchange_weak(cur, cur + delta, MO::acq_rel, MO::acquire))
        {
            if (cur + delta >= hard)
            {
                tripped.store(true, MO::release);
            }
            return true;
        }
    }
    tripped.store(true, MO::release);
    return false;
}

void releaseBytes(std::atomic<uint64_t>& pending, uint64_t delta) noexcept
{
    for (uint64_t cur = pending.load(MO::acquire);
         delta > 0U && !pending.compare_exchange_weak(cur, cur >= delta ? cur - delta : 0U, MO::acq_rel, MO::acquire);)
    {
    }
}

} // namespace

namespace tensorrt_llm::executor::direct_grpc
{

SessionOutbox::SessionOutbox(size_t egressCap, size_t arenaCap, uint64_t softBytes, uint64_t hardBytes)
    : mCapacity(checkPow2(egressCap, "egress_capacity"))
    , mArenaCap(checkPow2(arenaCap, "arena_capacity"))
    , mSoftBytes(softBytes)
    , mHardBytes(hardBytes)
    , mRing(mCapacity)
    , mArena(std::make_unique<ArenaSlot[]>(mArenaCap))
{
    if (softBytes == 0U || softBytes > hardBytes)
    {
        throw std::invalid_argument("watermark requires 0 < soft_bytes <= hard_bytes");
    }
}

uint32_t SessionOutbox::allocArena(void const* data, size_t size)
{
    auto const* bytes = static_cast<uint8_t const*>(data);
    for (size_t step = 0U; step < mArenaCap; ++step)
    {
        uint32_t const idx = static_cast<uint32_t>((mArenaCursor + step) & (mArenaCap - 1U));
        ArenaSlot& s = mArena[idx];
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.inUse)
        {
            s.buffer.assign(bytes, bytes + size);
            s.gen = (s.gen % kMaxGen) + 1U;
            s.inUse = true;
            mArenaBytes.fetch_add(size, MO::acq_rel);
            mArenaInUse.fetch_add(1U, MO::acq_rel);
            mArenaCursor = (idx + 1U) & (mArenaCap - 1U);
            return (s.gen << 20U) | idx;
        }
    }
    return kInvalidArenaIndex;
}

PushStatus SessionOutbox::tryPushRow(
    uint64_t handle, std::span<int32_t const> tokens, uint8_t finishReason, uint32_t stepSeq, std::string_view handoff)
{
    auto const guard = acquireBusy(mPushBusy);
    if (tokens.size() > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error("token count exceeds uint32_t");
    }
    uint64_t const w = mWritePos.load(MO::relaxed);
    bool const ov = tokens.size() > kInlineTokenCapacity;
    auto const err = mClosed.load(MO::acquire)                                                ? PushStatus::kClosed
        : ((w - mReadPos.load(MO::acquire)) >= mCapacity)                                     ? PushStatus::kFull
        : (mArenaInUse.load(MO::acquire) + size_t{ov} + size_t{!handoff.empty()} > mArenaCap) ? PushStatus::kArenaFull
                                                                                              : PushStatus::kOk;
    if (err != PushStatus::kOk)
    {
        return err;
    }
    uint64_t const ovBytes = ov ? static_cast<uint64_t>(tokens.size()) * sizeof(int32_t) : 0U;
    uint64_t const baseBytes = sizeof(FrameRow) + ovBytes;
    if (handoff.size() > std::numeric_limits<uint64_t>::max() - baseBytes
        || !reserveBytes(mPendingBytes, mHardTripped, mHardBytes, baseBytes + handoff.size()))
    {
        return PushStatus::kBackpressureHard;
    }
    FrameRow f{handle, stepSeq, 0U, kInvalidArenaIndex, kInvalidArenaIndex, static_cast<uint32_t>(tokens.size()),
        finishReason, {}};
    if (!ov)
    {
        std::copy_n(tokens.data(), tokens.size(), f.inlineTokens);
    }
    bool ok = false;
    Defer rb{[&]() noexcept
        {
            if (!ok)
            {
                releaseBytes(mPendingBytes,
                    sizeof(FrameRow) + (releaseArenaSlot(f.overflowIdx) ? 0U : ovBytes) + handoff.size());
            }
        }};
    if ((ov && (f.overflowIdx = allocArena(tokens.data(), static_cast<size_t>(ovBytes))) == kInvalidArenaIndex)
        || (!handoff.empty() && (f.handoffIdx = allocArena(handoff.data(), handoff.size())) == kInvalidArenaIndex))
    {
        return PushStatus::kArenaFull;
    }
    mRing[w & (mCapacity - 1U)] = f;
    mWritePos.store(w + 1U, MO::release);
    ok = true;
    return PushStatus::kOk;
}

bool SessionOutbox::tryPopRow(FrameRow& out) noexcept
{
    uint64_t const r = mReadPos.load(MO::relaxed);
    if (r == mWritePos.load(MO::acquire))
    {
        return false;
    }
    out = mRing[r & (mCapacity - 1U)];
    releaseBytes(mPendingBytes, sizeof(FrameRow));
    mReadPos.store(r + 1U, MO::release);
    return true;
}

size_t SessionOutbox::drainFrames(std::vector<FrameRow>& out, size_t maxRows)
{
    auto const guard = acquireBusy(mPopBusy);
    size_t const lim = std::min(maxRows, mCapacity);
    out.clear();
    for (FrameRow fr{}; out.size() < lim && tryPopRow(fr);)
    {
        out.push_back(fr);
    }
    return out.size();
}

std::vector<uint8_t> SessionOutbox::readArena(uint32_t handle)
{
    uint32_t const idx = handle & kIdxMask, gen = handle >> 20U;
    if (idx >= mArenaCap || gen == 0U || gen > kMaxGen)
    {
        return {};
    }
    ArenaSlot& s = mArena[idx];
    std::lock_guard<std::mutex> lk(s.mu);
    return (s.inUse && s.gen == gen) ? s.buffer : std::vector<uint8_t>{};
}

bool SessionOutbox::releaseArenaSlot(uint32_t handle) noexcept
{
    uint32_t const idx = handle & kIdxMask, gen = handle >> 20U;
    if (idx >= mArenaCap || gen == 0U || gen > kMaxGen)
    {
        return false;
    }
    ArenaSlot& s = mArena[idx];
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.inUse || s.gen != gen)
    {
        return false;
    }
    uint64_t const bytes = s.buffer.size();
    std::vector<uint8_t>{}.swap(s.buffer);
    s.inUse = false;
    mArenaBytes.fetch_sub(bytes, MO::acq_rel);
    releaseBytes(mPendingBytes, bytes);
    mArenaInUse.fetch_sub(1U, MO::acq_rel);
    return true;
}

SessionStats SessionOutbox::stats() const noexcept
{
    uint64_t const pb = mPendingBytes.load(MO::acquire);
    uint64_t const w = mWritePos.load(MO::acquire), r = mReadPos.load(MO::acquire);
    auto const bp = (pb >= mHardBytes) ? BackpressureLevel::kHardSlowConsumer
        : (pb >= mSoftBytes)           ? BackpressureLevel::kSoftOverloaded
                                       : BackpressureLevel::kNormal;
    return {pb, static_cast<size_t>(w >= r ? (w - r) : 0U), mArenaBytes.load(MO::acquire),
        mArenaInUse.load(MO::acquire), bp, mHardTripped.load(MO::acquire), mClosed.load(MO::acquire)};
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

PushStatus RingBridge::tryPushIngress(IngressItem&& item) noexcept
{
    for (uint64_t pos = mIngressEnqPos.load(MO::relaxed);;)
    {
        if (mClosed.load(MO::acquire))
        {
            return PushStatus::kClosed;
        }
        MpscSlot& slot = mIngressSlots[pos & (mIngressCapacity - 1U)];
        int64_t const diff = static_cast<int64_t>(slot.sequence.load(MO::acquire) - pos);
        if (diff < 0)
        {
            return PushStatus::kFull;
        }
        if (diff == 0 && mIngressEnqPos.compare_exchange_weak(pos, pos + 1U, MO::relaxed))
        {
            slot.data = std::move(item);
            slot.sequence.store(pos + 1U, MO::release);
            return PushStatus::kOk;
        }
        if (diff > 0)
        {
            pos = mIngressEnqPos.load(MO::relaxed);
        }
    }
}

size_t RingBridge::drainIngress(std::vector<IngressItem>& out, size_t maxItems)
{
    auto const guard = acquireBusy(mDrainBusy);
    size_t const lim = std::min(maxItems, mIngressCapacity);
    out.clear();
    out.reserve(std::min<size_t>(lim, 256U));
    uint64_t pos = mIngressDeqPos.load(MO::relaxed);
    for (size_t n = 0U; n < lim; ++n)
    {
        MpscSlot& slot = mIngressSlots[pos & (mIngressCapacity - 1U)];
        if (static_cast<int64_t>(slot.sequence.load(MO::acquire) - (pos + 1U)) != 0)
        {
            break;
        }
        out.push_back(std::move(slot.data));
        slot.data = IngressItem{};
        slot.sequence.store(pos + mIngressCapacity, MO::release);
        ++pos;
    }
    mIngressDeqPos.store(pos, MO::release);
    return out.size();
}

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_ring
{

namespace nb = ::nanobind;
using namespace tensorrt_llm::executor::direct_grpc;

namespace
{

using PromptArray = nb::ndarray<nb::numpy, int32_t const, nb::ndim<1>, nb::c_contig>;
using StepRowIn = std::tuple<uint64_t, std::vector<int32_t>, uint8_t, nb::bytes>;
using EgressRowOut = std::tuple<uint64_t, std::vector<int32_t>, uint8_t, uint32_t, nb::bytes, uint32_t, uint32_t>;

PromptArray promptArray(IngressItem const& item)
{
    static int32_t const kEmpty = 0;
    if (!item.promptTokens || item.promptTokens->empty())
    {
        nb::capsule owner(const_cast<int32_t*>(&kEmpty), [](void*) noexcept {});
        return PromptArray(&kEmpty, {0U}, owner);
    }
    auto* holder = new std::shared_ptr<std::vector<int32_t>>(item.promptTokens);
    nb::capsule owner(holder, [](void* p) noexcept { delete static_cast<std::shared_ptr<std::vector<int32_t>>*>(p); });
    return PromptArray((*holder)->data(), {(*holder)->size()}, owner);
}

PushStatus pushIngressPy(RingBridge& self, IngressKind kind, uint64_t sessionId, uint64_t handle,
    std::vector<int32_t> const& promptTokens, uint64_t aux, nb::bytes payload)
{
    if (self.isClosed())
    {
        return PushStatus::kClosed;
    }
    IngressItem item{kind, sessionId, handle, aux,
        promptTokens.empty() ? nullptr : std::make_shared<std::vector<int32_t>>(promptTokens),
        std::string(payload.c_str(), payload.size())};
    nb::gil_scoped_release release;
    return self.tryPushIngress(std::move(item));
}

auto drainIngressPy(RingBridge& self, size_t maxItems)
{
    std::vector<IngressItem> batch;
    self.drainIngress(batch, maxItems);
    std::array<std::vector<IngressItem>, 3U> b;
    for (auto& it : batch)
    {
        b[std::min<size_t>(static_cast<size_t>(it.kind), 2U)].push_back(std::move(it));
    }
    return std::make_tuple(std::move(b[0]), std::move(b[1]), std::move(b[2]));
}

std::pair<size_t, PushStatus> pushStepRowsPy(SessionOutbox& self, std::vector<StepRowIn> const& rows, uint32_t stepSeq)
{
    if (self.stats().closed)
    {
        return {0U, PushStatus::kClosed};
    }
    std::vector<std::string_view> hos;
    hos.reserve(rows.size());
    for (auto const& r : rows)
    {
        hos.emplace_back(std::get<3>(r).c_str(), std::get<3>(r).size());
    }
    nb::gil_scoped_release release;
    for (size_t i = 0U; i < rows.size(); ++i)
    {
        auto const& r = rows[i];
        if (auto const st = self.tryPushRow(std::get<0>(r), std::get<1>(r), std::get<2>(r), stepSeq, hos[i]);
            st != PushStatus::kOk)
        {
            return {i, st};
        }
    }
    return {rows.size(), PushStatus::kOk};
}

std::vector<EgressRowOut> drainEgressPy(SessionOutbox& self, size_t maxRows, bool autoRelease)
{
    std::vector<FrameRow> frames;
    bool commit = false;
    Defer cleanup{[&]() noexcept
        {
            for (auto const& f : frames)
            {
                if (autoRelease || !commit)
                {
                    (void) self.releaseArenaSlot(f.overflowIdx);
                    (void) self.releaseArenaSlot(f.handoffIdx);
                }
            }
        }};
    {
        nb::gil_scoped_release release;
        self.drainFrames(frames, maxRows);
    }
    std::vector<EgressRowOut> out;
    out.reserve(frames.size());
    for (auto const& f : frames)
    {
        std::vector<int32_t> toks(f.numTokens);
        if (f.numTokens <= kInlineTokenCapacity)
        {
            std::copy_n(f.inlineTokens, f.numTokens, toks.data());
        }
        else
        {
            auto const ov = self.readArena(f.overflowIdx);
            if (ov.size() != static_cast<size_t>(f.numTokens) * sizeof(int32_t))
            {
                throw std::runtime_error("arena overflow slot missing or truncated");
            }
            std::memcpy(toks.data(), ov.data(), ov.size());
        }
        auto const ho = self.readArena(f.handoffIdx);
        out.emplace_back(f.handle, std::move(toks), f.finishReason, f.stepSeq,
            nb::bytes(reinterpret_cast<char const*>(ho.data()), ho.size()),
            autoRelease ? kInvalidArenaIndex : f.overflowIdx, autoRelease ? kInvalidArenaIndex : f.handoffIdx);
    }
    commit = true;
    return out;
}

} // namespace

void initDirectRingBindings(nb::module_& m)
{
    m.attr("FRAME_ROW_SIZE") = sizeof(FrameRow);
    m.attr("FRAME_ROW_ALIGN") = alignof(FrameRow);
    m.attr("INLINE_TOKEN_CAPACITY") = kInlineTokenCapacity;
    m.attr("INVALID_ARENA_INDEX") = kInvalidArenaIndex;
    nb::enum_<PushStatus>(m, "PushStatus")
        .value("OK", PushStatus::kOk)
        .value("FULL", PushStatus::kFull)
        .value("CLOSED", PushStatus::kClosed)
        .value("BACKPRESSURE_HARD", PushStatus::kBackpressureHard)
        .value("ARENA_FULL", PushStatus::kArenaFull);
    nb::enum_<IngressKind>(m, "IngressKind")
        .value("SUBMIT", IngressKind::kSubmit)
        .value("CANCEL", IngressKind::kCancel)
        .value("RELEASE", IngressKind::kRelease);
    nb::enum_<BackpressureLevel>(m, "BackpressureLevel")
        .value("NORMAL", BackpressureLevel::kNormal)
        .value("SOFT_OVERLOADED", BackpressureLevel::kSoftOverloaded)
        .value("HARD_SLOW_CONSUMER", BackpressureLevel::kHardSlowConsumer);
    nb::class_<IngressItem>(m, "IngressItem")
        .def_ro("kind", &IngressItem::kind)
        .def_ro("session_id", &IngressItem::sessionId)
        .def_ro("handle", &IngressItem::handle)
        .def_ro("aux", &IngressItem::aux)
        .def_prop_ro("prompt_tokens", &promptArray, nb::rv_policy::automatic)
        .def_prop_ro("payload", [](IngressItem const& i) { return nb::bytes(i.payload.data(), i.payload.size()); });
    nb::class_<SessionStats>(m, "SessionStats")
        .def_ro("pending_bytes", &SessionStats::pendingBytes)
        .def_ro("pending_count", &SessionStats::pendingCount)
        .def_ro("arena_bytes", &SessionStats::arenaBytes)
        .def_ro("arena_in_use", &SessionStats::arenaInUse)
        .def_ro("backpressure", &SessionStats::backpressure)
        .def_ro("slow_consumer_tripped", &SessionStats::slowConsumerTripped)
        .def_ro("closed", &SessionStats::closed);
    nb::class_<SessionOutbox>(m, "SessionOutbox")
        .def(nb::init<size_t, size_t, uint64_t, uint64_t>(), nb::arg("egress_capacity") = 4096U,
            nb::arg("arena_capacity") = 1024U, nb::arg("soft_bytes") = uint64_t{4U} << 20U,
            nb::arg("hard_bytes") = uint64_t{16U} << 20U)
        .def("close", &SessionOutbox::close)
        .def_prop_ro("is_closed", [](SessionOutbox const& s) { return s.stats().closed; })
        .def("push_step_rows", &pushStepRowsPy, nb::arg("rows"), nb::arg("step_seq") = 0U)
        .def("drain_egress", &drainEgressPy, nb::arg("max_rows") = 256U, nb::arg("auto_release") = true)
        .def("release_arena_slot", &SessionOutbox::releaseArenaSlot, nb::arg("arena_idx"))
        .def("stats", &SessionOutbox::stats);
    nb::class_<RingBridge>(m, "RingBridge")
        .def(nb::init<size_t>(), nb::arg("ingress_capacity") = 4096U)
        .def("close", &RingBridge::close)
        .def_prop_ro("is_closed", &RingBridge::isClosed)
        .def("push_ingress", &pushIngressPy, nb::arg("kind"), nb::arg("session_id"), nb::arg("handle"),
            nb::arg("prompt_tokens") = std::vector<int32_t>{}, nb::arg("aux") = 0U, nb::arg("payload") = nb::bytes(""))
        .def("drain_ingress", &drainIngressPy, nb::arg("max_items") = 256U, nb::call_guard<nb::gil_scoped_release>());
}

} // namespace tensorrt_llm::nanobind::direct_ring

#if defined(TRTLLM_DIRECT_RING_STANDALONE_MODULE)
NB_MODULE(direct_ring_standalone, m)
{
    tensorrt_llm::nanobind::direct_ring::initDirectRingBindings(m);
}
#endif
#endif
