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

namespace tensorrt_llm::executor::direct_grpc
{
namespace
{

constexpr uint8_t kFree = 0U, kInUse = 1U, kReleasing = 2U;
using MO = std::memory_order;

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
    while (delta <= (~uint64_t{0U}) - cur && cur + delta <= hard)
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
    uint64_t cur = pending.load(MO::acquire);
    while (delta > 0U
        && !pending.compare_exchange_weak(cur, (cur >= delta) ? (cur - delta) : 0U, MO::acq_rel, MO::acquire))
    {
    }
}

} // namespace

SessionOutbox::SessionOutbox(size_t egressCap, size_t arenaCap, uint64_t softBytes, uint64_t hardBytes)
    : mCapacity(checkPow2(egressCap, "egress_capacity"))
    , mRing(mCapacity)
    , mArenaCap(checkPow2(arenaCap, "arena_capacity"))
    , mArena(mArenaCap)
    , mSoftBytes(softBytes)
    , mHardBytes(hardBytes)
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
        if (s.state.load(MO::acquire) == kFree)
        {
            s.buffer.assign(bytes, bytes + size);
            mArenaBytes.fetch_add(size, MO::acq_rel);
            mArenaInUse.fetch_add(1U, MO::acq_rel);
            s.state.store(kInUse, MO::release);
            mArenaCursor = (idx + 1U) & (mArenaCap - 1U);
            return idx;
        }
    }
    return kInvalidArenaIndex;
}

PushStatus SessionOutbox::tryPushRow(
    uint64_t handle, std::span<int32_t const> tokens, uint8_t finishReason, uint32_t stepSeq, std::string_view handoff)
{
    if (tokens.size() > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error("token count exceeds uint32_t");
    }
    uint64_t const w = mWritePos.load(MO::relaxed);
    bool const ov = tokens.size() > kInlineTokenCapacity;
    auto const err = mClosed.load(MO::acquire)            ? PushStatus::kClosed
        : ((w - mReadPos.load(MO::acquire)) >= mCapacity) ? PushStatus::kFull
        : (mArenaInUse.load(MO::acquire) + static_cast<size_t>(ov) + static_cast<size_t>(!handoff.empty()) > mArenaCap)
        ? PushStatus::kArenaFull
        : PushStatus::kOk;
    if (err != PushStatus::kOk)
    {
        return err;
    }
    uint64_t const ovBytes = ov ? static_cast<uint64_t>(tokens.size()) * sizeof(int32_t) : 0U;
    if (handoff.size() > (~uint64_t{0U}) - (sizeof(FrameRow) + ovBytes)
        || !reserveBytes(mPendingBytes, mHardTripped, mHardBytes, sizeof(FrameRow) + ovBytes + handoff.size()))
    {
        return PushStatus::kBackpressureHard;
    }
    FrameRow f{handle, stepSeq, 0U, kInvalidArenaIndex, kInvalidArenaIndex, static_cast<uint32_t>(tokens.size()),
        finishReason, {}};
    if (!ov && !tokens.empty())
    {
        std::memcpy(f.inlineTokens, tokens.data(), tokens.size() * sizeof(int32_t));
    }
    try
    {
        f.overflowIdx = ov ? allocArena(tokens.data(), static_cast<size_t>(ovBytes)) : kInvalidArenaIndex;
        f.handoffIdx = !handoff.empty() ? allocArena(handoff.data(), handoff.size()) : kInvalidArenaIndex;
    }
    catch (...)
    {
        uint64_t const rem = sizeof(FrameRow) + (releaseArenaSlot(f.overflowIdx) ? 0U : ovBytes)
            + (releaseArenaSlot(f.handoffIdx) ? 0U : handoff.size());
        releaseBytes(mPendingBytes, rem);
        throw;
    }
    mRing[w & (mCapacity - 1U)] = f;
    mWritePos.store(w + 1U, MO::release);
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
    mReadPos.store(r + 1U, MO::release);
    releaseBytes(mPendingBytes, sizeof(FrameRow));
    return true;
}

std::span<uint8_t const> SessionOutbox::readArena(uint32_t index) const
{
    if (index == kInvalidArenaIndex)
    {
        return {};
    }
    if (index >= mArenaCap || mArena[index].state.load(MO::acquire) != kInUse)
    {
        throw std::out_of_range("invalid or released arena slot");
    }
    return mArena[index].buffer;
}

bool SessionOutbox::releaseArenaSlot(uint32_t index) noexcept
{
    uint8_t expected = kInUse;
    if (index >= mArenaCap
        || !mArena[index].state.compare_exchange_strong(expected, kReleasing, MO::acq_rel, MO::acquire))
    {
        return false;
    }
    ArenaSlot& s = mArena[index];
    uint64_t const bytes = s.buffer.size();
    std::vector<uint8_t>{}.swap(s.buffer);
    mArenaBytes.fetch_sub(bytes, MO::acq_rel);
    s.state.store(kFree, MO::release);
    mArenaInUse.fetch_sub(1U, MO::acq_rel);
    releaseBytes(mPendingBytes, bytes);
    return true;
}

SessionStats SessionOutbox::stats() const noexcept
{
    uint64_t const cur = mPendingBytes.load(MO::acquire);
    uint64_t const w = mWritePos.load(MO::acquire);
    uint64_t const r = mReadPos.load(MO::acquire);
    auto const lvl = (cur >= mHardBytes) ? BackpressureLevel::kHardSlowConsumer
        : (cur >= mSoftBytes)            ? BackpressureLevel::kSoftOverloaded
                                         : BackpressureLevel::kNormal;
    return {cur, (w >= r) ? static_cast<size_t>(w - r) : 0U, mArenaBytes.load(MO::acquire),
        mArenaInUse.load(MO::acquire), lvl, mHardTripped.load(MO::acquire), mClosed.load(MO::acquire)};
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
    uint64_t pos = mIngressEnqPos.load(MO::relaxed);
    while (!mClosed.load(MO::acquire))
    {
        MpscSlot& slot = mIngressSlots[pos & (mIngressCapacity - 1U)];
        auto const diff = static_cast<int64_t>(slot.sequence.load(MO::acquire) - pos);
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
        pos = mIngressEnqPos.load(MO::relaxed);
    }
    return PushStatus::kClosed;
}

size_t RingBridge::drainIngress(std::vector<IngressItem>& out, size_t maxItems)
{
    size_t count = 0U;
    uint64_t pos = mIngressDeqPos.load(MO::relaxed);
    while (count < maxItems)
    {
        MpscSlot& slot = mIngressSlots[pos & (mIngressCapacity - 1U)];
        if (static_cast<int64_t>(slot.sequence.load(MO::acquire) - (pos + 1U)) < 0)
        {
            break;
        }
        out.push_back(std::move(slot.data));
        slot.data = IngressItem{};
        slot.sequence.store(pos + mIngressCapacity, MO::release);
        ++pos;
        mIngressDeqPos.store(pos, MO::relaxed);
        ++count;
    }
    return count;
}

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_ring
{
namespace
{
namespace nb = ::nanobind;
using namespace tensorrt_llm::executor::direct_grpc;
using PyRow = std::tuple<uint64_t, std::vector<int32_t>, uint8_t, nb::bytes>;
using PopRow = std::tuple<uint64_t, std::vector<int32_t>, uint8_t, uint32_t, std::string, uint32_t, uint32_t>;

nb::ndarray<nb::numpy, int32_t const, nb::ndim<1>, nb::c_contig> promptArray(IngressItem const& it)
{
    size_t const shape[1] = {it.promptTokens ? it.promptTokens->size() : 0U};
    nb::object owner;
    int32_t const* ptr = nullptr;
    if (shape[0] > 0U)
    {
        auto h = std::make_unique<std::shared_ptr<std::vector<int32_t>>>(it.promptTokens);
        ptr = (*h)->data();
        owner = nb::capsule(h.get(), [](void* p) noexcept { delete static_cast<decltype(h)::element_type*>(p); });
        h.release();
    }
    return {ptr, 1, shape, owner};
}

PushStatus pushIngressPy(RingBridge& self, IngressKind kind, uint64_t sid, uint64_t handle, std::vector<int32_t> prompt,
    uint64_t aux, nb::bytes payload)
{
    auto pt = prompt.empty() ? nullptr : std::make_shared<std::vector<int32_t>>(std::move(prompt));
    IngressItem item{kind, sid, handle, aux, std::move(pt), {payload.c_str(), payload.size()}};
    nb::gil_scoped_release rel;
    return self.tryPushIngress(std::move(item));
}

nb::tuple drainIngressPy(RingBridge& self, size_t maxItems)
{
    std::vector<IngressItem> items;
    {
        nb::gil_scoped_release rel;
        self.drainIngress(items, maxItems);
    }
    std::array<nb::list, 3> out;
    for (auto& it : items)
    {
        out[std::min<size_t>(static_cast<size_t>(it.kind), 2U)].append(nb::cast(std::move(it)));
    }
    return nb::make_tuple(out[0], out[1], out[2]);
}

std::pair<size_t, PushStatus> pushStepRowsPy(SessionOutbox& self, std::vector<PyRow> const& rows, uint32_t stepSeq)
{
    std::vector<std::string_view> hos;
    hos.reserve(rows.size());
    for (auto const& r : rows)
    {
        hos.emplace_back(std::get<3>(r).c_str(), std::get<3>(r).size());
    }
    nb::gil_scoped_release rel;
    for (size_t i = 0U; i < rows.size(); ++i)
    {
        auto const& r = rows[i];
        auto const st = self.tryPushRow(std::get<0>(r), std::get<1>(r), std::get<2>(r), stepSeq, hos[i]);
        if (st != PushStatus::kOk)
        {
            return {i, st};
        }
    }
    return {rows.size(), PushStatus::kOk};
}

nb::list drainEgressPy(SessionOutbox& self, size_t maxRows, bool autoRelease)
{
    std::vector<PopRow> popped;
    {
        nb::gil_scoped_release rel;
        FrameRow f{};
        while (popped.size() < maxRows && self.tryPopRow(f))
        {
            auto const ov = self.readArena(f.overflowIdx);
            size_t const n
                = ov.empty() ? std::min<size_t>(f.numTokens, kInlineTokenCapacity) : ov.size() / sizeof(int32_t);
            std::vector<int32_t> toks(n);
            if (n > 0U)
            {
                std::memcpy(toks.data(), ov.empty() ? static_cast<void const*>(f.inlineTokens) : ov.data(),
                    n * sizeof(int32_t));
            }
            auto const ho = self.readArena(f.handoffIdx);
            std::string hStr(ho.empty() ? "" : reinterpret_cast<char const*>(ho.data()), ho.size());
            if (autoRelease)
            {
                (void) self.releaseArenaSlot(f.overflowIdx);
                (void) self.releaseArenaSlot(f.handoffIdx);
            }
            popped.emplace_back(
                f.handle, std::move(toks), f.finishReason, f.stepSeq, std::move(hStr), f.overflowIdx, f.handoffIdx);
        }
    }
    nb::list out;
    for (auto& [h, toks, fin, seq, ho, oi, hi] : popped)
    {
        out.append(nb::make_tuple(h, std::move(toks), fin, seq, nb::bytes(ho.data(), ho.size()), oi, hi));
    }
    return out;
}

} // namespace

void initDirectRingBindings(nb::module_& m)
{
    using namespace tensorrt_llm::executor::direct_grpc;
    using ReleaseGil = nb::call_guard<nb::gil_scoped_release>;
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
    nb::class_<SessionStats>(m, "SessionStats")
        .def_ro("pending_bytes", &SessionStats::pendingBytes)
        .def_ro("pending_count", &SessionStats::pendingCount)
        .def_ro("arena_bytes", &SessionStats::arenaBytes)
        .def_ro("arena_in_use", &SessionStats::arenaInUse)
        .def_ro("backpressure", &SessionStats::backpressure)
        .def_ro("slow_consumer_tripped", &SessionStats::slowConsumerTripped)
        .def_ro("closed", &SessionStats::closed);
    nb::class_<IngressItem>(m, "IngressItem")
        .def_ro("kind", &IngressItem::kind)
        .def_ro("session_id", &IngressItem::sessionId)
        .def_ro("handle", &IngressItem::handle)
        .def_ro("aux", &IngressItem::aux)
        .def_prop_ro("prompt_tokens", &promptArray, nb::rv_policy::automatic)
        .def_prop_ro("payload", [](IngressItem const& it) { return nb::bytes(it.payload.data(), it.payload.size()); });
    nb::class_<RingBridge>(m, "RingBridge")
        .def(nb::init<size_t>(), nb::arg("ingress_capacity") = 4096U)
        .def("close", &RingBridge::close, ReleaseGil())
        .def_prop_ro("is_closed", &RingBridge::isClosed)
        .def("push_ingress", &pushIngressPy, nb::arg("kind"), nb::arg("session_id"), nb::arg("handle"),
            nb::arg("prompt_tokens") = std::vector<int32_t>{}, nb::arg("aux") = 0U, nb::arg("payload") = nb::bytes(""))
        .def("drain_ingress", &drainIngressPy, nb::arg("max_items") = 256U);
    nb::class_<SessionOutbox>(m, "SessionOutbox")
        .def(nb::init<size_t, size_t, uint64_t, uint64_t>(), nb::arg("egress_capacity") = 4096U,
            nb::arg("arena_capacity") = 1024U, nb::arg("soft_bytes") = uint64_t{4U} << 20U,
            nb::arg("hard_bytes") = uint64_t{16U} << 20U)
        .def("close", &SessionOutbox::close, ReleaseGil())
        .def("push_step_rows", &pushStepRowsPy, nb::arg("rows"), nb::arg("step_seq") = 0U)
        .def("drain_egress", &drainEgressPy, nb::arg("max_rows") = 256U, nb::arg("auto_release") = true)
        .def("release_arena_slot", &SessionOutbox::releaseArenaSlot, nb::arg("index"), ReleaseGil())
        .def("stats", &SessionOutbox::stats, ReleaseGil());
}

} // namespace tensorrt_llm::nanobind::direct_ring

#if defined(TRTLLM_DIRECT_RING_STANDALONE_MODULE)
NB_MODULE(direct_ring_standalone, m)
{
    tensorrt_llm::nanobind::direct_ring::initDirectRingBindings(m);
}
#endif
#endif // !defined(TRTLLM_DIRECT_RING_NO_NANOBIND)
