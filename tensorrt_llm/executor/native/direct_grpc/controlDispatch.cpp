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

#include "direct_grpc/controlDispatch.h"
#include "direct_grpc/byteBufferUtil.h"
#include "engine/v1/control.pb.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <new>
#include <utility>

namespace tensorrt_llm::executor::direct_grpc
{

namespace pbv1 = ::trtllm::engine::v1;

namespace
{

constexpr std::array<std::string_view, 9U> kDynamicUnaryMethods = {
    "/trtllm.engine.v1.ControlService/GetRuntimeMetadata",
    "/trtllm.engine.v1.ControlService/GetIterationStats",
    "/trtllm.engine.v1.ControlService/GetKvEvents",
    "/trtllm.engine.v1.ControlService/ReleaseHandoffs",
    "/trtllm.engine.v1.ControlService/GetTransceiverState",
    "/trtllm.engine.v1.ControlService/LoraLoad",
    "/trtllm.engine.v1.ControlService/LoraUnload",
    "/trtllm.engine.v1.ControlService/LoraList",
    "/trtllm.engine.v1.ControlService/Admin",
};
constexpr std::string_view kMethodSubscribeKvEvents = "/trtllm.engine.v1.ControlService/SubscribeKvEvents";

grpc::StatusCode clampGrpcStatusCode(int32_t rawCode) noexcept
{
    if (rawCode < static_cast<int32_t>(grpc::StatusCode::OK)
        || rawCode > static_cast<int32_t>(grpc::StatusCode::UNAUTHENTICATED))
    {
        return grpc::StatusCode::INTERNAL;
    }
    return static_cast<grpc::StatusCode>(rawCode);
}

class ImmediateFinishReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit ImmediateFinishReactor(grpc::Status status)
    {
        Finish(std::move(status));
    }

    void OnDone() override
    {
        delete this;
    }
};

} // namespace

bool isDynamicUnaryControlMethod(std::string_view method) noexcept
{
    return std::find(kDynamicUnaryMethods.begin(), kDynamicUnaryMethods.end(), method) != kDynamicUnaryMethods.end();
}

bool isSubscribeKvEventsMethod(std::string_view method) noexcept
{
    return method == kMethodSubscribeKvEvents;
}

struct ControlDispatchBridge::UnaryRecord
{
    uint64_t callId = 0U;
    std::mutex mu;
    DynamicUnaryReactor* reactor = nullptr;
    UnaryCompleteFn deferredCallback{};
    uint32_t liveRefs = 1U;
    bool cancelled = false;
    bool finished = false;
    bool done = false;

    [[nodiscard]] bool isLive()
    {
        std::lock_guard<std::mutex> lock(mu);
        return !cancelled && !finished && !done;
    }
};

class ControlDispatchBridge::DynamicUnaryReactor final : public grpc::ServerGenericBidiReactor
{
public:
    DynamicUnaryReactor(
        ControlDispatchBridge& bridge, std::shared_ptr<UnaryRecord> rec, std::string method, std::string peer)
        : mBridge(bridge)
        , mRecord(std::move(rec))
        , mMethod(std::move(method))
        , mPeer(std::move(peer))
    {
        mRecord->reactor = this;
        StartRead(&mReadBuf);
    }

    static void releaseRef(std::shared_ptr<UnaryRecord> const& rec, DynamicUnaryReactor* reactor)
    {
        bool shouldDelete = false;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            shouldDelete = (rec->liveRefs > 0U && --rec->liveRefs == 0U);
        }
        if (shouldDelete)
        {
            delete reactor;
        }
    }

    static bool completeRecord(std::shared_ptr<UnaryRecord> const& rec, grpc::Status status, std::string responseBytes)
    {
        DynamicUnaryReactor* reactor = nullptr;
        UnaryCompleteFn deferredCb{};
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            if (rec->finished || rec->done || (rec->reactor == nullptr && !rec->deferredCallback))
            {
                return false;
            }
            rec->finished = true;
            if (rec->reactor != nullptr)
            {
                reactor = rec->reactor;
                ++rec->liveRefs;
            }
            else
            {
                deferredCb = std::move(rec->deferredCallback);
            }
        }
        if (deferredCb)
        {
            deferredCb(std::move(status), std::move(responseBytes));
            return true;
        }
        if (status.ok())
        {
            reactor->mWriteBuf = stringToByteBuffer(responseBytes);
            reactor->StartWriteAndFinish(&reactor->mWriteBuf, grpc::WriteOptions{}, grpc::Status::OK);
        }
        else
        {
            reactor->Finish(status);
        }
        releaseRef(rec, reactor);
        return true;
    }

    void OnReadDone(bool ok) override
    {
        auto const rec = mRecord;
        if (!rec->isLive())
        {
            mReadBuf.Clear();
            return;
        }
        if (!ok)
        {
            return failRead(rec, grpc::StatusCode::CANCELLED, "control request read cancelled");
        }
        if (mReadBuf.Length() > kMaxDynamicControlRequestBytes)
        {
            return failRead(rec, grpc::StatusCode::INVALID_ARGUMENT,
                "control request exceeds maximum size of " + std::to_string(kMaxDynamicControlRequestBytes) + " bytes");
        }
        std::string rawRequest;
        try
        {
            rawRequest = byteBufferToString(mReadBuf);
            mReadBuf.Clear();
        }
        catch (std::bad_alloc const&)
        {
            return failRead(rec, grpc::StatusCode::RESOURCE_EXHAUSTED, "control request allocation failed");
        }
        ControlUnaryCall call{
            .callId = rec->callId, .method = mMethod, .requestBytes = std::move(rawRequest), .peer = mPeer};
        if (grpc::Status regStatus = mBridge.registerUnaryCall(rec, std::move(call)); !regStatus.ok())
        {
            (void) completeRecord(rec, std::move(regStatus), {});
        }
    }

    void OnCancel() override
    {
        auto const rec = mRecord;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            rec->cancelled = true;
        }
        mBridge.unregisterUnaryCall(rec->callId);
        (void) completeRecord(rec, grpc::Status(grpc::StatusCode::CANCELLED, "control RPC cancelled by peer"), {});
    }

    void OnDone() override
    {
        auto const rec = std::move(mRecord);
        uint64_t const callId = rec->callId;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            rec->reactor = nullptr;
            rec->done = true;
            rec->cancelled = true;
        }
        mBridge.unregisterUnaryCall(callId, /*releaseReactorSlot=*/true);
        releaseRef(rec, this);
    }

private:
    void failRead(std::shared_ptr<UnaryRecord> const& rec, grpc::StatusCode code, std::string msg)
    {
        mReadBuf.Clear();
        (void) completeRecord(rec, grpc::Status(code, std::move(msg)), {});
    }

    ControlDispatchBridge& mBridge;
    std::shared_ptr<UnaryRecord> mRecord;
    std::string mMethod;
    std::string mPeer;
    grpc::ByteBuffer mReadBuf;
    grpc::ByteBuffer mWriteBuf;
};

struct ControlDispatchBridge::KvStreamRecord
{
    uint64_t streamId = 0U;
    std::mutex mu;
    KvEventStreamReactor* reactor = nullptr;
    grpc::GenericCallbackServerContext* ctx = nullptr;
    uint32_t liveRefs = 1U;
    uint32_t opStartInFlight = 0U;
    bool writeInFlight = false;
    bool finishing = false;
    bool finishSent = false;
    bool cancelRequested = false;
    bool done = false;
    bool registered = false;
    grpc::Status finishStatus = grpc::Status::OK;
    std::deque<std::string> pendingBatches{};
};

class ControlDispatchBridge::KvEventStreamReactor final : public grpc::ServerGenericBidiReactor
{
public:
    KvEventStreamReactor(
        ControlDispatchBridge& bridge, std::shared_ptr<KvStreamRecord> rec, grpc::GenericCallbackServerContext* ctx)
        : mBridge(bridge)
        , mRecord(std::move(rec))
    {
        auto const hold = mRecord;
        hold->reactor = this;
        hold->ctx = ctx;
        hold->opStartInFlight = 1U;
        hold->liveRefs = 2U;
        StartRead(&mReadBuf);
        if (releaseRef(hold, this, /*decrementOp=*/true))
        {
            driveWriteOrFinish(hold);
        }
    }

    static bool releaseRef(std::shared_ptr<KvStreamRecord> const& rec, KvEventStreamReactor* reactor, bool decrementOp)
    {
        bool shouldDelete = false;
        bool needDrive = false;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            if (decrementOp && rec->opStartInFlight > 0U)
            {
                --rec->opStartInFlight;
            }
            needDrive = (rec->opStartInFlight == 0U && rec->finishing && !rec->finishSent && !rec->done
                && (!rec->writeInFlight || !rec->cancelRequested));
            shouldDelete = (rec->liveRefs > 0U && --rec->liveRefs == 0U);
        }
        if (shouldDelete)
        {
            delete reactor;
            return false;
        }
        return needDrive;
    }

    static void driveWriteOrFinish(std::shared_ptr<KvStreamRecord> const& rec)
    {
        enum class Action : uint8_t
        {
            kWrite,
            kCancel,
            kFinish,
        };
        while (true)
        {
            Action action = Action::kFinish;
            KvEventStreamReactor* reactor = nullptr;
            grpc::GenericCallbackServerContext* ctxToCancel = nullptr;
            grpc::Status status = grpc::Status::OK;
            std::string payload;
            {
                std::lock_guard<std::mutex> lock(rec->mu);
                if (rec->finishSent || rec->done || rec->reactor == nullptr)
                {
                    return;
                }
                reactor = rec->reactor;
                if (!rec->writeInFlight && !rec->pendingBatches.empty() && (!rec->finishing || rec->finishStatus.ok()))
                {
                    payload = std::move(rec->pendingBatches.front());
                    rec->pendingBatches.pop_front();
                    rec->writeInFlight = true;
                    ++rec->opStartInFlight;
                    ++rec->liveRefs;
                    action = Action::kWrite;
                }
                else if (!rec->finishing || rec->opStartInFlight != 0U)
                {
                    return;
                }
                else if (rec->writeInFlight)
                {
                    if (rec->finishStatus.ok() || rec->cancelRequested || rec->ctx == nullptr)
                    {
                        return;
                    }
                    rec->cancelRequested = true;
                    ++rec->opStartInFlight;
                    ++rec->liveRefs;
                    ctxToCancel = rec->ctx;
                    action = Action::kCancel;
                }
                else
                {
                    rec->finishSent = true;
                    ++rec->liveRefs;
                    status = rec->finishStatus;
                    action = Action::kFinish;
                }
            }
            if (action == Action::kFinish)
            {
                reactor->Finish(status);
                (void) releaseRef(rec, reactor, /*decrementOp=*/false);
                return;
            }
            if (action == Action::kCancel)
            {
                ctxToCancel->TryCancel();
            }
            else
            {
                reactor->mWriteBuf = stringToByteBuffer(payload);
                reactor->StartWrite(&reactor->mWriteBuf);
            }
            if (!releaseRef(rec, reactor, /*decrementOp=*/true))
            {
                return;
            }
        }
    }

    static void beginFinish(std::shared_ptr<KvStreamRecord> const& rec, grpc::Status status)
    {
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            if (!rec->finishing && !rec->done)
            {
                rec->finishing = true;
                rec->finishStatus = std::move(status);
                if (!rec->finishStatus.ok())
                {
                    rec->pendingBatches.clear();
                }
            }
        }
        driveWriteOrFinish(rec);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            mReadBuf.Clear();
            return beginFinish(mRecord, grpc::Status(grpc::StatusCode::CANCELLED, "SubscribeKvEvents cancelled"));
        }
        if (mReadBuf.Length() > kMaxSubscribeKvRequestBytes)
        {
            mReadBuf.Clear();
            return beginFinish(mRecord,
                grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                    "SubscribeKvEventsRequest exceeds maximum size of " + std::to_string(kMaxSubscribeKvRequestBytes)
                        + " bytes"));
        }
        pbv1::SubscribeKvEventsRequest req;
        std::string const raw = byteBufferToString(mReadBuf);
        mReadBuf.Clear();
        if (!req.ParseFromString(raw))
        {
            return beginFinish(
                mRecord, grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Malformed SubscribeKvEventsRequest"));
        }
        KvStreamEvent const openEv{.kind = KvStreamEventKind::kOpened,
            .streamId = mRecord->streamId,
            .hasFromEventId = req.has_from_event_id(),
            .fromEventId = req.has_from_event_id() ? req.from_event_id() : 0U};
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (mRecord->finishing || mRecord->done)
            {
                return;
            }
            mRecord->registered = true;
        }
        mBridge.registerKvStream(mRecord, openEv);
    }

    void OnWriteDone(bool ok) override
    {
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            mRecord->writeInFlight = false;
            if (!ok && !mRecord->finishing)
            {
                mRecord->finishing = true;
                mRecord->finishStatus = grpc::Status(grpc::StatusCode::CANCELLED, "SubscribeKvEvents write failed");
            }
        }
        driveWriteOrFinish(mRecord);
    }

    void OnCancel() override
    {
        beginFinish(mRecord, grpc::Status(grpc::StatusCode::CANCELLED, "SubscribeKvEvents cancelled"));
    }

    void OnDone() override
    {
        auto const rec = std::move(mRecord);
        uint64_t const sid = rec->streamId;
        bool wasRegistered = false;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            rec->reactor = nullptr;
            rec->ctx = nullptr;
            rec->done = true;
            wasRegistered = rec->registered;
            rec->pendingBatches.clear();
        }
        mBridge.unregisterKvStream(sid, wasRegistered, /*releaseReactorSlot=*/true);
        (void) releaseRef(rec, this, /*decrementOp=*/false);
    }

private:
    ControlDispatchBridge& mBridge;
    std::shared_ptr<KvStreamRecord> mRecord;
    grpc::ByteBuffer mReadBuf;
    grpc::ByteBuffer mWriteBuf;
};

ControlDispatchBridge::ControlDispatchBridge(
    size_t maxPendingUnary, size_t maxKvQueuePerStream, size_t maxKvEventStreams)
    : mMaxPendingUnary(std::max<size_t>(1U, maxPendingUnary))
    , mMaxKvQueuePerStream(std::max<size_t>(1U, maxKvQueuePerStream))
    , mMaxKvEventStreams(std::clamp<size_t>(maxKvEventStreams, 1U, kMaxKvStreamEvents - 1U))
{
}

ControlDispatchBridge::~ControlDispatchBridge()
{
    shutdown("control bridge destroyed");
}

grpc::Status ControlDispatchBridge::inactiveStatusLocked(std::string msg) const
{
    bool const down = mShutdown.load(std::memory_order_acquire);
    if (!down && mHandlerActive.load(std::memory_order_acquire))
    {
        return grpc::Status::OK;
    }
    return grpc::Status(down ? grpc::StatusCode::UNAVAILABLE : grpc::StatusCode::UNIMPLEMENTED, std::move(msg));
}

void ControlDispatchBridge::shutdown(std::string const& reason)
{
    mShutdown.store(true, std::memory_order_release);
    mHandlerActive.store(false, std::memory_order_release);
    std::vector<std::shared_ptr<UnaryRecord>> unaryRecords;
    std::vector<std::shared_ptr<KvStreamRecord>> streamRecords;
    {
        std::lock_guard<std::mutex> lock(mMu);
        mPendingCalls.clear();
        unaryRecords.reserve(mActiveCalls.size());
        for (auto& [id, rec] : mActiveCalls)
        {
            unaryRecords.push_back(std::move(rec));
        }
        mActiveCalls.clear();
        streamRecords.reserve(mKvStreams.size());
        for (auto& [id, rec] : mKvStreams)
        {
            streamRecords.push_back(std::move(rec));
        }
        mKvStreams.clear();
    }
    mWorkCv.notify_all();

    grpc::Status const unavail(grpc::StatusCode::UNAVAILABLE, reason);
    for (auto const& rec : unaryRecords)
    {
        (void) DynamicUnaryReactor::completeRecord(rec, unavail, {});
    }
    for (auto const& rec : streamRecords)
    {
        KvEventStreamReactor::beginFinish(rec, unavail);
    }
}

grpc::ServerGenericBidiReactor* ControlDispatchBridge::createUnaryReactor(std::string method, std::string peer)
{
    std::shared_ptr<UnaryRecord> rec;
    grpc::Status reject = grpc::Status::OK;
    {
        std::lock_guard<std::mutex> lock(mMu);
        reject = inactiveStatusLocked("Control handler not active for " + method);
        if (reject.ok()
            && (mInflightUnaryReactors >= mMaxPendingUnary || mActiveCalls.size() >= mMaxPendingUnary
                || mPendingCalls.size() >= mMaxPendingUnary))
        {
            reject = grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many concurrent control RPCs");
        }
        else if (reject.ok())
        {
            rec = std::make_shared<UnaryRecord>();
            rec->callId = mNextCallId.fetch_add(1U, std::memory_order_acq_rel);
            ++mInflightUnaryReactors;
        }
    }
    if (!reject.ok())
    {
        return new ImmediateFinishReactor(std::move(reject));
    }
    return new DynamicUnaryReactor(*this, std::move(rec), std::move(method), std::move(peer));
}

grpc::ServerGenericBidiReactor* ControlDispatchBridge::createKvStreamReactor(grpc::GenericCallbackServerContext* ctx)
{
    std::shared_ptr<KvStreamRecord> rec;
    grpc::Status reject = grpc::Status::OK;
    {
        std::lock_guard<std::mutex> lock(mMu);
        reject = inactiveStatusLocked("KV event streaming handler is not active");
        if (reject.ok() && (mInflightKvReactors >= mMaxKvEventStreams || mKvStreams.size() >= mMaxKvEventStreams))
        {
            reject
                = grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many concurrent SubscribeKvEvents streams");
        }
        else if (reject.ok())
        {
            rec = std::make_shared<KvStreamRecord>();
            rec->streamId = mNextStreamId.fetch_add(1U, std::memory_order_acq_rel);
            ++mInflightKvReactors;
        }
    }
    if (!reject.ok())
    {
        return new ImmediateFinishReactor(std::move(reject));
    }
    return new KvEventStreamReactor(*this, std::move(rec), ctx);
}

std::pair<uint64_t, grpc::Status> ControlDispatchBridge::submitDeferredUnary(
    std::string method, std::string requestBytes, std::string peer, UnaryCompleteFn onComplete)
{
    if (!onComplete)
    {
        return {0U, grpc::Status(grpc::StatusCode::INTERNAL, "Deferred unary callback is empty")};
    }
    auto rec = std::make_shared<UnaryRecord>();
    uint64_t const callId = mNextCallId.fetch_add(1U, std::memory_order_acq_rel);
    rec->callId = callId;
    rec->deferredCallback = std::move(onComplete);
    ControlUnaryCall call{.callId = callId,
        .method = std::move(method),
        .requestBytes = std::move(requestBytes),
        .peer = std::move(peer)};
    grpc::Status regStatus = registerUnaryCall(std::move(rec), std::move(call));
    if (!regStatus.ok())
    {
        return {0U, std::move(regStatus)};
    }
    return {callId, grpc::Status::OK};
}

void ControlDispatchBridge::cancelDeferredUnary(uint64_t callId)
{
    if (callId != 0U)
    {
        unregisterUnaryCall(callId, /*releaseReactorSlot=*/false, /*finishDeferred=*/true);
    }
}

void ControlDispatchBridge::pushKvEventLocked(KvStreamEvent ev)
{
    if (mKvEvents.size() >= kMaxKvStreamEvents)
    {
        mKvEvents.pop_front();
    }
    mKvEvents.push_back(ev);
}

grpc::Status ControlDispatchBridge::registerUnaryCall(std::shared_ptr<UnaryRecord> rec, ControlUnaryCall call)
{
    {
        std::lock_guard<std::mutex> lock(mMu);
        if (grpc::Status inactive = inactiveStatusLocked("Control handler not active for " + call.method);
            !inactive.ok())
        {
            return inactive;
        }
        if (mActiveCalls.size() >= mMaxPendingUnary || mPendingCalls.size() >= mMaxPendingUnary)
        {
            return grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many pending unary control RPCs");
        }
        if (!rec->isLive())
        {
            return grpc::Status(grpc::StatusCode::CANCELLED, "Unary control RPC already cancelled");
        }
        mActiveCalls.emplace(rec->callId, std::move(rec));
        mPendingCalls.push_back(std::move(call));
    }
    mWorkCv.notify_one();
    return grpc::Status::OK;
}

void ControlDispatchBridge::unregisterUnaryCall(uint64_t callId, bool releaseReactorSlot, bool finishDeferred)
{
    std::lock_guard<std::mutex> lock(mMu);
    if (releaseReactorSlot && mInflightUnaryReactors > 0U)
    {
        --mInflightUnaryReactors;
    }
    std::shared_ptr<UnaryRecord> rec;
    if (auto const it = mActiveCalls.find(callId); it != mActiveCalls.end())
    {
        rec = std::move(it->second);
        mActiveCalls.erase(it);
    }
    std::erase_if(mPendingCalls, [callId](ControlUnaryCall const& c) { return c.callId == callId; });
    if (rec != nullptr)
    {
        std::lock_guard<std::mutex> recLock(rec->mu);
        rec->cancelled = true;
        if (finishDeferred)
        {
            rec->finished = true;
            rec->deferredCallback = nullptr;
        }
    }
}

void ControlDispatchBridge::registerKvStream(std::shared_ptr<KvStreamRecord> rec, KvStreamEvent openEvent)
{
    grpc::Status rejectStatus = grpc::Status::OK;
    {
        std::lock_guard<std::mutex> lock(mMu);
        if (mShutdown.load(std::memory_order_acquire) || !mHandlerActive.load(std::memory_order_acquire))
        {
            rejectStatus = grpc::Status(grpc::StatusCode::UNAVAILABLE, "control bridge shutting down");
        }
        else if (mKvStreams.size() >= mMaxKvEventStreams || mKvEvents.size() >= kMaxKvStreamEvents - mMaxKvEventStreams)
        {
            rejectStatus
                = grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many concurrent SubscribeKvEvents streams");
        }
        else
        {
            mKvStreams.emplace(rec->streamId, rec);
            pushKvEventLocked(openEvent);
        }
    }
    if (!rejectStatus.ok())
    {
        return KvEventStreamReactor::beginFinish(rec, std::move(rejectStatus));
    }
    mWorkCv.notify_one();
}

void ControlDispatchBridge::unregisterKvStream(uint64_t streamId, bool emitClose, bool releaseReactorSlot)
{
    {
        std::lock_guard<std::mutex> lock(mMu);
        if (releaseReactorSlot && mInflightKvReactors > 0U)
        {
            --mInflightKvReactors;
        }
        bool const wasActive = (mKvStreams.erase(streamId) > 0U);
        if (wasActive && emitClose && !mShutdown.load(std::memory_order_acquire))
        {
            // If Python has not yet polled the matching kOpened event for this stream, cancel both
            // lifecycle events in-place so repeated open/close churn cannot crowd out active streams.
            size_t const removed = std::erase_if(mKvEvents,
                [streamId](KvStreamEvent const& ev) noexcept
                { return ev.kind == KvStreamEventKind::kOpened && ev.streamId == streamId; });
            if (removed == 0U)
            {
                pushKvEventLocked(KvStreamEvent{.kind = KvStreamEventKind::kClosed, .streamId = streamId});
            }
        }
    }
    if (emitClose)
    {
        mWorkCv.notify_one();
    }
}

bool ControlDispatchBridge::waitForWork(uint32_t timeoutMs)
{
    std::unique_lock<std::mutex> lock(mMu);
    auto const hasWork = [this]() { return !mPendingCalls.empty() || !mKvEvents.empty(); };
    (void) mWorkCv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
        [this, &hasWork]() { return mShutdown.load(std::memory_order_acquire) || hasWork(); });
    return hasWork();
}

std::vector<ControlUnaryCall> ControlDispatchBridge::pollUnaryCalls(size_t maxItems)
{
    std::vector<ControlUnaryCall> out;
    std::lock_guard<std::mutex> lock(mMu);
    out.reserve(std::min(maxItems, mPendingCalls.size()));
    while (out.size() < maxItems && !mPendingCalls.empty())
    {
        ControlUnaryCall call = std::move(mPendingCalls.front());
        mPendingCalls.pop_front();
        auto const it = mActiveCalls.find(call.callId);
        if (it == mActiveCalls.end())
        {
            continue;
        }
        if (!it->second->isLive())
        {
            mActiveCalls.erase(it);
            continue;
        }
        out.push_back(std::move(call));
    }
    return out;
}

std::vector<KvStreamEvent> ControlDispatchBridge::pollKvStreamEvents()
{
    std::lock_guard<std::mutex> lock(mMu);
    std::vector<KvStreamEvent> out(mKvEvents.begin(), mKvEvents.end());
    mKvEvents.clear();
    return out;
}

bool ControlDispatchBridge::completeUnaryCall(
    uint64_t callId, int32_t grpcStatusCode, std::string message, std::string responseBytes)
{
    std::shared_ptr<UnaryRecord> rec;
    {
        std::lock_guard<std::mutex> lock(mMu);
        auto const it = mActiveCalls.find(callId);
        if (it == mActiveCalls.end())
        {
            return false;
        }
        rec = std::move(it->second);
        mActiveCalls.erase(it);
    }
    return DynamicUnaryReactor::completeRecord(
        rec, grpc::Status(clampGrpcStatusCode(grpcStatusCode), std::move(message)), std::move(responseBytes));
}

std::shared_ptr<ControlDispatchBridge::KvStreamRecord> ControlDispatchBridge::findKvStream(uint64_t streamId) const
{
    std::lock_guard<std::mutex> lock(mMu);
    auto const it = mKvStreams.find(streamId);
    return (it != mKvStreams.end()) ? it->second : nullptr;
}

bool ControlDispatchBridge::pushKvEventBatch(uint64_t streamId, std::string serializedBatch)
{
    auto const rec = findKvStream(streamId);
    if (rec == nullptr)
    {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(rec->mu);
        if (rec->finishing || rec->done || rec->pendingBatches.size() >= mMaxKvQueuePerStream)
        {
            return false;
        }
        rec->pendingBatches.push_back(std::move(serializedBatch));
    }
    KvEventStreamReactor::driveWriteOrFinish(rec);
    return true;
}

void ControlDispatchBridge::finishKvStream(uint64_t streamId, int32_t grpcStatusCode, std::string message)
{
    if (auto const rec = findKvStream(streamId))
    {
        KvEventStreamReactor::beginFinish(rec, grpc::Status(clampGrpcStatusCode(grpcStatusCode), std::move(message)));
    }
}

size_t ControlDispatchBridge::activeKvStreamCount() const
{
    std::lock_guard<std::mutex> lock(mMu);
    return mKvStreams.size();
}

size_t ControlDispatchBridge::pendingUnaryCallCount() const
{
    std::lock_guard<std::mutex> lock(mMu);
    return mPendingCalls.size();
}

} // namespace tensorrt_llm::executor::direct_grpc
