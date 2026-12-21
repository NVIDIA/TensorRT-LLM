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

#include "direct_grpc/grpcServer.h"

#include <grpcpp/generic/async_generic_service.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/health_check_service_interface.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if defined(__linux__)
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(TRTLLM_DIRECT_ENGINE_SERVICE_NO_NANOBIND)
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#endif

namespace tensorrt_llm::executor::direct_grpc
{

namespace pbv1 = ::trtllm::engine::v1;

namespace
{

constexpr std::string_view kSessionStreamMethod = "/trtllm.engine.v1.SessionService/Stream";
constexpr std::string_view kControlHealthMethod = "/trtllm.engine.v1.ControlService/Health";
constexpr std::string_view kControlGetInfoMethod = "/trtllm.engine.v1.ControlService/GetInfo";
constexpr std::string_view kControlGetLoadMethod = "/trtllm.engine.v1.ControlService/GetLoad";
constexpr std::string_view kControlGetKvCapacityMethod = "/trtllm.engine.v1.ControlService/GetKvCapacity";

uint64_t steadyClockNs() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

uint64_t unixClockMs() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count());
}

uint64_t unixClockNs() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count());
}

bool isValidLoopbackIpv4(std::string_view host) noexcept
{
    if (!host.starts_with("127."))
    {
        return false;
    }
    int octets = 0;
    size_t pos = 0U;
    while (pos < host.size())
    {
        size_t const dot = host.find('.', pos);
        std::string_view const part = (dot == std::string_view::npos) ? host.substr(pos) : host.substr(pos, dot - pos);
        if (part.empty() || part.size() > 3U)
        {
            return false;
        }
        int val = 0;
        for (char const c : part)
        {
            if (c < '0' || c > '9')
            {
                return false;
            }
            val = val * 10 + (c - '0');
        }
        if (val > 255)
        {
            return false;
        }
        ++octets;
        if (dot == std::string_view::npos)
        {
            break;
        }
        pos = dot + 1U;
    }
    return octets == 4;
}

std::string extractFilesystemUdsPath(std::string_view endpoint)
{
    if (endpoint.starts_with("unix-abstract:"))
    {
        return {};
    }
    if (endpoint.starts_with("unix://"))
    {
        return std::string(endpoint.substr(7U));
    }
    if (endpoint.starts_with("unix:"))
    {
        return std::string(endpoint.substr(5U));
    }
    return {};
}

std::string byteBufferToString(grpc::ByteBuffer const& buf)
{
    std::vector<grpc::Slice> slices;
    (void) buf.Dump(&slices);
    size_t total = 0U;
    for (auto const& s : slices)
    {
        total += s.size();
    }
    std::string out;
    out.reserve(total);
    for (auto const& s : slices)
    {
        out.append(reinterpret_cast<char const*>(s.begin()), s.size());
    }
    return out;
}

grpc::ByteBuffer stringToByteBuffer(std::string_view data)
{
    grpc::Slice slice(data.data(), data.size());
    return grpc::ByteBuffer(&slice, 1);
}

constexpr size_t kMaxFrontendLabelBytes = 256U;

bool isValidPort(std::string_view portStr) noexcept
{
    if (portStr.empty() || portStr.size() > 5U)
    {
        return false;
    }
    uint32_t port = 0U;
    for (char const c : portStr)
    {
        if (c < '0' || c > '9')
        {
            return false;
        }
        port = port * 10U + static_cast<uint32_t>(c - '0');
    }
    return port <= 65535U;
}

std::string serializeNoticeServerMessage(pbv1::SessionNoticeKind kind, std::string const& message)
{
    pbv1::ServerMessage msg;
    auto* notice = msg.mutable_notice();
    notice->set_kind(kind);
    if (!message.empty())
    {
        notice->set_message(message);
    }
    std::string out;
    msg.SerializeToString(&out);
    return out;
}

} // namespace

bool isLoopbackOrUdsEndpoint(std::string_view endpoint)
{
    if (endpoint.empty())
    {
        return false;
    }
    for (char const c : endpoint)
    {
        if (c == ',' || static_cast<unsigned char>(c) <= 0x20U)
        {
            return false;
        }
    }
    if (endpoint.starts_with("unix-abstract:"))
    {
        return false;
    }
    if (endpoint.starts_with("unix://"))
    {
        return endpoint.size() > 7U;
    }
    if (endpoint.starts_with("unix:"))
    {
        return endpoint.size() > 5U;
    }
    std::string_view target = endpoint;
    if (target.starts_with("ipv4:"))
    {
        target.remove_prefix(5U);
    }
    else if (target.starts_with("ipv6:"))
    {
        target.remove_prefix(5U);
    }
    else if (target.starts_with("dns:///"))
    {
        target.remove_prefix(7U);
    }
    if (target.starts_with("[::1]:"))
    {
        return isValidPort(target.substr(6U));
    }
    size_t const colon = target.rfind(':');
    if (colon == std::string_view::npos || colon == 0U || colon + 1U >= target.size())
    {
        return false;
    }
    std::string_view const host = target.substr(0U, colon);
    std::string_view const port = target.substr(colon + 1U);
    return isValidPort(port) && (host == "localhost" || isValidLoopbackIpv4(host));
}

struct DirectGrpcServer::SessionRecord
{
    uint64_t sessionId = 0U;
    std::shared_ptr<SessionOutbox> outbox;
    std::mutex mu;
    SessionBidiReactor* reactor = nullptr;
    grpc::GenericCallbackServerContext* ctx = nullptr;
    FrameCoalescer coalescer;
    std::chrono::steady_clock::time_point createdAt;
    uint32_t effectiveMinor = kDirectProtocolMinor;
    uint64_t nextBatchSeq = 0U;
    uint32_t liveRefs = 1U;        //!< Ownership refcount (1 = gRPC until OnDone, +1 per checked-out caller).
    uint32_t opStartInFlight = 0U; //!< Active StartRead/StartWrite/TryCancel calls outside mu (blocks Finish).
    bool accepted = false;
    bool writeInFlight = false;
    bool finishing = false;
    bool forceImmediateClose = false;
    bool finishSent = false;
    bool cancelRequested = false;
    bool done = false;
    bool openedEventEmitted = false;
    grpc::Status pendingFinishStatus = grpc::Status::OK;
    std::string closeReason{};
    std::deque<std::string> priorityMessages{};
    HandleSet activeHandles{};
    HandleSet cancelledHandles{};

    SessionRecord(uint64_t id, CoalescerConfig const& cfg)
        : sessionId(id)
        , coalescer(cfg)
        , createdAt(std::chrono::steady_clock::now())
    {
    }
};

class DirectGrpcServer::UnaryControlReactor final : public grpc::ServerGenericBidiReactor
{
public:
    UnaryControlReactor(DirectGrpcServer& server, std::string method)
        : mServer(server)
        , mMethod(std::move(method))
    {
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(grpc::Status(grpc::StatusCode::CANCELLED, "request read cancelled"));
            return;
        }
        std::string const reqBytes = byteBufferToString(mReqBuf);
        std::string respBytes;
        grpc::Status const status = dispatchControl(reqBytes, respBytes);
        if (!status.ok())
        {
            Finish(status);
            return;
        }
        mRespBuf = stringToByteBuffer(respBytes);
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions{}, grpc::Status::OK);
    }

    void OnDone() override
    {
        delete this;
    }

private:
    grpc::Status dispatchControl(std::string const& reqBytes, std::string& respBytes)
    {
        if (mMethod == kControlHealthMethod)
        {
            pbv1::HealthRequest req;
            if (!req.ParseFromString(reqBytes))
            {
                return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid HealthRequest");
            }
            pbv1::HealthResponse resp;
            auto const st = mServer.healthState();
            resp.set_state(static_cast<pbv1::HealthState>(static_cast<int32_t>(st)));
            std::string detail;
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                detail = mServer.mHealthDetail;
            }
            auto* item = resp.add_checks();
            item->set_name("executor_loop");
            item->set_ok(st == ServerHealthState::kServing || st == ServerHealthState::kDegraded);
            item->set_message(detail);
            resp.SerializeToString(&respBytes);
            return grpc::Status::OK;
        }
        if (mMethod == kControlGetInfoMethod)
        {
            pbv1::GetInfoRequest req;
            if (!req.ParseFromString(reqBytes))
            {
                return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid GetInfoRequest");
            }
            pbv1::GetInfoResponse resp;
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                *resp.mutable_capabilities() = mServer.mValidator.capabilities();
            }
            auto* srv = resp.mutable_server();
            srv->mutable_version()->set_major(kDirectProtocolMajor);
            srv->mutable_version()->set_minor(kDirectProtocolMinor);
            srv->set_host_build(mServer.mConfig.hostBuild);
            srv->set_started_at_unix_ms(mServer.mStartedAtUnixMs.load(std::memory_order_acquire));
            srv->set_host_clock_ns(steadyClockNs());
            resp.SerializeToString(&respBytes);
            return grpc::Status::OK;
        }
        if (mMethod == kControlGetLoadMethod)
        {
            pbv1::GetLoadRequest req;
            if (!req.ParseFromString(reqBytes))
            {
                return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid GetLoadRequest");
            }
            LoadSnapshot snap{};
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                snap = mServer.mLoadSnapshot;
            }
            pbv1::LoadInfo resp;
            resp.set_running_requests(snap.runningRequests);
            resp.set_queued_requests(snap.queuedRequests);
            resp.set_inflight_handles(static_cast<uint32_t>(mServer.mTotalInflight.load(std::memory_order_acquire)));
            resp.set_kv_blocks_used(snap.kvBlocksUsed);
            resp.set_kv_blocks_total(snap.kvBlocksTotal);
            resp.set_kv_blocks_host_used(snap.kvBlocksHostUsed);
            resp.set_kv_blocks_host_total(snap.kvBlocksHostTotal);
            resp.set_running_tokens(snap.runningTokens);
            resp.set_waiting_tokens(snap.waitingTokens);
            resp.set_prefill_batch_size(snap.prefillBatchSize);
            resp.set_decode_batch_size(snap.decodeBatchSize);
            resp.set_dropped_rows(snap.droppedRows);
            resp.set_sampled_at_unix_nanos(unixClockNs());
            if (snap.hasKvBlocksFree)
            {
                resp.set_kv_blocks_free(snap.kvBlocksFree);
            }
            resp.SerializeToString(&respBytes);
            return grpc::Status::OK;
        }
        if (mMethod == kControlGetKvCapacityMethod)
        {
            pbv1::GetKvCapacityRequest req;
            if (!req.ParseFromString(reqBytes))
            {
                return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid GetKvCapacityRequest");
            }
            pbv1::KvCapacityResponse resp;
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                resp = mServer.mKvCapacity;
            }
            resp.SerializeToString(&respBytes);
            return grpc::Status::OK;
        }
        return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "Method not implemented: " + mMethod);
    }

    DirectGrpcServer& mServer;
    std::string mMethod;
    grpc::ByteBuffer mReqBuf;
    grpc::ByteBuffer mRespBuf;
};

class DirectGrpcServer::SessionBidiReactor final : public grpc::ServerGenericBidiReactor
{
public:
    SessionBidiReactor(
        DirectGrpcServer& server, std::shared_ptr<SessionRecord> record, grpc::GenericCallbackServerContext* ctx)
        : mServer(server)
        , mRecord(std::move(record))
    {
        if (mRecord == nullptr)
        {
            Finish(grpc::Status(grpc::StatusCode::UNAVAILABLE, "server is draining or not serving"));
            return;
        }
        mRecord->reactor = this;
        mRecord->ctx = ctx;
        mRecord->opStartInFlight = 1U;
        mRecord->liveRefs = 2U; // 1 for gRPC until OnDone(), 1 for this initial StartRead.
        if (!mServer.tryRegisterSession(mRecord))
        {
            mRecord.reset();
            Finish(grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "maximum concurrent sessions reached"));
            return;
        }
        StartRead(&mReadBuf);
        bool needDrive = false;
        if (releaseRef(mRecord, this, /*decrementOp=*/true, &needDrive))
        {
            return;
        }
        if (needDrive)
        {
            driveWriteOrFinish(mRecord, mServer);
        }
    }

    static void markForceCloseLocked(SessionRecord& rec, grpc::StatusCode code, std::string reason)
    {
        rec.finishing = true;
        rec.forceImmediateClose = true;
        rec.closeReason = reason;
        rec.pendingFinishStatus = grpc::Status(code, std::move(reason));
    }

    //! Release one caller ref (and optional opStartInFlight) and delete reactor iff it was the final ref.
    //! Returns true iff reactor was deleted.
    static bool releaseRef(std::shared_ptr<SessionRecord> const& rec, SessionBidiReactor* reactor, bool decrementOp,
        bool* needDriveOut = nullptr)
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
                && (!rec->writeInFlight || (rec->forceImmediateClose && !rec->cancelRequested)));
            if (rec->liveRefs > 0U && --rec->liveRefs == 0U)
            {
                shouldDelete = true;
            }
        }
        if (needDriveOut != nullptr)
        {
            *needDriveOut = needDrive && !shouldDelete;
        }
        if (shouldDelete)
        {
            delete reactor;
            return true;
        }
        return false;
    }

    static void driveWriteOrFinish(std::shared_ptr<SessionRecord> const& rec, DirectGrpcServer& server)
    {
        while (true)
        {
            SessionBidiReactor* reactorToCall = nullptr;
            grpc::GenericCallbackServerContext* ctxToCancel = nullptr;
            bool doWrite = false;
            bool doFinish = false;
            grpc::Status finishStatus = grpc::Status::OK;
            std::string payloadToWrite;
            uint64_t doneDecrement = 0U;

            {
                std::lock_guard<std::mutex> lock(rec->mu);
                if (rec->finishSent || rec->done || rec->reactor == nullptr)
                {
                    return;
                }
                auto scheduleWrite = [&](std::string wire)
                {
                    payloadToWrite = std::move(wire);
                    rec->writeInFlight = true;
                    ++rec->opStartInFlight;
                    ++rec->liveRefs;
                    doWrite = true;
                    reactorToCall = rec->reactor;
                };
                auto scheduleCoalescedWrite = [&](CoalescedMessage& msg)
                {
                    for (uint64_t const h : msg.doneHandles)
                    {
                        rec->cancelledHandles.erase(h);
                        if (rec->activeHandles.erase(h) > 0U)
                        {
                            ++doneDecrement;
                        }
                    }
                    scheduleWrite(std::move(msg.wireBytes));
                };
                auto scheduleFinishIfIdle = [&]()
                {
                    if (rec->opStartInFlight == 0U)
                    {
                        rec->finishSent = true;
                        ++rec->liveRefs;
                        doFinish = true;
                        finishStatus = rec->pendingFinishStatus;
                        reactorToCall = rec->reactor;
                    }
                };
                // Only drain graceful outbox rows BEFORE ENGINE_DEAD is popped from priorityMessages
                // (session.proto:192).
                bool const hasGracefulOutbox = rec->finishing && !rec->forceImmediateClose && rec->accepted
                    && !rec->priorityMessages.empty() && rec->outbox != nullptr
                    && (rec->outbox->stats().pendingCount > 0U || rec->coalescer.stats(*rec->outbox).bufferedRows > 0U);
                bool const readyToClose = rec->finishing
                    && (rec->forceImmediateClose || (!hasGracefulOutbox && rec->priorityMessages.empty()));
                if (readyToClose)
                {
                    if (rec->writeInFlight)
                    {
                        // Only TryCancel() on forced close (slow consumer / stall / shutdown), never on
                        // graceful closeAfterNotice where ENGINE_DEAD is actively writing.
                        if (rec->forceImmediateClose && !rec->cancelRequested && rec->ctx != nullptr
                            && rec->opStartInFlight == 0U)
                        {
                            rec->cancelRequested = true;
                            ++rec->opStartInFlight;
                            ++rec->liveRefs;
                            ctxToCancel = rec->ctx;
                            reactorToCall = rec->reactor;
                        }
                        else
                        {
                            return;
                        }
                    }
                    else
                    {
                        scheduleFinishIfIdle();
                    }
                }
                else if (rec->writeInFlight)
                {
                    return;
                }
                else if (hasGracefulOutbox)
                {
                    CoalescedMessage msg = rec->coalescer.buildNextMessage(*rec->outbox);
                    if (msg.status == CoalesceStatus::kMessageReady)
                    {
                        scheduleCoalescedWrite(msg);
                    }
                    else
                    {
                        std::string wire = std::move(rec->priorityMessages.front());
                        rec->priorityMessages.pop_front();
                        scheduleWrite(std::move(wire));
                    }
                }
                else if (!rec->priorityMessages.empty())
                {
                    std::string wire = std::move(rec->priorityMessages.front());
                    rec->priorityMessages.pop_front();
                    scheduleWrite(std::move(wire));
                }
                else if (rec->accepted && !rec->finishing && rec->outbox != nullptr)
                {
                    CoalescedMessage msg = rec->coalescer.buildNextMessage(*rec->outbox);
                    if (msg.status == CoalesceStatus::kSlowConsumerHard
                        || msg.status == CoalesceStatus::kSlowConsumerStall)
                    {
                        markForceCloseLocked(*rec, grpc::StatusCode::UNAVAILABLE, msg.errorDetails);
                        scheduleFinishIfIdle();
                    }
                    else if (msg.status == CoalesceStatus::kMessageReady)
                    {
                        scheduleCoalescedWrite(msg);
                    }
                }
            }

            if (doneDecrement > 0U)
            {
                server.mTotalInflight.fetch_sub(doneDecrement, std::memory_order_acq_rel);
            }
            if (ctxToCancel != nullptr && reactorToCall != nullptr)
            {
                ctxToCancel->TryCancel();
                bool needDrive = false;
                if (releaseRef(rec, reactorToCall, /*decrementOp=*/true, &needDrive) || !needDrive)
                {
                    return;
                }
                continue;
            }
            if (doWrite && reactorToCall != nullptr)
            {
                reactorToCall->mWriteBuf = stringToByteBuffer(payloadToWrite);
                reactorToCall->StartWrite(&reactorToCall->mWriteBuf);
                bool needDrive = false;
                if (releaseRef(rec, reactorToCall, /*decrementOp=*/true, &needDrive) || !needDrive)
                {
                    return;
                }
                continue;
            }
            if (doFinish && reactorToCall != nullptr)
            {
                reactorToCall->Finish(finishStatus);
                (void) releaseRef(rec, reactorToCall, /*decrementOp=*/false);
            }
            return;
        }
    }

    void OnReadDone(bool ok) override
    {
        if (mRecord == nullptr)
        {
            return;
        }
        if (!ok)
        {
            {
                std::lock_guard<std::mutex> lock(mRecord->mu);
                if (!mRecord->finishing)
                {
                    markForceCloseLocked(*mRecord, grpc::StatusCode::OK, "client stream closed");
                }
            }
            driveWriteOrFinish(mRecord, mServer);
            return;
        }

        std::string const rawBytes = byteBufferToString(mReadBuf);
        handleClientMessage(rawBytes);

        bool startNextRead = false;
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (!mRecord->finishing && !mRecord->finishSent && !mRecord->done && !mRecord->forceImmediateClose)
            {
                ++mRecord->opStartInFlight;
                ++mRecord->liveRefs;
                startNextRead = true;
            }
        }
        if (startNextRead)
        {
            // Issue StartRead BEFORE driveWriteOrFinish while opStartInFlight > 0 blocks Finish(),
            // guaranteeing StartRead can never execute after Finish() or after OnDone() deletes this.
            StartRead(&mReadBuf);
            if (releaseRef(mRecord, this, /*decrementOp=*/true))
            {
                return;
            }
        }
        driveWriteOrFinish(mRecord, mServer);
    }

    void OnWriteDone(bool ok) override
    {
        if (mRecord == nullptr)
        {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            mRecord->writeInFlight = false;
            if (!ok && !mRecord->finishing)
            {
                markForceCloseLocked(*mRecord, grpc::StatusCode::CANCELLED, "stream write failed");
            }
        }
        driveWriteOrFinish(mRecord, mServer);
    }

    void OnCancel() override
    {
        if (mRecord == nullptr)
        {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (!mRecord->finishing)
            {
                markForceCloseLocked(*mRecord, grpc::StatusCode::CANCELLED, "stream cancelled by peer");
            }
        }
        driveWriteOrFinish(mRecord, mServer);
    }

    void OnDone() override
    {
        if (mRecord == nullptr)
        {
            delete this;
            return;
        }
        auto rec = std::move(mRecord);
        DirectGrpcServer& server = mServer;
        uint64_t const sid = rec->sessionId;
        std::string reason;
        size_t leftoverInflight = 0U;
        bool emitClose = false;
        std::shared_ptr<SessionOutbox> outboxToClose;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            rec->reactor = nullptr;
            rec->ctx = nullptr;
            rec->done = true;
            reason = rec->closeReason.empty() ? "stream finished" : rec->closeReason;
            leftoverInflight = rec->activeHandles.size();
            rec->activeHandles.clear();
            rec->cancelledHandles.clear();
            emitClose = rec->openedEventEmitted;
            outboxToClose = rec->outbox;
        }
        if (leftoverInflight > 0U)
        {
            server.mTotalInflight.fetch_sub(leftoverInflight, std::memory_order_acq_rel);
        }
        if (outboxToClose != nullptr)
        {
            outboxToClose->close();
        }
        server.unregisterSession(sid, emitClose ? reason : std::string{});
        // Release gRPC's ownership ref LAST so another thread's releaseRef() cannot delete `this` prematurely.
        (void) releaseRef(rec, this, /*decrementOp=*/false);
    }

private:
    void failProtocol(grpc::StatusCode code, std::string const& message)
    {
        std::lock_guard<std::mutex> lock(mRecord->mu);
        markForceCloseLocked(*mRecord, code, message);
    }

    void handleClientMessage(std::string const& rawBytes)
    {
        pbv1::ClientMessage msg;
        if (!msg.ParseFromString(rawBytes))
        {
            failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "Malformed ClientMessage protobuf");
            return;
        }
        bool isAccepted = false;
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            isAccepted = mRecord->accepted;
        }
        if (!isAccepted)
        {
            if (msg.payload_case() != pbv1::ClientMessage::kOpen)
            {
                failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "First ClientMessage must be SessionOpen");
                return;
            }
            handleSessionOpen(msg.open());
            return;
        }

        switch (msg.payload_case())
        {
        case pbv1::ClientMessage::kOpen:
            failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "Duplicate SessionOpen on established stream");
            return;
        case pbv1::ClientMessage::kSubmitBatch: handleSubmitBatch(msg.submit_batch(), rawBytes.size()); return;
        case pbv1::ClientMessage::kCancelBatch: handleCancelBatch(msg.cancel_batch()); return;
        case pbv1::ClientMessage::kProgress:
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            (void) mRecord->coalescer.onProgress(msg.progress().consumed_frame_seq(), *mRecord->outbox);
            return;
        }
        default: failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "Empty ClientMessage payload"); return;
        }
    }

    void handleSessionOpen(pbv1::SessionOpen const& open)
    {
        NegotiatedVersion const neg = negotiateProtocolVersion(open.version());
        if (!neg.ok)
        {
            failProtocol(grpc::StatusCode::FAILED_PRECONDITION, neg.errorMessage);
            return;
        }
        auto const hs = mServer.healthState();
        if (mServer.mDraining.load(std::memory_order_acquire)
            || (hs != ServerHealthState::kServing && hs != ServerHealthState::kDegraded))
        {
            failProtocol(grpc::StatusCode::UNAVAILABLE, "Server is draining or not serving");
            return;
        }
        pbv1::Capabilities filteredCaps;
        {
            std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
            filteredCaps = mServer.mValidator.filterCapabilitiesForMinor(neg.effectiveMinor);
        }
        pbv1::ServerMessage reply;
        auto* acc = reply.mutable_accepted();
        acc->mutable_version()->set_major(neg.major);
        acc->mutable_version()->set_minor(neg.effectiveMinor);
        acc->set_session_id(mRecord->sessionId);
        *acc->mutable_capabilities() = std::move(filteredCaps);
        *acc->mutable_limits() = mServer.buildSessionLimits();
        acc->set_host_clock_ns(steadyClockNs());
        std::string replyBytes;
        reply.SerializeToString(&replyBytes);

        // Defer SessionOutbox buffer allocation until SessionOpen succeeds to prevent unauthenticated memory DoS.
        auto outbox = std::make_shared<SessionOutbox>(mServer.mConfig.egressRingCapacity,
            mServer.mConfig.sessionSoftUnconsumedBytes, mServer.mConfig.sessionHardUnconsumedBytes);
        std::string label = truncateUtf8(open.frontend_label(), kMaxFrontendLabelBytes);
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (mRecord->finishing || mRecord->finishSent || mRecord->done)
            {
                return;
            }
            auto const curHs = mServer.healthState();
            if (mServer.mDraining.load(std::memory_order_acquire)
                || (curHs != ServerHealthState::kServing && curHs != ServerHealthState::kDegraded))
            {
                markForceCloseLocked(*mRecord, grpc::StatusCode::UNAVAILABLE, "Server is draining or not serving");
                return;
            }
            mRecord->outbox = std::move(outbox);
            mRecord->effectiveMinor = neg.effectiveMinor;
            mRecord->accepted = true;
            mRecord->openedEventEmitted = true;
            mRecord->priorityMessages.push_back(std::move(replyBytes));
        }
        mServer.pushSessionEvent(SessionEvent{.kind = SessionEventKind::kOpened,
            .sessionId = mRecord->sessionId,
            .frontendLabel = std::move(label),
            .closeReason = {}});
    }

    void handleSubmitBatch(pbv1::SubmitBatch const& batch, size_t wireBytes)
    {
        if (mServer.mConfig.maxSubmitBytes > 0U && wireBytes > mServer.mConfig.maxSubmitBytes)
        {
            failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "SubmitBatch exceeds SessionLimits.max_submit_bytes");
            return;
        }
        if (mServer.mConfig.maxSubmitBatch > 0U
            && static_cast<uint32_t>(batch.requests().size()) > mServer.mConfig.maxSubmitBatch)
        {
            failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "SubmitBatch exceeds SessionLimits.max_submit_batch");
            return;
        }

        ProtocolValidator validatorCopy;
        {
            std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
            validatorCopy = mServer.mValidator;
        }

        bool pushedAny = false;
        std::shared_ptr<SessionOutbox> hardCloseOutbox;
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (mRecord->outbox == nullptr || mRecord->finishing || mRecord->done)
            {
                return;
            }
            if (batch.consumed_frame_seq() > 0U)
            {
                (void) mRecord->coalescer.onProgress(batch.consumed_frame_seq(), *mRecord->outbox);
            }
            BackpressureLevel const bp = mRecord->coalescer.backpressureLevel(*mRecord->outbox);
            if (bp == BackpressureLevel::kHardSlowConsumer)
            {
                hardCloseOutbox = mRecord->outbox;
                markForceCloseLocked(*mRecord, grpc::StatusCode::UNAVAILABLE,
                    "slow consumer backpressure: unconsumed bytes reached hard limit");
            }
            else
            {
                BatchAdmissionContext const ctx{.effectiveMinor = mRecord->effectiveMinor,
                    .draining = mServer.mDraining.load(std::memory_order_acquire),
                    .engineDead = (mServer.healthState() == ServerHealthState::kDead),
                    .softOverloaded = (bp != BackpressureLevel::kNormal),
                    .currentInflight = mRecord->activeHandles.size(),
                    .maxInflightRequests = mServer.mConfig.maxInflightRequests,
                    .maxRequestBytes = mServer.mConfig.maxRequestBytes,
                    .activeHandles = &mRecord->activeHandles,
                    .doneHandles = &mRecord->coalescer.doneHandles()};

                BatchValidationResult valRes = validatorCopy.validateSubmitBatch(batch, ctx);
                uint64_t newlyAccepted = 0U;
                for (uint32_t const idx : valRes.acceptedIndices)
                {
                    pbv1::Request const& req = batch.requests(static_cast<int>(idx));
                    uint64_t const handle = req.handle();
                    auto promptVec = std::make_shared<std::vector<int32_t> const>(
                        req.prompt_tokens().begin(), req.prompt_tokens().end());
                    std::string payload;
                    req.SerializeToString(&payload);
                    uint64_t const maxTokens
                        = (req.has_stop() && req.stop().has_max_tokens()) ? req.stop().max_tokens() : 0U;
                    IngressItem item{.kind = IngressKind::kSubmit,
                        .sessionId = mRecord->sessionId,
                        .handle = handle,
                        .aux = maxTokens,
                        .promptTokens = std::move(promptVec),
                        .payload = std::move(payload)};
                    PushStatus const st = mServer.mRingBridge->tryPushIngress(std::move(item));
                    if (st != PushStatus::kOk)
                    {
                        pbv1::ErrorCode const errCode
                            = (st == PushStatus::kClosed) ? pbv1::ERROR_CODE_DRAINING : pbv1::ERROR_CODE_OVERLOADED;
                        valRes.rejections.push_back(ValidationError{.index = idx,
                            .handle = handle,
                            .code = errCode,
                            .retryScope = pbv1::RETRY_SCOPE_SAME_REQUEST,
                            .field = "",
                            .message = (st == PushStatus::kClosed) ? "Ingress ring closed" : "Ingress ring full"});
                        continue;
                    }
                    mRecord->activeHandles.insert(handle);
                    ++newlyAccepted;
                    pushedAny = true;
                }
                if (newlyAccepted > 0U)
                {
                    // Update mTotalInflight under mRecord->mu so concurrent egress cannot fetch_sub before fetch_add.
                    mServer.mTotalInflight.fetch_add(newlyAccepted, std::memory_order_acq_rel);
                }
                std::sort(valRes.rejections.begin(), valRes.rejections.end(),
                    [](ValidationError const& a, ValidationError const& b) { return a.index < b.index; });
                pbv1::SubmitAck ack;
                ProtocolValidator::populateSubmitAck(++mRecord->nextBatchSeq, valRes, mRecord->effectiveMinor, ack);
                mRecord->coalescer.enqueueAck(ack);
            }
        }
        if (hardCloseOutbox != nullptr)
        {
            hardCloseOutbox->close();
            return;
        }
        if (pushedAny)
        {
            mServer.signalIngressEvent();
        }
    }

    void handleCancelBatch(pbv1::CancelBatch const& cb)
    {
        uint32_t const maxCancels = std::max<uint32_t>(
            mServer.mConfig.maxSubmitBatch, std::max<uint32_t>(mServer.mConfig.maxInflightRequests, 256U));
        if (!cb.all() && static_cast<uint32_t>(cb.cancels().size()) > maxCancels)
        {
            failProtocol(grpc::StatusCode::INVALID_ARGUMENT, "CancelBatch exceeds allowed cancel count");
            return;
        }
        std::vector<IngressItem> validCancels;
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (mRecord->outbox != nullptr && cb.consumed_frame_seq() > 0U)
            {
                (void) mRecord->coalescer.onProgress(cb.consumed_frame_seq(), *mRecord->outbox);
            }
            std::string const watermark = std::to_string(mServer.mRingBridge->ingressEnqueuePos());
            auto enqueueOne = [&](uint64_t h, uint32_t reason)
            {
                if (mRecord->cancelledHandles.insert(h).second)
                {
                    validCancels.push_back(IngressItem{.kind = IngressKind::kCancel,
                        .sessionId = mRecord->sessionId,
                        .handle = h,
                        .aux = reason,
                        .payload = watermark});
                }
            };
            if (cb.all())
            {
                validCancels.reserve(mRecord->activeHandles.size());
                uint32_t const reason = static_cast<uint32_t>(cb.all_reason());
                for (uint64_t const h : mRecord->activeHandles)
                {
                    enqueueOne(h, reason);
                }
            }
            else
            {
                validCancels.reserve(static_cast<size_t>(cb.cancels().size()));
                for (auto const& c : cb.cancels())
                {
                    if (mRecord->activeHandles.find(c.handle()) != mRecord->activeHandles.end())
                    {
                        enqueueOne(c.handle(), static_cast<uint32_t>(c.reason()));
                    }
                }
            }
        }
        if (!validCancels.empty())
        {
            mServer.pushCancelEvents(std::move(validCancels));
        }
    }

    DirectGrpcServer& mServer;
    std::shared_ptr<SessionRecord> mRecord;
    grpc::ByteBuffer mReadBuf;
    grpc::ByteBuffer mWriteBuf;
};

class DirectGrpcServer::GenericServiceImpl final : public grpc::CallbackGenericService
{
public:
    explicit GenericServiceImpl(DirectGrpcServer& server)
        : mServer(server)
    {
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* ctx) override
    {
        std::string const method = ctx->method();
        if (method == kSessionStreamMethod)
        {
            auto const hs = mServer.healthState();
            if (mServer.mDraining.load(std::memory_order_acquire)
                || (hs != ServerHealthState::kServing && hs != ServerHealthState::kDegraded))
            {
                return new SessionBidiReactor(mServer, nullptr, nullptr);
            }
            uint64_t const sid = mServer.mNextSessionId.fetch_add(1U, std::memory_order_acq_rel);
            CoalescerConfig const coalCfg{.maxRowsPerFrame = mServer.mConfig.maxRowsPerFrame,
                .maxFrameBytes = mServer.mConfig.maxFrameBytes,
                .mergeUnconsumedBytes = mServer.mConfig.mergeUnconsumedBytes,
                .softUnconsumedBytes = mServer.mConfig.sessionSoftUnconsumedBytes,
                .hardUnconsumedBytes = mServer.mConfig.sessionHardUnconsumedBytes,
                .stallTimeoutMs = mServer.mConfig.sessionStallTimeoutMs};
            auto rec = std::make_shared<SessionRecord>(sid, coalCfg);
            return new SessionBidiReactor(mServer, std::move(rec), ctx);
        }
        return new UnaryControlReactor(mServer, method);
    }

private:
    DirectGrpcServer& mServer;
};

DirectGrpcServer::DirectGrpcServer(DirectServerConfig config)
    : mConfig(std::move(config))
    , mRingBridge(std::make_shared<RingBridge>(mConfig.ingressRingCapacity))
    , mGenericService(std::make_unique<GenericServiceImpl>(*this))
{
    if (!mConfig.allowNonLoopbackTcp && !isLoopbackOrUdsEndpoint(mConfig.bindAddress))
    {
        throw std::invalid_argument(
            "Plaintext grpc++_unsecure endpoint '" + mConfig.bindAddress
            + "' is restricted to UDS or loopback TCP by default; set allow_non_loopback_tcp=True only on a "
              "trusted isolated network");
    }
#if defined(__linux__)
    mIngressEventFd = ::eventfd(0U, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
}

DirectGrpcServer::~DirectGrpcServer()
{
    stop(500U);
#if defined(__linux__)
    if (mIngressEventFd >= 0)
    {
        ::close(mIngressEventFd);
        mIngressEventFd = -1;
    }
#endif
}

void DirectGrpcServer::start()
{
    std::lock_guard<std::mutex> lock(mLifecycleMu);
    if (mRunning)
    {
        return;
    }
    if (mStopping || mStopped)
    {
        throw std::runtime_error("DirectGrpcServer cannot be restarted after stop()");
    }

    std::string const udsPath = extractFilesystemUdsPath(mConfig.bindAddress);
#if defined(__linux__)
    if (!udsPath.empty())
    {
        struct stat st
        {
        };

        if (::lstat(udsPath.c_str(), &st) == 0)
        {
            if (S_ISLNK(st.st_mode) || !S_ISSOCK(st.st_mode))
            {
                throw std::runtime_error("Refusing to overwrite non-socket or symlink at UDS path '" + udsPath + "'");
            }
            if (::unlink(udsPath.c_str()) != 0)
            {
                throw std::runtime_error("Failed to remove stale UDS socket '" + udsPath + "'");
            }
        }
    }
#endif

    grpc::EnableDefaultHealthCheckService(true);
    grpc::ServerBuilder builder;
    builder.SetMaxReceiveMessageSize(static_cast<int>(
        std::min<uint64_t>(mConfig.maxReceiveMessageBytes, static_cast<uint64_t>(std::numeric_limits<int>::max()))));
    builder.SetMaxSendMessageSize(static_cast<int>(
        std::min<uint64_t>(mConfig.maxSendMessageBytes, static_cast<uint64_t>(std::numeric_limits<int>::max()))));
    // Match frontend HTTP/2 keepalive probes (e.g. GenerationExecutorGrpcProxy 30s pings) while bounding
    // adversarial PING floods with finite ping strikes and concurrent stream caps.
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 5000);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PING_STRIKES, 16);
    if (mConfig.maxSessions > 0U)
    {
        int const maxStreams = static_cast<int>(std::min<uint64_t>(
            static_cast<uint64_t>(mConfig.maxSessions) + 64U, static_cast<uint64_t>(std::numeric_limits<int>::max())));
        builder.AddChannelArgument(GRPC_ARG_MAX_CONCURRENT_STREAMS, maxStreams);
    }
    int selectedPort = 0;
    builder.AddListeningPort(mConfig.bindAddress, grpc::InsecureServerCredentials(), &selectedPort);
    builder.RegisterCallbackGenericService(mGenericService.get());
    mServer = builder.BuildAndStart();
    if (!mServer)
    {
        throw std::runtime_error("Failed to bind and start DirectGrpcServer on '" + mConfig.bindAddress + "'");
    }

    mBoundPort = selectedPort;
    mBoundUdsPath = udsPath;
    mBoundAddress = mConfig.bindAddress;
    if (!udsPath.empty())
    {
#if defined(__linux__)
        struct stat st
        {
        };

        bool const isSock = (::lstat(udsPath.c_str(), &st) == 0 && !S_ISLNK(st.st_mode) && S_ISSOCK(st.st_mode)
            && st.st_uid == ::geteuid());
        if (!isSock || ::chmod(udsPath.c_str(), S_IRUSR | S_IWUSR) != 0)
        {
            auto srv = std::move(mServer);
            mBoundUdsPath.clear();
            srv->Shutdown(std::chrono::system_clock::now() + std::chrono::milliseconds(200));
            srv->Wait();
            if (isSock)
            {
                (void) ::unlink(udsPath.c_str());
            }
            throw std::runtime_error("Failed to verify and restrict permissions (0600) on UDS '" + udsPath + "'");
        }
#endif
    }
    else if (!mConfig.bindAddress.starts_with("unix-abstract:") && selectedPort > 0)
    {
        size_t const colon = mConfig.bindAddress.rfind(':');
        if (colon != std::string::npos)
        {
            mBoundAddress = mConfig.bindAddress.substr(0U, colon + 1U) + std::to_string(selectedPort);
        }
    }

    mStartedAtUnixMs.store(unixClockMs(), std::memory_order_release);
    mRunning = true;
    applyBuiltInHealthState(healthState());

    {
        std::lock_guard<std::mutex> wLock(mWatchdogMu);
        mWatchdogStop = false;
    }
    mWatchdogThread = std::thread(&DirectGrpcServer::watchdogLoop, this);
}

void DirectGrpcServer::stop(uint32_t graceMs)
{
    std::unique_ptr<grpc::Server> serverToShutdown;
    std::string udsToUnlink;
    {
        std::unique_lock<std::mutex> lock(mLifecycleMu);
        if (mStopped)
        {
            return;
        }
        if (mStopping)
        {
            mStopCv.wait(lock, [this]() { return mStopped; });
            return;
        }
        mStopping = true;
        mRunning = false;
        serverToShutdown = std::move(mServer);
        udsToUnlink = std::move(mBoundUdsPath);
    }

    struct StopDoneGuard
    {
        DirectGrpcServer& self;

        ~StopDoneGuard()
        {
            {
                std::lock_guard<std::mutex> lock(self.mLifecycleMu);
                self.mStopped = true;
            }
            self.mStopCv.notify_all();
        }
    } stopDoneGuard{*this};

    mDraining.store(true, std::memory_order_release);
    mHealthState.store(static_cast<int32_t>(ServerHealthState::kNotServing), std::memory_order_release);
    mRingBridge->close();

    {
        std::lock_guard<std::mutex> wLock(mWatchdogMu);
        mWatchdogStop = true;
    }
    mWatchdogCv.notify_all();
    if (mWatchdogThread.joinable())
    {
        mWatchdogThread.join();
    }

    for (auto const& rec : snapshotSessions())
    {
        std::shared_ptr<SessionOutbox> ob;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            ob = rec->outbox;
            SessionBidiReactor::markForceCloseLocked(*rec, grpc::StatusCode::UNAVAILABLE, "server shutting down");
        }
        if (ob != nullptr)
        {
            ob->close();
        }
        SessionBidiReactor::driveWriteOrFinish(rec, *this);
    }

    if (serverToShutdown)
    {
        auto const deadline = std::chrono::system_clock::now() + std::chrono::milliseconds(graceMs);
        serverToShutdown->Shutdown(deadline);
        serverToShutdown->Wait();
    }

#if defined(__linux__)
    if (!udsToUnlink.empty())
    {
        (void) ::unlink(udsToUnlink.c_str());
    }
#endif
    signalIngressEvent();
}

bool DirectGrpcServer::isRunning() const noexcept
{
    std::lock_guard<std::mutex> lock(mLifecycleMu);
    return mRunning;
}

std::string DirectGrpcServer::boundAddress() const
{
    std::lock_guard<std::mutex> lock(mLifecycleMu);
    return mBoundAddress;
}

int DirectGrpcServer::boundPort() const noexcept
{
    std::lock_guard<std::mutex> lock(mLifecycleMu);
    return mBoundPort;
}

ServerHealthState DirectGrpcServer::healthState() const noexcept
{
    return static_cast<ServerHealthState>(mHealthState.load(std::memory_order_acquire));
}

void DirectGrpcServer::applyBuiltInHealthState(ServerHealthState state)
{
    if (!mServer)
    {
        return;
    }
    auto* health = mServer->GetHealthCheckService();
    if (health == nullptr)
    {
        return;
    }
    bool const serving = (state == ServerHealthState::kServing) && !mDraining.load(std::memory_order_acquire);
    bool const alive = (state != ServerHealthState::kDead);
    health->SetServingStatus("", serving);
    health->SetServingStatus("readiness", serving);
    health->SetServingStatus("inference", serving);
    health->SetServingStatus("liveness", alive);
    health->SetServingStatus("trtllm.engine.v1.SessionService", serving);
    health->SetServingStatus("trtllm.engine.v1.ControlService", alive);
}

void DirectGrpcServer::setHealthState(ServerHealthState state, std::string detail)
{
    if (state == ServerHealthState::kServing)
    {
        mDraining.store(false, std::memory_order_release);
    }
    mHealthState.store(static_cast<int32_t>(state), std::memory_order_release);
    if (!detail.empty())
    {
        std::lock_guard<std::mutex> lock(mSnapshotMu);
        mHealthDetail = std::move(detail);
    }
    std::lock_guard<std::mutex> lLock(mLifecycleMu);
    applyBuiltInHealthState(state);
}

void DirectGrpcServer::enterDraining(std::string message)
{
    mDraining.store(true, std::memory_order_release);
    setHealthState(ServerHealthState::kNotServing, message.empty() ? "draining" : message);
    broadcastNotice(pbv1::SESSION_NOTICE_KIND_DRAINING, message, false);
}

void DirectGrpcServer::enterDead(std::string message)
{
    mDraining.store(true, std::memory_order_release);
    auto const prev = static_cast<ServerHealthState>(
        mHealthState.exchange(static_cast<int32_t>(ServerHealthState::kDead), std::memory_order_acq_rel));
    if (prev == ServerHealthState::kDead)
    {
        return;
    }
    setHealthState(ServerHealthState::kDead, message.empty() ? "engine dead" : message);
    broadcastNotice(pbv1::SESSION_NOTICE_KIND_ENGINE_DEAD, message, true);
}

void DirectGrpcServer::broadcastNotice(pbv1::SessionNoticeKind kind, std::string const& message, bool closeAfterNotice)
{
    std::string const wire = serializeNoticeServerMessage(kind, message);
    for (auto const& rec : snapshotSessions())
    {
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            if (!rec->accepted || rec->done || rec->finishSent || rec->finishing)
            {
                continue;
            }
            rec->priorityMessages.push_back(wire);
            if (closeAfterNotice)
            {
                rec->finishing = true;
                rec->forceImmediateClose = false;
                rec->closeReason = message.empty() ? "engine dead" : message;
                rec->pendingFinishStatus = grpc::Status(grpc::StatusCode::UNAVAILABLE, rec->closeReason);
            }
        }
        SessionBidiReactor::driveWriteOrFinish(rec, *this);
    }
}

void DirectGrpcServer::updateCapabilities(pbv1::Capabilities capabilities)
{
    {
        std::lock_guard<std::mutex> lock(mSnapshotMu);
        mValidator.setCapabilities(std::move(capabilities));
    }
}

void DirectGrpcServer::updateCapabilitiesBytes(std::string_view serializedCapabilities)
{
    pbv1::Capabilities caps;
    if (!caps.ParseFromArray(serializedCapabilities.data(), static_cast<int>(serializedCapabilities.size())))
    {
        throw std::invalid_argument("Malformed trtllm.engine.v1.Capabilities protobuf bytes");
    }
    updateCapabilities(std::move(caps));
}

void DirectGrpcServer::updateLoadSnapshot(LoadSnapshot const& snapshot)
{
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mLoadSnapshot = snapshot;
}

void DirectGrpcServer::updateKvCapacityBytes(std::string_view serializedKvCapacity)
{
    pbv1::KvCapacityResponse cap;
    if (!cap.ParseFromArray(serializedKvCapacity.data(), static_cast<int>(serializedKvCapacity.size())))
    {
        throw std::invalid_argument("Malformed trtllm.engine.v1.KvCapacityResponse protobuf bytes");
    }
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mKvCapacity = std::move(cap);
}

std::shared_ptr<RingBridge> DirectGrpcServer::ringBridge() const noexcept
{
    return mRingBridge;
}

void DirectGrpcServer::pushSessionEvent(SessionEvent event)
{
    {
        std::lock_guard<std::mutex> lock(mEventsMu);
        mSessionEvents.push_back(std::move(event));
    }
    signalIngressEvent();
}

std::vector<SessionEvent> DirectGrpcServer::pollSessionEvents()
{
    std::vector<SessionEvent> out;
    std::lock_guard<std::mutex> lock(mEventsMu);
    out.reserve(mSessionEvents.size());
    while (!mSessionEvents.empty())
    {
        out.push_back(std::move(mSessionEvents.front()));
        mSessionEvents.pop_front();
    }
    return out;
}

void DirectGrpcServer::pushCancelEvents(std::vector<IngressItem> events)
{
    {
        std::lock_guard<std::mutex> lock(mCancelsMu);
        for (auto& ev : events)
        {
            mCancelEvents.push_back(std::move(ev));
        }
    }
    signalIngressEvent();
}

std::vector<IngressItem> DirectGrpcServer::pollCancelEvents()
{
    std::vector<IngressItem> out;
    std::lock_guard<std::mutex> lock(mCancelsMu);
    out.reserve(mCancelEvents.size());
    while (!mCancelEvents.empty())
    {
        out.push_back(std::move(mCancelEvents.front()));
        mCancelEvents.pop_front();
    }
    return out;
}

std::vector<std::shared_ptr<DirectGrpcServer::SessionRecord>> DirectGrpcServer::snapshotSessions() const
{
    std::vector<std::shared_ptr<SessionRecord>> snapshot;
    std::lock_guard<std::mutex> lock(mSessionsMu);
    snapshot.reserve(mSessions.size());
    for (auto const& [sid, rec] : mSessions)
    {
        snapshot.push_back(rec);
    }
    return snapshot;
}

std::shared_ptr<DirectGrpcServer::SessionRecord> DirectGrpcServer::findSession(uint64_t sessionId) const
{
    std::lock_guard<std::mutex> lock(mSessionsMu);
    auto const it = mSessions.find(sessionId);
    return (it != mSessions.end()) ? it->second : nullptr;
}

std::shared_ptr<SessionOutbox> DirectGrpcServer::getSessionOutbox(uint64_t sessionId) const
{
    auto const rec = findSession(sessionId);
    if (rec == nullptr)
    {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(rec->mu);
    return rec->outbox;
}

void DirectGrpcServer::notifySessionEgress(uint64_t sessionId)
{
    if (auto const rec = findSession(sessionId))
    {
        SessionBidiReactor::driveWriteOrFinish(rec, *this);
    }
}

void DirectGrpcServer::closeSessionSlowConsumer(uint64_t sessionId, std::string reason)
{
    auto const rec = findSession(sessionId);
    if (rec == nullptr)
    {
        return;
    }
    std::string const detail = (reason.find("slow") != std::string::npos || reason.find("consumer") != std::string::npos
                                   || reason.find("stall") != std::string::npos)
        ? std::move(reason)
        : ("slow consumer backpressure: " + reason);
    std::shared_ptr<SessionOutbox> ob;
    {
        std::lock_guard<std::mutex> lock(rec->mu);
        ob = rec->outbox;
        SessionBidiReactor::markForceCloseLocked(*rec, grpc::StatusCode::UNAVAILABLE, detail);
    }
    if (ob != nullptr)
    {
        ob->close();
    }
    SessionBidiReactor::driveWriteOrFinish(rec, *this);
}

int DirectGrpcServer::ingressEventFd() const noexcept
{
    return mIngressEventFd;
}

void DirectGrpcServer::signalIngressEvent() noexcept
{
#if defined(__linux__)
    if (mIngressEventFd >= 0)
    {
        uint64_t const one = 1U;
        ssize_t const written = ::write(mIngressEventFd, &one, sizeof(one));
        (void) written;
    }
#endif
}

void DirectGrpcServer::ackIngressEvent() noexcept
{
#if defined(__linux__)
    if (mIngressEventFd >= 0)
    {
        uint64_t value = 0U;
        ssize_t const nread = ::read(mIngressEventFd, &value, sizeof(value));
        (void) nread;
    }
#endif
}

size_t DirectGrpcServer::activeSessionCount() const
{
    std::lock_guard<std::mutex> lock(mSessionsMu);
    return mSessions.size();
}

uint64_t DirectGrpcServer::totalInflightHandles() const noexcept
{
    return mTotalInflight.load(std::memory_order_acquire);
}

bool DirectGrpcServer::tryRegisterSession(std::shared_ptr<SessionRecord> rec)
{
    std::lock_guard<std::mutex> lock(mSessionsMu);
    if (mConfig.maxSessions > 0U && mSessions.size() >= mConfig.maxSessions)
    {
        return false;
    }
    mSessions.emplace(rec->sessionId, std::move(rec));
    return true;
}

void DirectGrpcServer::unregisterSession(uint64_t sessionId, std::string const& closeReason)
{
    {
        std::lock_guard<std::mutex> lock(mSessionsMu);
        mSessions.erase(sessionId);
    }
    if (!closeReason.empty())
    {
        pushSessionEvent(SessionEvent{.kind = SessionEventKind::kClosed,
            .sessionId = sessionId,
            .frontendLabel = {},
            .closeReason = closeReason});
    }
}

void DirectGrpcServer::watchdogLoop()
{
    uint32_t tickMs = 250U;
    if (mConfig.sessionStallTimeoutMs > 0U)
    {
        tickMs = std::min(tickMs, std::clamp<uint32_t>(mConfig.sessionStallTimeoutMs / 4U, 10U, 250U));
    }
    if (mConfig.sessionHandshakeTimeoutMs > 0U)
    {
        tickMs = std::min(tickMs, std::clamp<uint32_t>(mConfig.sessionHandshakeTimeoutMs / 4U, 10U, 250U));
    }
    while (true)
    {
        {
            std::unique_lock<std::mutex> lock(mWatchdogMu);
            if (mWatchdogCv.wait_for(lock, std::chrono::milliseconds(tickMs), [this]() { return mWatchdogStop; }))
            {
                return;
            }
        }
        auto const now = std::chrono::steady_clock::now();
        for (auto const& rec : snapshotSessions())
        {
            bool triggerDrive = false;
            std::shared_ptr<SessionOutbox> outboxToClose;
            {
                std::lock_guard<std::mutex> lock(rec->mu);
                if (!rec->finishing && !rec->done)
                {
                    if (!rec->accepted && mConfig.sessionHandshakeTimeoutMs > 0U)
                    {
                        auto const elapsedMs
                            = std::chrono::duration_cast<std::chrono::milliseconds>(now - rec->createdAt).count();
                        if (elapsedMs >= static_cast<int64_t>(mConfig.sessionHandshakeTimeoutMs))
                        {
                            SessionBidiReactor::markForceCloseLocked(
                                *rec, grpc::StatusCode::DEADLINE_EXCEEDED, "SessionOpen handshake timeout");
                            triggerDrive = true;
                        }
                    }
                    else if (rec->accepted && rec->outbox != nullptr)
                    {
                        bool const hard
                            = (rec->coalescer.backpressureLevel(*rec->outbox) == BackpressureLevel::kHardSlowConsumer);
                        if (hard || rec->coalescer.isStalled(*rec->outbox, now))
                        {
                            outboxToClose = rec->outbox;
                            SessionBidiReactor::markForceCloseLocked(*rec, grpc::StatusCode::UNAVAILABLE,
                                hard ? "slow consumer backpressure: unconsumed bytes reached hard limit"
                                     : "slow consumer stall timeout: consumed_frame_seq did not advance");
                            triggerDrive = true;
                        }
                    }
                }
            }
            if (outboxToClose != nullptr)
            {
                outboxToClose->close();
            }
            if (triggerDrive)
            {
                SessionBidiReactor::driveWriteOrFinish(rec, *this);
            }
        }
    }
}

pbv1::SessionLimits DirectGrpcServer::buildSessionLimits() const
{
    pbv1::SessionLimits lim;
    lim.set_max_rows_per_frame(mConfig.maxRowsPerFrame);
    lim.set_max_frame_bytes(mConfig.maxFrameBytes);
    lim.set_max_inflight_requests(mConfig.maxInflightRequests);
    lim.set_max_submit_batch(mConfig.maxSubmitBatch);
    lim.set_max_submit_bytes(mConfig.maxSubmitBytes);
    lim.set_max_request_bytes(mConfig.maxRequestBytes);
    lim.set_max_inline_tensor_bytes(mConfig.maxInlineTensorBytes);
    lim.set_progress_interval_frames(mConfig.progressIntervalFrames);
    lim.set_merge_unconsumed_frames(mConfig.mergeUnconsumedFrames);
    lim.set_merge_unconsumed_bytes(mConfig.mergeUnconsumedBytes);
    lim.set_session_soft_unconsumed_bytes(mConfig.sessionSoftUnconsumedBytes);
    lim.set_session_hard_unconsumed_bytes(mConfig.sessionHardUnconsumedBytes);
    lim.set_session_stall_timeout_ms(mConfig.sessionStallTimeoutMs);
    lim.set_session_blob_quota_bytes(mConfig.sessionBlobQuotaBytes);
    lim.set_progress_interval_ms(mConfig.progressIntervalMs);
    return lim;
}

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_ENGINE_SERVICE_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_grpc_service
{

namespace nb = ::nanobind;
namespace pbv1 = ::trtllm::engine::v1;
using namespace tensorrt_llm::executor::direct_grpc;

namespace
{

nb::bytes filterCapsPy(ProtocolValidator const& self, uint32_t effectiveMinor)
{
    auto const filtered = self.filterCapabilitiesForMinor(effectiveMinor);
    std::string out;
    filtered.SerializeToString(&out);
    return nb::bytes(out.data(), out.size());
}

std::tuple<std::vector<uint32_t>, nb::bytes> validateSubmitBatchDetailedPy(ProtocolValidator const& self,
    nb::bytes batchBytes, uint64_t batchSeq, uint32_t effectiveMinor, bool draining, bool engineDead,
    bool softOverloaded, size_t currentInflight, uint32_t maxInflightRequests, uint64_t maxRequestBytes,
    std::vector<uint64_t> const& activeHandlesList)
{
    pbv1::SubmitBatch batch;
    if (!batch.ParseFromArray(batchBytes.c_str(), static_cast<int>(batchBytes.size())))
    {
        throw std::invalid_argument("Malformed SubmitBatch protobuf bytes");
    }
    HandleSet active(activeHandlesList.begin(), activeHandlesList.end());
    BatchAdmissionContext const ctx{.effectiveMinor = effectiveMinor,
        .draining = draining,
        .engineDead = engineDead,
        .softOverloaded = softOverloaded,
        .currentInflight = currentInflight,
        .maxInflightRequests = maxInflightRequests,
        .maxRequestBytes = maxRequestBytes,
        .activeHandles = &active};
    BatchValidationResult const res = self.validateSubmitBatch(batch, ctx);
    pbv1::SubmitAck ack;
    ProtocolValidator::populateSubmitAck(batchSeq, res, effectiveMinor, ack);
    std::string out;
    ack.SerializeToString(&out);
    return {res.acceptedIndices, nb::bytes(out.data(), out.size())};
}

} // namespace

void initDirectEngineServiceBindings(nb::module_& m)
{
    m.attr("PROTOCOL_MAJOR") = kDirectProtocolMajor;
    m.attr("PROTOCOL_MINOR") = kDirectProtocolMinor;
    m.def("grpc_cpp_version", []() { return grpc::Version(); });
    m.def(
        "is_loopback_or_uds_endpoint", [](std::string const& endpoint) { return isLoopbackOrUdsEndpoint(endpoint); },
        nb::arg("endpoint"));
    m.def(
        "negotiate_protocol_version",
        [](uint32_t major, uint32_t minor)
        {
            pbv1::ProtocolVersion ver;
            ver.set_major(major);
            ver.set_minor(minor);
            return negotiateProtocolVersion(ver);
        },
        nb::arg("major"), nb::arg("minor"));
    m.def(
        "sanitize_error_code_for_minor",
        [](int32_t code, uint32_t effectiveMinor)
        { return static_cast<int32_t>(sanitizeErrorCodeForMinor(static_cast<pbv1::ErrorCode>(code), effectiveMinor)); },
        nb::arg("code"), nb::arg("effective_minor"));

    nb::class_<NegotiatedVersion>(m, "NegotiatedVersion")
        .def_ro("ok", &NegotiatedVersion::ok)
        .def_ro("major", &NegotiatedVersion::major)
        .def_ro("effective_minor", &NegotiatedVersion::effectiveMinor)
        .def_ro("error_message", &NegotiatedVersion::errorMessage);

    nb::enum_<ServerHealthState>(m, "ServerHealthState")
        .value("UNSPECIFIED", ServerHealthState::kUnspecified)
        .value("STARTING", ServerHealthState::kStarting)
        .value("SERVING", ServerHealthState::kServing)
        .value("DEGRADED", ServerHealthState::kDegraded)
        .value("NOT_SERVING", ServerHealthState::kNotServing)
        .value("DEAD", ServerHealthState::kDead);

    nb::enum_<SessionEventKind>(m, "SessionEventKind")
        .value("OPENED", SessionEventKind::kOpened)
        .value("CLOSED", SessionEventKind::kClosed);

    nb::class_<SessionEvent>(m, "SessionEvent")
        .def_ro("kind", &SessionEvent::kind)
        .def_ro("session_id", &SessionEvent::sessionId)
        .def_ro("frontend_label", &SessionEvent::frontendLabel)
        .def_ro("close_reason", &SessionEvent::closeReason);

    nb::enum_<CoalesceStatus>(m, "CoalesceStatus")
        .value("EMPTY", CoalesceStatus::kEmpty)
        .value("MESSAGE_READY", CoalesceStatus::kMessageReady)
        .value("SLOW_CONSUMER_HARD", CoalesceStatus::kSlowConsumerHard)
        .value("SLOW_CONSUMER_STALL", CoalesceStatus::kSlowConsumerStall);

    nb::class_<CoalescerConfig>(m, "CoalescerConfig")
        .def(nb::init<>())
        .def_rw("max_rows_per_frame", &CoalescerConfig::maxRowsPerFrame)
        .def_rw("max_frame_bytes", &CoalescerConfig::maxFrameBytes)
        .def_rw("merge_unconsumed_bytes", &CoalescerConfig::mergeUnconsumedBytes)
        .def_rw("soft_unconsumed_bytes", &CoalescerConfig::softUnconsumedBytes)
        .def_rw("hard_unconsumed_bytes", &CoalescerConfig::hardUnconsumedBytes)
        .def_rw("stall_timeout_ms", &CoalescerConfig::stallTimeoutMs);

    nb::class_<CoalescedMessage>(m, "CoalescedMessage")
        .def_ro("status", &CoalescedMessage::status)
        .def_ro("is_frame", &CoalescedMessage::isFrame)
        .def_ro("frame_seq", &CoalescedMessage::frameSeq)
        .def_ro("row_count", &CoalescedMessage::rowCount)
        .def_ro("accounted_bytes", &CoalescedMessage::accountedBytes)
        .def_prop_ro("wire_bytes",
            [](CoalescedMessage const& msg) { return nb::bytes(msg.wireBytes.data(), msg.wireBytes.size()); })
        .def_ro("error_details", &CoalescedMessage::errorDetails)
        .def_ro("done_handles", &CoalescedMessage::doneHandles);

    nb::class_<CoalescerStats>(m, "CoalescerStats")
        .def_ro("emitted_frame_seq", &CoalescerStats::emittedFrameSeq)
        .def_ro("consumed_frame_seq", &CoalescerStats::consumedFrameSeq)
        .def_ro("unacked_accounted_bytes", &CoalescerStats::unackedAccountedBytes)
        .def_ro("unacked_wire_bytes", &CoalescerStats::unackedWireBytes)
        .def_ro("buffered_rows", &CoalescerStats::bufferedRows)
        .def_ro("pending_acks", &CoalescerStats::pendingAcks)
        .def_ro("dropped_duplicate_seq_final", &CoalescerStats::droppedDuplicateSeqFinal)
        .def_ro("backpressure", &CoalescerStats::backpressure);

    nb::class_<ProtocolValidator>(m, "ProtocolValidator")
        .def(nb::new_(
                 [](nb::bytes capsBytes)
                 {
                     pbv1::Capabilities caps;
                     if (capsBytes.size() > 0U
                         && !caps.ParseFromArray(capsBytes.c_str(), static_cast<int>(capsBytes.size())))
                     {
                         throw std::invalid_argument("Malformed Capabilities protobuf bytes");
                     }
                     return ProtocolValidator(std::move(caps));
                 }),
            nb::arg("capabilities_bytes") = nb::bytes(""))
        .def("filter_capabilities_bytes", &filterCapsPy, nb::arg("effective_minor"))
        .def("validate_submit_batch_detailed", &validateSubmitBatchDetailedPy, nb::arg("batch_bytes"),
            nb::arg("batch_seq") = 1U, nb::arg("effective_minor") = kDirectProtocolMinor, nb::arg("draining") = false,
            nb::arg("engine_dead") = false, nb::arg("soft_overloaded") = false, nb::arg("current_inflight") = 0U,
            nb::arg("max_inflight_requests") = 0U, nb::arg("max_request_bytes") = 0U,
            nb::arg("used_handles") = std::vector<uint64_t>{});

    nb::class_<FrameCoalescer>(m, "FrameCoalescer")
        .def(nb::init<CoalescerConfig>(), nb::arg("config") = CoalescerConfig{})
        .def(
            "enqueue_ack_bytes",
            [](FrameCoalescer& self, nb::bytes ackBytes)
            { self.enqueueSerializedAck(std::string(ackBytes.c_str(), ackBytes.size())); },
            nb::arg("ack_bytes"))
        .def(
            "on_progress",
            [](FrameCoalescer& self, uint64_t consumedSeq, SessionOutbox& outbox)
            { return self.onProgress(consumedSeq, outbox); },
            nb::arg("consumed_frame_seq"), nb::arg("outbox"))
        .def("backpressure_level", &FrameCoalescer::backpressureLevel, nb::arg("outbox"))
        .def(
            "is_stalled",
            [](FrameCoalescer const& self, SessionOutbox const& outbox) { return self.isStalled(outbox); },
            nb::arg("outbox"))
        .def(
            "build_next_message",
            [](FrameCoalescer& self, SessionOutbox& outbox) { return self.buildNextMessage(outbox); },
            nb::arg("outbox"))
        .def("stats", &FrameCoalescer::stats, nb::arg("outbox"));

    nb::class_<LoadSnapshot>(m, "LoadSnapshot")
        .def(nb::init<>())
        .def_rw("running_requests", &LoadSnapshot::runningRequests)
        .def_rw("queued_requests", &LoadSnapshot::queuedRequests)
        .def_rw("kv_blocks_used", &LoadSnapshot::kvBlocksUsed)
        .def_rw("kv_blocks_total", &LoadSnapshot::kvBlocksTotal)
        .def_rw("kv_blocks_host_used", &LoadSnapshot::kvBlocksHostUsed)
        .def_rw("kv_blocks_host_total", &LoadSnapshot::kvBlocksHostTotal)
        .def_rw("running_tokens", &LoadSnapshot::runningTokens)
        .def_rw("waiting_tokens", &LoadSnapshot::waitingTokens)
        .def_rw("prefill_batch_size", &LoadSnapshot::prefillBatchSize)
        .def_rw("decode_batch_size", &LoadSnapshot::decodeBatchSize)
        .def_rw("dropped_rows", &LoadSnapshot::droppedRows)
        .def_rw("has_kv_blocks_free", &LoadSnapshot::hasKvBlocksFree)
        .def_rw("kv_blocks_free", &LoadSnapshot::kvBlocksFree);

    nb::class_<DirectServerConfig>(m, "DirectServerConfig")
        .def(nb::init<>())
        .def_rw("bind_address", &DirectServerConfig::bindAddress)
        .def_rw("allow_non_loopback_tcp", &DirectServerConfig::allowNonLoopbackTcp)
        .def_rw("ingress_ring_capacity", &DirectServerConfig::ingressRingCapacity)
        .def_rw("egress_ring_capacity", &DirectServerConfig::egressRingCapacity)
        .def_rw("max_rows_per_frame", &DirectServerConfig::maxRowsPerFrame)
        .def_rw("max_frame_bytes", &DirectServerConfig::maxFrameBytes)
        .def_rw("max_inflight_requests", &DirectServerConfig::maxInflightRequests)
        .def_rw("max_submit_batch", &DirectServerConfig::maxSubmitBatch)
        .def_rw("max_submit_bytes", &DirectServerConfig::maxSubmitBytes)
        .def_rw("max_request_bytes", &DirectServerConfig::maxRequestBytes)
        .def_rw("max_inline_tensor_bytes", &DirectServerConfig::maxInlineTensorBytes)
        .def_rw("progress_interval_frames", &DirectServerConfig::progressIntervalFrames)
        .def_rw("progress_interval_ms", &DirectServerConfig::progressIntervalMs)
        .def_rw("merge_unconsumed_frames", &DirectServerConfig::mergeUnconsumedFrames)
        .def_rw("merge_unconsumed_bytes", &DirectServerConfig::mergeUnconsumedBytes)
        .def_rw("session_soft_unconsumed_bytes", &DirectServerConfig::sessionSoftUnconsumedBytes)
        .def_rw("session_hard_unconsumed_bytes", &DirectServerConfig::sessionHardUnconsumedBytes)
        .def_rw("session_stall_timeout_ms", &DirectServerConfig::sessionStallTimeoutMs)
        .def_rw("session_handshake_timeout_ms", &DirectServerConfig::sessionHandshakeTimeoutMs)
        .def_rw("max_sessions", &DirectServerConfig::maxSessions)
        .def_rw("session_blob_quota_bytes", &DirectServerConfig::sessionBlobQuotaBytes)
        .def_rw("max_receive_message_bytes", &DirectServerConfig::maxReceiveMessageBytes)
        .def_rw("max_send_message_bytes", &DirectServerConfig::maxSendMessageBytes)
        .def_rw("host_build", &DirectServerConfig::hostBuild);

    nb::class_<DirectGrpcServer>(m, "DirectGrpcServer")
        .def(nb::init<DirectServerConfig>(), nb::arg("config") = DirectServerConfig{})
        .def("start", &DirectGrpcServer::start, nb::call_guard<nb::gil_scoped_release>())
        .def("stop", &DirectGrpcServer::stop, nb::arg("grace_ms") = 2000U, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("is_running", &DirectGrpcServer::isRunning)
        .def_prop_ro("bound_address", &DirectGrpcServer::boundAddress)
        .def_prop_ro("bound_port", &DirectGrpcServer::boundPort)
        .def_prop_ro("health_state", &DirectGrpcServer::healthState)
        .def("set_health_state", &DirectGrpcServer::setHealthState, nb::arg("state"), nb::arg("detail") = "")
        .def("enter_draining", &DirectGrpcServer::enterDraining, nb::arg("message") = "host draining",
            nb::call_guard<nb::gil_scoped_release>())
        .def("enter_dead", &DirectGrpcServer::enterDead, nb::arg("message") = "engine dead",
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "update_capabilities_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            { self.updateCapabilitiesBytes(std::string_view(raw.c_str(), raw.size())); },
            nb::arg("capabilities_bytes"))
        .def("update_load_snapshot", &DirectGrpcServer::updateLoadSnapshot, nb::arg("snapshot"))
        .def(
            "update_kv_capacity_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            { self.updateKvCapacityBytes(std::string_view(raw.c_str(), raw.size())); },
            nb::arg("kv_capacity_bytes"))
        .def("ring_bridge", &DirectGrpcServer::ringBridge)
        .def("poll_session_events", &DirectGrpcServer::pollSessionEvents)
        .def("poll_cancel_events", &DirectGrpcServer::pollCancelEvents)
        .def("get_session_outbox", &DirectGrpcServer::getSessionOutbox, nb::arg("session_id"))
        .def("notify_session_egress", &DirectGrpcServer::notifySessionEgress, nb::arg("session_id"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("close_session_slow_consumer", &DirectGrpcServer::closeSessionSlowConsumer, nb::arg("session_id"),
            nb::arg("reason") = "slow consumer backpressure", nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("ingress_event_fd", &DirectGrpcServer::ingressEventFd)
        .def("ack_ingress_event", &DirectGrpcServer::ackIngressEvent)
        .def_prop_ro("active_session_count", &DirectGrpcServer::activeSessionCount)
        .def_prop_ro("total_inflight_handles", &DirectGrpcServer::totalInflightHandles);
}

} // namespace tensorrt_llm::nanobind::direct_grpc_service

#if defined(TRTLLM_DIRECT_ENGINE_SERVICE_STANDALONE_MODULE)
NB_MODULE(direct_engine_service_standalone, m)
{
    tensorrt_llm::nanobind::direct_ring::initDirectRingBindings(m);
    tensorrt_llm::nanobind::direct_grpc_service::initDirectEngineServiceBindings(m);
}
#endif
#endif
