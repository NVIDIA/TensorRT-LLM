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
#include "direct_grpc/byteBufferUtil.h"

#include <grpcpp/generic/async_generic_service.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/health_check_service_interface.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if defined(__linux__)
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#if !defined(TRTLLM_DIRECT_ENGINE_SERVICE_NO_NANOBIND)
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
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

constexpr std::string_view kUnixAbstractPrefix = "unix-abstract:";
constexpr std::string_view kUnixDoubleSlashPrefix = "unix://";
constexpr std::string_view kUnixTripleSlashPrefix = "unix:///";
constexpr std::string_view kUnixColonPrefix = "unix:";

constexpr size_t kMinRingCapacity = 2U;
constexpr size_t kMaxRingCapacity = size_t{1U} << 20U;
constexpr uint32_t kMaxFrontendCancelReason = static_cast<uint32_t>(pbv1::CANCEL_REASON_SHUTDOWN);

// Match frontend HTTP/2 keepalive probes (e.g. 30s pings) while bounding adversarial PING floods.
constexpr int kKeepaliveMinRecvPingIntervalWithoutDataMs = 5000;
constexpr int kHttp2MaxPingStrikes = 16;
// Reserve concurrent HTTP/2 stream headroom above maxSessions for ControlService and health RPCs.
constexpr uint64_t kControlRpcStreamHeadroom = 64U;
// Cap unary control request copy/parse size and default concurrent control reactors. Transport-level
// reassembly still shares maxReceiveMessageBytes, bounded by maxConcurrentControlRpcs and controlRpcTimeoutMs.
constexpr size_t kMaxControlRequestBytes = 4096U;
constexpr size_t kMaxControlDiagnosticMethodBytes = 128U;
constexpr uint32_t kDefaultMaxConcurrentControlRpcs = 64U;
// Short shutdown grace when tearing down a server whose post-bind UDS permission check failed.
constexpr auto kStartupAbortShutdownGrace = std::chrono::milliseconds(200);
// Bounded shutdown grace when DirectGrpcServer is destroyed without an explicit stop() call.
constexpr uint32_t kDestructorStopGraceMs = 500U;
constexpr std::string_view kShutdownNoticeMessage = "server shutting down";

bool isSupportedControlMethod(std::string_view method) noexcept
{
    return method == kControlHealthMethod || method == kControlGetInfoMethod || method == kControlGetLoadMethod
        || method == kControlGetKvCapacityMethod;
}

std::string truncateControlMethod(std::string_view method)
{
    if (method.size() <= kMaxControlDiagnosticMethodBytes)
    {
        return std::string(method);
    }
    return truncateUtf8(method, kMaxControlDiagnosticMethodBytes) + "...";
}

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

uint32_t normalizeFrontendCancelReason(int32_t rawReason) noexcept
{
    if (rawReason < 0 || static_cast<uint32_t>(rawReason) > kMaxFrontendCancelReason)
    {
        return static_cast<uint32_t>(pbv1::CANCEL_REASON_UNSPECIFIED);
    }
    return static_cast<uint32_t>(rawReason);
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
    if (endpoint.starts_with(kUnixAbstractPrefix))
    {
        return {};
    }
    if (endpoint.starts_with(kUnixDoubleSlashPrefix))
    {
        return std::string(endpoint.substr(kUnixDoubleSlashPrefix.size()));
    }
    if (endpoint.starts_with(kUnixColonPrefix))
    {
        return std::string(endpoint.substr(kUnixColonPrefix.size()));
    }
    return {};
}

#if defined(__linux__)
bool isUnixSocketAlive(std::string const& udsPath)
{
    struct sockaddr_un addr
    {
    };

    if (udsPath.size() >= sizeof(addr.sun_path))
    {
        throw std::runtime_error("UDS socket path '" + udsPath + "' exceeds maximum AF_UNIX path length ("
            + std::to_string(sizeof(addr.sun_path) - 1U) + " bytes)");
    }
    int const probeFd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (probeFd < 0)
    {
        int const err = errno;
        throw std::runtime_error("Failed to create AF_UNIX probe socket for '" + udsPath + "': " + std::strerror(err));
    }
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, udsPath.c_str(), udsPath.size() + 1U);
    int const rc = ::connect(probeFd, reinterpret_cast<struct sockaddr const*>(&addr), sizeof(addr));
    int const err = (rc == 0) ? 0 : errno;
    (void) ::close(probeFd);
    if (rc == 0 || err == EINPROGRESS || err == EAGAIN || err == EWOULDBLOCK || err == EISCONN)
    {
        return true;
    }
    if (err == ECONNREFUSED || err == ENOENT)
    {
        return false;
    }
    throw std::runtime_error("Failed to probe existing UDS socket '" + udsPath + "': " + std::strerror(err));
}
#endif

DirectServerConfig validateServerConfig(DirectServerConfig config)
{
    if (config.bindAddress.empty())
    {
        throw std::invalid_argument("bind_address must not be empty");
    }
    for (char const c : config.bindAddress)
    {
        if (c == ',' || static_cast<unsigned char>(c) <= 0x20U)
        {
            throw std::invalid_argument(
                "bind_address must not contain whitespace or commas: '" + config.bindAddress + "'");
        }
    }
    if (config.bindAddress.starts_with(kUnixDoubleSlashPrefix))
    {
        if (!config.bindAddress.starts_with(kUnixTripleSlashPrefix)
            || config.bindAddress.size() <= kUnixTripleSlashPrefix.size())
        {
            throw std::invalid_argument("Invalid UDS bind_address '" + config.bindAddress
                + "': 'unix://' must be followed by an absolute path; use 'unix:///abs' or 'unix:rel'");
        }
    }
    else if (config.bindAddress == kUnixColonPrefix)
    {
        throw std::invalid_argument(
            "Invalid UDS bind_address 'unix:': path must not be empty; use 'unix:///abs' or 'unix:rel'");
    }
    if (!config.allowNonLoopbackTcp && !isLoopbackOrUdsEndpoint(config.bindAddress))
    {
        throw std::invalid_argument(
            "Plaintext grpc++_unsecure endpoint '" + config.bindAddress
            + "' is restricted to UDS or loopback TCP by default; set allow_non_loopback_tcp=True only on a "
              "trusted isolated network");
    }
    auto requirePow2Cap = [](size_t cap, char const* name)
    {
        if (cap < kMinRingCapacity || cap > kMaxRingCapacity || !std::has_single_bit(cap))
        {
            throw std::invalid_argument(std::string(name) + " must be a power of two in [2, 1048576]");
        }
    };
    requirePow2Cap(config.ingressRingCapacity, "ingress_ring_capacity");
    requirePow2Cap(config.egressRingCapacity, "egress_ring_capacity");
    if (config.sessionSoftUnconsumedBytes == 0U
        || config.sessionHardUnconsumedBytes <= config.sessionSoftUnconsumedBytes
        || config.sessionHardUnconsumedBytes <= sizeof(FrameRow))
    {
        throw std::invalid_argument(
            "session watermarks require 0 < session_soft_unconsumed_bytes < session_hard_unconsumed_bytes and "
            "session_hard_unconsumed_bytes > sizeof(FrameRow)");
    }
    if (config.maxFrameBytes == 0U || config.maxRowsPerFrame == 0U || config.maxSubmitBatch == 0U)
    {
        throw std::invalid_argument("max_frame_bytes, max_rows_per_frame, and max_submit_batch must all be > 0");
    }
    return config;
}

constexpr size_t kMaxFrontendLabelBytes = 256U;
// Keep server-assigned session_id in [1, 2^62 - 1], disjoint from Python ephemeral blob_session_id [2^62, 2^63 - 1].
constexpr uint64_t kSessionIdMask = (uint64_t{1U} << 62U) - 1U;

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
    if (endpoint.starts_with(kUnixAbstractPrefix))
    {
        return false;
    }
    if (endpoint.starts_with(kUnixDoubleSlashPrefix))
    {
        return endpoint.starts_with(kUnixTripleSlashPrefix) && endpoint.size() > kUnixTripleSlashPrefix.size();
    }
    if (endpoint.starts_with(kUnixColonPrefix))
    {
        return endpoint.size() > kUnixColonPrefix.size();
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
    uint64_t openSeq = 0U;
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
    bool wantIterationStats = false;
    grpc::Status pendingFinishStatus = grpc::Status::OK;
    std::string closeReason{};
    std::deque<std::string> priorityMessages{};
    std::deque<std::string> pendingStatsMessages{};
    static constexpr size_t kMaxPendingStatsMessages = 64U;
    HandleSet activeHandles{};
    HandleSet cancelledHandles{};

    explicit SessionRecord(CoalescerConfig const& cfg)
        : coalescer(cfg)
        , createdAt(std::chrono::steady_clock::now())
    {
    }
};

struct DirectGrpcServer::ControlRpcRecord
{
    std::mutex mu;
    std::condition_variable cv;
    grpc::GenericCallbackServerContext* ctx{nullptr};
    std::chrono::steady_clock::time_point createdAt{std::chrono::steady_clock::now()};
    bool cancelRequested{false};
    bool done{false};
    bool cancelling{false};
    std::thread::id cancelThread{};

    void tryCancel(bool force, std::chrono::steady_clock::time_point now = {}, std::chrono::milliseconds timeout = {})
    {
        grpc::GenericCallbackServerContext* ctxToCancel = nullptr;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (done || cancelRequested || ctx == nullptr || (!force && (now - createdAt) < timeout))
            {
                return;
            }
            cancelRequested = true;
            cancelling = true;
            cancelThread = std::this_thread::get_id();
            ctxToCancel = ctx;
        }
        ctxToCancel->TryCancel();
        std::lock_guard<std::mutex> lock(mu);
        cancelling = false;
        cancelThread = std::thread::id{};
        if (done)
        {
            cv.notify_all();
        }
    }
};

class DirectGrpcServer::UnaryControlReactor final : public grpc::ServerGenericBidiReactor
{
public:
    UnaryControlReactor(DirectGrpcServer& server, std::string method, grpc::GenericCallbackServerContext* ctx)
        : mServer(server)
        , mMethod(std::move(method))
        , mPeer(ctx != nullptr ? ctx->peer() : std::string{})
        , mState(std::make_shared<DeferredState>())
    {
        mState->reactor = this;
        if (!isSupportedControlMethod(mMethod))
        {
            finishOnce(grpc::Status(grpc::StatusCode::UNIMPLEMENTED,
                           "Method not implemented: " + truncateControlMethod(mMethod)),
                {});
            return;
        }
        uint32_t const cap = (mServer.mConfig.maxConcurrentControlRpcs > 0U) ? mServer.mConfig.maxConcurrentControlRpcs
                                                                             : kDefaultMaxConcurrentControlRpcs;
        {
            std::lock_guard<std::mutex> lock(mServer.mControlMu);
            if (mServer.mActiveControlRpcs.size() < static_cast<size_t>(cap))
            {
                mRecord = std::make_shared<ControlRpcRecord>();
                mRecord->ctx = ctx;
                mServer.mActiveControlRpcs.insert(mRecord);
            }
        }
        if (mRecord == nullptr)
        {
            finishOnce(grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many concurrent control RPCs"), {});
            return;
        }
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            mReqBuf.Clear();
            finishOnce(grpc::Status(grpc::StatusCode::CANCELLED, "request read cancelled"), {});
            return;
        }
        if (mReqBuf.Length() > kMaxControlRequestBytes)
        {
            mReqBuf.Clear();
            finishOnce(
                grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                    "control request exceeds maximum size of " + std::to_string(kMaxControlRequestBytes) + " bytes"),
                {});
            return;
        }
        std::string const reqBytes = byteBufferToString(mReqBuf);
        mReqBuf.Clear();
        if (mMethod == kControlHealthMethod)
        {
            pbv1::HealthRequest req;
            if (!req.ParseFromString(reqBytes))
            {
                finishOnce(grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid HealthRequest"), {});
                return;
            }
            if (req.probe())
            {
                auto state = mState;
                {
                    std::lock_guard<std::mutex> lock(state->mu);
                    if (state->cancelled || state->finished || state->done)
                    {
                        return;
                    }
                }
                auto [callId, submitStatus] = mServer.mControlBridge->submitDeferredUnary(mMethod, reqBytes, mPeer,
                    [state](grpc::Status status, std::string respBytes)
                    { completeState(state, std::move(status), std::move(respBytes)); });
                if (callId == 0U)
                {
                    finishOnce(std::move(submitStatus), {});
                    return;
                }
                bool needCancelDeferred = false;
                {
                    std::lock_guard<std::mutex> lock(state->mu);
                    if (!state->cancelled && !state->finished && !state->done)
                    {
                        state->deferredCallId = callId;
                    }
                    else
                    {
                        needCancelDeferred = true;
                    }
                }
                if (needCancelDeferred)
                {
                    mServer.mControlBridge->cancelDeferredUnary(callId);
                }
                return;
            }
        }
        std::string respBytes;
        grpc::Status const status = dispatchControl(reqBytes, respBytes);
        finishOnce(status, std::move(respBytes));
    }

    void OnCancel() override
    {
        uint64_t callId = 0U;
        {
            std::lock_guard<std::mutex> lock(mState->mu);
            mState->cancelled = true;
            callId = mState->deferredCallId;
            mState->deferredCallId = 0U;
        }
        if (callId != 0U)
        {
            mServer.mControlBridge->cancelDeferredUnary(callId);
        }
        finishOnce(grpc::Status(grpc::StatusCode::CANCELLED, "control RPC cancelled by peer"), {});
    }

    void OnDone() override
    {
        if (mRecord != nullptr)
        {
            {
                std::lock_guard<std::mutex> lock(mServer.mControlMu);
                mServer.mActiveControlRpcs.erase(mRecord);
            }
            std::unique_lock<std::mutex> lock(mRecord->mu);
            mRecord->done = true;
            mRecord->ctx = nullptr;
            mRecord->cv.wait(
                lock, [&]() { return !mRecord->cancelling || mRecord->cancelThread == std::this_thread::get_id(); });
        }
        uint64_t callId = 0U;
        bool shouldDelete = false;
        {
            std::lock_guard<std::mutex> lock(mState->mu);
            callId = mState->deferredCallId;
            mState->deferredCallId = 0U;
            mState->reactor = nullptr;
            mState->done = true;
            if (mState->liveRefs > 0U && --mState->liveRefs == 0U)
            {
                shouldDelete = true;
            }
        }
        if (callId != 0U)
        {
            mServer.mControlBridge->cancelDeferredUnary(callId);
        }
        if (shouldDelete)
        {
            delete this;
        }
    }

private:
    struct DeferredState
    {
        std::mutex mu;
        UnaryControlReactor* reactor = nullptr;
        uint64_t deferredCallId = 0U;
        uint32_t liveRefs = 1U;
        bool cancelled = false;
        bool finished = false;
        bool done = false;
    };

    static void completeState(std::shared_ptr<DeferredState> const& state, grpc::Status status, std::string respBytes)
    {
        UnaryControlReactor* reactor = nullptr;
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->finished || state->done || state->reactor == nullptr)
            {
                return;
            }
            state->finished = true;
            state->deferredCallId = 0U;
            reactor = state->reactor;
            ++state->liveRefs;
        }
        if (status.ok())
        {
            reactor->mRespBuf = stringToByteBuffer(respBytes);
            reactor->StartWriteAndFinish(&reactor->mRespBuf, grpc::WriteOptions{}, grpc::Status::OK);
        }
        else
        {
            reactor->Finish(status);
        }
        bool shouldDelete = false;
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->liveRefs > 0U && --state->liveRefs == 0U)
            {
                shouldDelete = true;
            }
        }
        if (shouldDelete)
        {
            delete reactor;
        }
    }

    void finishOnce(grpc::Status status, std::string respBytes)
    {
        completeState(mState, std::move(status), std::move(respBytes));
    }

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
            std::string detail;
            bool transceiverEnabled = false;
            bool transceiverOk = true;
            std::string transceiverMsg;
            uint32_t activeHandoffs = 0U;
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                detail = mServer.mHealthDetail;
                transceiverEnabled = mServer.mTransceiverEnabled;
                transceiverOk = mServer.mTransceiverOk;
                transceiverMsg = mServer.mTransceiverMessage;
                // probe=false reads the LoadInfo snapshot so active_handoffs stays consistent with GetLoad.
                activeHandoffs = mServer.mLoadInfo.disagg().active_handoffs();
            }
            auto effectiveState = static_cast<pbv1::HealthState>(static_cast<int32_t>(st));
            if (st == ServerHealthState::kServing && transceiverEnabled && !transceiverOk)
            {
                effectiveState = pbv1::HEALTH_STATE_DEGRADED;
            }
            resp.set_state(effectiveState);
            bool const checkOk = (st == ServerHealthState::kServing || st == ServerHealthState::kDegraded);
            auto* loopCheck = resp.add_checks();
            loopCheck->set_name("executor_loop");
            loopCheck->set_ok(checkOk);
            loopCheck->set_message(detail);
            auto* adapterCheck = resp.add_checks();
            adapterCheck->set_name("adapter");
            adapterCheck->set_ok(checkOk);
            adapterCheck->set_message(detail);
            if (transceiverEnabled)
            {
                auto* txCheck = resp.add_checks();
                txCheck->set_name("transceiver");
                txCheck->set_ok(checkOk && transceiverOk);
                txCheck->set_message(transceiverMsg.empty() ? detail : transceiverMsg);
            }
            if (mServer.mDraining.load(std::memory_order_acquire))
            {
                resp.set_active_handoffs(activeHandoffs);
            }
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
            std::shared_ptr<ProtocolValidator const> validator;
            std::unordered_map<std::string, double> startupMetrics;
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                validator = mServer.mValidator;
                startupMetrics = mServer.mStartupMetricsMs;
            }
            pbv1::GetInfoResponse resp;
            *resp.mutable_capabilities() = validator->capabilities();
            auto* srv = resp.mutable_server();
            srv->mutable_version()->set_major(kDirectProtocolMajor);
            srv->mutable_version()->set_minor(kDirectProtocolMinor);
            srv->set_host_build(mServer.mConfig.hostBuild);
            srv->set_started_at_unix_ms(mServer.mStartedAtUnixMs.load(std::memory_order_acquire));
            srv->set_host_clock_ns(steadyClockNs());
            for (auto const& [k, v] : startupMetrics)
            {
                (*srv->mutable_startup_metrics_ms())[k] = v;
            }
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
            pbv1::LoadInfo resp;
            {
                std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
                resp = mServer.mLoadInfo;
            }
            resp.set_inflight_handles(static_cast<uint32_t>(std::min<uint64_t>(
                mServer.mTotalInflight.load(std::memory_order_acquire), std::numeric_limits<uint32_t>::max())));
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
        return grpc::Status(
            grpc::StatusCode::UNIMPLEMENTED, "Method not implemented: " + truncateControlMethod(mMethod));
    }

    DirectGrpcServer& mServer;
    std::string mMethod;
    std::string mPeer;
    std::shared_ptr<DeferredState> mState;
    grpc::ByteBuffer mReqBuf;
    grpc::ByteBuffer mRespBuf;
    std::shared_ptr<ControlRpcRecord> mRecord;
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
                if (rec->accepted && !rec->finishing && rec->outbox != nullptr)
                {
                    rec->coalescer.drainOutboxIntoBuffer(*rec->outbox);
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
                auto scheduleNextPriorityWrite = [&]() -> void
                {
                    std::string wire = std::move(rec->priorityMessages.front());
                    rec->priorityMessages.pop_front();
                    scheduleWrite(std::move(wire));
                };
                // Drain graceful outbox rows before closing notices (ENGINE_DEAD / shutdown DRAINING) are popped
                // from priorityMessages (session.proto:13-14, 192).
                bool const hasGracefulOutbox = rec->finishing && !rec->forceImmediateClose && rec->accepted
                    && !rec->priorityMessages.empty() && rec->outbox != nullptr
                    && rec->coalescer.hasPendingWork(*rec->outbox);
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
                        scheduleNextPriorityWrite();
                    }
                }
                else if (!rec->priorityMessages.empty())
                {
                    scheduleNextPriorityWrite();
                }
                else if (rec->accepted && !rec->finishing && !rec->pendingStatsMessages.empty())
                {
                    std::string wire = std::move(rec->pendingStatsMessages.front());
                    rec->pendingStatsMessages.pop_front();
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
            if (!ok)
            {
                if (!mRecord->finishing)
                {
                    markForceCloseLocked(*mRecord, grpc::StatusCode::CANCELLED, "stream write failed");
                }
                else
                {
                    mRecord->forceImmediateClose = true;
                }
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
            else
            {
                mRecord->forceImmediateClose = true;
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
        uint64_t consumedFrameSeq = 0U;
        std::vector<uint64_t> undeliveredDoneHandles;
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
            if (outboxToClose != nullptr)
            {
                outboxToClose->close();
                consumedFrameSeq = rec->coalescer.stats(*outboxToClose).consumedFrameSeq;
                undeliveredDoneHandles = rec->coalescer.collectUndeliveredDoneHandles(outboxToClose.get());
            }
        }
        if (leftoverInflight > 0U)
        {
            server.mTotalInflight.fetch_sub(leftoverInflight, std::memory_order_acq_rel);
        }
        server.unregisterSession(
            sid, emitClose ? reason : std::string{}, consumedFrameSeq, std::move(undeliveredDoneHandles));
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
        case pbv1::ClientMessage::kSubmitBatch: handleSubmitBatch(*msg.mutable_submit_batch()); return;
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
        std::shared_ptr<ProtocolValidator const> validator;
        {
            std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
            validator = mServer.mValidator;
        }
        pbv1::Capabilities filteredCaps = validator->filterCapabilitiesForMinor(neg.effectiveMinor);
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
        bool const wantStats = open.has_want() && open.want().want_iteration_stats();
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
            mRecord->wantIterationStats = wantStats;
            mRecord->priorityMessages.push_back(std::move(replyBytes));
        }
        mServer.pushSessionEvent(SessionEvent{.kind = SessionEventKind::kOpened,
            .sessionId = mRecord->sessionId,
            .frontendLabel = std::move(label),
            .closeReason = {},
            .wantIterationStats = wantStats});
    }

    void handleSubmitBatch(pbv1::SubmitBatch& batch)
    {
        if (mServer.mConfig.maxSubmitBytes > 0U && batch.ByteSizeLong() > mServer.mConfig.maxSubmitBytes)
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

        std::shared_ptr<ProtocolValidator const> validator;
        {
            std::lock_guard<std::mutex> lock(mServer.mSnapshotMu);
            validator = mServer.mValidator;
        }

        uint32_t effectiveMinor = kDirectProtocolMinor;
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (mRecord->outbox == nullptr || mRecord->finishing || mRecord->done)
            {
                return;
            }
            effectiveMinor = mRecord->effectiveMinor;
        }

        // Run per-request validation and CONTEXT_FIRST SHA-256 request_digest computation outside mRecord->mu
        // so concurrent egress StartWrite / OnWriteDone callbacks are not blocked by admission CPU work.
        int const numRequests = batch.requests().size();
        uint64_t const maxRequestBytes = mServer.mConfig.maxRequestBytes;
        std::vector<std::optional<ValidationError>> prevalidated(static_cast<size_t>(numRequests));
        std::vector<std::optional<std::array<uint8_t, 32U>>> precomputedDigests(static_cast<size_t>(numRequests));
        for (int i = 0; i < numRequests; ++i)
        {
            pbv1::Request const& req = batch.requests(i);
            auto const idx = static_cast<size_t>(i);
            prevalidated[idx]
                = validator->validateRequest(req, static_cast<uint32_t>(i), effectiveMinor, maxRequestBytes);
            if (!prevalidated[idx].has_value() && req.phase() == pbv1::PHASE_CONTEXT_ONLY && req.has_disagg()
                && req.disagg().schedule_style() == pbv1::SCHEDULE_STYLE_CONTEXT_FIRST)
            {
                std::string const digestStr = computeRequestDigestV1(req);
                if (digestStr.size() == 32U)
                {
                    std::array<uint8_t, 32U> arr{};
                    std::memcpy(arr.data(), digestStr.data(), arr.size());
                    precomputedDigests[idx] = arr;
                }
            }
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
                    .maxRequestBytes = maxRequestBytes,
                    .activeHandles = &mRecord->activeHandles,
                    .doneHandles = &mRecord->coalescer.doneHandles()};

                BatchValidationResult valRes = validator->validateSubmitBatch(batch, ctx, &prevalidated);
                uint64_t newlyAccepted = 0U;
                for (uint32_t const idx : valRes.acceptedIndices)
                {
                    pbv1::Request* req = batch.mutable_requests(static_cast<int>(idx));
                    uint64_t const handle = req->handle();
                    auto const& promptTokens = req->prompt_tokens();
                    std::vector<int32_t> promptCopy(static_cast<size_t>(promptTokens.size()));
                    for (int j = 0; j < promptTokens.size(); ++j)
                    {
                        promptCopy[static_cast<size_t>(j)] = promptTokens.Get(j);
                    }
                    auto promptVec = std::make_shared<std::vector<int32_t> const>(std::move(promptCopy));
                    uint64_t const maxTokens
                        = (req->has_stop() && req->stop().has_max_tokens()) ? req->stop().max_tokens() : 0U;
                    // Prompt tokens travel zero-copy in promptTokens; omit them from serialized metadata payload.
                    req->clear_prompt_tokens();
                    std::string payload;
                    req->SerializeToString(&payload);
                    IngressItem item{.kind = IngressKind::kSubmit,
                        .sessionId = mRecord->sessionId,
                        .handle = handle,
                        .aux = maxTokens,
                        .promptTokens = std::move(promptVec),
                        .payload = std::move(payload)};
                    bool const hasDigest
                        = (static_cast<size_t>(idx) < precomputedDigests.size() && precomputedDigests[idx].has_value());
                    if (hasDigest)
                    {
                        std::lock_guard<std::mutex> digestLock(mServer.mDigestsMu);
                        mServer.mPendingRequestDigests[mRecord->sessionId][handle] = *precomputedDigests[idx];
                    }
                    PushStatus const st = mServer.mRingBridge->tryPushIngress(std::move(item));
                    if (st != PushStatus::kOk)
                    {
                        if (hasDigest)
                        {
                            (void) mServer.takeRequestDigest(mRecord->sessionId, handle);
                        }
                        pbv1::ErrorCode const errCode
                            = (st == PushStatus::kClosed) ? pbv1::ERROR_CODE_DRAINING : pbv1::ERROR_CODE_OVERLOADED;
                        valRes.rejections.push_back(ValidationError{.index = idx,
                            .handle = handle,
                            .code = errCode,
                            .retryScope = retryScopeForPhase(req->phase(), true),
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
        std::vector<IngressItem> validCancels;
        {
            std::lock_guard<std::mutex> lock(mRecord->mu);
            if (mRecord->outbox != nullptr && cb.consumed_frame_seq() > 0U)
            {
                (void) mRecord->coalescer.onProgress(cb.consumed_frame_seq(), *mRecord->outbox);
            }
            std::string const watermark = std::to_string(mServer.mRingBridge->ingressEnqueuePos());
            auto enqueueOne = [&](uint64_t h, int32_t rawReason)
            {
                if (mRecord->cancelledHandles.insert(h).second)
                {
                    validCancels.push_back(IngressItem{.kind = IngressKind::kCancel,
                        .sessionId = mRecord->sessionId,
                        .handle = h,
                        .aux = normalizeFrontendCancelReason(rawReason),
                        .payload = watermark});
                }
            };
            if (cb.all())
            {
                validCancels.reserve(mRecord->activeHandles.size());
                int32_t const reason = static_cast<int32_t>(cb.all_reason());
                for (uint64_t const h : mRecord->activeHandles)
                {
                    enqueueOne(h, reason);
                }
            }
            else if (!mRecord->activeHandles.empty())
            {
                size_t const activeCount = mRecord->activeHandles.size();
                if (mRecord->cancelledHandles.size() < activeCount)
                {
                    auto const& cancels = cb.cancels();
                    validCancels.reserve(std::min<size_t>(
                        static_cast<size_t>(cancels.size()), activeCount - mRecord->cancelledHandles.size()));
                    for (int i = 0; i < cancels.size(); ++i)
                    {
                        auto const& c = cancels.Get(i);
                        if (mRecord->activeHandles.find(c.handle()) != mRecord->activeHandles.end())
                        {
                            enqueueOne(c.handle(), static_cast<int32_t>(c.reason()));
                            if (mRecord->cancelledHandles.size() >= activeCount)
                            {
                                break;
                            }
                        }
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
            CoalescerConfig const coalCfg{.maxRowsPerFrame = mServer.mConfig.maxRowsPerFrame,
                .maxFrameBytes = mServer.mConfig.maxFrameBytes,
                .mergeUnconsumedBytes = mServer.mConfig.mergeUnconsumedBytes,
                .softUnconsumedBytes = mServer.mConfig.sessionSoftUnconsumedBytes,
                .hardUnconsumedBytes = mServer.mConfig.sessionHardUnconsumedBytes,
                .stallTimeoutMs = mServer.mConfig.sessionStallTimeoutMs};
            auto rec = std::make_shared<SessionRecord>(coalCfg);
            return new SessionBidiReactor(mServer, std::move(rec), ctx);
        }
        if (auto* blobReactor = createBlobServiceReactor(method, mServer.mBlobStore))
        {
            return blobReactor;
        }
        if (isSubscribeKvEventsMethod(method))
        {
            return mServer.mControlBridge->createKvStreamReactor(ctx);
        }
        if (isDynamicUnaryControlMethod(method))
        {
            return mServer.mControlBridge->createUnaryReactor(method, ctx->peer());
        }
        return new UnaryControlReactor(mServer, method, ctx);
    }

private:
    DirectGrpcServer& mServer;
};

DirectGrpcServer::DirectGrpcServer(DirectServerConfig config)
    : mConfig(validateServerConfig(std::move(config)))
    , mRingBridge(std::make_shared<RingBridge>(mConfig.ingressRingCapacity))
    , mBlobStore(std::make_shared<NativeBlobStore>(BlobStoreConfig{.sessionQuotaBytes = mConfig.sessionBlobQuotaBytes,
          .hostQuotaBytes = mConfig.hostBlobQuotaBytes,
          .defaultTtlMs = mConfig.blobTtlMs,
          .fetchChunkBytes = mConfig.blobFetchChunkBytes}))
    , mControlBridge(std::make_shared<ControlDispatchBridge>((mConfig.maxConcurrentControlRpcs > 0U)
              ? mConfig.maxConcurrentControlRpcs
              : kDefaultMaxConcurrentControlRpcs))
    , mGenericService(std::make_unique<GenericServiceImpl>(*this))
    , mValidator(std::make_shared<ProtocolValidator const>())
{
#if defined(__linux__)
    mIngressEventFd = ::eventfd(0U, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
}

DirectGrpcServer::~DirectGrpcServer()
{
    stop(kDestructorStopGraceMs);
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
    static_assert(sizeof(dev_t) <= sizeof(uint64_t) && sizeof(ino_t) <= sizeof(uint64_t),
        "UDS identity storage requires 64-bit dev_t/ino_t compatibility");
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
            if (st.st_uid != ::geteuid())
            {
                throw std::runtime_error("Refusing to remove UDS socket '" + udsPath + "' not owned by current user");
            }
            if (isUnixSocketAlive(udsPath))
            {
                throw std::runtime_error(
                    "Refusing to overwrite live UDS socket '" + udsPath + "': endpoint is already in use");
            }
            if (::unlink(udsPath.c_str()) != 0)
            {
                int const err = errno;
                if (err != ENOENT)
                {
                    throw std::runtime_error(
                        "Failed to remove stale UDS socket '" + udsPath + "': " + std::strerror(err));
                }
            }
        }
        else
        {
            int const err = errno;
            if (err != ENOENT)
            {
                throw std::runtime_error(
                    "Failed to lstat UDS path '" + udsPath + "' before bind: " + std::strerror(err));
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
    // Prevent a second server process from silently sharing a fixed TCP port via SO_REUSEPORT.
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
    // Match frontend HTTP/2 keepalive probes while bounding adversarial PING floods and concurrent streams.
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
    builder.AddChannelArgument(
        GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, kKeepaliveMinRecvPingIntervalWithoutDataMs);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PING_STRIKES, kHttp2MaxPingStrikes);
    if (mConfig.maxSessions > 0U)
    {
        uint64_t const effectiveControlCap = (mConfig.maxConcurrentControlRpcs > 0U) ? mConfig.maxConcurrentControlRpcs
                                                                                     : kDefaultMaxConcurrentControlRpcs;
        uint64_t const controlHeadroom = std::max<uint64_t>(kControlRpcStreamHeadroom, effectiveControlCap);
        int const maxStreams
            = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(mConfig.maxSessions) + controlHeadroom,
                static_cast<uint64_t>(std::numeric_limits<int>::max())));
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

#if defined(__linux__)
    uint64_t boundUdsDev = 0U;
    uint64_t boundUdsIno = 0U;
    bool hasBoundUdsIdentity = false;
    if (!udsPath.empty())
    {
        auto failBoundUds = [&](bool unlinkOwnedSocket, std::string msg) -> void
        {
            auto srv = std::move(mServer);
            srv->Shutdown(std::chrono::system_clock::now() + kStartupAbortShutdownGrace);
            srv->Wait();
            if (unlinkOwnedSocket)
            {
                (void) ::unlink(udsPath.c_str());
            }
            throw std::runtime_error(std::move(msg));
        };

        struct stat st
        {
        };

        if (::lstat(udsPath.c_str(), &st) != 0)
        {
            int const err = errno;
            failBoundUds(false, "Failed to lstat bound UDS socket '" + udsPath + "': " + std::strerror(err));
        }
        if (S_ISLNK(st.st_mode))
        {
            failBoundUds(false, "Bound UDS path '" + udsPath + "' unexpectedly resolved to a symlink");
        }
        if (!S_ISSOCK(st.st_mode))
        {
            failBoundUds(false, "Bound UDS path '" + udsPath + "' is not a socket");
        }
        if (st.st_uid != ::geteuid())
        {
            failBoundUds(false, "Bound UDS socket '" + udsPath + "' is not owned by current user");
        }
        if (::chmod(udsPath.c_str(), S_IRUSR | S_IWUSR) != 0)
        {
            int const err = errno;
            failBoundUds(true, "Failed to chmod(0600) bound UDS socket '" + udsPath + "': " + std::strerror(err));
        }
        boundUdsDev = static_cast<uint64_t>(st.st_dev);
        boundUdsIno = static_cast<uint64_t>(st.st_ino);
        hasBoundUdsIdentity = true;
    }
#endif

    mBoundPort = selectedPort;
    mBoundUdsPath = udsPath;
#if defined(__linux__)
    mBoundUdsDev = boundUdsDev;
    mBoundUdsIno = boundUdsIno;
    mHasBoundUdsIdentity = hasBoundUdsIdentity;
#endif
    mBoundAddress = mConfig.bindAddress;
    if (udsPath.empty() && !mConfig.bindAddress.starts_with(kUnixAbstractPrefix) && selectedPort > 0)
    {
        size_t const colon = mConfig.bindAddress.rfind(':');
        if (colon != std::string::npos)
        {
            mBoundAddress = mConfig.bindAddress.substr(0U, colon + 1U) + std::to_string(selectedPort);
        }
    }

    mStartedAtUnixMs.store(unixClockMs(), std::memory_order_release);
    mRunning = true;
    applyBuiltInHealthState();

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
#if defined(__linux__)
    uint64_t boundUdsDev = 0U;
    uint64_t boundUdsIno = 0U;
    bool hasBoundUdsIdentity = false;
#endif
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
        (void) transitionHealthStateLocked(
            ServerHealthState::kNotServing, std::string(kShutdownNoticeMessage), /*drainingOverride=*/true);
        serverToShutdown = std::move(mServer);
        udsToUnlink = std::move(mBoundUdsPath);
#if defined(__linux__)
        boundUdsDev = mBoundUdsDev;
        boundUdsIno = mBoundUdsIno;
        hasBoundUdsIdentity = mHasBoundUdsIdentity;
        mHasBoundUdsIdentity = false;
#endif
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

    mRingBridge->close();
    if (mBlobStore != nullptr)
    {
        mBlobStore->shutdown();
    }
    mControlBridge->shutdown(std::string(kShutdownNoticeMessage));

    {
        std::vector<std::shared_ptr<ControlRpcRecord>> controlSnapshot;
        {
            std::lock_guard<std::mutex> cLock(mControlMu);
            controlSnapshot.assign(mActiveControlRpcs.begin(), mActiveControlRpcs.end());
        }
        for (auto const& rec : controlSnapshot)
        {
            rec->tryCancel(/*force=*/true);
        }
    }

    {
        std::lock_guard<std::mutex> wLock(mWatchdogMu);
        mWatchdogStop = true;
    }
    mWatchdogCv.notify_all();
    if (mWatchdogThread.joinable())
    {
        mWatchdogThread.join();
    }

    std::string const shutdownMsg(kShutdownNoticeMessage);
    std::string const shutdownNoticeWire
        = serializeNoticeServerMessage(pbv1::SESSION_NOTICE_KIND_DRAINING, shutdownMsg);
    for (auto const& rec : snapshotSessions())
    {
        std::shared_ptr<SessionOutbox> ob;
        bool needDrive = false;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            ob = rec->outbox;
            if (!rec->done && !rec->finishSent)
            {
                if (!rec->accepted)
                {
                    if (!rec->finishing)
                    {
                        SessionBidiReactor::markForceCloseLocked(*rec, grpc::StatusCode::UNAVAILABLE, shutdownMsg);
                    }
                }
                else if (!rec->finishing)
                {
                    rec->priorityMessages.push_back(shutdownNoticeWire);
                    rec->finishing = true;
                    rec->forceImmediateClose = false;
                    rec->closeReason = shutdownMsg;
                    rec->pendingFinishStatus = grpc::Status(grpc::StatusCode::UNAVAILABLE, shutdownMsg);
                }
                needDrive = true;
            }
        }
        if (ob != nullptr)
        {
            ob->close();
        }
        if (needDrive)
        {
            SessionBidiReactor::driveWriteOrFinish(rec, *this);
        }
    }

    if (serverToShutdown)
    {
        auto const now = std::chrono::system_clock::now();
        auto const maxDuration
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::time_point::max() - now);
        auto const clampedMs
            = std::min<int64_t>(static_cast<int64_t>(graceMs), std::max<int64_t>(0, maxDuration.count()));
        auto const deadline = now + std::chrono::milliseconds(clampedMs);
        serverToShutdown->Shutdown(deadline);
        serverToShutdown->Wait();
    }

    {
        std::lock_guard<std::mutex> lock(mDigestsMu);
        mPendingRequestDigests.clear();
    }

#if defined(__linux__)
    if (!udsToUnlink.empty() && hasBoundUdsIdentity)
    {
        struct stat st
        {
        };

        if (::lstat(udsToUnlink.c_str(), &st) == 0 && !S_ISLNK(st.st_mode) && S_ISSOCK(st.st_mode)
            && static_cast<uint64_t>(st.st_dev) == boundUdsDev && static_cast<uint64_t>(st.st_ino) == boundUdsIno)
        {
            (void) ::unlink(udsToUnlink.c_str());
        }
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

bool DirectGrpcServer::isDraining() const noexcept
{
    return mDraining.load(std::memory_order_acquire);
}

std::tuple<bool, bool, std::string> DirectGrpcServer::transceiverHealth() const
{
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    return {mTransceiverEnabled, mTransceiverOk, mTransceiverMessage};
}

void DirectGrpcServer::applyBuiltInHealthState()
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
    ServerHealthState const state = healthState();
    bool const serving = (state == ServerHealthState::kServing) && !mDraining.load(std::memory_order_acquire);
    bool const alive = (state != ServerHealthState::kDead);
    health->SetServingStatus("", serving);
    health->SetServingStatus("readiness", serving);
    health->SetServingStatus("inference", serving);
    health->SetServingStatus("liveness", alive);
    health->SetServingStatus("trtllm.engine.v1.SessionService", serving);
    health->SetServingStatus("trtllm.engine.v1.ControlService", alive);
    health->SetServingStatus("trtllm.engine.v1.BlobService", alive);
}

ServerHealthState DirectGrpcServer::transitionHealthStateLocked(
    ServerHealthState desiredState, std::string detail, std::optional<bool> drainingOverride)
{
    ServerHealthState const prev = healthState();
    if (prev == ServerHealthState::kDead)
    {
        mDraining.store(true, std::memory_order_release);
        applyBuiltInHealthState();
        return prev;
    }
    if (drainingOverride.has_value())
    {
        mDraining.store(*drainingOverride, std::memory_order_release);
    }
    else if (desiredState == ServerHealthState::kDead)
    {
        mDraining.store(true, std::memory_order_release);
    }
    else if (desiredState == ServerHealthState::kServing)
    {
        mDraining.store(false, std::memory_order_release);
    }
    mHealthState.store(static_cast<int32_t>(desiredState), std::memory_order_release);
    if (!detail.empty())
    {
        std::lock_guard<std::mutex> lock(mSnapshotMu);
        mHealthDetail = std::move(detail);
    }
    applyBuiltInHealthState();
    return prev;
}

void DirectGrpcServer::setHealthState(ServerHealthState state, std::string detail)
{
    std::lock_guard<std::mutex> lLock(mLifecycleMu);
    if ((mStopping || mStopped) && state != ServerHealthState::kDead)
    {
        return;
    }
    (void) transitionHealthStateLocked(state, std::move(detail));
}

void DirectGrpcServer::enterDraining(std::string message)
{
    ServerHealthState prev = ServerHealthState::kUnspecified;
    {
        std::lock_guard<std::mutex> lLock(mLifecycleMu);
        prev = transitionHealthStateLocked(ServerHealthState::kNotServing,
            message.empty() ? std::string("draining") : message, /*drainingOverride=*/true);
    }
    if (prev == ServerHealthState::kDead)
    {
        return;
    }
    broadcastNotice(pbv1::SESSION_NOTICE_KIND_DRAINING, message, false);
}

void DirectGrpcServer::enterDead(std::string message)
{
    std::string const effectiveMsg = message.empty() ? std::string("engine dead") : std::move(message);
    ServerHealthState prev = ServerHealthState::kUnspecified;
    {
        std::lock_guard<std::mutex> lLock(mLifecycleMu);
        prev = transitionHealthStateLocked(ServerHealthState::kDead, effectiveMsg, /*drainingOverride=*/true);
    }
    if (prev == ServerHealthState::kDead)
    {
        return;
    }
    broadcastNotice(pbv1::SESSION_NOTICE_KIND_ENGINE_DEAD, effectiveMsg, true);
}

size_t DirectGrpcServer::cancelAllSessions(uint32_t reason)
{
    uint32_t const normalizedReason
        = (reason > kMaxFrontendCancelReason) ? static_cast<uint32_t>(pbv1::CANCEL_REASON_UNSPECIFIED) : reason;
    std::vector<IngressItem> cancels;
    for (auto const& rec : snapshotSessions())
    {
        std::lock_guard<std::mutex> lock(rec->mu);
        if (!rec->accepted || rec->done || rec->finishing || rec->activeHandles.empty())
        {
            continue;
        }
        std::string const watermark = std::to_string(mRingBridge->ingressEnqueuePos());
        cancels.reserve(cancels.size() + rec->activeHandles.size());
        for (uint64_t const h : rec->activeHandles)
        {
            if (rec->cancelledHandles.insert(h).second)
            {
                cancels.push_back(IngressItem{.kind = IngressKind::kCancel,
                    .sessionId = rec->sessionId,
                    .handle = h,
                    .aux = normalizedReason,
                    .payload = watermark});
            }
        }
    }
    size_t const count = cancels.size();
    if (count > 0U)
    {
        pushCancelEvents(std::move(cancels));
    }
    return count;
}

void DirectGrpcServer::broadcastNotice(pbv1::SessionNoticeKind kind, std::string const& message, bool closeAfterNotice)
{
    std::string const wire = serializeNoticeServerMessage(kind, message);
    std::string const fallbackReason
        = (kind == pbv1::SESSION_NOTICE_KIND_ENGINE_DEAD) ? "engine dead" : std::string(kShutdownNoticeMessage);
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
                rec->closeReason = message.empty() ? fallbackReason : message;
                rec->pendingFinishStatus = grpc::Status(grpc::StatusCode::UNAVAILABLE, rec->closeReason);
            }
        }
        SessionBidiReactor::driveWriteOrFinish(rec, *this);
    }
}

void DirectGrpcServer::updateCapabilities(pbv1::Capabilities capabilities)
{
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mValidator = std::make_shared<ProtocolValidator const>(std::move(capabilities), mHmacKeys);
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

void DirectGrpcServer::updateDisaggHmacKeys(HmacKeyMap hmacKeys)
{
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mHmacKeys = std::move(hmacKeys);
    pbv1::Capabilities capsCopy = mValidator->capabilities();
    mValidator = std::make_shared<ProtocolValidator const>(std::move(capsCopy), mHmacKeys);
}

void DirectGrpcServer::updateDisaggHmacKeysAndCapabilitiesBytes(
    HmacKeyMap hmacKeys, std::string_view serializedCapabilities)
{
    pbv1::Capabilities caps;
    if (!caps.ParseFromArray(serializedCapabilities.data(), static_cast<int>(serializedCapabilities.size())))
    {
        throw std::invalid_argument("Malformed trtllm.engine.v1.Capabilities protobuf bytes");
    }
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mHmacKeys = std::move(hmacKeys);
    mValidator = std::make_shared<ProtocolValidator const>(std::move(caps), mHmacKeys);
}

void DirectGrpcServer::updateLoadInfoBytes(std::string const& payload)
{
    pbv1::LoadInfo info;
    if (!info.ParseFromString(payload))
    {
        throw std::invalid_argument("Malformed trtllm.engine.v1.LoadInfo protobuf bytes");
    }
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mLoadInfo = std::move(info);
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

void DirectGrpcServer::setStartupMetrics(std::unordered_map<std::string, double> metricsMs)
{
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mStartupMetricsMs = std::move(metricsMs);
}

void DirectGrpcServer::setTransceiverHealth(bool enabled, bool ok, std::string message)
{
    std::lock_guard<std::mutex> lock(mSnapshotMu);
    mTransceiverEnabled = enabled;
    mTransceiverOk = ok;
    mTransceiverMessage = std::move(message);
}

std::optional<std::array<uint8_t, 32U>> DirectGrpcServer::takeRequestDigest(uint64_t sessionId, uint64_t handle)
{
    std::lock_guard<std::mutex> lock(mDigestsMu);
    auto const sIt = mPendingRequestDigests.find(sessionId);
    if (sIt == mPendingRequestDigests.end())
    {
        return std::nullopt;
    }
    auto const hIt = sIt->second.find(handle);
    if (hIt == sIt->second.end())
    {
        return std::nullopt;
    }
    std::array<uint8_t, 32U> digest = hIt->second;
    sIt->second.erase(hIt);
    if (sIt->second.empty())
    {
        mPendingRequestDigests.erase(sIt);
    }
    return digest;
}

size_t DirectGrpcServer::broadcastLoraSetChangedBytes(std::string_view serializedLoraSetChanged)
{
    pbv1::ServerMessage msg;
    if (!msg.mutable_lora_set_changed()->ParseFromArray(
            serializedLoraSetChanged.data(), static_cast<int>(serializedLoraSetChanged.size())))
    {
        throw std::invalid_argument("Malformed trtllm.engine.v1.LoraSetChanged protobuf bytes");
    }
    std::string wire;
    msg.SerializeToString(&wire);
    size_t delivered = 0U;
    for (auto const& rec : snapshotSessions())
    {
        bool queued = false;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            if (rec->accepted && !rec->done && !rec->finishSent && !rec->finishing)
            {
                rec->priorityMessages.push_back(wire);
                queued = true;
            }
        }
        if (queued)
        {
            SessionBidiReactor::driveWriteOrFinish(rec, *this);
            ++delivered;
        }
    }
    return delivered;
}

uint64_t DirectGrpcServer::pushIterationStatsBytes(std::string_view serializedIterationStats)
{
    pbv1::ServerMessage msg;
    if (!msg.mutable_iteration_stats()->ParseFromArray(
            serializedIterationStats.data(), static_cast<int>(serializedIterationStats.size())))
    {
        throw std::invalid_argument("Malformed trtllm.engine.v1.IterationStats protobuf bytes");
    }
    std::string wire;
    msg.SerializeToString(&wire);
    auto sessions = snapshotSessions();
    std::sort(sessions.begin(), sessions.end(),
        [](std::shared_ptr<SessionRecord> const& a, std::shared_ptr<SessionRecord> const& b)
        { return a->openSeq < b->openSeq; });
    for (auto const& rec : sessions)
    {
        bool queued = false;
        {
            std::lock_guard<std::mutex> lock(rec->mu);
            if (rec->accepted && rec->wantIterationStats && !rec->done && !rec->finishSent && !rec->finishing)
            {
                if (rec->pendingStatsMessages.size() >= SessionRecord::kMaxPendingStatsMessages)
                {
                    rec->pendingStatsMessages.pop_front();
                }
                rec->pendingStatsMessages.push_back(std::move(wire));
                queued = true;
            }
        }
        if (queued)
        {
            SessionBidiReactor::driveWriteOrFinish(rec, *this);
            return rec->sessionId;
        }
    }
    return 0U;
}

std::shared_ptr<RingBridge> DirectGrpcServer::ringBridge() const noexcept
{
    return mRingBridge;
}

std::shared_ptr<NativeBlobStore> DirectGrpcServer::blobStore() const noexcept
{
    return mBlobStore;
}

std::shared_ptr<ControlDispatchBridge> DirectGrpcServer::controlBridge() const noexcept
{
    return mControlBridge;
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
    std::string detail = reason.empty() ? std::string("session closed") : std::move(reason);
    std::shared_ptr<SessionOutbox> ob;
    {
        std::lock_guard<std::mutex> lock(rec->mu);
        if (rec->done || rec->finishSent || rec->finishing)
        {
            return;
        }
        ob = rec->outbox;
        SessionBidiReactor::markForceCloseLocked(*rec, grpc::StatusCode::UNAVAILABLE, std::move(detail));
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
    uint64_t sid = 0U;
    do
    {
        sid = randomNonZeroId64(kSessionIdMask);
    } while (mSessions.find(sid) != mSessions.end());
    rec->sessionId = sid;
    rec->openSeq = mNextSessionOpenSeq.fetch_add(1U, std::memory_order_acq_rel);
    mSessions.emplace(sid, std::move(rec));
    return true;
}

void DirectGrpcServer::unregisterSession(uint64_t sessionId, std::string const& closeReason, uint64_t consumedFrameSeq,
    std::vector<uint64_t> undeliveredDoneHandles)
{
    {
        std::lock_guard<std::mutex> lock(mSessionsMu);
        mSessions.erase(sessionId);
    }
    {
        std::lock_guard<std::mutex> lock(mDigestsMu);
        mPendingRequestDigests.erase(sessionId);
    }
    if (mBlobStore != nullptr)
    {
        (void) mBlobStore->releaseSession(sessionId);
    }
    if (!closeReason.empty())
    {
        pushSessionEvent(SessionEvent{.kind = SessionEventKind::kClosed,
            .sessionId = sessionId,
            .frontendLabel = {},
            .closeReason = closeReason,
            .wantIterationStats = false,
            .consumedFrameSeq = consumedFrameSeq,
            .undeliveredDoneHandles = std::move(undeliveredDoneHandles)});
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
    if (mConfig.controlRpcTimeoutMs > 0U)
    {
        tickMs = std::min(tickMs, std::clamp<uint32_t>(mConfig.controlRpcTimeoutMs / 4U, 10U, 250U));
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
        if (mBlobStore != nullptr)
        {
            (void) mBlobStore->sweepExpired(now);
        }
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
        if (mConfig.controlRpcTimeoutMs > 0U)
        {
            std::vector<std::shared_ptr<ControlRpcRecord>> controlSnapshot;
            {
                std::lock_guard<std::mutex> lock(mControlMu);
                controlSnapshot.assign(mActiveControlRpcs.begin(), mActiveControlRpcs.end());
            }
            auto const timeout = std::chrono::milliseconds(mConfig.controlRpcTimeoutMs);
            for (auto const& rec : controlSnapshot)
            {
                rec->tryCancel(/*force=*/false, now, timeout);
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

HmacKeyMap parseHmacKeyDictPy(nb::dict const& keyDict)
{
    HmacKeyMap out;
    for (auto const& [kObj, vObj] : keyDict)
    {
        std::string const keyId = nb::cast<std::string>(kObj);
        if (nb::isinstance<nb::bytes>(vObj))
        {
            nb::bytes const raw = nb::cast<nb::bytes>(vObj);
            out.emplace(keyId, std::string(raw.c_str(), raw.size()));
        }
        else if (nb::isinstance<nb::str>(vObj))
        {
            out.emplace(keyId, nb::cast<std::string>(vObj));
        }
        else
        {
            throw std::invalid_argument("HMAC key values must be bytes or str");
        }
    }
    return out;
}

nb::bytes sha256BytesPy(nb::bytes data)
{
    auto const digest = sha256(std::string_view(data.c_str(), data.size()));
    return nb::bytes(reinterpret_cast<char const*>(digest.data()), digest.size());
}

nb::bytes hmacSha256BytesPy(nb::bytes key, nb::bytes data)
{
    auto const mac = hmacSha256(std::string_view(key.c_str(), key.size()), std::string_view(data.c_str(), data.size()));
    return nb::bytes(reinterpret_cast<char const*>(mac.data()), mac.size());
}

nb::bytes signHandoffBytesPy(nb::bytes handoffBytes, std::string const& keyId, nb::bytes secret)
{
    pbv1::KvHandoff handoff;
    if (!handoff.ParseFromArray(handoffBytes.c_str(), static_cast<int>(handoffBytes.size())))
    {
        throw std::invalid_argument("Malformed KvHandoff protobuf bytes");
    }
    pbv1::SignedHandoff const signedMsg = signHandoff(handoff, std::string_view(secret.c_str(), secret.size()), keyId);
    std::string wire;
    signedMsg.SerializeToString(&wire);
    return nb::bytes(wire.data(), wire.size());
}

std::tuple<bool, int32_t, std::string, std::string, nb::bytes> verifyAndUnpackHandoffBytesPy(
    nb::bytes signedBytes, nb::dict const& hmacKeysDict, bool requireSignature, uint32_t maxHandoffBytes)
{
    pbv1::SignedHandoff signedMsg;
    if (!signedMsg.ParseFromArray(signedBytes.c_str(), static_cast<int>(signedBytes.size())))
    {
        return {false, static_cast<int32_t>(pbv1::ERROR_CODE_HANDOFF_INVALID), "disagg.handoff",
            "Malformed SignedHandoff protobuf bytes", nb::bytes("")};
    }
    HmacKeyMap const keys = parseHmacKeyDictPy(hmacKeysDict);
    UnpackHandoffResult const res = verifyAndUnpackHandoff(signedMsg, keys, requireSignature, maxHandoffBytes);
    if (!res.ok)
    {
        return {false, static_cast<int32_t>(res.errorCode), res.field, res.message, nb::bytes("")};
    }
    std::string handoffWire;
    res.handoff.SerializeToString(&handoffWire);
    return {true, static_cast<int32_t>(pbv1::ERROR_CODE_UNSPECIFIED), "", "",
        nb::bytes(handoffWire.data(), handoffWire.size())};
}

nb::bytes signRendezvousTicketBytesPy(nb::bytes ticketBytes, std::string const& keyId, nb::bytes secret)
{
    pbv1::RendezvousTicket ticket;
    if (!ticket.ParseFromArray(ticketBytes.c_str(), static_cast<int>(ticketBytes.size())))
    {
        throw std::invalid_argument("Malformed RendezvousTicket protobuf bytes");
    }
    pbv1::RendezvousTicket const signedTicket
        = signRendezvousTicket(std::move(ticket), std::string_view(secret.c_str(), secret.size()), keyId);
    std::string wire;
    signedTicket.SerializeToString(&wire);
    return nb::bytes(wire.data(), wire.size());
}

std::tuple<bool, int32_t, std::string, std::string> verifyRendezvousTicketBytesPy(nb::bytes ticketBytes,
    nb::dict const& hmacKeysDict, bool requireSignature, uint64_t nowUnixMs, uint64_t maxClockSkewMs)
{
    pbv1::RendezvousTicket ticket;
    if (!ticket.ParseFromArray(ticketBytes.c_str(), static_cast<int>(ticketBytes.size())))
    {
        return {false, static_cast<int32_t>(pbv1::ERROR_CODE_HANDOFF_INVALID), "disagg.rendezvous",
            "Malformed RendezvousTicket protobuf bytes"};
    }
    HmacKeyMap const keys = parseHmacKeyDictPy(hmacKeysDict);
    uint64_t const nowMs = (nowUnixMs == 0U) ? unixClockMs() : nowUnixMs;
    DisaggValidationResult const res = verifyRendezvousTicket(ticket, keys, requireSignature, nowMs, maxClockSkewMs);
    return {res.ok, static_cast<int32_t>(res.errorCode), res.field, res.message};
}

nb::bytes computeRequestDigestV1BytesPy(nb::bytes requestBytes)
{
    std::string raw(requestBytes.c_str(), requestBytes.size());
    std::string digest;
    {
        nb::gil_scoped_release release;
        pbv1::Request req;
        if (!req.ParseFromString(raw))
        {
            throw std::invalid_argument("Malformed Request protobuf bytes");
        }
        digest = computeRequestDigestV1(req);
    }
    return nb::bytes(digest.data(), digest.size());
}

int32_t classifyDisaggRuntimeErrorPy(std::string const& message)
{
    return static_cast<int32_t>(classifyDisaggRuntimeError(message));
}

std::tuple<bool, int32_t, int32_t, std::string, std::string> validateDisaggRequestBytesPy(nb::bytes requestBytes,
    nb::bytes capsBytes, nb::dict const& hmacKeysDict, uint64_t nowUnixMs, uint64_t maxClockSkewMs)
{
    pbv1::Request req;
    if (!req.ParseFromArray(requestBytes.c_str(), static_cast<int>(requestBytes.size())))
    {
        throw std::invalid_argument("Malformed Request protobuf bytes");
    }
    pbv1::Capabilities caps;
    if (capsBytes.size() > 0U && !caps.ParseFromArray(capsBytes.c_str(), static_cast<int>(capsBytes.size())))
    {
        throw std::invalid_argument("Malformed Capabilities protobuf bytes");
    }
    HmacKeyMap const keys = parseHmacKeyDictPy(hmacKeysDict);
    uint64_t const nowMs = (nowUnixMs == 0U) ? unixClockMs() : nowUnixMs;
    DisaggValidationResult const res = validateDisaggRequest(req, caps, keys, nowMs, maxClockSkewMs);
    if (res.ok)
    {
        return {true, static_cast<int32_t>(pbv1::ERROR_CODE_UNSPECIFIED), static_cast<int32_t>(pbv1::RETRY_SCOPE_NONE),
            "", ""};
    }
    return {false, static_cast<int32_t>(res.errorCode), static_cast<int32_t>(res.retryScope), res.field, res.message};
}

} // namespace

void initDirectEngineServiceBindings(nb::module_& m)
{
    m.attr("PROTOCOL_MAJOR") = kDirectProtocolMajor;
    m.attr("PROTOCOL_MINOR") = kDirectProtocolMinor;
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
    m.def("sha256_bytes", &sha256BytesPy, nb::arg("data"));
    m.def("hmac_sha256_bytes", &hmacSha256BytesPy, nb::arg("key"), nb::arg("data"));
    m.def("sign_handoff_bytes", &signHandoffBytesPy, nb::arg("handoff_bytes"), nb::arg("key_id") = "",
        nb::arg("secret") = nb::bytes(""));
    m.def("verify_and_unpack_handoff_bytes", &verifyAndUnpackHandoffBytesPy, nb::arg("signed_bytes"),
        nb::arg("hmac_keys") = nb::dict{}, nb::arg("require_signature") = false, nb::arg("max_handoff_bytes") = 0U);
    m.def("sign_rendezvous_ticket_bytes", &signRendezvousTicketBytesPy, nb::arg("ticket_bytes"), nb::arg("key_id") = "",
        nb::arg("secret") = nb::bytes(""));
    m.def("verify_rendezvous_ticket_bytes", &verifyRendezvousTicketBytesPy, nb::arg("ticket_bytes"),
        nb::arg("hmac_keys") = nb::dict{}, nb::arg("require_signature") = false, nb::arg("now_unix_ms") = 0U,
        nb::arg("max_clock_skew_ms") = 30000U);
    m.def("compute_request_digest_v1_bytes", &computeRequestDigestV1BytesPy, nb::arg("request_bytes"));
    m.def("classify_disagg_runtime_error", &classifyDisaggRuntimeErrorPy, nb::arg("message"));
    m.def("validate_disagg_request_bytes", &validateDisaggRequestBytesPy, nb::arg("request_bytes"),
        nb::arg("capabilities_bytes") = nb::bytes(""), nb::arg("hmac_keys") = nb::dict{}, nb::arg("now_unix_ms") = 0U,
        nb::arg("max_clock_skew_ms") = 30000U);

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
        .def_ro("close_reason", &SessionEvent::closeReason)
        .def_ro("want_iteration_stats", &SessionEvent::wantIterationStats)
        .def_ro("consumed_frame_seq", &SessionEvent::consumedFrameSeq)
        .def_ro("undelivered_done_handles", &SessionEvent::undeliveredDoneHandles);

    nb::enum_<BlobLookupStatus>(m, "BlobLookupStatus")
        .value("OK", BlobLookupStatus::kOk)
        .value("NOT_FOUND", BlobLookupStatus::kNotFound)
        .value("PERMISSION_DENIED", BlobLookupStatus::kPermissionDenied);

    nb::class_<BlobReleaseEvent>(m, "BlobReleaseEvent")
        .def_ro("session_id", &BlobReleaseEvent::sessionId)
        .def_ro("blob_ids", &BlobReleaseEvent::blobIds)
        .def_ro("handles", &BlobReleaseEvent::handles);

    nb::class_<BlobStoreStats>(m, "BlobStoreStats")
        .def_ro("host_bytes_used", &BlobStoreStats::hostBytesUsed)
        .def_ro("host_quota_bytes", &BlobStoreStats::hostQuotaBytes)
        .def_ro("session_quota_bytes", &BlobStoreStats::sessionQuotaBytes)
        .def_ro("reserved_bytes", &BlobStoreStats::reservedBytes)
        .def_ro("blob_count", &BlobStoreStats::blobCount)
        .def_ro("expired_count", &BlobStoreStats::expiredCount)
        .def_ro("released_count", &BlobStoreStats::releasedCount);

    nb::class_<NativeBlobStore>(m, "NativeBlobStore")
        .def(
            "put_blob",
            [](NativeBlobStore& self, uint64_t sessionId, nb::bytes data, std::optional<uint64_t> handle,
                uint32_t ttlMs) -> std::tuple<bool, uint64_t, nb::bytes>
            {
                auto stored = self.putBlob(sessionId, std::string(data.c_str(), data.size()), handle, ttlMs);
                if (stored == nullptr)
                {
                    return {false, 0U, nb::bytes("")};
                }
                return {true, stored->blobId,
                    nb::bytes(reinterpret_cast<char const*>(stored->sha256Digest.data()), stored->sha256Digest.size())};
            },
            nb::arg("session_id"), nb::arg("data"), nb::arg("handle") = std::nullopt, nb::arg("ttl_ms") = 0U)
        .def(
            "get_blob",
            [](NativeBlobStore& self, uint64_t requesterSessionId, uint64_t blobId)
                -> std::tuple<BlobLookupStatus, nb::bytes, nb::bytes, uint64_t, std::optional<uint64_t>>
            {
                auto const res = self.getBlob(requesterSessionId, blobId);
                if (res.status != BlobLookupStatus::kOk || res.blob == nullptr || res.blob->data == nullptr)
                {
                    return {res.status, nb::bytes(""), nb::bytes(""), 0U, std::nullopt};
                }
                return {BlobLookupStatus::kOk, nb::bytes(res.blob->data->data(), res.blob->data->size()),
                    nb::bytes(
                        reinterpret_cast<char const*>(res.blob->sha256Digest.data()), res.blob->sha256Digest.size()),
                    res.blob->sessionId, res.blob->handle};
            },
            nb::arg("requester_session_id"), nb::arg("blob_id"))
        .def("release_blobs", &NativeBlobStore::releaseBlobs, nb::arg("session_id"),
            nb::arg("blob_ids") = std::vector<uint64_t>{}, nb::arg("handles") = std::vector<uint64_t>{})
        .def("release_session", &NativeBlobStore::releaseSession, nb::arg("session_id"))
        .def("poll_release_events", &NativeBlobStore::pollReleaseEvents)
        .def("sweep_expired", [](NativeBlobStore& self) { return self.sweepExpired(); })
        .def("session_bytes_used", &NativeBlobStore::sessionBytesUsed, nb::arg("session_id"))
        .def("stats", &NativeBlobStore::stats);

    nb::class_<ControlUnaryCall>(m, "ControlUnaryCall")
        .def_ro("call_id", &ControlUnaryCall::callId)
        .def_ro("method", &ControlUnaryCall::method)
        .def_prop_ro("request_bytes",
            [](ControlUnaryCall const& c) { return nb::bytes(c.requestBytes.data(), c.requestBytes.size()); })
        .def_ro("peer", &ControlUnaryCall::peer);

    nb::enum_<KvStreamEventKind>(m, "KvStreamEventKind")
        .value("OPENED", KvStreamEventKind::kOpened)
        .value("CLOSED", KvStreamEventKind::kClosed);

    nb::class_<KvStreamEvent>(m, "KvStreamEvent")
        .def_ro("kind", &KvStreamEvent::kind)
        .def_ro("stream_id", &KvStreamEvent::streamId)
        .def_ro("has_from_event_id", &KvStreamEvent::hasFromEventId)
        .def_ro("from_event_id", &KvStreamEvent::fromEventId);

    nb::class_<ControlDispatchBridge>(m, "ControlDispatchBridge")
        .def("set_handler_active", &ControlDispatchBridge::setHandlerActive, nb::arg("active"))
        .def_prop_ro("is_handler_active", &ControlDispatchBridge::isHandlerActive)
        .def("wait_for_work", &ControlDispatchBridge::waitForWork, nb::arg("timeout_ms") = 10U,
            nb::call_guard<nb::gil_scoped_release>())
        .def("poll_unary_calls", &ControlDispatchBridge::pollUnaryCalls, nb::arg("max_items") = 64U)
        .def("poll_kv_stream_events", &ControlDispatchBridge::pollKvStreamEvents)
        .def(
            "complete_unary_call",
            [](ControlDispatchBridge& self, uint64_t callId, int32_t statusCode, std::string const& message,
                nb::bytes responseBytes)
            {
                std::string payload(responseBytes.c_str(), responseBytes.size());
                nb::gil_scoped_release release;
                return self.completeUnaryCall(callId, statusCode, message, std::move(payload));
            },
            nb::arg("call_id"), nb::arg("status_code"), nb::arg("message") = "",
            nb::arg("response_bytes") = nb::bytes(""))
        .def(
            "push_kv_event_batch",
            [](ControlDispatchBridge& self, uint64_t streamId, nb::bytes responseBytes)
            {
                std::string payload(responseBytes.c_str(), responseBytes.size());
                nb::gil_scoped_release release;
                return self.pushKvEventBatch(streamId, std::move(payload));
            },
            nb::arg("stream_id"), nb::arg("response_bytes"))
        .def(
            "finish_kv_stream",
            [](ControlDispatchBridge& self, uint64_t streamId, int32_t statusCode, std::string const& message)
            {
                nb::gil_scoped_release release;
                self.finishKvStream(streamId, statusCode, message);
            },
            nb::arg("stream_id"), nb::arg("status_code") = 0, nb::arg("message") = "")
        .def_prop_ro("active_kv_stream_count", &ControlDispatchBridge::activeKvStreamCount)
        .def_prop_ro("pending_unary_call_count", &ControlDispatchBridge::pendingUnaryCallCount);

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
                 [](nb::bytes capsBytes, nb::dict const& hmacKeysDict)
                 {
                     pbv1::Capabilities caps;
                     if (capsBytes.size() > 0U
                         && !caps.ParseFromArray(capsBytes.c_str(), static_cast<int>(capsBytes.size())))
                     {
                         throw std::invalid_argument("Malformed Capabilities protobuf bytes");
                     }
                     return ProtocolValidator(std::move(caps), parseHmacKeyDictPy(hmacKeysDict));
                 }),
            nb::arg("capabilities_bytes") = nb::bytes(""), nb::arg("hmac_keys") = nb::dict{})
        .def(
            "set_hmac_keys",
            [](ProtocolValidator& self, nb::dict const& hmacKeysDict)
            { self.setHmacKeys(parseHmacKeyDictPy(hmacKeysDict)); },
            nb::arg("hmac_keys"))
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
            "drain_outbox_into_buffer",
            [](FrameCoalescer& self, SessionOutbox& outbox) { self.drainOutboxIntoBuffer(outbox); }, nb::arg("outbox"))
        .def(
            "build_next_message",
            [](FrameCoalescer& self, SessionOutbox& outbox) { return self.buildNextMessage(outbox); },
            nb::arg("outbox"))
        .def(
            "collect_undelivered_done_handles",
            [](FrameCoalescer& self, SessionOutbox& outbox) { return self.collectUndeliveredDoneHandles(&outbox); },
            nb::arg("outbox"))
        .def("stats", &FrameCoalescer::stats, nb::arg("outbox"));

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
        .def_rw("max_concurrent_control_rpcs", &DirectServerConfig::maxConcurrentControlRpcs)
        .def_rw("control_rpc_timeout_ms", &DirectServerConfig::controlRpcTimeoutMs)
        .def_rw("session_blob_quota_bytes", &DirectServerConfig::sessionBlobQuotaBytes)
        .def_rw("host_blob_quota_bytes", &DirectServerConfig::hostBlobQuotaBytes)
        .def_rw("blob_ttl_ms", &DirectServerConfig::blobTtlMs)
        .def_rw("blob_fetch_chunk_bytes", &DirectServerConfig::blobFetchChunkBytes)
        .def_rw("max_receive_message_bytes", &DirectServerConfig::maxReceiveMessageBytes)
        .def_rw("max_send_message_bytes", &DirectServerConfig::maxSendMessageBytes)
        .def_rw("host_build", &DirectServerConfig::hostBuild);

    nb::class_<DirectGrpcServer>(m, "DirectGrpcServer")
        .def(nb::init<DirectServerConfig>(), nb::arg("config") = DirectServerConfig{})
        .def("start", &DirectGrpcServer::start, nb::call_guard<nb::gil_scoped_release>())
        .def("stop", &DirectGrpcServer::stop, nb::arg("grace_ms") = kDefaultStopGraceMs,
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("is_running", &DirectGrpcServer::isRunning)
        .def_prop_ro("bound_address", &DirectGrpcServer::boundAddress)
        .def_prop_ro("bound_port", &DirectGrpcServer::boundPort)
        .def_prop_ro("health_state", &DirectGrpcServer::healthState)
        .def("is_draining", &DirectGrpcServer::isDraining)
        .def("transceiver_health", &DirectGrpcServer::transceiverHealth)
        .def("set_health_state", &DirectGrpcServer::setHealthState, nb::arg("state"), nb::arg("detail") = "",
            nb::call_guard<nb::gil_scoped_release>())
        .def("enter_draining", &DirectGrpcServer::enterDraining, nb::arg("message") = "host draining",
            nb::call_guard<nb::gil_scoped_release>())
        .def("enter_dead", &DirectGrpcServer::enterDead, nb::arg("message") = "engine dead",
            nb::call_guard<nb::gil_scoped_release>())
        .def("cancel_all_sessions", &DirectGrpcServer::cancelAllSessions,
            nb::arg("reason") = static_cast<uint32_t>(pbv1::CANCEL_REASON_SHUTDOWN),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "update_capabilities_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            { self.updateCapabilitiesBytes(std::string_view(raw.c_str(), raw.size())); },
            nb::arg("capabilities_bytes"))
        .def(
            "update_disagg_hmac_keys",
            [](DirectGrpcServer& self, nb::dict const& hmacKeysDict)
            { self.updateDisaggHmacKeys(parseHmacKeyDictPy(hmacKeysDict)); },
            nb::arg("hmac_keys"))
        .def(
            "update_disagg_hmac_keys_and_capabilities_bytes",
            [](DirectGrpcServer& self, nb::dict const& hmacKeysDict, nb::bytes raw)
            {
                self.updateDisaggHmacKeysAndCapabilitiesBytes(
                    parseHmacKeyDictPy(hmacKeysDict), std::string_view(raw.c_str(), raw.size()));
            },
            nb::arg("hmac_keys"), nb::arg("capabilities_bytes"))
        .def(
            "update_load_info_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            { self.updateLoadInfoBytes(std::string(raw.c_str(), raw.size())); },
            nb::arg("payload"))
        .def(
            "update_kv_capacity_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            { self.updateKvCapacityBytes(std::string_view(raw.c_str(), raw.size())); },
            nb::arg("kv_capacity_bytes"))
        .def("set_startup_metrics", &DirectGrpcServer::setStartupMetrics, nb::arg("metrics_ms"))
        .def("set_transceiver_health", &DirectGrpcServer::setTransceiverHealth, nb::arg("enabled"), nb::arg("ok"),
            nb::arg("message") = "")
        .def(
            "take_request_digest",
            [](DirectGrpcServer& self, uint64_t sessionId, uint64_t handle) -> nb::bytes
            {
                auto const digest = self.takeRequestDigest(sessionId, handle);
                return digest.has_value() ? nb::bytes(reinterpret_cast<char const*>(digest->data()), digest->size())
                                          : nb::bytes("", 0);
            },
            nb::arg("session_id"), nb::arg("handle"))
        .def(
            "broadcast_lora_set_changed_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            {
                std::string payload(raw.c_str(), raw.size());
                nb::gil_scoped_release release;
                return self.broadcastLoraSetChangedBytes(payload);
            },
            nb::arg("lora_set_changed_bytes"))
        .def(
            "push_iteration_stats_bytes",
            [](DirectGrpcServer& self, nb::bytes raw)
            {
                std::string payload(raw.c_str(), raw.size());
                nb::gil_scoped_release release;
                return self.pushIterationStatsBytes(payload);
            },
            nb::arg("iteration_stats_bytes"))
        .def("ring_bridge", &DirectGrpcServer::ringBridge)
        .def("blob_store", &DirectGrpcServer::blobStore)
        .def("control_bridge", &DirectGrpcServer::controlBridge)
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
