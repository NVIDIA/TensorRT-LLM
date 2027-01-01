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

#include "direct_grpc/blobStream.h"
#include "direct_grpc/controlDispatch.h"
#include "direct_grpc/disaggWire.h"
#include "direct_grpc/frameCoalescer.h"
#include "direct_grpc/protocolValidator.h"
#include "direct_grpc/ringBridge.h"
#include "engine/v1/control.pb.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(TRTLLM_DIRECT_ENGINE_SERVICE_NO_NANOBIND)
#include <nanobind/nanobind.h>
#endif

namespace grpc
{
class Server;
} // namespace grpc

namespace tensorrt_llm::executor::direct_grpc
{

//! Check whether an endpoint targets UDS or loopback TCP (allowed by default for plaintext grpc++_unsecure).
[[nodiscard]] bool isLoopbackOrUdsEndpoint(std::string_view endpoint);

//! Server lifecycle / health state matching trtllm.engine.v1.HealthState.
enum class ServerHealthState : int32_t
{
    kUnspecified = 0,
    kStarting = 1,
    kServing = 2,
    kDegraded = 3,
    kNotServing = 4,
    kDead = 5
};

//! Kind of session lifecycle event delivered from C++ Layer 1 to Python Layer 2.
enum class SessionEventKind : uint8_t
{
    kOpened = 0,
    kClosed = 1
};

//! Session lifecycle event polled by Python DirectRuntime.
struct SessionEvent
{
    SessionEventKind kind = SessionEventKind::kOpened;
    uint64_t sessionId = 0U;
    std::string frontendLabel{};
    std::string closeReason{};
    bool wantIterationStats = false;
    uint64_t consumedFrameSeq = 0U;
    std::vector<uint64_t> undeliveredDoneHandles{};
};

//! Default ring and session backpressure parameters for DirectServerConfig (single source of truth).
constexpr size_t kDefaultServerRingCapacity = 8192U;
constexpr uint64_t kDefaultSessionSoftUnconsumedBytes = uint64_t{16U} << 20U;
constexpr uint64_t kDefaultSessionHardUnconsumedBytes = uint64_t{64U} << 20U;
constexpr uint32_t kDefaultStopGraceMs = 2000U;

//! Runtime configuration for DirectGrpcServer.
struct DirectServerConfig
{
    std::string bindAddress = "127.0.0.1:0"; //!< UDS ("unix:///...") or TCP ("host:port").
    bool allowNonLoopbackTcp = false;        //!< Must be explicitly true to bind non-loopback plaintext TCP.
    size_t ingressRingCapacity = kDefaultServerRingCapacity;
    size_t egressRingCapacity = kDefaultServerRingCapacity;
    uint32_t maxRowsPerFrame = 256U;
    uint64_t maxFrameBytes = uint64_t{4U} << 20U;
    uint32_t maxInflightRequests = 4096U;
    uint32_t maxSubmitBatch = 256U;
    uint64_t maxSubmitBytes = uint64_t{16U} << 20U;
    uint64_t maxRequestBytes = uint64_t{8U} << 20U;
    uint64_t maxInlineTensorBytes = uint64_t{256U} << 10U;
    uint32_t progressIntervalFrames = 8U;
    uint32_t progressIntervalMs = 250U;
    uint32_t mergeUnconsumedFrames = 16U;
    uint64_t mergeUnconsumedBytes = uint64_t{1U} << 20U;
    uint64_t sessionSoftUnconsumedBytes = kDefaultSessionSoftUnconsumedBytes;
    uint64_t sessionHardUnconsumedBytes = kDefaultSessionHardUnconsumedBytes;
    uint32_t sessionStallTimeoutMs = 30000U;
    uint32_t sessionHandshakeTimeoutMs = 10000U;
    uint32_t maxSessions = 256U;
    uint32_t maxConcurrentControlRpcs = 64U;
    uint32_t controlRpcTimeoutMs = 5000U;
    uint64_t sessionBlobQuotaBytes = uint64_t{64U} << 20U;
    uint64_t hostBlobQuotaBytes = uint64_t{512U} << 20U;
    uint32_t blobTtlMs = 300000U;
    uint32_t blobFetchChunkBytes = uint32_t{256U} << 10U;
    uint64_t maxReceiveMessageBytes = uint64_t{64U} << 20U;
    uint64_t maxSendMessageBytes = uint64_t{64U} << 20U;
    std::string hostBuild{};
};

//! Zero-GIL C++20 gRPC server implementing SessionService.Stream, built-in grpc.health.v1,
//! and atomic-snapshot ControlService.{Health,GetInfo,GetLoad,GetKvCapacity}.
class DirectGrpcServer
{
public:
    explicit DirectGrpcServer(DirectServerConfig config = {});
    ~DirectGrpcServer();

    DirectGrpcServer(DirectGrpcServer const&) = delete;
    DirectGrpcServer& operator=(DirectGrpcServer const&) = delete;

    //! Bind the configured UDS or TCP endpoint and start serving callbacks (0% GIL).
    void start();

    //! Idempotently stop the server, gracefully close accepted sessions, and join background threads.
    void stop(uint32_t graceMs = kDefaultStopGraceMs);

    [[nodiscard]] bool isRunning() const noexcept;
    [[nodiscard]] std::string boundAddress() const;
    [[nodiscard]] int boundPort() const noexcept;

    //! Health & lifecycle state management (atomically reflected in grpc.health.v1 and ControlService.Health).
    [[nodiscard]] ServerHealthState healthState() const noexcept;
    [[nodiscard]] bool isDraining() const noexcept;
    [[nodiscard]] std::tuple<bool, bool, std::string> transceiverHealth() const;
    void setHealthState(ServerHealthState state, std::string detail = {});
    void enterDraining(std::string message = "host draining");
    void enterDead(std::string message = "engine dead");

    //! Queue cancellation events for every active handle across all accepted sessions.
    size_t cancelAllSessions(uint32_t reason = static_cast<uint32_t>(::trtllm::engine::v1::CANCEL_REASON_SHUTDOWN));

    //! Update zero-GIL snapshots published by ControlService and SessionAccepted.
    void updateCapabilities(::trtllm::engine::v1::Capabilities capabilities);
    void updateCapabilitiesBytes(std::string_view serializedCapabilities);
    void updateDisaggHmacKeys(HmacKeyMap hmacKeys);
    void updateDisaggHmacKeysAndCapabilitiesBytes(HmacKeyMap hmacKeys, std::string_view serializedCapabilities);
    void updateLoadInfoBytes(std::string const& payload);
    void updateKvCapacityBytes(std::string_view serializedKvCapacity);
    void setStartupMetrics(std::unordered_map<std::string, double> metricsMs);
    void setTransceiverHealth(bool enabled, bool ok, std::string message = {});

    //! Retrieve and remove a cached 32-byte v1 request_digest precomputed during SubmitBatch admission.
    [[nodiscard]] std::optional<std::array<uint8_t, 32U>> takeRequestDigest(uint64_t sessionId, uint64_t handle);

    //! Broadcast a non-barrier LoraSetChanged delta to every active accepted session.
    size_t broadcastLoraSetChangedBytes(std::string_view serializedLoraSetChanged);

    //! Push an IterationStats message to the earliest-opened session requesting stats pushes.
    //! Returns the target session_id, or 0 if no active session requested iteration stats.
    uint64_t pushIterationStatsBytes(std::string_view serializedIterationStats);

    //! Shared MPSC ingress ring fed by C++20 gRPC callbacks and drained by Python DirectRuntime.
    [[nodiscard]] std::shared_ptr<RingBridge> ringBridge() const noexcept;

    //! Thread-safe zero-GIL blob store serving BlobService RPCs and Python blob integration.
    [[nodiscard]] std::shared_ptr<NativeBlobStore> blobStore() const noexcept;

    //! Non-blocking bridge serving dynamic ControlService unary RPCs and SubscribeKvEvents streams.
    [[nodiscard]] std::shared_ptr<ControlDispatchBridge> controlBridge() const noexcept;

    //! Poll pending session open/close lifecycle events for Python DirectRuntime.
    [[nodiscard]] std::vector<SessionEvent> pollSessionEvents();

    //! Poll validated per-handle cancel items (lossless even when RingBridge is full).
    [[nodiscard]] std::vector<IngressItem> pollCancelEvents();

    //! Look up the per-session SPSC outbox (returns nullptr if session is closed/unknown).
    [[nodiscard]] std::shared_ptr<SessionOutbox> getSessionOutbox(uint64_t sessionId) const;

    //! Drain SessionOutbox on the caller's thread, build the next columnar Frame, and issue StartWrite (0% GIL).
    void notifySessionEgress(uint64_t sessionId);

    //! Force-close a specific session with UNAVAILABLE and the given reason without affecting other sessions.
    void closeSessionSlowConsumer(uint64_t sessionId, std::string reason);

    //! Non-blocking eventfd signalled on new ingress items or session lifecycle events (-1 if unavailable).
    [[nodiscard]] int ingressEventFd() const noexcept;
    void ackIngressEvent() noexcept;

    [[nodiscard]] size_t activeSessionCount() const;
    [[nodiscard]] uint64_t totalInflightHandles() const noexcept;

private:
    class GenericServiceImpl;
    class UnaryControlReactor;
    class SessionBidiReactor;
    struct ControlRpcRecord;
    struct SessionRecord;

    void applyBuiltInHealthState();
    ServerHealthState transitionHealthStateLocked(
        ServerHealthState desiredState, std::string detail, std::optional<bool> drainingOverride = std::nullopt);
    void broadcastNotice(
        ::trtllm::engine::v1::SessionNoticeKind kind, std::string const& message, bool closeAfterNotice);
    void pushSessionEvent(SessionEvent event);
    void pushCancelEvents(std::vector<IngressItem> events);
    void signalIngressEvent() noexcept;
    void watchdogLoop();
    [[nodiscard]] bool tryRegisterSession(std::shared_ptr<SessionRecord> rec);
    void unregisterSession(uint64_t sessionId, std::string const& closeReason, uint64_t consumedFrameSeq = 0U,
        std::vector<uint64_t> undeliveredDoneHandles = {});
    [[nodiscard]] std::vector<std::shared_ptr<SessionRecord>> snapshotSessions() const;
    [[nodiscard]] std::shared_ptr<SessionRecord> findSession(uint64_t sessionId) const;
    ::trtllm::engine::v1::SessionLimits buildSessionLimits() const;

    DirectServerConfig mConfig;
    std::shared_ptr<RingBridge> mRingBridge;
    std::shared_ptr<NativeBlobStore> mBlobStore;
    std::shared_ptr<ControlDispatchBridge> mControlBridge;
    std::unique_ptr<GenericServiceImpl> mGenericService;
    std::unique_ptr<::grpc::Server> mServer;

    mutable std::mutex mLifecycleMu;
    std::condition_variable mStopCv;
    bool mRunning = false;
    bool mStopping = false;
    bool mStopped = false;
    std::string mBoundAddress;
    std::string mBoundUdsPath;
    uint64_t mBoundUdsDev = 0U;
    uint64_t mBoundUdsIno = 0U;
    bool mHasBoundUdsIdentity = false;
    int mBoundPort = 0;
    std::atomic<uint64_t> mStartedAtUnixMs{0U};

    std::atomic<int32_t> mHealthState{static_cast<int32_t>(ServerHealthState::kStarting)};
    std::atomic<bool> mDraining{false};
    std::atomic<uint64_t> mNextSessionOpenSeq{1U};
    std::atomic<uint64_t> mTotalInflight{0U};

    mutable std::mutex mControlMu;
    std::unordered_set<std::shared_ptr<ControlRpcRecord>> mActiveControlRpcs;

    mutable std::mutex mSnapshotMu;
    std::shared_ptr<ProtocolValidator const> mValidator;
    HmacKeyMap mHmacKeys{};
    std::string mHealthDetail{"initializing"};
    bool mTransceiverEnabled = false;
    bool mTransceiverOk = true;
    std::string mTransceiverMessage{};
    std::unordered_map<std::string, double> mStartupMetricsMs{};
    ::trtllm::engine::v1::LoadInfo mLoadInfo{};
    ::trtllm::engine::v1::KvCapacityResponse mKvCapacity{};

    mutable std::mutex mSessionsMu;
    std::unordered_map<uint64_t, std::shared_ptr<SessionRecord>> mSessions;

    // Lock order: always acquire mRecord->mu before mDigestsMu (never reverse).
    mutable std::mutex mDigestsMu;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, std::array<uint8_t, 32U>>> mPendingRequestDigests;

    std::mutex mEventsMu;
    std::deque<SessionEvent> mSessionEvents;

    std::mutex mCancelsMu;
    std::deque<IngressItem> mCancelEvents;

    int mIngressEventFd = -1;

    std::mutex mWatchdogMu;
    std::condition_variable mWatchdogCv;
    bool mWatchdogStop = false;
    std::thread mWatchdogThread;
};

} // namespace tensorrt_llm::executor::direct_grpc

#if !defined(TRTLLM_DIRECT_ENGINE_SERVICE_NO_NANOBIND)
namespace tensorrt_llm::nanobind::direct_grpc_service
{
//! Register the tensorrt_llm.bindings.internal._direct_engine_service nanobind submodule.
void initDirectEngineServiceBindings(::nanobind::module_& m);
} // namespace tensorrt_llm::nanobind::direct_grpc_service
#endif
