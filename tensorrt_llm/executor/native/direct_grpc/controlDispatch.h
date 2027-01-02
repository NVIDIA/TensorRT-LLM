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

#include <grpcpp/generic/async_generic_service.h>
#include <grpcpp/grpcpp.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorrt_llm::executor::direct_grpc
{

//! One pending dynamic unary ControlService RPC waiting for Python DirectControlHandler.
struct ControlUnaryCall
{
    uint64_t callId = 0U;
    std::string method{};
    std::string requestBytes{};
    std::string peer{};
};

//! Kind of SubscribeKvEvents stream lifecycle event delivered to Python.
enum class KvStreamEventKind : uint8_t
{
    kOpened = 0,
    kClosed = 1
};

//! SubscribeKvEvents server-stream open/close notification.
struct KvStreamEvent
{
    KvStreamEventKind kind = KvStreamEventKind::kOpened;
    uint64_t streamId = 0U;
    bool hasFromEventId = false;
    uint64_t fromEventId = 0U;
};

//! Return true iff method is a dynamic unary ControlService RPC bridged via ControlDispatchBridge.
[[nodiscard]] bool isDynamicUnaryControlMethod(std::string_view method) noexcept;

//! Return true iff method is /trtllm.engine.v1.ControlService/SubscribeKvEvents.
[[nodiscard]] bool isSubscribeKvEventsMethod(std::string_view method) noexcept;

//! Non-blocking C++20 bridge between gRPC Callback threads and Python DirectControlHandler.
//! Keeps ControlService unary and SubscribeKvEvents RPCs off the SessionService hot path and
//! guarantees safe refcounted teardown under client cancellation or server shutdown.
class ControlDispatchBridge
{
public:
    static constexpr size_t kDefaultMaxPendingUnary = 1024U;
    static constexpr size_t kDefaultMaxKvQueuePerStream = 128U;
    static constexpr size_t kDefaultMaxKvEventStreams = 64U;
    static constexpr size_t kMaxDynamicControlRequestBytes = size_t{4U} << 20U;
    static constexpr size_t kMaxSubscribeKvRequestBytes = 4096U;
    static constexpr size_t kMaxKvStreamEvents = 1024U;

    explicit ControlDispatchBridge(size_t maxPendingUnary = kDefaultMaxPendingUnary,
        size_t maxKvQueuePerStream = kDefaultMaxKvQueuePerStream, size_t maxKvEventStreams = kDefaultMaxKvEventStreams);
    ~ControlDispatchBridge();

    ControlDispatchBridge(ControlDispatchBridge const&) = delete;
    ControlDispatchBridge& operator=(ControlDispatchBridge const&) = delete;

    //! Enable/disable Python handler attachment (when disabled, dynamic RPCs fail UNIMPLEMENTED).
    void setHandlerActive(bool active) noexcept
    {
        mHandlerActive.store(active, std::memory_order_release);
    }

    [[nodiscard]] bool isHandlerActive() const noexcept
    {
        return mHandlerActive.load(std::memory_order_acquire) && !mShutdown.load(std::memory_order_acquire);
    }

    //! Shutdown bridge, failing all pending unary RPCs and closing all active SubscribeKvEvents streams.
    void shutdown(std::string const& reason = "server shutting down");

    //! Create a gRPC callback reactor for a dynamic unary ControlService RPC or SubscribeKvEvents.
    [[nodiscard]] grpc::ServerGenericBidiReactor* createUnaryReactor(std::string method, std::string peer);
    [[nodiscard]] grpc::ServerGenericBidiReactor* createKvStreamReactor(grpc::GenericCallbackServerContext* ctx);

    //! Submit an already-read unary request (e.g. Health(probe=true)); returns {0, status} on rejection.
    using UnaryCompleteFn = std::function<void(grpc::Status, std::string)>;
    [[nodiscard]] std::pair<uint64_t, grpc::Status> submitDeferredUnary(
        std::string method, std::string requestBytes, std::string peer, UnaryCompleteFn onComplete);
    //! Cancel a deferred unary call previously submitted via submitDeferredUnary().
    void cancelDeferredUnary(uint64_t callId);
    //! Wait up to timeoutMs for new unary calls or KV stream events (call with GIL released).
    [[nodiscard]] bool waitForWork(uint32_t timeoutMs);
    //! Drain queued dynamic unary ControlService RPC tickets.
    [[nodiscard]] std::vector<ControlUnaryCall> pollUnaryCalls(size_t maxItems = 64U);
    //! Drain SubscribeKvEvents open/close lifecycle events.
    [[nodiscard]] std::vector<KvStreamEvent> pollKvStreamEvents();
    //! Complete one dynamic unary ControlService RPC with a gRPC status code, message, and response bytes.
    bool completeUnaryCall(uint64_t callId, int32_t grpcStatusCode, std::string message, std::string responseBytes);
    //! Push one serialized stats_pb2.KvEventBatch onto an active SubscribeKvEvents stream.
    bool pushKvEventBatch(uint64_t streamId, std::string serializedBatch);
    //! Finish an active SubscribeKvEvents stream with the given gRPC status.
    void finishKvStream(uint64_t streamId, int32_t grpcStatusCode = 0, std::string message = {});

    [[nodiscard]] size_t activeKvStreamCount() const;
    [[nodiscard]] size_t pendingUnaryCallCount() const;

private:
    struct UnaryRecord;
    struct KvStreamRecord;
    class DynamicUnaryReactor;
    class KvEventStreamReactor;

    [[nodiscard]] grpc::Status inactiveStatusLocked(std::string msg) const;
    [[nodiscard]] std::shared_ptr<KvStreamRecord> findKvStream(uint64_t streamId) const;
    [[nodiscard]] grpc::Status registerUnaryCall(std::shared_ptr<UnaryRecord> rec, ControlUnaryCall call);
    void unregisterUnaryCall(uint64_t callId, bool releaseReactorSlot = false, bool finishDeferred = false);
    void pushKvEventLocked(KvStreamEvent ev);
    void registerKvStream(std::shared_ptr<KvStreamRecord> rec, KvStreamEvent openEvent);
    void unregisterKvStream(uint64_t streamId, bool emitClose, bool releaseReactorSlot = false);

    size_t mMaxPendingUnary;
    size_t mMaxKvQueuePerStream;
    size_t mMaxKvEventStreams;
    std::atomic<bool> mHandlerActive{false};
    std::atomic<bool> mShutdown{false};
    std::atomic<uint64_t> mNextCallId{1U};
    std::atomic<uint64_t> mNextStreamId{1U};

    mutable std::mutex mMu;
    std::condition_variable mWorkCv;
    size_t mInflightUnaryReactors = 0U;
    size_t mInflightKvReactors = 0U;
    std::deque<ControlUnaryCall> mPendingCalls;
    std::unordered_map<uint64_t, std::shared_ptr<UnaryRecord>> mActiveCalls;
    std::deque<KvStreamEvent> mKvEvents;
    std::unordered_map<uint64_t, std::shared_ptr<KvStreamRecord>> mKvStreams;
};

} // namespace tensorrt_llm::executor::direct_grpc
