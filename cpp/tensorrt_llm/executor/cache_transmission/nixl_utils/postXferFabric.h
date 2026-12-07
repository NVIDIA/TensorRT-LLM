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

#include "tensorrt_llm/executor/transferAgent.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

namespace tensorrt_llm::executor::kv_cache
{

//! Per-agent opt-in 0-SM MNNVL Fabric batched D2D transport over cuMemcpyBatchAsync.
class PostXferFabricTransport final : public std::enable_shared_from_this<PostXferFabricTransport>
{
public:
    [[nodiscard]] static bool probeFabricSupport(int deviceId, std::string& failureReason);
    [[nodiscard]] static std::shared_ptr<PostXferFabricTransport> tryCreate(std::string agentName, int deviceId);

    ~PostXferFabricTransport() noexcept;
    PostXferFabricTransport(PostXferFabricTransport const&) = delete;
    PostXferFabricTransport& operator=(PostXferFabricTransport const&) = delete;

    void shutdown() noexcept;
    [[nodiscard]] std::string exportLocalRegions(VramRegionMap const& localRegions);
    [[nodiscard]] bool importRemoteRegions(
        std::string const& peerName, std::string const& blob, std::vector<VramRegionMeta> const& registeredRegions);
    void forgetPeer(std::string const& peerName);
    [[nodiscard]] bool hasPeer(std::string const& peerName) const;
    [[nodiscard]] bool canCoverRemoteDescs(std::string const& peerName, MemoryDescs const& memoryDescs) const;
    [[nodiscard]] std::unique_ptr<TransferStatus> trySubmitWrite(std::string const& peerName,
        TransferDescs const& srcDescs, TransferDescs const& dstDescs, VramRegionMap const& localRegions);

    [[nodiscard]] std::uint64_t getSubmitCount() const noexcept;
    [[nodiscard]] std::uint64_t getFallbackCount() const noexcept;
    [[nodiscard]] std::uint64_t getTotalBytes() const noexcept;
    void recordFallback() noexcept;

    [[nodiscard]] CUresult queryEvent(CUevent event) const noexcept;
    void returnEvent(CUevent event) noexcept;
    void retireInFlightEvent(CUevent event) noexcept;
    [[nodiscard]] bool isShutdown() const noexcept;

private:
    struct PeerTable;

    PostXferFabricTransport(
        std::string agentName, int deviceId, CUdevice cuDevice, CUcontext cuContext, CUstream copyStream);
    void erasePeerLocked(std::string const& peerName) noexcept;
    void reapRetiredEventsLocked() noexcept;
    void recycleEventLocked(CUevent event) noexcept;

    std::string mAgentName;
    int mDeviceId{0};
    CUdevice mCuDevice{0};
    CUcontext mCuContext{nullptr};
    CUstream mCopyStream{nullptr};
    mutable std::shared_mutex mStateMutex;
    std::atomic<bool> mShutdown{false};
    mutable std::mutex mStreamMutex;
    std::vector<CUevent> mAllEvents;
    std::vector<CUevent> mFreeEvents;
    std::vector<CUevent> mPendingReapEvents;
    std::unique_ptr<PeerTable> mPeers;
    std::atomic<std::uint64_t> mSubmitCount{0};
    std::atomic<std::uint64_t> mFallbackCount{0};
    std::atomic<std::uint64_t> mTotalBytes{0};
};

} // namespace tensorrt_llm::executor::kv_cache
