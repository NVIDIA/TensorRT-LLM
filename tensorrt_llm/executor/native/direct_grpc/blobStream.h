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

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::executor::direct_grpc
{

//! Configuration for NativeBlobStore quotas, TTL, concurrency, and streaming chunk size.
struct BlobStoreConfig
{
    uint64_t sessionQuotaBytes = uint64_t{64U} << 20U;
    uint64_t hostQuotaBytes = uint64_t{512U} << 20U;
    uint32_t defaultTtlMs = 300000U;
    uint32_t fetchChunkBytes = uint32_t{256U} << 10U;
    size_t maxBlobCount = 4096U;
    size_t maxConcurrentUploads = 64U;
    size_t maxConcurrentFetches = 64U;
    size_t maxConcurrentReleases = 64U;
    size_t maxUploadChunks = 4096U;
    size_t maxReleaseIdsPerRequest = 4096U;
    size_t maxReleaseRequestBytes = size_t{1U} << 20U;
};

//! Cross-boundary release event pushed when ReleaseBlobs runs so Layer 2 can free SHM/CUDA IPC handles.
struct BlobReleaseEvent
{
    uint64_t sessionId = 0U;
    std::vector<uint64_t> blobIds{};
    std::vector<uint64_t> handles{};
};

//! Independent memory accounting snapshot for NativeBlobStore.
struct BlobStoreStats
{
    uint64_t hostBytesUsed = 0U;
    uint64_t hostQuotaBytes = 0U;
    uint64_t sessionQuotaBytes = 0U;
    uint64_t reservedBytes = 0U;
    size_t blobCount = 0U;
    uint64_t expiredCount = 0U;
    uint64_t releasedCount = 0U;
};

//! Metadata and immutable payload of one stored blob.
struct StoredBlob
{
    uint64_t blobId = 0U;
    uint64_t sessionId = 0U;
    std::optional<uint64_t> handle{};
    std::shared_ptr<std::string const> data{};
    std::array<uint8_t, 32U> sha256Digest{};
    std::chrono::steady_clock::time_point expiresAt{};
};

//! Outcome of looking up a blob with owner verification.
enum class BlobLookupStatus : uint8_t
{
    kOk = 0,
    kNotFound = 1,
    kPermissionDenied = 2
};

struct BlobLookupResult
{
    BlobLookupStatus status = BlobLookupStatus::kNotFound;
    std::shared_ptr<StoredBlob const> blob{};
};

//! Thread-safe zero-GIL C++20 blob store with per-session/host byte quotas, TTL, and owner checks.
//! Blobs live until explicit ReleaseBlobs, owning session close, or TTL expiration (never purged on REQUEST_DONE).
class NativeBlobStore
{
public:
    static constexpr size_t kMaxReleaseEvents = 4096U;
    static constexpr size_t kMaxReleaseEventHandles = 65536U;

    explicit NativeBlobStore(BlobStoreConfig config = {});

    void shutdown() noexcept
    {
        mShuttingDown.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool isShuttingDown() const noexcept
    {
        return mShuttingDown.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool tryBeginUpload() noexcept
    {
        return tryBeginOp(mActiveUploads, mConfig.maxConcurrentUploads);
    }

    void endUpload() noexcept
    {
        endOp(mActiveUploads);
    }

    [[nodiscard]] bool tryBeginFetch() noexcept
    {
        return tryBeginOp(mActiveFetches, mConfig.maxConcurrentFetches);
    }

    void endFetch() noexcept
    {
        endOp(mActiveFetches);
    }

    [[nodiscard]] bool tryBeginRelease() noexcept
    {
        return tryBeginOp(mActiveReleases, mConfig.maxConcurrentReleases);
    }

    void endRelease() noexcept
    {
        endOp(mActiveReleases);
    }

    //! Reserve quota bytes up front before streaming chunks; returns false if quota exceeded.
    [[nodiscard]] bool tryReserveQuota(uint64_t sessionId, uint64_t bytes);
    //! Release previously reserved quota bytes on upload abort/disconnect.
    void cancelReservation(uint64_t sessionId, uint64_t bytes) noexcept;
    //! Commit a blob whose bytes were already reserved via tryReserveQuota.
    [[nodiscard]] std::shared_ptr<StoredBlob const> commitReservedBlob(uint64_t sessionId, std::string payload,
        std::array<uint8_t, 32U> const& digest, std::optional<uint64_t> handle = std::nullopt,
        uint32_t ttlMsOverride = 0U);
    //! Atomically reserve quota and store a blob (returns nullptr if quota exceeded).
    [[nodiscard]] std::shared_ptr<StoredBlob const> putBlob(uint64_t sessionId, std::string payload,
        std::optional<uint64_t> handle = std::nullopt, uint32_t ttlMsOverride = 0U);
    //! Look up blob with owner check (requesterSessionId must match owner, or owner == 0).
    [[nodiscard]] BlobLookupResult getBlob(uint64_t requesterSessionId, uint64_t blobId);
    //! Idempotently release blobs owned by sessionId matching blobIds and/or request handles.
    uint32_t releaseBlobs(
        uint64_t sessionId, std::vector<uint64_t> const& blobIds, std::vector<uint64_t> const& handles);
    //! Release all blobs owned by sessionId (called when a generation session closes).
    uint32_t releaseSession(uint64_t sessionId);
    //! Sweep expired blobs based on current monotonic clock; returns count reclaimed.
    uint32_t sweepExpired(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());
    //! Drain bounded ReleaseBlobs notifications for Python-side SHM / CUDA IPC cleanup.
    [[nodiscard]] std::vector<BlobReleaseEvent> pollReleaseEvents();

    [[nodiscard]] uint64_t sessionBytesUsed(uint64_t sessionId) const;
    [[nodiscard]] BlobStoreStats stats() const;

    [[nodiscard]] BlobStoreConfig const& config() const noexcept
    {
        return mConfig;
    }

private:
    using BlobMap = std::unordered_map<uint64_t, std::shared_ptr<StoredBlob>>;

    [[nodiscard]] bool tryBeginOp(size_t& active, size_t limit) noexcept;
    void endOp(size_t& active) noexcept;
    void debitSessionBytesLocked(uint64_t sessionId, uint64_t bytes) noexcept;
    template <typename Pred>
    uint32_t eraseBlobsIfLocked(Pred&& pred, bool isExpired);
    uint32_t sweepExpiredLocked(std::chrono::steady_clock::time_point now);
    BlobMap::iterator eraseBlobLocked(BlobMap::iterator it, bool isExpired);

    BlobStoreConfig mConfig;
    mutable std::mutex mMu;
    std::atomic<bool> mShuttingDown{false};
    uint64_t mHostBytesUsed = 0U;
    uint64_t mReservedBytes = 0U;
    size_t mReservedUploads = 0U;
    size_t mActiveUploads = 0U;
    size_t mActiveFetches = 0U;
    size_t mActiveReleases = 0U;
    size_t mReleaseEventHandleCount = 0U;
    uint64_t mExpiredCount = 0U;
    uint64_t mReleasedCount = 0U;
    std::shared_ptr<std::atomic<uint64_t>> mLiveMemoryBytes;
    std::unordered_map<uint64_t, uint64_t> mSessionBytes;
    BlobMap mBlobs;
    std::deque<BlobReleaseEvent> mReleaseEvents;
};

//! Create a C++20 gRPC callback reactor for BlobService/{UploadBlob,FetchBlob,ReleaseBlobs}.
//! Returns nullptr if method is not a BlobService RPC.
[[nodiscard]] grpc::ServerGenericBidiReactor* createBlobServiceReactor(
    std::string_view method, std::shared_ptr<NativeBlobStore> store);

} // namespace tensorrt_llm::executor::direct_grpc
