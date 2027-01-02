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

#include "direct_grpc/blobStream.h"
#include "direct_grpc/byteBufferUtil.h"
#include "direct_grpc/disaggWire.h"
#include "engine/v1/control.pb.h"

#include <algorithm>
#include <atomic>
#include <iterator>
#include <limits>
#include <new>
#include <unordered_set>
#include <utility>

namespace tensorrt_llm::executor::direct_grpc
{

namespace pbv1 = ::trtllm::engine::v1;

namespace
{

constexpr std::string_view kBlobUploadMethod = "/trtllm.engine.v1.BlobService/UploadBlob";
constexpr std::string_view kBlobFetchMethod = "/trtllm.engine.v1.BlobService/FetchBlob";
constexpr std::string_view kBlobReleaseMethod = "/trtllm.engine.v1.BlobService/ReleaseBlobs";
constexpr uint32_t kMinFetchChunkBytes = 4096U;
constexpr size_t kMaxUploadHeaderBytes = 4096U;
constexpr size_t kMaxFetchRequestBytes = 4096U;
constexpr size_t kMaxInitialUploadReserveBytes = size_t{4U} << 20U;
constexpr size_t kUploadChunkFramingSlackBytes = 4096U;

template <typename T>
void subSat(T& value, T delta) noexcept
{
    value = (value >= delta) ? (value - delta) : T{0};
}

struct TrackedBlobPayload
{
    std::string bytes{};
    std::shared_ptr<std::atomic<uint64_t>> liveCounter{};
    uint64_t accountedSize = 0U;

    ~TrackedBlobPayload() noexcept
    {
        if (liveCounter != nullptr && accountedSize > 0U)
        {
            liveCounter->fetch_sub(accountedSize, std::memory_order_acq_rel);
        }
    }
};

} // namespace

NativeBlobStore::NativeBlobStore(BlobStoreConfig config)
    : mConfig(config)
    , mLiveMemoryBytes(std::make_shared<std::atomic<uint64_t>>(0U))
{
    mConfig.fetchChunkBytes = std::max(mConfig.fetchChunkBytes, kMinFetchChunkBytes);
}

bool NativeBlobStore::tryBeginOp(size_t& active, size_t limit) noexcept
{
    std::lock_guard<std::mutex> lock(mMu);
    if (mShuttingDown.load(std::memory_order_acquire) || (limit > 0U && active >= limit))
    {
        return false;
    }
    ++active;
    return true;
}

void NativeBlobStore::endOp(size_t& active) noexcept
{
    std::lock_guard<std::mutex> lock(mMu);
    subSat(active, size_t{1U});
}

void NativeBlobStore::debitSessionBytesLocked(uint64_t sessionId, uint64_t bytes) noexcept
{
    auto const sit = mSessionBytes.find(sessionId);
    if (sit == mSessionBytes.end())
    {
        return;
    }
    subSat(sit->second, bytes);
    if (sit->second == 0U)
    {
        mSessionBytes.erase(sit);
    }
}

NativeBlobStore::BlobMap::iterator NativeBlobStore::eraseBlobLocked(BlobMap::iterator it, bool isExpired)
{
    auto const& blob = it->second;
    uint64_t const sz = blob->data ? static_cast<uint64_t>(blob->data->size()) : 0U;
    subSat(mHostBytesUsed, sz);
    debitSessionBytesLocked(blob->sessionId, sz);
    ++(isExpired ? mExpiredCount : mReleasedCount);
    return mBlobs.erase(it);
}

template <typename Pred>
uint32_t NativeBlobStore::eraseBlobsIfLocked(Pred&& pred, bool isExpired)
{
    uint32_t erased = 0U;
    for (auto it = mBlobs.begin(); it != mBlobs.end();)
    {
        if (pred(*it->second))
        {
            it = eraseBlobLocked(it, isExpired);
            ++erased;
        }
        else
        {
            ++it;
        }
    }
    return erased;
}

uint32_t NativeBlobStore::sweepExpiredLocked(std::chrono::steady_clock::time_point now)
{
    return eraseBlobsIfLocked([now](StoredBlob const& b) { return b.expiresAt <= now; }, /*isExpired=*/true);
}

bool NativeBlobStore::tryReserveQuota(uint64_t sessionId, uint64_t bytes)
{
    std::lock_guard<std::mutex> lock(mMu);
    if (mShuttingDown.load(std::memory_order_acquire))
    {
        return false;
    }
    (void) sweepExpiredLocked(std::chrono::steady_clock::now());
    uint64_t const effHost = std::max(mHostBytesUsed, mLiveMemoryBytes->load(std::memory_order_acquire));
    auto const sit = mSessionBytes.find(sessionId);
    uint64_t const curSess = (sit != mSessionBytes.end()) ? sit->second : 0U;
    // Enforce maxBlobCount, host quota (including slow-reader live memory), and per-session quota (incl. session 0).
    bool const overCount = mConfig.maxBlobCount > 0U && mBlobs.size() + mReservedUploads >= mConfig.maxBlobCount;
    bool const overHost = mConfig.hostQuotaBytes > 0U
        && (bytes > mConfig.hostQuotaBytes || effHost > mConfig.hostQuotaBytes - bytes
            || mReservedBytes > mConfig.hostQuotaBytes - bytes - effHost);
    bool const overSess = mConfig.sessionQuotaBytes > 0U
        && (bytes > mConfig.sessionQuotaBytes || curSess > mConfig.sessionQuotaBytes - bytes);
    if (overCount || overHost || overSess)
    {
        return false;
    }
    if (bytes > 0U)
    {
        mSessionBytes[sessionId] = curSess + bytes;
    }
    mReservedBytes += bytes;
    ++mReservedUploads;
    return true;
}

void NativeBlobStore::cancelReservation(uint64_t sessionId, uint64_t bytes) noexcept
{
    std::lock_guard<std::mutex> lock(mMu);
    subSat(mReservedUploads, size_t{1U});
    subSat(mReservedBytes, bytes);
    debitSessionBytesLocked(sessionId, bytes);
}

std::shared_ptr<StoredBlob const> NativeBlobStore::commitReservedBlob(uint64_t sessionId, std::string payload,
    std::array<uint8_t, 32U> const& digest, std::optional<uint64_t> handle, uint32_t ttlMsOverride)
{
    uint64_t const sz = static_cast<uint64_t>(payload.size());
    uint32_t const ttlMs = (ttlMsOverride > 0U) ? ttlMsOverride : mConfig.defaultTtlMs;
    auto tracked = std::make_shared<TrackedBlobPayload>();
    tracked->bytes = std::move(payload);
    auto blob = std::make_shared<StoredBlob>(StoredBlob{
        .blobId = 0U,
        .sessionId = sessionId,
        .handle = handle,
        .data = std::shared_ptr<std::string const>(tracked, &tracked->bytes),
        .sha256Digest = digest,
        .expiresAt = std::chrono::steady_clock::now() + std::chrono::milliseconds(ttlMs),
    });

    std::lock_guard<std::mutex> lock(mMu);
    uint64_t bid = 0U;
    do
    {
        bid = randomNonZeroId64(~uint64_t{0U});
    } while (mBlobs.find(bid) != mBlobs.end());
    blob->blobId = bid;
    mBlobs.emplace(bid, blob);
    if (sz > 0U)
    {
        tracked->liveCounter = mLiveMemoryBytes;
        tracked->accountedSize = sz;
        mLiveMemoryBytes->fetch_add(sz, std::memory_order_acq_rel);
    }
    subSat(mReservedUploads, size_t{1U});
    subSat(mReservedBytes, sz);
    mHostBytesUsed += sz;
    return blob;
}

std::shared_ptr<StoredBlob const> NativeBlobStore::putBlob(
    uint64_t sessionId, std::string payload, std::optional<uint64_t> handle, uint32_t ttlMsOverride)
{
    uint64_t const sz = static_cast<uint64_t>(payload.size());
    if (!tryReserveQuota(sessionId, sz))
    {
        return nullptr;
    }
    auto const digest = sha256(payload);
    try
    {
        return commitReservedBlob(sessionId, std::move(payload), digest, handle, ttlMsOverride);
    }
    catch (...)
    {
        cancelReservation(sessionId, sz);
        throw;
    }
}

BlobLookupResult NativeBlobStore::getBlob(uint64_t requesterSessionId, uint64_t blobId)
{
    std::lock_guard<std::mutex> lock(mMu);
    (void) sweepExpiredLocked(std::chrono::steady_clock::now());
    auto const it = mBlobs.find(blobId);
    if (it == mBlobs.end())
    {
        return {.status = BlobLookupStatus::kNotFound, .blob = nullptr};
    }
    if (it->second->sessionId != 0U && it->second->sessionId != requesterSessionId)
    {
        return {.status = BlobLookupStatus::kPermissionDenied, .blob = nullptr};
    }
    return {.status = BlobLookupStatus::kOk, .blob = it->second};
}

uint32_t NativeBlobStore::releaseBlobs(
    uint64_t sessionId, std::vector<uint64_t> const& blobIds, std::vector<uint64_t> const& handles)
{
    std::lock_guard<std::mutex> lock(mMu);
    (void) sweepExpiredLocked(std::chrono::steady_clock::now());
    uint32_t released = 0U;
    for (uint64_t const bid : blobIds)
    {
        auto const it = mBlobs.find(bid);
        if (it != mBlobs.end() && it->second->sessionId == sessionId)
        {
            (void) eraseBlobLocked(it, /*isExpired=*/false);
            ++released;
        }
    }
    if (!handles.empty())
    {
        std::unordered_set<uint64_t> const handleSet(handles.begin(), handles.end());
        released += eraseBlobsIfLocked([sessionId, &handleSet](StoredBlob const& b)
            { return b.sessionId == sessionId && b.handle.has_value() && handleSet.count(*b.handle) > 0U; },
            /*isExpired=*/false);
    }
    if (!handles.empty() && handles.size() <= kMaxReleaseEventHandles)
    {
        while (!mReleaseEvents.empty()
            && (mReleaseEvents.size() >= kMaxReleaseEvents
                || mReleaseEventHandleCount + handles.size() > kMaxReleaseEventHandles))
        {
            mReleaseEventHandleCount -= mReleaseEvents.front().handles.size();
            mReleaseEvents.pop_front();
        }
        mReleaseEventHandleCount += handles.size();
        mReleaseEvents.push_back(BlobReleaseEvent{.sessionId = sessionId, .handles = handles});
    }
    return released;
}

uint32_t NativeBlobStore::releaseSession(uint64_t sessionId)
{
    if (sessionId == 0U)
    {
        return 0U;
    }
    std::lock_guard<std::mutex> lock(mMu);
    return eraseBlobsIfLocked([sessionId](StoredBlob const& b) { return b.sessionId == sessionId; },
        /*isExpired=*/false);
}

std::vector<BlobReleaseEvent> NativeBlobStore::pollReleaseEvents()
{
    std::lock_guard<std::mutex> lock(mMu);
    std::vector<BlobReleaseEvent> out(
        std::make_move_iterator(mReleaseEvents.begin()), std::make_move_iterator(mReleaseEvents.end()));
    mReleaseEvents.clear();
    mReleaseEventHandleCount = 0U;
    return out;
}

uint32_t NativeBlobStore::sweepExpired(std::chrono::steady_clock::time_point now)
{
    std::lock_guard<std::mutex> lock(mMu);
    return sweepExpiredLocked(now);
}

uint64_t NativeBlobStore::sessionBytesUsed(uint64_t sessionId) const
{
    std::lock_guard<std::mutex> lock(mMu);
    auto const it = mSessionBytes.find(sessionId);
    return (it != mSessionBytes.end()) ? it->second : 0U;
}

BlobStoreStats NativeBlobStore::stats() const
{
    std::lock_guard<std::mutex> lock(mMu);
    return BlobStoreStats{.hostBytesUsed = mHostBytesUsed,
        .hostQuotaBytes = mConfig.hostQuotaBytes,
        .sessionQuotaBytes = mConfig.sessionQuotaBytes,
        .reservedBytes = mReservedBytes,
        .blobCount = mBlobs.size(),
        .expiredCount = mExpiredCount,
        .releasedCount = mReleasedCount};
}

namespace
{

enum class BlobOpSlot : uint8_t
{
    kNone,
    kUpload,
    kFetch,
    kRelease,
};

template <typename Repeated>
std::vector<uint64_t> copyRepeatedU64(Repeated const& src)
{
    std::vector<uint64_t> out;
    out.reserve(static_cast<size_t>(src.size()));
    for (int i = 0; i < src.size(); ++i)
    {
        out.push_back(src.Get(i));
    }
    return out;
}

class BlobReactorBase : public grpc::ServerGenericBidiReactor
{
public:
    ~BlobReactorBase() override
    {
        if (mAcquiredSlot == BlobOpSlot::kUpload)
        {
            mStore->endUpload();
        }
        else if (mAcquiredSlot == BlobOpSlot::kFetch)
        {
            mStore->endFetch();
        }
        else if (mAcquiredSlot == BlobOpSlot::kRelease)
        {
            mStore->endRelease();
        }
    }

    void OnDone() override
    {
        delete this;
    }

protected:
    explicit BlobReactorBase(std::shared_ptr<NativeBlobStore> store)
        : mStore(std::move(store))
    {
    }

    virtual void onBeforeFinish() noexcept {}

    void startWithSlot(BlobOpSlot slot)
    {
        if (slot != BlobOpSlot::kNone)
        {
            if (mStore->isShuttingDown())
            {
                return finishOnce(grpc::StatusCode::UNAVAILABLE, "BlobService is shutting down");
            }
            bool const ok = (slot == BlobOpSlot::kUpload)
                ? mStore->tryBeginUpload()
                : ((slot == BlobOpSlot::kFetch) ? mStore->tryBeginFetch() : mStore->tryBeginRelease());
            if (!ok)
            {
                return finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many concurrent BlobService RPCs");
            }
            mAcquiredSlot = slot;
        }
        StartRead(&mReadBuf);
    }

    void finishOnce(grpc::StatusCode code, std::string msg)
    {
        onBeforeFinish();
        if (mFinished)
        {
            return;
        }
        mFinished = true;
        Finish(grpc::Status(code, std::move(msg)));
    }

    template <typename ProtoMsg>
    bool parseReadBuf(ProtoMsg& out, size_t maxBytes, char const* label)
    {
        if (maxBytes > 0U && mReadBuf.Length() > maxBytes)
        {
            mReadBuf.Clear();
            finishOnce(grpc::StatusCode::INVALID_ARGUMENT, std::string(label) + " exceeds maximum allowed size");
            return false;
        }
        try
        {
            std::string const raw = byteBufferToString(mReadBuf);
            mReadBuf.Clear();
            if (!out.ParseFromString(raw))
            {
                finishOnce(grpc::StatusCode::INVALID_ARGUMENT, std::string("Malformed ") + label + " protobuf");
                return false;
            }
            return true;
        }
        catch (std::bad_alloc const&)
        {
            mReadBuf.Clear();
            finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, std::string(label) + " host memory allocation failed");
            return false;
        }
    }

    template <typename ProtoMsg>
    bool readUnaryRequest(bool ok, ProtoMsg& out, size_t maxBytes, char const* label)
    {
        if (mFinished)
        {
            return false;
        }
        if (!ok)
        {
            mReadBuf.Clear();
            finishOnce(grpc::StatusCode::CANCELLED, std::string(label) + " read cancelled");
            return false;
        }
        return parseReadBuf(out, maxBytes, label);
    }

    template <typename ProtoMsg>
    void writeProto(ProtoMsg const& msg, bool finishOk)
    {
        std::string wire;
        msg.SerializeToString(&wire);
        mWriteBuf = stringToByteBuffer(wire);
        if (finishOk)
        {
            mFinished = true;
            StartWriteAndFinish(&mWriteBuf, grpc::WriteOptions{}, grpc::Status::OK);
        }
        else
        {
            StartWrite(&mWriteBuf);
        }
    }

    std::shared_ptr<NativeBlobStore> mStore;
    grpc::ByteBuffer mReadBuf;
    grpc::ByteBuffer mWriteBuf;
    BlobOpSlot mAcquiredSlot = BlobOpSlot::kNone;
    bool mFinished = false;
};

class BlobUploadReactor final : public BlobReactorBase
{
public:
    explicit BlobUploadReactor(std::shared_ptr<NativeBlobStore> store)
        : BlobReactorBase(std::move(store))
    {
        startWithSlot(BlobOpSlot::kUpload);
    }

    ~BlobUploadReactor() override
    {
        releaseReservation();
    }

    void OnReadDone(bool ok) override
    {
        if (mFinished)
        {
            return;
        }
        try
        {
            if (!ok)
            {
                return finalizeUpload();
            }
            uint64_t const rem = mExpectedSize - mReceivedBytes;
            size_t const maxMsgBytes = mGotHeader
                ? (static_cast<size_t>(
                       std::min<uint64_t>(rem, std::numeric_limits<size_t>::max() - kUploadChunkFramingSlackBytes))
                    + kUploadChunkFramingSlackBytes)
                : kMaxUploadHeaderBytes;
            pbv1::UploadBlobRequest req;
            if (!parseReadBuf(req, maxMsgBytes, "UploadBlobRequest"))
            {
                return;
            }
            if (!mGotHeader)
            {
                return handleHeader(req);
            }
            handleChunk(req, rem);
        }
        catch (std::bad_alloc const&)
        {
            finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "UploadBlob host memory allocation failed");
        }
    }

    void OnCancel() override
    {
        mCancelled.store(true, std::memory_order_release);
    }

private:
    void onBeforeFinish() noexcept override
    {
        releaseReservation();
    }

    void releaseReservation() noexcept
    {
        if (mReserved)
        {
            mStore->cancelReservation(mSessionId, mExpectedSize);
            mReserved = false;
        }
    }

    void finalizeUpload()
    {
        if (mCancelled.load(std::memory_order_acquire) || mStore->isShuttingDown())
        {
            return finishOnce(grpc::StatusCode::CANCELLED, "UploadBlob stream cancelled");
        }
        if (!mGotHeader)
        {
            return finishOnce(grpc::StatusCode::INVALID_ARGUMENT, "UploadBlob stream closed before UploadBlobHeader");
        }
        if (mReceivedBytes != mExpectedSize)
        {
            return finishOnce(
                grpc::StatusCode::INVALID_ARGUMENT, "UploadBlob stream truncated: received bytes != header.total_size");
        }
        auto const digest = mHasher.finalize();
        if (!mExpectedDigest.empty()
            && !constantTimeEqual(
                std::string_view(reinterpret_cast<char const*>(digest.data()), digest.size()), mExpectedDigest))
        {
            return finishOnce(grpc::StatusCode::DATA_LOSS, "UploadBlob SHA-256 digest mismatch");
        }
        auto const committed = mStore->commitReservedBlob(mSessionId, std::move(mBuffer), digest);
        mReserved = false;
        pbv1::UploadBlobResponse resp;
        auto* loc = resp.mutable_blob();
        loc->set_blob_id(committed->blobId);
        loc->set_size(committed->data->size());
        loc->set_digest(reinterpret_cast<char const*>(committed->sha256Digest.data()), committed->sha256Digest.size());
        writeProto(resp, /*finishOk=*/true);
    }

    void handleHeader(pbv1::UploadBlobRequest const& req)
    {
        if (req.payload_case() != pbv1::UploadBlobRequest::kHeader)
        {
            return finishOnce(
                grpc::StatusCode::INVALID_ARGUMENT, "First UploadBlobRequest message must be UploadBlobHeader");
        }
        auto const& hdr = req.header();
        if (!hdr.digest().empty() && hdr.digest().size() != 32U)
        {
            return finishOnce(grpc::StatusCode::INVALID_ARGUMENT, "UploadBlobHeader.digest must be empty or 32 bytes");
        }
        if (hdr.total_size() > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        {
            return finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "UploadBlob total_size exceeds host limits");
        }
        if (!mStore->tryReserveQuota(hdr.session_id(), hdr.total_size()))
        {
            return finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "Blob quota exceeded for session or host");
        }
        mGotHeader = true;
        mReserved = true;
        mSessionId = hdr.session_id();
        mExpectedSize = hdr.total_size();
        mExpectedDigest = hdr.digest();
        mBuffer.reserve(std::min<size_t>(static_cast<size_t>(mExpectedSize), kMaxInitialUploadReserveBytes));
        StartRead(&mReadBuf);
    }

    void handleChunk(pbv1::UploadBlobRequest const& req, uint64_t rem)
    {
        if (req.payload_case() != pbv1::UploadBlobRequest::kChunk)
        {
            return finishOnce(
                grpc::StatusCode::INVALID_ARGUMENT, "Subsequent UploadBlobRequest messages must be chunks");
        }
        auto const& chunk = req.chunk();
        if (chunk.empty())
        {
            return finishOnce(grpc::StatusCode::INVALID_ARGUMENT, "UploadBlob chunk must not be empty");
        }
        ++mChunkCount;
        if (mStore->config().maxUploadChunks > 0U && mChunkCount > mStore->config().maxUploadChunks)
        {
            return finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "UploadBlob exceeded maximum chunk count");
        }
        if (chunk.size() > rem)
        {
            return finishOnce(grpc::StatusCode::INVALID_ARGUMENT, "UploadBlob chunks exceed header.total_size");
        }
        mBuffer.append(chunk);
        mHasher.update(chunk);
        mReceivedBytes += chunk.size();
        StartRead(&mReadBuf);
    }

    std::atomic<bool> mCancelled{false};
    bool mGotHeader = false;
    bool mReserved = false;
    uint64_t mSessionId = 0U;
    uint64_t mExpectedSize = 0U;
    uint64_t mReceivedBytes = 0U;
    size_t mChunkCount = 0U;
    std::string mExpectedDigest{};
    std::string mBuffer{};
    Sha256Hasher mHasher{};
};

class BlobFetchReactor final : public BlobReactorBase
{
public:
    explicit BlobFetchReactor(std::shared_ptr<NativeBlobStore> store)
        : BlobReactorBase(std::move(store))
    {
        startWithSlot(BlobOpSlot::kFetch);
    }

    void OnReadDone(bool ok) override
    {
        pbv1::FetchBlobRequest req;
        if (!readUnaryRequest(ok, req, kMaxFetchRequestBytes, "FetchBlobRequest"))
        {
            return;
        }
        auto const lookup = mStore->getBlob(req.session_id(), req.blob_id());
        if (lookup.status != BlobLookupStatus::kOk)
        {
            bool const denied = (lookup.status == BlobLookupStatus::kPermissionDenied);
            return finishOnce(denied ? grpc::StatusCode::PERMISSION_DENIED : grpc::StatusCode::NOT_FOUND,
                denied ? "Blob belongs to another session" : "Blob not found or expired");
        }
        mBlob = lookup.blob;
        uint64_t const totalSize = static_cast<uint64_t>(mBlob->data->size());
        if (req.offset() > totalSize || req.length() > totalSize - req.offset())
        {
            return finishOnce(grpc::StatusCode::OUT_OF_RANGE, "FetchBlob offset/length exceeds blob size");
        }
        uint64_t const maxAvail = totalSize - req.offset();
        mOffset = static_cast<size_t>(req.offset());
        mEnd = mOffset + static_cast<size_t>((req.length() == 0U) ? maxAvail : req.length());
        mChunkSize = std::max<size_t>(1U, static_cast<size_t>(mStore->config().fetchChunkBytes));
        sendNextChunk();
    }

    void OnWriteDone(bool ok) override
    {
        if (mFinished)
        {
            return;
        }
        if (!ok)
        {
            return finishOnce(grpc::StatusCode::CANCELLED, "FetchBlob write failed");
        }
        sendNextChunk();
    }

private:
    void sendNextChunk()
    {
        size_t const take = std::min(mEnd - mOffset, mChunkSize);
        bool const isLast = (mOffset + take >= mEnd);
        try
        {
            pbv1::BlobChunk chunk;
            chunk.set_offset(static_cast<uint64_t>(mOffset));
            if (take > 0U)
            {
                std::string_view const slice(mBlob->data->data() + mOffset, take);
                mHasher.update(slice);
                chunk.set_data(slice.data(), slice.size());
            }
            chunk.set_eof(isLast);
            if (isLast)
            {
                auto const digest = mHasher.finalize();
                chunk.set_digest(reinterpret_cast<char const*>(digest.data()), digest.size());
            }
            mOffset += take;
            writeProto(chunk, isLast);
        }
        catch (std::bad_alloc const&)
        {
            finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "FetchBlob host memory allocation failed");
        }
    }

    std::shared_ptr<StoredBlob const> mBlob;
    size_t mOffset = 0U;
    size_t mEnd = 0U;
    size_t mChunkSize = 256U << 10U;
    Sha256Hasher mHasher{};
};

class BlobReleaseReactor final : public BlobReactorBase
{
public:
    explicit BlobReleaseReactor(std::shared_ptr<NativeBlobStore> store)
        : BlobReactorBase(std::move(store))
    {
        startWithSlot(BlobOpSlot::kRelease);
    }

    void OnReadDone(bool ok) override
    {
        pbv1::ReleaseBlobsRequest req;
        if (!readUnaryRequest(ok, req, mStore->config().maxReleaseRequestBytes, "ReleaseBlobsRequest"))
        {
            return;
        }
        size_t const maxIds = mStore->config().maxReleaseIdsPerRequest;
        if (static_cast<size_t>(req.blob_ids_size()) > maxIds || static_cast<size_t>(req.handles_size()) > maxIds)
        {
            return finishOnce(grpc::StatusCode::INVALID_ARGUMENT, "ReleaseBlobsRequest exceeds maximum item count");
        }
        try
        {
            auto const blobIds = copyRepeatedU64(req.blob_ids());
            auto const handles = copyRepeatedU64(req.handles());
            pbv1::ReleaseBlobsResponse resp;
            resp.set_released_count(mStore->releaseBlobs(req.session_id(), blobIds, handles));
            writeProto(resp, /*finishOk=*/true);
        }
        catch (std::bad_alloc const&)
        {
            finishOnce(grpc::StatusCode::RESOURCE_EXHAUSTED, "ReleaseBlobs host memory allocation failed");
        }
    }
};

} // namespace

grpc::ServerGenericBidiReactor* createBlobServiceReactor(
    std::string_view method, std::shared_ptr<NativeBlobStore> store)
{
    if (method == kBlobUploadMethod)
    {
        return new BlobUploadReactor(std::move(store));
    }
    if (method == kBlobFetchMethod)
    {
        return new BlobFetchReactor(std::move(store));
    }
    if (method == kBlobReleaseMethod)
    {
        return new BlobReleaseReactor(std::move(store));
    }
    return nullptr;
}

} // namespace tensorrt_llm::executor::direct_grpc
