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

#include "kv_cache_manager_v2/utils/diskIoCore.h"
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <unistd.h>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

constexpr auto kRequiredWriteMaxWait = std::chrono::milliseconds(10);
constexpr auto kBackgroundWriteMaxWait = std::chrono::milliseconds(100);

std::atomic<uint64_t> sInjectedWriteFailures{0};

template <typename Func>
bool loopedReadWrite(Func&& func, ssize_t size) noexcept
{
    ssize_t count = 0;
    while (count < size)
    {
        ssize_t const bytes = func(count);
        if (bytes <= 0)
        {
            if (bytes < 0 && errno == EINTR)
            {
                continue;
            }
            int const err = bytes < 0 ? errno : EIO;
            TLLM_LOG_ERROR("Disk read/write failed: %s\n", std::strerror(err));
            errno = err;
            return false;
        }
        count += bytes;
    }
    assert(count == size);
    return true;
}

} // namespace

size_t parseDiskIoMaxWriteThreads(char const* env, bool* valid) noexcept
{
    if (env == nullptr || env[0] == '\0')
    {
        if (valid != nullptr)
        {
            *valid = true;
        }
        return 0;
    }
    size_t const len = std::strlen(env);
    for (size_t i = 0; i < len; ++i)
    {
        if (env[i] < '0' || env[i] > '9')
        {
            if (valid != nullptr)
            {
                *valid = false;
            }
            return 0;
        }
    }
    size_t parsed = 0;
    auto const [ptr, ec] = std::from_chars(env, env + len, parsed);
    if (ec != std::errc{} || ptr != env + len)
    {
        if (valid != nullptr)
        {
            *valid = false;
        }
        return 0;
    }
    if (valid != nullptr)
    {
        *valid = true;
    }
    return parsed;
}

size_t parseDiskIoMaxWriteThreadsEnv() noexcept
{
    char const* const env = std::getenv(kDiskIoMaxWriteThreadsEnvVar);
    bool valid = true;
    size_t const parsed = parseDiskIoMaxWriteThreads(env, &valid);
    if (!valid)
    {
        TLLM_LOG_WARNING("[kvCacheManagerV2Utils] ignoring invalid %s='%s'; disk writers remain uncapped",
            kDiskIoMaxWriteThreadsEnvVar, env);
        return 0;
    }
    return parsed;
}

bool diskWriteAll(int fd, ssize_t pos, void const* data, ssize_t size) noexcept
{
    return loopedReadWrite([=](ssize_t finished)
        { return ::pwrite(fd, static_cast<std::byte const*>(data) + finished, size - finished, pos + finished); },
        size);
}

bool diskReadAll(int fd, ssize_t pos, void* data, ssize_t size) noexcept
{
    return loopedReadWrite([=](ssize_t finished)
        { return ::pread(fd, static_cast<std::byte*>(data) + finished, size - finished, pos + finished); },
        size);
}

void setInjectedDiskWriteFailures(uint64_t count) noexcept
{
    sInjectedWriteFailures.store(count, std::memory_order_relaxed);
}

bool takeInjectedDiskWriteFailure() noexcept
{
    uint64_t remaining = sInjectedWriteFailures.load(std::memory_order_relaxed);
    while (remaining > 0)
    {
        if (sInjectedWriteFailures.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed))
        {
            return true;
        }
    }
    return false;
}

DiskIoTransfer::~DiskIoTransfer()
{
    if (onDestroy)
    {
        onDestroy(*this);
    }
}

size_t DiskIoTransfer::numTasks() const noexcept
{
    return isRead ? reads.size() : writes.size();
}

bool DiskIoTransfer::runPiece(size_t task, ssize_t offset, ssize_t length) noexcept
{
    if (isRead)
    {
        auto const& t = reads[task];
        return diskReadAll(t.fd, t.pos + offset, static_cast<std::byte*>(t.dst) + offset, length);
    }
    auto const& t = writes[task];
    bool const pieceOk = !takeInjectedDiskWriteFailure()
        && diskWriteAll(t.fd, t.pos + offset, static_cast<std::byte const*>(t.src) + offset, length);
    if (!pieceOk && onWriteFailed)
    {
        onWriteFailed(t.fd, t.pos);
    }
    return pieceOk;
}

bool DiskIoTransfer::runPieceUnlessFailed(size_t task, ssize_t offset, ssize_t length) noexcept
{
    if (ok.load(std::memory_order_acquire))
    {
        return runPiece(task, offset, length);
    }
    if (!isRead && onWriteFailed)
    {
        onWriteFailed(writes[task].fd, writes[task].pos);
    }
    return false;
}

void DiskIoTransfer::finish() noexcept
{
    if (!ok.load(std::memory_order_acquire))
    {
        TLLM_LOG_ERROR(isRead ? "[kvCacheManagerV2Utils] async disk-to-host copy failed.\n"
                              : "[kvCacheManagerV2Utils] async host-to-disk copy failed.\n");
    }
    if (onComplete)
    {
        onComplete(*this);
    }
    completed.store(true, std::memory_order_release);
    completed.notify_all();
}

void DiskIoTransfer::wait() const noexcept
{
    while (!completed.load(std::memory_order_acquire))
    {
        completed.wait(false, std::memory_order_acquire);
    }
}

DiskIoPoolCore::DiskIoPoolCore(ssize_t chunkBytes) noexcept
    : mChunkBytes(chunkBytes > 0 ? chunkBytes : kDefaultDiskIoChunkBytes)
{
}

DiskIoPoolCore::~DiskIoPoolCore()
{
    stop();
}

size_t DiskIoPoolCore::normalizeMaxWriters(size_t maxWriters) noexcept
{
    return maxWriters == 0 ? kUnlimitedWriters : maxWriters;
}

size_t DiskIoPoolCore::reportMaxWriters(size_t maxWriters) noexcept
{
    return maxWriters == kUnlimitedWriters ? 0 : maxWriters;
}

size_t DiskIoPoolCore::start(size_t numThreads, size_t maxWriters, bool detach) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    if (mThreads != 0)
    {
        return mThreads;
    }
    mDetached = detach;
    mStopping = false;
    mMaxWriters = normalizeMaxWriters(maxWriters);
    size_t started = 0;
    try
    {
        if (!detach)
        {
            mWorkers.reserve(numThreads);
        }
        for (; started < numThreads; ++started)
        {
            std::thread worker([this] { runWorker(); });
            if (detach)
            {
                worker.detach();
            }
            else
            {
                mWorkers.push_back(std::move(worker));
            }
        }
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING(
            "[kvCacheManagerV2Utils] started %zu of %zu disk I/O threads: %s", started, numThreads, e.what());
    }
    mThreads = started;
    return started;
}

void DiskIoPoolCore::stop() noexcept
{
    std::vector<std::thread> workers;
    {
        std::unique_lock<std::mutex> lock(mMutex);
        if (mDetached || mWorkers.empty())
        {
            return;
        }
        mBackgroundDelay = std::chrono::steady_clock::duration{0};
        mWriteHoldGeneration += 1;
        mWriteHoldDeadline = {};
        mCv.notify_all();
        mWriteHoldCv.notify_all();
        mIdleCv.wait(lock, [this] { return mInFlight == 0; });
        mStopping = true;
        workers = std::move(mWorkers);
    }
    mCv.notify_all();
    mInlineWriterCv.notify_all();
    mWriteHoldCv.notify_all();
    for (auto& worker : workers)
    {
        if (worker.joinable())
        {
            worker.join();
        }
    }
}

void DiskIoPoolCore::delayBackground(std::chrono::steady_clock::duration delay) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mBackgroundDelay = delay.count() > 0 ? delay : std::chrono::steady_clock::duration{0};
    }
    mCv.notify_all();
}

void DiskIoPoolCore::holdWrites(std::chrono::steady_clock::duration duration) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        ++mWriteHoldGeneration;
        mWriteHoldDeadline = duration.count() > 0 ? std::chrono::steady_clock::now() + duration
                                                  : std::chrono::steady_clock::time_point{};
    }
    mWriteHoldCv.notify_all();
}

size_t DiskIoPoolCore::setMaxWriters(size_t maxWriters) noexcept
{
    size_t previous = 0;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        previous = reportMaxWriters(mMaxWriters);
        mMaxWriters = normalizeMaxWriters(maxWriters);
    }
    mCv.notify_all();
    mInlineWriterCv.notify_all();
    return previous;
}

DiskIoWriteCapStats DiskIoPoolCore::writeCapStats(bool reset) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    DiskIoWriteCapStats const stats{
        mThreads,
        reportMaxWriters(mMaxWriters),
        mPeakWriters,
        mReadsPastCappedWrites,
        mExpiredWriteHolds,
    };
    if (reset)
    {
        mPeakWriters = mWritersRunning;
        mReadsPastCappedWrites = 0;
        mExpiredWriteHolds = 0;
    }
    return stats;
}

void DiskIoPoolCore::waitIdle() noexcept
{
    std::unique_lock<std::mutex> lock(mMutex);
    mIdleCv.wait(lock, [this] { return mInFlight == 0; });
}

void DiskIoPoolCore::injectQueuePushFailuresForTesting(uint64_t count) noexcept
{
    mInjectedQueuePushFailures.store(count, std::memory_order_relaxed);
}

void DiskIoPoolCore::submit(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept
{
    ssize_t const chunk = mChunkBytes;
    size_t const tasks = transfer->numTasks();
    size_t const piecesPerTask
        = transfer->numBytes > 0 ? static_cast<size_t>((transfer->numBytes + chunk - 1) / chunk) : 0;
    size_t const numPieces = tasks * piecesPerTask;
    transfer->completed.store(false, std::memory_order_relaxed);
    transfer->remaining.store(numPieces, std::memory_order_release);
    if (numPieces == 0)
    {
        transfer->finish();
        return;
    }

    size_t queuedPieces = 0;
    size_t nextTask = 0;
    ssize_t nextOffset = 0;
    bool enqueueFailed = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mInFlight += numPieces;
        auto& queue
            = transfer->isRead ? mReads : (transfer->isBackground && !transfer->promoted ? mBackground : mWrites);
        auto const queued = std::chrono::steady_clock::now();
        for (size_t task = 0; task < tasks && !enqueueFailed; ++task)
        {
            for (ssize_t offset = 0; offset < transfer->numBytes; offset += chunk)
            {
                try
                {
                    uint64_t inject = mInjectedQueuePushFailures.load(std::memory_order_relaxed);
                    while (inject > 0)
                    {
                        if (mInjectedQueuePushFailures.compare_exchange_weak(
                                inject, inject - 1, std::memory_order_relaxed))
                        {
                            throw std::bad_alloc();
                        }
                    }
                    queue.push_back(
                        Piece{transfer, task, offset, std::min(chunk, transfer->numBytes - offset), queued});
                    ++queuedPieces;
                }
                catch (std::exception const&)
                {
                    nextTask = task;
                    nextOffset = offset;
                    enqueueFailed = true;
                    break;
                }
            }
        }
    }

    if (queuedPieces > 0)
    {
        mCv.notify_all();
    }

    if (!enqueueFailed)
    {
        return;
    }

    bool const isWrite = !transfer->isRead;
    for (size_t task = nextTask; task < tasks; ++task)
    {
        ssize_t const startOffset = (task == nextTask) ? nextOffset : 0;
        for (ssize_t offset = startOffset; offset < transfer->numBytes; offset += chunk)
        {
            ssize_t const length = std::min(chunk, transfer->numBytes - offset);
            if (isWrite)
            {
                acquireInlineWriter();
                waitWriteHold();
            }
            if (!transfer->runPieceUnlessFailed(task, offset, length))
            {
                transfer->ok.store(false, std::memory_order_release);
            }
            auto inlineRef = transfer;
            finishPiece(inlineRef, isWrite, /*releaseTransfer=*/false);
        }
    }
}

void DiskIoPoolCore::promote(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept
{
    bool moved = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (transfer->promoted)
        {
            return;
        }
        transfer->promoted = true;
        for (auto it = mBackground.begin(); it != mBackground.end();)
        {
            if (it->transfer != transfer)
            {
                ++it;
                continue;
            }
            try
            {
                mWrites.push_back(*it);
            }
            catch (std::exception const&)
            {
                break;
            }
            it = mBackground.erase(it);
            moved = true;
        }
    }
    if (moved)
    {
        mCv.notify_all();
    }
}

bool DiskIoPoolCore::canStartWriteLocked() const noexcept
{
    return mWritersRunning < mMaxWriters;
}

bool DiskIoPoolCore::backgroundReadyLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return !mBackground.empty() && now - mBackground.front().queued >= mBackgroundDelay;
}

bool DiskIoPoolCore::hasWriteReadyLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return !mWrites.empty() || backgroundReadyLocked(now);
}

bool DiskIoPoolCore::hasWorkLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return !mReads.empty() || (canStartWriteLocked() && hasWriteReadyLocked(now));
}

std::deque<DiskIoPoolCore::Piece>& DiskIoPoolCore::nextQueueLocked(
    std::chrono::steady_clock::time_point now, bool& isWrite) noexcept
{
    bool const readsWaiting = !mReads.empty();
    bool const writeAllowed = canStartWriteLocked();
    if (writeAllowed && (!readsWaiting || !mServedAgedPiece))
    {
        auto const overdue = [now](std::deque<Piece> const& queue, auto maxWait)
        { return !queue.empty() && now - queue.front().queued >= maxWait; };
        if (overdue(mWrites, kRequiredWriteMaxWait))
        {
            mServedAgedPiece = readsWaiting;
            isWrite = true;
            return mWrites;
        }
        if (backgroundReadyLocked(now) && overdue(mBackground, kBackgroundWriteMaxWait))
        {
            mServedAgedPiece = readsWaiting;
            isWrite = true;
            return mBackground;
        }
    }
    mServedAgedPiece = false;
    if (readsWaiting)
    {
        if (!writeAllowed && hasWriteReadyLocked(now))
        {
            ++mReadsPastCappedWrites;
        }
        isWrite = false;
        return mReads;
    }
    isWrite = true;
    return !mWrites.empty() || !backgroundReadyLocked(now) ? mWrites : mBackground;
}

void DiskIoPoolCore::waitWriteHold() noexcept
{
    std::unique_lock<std::mutex> lock(mMutex);
    auto const now = std::chrono::steady_clock::now();
    if (mWriteHoldDeadline <= now)
    {
        return;
    }
    uint64_t const generation = mWriteHoldGeneration;
    auto const deadline = mWriteHoldDeadline;
    bool const released = mWriteHoldCv.wait_until(
        lock, deadline, [this, generation] { return mStopping || mWriteHoldGeneration != generation; });
    if (!released && !mStopping && mWriteHoldGeneration == generation)
    {
        ++mExpiredWriteHolds;
    }
}

void DiskIoPoolCore::acquireInlineWriter() noexcept
{
    std::unique_lock<std::mutex> lock(mMutex);
    ++mInlineWriterWaiters;
    mInlineWriterCv.wait(lock, [this] { return mWritersRunning < mMaxWriters; });
    --mInlineWriterWaiters;
    ++mWritersRunning;
    mPeakWriters = std::max(mPeakWriters, mWritersRunning);
}

void DiskIoPoolCore::finishPiece(std::shared_ptr<DiskIoTransfer>& transfer, bool isWrite, bool releaseTransfer) noexcept
{
    if (transfer->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
    {
        transfer->finish();
    }
    if (releaseTransfer)
    {
        transfer.reset();
    }
    bool notifyIdle = false;
    bool wakeInline = false;
    bool wakeWorker = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (isWrite)
        {
            --mWritersRunning;
            if (mWritersRunning < mMaxWriters)
            {
                wakeInline = mInlineWriterWaiters > 0;
                wakeWorker = !mWrites.empty() || !mBackground.empty();
            }
        }
        if (--mInFlight == 0)
        {
            notifyIdle = true;
        }
    }
    if (wakeInline)
    {
        mInlineWriterCv.notify_one();
    }
    if (wakeWorker)
    {
        mCv.notify_one();
    }
    if (notifyIdle)
    {
        mIdleCv.notify_all();
    }
}

void DiskIoPoolCore::runWorker() noexcept
{
    for (;;)
    {
        Piece piece;
        bool isWrite = false;
        {
            std::unique_lock<std::mutex> lock(mMutex);
            auto now = std::chrono::steady_clock::now();
            while (!mStopping && !hasWorkLocked(now))
            {
                if (!canStartWriteLocked() || mBackground.empty())
                {
                    mCv.wait(lock);
                }
                else
                {
                    mCv.wait_until(lock, mBackground.front().queued + mBackgroundDelay);
                }
                now = std::chrono::steady_clock::now();
            }
            if (mStopping && !hasWorkLocked(now))
            {
                return;
            }
            auto& queue = nextQueueLocked(now, isWrite);
            piece = std::move(queue.front());
            queue.pop_front();
            if (isWrite)
            {
                ++mWritersRunning;
                mPeakWriters = std::max(mPeakWriters, mWritersRunning);
            }
        }
        if (isWrite)
        {
            waitWriteHold();
        }
        if (!piece.transfer->runPieceUnlessFailed(piece.task, piece.offset, piece.length))
        {
            piece.transfer->ok.store(false, std::memory_order_release);
        }
        finishPiece(piece.transfer, isWrite, /*releaseTransfer=*/true);
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
