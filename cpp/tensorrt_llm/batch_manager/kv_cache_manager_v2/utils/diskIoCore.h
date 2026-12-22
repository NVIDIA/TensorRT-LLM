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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sys/types.h>
#include <thread>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Snapshot of async disk I/O writer concurrency cap statistics.
struct DiskIoWriteCapStats
{
    size_t threads = 0;
    size_t maxWriters = 0;
    size_t peakWriters = 0;
    uint64_t readsPastCappedWrites = 0;
    uint64_t expiredWriteHolds = 0;
};

//! Environment variable limiting concurrent disk write workers (0: unlimited).
inline constexpr char const* kDiskIoMaxWriteThreadsEnvVar = "TLLM_KV_DISK_IO_MAX_WRITE_THREADS";

//! Default piece size for splitting async disk transfers across workers (4 MiB).
inline constexpr ssize_t kDefaultDiskIoChunkBytes = ssize_t{4} << 20;

//! Parse a non-negative decimal integer from \p env (empty/null -> 0).
//! Sets \p valid to false on invalid syntax or overflow and returns 0.
[[nodiscard]] size_t parseDiskIoMaxWriteThreads(char const* env, bool* valid = nullptr) noexcept;

//! Parse TLLM_KV_DISK_IO_MAX_WRITE_THREADS; logs a warning and returns 0 (unlimited) on invalid input.
[[nodiscard]] size_t parseDiskIoMaxWriteThreadsEnv() noexcept;

//! Complete POSIX pwrite loop handling EINTR and partial writes.
[[nodiscard]] bool diskWriteAll(int fd, ssize_t pos, void const* data, ssize_t size) noexcept;

//! Complete POSIX pread loop handling EINTR and partial reads.
[[nodiscard]] bool diskReadAll(int fd, ssize_t pos, void* data, ssize_t size) noexcept;

//! Global write-failure injection counter shared by sync and async disk writes (testing only).
void setInjectedDiskWriteFailures(uint64_t count) noexcept;
[[nodiscard]] bool takeInjectedDiskWriteFailure() noexcept;

struct DiskIoReadTask
{
    void* dst = nullptr;
    int fd = -1;
    ssize_t pos = 0;
};

struct DiskIoWriteTask
{
    int fd = -1;
    ssize_t pos = 0;
    void const* src = nullptr;
};

//! Pure-CPU unit of async disk work executed by DiskIoPoolCore.
struct DiskIoTransfer
{
    using CompleteCallback = std::function<void(DiskIoTransfer&)>;
    using FailedWriteCallback = std::function<void(int fd, ssize_t pos)>;
    using DestroyCallback = std::function<void(DiskIoTransfer&)>;

    DiskIoTransfer() = default;
    DiskIoTransfer(DiskIoTransfer const&) = delete;
    DiskIoTransfer& operator=(DiskIoTransfer const&) = delete;
    ~DiskIoTransfer();

    bool isRead = false;
    bool isBackground = false;
    bool promoted = false;
    size_t backgroundBytes = 0;
    std::vector<DiskIoReadTask> reads;
    std::vector<DiskIoWriteTask> writes;
    ssize_t numBytes = 0;
    uint64_t ticket = 0;
    std::atomic<size_t> remaining{0};
    std::atomic<bool> completed{false};
    std::atomic<bool> ok{true};
    CompleteCallback onComplete;
    FailedWriteCallback onWriteFailed;
    DestroyCallback onDestroy;

    [[nodiscard]] size_t numTasks() const noexcept;
    [[nodiscard]] bool runPiece(size_t task, ssize_t offset, ssize_t length) noexcept;
    [[nodiscard]] bool runPieceUnlessFailed(size_t task, ssize_t offset, ssize_t length) noexcept;
    void finish() noexcept;
    void wait() const noexcept;
};

//! Pure-CPU async disk I/O worker pool with priority queues, aging, writer concurrency cap,
//! and bounded inline fallback on queue allocation failure.
class DiskIoPoolCore
{
public:
    static constexpr size_t kUnlimitedWriters = std::numeric_limits<size_t>::max();

    explicit DiskIoPoolCore(ssize_t chunkBytes = kDefaultDiskIoChunkBytes) noexcept;
    ~DiskIoPoolCore();

    DiskIoPoolCore(DiskIoPoolCore const&) = delete;
    DiskIoPoolCore& operator=(DiskIoPoolCore const&) = delete;

    //! Start up to \p numThreads worker threads with writer limit \p maxWriters (0: unlimited).
    //! If \p detach is true, worker threads are detached (process-wide singleton mode).
    size_t start(size_t numThreads, size_t maxWriters = 0, bool detach = false) noexcept;

    //! Stop and join all non-detached workers after draining in-flight work.
    void stop() noexcept;

    void delayBackground(std::chrono::steady_clock::duration delay) noexcept;
    void holdWrites(std::chrono::steady_clock::duration duration) noexcept;
    size_t setMaxWriters(size_t maxWriters) noexcept;
    [[nodiscard]] DiskIoWriteCapStats writeCapStats(bool reset) noexcept;
    void waitIdle() noexcept;

    //! Testing only: make the next \p count queue push operations throw std::bad_alloc to exercise inline fallback.
    void injectQueuePushFailuresForTesting(uint64_t count) noexcept;

    void submit(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept;
    void promote(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept;

private:
    struct Piece
    {
        std::shared_ptr<DiskIoTransfer> transfer;
        size_t task = 0;
        ssize_t offset = 0;
        ssize_t length = 0;
        std::chrono::steady_clock::time_point queued{};
    };

    [[nodiscard]] static size_t normalizeMaxWriters(size_t maxWriters) noexcept;
    [[nodiscard]] static size_t reportMaxWriters(size_t maxWriters) noexcept;

    [[nodiscard]] bool canStartWriteLocked() const noexcept;
    [[nodiscard]] bool backgroundReadyLocked(std::chrono::steady_clock::time_point now) const noexcept;
    [[nodiscard]] bool hasWriteReadyLocked(std::chrono::steady_clock::time_point now) const noexcept;
    [[nodiscard]] bool hasWorkLocked(std::chrono::steady_clock::time_point now) const noexcept;
    std::deque<Piece>& nextQueueLocked(std::chrono::steady_clock::time_point now, bool& isWrite) noexcept;

    void waitWriteHold() noexcept;
    void acquireInlineWriter() noexcept;
    void finishPiece(std::shared_ptr<DiskIoTransfer>& transfer, bool isWrite, bool releaseTransfer) noexcept;
    void runWorker() noexcept;

    ssize_t mChunkBytes;
    std::mutex mMutex;
    std::condition_variable mCv;
    std::condition_variable mIdleCv;
    std::condition_variable mInlineWriterCv;
    std::condition_variable mWriteHoldCv;

    bool mStopping = false;
    bool mDetached = false;
    size_t mThreads = 0;
    size_t mMaxWriters = kUnlimitedWriters;
    size_t mWritersRunning = 0;
    size_t mPeakWriters = 0;
    size_t mInlineWriterWaiters = 0;
    size_t mInFlight = 0;
    uint64_t mReadsPastCappedWrites = 0;
    uint64_t mExpiredWriteHolds = 0;
    uint64_t mWriteHoldGeneration = 0;
    std::chrono::steady_clock::time_point mWriteHoldDeadline{};
    bool mServedAgedPiece = false;
    std::chrono::steady_clock::duration mBackgroundDelay{0};

    std::deque<Piece> mReads;
    std::deque<Piece> mWrites;
    std::deque<Piece> mBackground;
    std::vector<std::thread> mWorkers;
    std::atomic<uint64_t> mInjectedQueuePushFailures{0};
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
