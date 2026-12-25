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

// Pure-CPU unit tests for DiskIoPoolCore (writer concurrency cap, scheduling, fallback, completion ordering).

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/diskIoCore.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/funcGuard.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

struct DiskIoPoolCoreTestPeer
{
    using Piece = DiskIoPoolCore::Piece;
    using QueueKind = DiskIoPoolCore::QueueKind;

    static void setMaxWriters(DiskIoPoolCore& pool, size_t maxWriters) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        pool.mMaxWriters = maxWriters;
    }

    static void setWritersRunning(DiskIoPoolCore& pool, size_t running) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        pool.mWritersRunning = running;
    }

    static void setFlushDelay(DiskIoPoolCore& pool, std::chrono::steady_clock::duration delay) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        pool.mFlushDelay = delay;
    }

    static std::list<Piece> makeFlushPiece(
        uint64_t flushSeq, std::chrono::steady_clock::time_point queued, std::chrono::steady_clock::duration minDelay)
    {
        std::list<Piece> node;
        Piece p;
        p.kind = QueueKind::kFlush;
        p.flushSeq = flushSeq;
        p.queued = queued;
        p.minDelay = minDelay;
        node.push_back(std::move(p));
        return node;
    }

    static std::list<Piece> makeBackgroundPiece(
        size_t task, std::chrono::steady_clock::time_point queued, std::chrono::steady_clock::duration minDelay = {})
    {
        std::list<Piece> node;
        Piece p;
        p.kind = QueueKind::kBackground;
        p.task = task;
        p.queued = queued;
        p.minDelay = minDelay;
        node.push_back(std::move(p));
        return node;
    }

    static std::list<Piece> makeRequiredWritePiece(size_t task, std::chrono::steady_clock::time_point queued)
    {
        std::list<Piece> node;
        Piece p;
        p.kind = QueueKind::kWrite;
        p.task = task;
        p.queued = queued;
        node.push_back(std::move(p));
        return node;
    }

    static void requeueFlushRetry(DiskIoPoolCore& pool, std::list<Piece>& node) noexcept
    {
        pool.requeueFlushRetry(node);
    }

    static void pushFlush(DiskIoPoolCore& pool, std::list<Piece>& node) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        pool.mFlush.splice(pool.mFlush.end(), node);
    }

    static void pushBackground(DiskIoPoolCore& pool, std::list<Piece>& node) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        pool.mBackground.splice(pool.mBackground.end(), node);
    }

    static void pushWrite(DiskIoPoolCore& pool, std::list<Piece>& node) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        pool.mWrites.splice(pool.mWrites.end(), node);
    }

    static std::chrono::steady_clock::time_point flushQueuedAt(DiskIoPoolCore& pool, size_t index)
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        auto it = pool.mFlush.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(index));
        return it->queued;
    }

    static std::chrono::steady_clock::time_point earliestFlushReadyAt(DiskIoPoolCore& pool) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        return pool.earliestFlushReadyAtLocked();
    }

    static bool hasWork(DiskIoPoolCore& pool, std::chrono::steady_clock::time_point now) noexcept
    {
        std::lock_guard<std::mutex> lock(pool.mMutex);
        return pool.hasWorkLocked(now);
    }

    static Piece popNext(DiskIoPoolCore& pool, std::chrono::steady_clock::time_point now, bool& isWrite) noexcept
    {
        std::list<Piece> dst;
        {
            std::lock_guard<std::mutex> lock(pool.mMutex);
            pool.popNextPieceLocked(now, dst, isWrite);
        }
        return std::move(dst.front());
    }
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

constexpr ssize_t kTestPageBytes = 4096;

class TempFile
{
public:
    explicit TempFile(size_t bytes)
    {
        char name[] = "/tmp/kvcm2_disk_io_core_XXXXXX";
        mFd = ::mkstemp(name);
        EXPECT_GE(mFd, 0);
        ::unlink(name);
        EXPECT_EQ(::ftruncate(mFd, static_cast<off_t>(bytes)), 0);
    }

    ~TempFile()
    {
        if (mFd >= 0)
        {
            ::close(mFd);
        }
    }

    TempFile(TempFile const&) = delete;
    TempFile& operator=(TempFile const&) = delete;

    [[nodiscard]] int fd() const noexcept
    {
        return mFd;
    }

private:
    int mFd = -1;
};

std::vector<std::byte> makePattern(ssize_t bytes, uint8_t seed)
{
    std::vector<std::byte> buf(static_cast<size_t>(bytes));
    for (ssize_t i = 0; i < bytes; ++i)
    {
        buf[static_cast<size_t>(i)] = static_cast<std::byte>((static_cast<size_t>(i) * 31u + seed) & 0xFFu);
    }
    return buf;
}

std::shared_ptr<DiskIoTransfer> makeWriteTransfer(
    int fd, ssize_t pos, void const* src, ssize_t numBytes, bool isBackground = false)
{
    auto transfer = std::make_shared<DiskIoTransfer>();
    transfer->isRead = false;
    transfer->isBackground = isBackground;
    transfer->writes.push_back(DiskIoWriteTask{fd, pos, src, 0, nullptr, 0});
    transfer->numBytes = numBytes;
    return transfer;
}

std::shared_ptr<DiskIoTransfer> makeReadTransfer(int fd, ssize_t pos, void* dst, ssize_t numBytes)
{
    auto transfer = std::make_shared<DiskIoTransfer>();
    transfer->isRead = true;
    transfer->reads.push_back(DiskIoReadTask{dst, fd, pos, nullptr});
    transfer->numBytes = numBytes;
    return transfer;
}

bool waitForPeakWriters(DiskIoPoolCore& pool, size_t expectedPeak, std::chrono::milliseconds timeout)
{
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (pool.writeCapStats(false).peakWriters >= expectedPeak)
        {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pool.writeCapStats(false).peakWriters >= expectedPeak;
}

TEST(DiskIoCoreTest, ParseMaxWriteThreadsValues)
{
    bool valid = false;
    EXPECT_EQ(parseDiskIoMaxWriteThreads(nullptr, &valid), 0u);
    EXPECT_TRUE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("", &valid), 0u);
    EXPECT_TRUE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("0", &valid), 0u);
    EXPECT_TRUE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("1", &valid), 1u);
    EXPECT_TRUE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("16", &valid), 16u);
    EXPECT_TRUE(valid);

    EXPECT_EQ(parseDiskIoMaxWriteThreads("3x", &valid), 0u);
    EXPECT_FALSE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads(" 3", &valid), 0u);
    EXPECT_FALSE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("3 ", &valid), 0u);
    EXPECT_FALSE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("-1", &valid), 0u);
    EXPECT_FALSE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("+2", &valid), 0u);
    EXPECT_FALSE(valid);
    EXPECT_EQ(parseDiskIoMaxWriteThreads("99999999999999999999999", &valid), 0u);
    EXPECT_FALSE(valid);
}

TEST(DiskIoCoreTest, ReadBypassesHeldWritersUnderCap)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 5));
    auto const seedRead = makePattern(kTestPageBytes, 11);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, seedRead.data(), kTestPageBytes));

    // Declare borrowed I/O buffers before the pool so early ASSERT_* exits still join worker threads
    // before any write or read buffer is destroyed.
    std::vector<std::vector<std::byte>> writeBufs;
    for (int i = 0; i < 4; ++i)
    {
        writeBufs.push_back(makePattern(kTestPageBytes, static_cast<uint8_t>(20 + i)));
    }
    std::vector<std::byte> readBack(static_cast<size_t>(kTestPageBytes), std::byte{0});

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    struct HoldGuard
    {
        DiskIoPoolCore& pool;

        ~HoldGuard()
        {
            pool.holdWrites(std::chrono::seconds(0));
            pool.waitIdle();
        }
    } holdGuard{pool};

    std::vector<std::shared_ptr<DiskIoTransfer>> writeTransfers;
    pool.holdWrites(std::chrono::seconds(5));
    for (int i = 0; i < 4; ++i)
    {
        auto transfer = makeWriteTransfer(file.fd(), static_cast<ssize_t>(i + 1) * kTestPageBytes,
            writeBufs[static_cast<size_t>(i)].data(), kTestPageBytes);
        pool.submit(transfer);
        writeTransfers.push_back(std::move(transfer));
    }

    ASSERT_TRUE(waitForPeakWriters(pool, 2, std::chrono::seconds(2)));

    auto readTransfer = makeReadTransfer(file.fd(), 0, readBack.data(), kTestPageBytes);
    auto const start = std::chrono::steady_clock::now();
    pool.submit(readTransfer);
    readTransfer->wait();
    auto const elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_TRUE(readTransfer->ok.load());
    EXPECT_EQ(readBack, seedRead);
    EXPECT_LT(elapsed, std::chrono::seconds(2));

    auto const midStats = pool.writeCapStats(false);
    EXPECT_EQ(midStats.threads, 4u);
    EXPECT_EQ(midStats.maxWriters, 2u);
    EXPECT_EQ(midStats.peakWriters, 2u);
    EXPECT_GE(midStats.readsPastCappedWrites, 1u);
    EXPECT_EQ(midStats.expiredWriteHolds, 0u);

    pool.holdWrites(std::chrono::seconds(0));
    for (auto const& t : writeTransfers)
    {
        t->wait();
        EXPECT_TRUE(t->ok.load());
    }
    pool.waitIdle();

    auto const afterStats = pool.writeCapStats(true);
    EXPECT_EQ(afterStats.peakWriters, 2u);
    EXPECT_EQ(afterStats.expiredWriteHolds, 0u);

    auto const resetStats = pool.writeCapStats(false);
    EXPECT_EQ(resetStats.peakWriters, 0u);
    EXPECT_EQ(resetStats.readsPastCappedWrites, 0u);
    EXPECT_EQ(resetStats.expiredWriteHolds, 0u);
}

TEST(DiskIoCoreTest, WriteHoldDeadlineReleasesAndCountsExpired)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const buf0 = makePattern(kTestPageBytes, 1);
    auto const buf1 = makePattern(kTestPageBytes, 2);

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    pool.holdWrites(std::chrono::seconds(10));
    auto t0 = makeWriteTransfer(file.fd(), 0, buf0.data(), kTestPageBytes);
    auto t1 = makeWriteTransfer(file.fd(), kTestPageBytes, buf1.data(), kTestPageBytes);
    pool.submit(t0);
    pool.submit(t1);
    ASSERT_TRUE(pool.waitForWriteHoldWaitersForTesting(2, std::chrono::seconds(5)));
    pool.setWriteHoldDeadlineForTesting(std::chrono::milliseconds(20));
    t0->wait();
    t1->wait();
    pool.waitIdle();

    EXPECT_TRUE(t0->ok.load());
    EXPECT_TRUE(t1->ok.load());
    auto const stats = pool.writeCapStats(false);
    EXPECT_EQ(stats.expiredWriteHolds, 2u);
    EXPECT_EQ(stats.peakWriters, 2u);
}

TEST(DiskIoCoreTest, DynamicSetMaxWritersUnblocksWaitingWrites)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 3));
    std::vector<std::vector<std::byte>> bufs;
    for (int i = 0; i < 3; ++i)
    {
        bufs.push_back(makePattern(kTestPageBytes, static_cast<uint8_t>(30 + i)));
    }

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/1, /*detach=*/false), 4u);

    pool.holdWrites(std::chrono::seconds(5));
    std::vector<std::shared_ptr<DiskIoTransfer>> transfers;
    for (int i = 0; i < 3; ++i)
    {
        auto t = makeWriteTransfer(
            file.fd(), static_cast<ssize_t>(i) * kTestPageBytes, bufs[static_cast<size_t>(i)].data(), kTestPageBytes);
        pool.submit(t);
        transfers.push_back(std::move(t));
    }

    ASSERT_TRUE(waitForPeakWriters(pool, 1, std::chrono::seconds(2)));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(pool.writeCapStats(false).peakWriters, 1u);

    EXPECT_EQ(pool.setMaxWriters(3), 1u);
    ASSERT_TRUE(waitForPeakWriters(pool, 3, std::chrono::seconds(2)));
    EXPECT_EQ(pool.writeCapStats(false).peakWriters, 3u);

    pool.holdWrites(std::chrono::seconds(0));
    for (auto const& t : transfers)
    {
        t->wait();
        EXPECT_TRUE(t->ok.load());
    }
    EXPECT_EQ(pool.setMaxWriters(0), 3u);
    EXPECT_EQ(pool.writeCapStats(false).maxWriters, 0u);
}

TEST(DiskIoCoreTest, OverdueWritesStillRespectWriterCap)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 3));
    auto const seed = makePattern(kTestPageBytes, 41);
    auto const w0 = makePattern(kTestPageBytes, 42);
    auto const w1 = makePattern(kTestPageBytes, 43);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, seed.data(), kTestPageBytes));

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/1, /*detach=*/false), 4u);

    pool.holdWrites(std::chrono::seconds(5));
    auto tw0 = makeWriteTransfer(file.fd(), kTestPageBytes, w0.data(), kTestPageBytes);
    auto tw1 = makeWriteTransfer(file.fd(), kTestPageBytes * 2, w1.data(), kTestPageBytes);
    pool.submit(tw0);
    pool.submit(tw1);

    ASSERT_TRUE(waitForPeakWriters(pool, 1, std::chrono::seconds(2)));
    // Wait past kRequiredWriteMaxWait (10ms) so tw1 is overdue in mWrites.
    std::this_thread::sleep_for(std::chrono::milliseconds(25));

    std::vector<std::byte> readBack(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto tr = makeReadTransfer(file.fd(), 0, readBack.data(), kTestPageBytes);
    pool.submit(tr);
    tr->wait();

    EXPECT_TRUE(tr->ok.load());
    EXPECT_EQ(readBack, seed);
    auto const stats = pool.writeCapStats(false);
    EXPECT_EQ(stats.peakWriters, 1u);
    EXPECT_GE(stats.readsPastCappedWrites, 1u);

    pool.holdWrites(std::chrono::seconds(0));
    tw0->wait();
    tw1->wait();
}

TEST(DiskIoCoreTest, BackgroundDelayAndPromotion)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const seed = makePattern(kTestPageBytes, 51);
    auto const bg = makePattern(kTestPageBytes, 52);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, seed.data(), kTestPageBytes));

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    pool.delayBackground(std::chrono::seconds(10));
    auto bgTransfer = makeWriteTransfer(file.fd(), kTestPageBytes, bg.data(), kTestPageBytes, /*isBackground=*/true);
    pool.submit(bgTransfer);

    std::vector<std::byte> readBack(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto readTransfer = makeReadTransfer(file.fd(), 0, readBack.data(), kTestPageBytes);
    pool.submit(readTransfer);
    readTransfer->wait();

    EXPECT_EQ(readBack, seed);
    EXPECT_EQ(pool.writeCapStats(false).readsPastCappedWrites, 0u);
    EXPECT_FALSE(bgTransfer->completed.load());

    auto const promoteStart = std::chrono::steady_clock::now();
    pool.promote(bgTransfer);
    bgTransfer->wait();
    EXPECT_LT(std::chrono::steady_clock::now() - promoteStart, std::chrono::seconds(2));
    EXPECT_TRUE(bgTransfer->ok.load());

    std::vector<std::byte> verifyBg(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes, verifyBg.data(), kTestPageBytes));
    EXPECT_EQ(verifyBg, bg);
}

TEST(DiskIoCoreTest, InlineFallbackRespectsWriterCap)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const w0 = makePattern(kTestPageBytes, 61);
    auto const w1 = makePattern(kTestPageBytes, 62);

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    pool.holdWrites(std::chrono::milliseconds(80));
    auto t0 = makeWriteTransfer(file.fd(), 0, w0.data(), kTestPageBytes);
    pool.submit(t0);
    ASSERT_TRUE(waitForPeakWriters(pool, 1, std::chrono::seconds(2)));

    pool.injectQueuePushFailuresForTesting(1);
    auto t1 = makeWriteTransfer(file.fd(), kTestPageBytes, w1.data(), kTestPageBytes);
    std::thread inlineSubmitter([&pool, &t1] { pool.submit(t1); });

    t0->wait();
    t1->wait();
    inlineSubmitter.join();
    pool.waitIdle();

    EXPECT_TRUE(t0->ok.load());
    EXPECT_TRUE(t1->ok.load());
    EXPECT_EQ(pool.writeCapStats(false).peakWriters, 1u);

    std::vector<std::byte> read0(static_cast<size_t>(kTestPageBytes), std::byte{0});
    std::vector<std::byte> read1(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(file.fd(), 0, read0.data(), kTestPageBytes));
    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes, read1.data(), kTestPageBytes));
    EXPECT_EQ(read0, w0);
    EXPECT_EQ(read1, w1);
}

TEST(DiskIoCoreTest, WaitHappensAfterOnCompleteAcrossAllPaths)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const payload = makePattern(kTestPageBytes, 71);

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    // 1. Worker execution path: wait() must block until onComplete finishes.
    {
        std::promise<void> entered;
        std::promise<void> release;
        auto enteredFuture = entered.get_future();
        auto releaseFuture = release.get_future();
        std::atomic<bool> callbackDone{false};

        auto transfer = makeWriteTransfer(file.fd(), 0, payload.data(), kTestPageBytes);
        transfer->onComplete = [&](DiskIoTransfer&)
        {
            entered.set_value();
            releaseFuture.wait();
            callbackDone.store(true, std::memory_order_release);
        };
        pool.submit(transfer);
        enteredFuture.wait();

        std::promise<bool> waiterObservedDone;
        auto waiterFuture = waiterObservedDone.get_future();
        std::thread waiter(
            [&transfer, &callbackDone, &waiterObservedDone]
            {
                transfer->wait();
                waiterObservedDone.set_value(callbackDone.load(std::memory_order_acquire));
            });

        EXPECT_EQ(waiterFuture.wait_for(std::chrono::milliseconds(40)), std::future_status::timeout);
        release.set_value();
        EXPECT_TRUE(waiterFuture.get());
        waiter.join();
    }

    // 2. Zero-piece transfer path: wait() must observe onComplete completion.
    {
        std::promise<void> entered;
        std::promise<void> release;
        auto enteredFuture = entered.get_future();
        auto releaseFuture = release.get_future();
        std::atomic<bool> callbackDone{false};

        auto transfer = std::make_shared<DiskIoTransfer>();
        transfer->isRead = false;
        transfer->numBytes = 0;
        transfer->onComplete = [&](DiskIoTransfer&)
        {
            entered.set_value();
            releaseFuture.wait();
            callbackDone.store(true, std::memory_order_release);
        };

        std::thread submitter([&pool, &transfer] { pool.submit(transfer); });
        enteredFuture.wait();

        std::promise<bool> waiterObservedDone;
        auto waiterFuture = waiterObservedDone.get_future();
        std::thread waiter(
            [&transfer, &callbackDone, &waiterObservedDone]
            {
                transfer->wait();
                waiterObservedDone.set_value(callbackDone.load(std::memory_order_acquire));
            });

        EXPECT_EQ(waiterFuture.wait_for(std::chrono::milliseconds(40)), std::future_status::timeout);
        release.set_value();
        EXPECT_TRUE(waiterFuture.get());
        waiter.join();
        submitter.join();
    }

    // 3. Inline fallback path: wait() must block until onComplete finishes.
    {
        std::promise<void> entered;
        std::promise<void> release;
        auto enteredFuture = entered.get_future();
        auto releaseFuture = release.get_future();
        std::atomic<bool> callbackDone{false};

        pool.injectQueuePushFailuresForTesting(1);
        auto transfer = makeWriteTransfer(file.fd(), kTestPageBytes, payload.data(), kTestPageBytes);
        transfer->onComplete = [&](DiskIoTransfer&)
        {
            entered.set_value();
            releaseFuture.wait();
            callbackDone.store(true, std::memory_order_release);
        };

        std::thread submitter([&pool, &transfer] { pool.submit(transfer); });
        enteredFuture.wait();

        std::promise<bool> waiterObservedDone;
        auto waiterFuture = waiterObservedDone.get_future();
        std::thread waiter(
            [&transfer, &callbackDone, &waiterObservedDone]
            {
                transfer->wait();
                waiterObservedDone.set_value(callbackDone.load(std::memory_order_acquire));
            });

        EXPECT_EQ(waiterFuture.wait_for(std::chrono::milliseconds(40)), std::future_status::timeout);
        release.set_value();
        EXPECT_TRUE(waiterFuture.get());
        waiter.join();
        submitter.join();
    }
}

TEST(DiskIoCoreTest, InjectedWriteFailureReportsFailedPage)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const payload = makePattern(kTestPageBytes * 2, 81);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/2, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(0);
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    setInjectedDiskWriteFailures(1);
    auto transfer = makeWriteTransfer(file.fd(), 0, payload.data(), kTestPageBytes * 2);
    transfer->writeBehind = &wb;
    transfer->writes[0].fileGeneration = gen;
    pool.submit(transfer);
    transfer->wait();
    pool.waitIdle();

    EXPECT_FALSE(transfer->ok.load());
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));
    EXPECT_TRUE(wb.consumeFailedWrite(file.fd(), 0));
    EXPECT_FALSE(wb.consumeFailedWrite(file.fd(), 0));

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

namespace
{

std::shared_ptr<DiskIoTransfer> makeTrackedWriteTransfer(DiskWriteBehindCore& wb, int fd, ssize_t pos, void const* src,
    ssize_t numBytes, bool requireSlot, bool tryStage = true, bool isBackground = false)
{
    auto transfer = std::make_shared<DiskIoTransfer>();
    transfer->isRead = false;
    transfer->isBackground = isBackground;
    transfer->writeBehind = &wb;
    transfer->numBytes = numBytes;

    uint64_t fileGen = 0;
    std::shared_ptr<DiskWriteBehindInstance> inst;
    auto slot = wb.prepareWriteSlot(fd, pos, requireSlot, fileGen, inst);
    transfer->writes.push_back(DiskIoWriteTask{fd, pos, src, fileGen, std::move(slot), 0});

    if (tryStage && !isBackground && wb.tryReserveStaging(inst, static_cast<size_t>(numBytes)))
    {
        transfer->stagedTaskCount = transfer->writes.size();
        transfer->stagedInstance = inst;
        transfer->unconsumedStagingBytes.store(static_cast<size_t>(numBytes), std::memory_order_release);
    }
    return transfer;
}

std::shared_ptr<DiskIoTransfer> makeTrackedReadTransfer(
    DiskWriteBehindCore& wb, int fd, ssize_t pos, void* dst, ssize_t numBytes)
{
    auto transfer = std::make_shared<DiskIoTransfer>();
    transfer->isRead = true;
    transfer->writeBehind = &wb;
    transfer->numBytes = numBytes;
    transfer->reads.push_back(DiskIoReadTask{dst, fd, pos, std::make_shared<DiskReadTaskPin>()});
    return transfer;
}

} // namespace

TEST(DiskIoCoreTest, WriteBehindDoubleFailureNeverServesStaleBytes)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const oldBytes = makePattern(kTestPageBytes, 101);
    auto const fillerBytes = makePattern(kTestPageBytes, 102);
    auto const newBytes = makePattern(kTestPageBytes, 103);
    auto const recoveryBytes = makePattern(kTestPageBytes, 104);
    auto const poisonBytes = std::vector<std::byte>(static_cast<size_t>(kTestPageBytes), std::byte{0xCC});
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // Saturate the 1-page staging pool with a delayed flush on slot 1 so W2 on slot 0 falls back to direct write.
    pool.delayFlushes(std::chrono::seconds(5));
    auto filler = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, fillerBytes.data(), kTestPageBytes, true);
    ASSERT_TRUE(filler->hasStagedTasks());
    pool.submit(filler);
    filler->wait();

    // W2 cannot stage (pool full) and its direct write fails (double failure).
    setInjectedDiskWriteFailures(1);
    auto w2 = makeTrackedWriteTransfer(wb, file.fd(), 0, newBytes.data(), kTestPageBytes, true);
    ASSERT_FALSE(w2->hasStagedTasks());
    pool.submit(w2);
    w2->wait();
    EXPECT_FALSE(w2->ok.load());

    // Preflight must synchronously reject reads before any downstream consumer can run.
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

    // Even if an async or sync read executes directly on the failed slot, it must fail and never overwrite poison with
    // stale disk bytes X.
    std::vector<std::byte> asyncDst = poisonBytes;
    auto rAsync = makeTrackedReadTransfer(wb, file.fd(), 0, asyncDst.data(), kTestPageBytes);
    pool.submit(rAsync);
    rAsync->wait();
    EXPECT_FALSE(rAsync->ok.load());
    EXPECT_EQ(asyncDst, poisonBytes);

    std::vector<std::byte> syncDst = poisonBytes;
    EXPECT_FALSE(wb.readPageSync(file.fd(), 0, syncDst.data(), kTestPageBytes));
    EXPECT_EQ(syncDst, poisonBytes);

    // Retained-copy failure reporting consumes once, while normal reads remain rejected until overwritten.
    EXPECT_TRUE(wb.consumeFailedWrite(file.fd(), 0));
    EXPECT_FALSE(wb.consumeFailedWrite(file.fd(), 0));
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

    pool.delayFlushes(std::chrono::seconds(0));
    pool.waitIdle();

    // A later valid write W3 clears kFailed and restores readability.
    auto w3 = makeTrackedWriteTransfer(wb, file.fd(), 0, recoveryBytes.data(), kTestPageBytes, true);
    pool.submit(w3);
    w3->wait();
    EXPECT_TRUE(w3->ok.load());
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));

    std::vector<std::byte> verified(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto rGood = makeTrackedReadTransfer(wb, file.fd(), 0, verified.data(), kTestPageBytes);
    pool.submit(rGood);
    rGood->wait();
    EXPECT_TRUE(rGood->ok.load());
    EXPECT_EQ(verified, recoveryBytes);

    pool.waitIdle();
    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

// Reproduces the queued-reader failure counterexample: W2 is prepared (enqueuedWrites > 0) before its callback runs,
// ordinary restore R enters preflight before W2 executes, and W2 then fails without a staged copy. Preflight must wait
// for W2 to settle and return false so R (and downstream H2D/decode over poison buffer Z) is never launched.
TEST(DiskIoCoreTest, QueuedReaderPreflightBlocksOnUnsettledWriteAndRejectsFailure)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 3));
    auto const oldBytes = makePattern(kTestPageBytes, 111);
    auto const w2Bytes = makePattern(kTestPageBytes, 112);
    auto const w3Bytes = makePattern(kTestPageBytes, 113);
    auto const bgBytes = makePattern(kTestPageBytes, 114);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 2));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // 1. Queued W2 direct write (enqueuedWrites == 1, not yet submitted to pool) fails; concurrent preflight must block
    //    until W2 settles and then return false.
    auto w2 = makeTrackedWriteTransfer(wb, file.fd(), 0, w2Bytes.data(), kTestPageBytes, true, /*tryStage=*/false);
    ASSERT_TRUE(wb.hasUnsettledWrite(file.fd(), 0));

    std::promise<bool> preflightResult;
    auto preflightFuture = preflightResult.get_future();
    std::thread reader(
        [&wb, fd = file.fd(), &preflightResult] { preflightResult.set_value(wb.preflightReadSource(fd, 0)); });

    EXPECT_EQ(preflightFuture.wait_for(std::chrono::milliseconds(40)), std::future_status::timeout);

    setInjectedDiskWriteFailures(1);
    pool.submit(w2);
    w2->wait();
    EXPECT_FALSE(w2->ok.load());

    EXPECT_EQ(preflightFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_FALSE(preflightFuture.get());
    reader.join();

    // 2. Queued staged write with delayed flush: preflight unblocks as soon as staging finishes (without waiting for
    //    the 10s disk flush) and serves new bytes from staging.
    pool.delayFlushes(std::chrono::seconds(10));
    auto w3 = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, w3Bytes.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(w3->hasStagedTasks());

    std::promise<bool> stagedPreflight;
    auto stagedFuture = stagedPreflight.get_future();
    std::thread stagedReader([&wb, fd = file.fd(), &stagedPreflight]
        { stagedPreflight.set_value(wb.preflightReadSource(fd, kTestPageBytes)); });
    EXPECT_EQ(stagedFuture.wait_for(std::chrono::milliseconds(30)), std::future_status::timeout);

    auto const tStart = std::chrono::steady_clock::now();
    pool.submit(w3);
    w3->wait();
    EXPECT_EQ(stagedFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(stagedFuture.get());
    EXPECT_LT(std::chrono::steady_clock::now() - tStart, std::chrono::seconds(2));
    stagedReader.join();

    std::vector<std::byte> stagedRead(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto rStaged = makeTrackedReadTransfer(wb, file.fd(), kTestPageBytes, stagedRead.data(), kTestPageBytes);
    pool.submit(rStaged);
    rStaged->wait();
    EXPECT_TRUE(rStaged->ok.load());
    EXPECT_EQ(stagedRead, w3Bytes);

    // 3. Delayed background write-through: preflightReadSource triggers UrgentReaderCallback to promote it promptly.
    pool.delayBackground(std::chrono::seconds(10));
    auto bg = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes * 2, bgBytes.data(), kTestPageBytes, true,
        /*tryStage=*/false, /*isBackground=*/true);
    pool.submit(bg);
    auto const bgStart = std::chrono::steady_clock::now();
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), kTestPageBytes * 2));
    EXPECT_LT(std::chrono::steady_clock::now() - bgStart, std::chrono::seconds(2));
    bg->wait();

    pool.delayBackground(std::chrono::seconds(0));
    pool.delayFlushes(std::chrono::seconds(0));
    pool.waitIdle();
    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, LateW1FlushCannotOverwriteNewerW2)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const w1Bytes = makePattern(kTestPageBytes, 121);
    auto const w2Bytes = makePattern(kTestPageBytes, 122);
    auto const w3Bytes = makePattern(kTestPageBytes, 123);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 4));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // Pause W1's flush inside the physical write hook, then issue W2 on the same slot.
    std::promise<void> w1Entered;
    std::promise<void> w1Release;
    auto w1EnteredFuture = w1Entered.get_future();
    auto w1ReleaseFuture = w1Release.get_future();
    std::atomic<bool> hookedOnce{false};
    std::atomic<bool> w1Released{false};
    auto releaseW1 = [&]()
    {
        if (!w1Released.exchange(true))
        {
            w1Release.set_value();
        }
    };

    struct FlushHookGuard
    {
        DiskWriteBehindCore& wb;
        DiskIoPoolCore& pool;
        std::function<void()> release;

        ~FlushHookGuard()
        {
            release();
            wb.setPhysicalWriteHookForTesting(nullptr);
            pool.delayFlushes(std::chrono::seconds(0));
            pool.waitIdle();
        }
    } w1HookGuard{wb, pool, releaseW1};

    wb.setPhysicalWriteHookForTesting(
        [&](int fd, ssize_t pos, uint64_t /*seq*/, bool isFlush)
        {
            if (isFlush && fd == file.fd() && pos == 0 && !hookedOnce.exchange(true))
            {
                w1Entered.set_value();
                w1ReleaseFuture.wait_for(std::chrono::seconds(5));
            }
        });

    auto w1 = makeTrackedWriteTransfer(wb, file.fd(), 0, w1Bytes.data(), kTestPageBytes, true, true);
    pool.submit(w1);
    w1->wait();
    ASSERT_EQ(w1EnteredFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);

    // While W1's flush is in flight, overwrite slot 0 with direct write W2. W2 must wait for W1's active physical
    // thread to drain and then overwrite disk with W2 so W1 can never clobber W2.
    auto w2 = makeTrackedWriteTransfer(wb, file.fd(), 0, w2Bytes.data(), kTestPageBytes, true, /*tryStage=*/false);
    pool.submit(w2);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_FALSE(w2->completed.load());

    releaseW1();
    w2->wait();
    pool.waitIdle();
    wb.setPhysicalWriteHookForTesting(nullptr);
    EXPECT_TRUE(w2->ok.load());

    std::vector<std::byte> diskCheck(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(file.fd(), 0, diskCheck.data(), kTestPageBytes));
    EXPECT_EQ(diskCheck, w2Bytes);

    // Delayed W2 staged flush superseded by newer sync write W3 on the same slot.
    pool.delayFlushes(std::chrono::seconds(5));
    auto w2Staged = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, w2Bytes.data(), kTestPageBytes, true, true);
    pool.submit(w2Staged);
    w2Staged->wait();

    uint64_t fg = 0;
    std::shared_ptr<DiskWriteBehindInstance> fi;
    auto w3Slot = wb.prepareWriteSlot(file.fd(), kTestPageBytes, true, fg, fi);
    EXPECT_TRUE(wb.writePageSync(w3Slot, file.fd(), fg, kTestPageBytes, w3Bytes.data(), kTestPageBytes));

    pool.delayFlushes(std::chrono::seconds(0));
    pool.waitIdle();

    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes, diskCheck.data(), kTestPageBytes));
    EXPECT_EQ(diskCheck, w3Bytes);

    // Direct-write fallback W1 paused right before physical pwrite must also serialize before newer W2 so W1 can never
    // clobber W2 on disk.
    std::promise<void> dw1Entered;
    std::promise<void> dw1Release;
    auto dw1EnteredFuture = dw1Entered.get_future();
    auto dw1ReleaseFuture = dw1Release.get_future();
    std::atomic<bool> directHookedOnce{false};
    std::atomic<bool> dw1Released{false};
    auto releaseDw1 = [&]()
    {
        if (!dw1Released.exchange(true))
        {
            dw1Release.set_value();
        }
    };
    FlushHookGuard dw1HookGuard{wb, pool, releaseDw1};
    wb.setPhysicalWriteHookForTesting(
        [&](int fd, ssize_t pos, uint64_t /*seq*/, bool isFlush)
        {
            if (!isFlush && fd == file.fd() && pos == 0 && !directHookedOnce.exchange(true))
            {
                dw1Entered.set_value();
                dw1ReleaseFuture.wait_for(std::chrono::seconds(5));
            }
        });

    auto dw1 = makeTrackedWriteTransfer(wb, file.fd(), 0, w1Bytes.data(), kTestPageBytes, true, /*tryStage=*/false);
    pool.submit(dw1);
    ASSERT_EQ(dw1EnteredFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);

    auto dw2 = makeTrackedWriteTransfer(wb, file.fd(), 0, w3Bytes.data(), kTestPageBytes, true, /*tryStage=*/false);
    pool.submit(dw2);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_FALSE(dw2->completed.load());

    releaseDw1();
    dw1->wait();
    dw2->wait();
    pool.waitIdle();
    wb.setPhysicalWriteHookForTesting(nullptr);
    EXPECT_TRUE(dw1->ok.load());
    EXPECT_TRUE(dw2->ok.load());

    ASSERT_TRUE(diskReadAll(file.fd(), 0, diskCheck.data(), kTestPageBytes));
    EXPECT_EQ(diskCheck, w3Bytes);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, FlushPermanentFailurePreservesValidStagedCopy)
{
    TempFile file(static_cast<size_t>(kTestPageBytes));
    auto const oldBytes = makePattern(kTestPageBytes, 131);
    auto const newBytes = makePattern(kTestPageBytes, 132);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 2));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // Exhaust all flush retry attempts quickly.
    pool.setFlushRetryPolicyForTesting(/*maxAttempts=*/3, std::chrono::milliseconds(5));
    setInjectedDiskWriteFailures(5);
    auto w2 = makeTrackedWriteTransfer(wb, file.fd(), 0, newBytes.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(w2->hasStagedTasks());
    pool.submit(w2);
    w2->wait();
    pool.waitIdle();
    setInjectedDiskWriteFailures(0);

    auto const st = wb.stats(false);
    EXPECT_GE(st.flushPermanentFailures, 1u);
    EXPECT_EQ(st.stagedPages, 1u);
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));

    // Both async and sync reads must still serve valid newBytes from staging (never stale oldBytes from disk).
    std::vector<std::byte> asyncOut(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto rAsync = makeTrackedReadTransfer(wb, file.fd(), 0, asyncOut.data(), kTestPageBytes);
    pool.submit(rAsync);
    rAsync->wait();
    EXPECT_TRUE(rAsync->ok.load());
    EXPECT_EQ(asyncOut, newBytes);

    std::vector<std::byte> syncOut(static_cast<size_t>(kTestPageBytes), std::byte{0});
    EXPECT_TRUE(wb.readPageSync(file.fd(), 0, syncOut.data(), kTestPageBytes));
    EXPECT_EQ(syncOut, newBytes);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, SyncWriteAndDiskToDiskFailureRejectSubsequentReads)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const oldBytes = makePattern(kTestPageBytes, 141);
    auto const newBytes = makePattern(kTestPageBytes, 142);
    auto const poisonBytes = std::vector<std::byte>(static_cast<size_t>(kTestPageBytes), std::byte{0xEE});
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kTestPageBytes));
    ASSERT_TRUE(diskWriteAll(file.fd(), kTestPageBytes, oldBytes.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    auto inst = wb.registerInstance(0);
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // 1. Untracked synchronous write failure (zero-quota instance) still marks slot kFailed.
    setInjectedDiskWriteFailures(1);
    EXPECT_FALSE(wb.writePageSync(nullptr, file.fd(), gen, 0, newBytes.data(), kTestPageBytes));
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));
    std::vector<std::byte> syncOut = poisonBytes;
    EXPECT_FALSE(wb.readPageSync(file.fd(), 0, syncOut.data(), kTestPageBytes));
    EXPECT_EQ(syncOut, poisonBytes);

    // 2. Disk-to-disk copy whose source read fails cancels the prepared destination slot as kFailed.
    uint64_t dstGen = 0;
    std::shared_ptr<DiskWriteBehindInstance> dstInst;
    auto dstSlot = wb.prepareWriteSlot(file.fd(), kTestPageBytes, true, dstGen, dstInst);
    ASSERT_NE(dstSlot, nullptr);
    std::vector<std::byte> tmp(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_FALSE(wb.readPageSync(file.fd(), 0, tmp.data(), kTestPageBytes));
    wb.cancelPreparedWrite(dstSlot, /*markFailed=*/true);

    EXPECT_FALSE(wb.preflightReadSource(file.fd(), kTestPageBytes));
    std::vector<std::byte> dstOut = poisonBytes;
    EXPECT_FALSE(wb.readPageSync(file.fd(), kTestPageBytes, dstOut.data(), kTestPageBytes));
    EXPECT_EQ(dstOut, poisonBytes);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, BufferPoolReusesWithoutChurnAndRespectsProcessCap)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 4));
    auto const p1 = makePattern(kTestPageBytes, 151);
    auto const p2 = makePattern(kTestPageBytes * 2, 152);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    size_t const cap = static_cast<size_t>(kTestPageBytes * 2);
    auto inst = wb.registerInstance(cap);
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    for (int round = 0; round < 20; ++round)
    {
        auto w = makeTrackedWriteTransfer(wb, file.fd(), 0, p1.data(), kTestPageBytes, true, true);
        ASSERT_TRUE(w->hasStagedTasks());
        pool.submit(w);
        w->wait();
        pool.waitIdle();
    }

    auto const st = wb.stats(false);
    EXPECT_LE(st.peakPhysicalBytes, cap);
    EXPECT_LE(st.bufferAllocations, 2u);
    EXPECT_GE(st.bufferReuses, 18u);
    EXPECT_EQ(st.logicalReservedBytes, 0u);
    EXPECT_EQ(st.liveAllocatedBytes, 0u);
    EXPECT_LE(st.freeBytes, cap);

    // Switching to a 2x page size under the same 2-page cap must evict idle 1-page buffers so physical total stays <=
    // C.
    auto wBig = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes * 2, p2.data(), kTestPageBytes * 2, true, true);
    ASSERT_TRUE(wBig->hasStagedTasks());
    pool.submit(wBig);
    wBig->wait();
    pool.waitIdle();

    auto const stAfter = wb.stats(false);
    EXPECT_LE(stAfter.peakPhysicalBytes, cap);
    EXPECT_LE(stAfter.liveAllocatedBytes + stAfter.allocatingBytes + stAfter.freeBytes, cap);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, MultiInstanceProcessCapZeroQuotaIsolationAndExitTrim)
{
    TempFile fileA(static_cast<size_t>(kTestPageBytes * 2));
    TempFile fileB(static_cast<size_t>(kTestPageBytes * 2));
    TempFile fileC(static_cast<size_t>(kTestPageBytes * 2));
    auto const dataA = makePattern(kTestPageBytes, 161);
    auto const dataB = makePattern(kTestPageBytes, 162);
    auto const dataC = makePattern(kTestPageBytes, 163);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    size_t const cap = static_cast<size_t>(kTestPageBytes * 2);
    auto instA = wb.registerInstance(cap);
    auto instB = wb.registerInstance(cap * 2); // clamped to process cap C
    auto instC = wb.registerInstance(0);       // zero-quota instance strictly bypasses staging

    EXPECT_EQ(wb.processCapacityBytes(), cap);
    EXPECT_EQ(instA->effectiveLimit, cap);
    EXPECT_EQ(instB->effectiveLimit, cap);
    EXPECT_EQ(instC->effectiveLimit, 0u);

    uint64_t const genA = wb.registerFile(fileA.fd(), instA);
    uint64_t const genB = wb.registerFile(fileB.fd(), instB);
    uint64_t const genC = wb.registerFile(fileC.fd(), instC);

    // Instance C strictly bypasses staging even when A and B leave the pool completely free.
    auto wC = makeTrackedWriteTransfer(wb, fileC.fd(), 0, dataC.data(), kTestPageBytes, /*requireSlot=*/false, true);
    EXPECT_FALSE(wC->hasStagedTasks());
    EXPECT_EQ(wC->writes[0].slot, nullptr);
    pool.submit(wC);
    wC->wait();
    EXPECT_TRUE(wC->ok.load());
    EXPECT_EQ(wb.stats(false).stagedPages, 0u);
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);

    // A + B share process cap C (2 pages total): 3rd concurrent staged write must fall back cleanly without exceeding
    // C.
    pool.delayFlushes(std::chrono::seconds(5));
    auto wA0 = makeTrackedWriteTransfer(wb, fileA.fd(), 0, dataA.data(), kTestPageBytes, true, true);
    auto wB0 = makeTrackedWriteTransfer(wb, fileB.fd(), 0, dataB.data(), kTestPageBytes, true, true);
    auto wB1 = makeTrackedWriteTransfer(wb, fileB.fd(), kTestPageBytes, dataB.data(), kTestPageBytes, true, true);
    EXPECT_TRUE(wA0->hasStagedTasks());
    EXPECT_TRUE(wB0->hasStagedTasks());
    EXPECT_FALSE(wB1->hasStagedTasks());

    pool.submit(wA0);
    pool.submit(wB0);
    pool.submit(wB1);
    wA0->wait();
    wB0->wait();
    wB1->wait();
    EXPECT_LE(wb.stats(false).logicalReservedBytes, cap);
    EXPECT_LE(wb.stats(false).peakPhysicalBytes, cap);

    pool.delayFlushes(std::chrono::seconds(0));
    pool.waitIdle();

    // Unregistering A while B is still live keeps process cap and idle pool alive.
    wb.discardPages(fileA.fd(), 0, genA);
    wb.unregisterFile(fileA.fd(), genA);
    wb.unregisterInstance(std::move(instA));
    EXPECT_EQ(wb.processCapacityBytes(), cap);
    EXPECT_GT(wb.stats(false).freeBytes, 0u);

    // Unregistering B (the last positive instance) trims all idle buffers while preserving the process-lifetime cap C.
    wb.discardPages(fileB.fd(), 0, genB);
    wb.unregisterFile(fileB.fd(), genB);
    wb.unregisterInstance(std::move(instB));
    EXPECT_EQ(wb.processCapacityBytes(), cap);
    EXPECT_EQ(wb.stats(false).activePositiveInstances, 0u);
    EXPECT_EQ(wb.stats(false).freeBytes, 0u);

    // A later positive instance still honors the process-lifetime cap C.
    auto instD = wb.registerInstance(cap * 3);
    EXPECT_EQ(instD->effectiveLimit, cap);
    wb.unregisterInstance(std::move(instD));
    EXPECT_EQ(wb.stats(false).freeBytes, 0u);

    wb.discardPages(fileC.fd(), 0, genC);
    wb.unregisterFile(fileC.fd(), genC);
    wb.unregisterInstance(std::move(instC));
}

TEST(DiskIoCoreTest, DiscardPagesDrainsAndShrinkRetiresStagedFlushesAndFdReuse)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const data = makePattern(kTestPageBytes, 171);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 2));
    uint64_t const gen1 = wb.registerFile(file.fd(), inst);

    pool.delayFlushes(std::chrono::seconds(5));
    auto w = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, data.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(w->hasStagedTasks());
    pool.submit(w);
    w->wait();
    EXPECT_EQ(wb.stagedPageCount(), 1u);

    // Shrink file to 1 page: discardPages + purgeRetiredFlushes must retire the queued flush so it cannot re-grow file.
    wb.discardPages(file.fd(), kTestPageBytes, gen1);
    pool.purgeRetiredFlushes();
    ASSERT_EQ(::ftruncate(file.fd(), static_cast<off_t>(kTestPageBytes)), 0);

    pool.delayFlushes(std::chrono::seconds(0));
    pool.waitIdle();

    struct stat st
    {
    };

    ASSERT_EQ(::fstat(file.fd(), &st), 0);
    EXPECT_EQ(static_cast<ssize_t>(st.st_size), kTestPageBytes);
    EXPECT_EQ(wb.stagedPageCount(), 0u);

    // Fd generation prevents stale failure state from leaking across fd reuse.
    setInjectedDiskWriteFailures(1);
    EXPECT_FALSE(wb.writePageSync(nullptr, file.fd(), gen1, 0, data.data(), kTestPageBytes));
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));
    wb.discardPages(file.fd(), 0, gen1);
    wb.unregisterFile(file.fd(), gen1);

    uint64_t const gen2 = wb.registerFile(file.fd(), inst);
    EXPECT_NE(gen2, gen1);
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));

    wb.unregisterFile(file.fd(), gen2);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, StagingWorkerSpliceAndInlineQueueOomAccountingSafe)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 3));
    auto const p0 = makePattern(kTestPageBytes, 181);
    auto const p1 = makePattern(kTestPageBytes, 182);
    auto const p2 = makePattern(kTestPageBytes, 183);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 3));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // Inject queue push failure during staging submit -> triggers runStageTaskInline on caller thread, and another
    // failure during inline flush push -> triggers runFlushInline without leaking logical bytes or blocking workers.
    pool.injectQueuePushFailuresForTesting(2);
    auto w0 = makeTrackedWriteTransfer(wb, file.fd(), 0, p0.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(w0->hasStagedTasks());
    pool.submit(w0);
    w0->wait();
    EXPECT_TRUE(w0->ok.load());

    // Normal worker staging splice path (zero allocation splice kStage -> kFlush).
    auto w1 = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, p1.data(), kTestPageBytes, true, true);
    auto w2 = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes * 2, p2.data(), kTestPageBytes, true, true);
    pool.submit(w1);
    pool.submit(w2);
    w1->wait();
    w2->wait();
    pool.waitIdle();

    EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);
    EXPECT_EQ(wb.stats(false).stagedPages, 0u);

    std::vector<std::byte> out(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(file.fd(), 0, out.data(), kTestPageBytes));
    EXPECT_EQ(out, p0);
    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes, out.data(), kTestPageBytes));
    EXPECT_EQ(out, p1);
    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes * 2, out.data(), kTestPageBytes));
    EXPECT_EQ(out, p2);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, ZeroQuotaFastPathAndResolvedHelpersSixteenThreadBatch)
{
    constexpr size_t kNumPages = 64;
    TempFile posFile(static_cast<size_t>(kTestPageBytes) * 4);
    TempFile zeroFile(static_cast<size_t>(kTestPageBytes) * kNumPages);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(16, /*maxWriters=*/8, /*detach=*/false), 16u);

    auto posInst = wb.registerInstance(static_cast<size_t>(kTestPageBytes) * 4);
    auto zeroInst = wb.registerInstance(0);
    uint64_t const posGen = wb.registerFile(posFile.fd(), posInst);
    uint64_t const zeroGen = wb.registerFile(zeroFile.fd(), zeroInst);

    // Stage one page on the positive instance so hasTrackedState() is true process-wide.
    pool.delayFlushes(std::chrono::hours(1));
    auto const posData = makePattern(kTestPageBytes, 201);
    auto posWrite = makeTrackedWriteTransfer(wb, posFile.fd(), 0, posData.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(posWrite->hasStagedTasks());
    pool.submit(posWrite);
    posWrite->wait();
    ASSERT_TRUE(posWrite->ok.load());
    ASSERT_TRUE(wb.hasTrackedState());
    ASSERT_TRUE(wb.isCleanZeroQuotaInstance(zeroInst));

    // Resolve once for the zero-quota file and verify multi-page async writes + reads bypass slot/pin tracking.
    auto resolvedHandle = wb.resolveFileHandle(zeroFile.fd());
    ASSERT_NE(resolvedHandle, nullptr);
    uint64_t const resolvedGen = resolvedHandle->fileGeneration;
    auto const resolvedInst = resolvedHandle->instance;
    ASSERT_EQ(resolvedGen, zeroGen);
    ASSERT_TRUE(wb.isCleanZeroQuotaInstance(resolvedInst));

    std::vector<std::vector<std::byte>> srcPages;
    srcPages.reserve(kNumPages);
    for (size_t i = 0; i < kNumPages; ++i)
    {
        srcPages.push_back(makePattern(kTestPageBytes, static_cast<uint8_t>(i + 1)));
    }

    auto writeTransfer = std::make_shared<DiskIoTransfer>();
    writeTransfer->isRead = false;
    writeTransfer->writeBehind = &wb;
    writeTransfer->numBytes = kTestPageBytes;
    writeTransfer->writes.reserve(kNumPages);
    for (size_t i = 0; i < kNumPages; ++i)
    {
        ssize_t const pos = static_cast<ssize_t>(i) * kTestPageBytes;
        ASSERT_EQ(wb.prepareWriteSlotResolved(
                      zeroFile.fd(), pos, /*requireSlot=*/false, resolvedGen, resolvedInst, resolvedHandle),
            nullptr);
        writeTransfer->writes.push_back(DiskIoWriteTask{
            zeroFile.fd(), pos, srcPages[i].data(), resolvedGen, nullptr, 0, {}, false, resolvedHandle});
    }
    ASSERT_TRUE(writeTransfer->ensureWriteTaskStates(writeTransfer->writes.size()));
    pool.submit(writeTransfer);
    writeTransfer->wait();
    ASSERT_TRUE(writeTransfer->ok.load());
    EXPECT_EQ(zeroInst->trackedSlots.load(std::memory_order_acquire), 0u);

    std::vector<std::vector<std::byte>> dstPages(kNumPages, std::vector<std::byte>(kTestPageBytes, std::byte{0xCC}));
    auto readTransfer = std::make_shared<DiskIoTransfer>();
    readTransfer->isRead = true;
    readTransfer->writeBehind = &wb;
    readTransfer->numBytes = kTestPageBytes;
    readTransfer->reads.reserve(kNumPages);
    for (size_t i = 0; i < kNumPages; ++i)
    {
        ssize_t const pos = static_cast<ssize_t>(i) * kTestPageBytes;
        ASSERT_TRUE(wb.preflightReadSourceResolved(
            zeroFile.fd(), pos, resolvedGen, resolvedInst, resolvedHandle, kTestPageBytes));
        readTransfer->reads.push_back(
            DiskIoReadTask{dstPages[i].data(), zeroFile.fd(), pos, nullptr, resolvedGen, resolvedHandle});
    }
    pool.submit(readTransfer);
    readTransfer->wait();
    ASSERT_TRUE(readTransfer->ok.load());
    for (size_t i = 0; i < kNumPages; ++i)
    {
        EXPECT_EQ(dstPages[i], srcPages[i]) << "mismatch at page " << i;
    }

    // Even if an untracked write with fileGeneration == 0 fails, recordUntrackedWriteFailure resolves the live
    // fileGeneration and marks the instance tracked so subsequent reads fail closed instead of taking the fast path.
    wb.recordUntrackedWriteFailure(zeroFile.fd(), /*fileGeneration=*/0, /*pos=*/0);
    EXPECT_FALSE(wb.isCleanZeroQuotaInstance(zeroInst));
    EXPECT_FALSE(
        wb.preflightReadSourceResolved(zeroFile.fd(), 0, resolvedGen, resolvedInst, resolvedHandle, kTestPageBytes));

    pool.delayFlushes(std::chrono::seconds(0));
    pool.waitIdle();
    wb.discardPages(zeroFile.fd(), 0, zeroGen);
    wb.discardPages(posFile.fd(), 0, posGen);
    wb.unregisterFile(zeroFile.fd(), zeroGen);
    wb.unregisterFile(posFile.fd(), posGen);
    wb.unregisterInstance(std::move(zeroInst));
    wb.unregisterInstance(std::move(posInst));
}

TEST(DiskIoCoreTest, DiscardPagesBatchedStagedAndLargeFailedRange)
{
    constexpr size_t kStagedCount = 160;
    constexpr size_t kKeepCount = 12;
    TempFile file(static_cast<size_t>(kTestPageBytes) * kStagedCount);

    DiskWriteBehindCore wb;
    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes) * kStagedCount);
    uint64_t const gen = wb.registerFile(file.fd(), inst);
    auto fileHandle = wb.resolveFileHandle(file.fd());
    ASSERT_NE(fileHandle, nullptr);

    for (size_t i = 0; i < kStagedCount; ++i)
    {
        ssize_t const pos = static_cast<ssize_t>(i) * kTestPageBytes;
        ASSERT_TRUE(wb.tryReserveStaging(inst, static_cast<size_t>(kTestPageBytes)));
        auto buf = wb.takeBuffer(static_cast<size_t>(kTestPageBytes));
        std::memset(buf.get(), static_cast<int>(i & 0xFF), static_cast<size_t>(kTestPageBytes));
        auto slot = wb.prepareWriteSlotResolved(file.fd(), pos, /*requireSlot=*/true, gen, inst, fileHandle);
        ASSERT_NE(slot, nullptr);
        uint64_t const seq = wb.activateStagedWrite(slot);
        auto staged = std::make_shared<StagedDiskPage>(wb, inst, std::move(buf), static_cast<size_t>(kTestPageBytes));
        ASSERT_TRUE(wb.publishStagedPage(slot, seq, std::move(staged)));
    }
    EXPECT_EQ(wb.stagedPageCount(), kStagedCount);
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, static_cast<size_t>(kTestPageBytes) * kStagedCount);

    // Discard pages >= kKeepCount (148 staged pages -> exercises multiple 64-item release batches outside mPageMutex).
    wb.discardPages(file.fd(), static_cast<ssize_t>(kKeepCount) * kTestPageBytes, gen);
    EXPECT_EQ(wb.stagedPageCount(), kKeepCount);
    auto midStats = wb.stats(false);
    EXPECT_EQ(midStats.logicalReservedBytes, static_cast<size_t>(kTestPageBytes) * kKeepCount);
    EXPECT_EQ(midStats.releasingBytes, 0u);
    EXPECT_LE(midStats.peakPhysicalBytes, static_cast<size_t>(kTestPageBytes) * kStagedCount);

    std::vector<std::byte> buf(static_cast<size_t>(kTestPageBytes), std::byte{0});
    for (size_t i = 0; i < kKeepCount; ++i)
    {
        ASSERT_TRUE(wb.readPageSync(file.fd(), static_cast<ssize_t>(i) * kTestPageBytes, buf.data(), kTestPageBytes));
        EXPECT_EQ(buf[0], static_cast<std::byte>(i & 0xFF));
    }

    wb.discardPages(file.fd(), 0, gen);
    EXPECT_EQ(wb.stagedPageCount(), 0u);
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);
    EXPECT_EQ(wb.stats(false).releasingBytes, 0u);

    // Large failed-slot range discard (regression for O(N^2) scan).
    constexpr size_t kFailedCount = 4096;
    for (size_t i = 0; i < kFailedCount; ++i)
    {
        wb.recordUntrackedWriteFailure(file.fd(), gen, static_cast<ssize_t>(i) * kTestPageBytes);
    }
    EXPECT_EQ(wb.stats(false).failedPages, kFailedCount);
    wb.discardPages(file.fd(), 0, gen);
    auto endStats = wb.stats(false);
    EXPECT_EQ(endStats.trackedPages, 0u);
    EXPECT_EQ(endStats.failedPages, 0u);
    EXPECT_EQ(endStats.releasingBytes, 0u);

    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
    EXPECT_EQ(wb.stats(false).freeBytes, 0u);
    EXPECT_EQ(wb.stats(false).releasingBytes, 0u);
}

TEST(DiskIoCoreTest, ZeroQuotaUntrackedReadRejectsPriorRealWriteFailureWithoutInjection)
{
    auto runScenario = [](bool mixedWithPositiveInstance, bool forceInlineRead)
    {
        char path[] = "/tmp/kvcm2_zero_ro_XXXXXX";
        int const rwFd = ::mkstemp(path);
        ASSERT_GE(rwFd, 0);
        auto const oldData = makePattern(kTestPageBytes, 0x58); // 'X'
        auto const newData = makePattern(kTestPageBytes, 0x59); // 'Y'
        ASSERT_TRUE(diskWriteAll(rwFd, 0, oldData.data(), kTestPageBytes));
        int const roFd = ::open(path, O_RDONLY);
        ::unlink(path);
        ::close(rwFd);
        ASSERT_GE(roFd, 0);

        DiskWriteBehindCore wb;
        DiskIoPoolCore pool(kTestPageBytes, &wb);
        ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

        std::shared_ptr<DiskWriteBehindInstance> posInst;
        std::shared_ptr<DiskWriteBehindInstance> zeroInst;
        std::unique_ptr<TempFile> posFile;
        uint64_t posGen = 0;
        uint64_t zeroGen = 0;
        if (mixedWithPositiveInstance)
        {
            posFile = std::make_unique<TempFile>(static_cast<size_t>(kTestPageBytes) * 2);
            posInst = wb.registerInstance(static_cast<size_t>(kTestPageBytes) * 2);
            posGen = wb.registerFile(posFile->fd(), posInst);
            zeroInst = wb.registerInstance(0);
            zeroGen = wb.registerFile(roFd, zeroInst);
        }

        // Assemble both W (untracked, slot=nullptr) and R (untracked, pin=nullptr) BEFORE W runs, mirroring stream
        // submission on the zero-quota fast path with no failure injection configured.
        auto writeTransfer = std::make_shared<DiskIoTransfer>();
        writeTransfer->isRead = false;
        writeTransfer->writeBehind = &wb;
        writeTransfer->numBytes = kTestPageBytes;
        writeTransfer->writes.push_back(DiskIoWriteTask{roFd, 0, newData.data(), zeroGen, nullptr, 0});

        auto const sentinel = makePattern(kTestPageBytes, 0x5A);
        auto readDst = sentinel;
        auto readTransfer = std::make_shared<DiskIoTransfer>();
        readTransfer->isRead = true;
        readTransfer->writeBehind = &wb;
        readTransfer->numBytes = kTestPageBytes;
        readTransfer->reads.push_back(DiskIoReadTask{readDst.data(), roFd, 0, nullptr, zeroGen});

        // Stream order: W executes and fails with real EBADF on O_RDONLY fd, then R executes.
        pool.submit(writeTransfer);
        writeTransfer->wait();
        EXPECT_FALSE(writeTransfer->ok.load(std::memory_order_acquire));
        EXPECT_FALSE(wb.preflightReadSource(roFd, 0));

        if (forceInlineRead)
        {
            pool.injectQueuePushFailuresForTesting(1);
        }
        pool.submit(readTransfer);
        readTransfer->wait();
        EXPECT_FALSE(readTransfer->ok.load(std::memory_order_acquire));
        EXPECT_EQ(readDst, sentinel);
        EXPECT_GE(wb.stats(false).rejectedFailedReads, 1u);

        pool.waitIdle();
        wb.discardPages(roFd, 0, zeroGen);
        if (mixedWithPositiveInstance)
        {
            wb.unregisterFile(roFd, zeroGen);
            wb.unregisterInstance(std::move(zeroInst));
            wb.discardPages(posFile->fd(), 0, posGen);
            wb.unregisterFile(posFile->fd(), posGen);
            wb.unregisterInstance(std::move(posInst));
        }
        ::close(roFd);
    };

    runScenario(/*mixedWithPositiveInstance=*/false, /*forceInlineRead=*/false);
    runScenario(/*mixedWithPositiveInstance=*/false, /*forceInlineRead=*/true);
    runScenario(/*mixedWithPositiveInstance=*/true, /*forceInlineRead=*/false);
    runScenario(/*mixedWithPositiveInstance=*/true, /*forceInlineRead=*/true);
}

TEST(DiskIoCoreTest, OverdueFlushSharesRequiredWritePriority)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 6));
    auto const seed = makePattern(kTestPageBytes, 151);
    auto const flush0Data = makePattern(kTestPageBytes, 152);
    auto const flush1Data = makePattern(kTestPageBytes, 153);
    auto const flush2Data = makePattern(kTestPageBytes, 154);
    auto const blockerData = makePattern(kTestPageBytes, 155);
    auto const directData = makePattern(kTestPageBytes, 156);
    ASSERT_TRUE(diskWriteAll(file.fd(), kTestPageBytes, seed.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(1, /*maxWriters=*/1, /*detach=*/false), 1u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 2));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    // Part 1: an overdue flush (> 10ms, < 100ms) runs ahead of waiting reads instead of waiting 100ms.
    // On a 1-worker pool, readTransfer->onComplete runs on the worker before it can pop the next piece,
    // so observing stagedPageCount() == 0 proves flush0 completed before readTransfer was dequeued.
    pool.delayFlushes(std::chrono::seconds(5));
    auto stage0 = makeTrackedWriteTransfer(wb, file.fd(), 0, flush0Data.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(stage0->hasStagedTasks());
    pool.submit(stage0);
    stage0->wait();

    (void) pool.writeCapStats(/*reset=*/true);
    pool.holdWrites(std::chrono::seconds(5));
    auto blocker = makeWriteTransfer(file.fd(), kTestPageBytes * 2, blockerData.data(), kTestPageBytes);
    pool.submit(blocker);
    ASSERT_TRUE(waitForPeakWriters(pool, 1, std::chrono::seconds(2)));

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    pool.delayFlushes(std::chrono::seconds(0));

    std::vector<std::byte> readBack(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto readTransfer = makeReadTransfer(file.fd(), kTestPageBytes, readBack.data(), kTestPageBytes);
    size_t stagedWhenReadCompleted = 999;
    readTransfer->onComplete = [&](DiskIoTransfer&) { stagedWhenReadCompleted = wb.stagedPageCount(); };
    pool.submit(readTransfer);

    pool.holdWrites(std::chrono::seconds(0));
    blocker->wait();
    readTransfer->wait();
    pool.waitIdle();

    EXPECT_TRUE(readTransfer->ok.load());
    EXPECT_EQ(readBack, seed);
    EXPECT_EQ(stagedWhenReadCompleted, 0u);

    std::vector<std::byte> diskVerify(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(file.fd(), 0, diskVerify.data(), kTestPageBytes));
    EXPECT_EQ(diskVerify, flush0Data);

    // Part 2a: an older ready flush runs FIFO ahead of a newer direct write (mWrites does not starve mFlush).
    pool.delayFlushes(std::chrono::seconds(5));
    auto stage1
        = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes * 3, flush1Data.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(stage1->hasStagedTasks());
    pool.submit(stage1);
    stage1->wait();

    (void) pool.writeCapStats(/*reset=*/true);
    pool.holdWrites(std::chrono::seconds(5));
    auto blocker2 = makeWriteTransfer(file.fd(), kTestPageBytes * 2, blockerData.data(), kTestPageBytes);
    pool.submit(blocker2);
    ASSERT_TRUE(waitForPeakWriters(pool, 1, std::chrono::seconds(2)));

    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    auto newerDirect = makeWriteTransfer(file.fd(), kTestPageBytes * 4, directData.data(), kTestPageBytes);
    size_t stagedWhenNewerDirectCompleted = 999;
    newerDirect->onComplete = [&](DiskIoTransfer&) { stagedWhenNewerDirectCompleted = wb.stagedPageCount(); };
    pool.submit(newerDirect);
    pool.delayFlushes(std::chrono::seconds(0));
    pool.holdWrites(std::chrono::seconds(0));

    blocker2->wait();
    newerDirect->wait();
    pool.waitIdle();

    EXPECT_TRUE(newerDirect->ok.load());
    EXPECT_EQ(stagedWhenNewerDirectCompleted, 0u);

    // Part 2b: symmetrically, an older direct write runs FIFO ahead of a newer ready flush.
    (void) pool.writeCapStats(/*reset=*/true);
    pool.holdWrites(std::chrono::seconds(5));
    auto blocker3 = makeWriteTransfer(file.fd(), kTestPageBytes * 2, blockerData.data(), kTestPageBytes);
    pool.submit(blocker3);
    ASSERT_TRUE(waitForPeakWriters(pool, 1, std::chrono::seconds(2)));

    auto olderDirect = makeWriteTransfer(file.fd(), kTestPageBytes * 4, directData.data(), kTestPageBytes);
    size_t stagedWhenOlderDirectCompleted = 999;
    olderDirect->onComplete = [&](DiskIoTransfer&) { stagedWhenOlderDirectCompleted = wb.stagedPageCount(); };
    pool.submit(olderDirect);

    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    pool.delayFlushes(std::chrono::seconds(5));
    // With the single worker parked in blocker3, inject one queue push failure so stage2 stages inline on this
    // thread and queues its flush strictly after olderDirect.
    pool.injectQueuePushFailuresForTesting(1);
    auto stage2
        = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes * 5, flush2Data.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(stage2->hasStagedTasks());
    pool.submit(stage2);
    stage2->wait();
    ASSERT_EQ(wb.stagedPageCount(), 1u);

    pool.delayFlushes(std::chrono::seconds(0));
    pool.holdWrites(std::chrono::seconds(0));
    blocker3->wait();
    olderDirect->wait();
    pool.waitIdle();

    EXPECT_TRUE(olderDirect->ok.load());
    EXPECT_EQ(stagedWhenOlderDirectCompleted, 1u);
    EXPECT_EQ(wb.stagedPageCount(), 0u);

    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes * 3, diskVerify.data(), kTestPageBytes));
    EXPECT_EQ(diskVerify, flush1Data);
    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes * 5, diskVerify.data(), kTestPageBytes));
    EXPECT_EQ(diskVerify, flush2Data);

    // Part 3: an overdue flush still respects maxWriters so reads bypass capped writers on a multi-worker pool.
    pool.stop();
    DiskIoPoolCore capPool(kTestPageBytes, &wb);
    ASSERT_EQ(capPool.start(2, /*maxWriters=*/1, /*detach=*/false), 2u);
    capPool.delayFlushes(std::chrono::seconds(5));
    auto stage3 = makeTrackedWriteTransfer(wb, file.fd(), 0, flush0Data.data(), kTestPageBytes, true, true);
    ASSERT_TRUE(stage3->hasStagedTasks());
    capPool.submit(stage3);
    stage3->wait();

    (void) capPool.writeCapStats(/*reset=*/true);
    capPool.holdWrites(std::chrono::seconds(5));
    auto blocker4 = makeWriteTransfer(file.fd(), kTestPageBytes * 2, blockerData.data(), kTestPageBytes);
    capPool.submit(blocker4);
    ASSERT_TRUE(waitForPeakWriters(capPool, 1, std::chrono::seconds(2)));

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    capPool.delayFlushes(std::chrono::seconds(0));

    auto capRead = makeReadTransfer(file.fd(), kTestPageBytes, readBack.data(), kTestPageBytes);
    capPool.submit(capRead);
    capRead->wait();
    EXPECT_TRUE(capRead->ok.load());
    EXPECT_EQ(wb.stagedPageCount(), 1u);
    auto const capStats = capPool.writeCapStats(false);
    EXPECT_EQ(capStats.peakWriters, 1u);
    EXPECT_GE(capStats.readsPastCappedWrites, 1u);

    capPool.holdWrites(std::chrono::seconds(0));
    blocker4->wait();
    capPool.waitIdle();
    EXPECT_EQ(wb.stagedPageCount(), 0u);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, FlushRetryBackoffDoesNotBlockFreshFlushes)
{
    // Part 1: Deterministic workerless scheduler verification with explicit steady_clock timestamps.
    {
        constexpr auto kRetryDelay = std::chrono::milliseconds(800);
        constexpr auto kOneTick = std::chrono::steady_clock::duration{1};

        DiskIoPoolCore peerPool(kTestPageBytes, nullptr);
        DiskIoPoolCoreTestPeer::setMaxWriters(peerPool, 1);
        DiskIoPoolCoreTestPeer::setWritersRunning(peerPool, 1);
        peerPool.setFlushRetryPolicyForTesting(/*maxAttempts=*/3, kRetryDelay);
        DiskIoPoolCoreTestPeer::setFlushDelay(peerPool, kOneTick);

        auto retryNode = DiskIoPoolCoreTestPeer::makeFlushPiece(
            /*flushSeq=*/10, std::chrono::steady_clock::time_point{}, std::chrono::steady_clock::duration{0});
        auto const tBefore = std::chrono::steady_clock::now();
        DiskIoPoolCoreTestPeer::requeueFlushRetry(peerPool, retryNode);
        auto const tAfter = std::chrono::steady_clock::now();

        auto const retryQueued = DiskIoPoolCoreTestPeer::flushQueuedAt(peerPool, 0);
        EXPECT_GE(retryQueued, tBefore);
        EXPECT_LE(retryQueued, tAfter);

        auto freshNode = DiskIoPoolCoreTestPeer::makeFlushPiece(
            /*flushSeq=*/20, retryQueued, std::chrono::steady_clock::duration{0});
        DiskIoPoolCoreTestPeer::pushFlush(peerPool, freshNode);

        auto const freshDeadline = retryQueued + kOneTick;
        EXPECT_FALSE(DiskIoPoolCoreTestPeer::hasWork(peerPool, retryQueued));
        EXPECT_EQ(DiskIoPoolCoreTestPeer::earliestFlushReadyAt(peerPool), freshDeadline);
        ASSERT_TRUE(DiskIoPoolCoreTestPeer::hasWork(peerPool, freshDeadline));

        bool isWrite = false;
        auto popped = DiskIoPoolCoreTestPeer::popNext(peerPool, freshDeadline, isWrite);
        EXPECT_TRUE(isWrite);
        EXPECT_EQ(popped.kind, DiskIoPoolCoreTestPeer::QueueKind::kFlush);
        EXPECT_EQ(popped.flushSeq, 20u);

        // Retry piece remains alone with deadline == retryQueued + kRetryDelay.
        auto const retryDeadline = retryQueued + kRetryDelay;
        EXPECT_EQ(DiskIoPoolCoreTestPeer::earliestFlushReadyAt(peerPool), retryDeadline);
        EXPECT_FALSE(DiskIoPoolCoreTestPeer::hasWork(peerPool, retryDeadline - kOneTick));
        ASSERT_TRUE(DiskIoPoolCoreTestPeer::hasWork(peerPool, retryDeadline));
        auto poppedRetry = DiskIoPoolCoreTestPeer::popNext(peerPool, retryDeadline, isWrite);
        EXPECT_TRUE(isWrite);
        EXPECT_EQ(poppedRetry.flushSeq, 10u);
    }

    // Part 2: Real 1-worker recovery with default retry delay and zero sleeps.
    {
        TempFile file(static_cast<size_t>(kTestPageBytes * 2));
        auto const sentinel = makePattern(kTestPageBytes, 160);
        auto const data0 = makePattern(kTestPageBytes, 161);
        auto const data1 = makePattern(kTestPageBytes, 162);
        ASSERT_TRUE(diskWriteAll(file.fd(), 0, sentinel.data(), kTestPageBytes));
        ASSERT_TRUE(diskWriteAll(file.fd(), kTestPageBytes, sentinel.data(), kTestPageBytes));

        DiskWriteBehindCore wb;
        DiskIoPoolCore pool(kTestPageBytes, &wb);
        ASSERT_EQ(pool.start(1, /*maxWriters=*/1, /*detach=*/false), 1u);

        auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 2));
        uint64_t const gen = wb.registerFile(file.fd(), inst);

        struct ResetFaultGuard
        {
            ~ResetFaultGuard() noexcept
            {
                setInjectedDiskWriteFailures(0);
            }
        } resetFault;

        auto stage0 = makeTrackedWriteTransfer(wb, file.fd(), 0, data0.data(), kTestPageBytes, true, true);
        ASSERT_TRUE(stage0->hasStagedTasks());
        setInjectedDiskWriteFailures(1);
        pool.submit(stage0);
        stage0->wait();

        std::atomic<bool> freshOnCompleteRan{false};
        auto stage1 = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, data1.data(), kTestPageBytes, true, true);
        ASSERT_TRUE(stage1->hasStagedTasks());
        stage1->onComplete
            = [&](DiskIoTransfer&) noexcept { freshOnCompleteRan.store(true, std::memory_order_release); };
        pool.submit(stage1);
        stage1->wait();
        EXPECT_TRUE(freshOnCompleteRan.load(std::memory_order_acquire));

        pool.waitIdle();
        EXPECT_EQ(injectedDiskWriteFailuresRemaining(), 0u);
        EXPECT_EQ(wb.stagedPageCount(), 0u);

        std::vector<std::byte> diskVerify(static_cast<size_t>(kTestPageBytes), std::byte{0});
        ASSERT_TRUE(diskReadAll(file.fd(), 0, diskVerify.data(), kTestPageBytes));
        EXPECT_EQ(diskVerify, data0);
        ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes, diskVerify.data(), kTestPageBytes));
        EXPECT_EQ(diskVerify, data1);

        wb.discardPages(file.fd(), 0, gen);
        wb.unregisterFile(file.fd(), gen);
        wb.unregisterInstance(std::move(inst));
    }
}

TEST(DiskWriteBehindCoreTest, UntrackedZeroGenOverwriteClearsPriorFailure)
{
    TempFile file(kTestPageBytes * 4);
    DiskWriteBehindCore wb;
    auto inst = wb.registerInstance(0);
    uint64_t const gen = wb.registerFile(file.fd(), inst);
    ASSERT_NE(gen, 0u);

    auto const data1 = makePattern(kTestPageBytes, 0x31);
    auto const data2 = makePattern(kTestPageBytes, 0x62);
    auto const data3 = makePattern(kTestPageBytes, 0x93);
    std::vector<std::byte> readBuf(kTestPageBytes);

    // 1. Sync zero-quota overwrite with pre-captured fileGeneration=0 clears a prior failed state.
    wb.recordUntrackedWriteFailure(file.fd(), 0, 0);
    EXPECT_EQ(wb.stats().failedPages, 1u);
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));
    EXPECT_EQ(wb.stats().rejectedFailedReads, 1u);
    EXPECT_FALSE(wb.readPageSync(file.fd(), 0, readBuf.data(), kTestPageBytes));
    EXPECT_EQ(wb.stats().rejectedFailedReads, 2u);

    ASSERT_TRUE(wb.writePageSync(nullptr, file.fd(), /*fileGeneration=*/0, 0, data1.data(), kTestPageBytes));
    EXPECT_EQ(wb.stats().failedPages, 0u);
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));
    ASSERT_TRUE(wb.readPageSync(file.fd(), 0, readBuf.data(), kTestPageBytes));
    EXPECT_EQ(readBuf, data1);

    // 2. Async multi-piece writes on a previously failed zero-quota page:
    //    - a genuinely stale untracked write (submitted before a newer failure) must NOT clear that newer failure;
    //    - a tracked overwrite (allocated via prepareWriteSlotResolved because hasTrackedState() is true):
    //      * partial failure keeps kFailed intact;
    //      * full success clears kFailed cleanly and restores readable data.
    DiskIoPoolCore pool(kTestPageBytes / 2, &wb);
    ASSERT_EQ(pool.start(2, 0, /*detached=*/false), 2u);

    auto staleUntrackedTx = makeWriteTransfer(file.fd(), kTestPageBytes, data2.data(), kTestPageBytes);
    pool.holdWrites(std::chrono::milliseconds(100));
    pool.submit(staleUntrackedTx);
    wb.recordUntrackedWriteFailure(file.fd(), 0, kTestPageBytes, wb.nextOrderSeq());
    EXPECT_FALSE(wb.checkUntrackedReadAllowed(file.fd(), kTestPageBytes, 0));
    pool.holdWrites(std::chrono::milliseconds(0));
    staleUntrackedTx->wait();
    EXPECT_TRUE(staleUntrackedTx->ok.load());
    EXPECT_EQ(wb.stats().failedPages, 1u);
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), kTestPageBytes));

    setInjectedDiskWriteFailures(1);
    auto failTx = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, data2.data(), kTestPageBytes,
        /*requireSlot=*/false, /*tryStage=*/false);
    ASSERT_NE(failTx->writes[0].slot, nullptr);
    pool.submit(failTx);
    failTx->wait();
    setInjectedDiskWriteFailures(0);
    EXPECT_FALSE(failTx->ok.load());
    EXPECT_EQ(wb.stats().failedPages, 1u);
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), kTestPageBytes));

    auto okTx = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, data3.data(), kTestPageBytes,
        /*requireSlot=*/false, /*tryStage=*/false);
    ASSERT_NE(okTx->writes[0].slot, nullptr);
    pool.submit(okTx);
    okTx->wait();
    EXPECT_TRUE(okTx->ok.load());
    EXPECT_EQ(wb.stats().failedPages, 0u);
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), kTestPageBytes));
    ASSERT_TRUE(wb.readPageSync(file.fd(), kTestPageBytes, readBuf.data(), kTestPageBytes));
    EXPECT_EQ(readBuf, data3);

    pool.stop();
    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskCacheTierConfigTest, ValidateWriteBehindBounds)
{
    std::string const tmpDir = std::filesystem::temp_directory_path().string();
    constexpr int64_t kMaxBytes = DiskCacheTierConfig::kMaxWriteBehindBytes;
    static_assert(kMaxBytes == (int64_t{1} << 40));

    auto makeConfig = [&](int numIoThreads, int64_t writeBehindBytes)
    {
        DiskCacheTierConfig cfg{};
        cfg.quota = 2048;
        cfg.path = tmpDir;
        cfg.numIoThreads = numIoThreads;
        cfg.writeBehindBytes = writeBehindBytes;
        return cfg;
    };

    auto expectInvalid = [](DiskCacheTierConfig const& cfg, std::string const& expectedSubstr)
    {
        try
        {
            cfg.validate();
            FAIL() << "Expected std::invalid_argument containing: " << expectedSubstr;
        }
        catch (std::invalid_argument const& e)
        {
            EXPECT_NE(std::string(e.what()).find(expectedSubstr), std::string::npos) << "actual: " << e.what();
        }
    };

    EXPECT_NO_THROW(makeConfig(0, 0).validate());
    EXPECT_NO_THROW(makeConfig(4, kMaxBytes).validate());

    std::string const boundsMsg = "writeBehindBytes must be between 0 and " + std::to_string(kMaxBytes);
    expectInvalid(makeConfig(0, -1), boundsMsg);
    expectInvalid(makeConfig(4, kMaxBytes + 1), boundsMsg);
    expectInvalid(makeConfig(0, kMaxBytes), "writeBehindBytes requires numIoThreads > 0");
}

// Regression for zero-quota async writes queued to the same slot before the first fails:
// - W2 submitted after W1 and executing after W1 fails must clear kFailed once all pieces succeed.
// - An older stale untracked write submitted before a newer failure must NOT clear that newer failure.
// - An overlapping untracked write that started before W1 failed must NOT clear kFailed.
TEST(DiskIoCoreTest, ZeroQuotaQueuedAsyncOverwriteRecoversWhileStaleAndOverlappingStayFailed)
{
    constexpr ssize_t kPageBytes = 8192;
    constexpr ssize_t kChunkBytes = 4096;
    TempFile file(static_cast<size_t>(kPageBytes));
    auto const seed = makePattern(kPageBytes, 1);
    auto const badBytes = makePattern(kPageBytes, 2);
    auto const goodBytes = makePattern(kPageBytes, 3);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, seed.data(), kPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kChunkBytes, &wb);
    wb.setStateChangeCallback([&pool]() { pool.onPageStateChanged(); });
    wb.setUrgentReaderCallback([&pool](int fd, ssize_t pos) { pool.promoteSlot(fd, pos); });
    ASSERT_EQ(pool.start(/*numThreads=*/2, /*maxWriters=*/1, /*detach=*/false), 2u);

    auto instZero = wb.registerInstance(0);
    uint64_t const gen = wb.registerFile(file.fd(), instZero);
    auto const cleanup = FuncGuard(
        [&]()
        {
            wb.discardPages(file.fd(), 0, gen);
            wb.unregisterFile(file.fd(), gen);
            wb.unregisterInstance(std::move(instZero));
        });
    auto const stopPool = FuncGuard(
        [&]()
        {
            setInjectedDiskWriteFailures(0);
            pool.holdWrites(std::chrono::milliseconds(0));
            pool.stop();
        });

    // Case 1: Both W1 and W2 prepare against clean zero-quota (slot == nullptr) before W1 executes and fails.
    // maxWriters == 1 ensures W1 executes and fails before W2 begins executing its pieces.
    uint64_t fg1 = 0;
    uint64_t fg2 = 0;
    std::shared_ptr<DiskWriteBehindInstance> inst1;
    std::shared_ptr<DiskWriteBehindInstance> inst2;
    auto slot1 = wb.prepareWriteSlot(file.fd(), 0, /*requireSlot=*/false, fg1, inst1);
    auto slot2 = wb.prepareWriteSlot(file.fd(), 0, /*requireSlot=*/false, fg2, inst2);
    ASSERT_EQ(slot1, nullptr);
    ASSERT_EQ(slot2, nullptr);

    auto w1 = std::make_shared<DiskIoTransfer>();
    w1->numBytes = kPageBytes;
    w1->writes.push_back(DiskIoWriteTask{file.fd(), 0, badBytes.data(), fg1, nullptr, 0});

    auto w2 = std::make_shared<DiskIoTransfer>();
    w2->numBytes = kPageBytes;
    w2->writes.push_back(DiskIoWriteTask{file.fd(), 0, goodBytes.data(), fg2, nullptr, 0});

    setInjectedDiskWriteFailures(1);
    pool.submit(w1);
    pool.submit(w2);
    w1->wait();
    w2->wait();
    pool.waitIdle();

    EXPECT_FALSE(w1->ok.load());
    EXPECT_TRUE(w2->ok.load());
    // W2 wrote all pieces after W1 failed, so kFailed is cleared and reads succeed with goodBytes.
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));
    std::vector<std::byte> readBack(static_cast<size_t>(kPageBytes), std::byte{0});
    EXPECT_TRUE(wb.readPageSync(file.fd(), 0, readBack.data(), kPageBytes));
    EXPECT_EQ(readBack, goodBytes);

    // Case 2: An older untracked write (submitOrder < newer failure) must NEVER clear the newer failure.
    auto wOld = std::make_shared<DiskIoTransfer>();
    wOld->numBytes = kPageBytes;
    wOld->writes.push_back(DiskIoWriteTask{file.fd(), 0, seed.data(), fg1, nullptr, 0});

    // Hold writes briefly so wOld is submitted before a newer failure is recorded, then let wOld complete.
    pool.holdWrites(std::chrono::milliseconds(50));
    pool.submit(wOld);
    uint64_t const newerSubmitOrder = wb.nextOrderSeq();
    wb.recordUntrackedWriteFailure(file.fd(), gen, 0, newerSubmitOrder);
    pool.holdWrites(std::chrono::milliseconds(0));
    wOld->wait();
    pool.waitIdle();

    EXPECT_TRUE(wOld->ok.load());
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

    // Case 3: Repeated piece failures on the same submitOrder still advance failedOrder, so a write that started
    // between the first and second piece failures must stay fail-closed.
    uint64_t const repeatSubmit = wb.nextOrderSeq();
    wb.recordUntrackedWriteFailure(file.fd(), gen, 0, repeatSubmit);
    uint64_t const betweenPiecesStart = wb.nextOrderSeq();
    wb.recordUntrackedWriteFailure(file.fd(), gen, 0, repeatSubmit);
    wb.clearUntrackedWriteFailure(file.fd(), gen, 0, repeatSubmit + 1, betweenPiecesStart);
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

    // A genuinely newer untracked overwrite submitted and started after the failure clears it cleanly.
    auto wRecover = std::make_shared<DiskIoTransfer>();
    wRecover->numBytes = kPageBytes;
    wRecover->writes.push_back(DiskIoWriteTask{file.fd(), 0, goodBytes.data(), fg2, nullptr, 0});
    pool.submit(wRecover);
    wRecover->wait();
    pool.waitIdle();

    EXPECT_TRUE(wRecover->ok.load());
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));
}

// Regression for multi-writer zero-quota overlapping untracked pieces:
// - If W1 piece 0 is still in flight when W1 piece 1 fails, an already-queued untracked W2 that overlaps W1
//   (whether W2 finishes after W1 or completely before W1's stale piece returns) must NOT clear kFailed.
// - A new tracked overwrite prepared after W1's first failure must wait for W1's active piece to exit before
//   writing so the restored page is never torn.
TEST(DiskIoCoreTest, ZeroQuotaConcurrentMultiPieceOverlapPreventsTornRead)
{
    constexpr ssize_t kPageBytes = 8192;
    constexpr ssize_t kChunkBytes = 4096;
    TempFile file(static_cast<size_t>(kPageBytes));
    auto const oldBytes = makePattern(kPageBytes, 1);
    auto const newBytes = makePattern(kPageBytes, 2);
    auto const trackedBytes = makePattern(kPageBytes, 3);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kChunkBytes, &wb);
    wb.setStateChangeCallback([&pool]() { pool.onPageStateChanged(); });
    wb.setUrgentReaderCallback([&pool](int fd, ssize_t pos) { pool.promoteSlot(fd, pos); });
    ASSERT_EQ(pool.start(/*numThreads=*/2, /*maxWriters=*/2, /*detach=*/false), 2u);

    auto instZero = wb.registerInstance(0);
    uint64_t const gen = wb.registerFile(file.fd(), instZero);
    auto const cleanup = FuncGuard(
        [&]()
        {
            wb.discardPages(file.fd(), 0, gen);
            wb.unregisterFile(file.fd(), gen);
            wb.unregisterInstance(std::move(instZero));
        });

    std::mutex hookMu;
    std::condition_variable hookCv;
    bool w1Piece0Paused = false;
    bool releaseW1Piece0 = false;
    bool delayW2Piece1UntilW1Done = false;
    bool w2Piece1Paused = false;
    bool w1Piece0Done = false;
    uint64_t w1Order = 0;
    uint64_t w2Order = 0;
    bool timedOut = false;

    auto const stopPool = FuncGuard(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lock(hookMu);
                releaseW1Piece0 = true;
                w1Piece0Done = true;
                w2Piece1Paused = true;
            }
            hookCv.notify_all();
            pool.holdWrites(std::chrono::milliseconds(0));
            wb.setPhysicalWriteHookForTesting(nullptr);
            setInjectedDiskWriteFailures(0);
            pool.stop();
        });

    auto waitFlag = [&](std::unique_lock<std::mutex>& lock, bool const& flag)
    {
        if (!hookCv.wait_for(lock, std::chrono::seconds(2), [&]() { return flag; }))
        {
            timedOut = true;
        }
    };

    wb.setPhysicalWriteHookForTesting(
        [&](int /*fd*/, ssize_t pos, uint64_t seq, bool /*isFlush*/)
        {
            std::unique_lock<std::mutex> lock(hookMu);
            if (seq == w1Order && pos == 0)
            {
                w1Piece0Paused = true;
                hookCv.notify_all();
                waitFlag(lock, releaseW1Piece0);
            }
            else if (seq == w1Order && pos == kChunkBytes)
            {
                waitFlag(lock, w1Piece0Paused);
                setInjectedDiskWriteFailures(1);
            }
            else if (seq == w2Order && pos == kChunkBytes && delayW2Piece1UntilW1Done)
            {
                w2Piece1Paused = true;
                hookCv.notify_all();
                waitFlag(lock, w1Piece0Done);
            }
        });

    auto makeUntrackedTx = [&](std::vector<std::byte> const& bytes)
    {
        auto t = std::make_shared<DiskIoTransfer>();
        t->numBytes = kPageBytes;
        t->writes.push_back(DiskIoWriteTask{file.fd(), 0, bytes.data(), gen, nullptr, 0});
        return t;
    };

    auto submitW1AndWaitForPiece1Failure = [&]()
    {
        auto w1 = makeUntrackedTx(oldBytes);
        pool.holdWrites(std::chrono::seconds(2));
        pool.submit(w1);
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w1Order = w1->submitOrder;
        }
        pool.holdWrites(std::chrono::milliseconds(0));
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!wb.hasFailureState() && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return w1;
    };

    // Scenario A: W1 piece 0 overlaps W2 piece 0; W2 starts strictly after W1 piece 1 fails and finishes after W1 ->
    // must stay kFailed (no torn read).
    {
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w1Piece0Paused = false;
            releaseW1Piece0 = false;
            delayW2Piece1UntilW1Done = true;
            w2Piece1Paused = false;
            w1Piece0Done = false;
            w1Order = 0;
            w2Order = 0;
            timedOut = false;
        }
        auto w1 = submitW1AndWaitForPiece1Failure();
        ASSERT_TRUE(wb.hasFailureState());

        // W2 was prepared as untracked (slot == nullptr) before W1 failed, and starts executing after W1 piece 1 fails.
        auto w2 = makeUntrackedTx(newBytes);
        pool.holdWrites(std::chrono::seconds(2));
        pool.submit(w2);
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w2Order = w2->submitOrder;
        }
        pool.holdWrites(std::chrono::milliseconds(0));

        {
            std::unique_lock<std::mutex> lock(hookMu);
            waitFlag(lock, w2Piece1Paused);
            releaseW1Piece0 = true;
            hookCv.notify_all();
        }
        w1->wait();
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w1Piece0Done = true;
            hookCv.notify_all();
        }
        w2->wait();
        pool.waitIdle();

        EXPECT_FALSE(timedOut);
        EXPECT_FALSE(w1->ok.load());
        EXPECT_TRUE(w2->ok.load());
        ASSERT_NE(w2->tryWriteTaskState(0), nullptr);
        EXPECT_FALSE(w2->tryWriteTaskState(0)->startedBeforeFailure.load(std::memory_order_acquire));
        EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));
        std::vector<std::byte> dst(static_cast<size_t>(kPageBytes), std::byte{0});
        EXPECT_FALSE(wb.readPageSync(file.fd(), 0, dst.data(), kPageBytes));
    }

    // Reset slot cleanly before Scenario B.
    wb.discardPages(file.fd(), 0, gen);

    // Scenario B: W2 starts after W1 piece 1 fails and finishes all pieces while W1 piece 0 is still active ->
    // preflight must reject both during and after W1 piece 0 completes.
    {
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w1Piece0Paused = false;
            releaseW1Piece0 = false;
            delayW2Piece1UntilW1Done = false;
            w2Piece1Paused = false;
            w1Piece0Done = false;
            w1Order = 0;
            w2Order = 0;
            timedOut = false;
        }
        auto w1 = submitW1AndWaitForPiece1Failure();
        ASSERT_TRUE(wb.hasFailureState());

        auto w2 = makeUntrackedTx(newBytes);
        pool.holdWrites(std::chrono::seconds(2));
        pool.submit(w2);
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w2Order = w2->submitOrder;
        }
        pool.holdWrites(std::chrono::milliseconds(0));

        w2->wait();
        EXPECT_TRUE(w2->ok.load());
        ASSERT_NE(w2->tryWriteTaskState(0), nullptr);
        EXPECT_FALSE(w2->tryWriteTaskState(0)->startedBeforeFailure.load(std::memory_order_acquire));
        // While W1 piece 0 is still active, reads must be rejected immediately.
        EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

        {
            std::lock_guard<std::mutex> lock(hookMu);
            releaseW1Piece0 = true;
            hookCv.notify_all();
        }
        w1->wait();
        pool.waitIdle();

        EXPECT_FALSE(timedOut);
        EXPECT_FALSE(w1->ok.load());
        EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));
        std::vector<std::byte> dst(static_cast<size_t>(kPageBytes), std::byte{0});
        EXPECT_FALSE(wb.readPageSync(file.fd(), 0, dst.data(), kPageBytes));
    }

    // Reset slot cleanly before Scenario C.
    wb.discardPages(file.fd(), 0, gen);

    // Scenario C: W2 is prepared AFTER W1's first piece fails while W1 piece 0 is still active -> W2 gets a tracked
    // slot, waits for W1 piece 0 to exit before touching disk, and restores an untorn page.
    {
        {
            std::lock_guard<std::mutex> lock(hookMu);
            w1Piece0Paused = false;
            releaseW1Piece0 = false;
            delayW2Piece1UntilW1Done = false;
            w2Piece1Paused = false;
            w1Piece0Done = false;
            w1Order = 0;
            w2Order = 0;
            timedOut = false;
        }
        auto w1 = submitW1AndWaitForPiece1Failure();
        ASSERT_EQ(wb.stats().failedPages, 1u);
        EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

        uint64_t fgTracked = 0;
        std::shared_ptr<DiskWriteBehindInstance> instTracked;
        auto trackedSlot = wb.prepareWriteSlot(file.fd(), 0, /*requireSlot=*/false, fgTracked, instTracked);
        ASSERT_NE(trackedSlot, nullptr);

        auto wTracked = std::make_shared<DiskIoTransfer>();
        wTracked->numBytes = kPageBytes;
        wTracked->writes.push_back(DiskIoWriteTask{file.fd(), 0, trackedBytes.data(), fgTracked, trackedSlot, 0});
        pool.submit(wTracked);

        // Give workers a moment; wTracked must remain parked while W1 piece 0 still holds activeFailedUntrackedWriters.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_FALSE(wTracked->completed.load(std::memory_order_acquire));

        {
            std::lock_guard<std::mutex> lock(hookMu);
            releaseW1Piece0 = true;
            hookCv.notify_all();
        }
        w1->wait();
        wTracked->wait();
        pool.waitIdle();

        EXPECT_FALSE(timedOut);
        EXPECT_FALSE(w1->ok.load());
        EXPECT_TRUE(wTracked->ok.load());
        EXPECT_TRUE(wb.preflightReadSource(file.fd(), 0));
        std::vector<std::byte> dst(static_cast<size_t>(kPageBytes), std::byte{0});
        ASSERT_TRUE(wb.readPageSync(file.fd(), 0, dst.data(), kPageBytes));
        EXPECT_EQ(dst, trackedBytes);
    }
}

// Regression for cross-lock atomic visibility between discardPages() (mPageMutex) and purgeRetiredFlushes() (mMutex).
TEST(DiskIoCoreTest, ConcurrentDiscardPagesAndPurgeRetiredFlushes)
{
    constexpr ssize_t kPageBytes = 4096;
    TempFile file(static_cast<size_t>(kPageBytes * 4));
    auto const data = makePattern(kPageBytes, 77);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kPageBytes, &wb);
    wb.setStateChangeCallback([&pool]() { pool.onPageStateChanged(); });
    ASSERT_EQ(pool.start(/*numThreads=*/2, /*maxWriters=*/1, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes * 4));
    uint64_t const gen = wb.registerFile(file.fd(), inst);
    auto const cleanup = FuncGuard(
        [&]()
        {
            wb.discardPages(file.fd(), 0, gen);
            pool.purgeRetiredFlushes();
            wb.unregisterFile(file.fd(), gen);
            wb.unregisterInstance(std::move(inst));
        });
    auto const stopPool = FuncGuard(
        [&]()
        {
            pool.delayFlushes(std::chrono::milliseconds(0));
            pool.stop();
        });

    pool.delayFlushes(std::chrono::seconds(2));

    for (int round = 0; round < 20; ++round)
    {
        for (int p = 0; p < 4; ++p)
        {
            uint64_t fg = 0;
            std::shared_ptr<DiskWriteBehindInstance> resolved;
            auto slot = wb.prepareWriteSlot(file.fd(), static_cast<ssize_t>(p) * kPageBytes, true, fg, resolved);
            ASSERT_NE(slot, nullptr);
            ASSERT_TRUE(wb.tryReserveStaging(resolved, static_cast<size_t>(kPageBytes)));
            auto t = std::make_shared<DiskIoTransfer>();
            t->stagedTaskCount = 1;
            t->stagedInstance = resolved;
            t->writeBehind = &wb;
            t->unconsumedStagingBytes.store(static_cast<size_t>(kPageBytes), std::memory_order_release);
            t->numBytes = kPageBytes;
            t->writes.push_back(
                DiskIoWriteTask{file.fd(), static_cast<ssize_t>(p) * kPageBytes, data.data(), fg, slot, 0});
            pool.submit(t);
            t->wait();
        }
        std::thread purger(
            [&pool]()
            {
                for (int k = 0; k < 16; ++k)
                {
                    pool.purgeRetiredFlushes();
                }
            });
        wb.discardPages(file.fd(), 0, gen);
        purger.join();
        pool.purgeRetiredFlushes();
        pool.waitIdle();
        EXPECT_EQ(wb.stagedPageCount(), 0u);
    }
}

TEST(DiskIoCoreTest, DiscardPagesZeroMinPosKeepsLiveFileReusable)
{
    constexpr ssize_t kPageBytes = 4096;
    TempFile file(static_cast<size_t>(kPageBytes * 2));
    auto const firstBytes = makePattern(kPageBytes, 41);
    auto const secondBytes = makePattern(kPageBytes, 82);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kPageBytes, &wb);
    wb.setStateChangeCallback([&pool]() { pool.onPageStateChanged(); });
    ASSERT_EQ(pool.start(/*numThreads=*/2, /*maxWriters=*/1, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes * 2));
    int const ownedFd = ::dup(file.fd());
    ASSERT_GE(ownedFd, 0);
    auto fileHandle = wb.registerOwnedFile(ownedFd, inst);
    ASSERT_NE(fileHandle, nullptr);
    auto const cleanup = FuncGuard(
        [&]()
        {
            wb.retireFile(fileHandle);
            wb.discardPages(ownedFd, 0, fileHandle->fileGeneration);
            wb.unregisterFile(ownedFd, fileHandle->fileGeneration);
            fileHandle.reset();
            wb.unregisterInstance(std::move(inst));
        });
    auto const stopPool = FuncGuard(
        [&]()
        {
            pool.delayFlushes(std::chrono::milliseconds(0));
            pool.stop();
        });

    pool.delayFlushes(std::chrono::seconds(2));
    auto w1 = makeTrackedWriteTransfer(wb, ownedFd, 0, firstBytes.data(), kPageBytes, true, true);
    ASSERT_TRUE(w1->hasStagedTasks());
    pool.submit(w1);
    w1->wait();
    ASSERT_TRUE(w1->ok.load());

    // discardPages(fd, 0) on a live file (e.g., clearing unused staging or shrinking to 0 before re-expanding)
    // must NOT permanently retire the file handle.
    wb.discardPages(ownedFd, 0, fileHandle->fileGeneration);
    EXPECT_FALSE(fileHandle->retired.load(std::memory_order_acquire));

    auto w2 = makeTrackedWriteTransfer(wb, ownedFd, 0, secondBytes.data(), kPageBytes, true, true);
    ASSERT_NE(w2, nullptr);
    ASSERT_TRUE(w2->hasStagedTasks());
    pool.submit(w2);
    w2->wait();
    ASSERT_TRUE(w2->ok.load());

    std::vector<std::byte> readOut(static_cast<size_t>(kPageBytes), std::byte{0});
    ASSERT_TRUE(wb.readPageSync(ownedFd, 0, readOut.data(), kPageBytes));
    EXPECT_EQ(readOut, secondBytes);
}

TEST(DiskIoCoreTest, CancelledNewerWriteInvalidatesLateOlderWriteAndPreservesLaterWrite)
{
    constexpr ssize_t kPageBytes = 4096;
    TempFile file(static_cast<size_t>(kPageBytes * 2));
    auto const w1Bytes = makePattern(kPageBytes, 42);
    auto const w3Bytes = makePattern(kPageBytes, 99);

    DiskWriteBehindCore wb;
    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes * 4));
    uint64_t const gen = wb.registerFile(file.fd(), inst);
    auto const cleanup = FuncGuard(
        [&]()
        {
            wb.discardPages(file.fd(), 0, gen);
            wb.unregisterFile(file.fd(), gen);
            wb.unregisterInstance(std::move(inst));
        });

    auto makePage = [&](std::vector<std::byte> const& src)
    {
        EXPECT_TRUE(wb.tryReserveStaging(inst, static_cast<size_t>(kPageBytes)));
        auto buf = wb.takeBuffer(static_cast<size_t>(kPageBytes));
        EXPECT_NE(buf, nullptr);
        std::memcpy(buf.get(), src.data(), static_cast<size_t>(kPageBytes));
        return std::make_shared<StagedDiskPage>(wb, inst, std::move(buf), static_cast<size_t>(kPageBytes));
    };

    // Case 1: W1 and W2 prepared in order; W2 cancelled with markFailed=true.
    // Late W1 must NOT be allowed to publish staged bytes or fall back to direct write.
    uint64_t fg = 0;
    uint64_t seq1 = 0;
    uint64_t seq2 = 0;
    std::shared_ptr<DiskWriteBehindInstance> resolved;
    auto slot1 = wb.prepareWriteSlot(file.fd(), 0, true, fg, resolved, &seq1);
    auto slot2 = wb.prepareWriteSlot(file.fd(), 0, true, fg, resolved, &seq2);
    ASSERT_NE(slot1, nullptr);
    ASSERT_EQ(slot1, slot2);
    ASSERT_GT(seq2, seq1);

    uint64_t const act1 = wb.activateStagedWrite(slot1, seq1);
    ASSERT_EQ(act1, seq1);
    wb.cancelPreparedWrite(slot2, /*markFailed=*/true, seq2);
    EXPECT_EQ(wb.stats(false).failedPages, 1u);

    auto stalePage = makePage(w1Bytes);
    EXPECT_FALSE(wb.publishStagedPage(slot1, seq1, std::move(stalePage)));
    EXPECT_FALSE(wb.fallbackStagedToDirect(slot1, seq1, 1));
    EXPECT_FALSE(wb.preflightReadSource(file.fd(), 0));

    // Case 2: W2 and W3 prepared; W3 completes first, then stale W2 cancellation must NOT clobber W3.
    uint64_t seqA = 0;
    uint64_t seqB = 0;
    auto slotA = wb.prepareWriteSlot(file.fd(), kPageBytes, true, fg, resolved, &seqA);
    auto slotB = wb.prepareWriteSlot(file.fd(), kPageBytes, true, fg, resolved, &seqB);
    ASSERT_NE(slotA, nullptr);
    ASSERT_EQ(slotA, slotB);
    ASSERT_GT(seqB, seqA);

    uint64_t const actB = wb.activateStagedWrite(slotB, seqB);
    ASSERT_EQ(actB, seqB);
    auto freshPage = makePage(w3Bytes);
    ASSERT_TRUE(wb.publishStagedPage(slotB, seqB, std::move(freshPage)));

    wb.cancelPreparedWrite(slotA, /*markFailed=*/true, seqA);
    EXPECT_TRUE(wb.preflightReadSource(file.fd(), kPageBytes));
    std::vector<std::byte> out(static_cast<size_t>(kPageBytes), std::byte{0});
    ASSERT_TRUE(wb.readPageSync(file.fd(), kPageBytes, out.data(), kPageBytes));
    EXPECT_EQ(out, w3Bytes);
}

TEST(DiskIoCoreTest, RetireFileStopsQueuedFlushesWithoutRetryAndFailsPendingReadsSafely)
{
    constexpr ssize_t kPageBytes = 4096;
    TempFile file(static_cast<size_t>(kPageBytes));
    auto const data = makePattern(kPageBytes, 55);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kPageBytes, &wb);
    wb.setStateChangeCallback([&pool]() { pool.onPageStateChanged(); });
    ASSERT_EQ(pool.start(/*numThreads=*/1, /*maxWriters=*/1, /*detach=*/false), 1u);

    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes * 2));
    int const ownedFd = ::dup(file.fd());
    ASSERT_GE(ownedFd, 0);
    auto fileHandle = wb.registerOwnedFile(ownedFd, inst);
    ASSERT_NE(fileHandle, nullptr);
    auto const stopPool = FuncGuard(
        [&]()
        {
            wb.setPhysicalWriteHookForTesting(nullptr);
            pool.delayFlushes(std::chrono::milliseconds(0));
            pool.stop();
        });

    std::atomic<int> flushAttempts{0};
    wb.setPhysicalWriteHookForTesting(
        [&](int, ssize_t, uint64_t, bool isFlush)
        {
            if (isFlush)
            {
                flushAttempts.fetch_add(1, std::memory_order_relaxed);
            }
        });

    pool.delayFlushes(std::chrono::seconds(2));
    auto w1 = makeTrackedWriteTransfer(wb, ownedFd, 0, data.data(), kPageBytes, true, true);
    ASSERT_TRUE(w1->hasStagedTasks());
    pool.submit(w1);
    w1->wait();
    ASSERT_TRUE(w1->ok.load());

    // Queue a read behind the delayed flush, then retire the file before the flush runs.
    std::vector<std::byte> readDst(static_cast<size_t>(kPageBytes), std::byte{0});
    auto r1 = makeTrackedReadTransfer(wb, ownedFd, 0, readDst.data(), kPageBytes);
    wb.retireFile(fileHandle);
    pool.submit(r1);
    pool.delayFlushes(std::chrono::milliseconds(0));
    r1->wait();
    pool.waitIdle();

    EXPECT_FALSE(r1->ok.load());
    EXPECT_EQ(flushAttempts.load(), 0);
    EXPECT_EQ(wb.stats(false).flushPermanentFailures, 0u);

    wb.discardPages(ownedFd, 0, fileHandle->fileGeneration);
    wb.unregisterFile(ownedFd, fileHandle->fileGeneration);
    fileHandle.reset();
    wb.unregisterInstance(std::move(inst));
    EXPECT_FALSE(wb.hasTrackedState());
    EXPECT_FALSE(wb.hasFailureState());
}

TEST(DiskIoCoreTest, ConcurrentZeroAndPositiveInstanceRegistrationPreservesProcessCap)
{
    constexpr size_t kPageBytes = 4096;
    DiskWriteBehindCore wb;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    auto worker = [&](size_t quota)
    {
        for (int round = 0; round < 128; ++round)
        {
            auto inst = wb.registerInstance(quota);
            if (quota > 0)
            {
                ASSERT_TRUE(wb.tryReserveStaging(inst, kPageBytes));
                auto buf = wb.takeBuffer(kPageBytes);
                ASSERT_NE(buf, nullptr);
                wb.returnPhysicalBuffer(std::move(buf), kPageBytes);
                wb.unreserveStaging(inst, kPageBytes);
            }
            wb.unregisterInstance(std::move(inst));
        }
    };

    std::thread t0(
        [&]()
        {
            ready.fetch_add(1);
            while (!go.load(std::memory_order_acquire))
            {
            }
            worker(0);
        });
    std::thread t1(
        [&]()
        {
            ready.fetch_add(1);
            while (!go.load(std::memory_order_acquire))
            {
            }
            worker(2 * kPageBytes);
        });
    std::thread t2(
        [&]()
        {
            ready.fetch_add(1);
            while (!go.load(std::memory_order_acquire))
            {
            }
            worker(2 * kPageBytes);
        });
    while (ready.load() < 3)
    {
    }
    go.store(true, std::memory_order_release);
    t0.join();
    t1.join();
    t2.join();
    EXPECT_EQ(wb.stats(false).activePositiveInstances, 0u);
}

TEST(DiskIoCoreTest, MultiPieceReadReleasesReaderPinWhenFileRetiresMidRead)
{
    constexpr ssize_t kPageBytes = kDefaultDiskIoChunkBytes + 1;
    TempFile file(static_cast<size_t>(kPageBytes));
    auto const payload = makePattern(kPageBytes, 0x3C);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, payload.data(), kPageBytes));

    DiskWriteBehindCore wb;
    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes) * 2);
    ASSERT_NE(wb.registerFile(file.fd(), inst), 0u);
    auto handle = wb.resolveFileHandle(file.fd());
    ASSERT_NE(handle, nullptr);

    // Seed a tracked on-disk slot so tryBeginReadTask pins activeReaders.
    auto slot = wb.prepareWriteSlotResolved(file.fd(), 0, /*requireSlot=*/true, handle->fileGeneration, inst, handle);
    ASSERT_NE(slot, nullptr);
    auto const seq = wb.activateStagedWrite(slot);
    ASSERT_NE(seq, 0u);
    ASSERT_TRUE(wb.tryReserveStaging(inst, static_cast<size_t>(kPageBytes)));
    auto buf = wb.takeBuffer(static_cast<size_t>(kPageBytes));
    ASSERT_NE(buf, nullptr);
    auto page = std::make_shared<StagedDiskPage>(wb, inst, std::move(buf), static_cast<size_t>(kPageBytes));
    std::memcpy(page->data(), payload.data(), static_cast<size_t>(kPageBytes));
    ASSERT_TRUE(wb.publishStagedPage(slot, seq, page));
    uint64_t observedEpoch = 0;
    ASSERT_EQ(wb.tryBeginFlush(slot, seq, page.get(), observedEpoch), DiskPageOpStatus::kStart);
    wb.endFlush(slot, seq, page.get(), /*written=*/true, /*permanentFailure=*/false);
    page.reset();

    // Keep the slot tracked via a queued future write so piece 0 pins kDiskPinned.
    auto nextWrite
        = wb.prepareWriteSlotResolved(file.fd(), 0, /*requireSlot=*/true, handle->fileGeneration, inst, handle);
    ASSERT_NE(nextWrite, nullptr);

    DiskReadTaskPin pin;
    pin.remainingPieces = 2;
    pin.singlePiece = false;

    // Piece 0 acquires kDiskPinned and increments activeReaders to 1.
    std::shared_ptr<StagedDiskPage> stagedOut;
    EXPECT_EQ(wb.tryBeginReadTask(file.fd(), 0, pin, stagedOut, observedEpoch, handle->fileGeneration, handle),
        DiskReadBeginStatus::kReadFromDisk);
    EXPECT_EQ(pin.kind, DiskReadTaskPin::Kind::kDiskPinned);
    EXPECT_EQ(nextWrite->activeReaders, 1u);
    wb.endReadTaskPiece(pin);
    EXPECT_EQ(pin.remainingPieces, 1u);
    EXPECT_EQ(nextWrite->activeReaders, 1u);

    // Retire the file before piece 1 starts. Piece 1 must not clobber pin.kind
    // outside mPageMutex, and endReadTaskPiece must drop activeReaders back to 0.
    wb.retireFile(handle);
    EXPECT_EQ(wb.tryBeginReadTask(file.fd(), 0, pin, stagedOut, observedEpoch, handle->fileGeneration, handle),
        DiskReadBeginStatus::kReadFromDisk);
    EXPECT_EQ(pin.kind, DiskReadTaskPin::Kind::kDiskPinned);
    wb.endReadTaskPiece(pin);
    EXPECT_EQ(pin.remainingPieces, 0u);
    EXPECT_EQ(nextWrite->activeReaders, 0u);

    wb.cancelPreparedWrite(nextWrite, /*markFailed=*/false);

    // discardPages must complete promptly instead of stalling on leaked activeReaders.
    auto discard = std::async(std::launch::async, [&]() { wb.discardPages(file.fd(), 0, handle->fileGeneration); });
    ASSERT_EQ(discard.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, FlushRetirementOnCompleteDiscardAndRequeueRace)
{
    constexpr ssize_t kPageBytes = 4096;
    TempFile backing(static_cast<size_t>(kPageBytes));
    int const ownedFd = ::dup(backing.fd());
    ASSERT_GE(ownedFd, 0);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/2, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes));
    auto handle = wb.registerOwnedFile(ownedFd, inst);
    ASSERT_NE(handle, nullptr);

    auto const data = makePattern(kPageBytes, 0x51);
    pool.delayFlushes(std::chrono::seconds(5));
    auto w = makeTrackedWriteTransfer(wb, ownedFd, 0, data.data(), kPageBytes, /*tryStage=*/true, /*requireSlot=*/true);
    ASSERT_TRUE(w->hasStagedTasks());

    // Calling discardPages + purgeRetiredFlushes synchronously inside onComplete must neither self-deadlock
    // nor leak staged pages or logical quota.
    w->onComplete = [&](DiskIoTransfer&)
    {
        wb.discardPages(ownedFd, 0, handle->fileGeneration);
        pool.purgeRetiredFlushes();
    };
    pool.submit(w);
    w->wait();
    EXPECT_TRUE(w->ok.load());

    EXPECT_FALSE(wb.hasTrackedState());
    EXPECT_EQ(wb.stagedPageCount(), 0u);
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);

    // Next reservation immediately succeeds without waiting for the 5s flush delay.
    ASSERT_TRUE(wb.tryReserveStaging(inst, static_cast<size_t>(kPageBytes)));
    wb.unreserveStaging(inst, static_cast<size_t>(kPageBytes));

    pool.purgeRetiredFlushes();
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);

    pool.delayFlushes(std::chrono::milliseconds(0));
    wb.retireFile(handle);
    pool.waitFileIdle(handle);
    wb.unregisterFile(ownedFd, handle->fileGeneration);
    handle.reset();
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, ManagedFileOomFailureIsolationAndResize)
{
    constexpr size_t kSlotBytes = 4096;
    constexpr size_t kSlots = 128;

    auto makeManagedFd = [](size_t slots) -> int
    {
        char name[] = "/tmp/kvcm2_oom_iso_XXXXXX";
        int const fd = ::mkstemp(name);
        EXPECT_GE(fd, 0);
        ::unlink(name);
        EXPECT_EQ(::ftruncate(fd, static_cast<off_t>(slots * kSlotBytes)), 0);
        return fd;
    };

    DiskWriteBehindCore wb;
    auto inst = wb.registerInstance(0);
    auto hA = wb.registerOwnedFile(makeManagedFd(kSlots), inst);
    auto hB = wb.registerOwnedFile(makeManagedFd(kSlots), inst);
    auto hC = wb.registerOwnedFile(makeManagedFd(kSlots), inst);
    wb.reserveFileSlots(hA, kSlotBytes, kSlots);
    wb.reserveFileSlots(hB, kSlotBytes, kSlots);
    wb.reserveFileSlots(hC, kSlotBytes, kSlots);

    // Record 65 (>64) OOM write failures on A and 1 on C; A's healthy slots and B must stay readable.
    wb.injectFailureRecordAllocFailuresForTesting(66);
    for (size_t i = 0; i < 65; ++i)
    {
        wb.recordUntrackedWriteFailure(hA->fd, hA->fileGeneration, static_cast<ssize_t>(i * kSlotBytes));
        EXPECT_FALSE(wb.preflightReadSource(hA->fd, static_cast<ssize_t>(i * kSlotBytes)));
    }
    EXPECT_EQ(hA->emergencySlotFailedCount, 65u);
    EXPECT_TRUE(wb.preflightReadSource(hA->fd, static_cast<ssize_t>(100 * kSlotBytes)));
    EXPECT_TRUE(wb.preflightReadSource(hB->fd, 0));

    wb.recordUntrackedWriteFailure(hC->fd, hC->fileGeneration, 0);
    EXPECT_FALSE(wb.preflightReadSource(hC->fd, 0));

    // Retiring A must not clear C's recorded failure, and reusing A's fd number with a new generation starts clean.
    int const oldFdA = hA->fd;
    uint64_t const oldGenA = hA->fileGeneration;
    wb.retireFile(hA);
    wb.discardPages(hA->fd, 0, hA->fileGeneration);
    wb.unregisterFile(hA->fd, hA->fileGeneration);
    hA.reset();

    EXPECT_TRUE(wb.preflightReadSource(hB->fd, 0));
    EXPECT_FALSE(wb.preflightReadSource(hC->fd, 0));

    auto hNew = wb.registerOwnedFile(makeManagedFd(kSlots), inst);
    wb.reserveFileSlots(hNew, kSlotBytes, kSlots);
    wb.recordUntrackedWriteFailure(oldFdA, oldGenA, 0);
    EXPECT_TRUE(wb.preflightReadSource(hNew->fd, 0));

    // Shrink and re-grow managed bitmap on hB: in-range bits survive, truncated bits are dropped and never resurrected.
    wb.injectFailureRecordAllocFailuresForTesting(4);
    for (size_t idx : {size_t{0}, size_t{63}, size_t{64}, size_t{127}})
    {
        wb.recordUntrackedWriteFailure(hB->fd, hB->fileGeneration, static_cast<ssize_t>(idx * kSlotBytes));
    }
    EXPECT_EQ(hB->emergencySlotFailedCount, 4u);
    wb.discardPages(hB->fd, static_cast<ssize_t>(64 * kSlotBytes), hB->fileGeneration);
    wb.reserveFileSlots(hB, kSlotBytes, 64);
    EXPECT_EQ(hB->emergencySlotFailedCount, 2u);
    wb.reserveFileSlots(hB, kSlotBytes, 129);
    EXPECT_FALSE(wb.preflightReadSource(hB->fd, 0));
    EXPECT_FALSE(wb.preflightReadSource(hB->fd, static_cast<ssize_t>(63 * kSlotBytes)));
    EXPECT_TRUE(wb.preflightReadSource(hB->fd, static_cast<ssize_t>(64 * kSlotBytes)));
    EXPECT_TRUE(wb.preflightReadSource(hB->fd, static_cast<ssize_t>(127 * kSlotBytes)));

    // Clean overwrite repairs surviving emergency bits; active failure pin blocks premature clearing.
    DiskUntrackedFailurePin pin{};
    wb.injectFailureRecordAllocFailuresForTesting(1);
    wb.recordUntrackedWriteFailure(
        hB->fd, hB->fileGeneration, static_cast<ssize_t>(100 * kSlotBytes), wb.nextOrderSeq(), &pin);
    wb.clearUntrackedWriteFailure(
        hB->fd, hB->fileGeneration, static_cast<ssize_t>(100 * kSlotBytes), wb.nextOrderSeq(), wb.nextOrderSeq());
    EXPECT_FALSE(wb.preflightReadSource(hB->fd, static_cast<ssize_t>(100 * kSlotBytes)));
    wb.endUntrackedWriteFailure(hB->fd, hB->fileGeneration, static_cast<ssize_t>(100 * kSlotBytes), pin);
    wb.clearUntrackedWriteFailure(
        hB->fd, hB->fileGeneration, static_cast<ssize_t>(100 * kSlotBytes), wb.nextOrderSeq(), wb.nextOrderSeq());
    EXPECT_TRUE(wb.preflightReadSource(hB->fd, static_cast<ssize_t>(100 * kSlotBytes)));

    for (auto* hp : {&hB, &hC, &hNew})
    {
        auto& h = *hp;
        wb.retireFile(h);
        wb.discardPages(h->fd, 0, h->fileGeneration);
        wb.unregisterFile(h->fd, h->fileGeneration);
        h.reset();
    }
    wb.unregisterInstance(std::move(inst));
    EXPECT_FALSE(wb.hasFailureState());
}

TEST(DiskIoCoreTest, PerFileWaitDrainsOnlyRetiredFile)
{
    constexpr ssize_t kPageBytes = 4096;
    TempFile backingA(static_cast<size_t>(kPageBytes));
    TempFile backingB(static_cast<size_t>(kPageBytes));
    int const fdA = ::dup(backingA.fd());
    int const fdB = ::dup(backingB.fd());
    ASSERT_GE(fdA, 0);
    ASSERT_GE(fdB, 0);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kPageBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/2, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes * 2));
    auto hA = wb.registerOwnedFile(fdA, inst);
    auto hB = wb.registerOwnedFile(fdB, inst);

    auto const dataA = makePattern(kPageBytes, 0x61);
    auto const dataB = makePattern(kPageBytes, 0x62);
    pool.delayFlushes(std::chrono::seconds(5));

    auto wA = makeTrackedWriteTransfer(wb, fdA, 0, dataA.data(), kPageBytes, /*tryStage=*/true, /*requireSlot=*/true);
    auto wB = makeTrackedWriteTransfer(wb, fdB, 0, dataB.data(), kPageBytes, /*tryStage=*/true, /*requireSlot=*/true);
    ASSERT_TRUE(wA->hasStagedTasks());
    ASSERT_TRUE(wB->hasStagedTasks());
    pool.submit(wA);
    pool.submit(wB);
    wA->wait();
    wB->wait();
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, static_cast<size_t>(kPageBytes * 2));

    // Retire A while keeping completed wA alive and B's 5s flush delayed: waitFileIdle(hA) must return promptly
    // without blocking on sibling file B.
    auto const t0 = std::chrono::steady_clock::now();
    wb.retireFile(hA);
    pool.waitFileIdle(hA);
    wb.discardPages(fdA, 0, hA->fileGeneration);
    wb.unregisterFile(fdA, hA->fileGeneration);
    hA.reset();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(2));
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, static_cast<size_t>(kPageBytes));

    // Releasing the flush delay lets B persist cleanly and returns quota to 0.
    pool.delayFlushes(std::chrono::milliseconds(0));
    pool.waitIdle();
    EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);

    std::vector<std::byte> readB(static_cast<size_t>(kPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(fdB, 0, readB.data(), kPageBytes));
    EXPECT_EQ(readB, dataB);

    wb.retireFile(hB);
    pool.waitFileIdle(hB);
    wb.discardPages(fdB, 0, hB->fileGeneration);
    wb.unregisterFile(fdB, hB->fileGeneration);
    hB.reset();
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, PrefixStagingPartialQuotaAndInlineFallback)
{
    // Page larger than kDefaultDiskIoChunkBytes so the direct tail splits into multiple pieces.
    constexpr ssize_t kPageBytes = kDefaultDiskIoChunkBytes + 4096;
    TempFile backing(static_cast<size_t>(kPageBytes * 2));
    int const fd = ::dup(backing.fd());
    ASSERT_GE(fd, 0);

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kDefaultDiskIoChunkBytes, &wb);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/2, /*detach=*/false), 2u);

    auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes));
    auto handle = wb.registerOwnedFile(fd, inst);

    for (bool forceInline : {false, true})
    {
        auto const p0 = makePattern(kPageBytes, forceInline ? 0x71 : 0x73);
        auto const p1 = makePattern(kPageBytes, forceInline ? 0x72 : 0x74);
        pool.delayFlushes(std::chrono::seconds(5));

        auto transfer = std::make_shared<DiskIoTransfer>();
        transfer->isRead = false;
        transfer->writeBehind = &wb;
        transfer->numBytes = kPageBytes;
        transfer->submitOrder = wb.nextOrderSeq();
        size_t const stagedPages = wb.tryReserveStagingPages(inst, static_cast<size_t>(kPageBytes), 2);
        ASSERT_EQ(stagedPages, 1u);
        transfer->stagedTaskCount = stagedPages;
        transfer->stagedInstance = inst;
        transfer->unconsumedStagingBytes.store(static_cast<size_t>(kPageBytes), std::memory_order_relaxed);

        for (size_t i = 0; i < 2; ++i)
        {
            uint64_t seq = 0;
            auto slot = wb.prepareWriteSlotResolved(fd, static_cast<ssize_t>(i) * kPageBytes, /*requireSlot=*/true,
                handle->fileGeneration, inst, handle, &seq);
            ASSERT_NE(slot, nullptr);
            transfer->writes.push_back(DiskIoWriteTask{fd, static_cast<ssize_t>(i) * kPageBytes,
                (i == 0 ? p0.data() : p1.data()), handle->fileGeneration, std::move(slot), seq, {}, false, handle});
        }

        if (forceInline)
        {
            // Fail on the 2nd push (first direct-tail piece after page 0 enters mStage).
            pool.injectQueuePushFailuresForTesting(/*count=*/1, /*skip=*/1);
        }
        pool.submit(transfer);
        transfer->wait();
        ASSERT_TRUE(transfer->ok.load());

        // Page 0 remains staged under the 5s delay; page 1 was already persisted directly on disk.
        EXPECT_EQ(wb.stagedPageCount(), 1u);
        EXPECT_EQ(wb.stats(false).logicalReservedBytes, static_cast<size_t>(kPageBytes));
        std::vector<std::byte> disk1(static_cast<size_t>(kPageBytes), std::byte{0});
        ASSERT_TRUE(diskReadAll(fd, kPageBytes, disk1.data(), kPageBytes));
        EXPECT_EQ(disk1, p1);

        pool.delayFlushes(std::chrono::milliseconds(0));
        pool.waitIdle();
        EXPECT_EQ(wb.stagedPageCount(), 0u);
        EXPECT_EQ(wb.stats(false).logicalReservedBytes, 0u);

        std::vector<std::byte> disk0(static_cast<size_t>(kPageBytes), std::byte{0});
        ASSERT_TRUE(diskReadAll(fd, 0, disk0.data(), kPageBytes));
        EXPECT_EQ(disk0, p0);
    }

    wb.retireFile(handle);
    pool.waitFileIdle(handle);
    wb.discardPages(fd, 0, handle->fileGeneration);
    wb.unregisterFile(fd, handle->fileGeneration);
    handle.reset();
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, AgedBackgroundWriteBeatsYoungFlushWithoutOverdueRequired)
{
    DiskIoPoolCore pool(kTestPageBytes, nullptr);
    DiskIoPoolCoreTestPeer::setMaxWriters(pool, 1);
    auto const base = std::chrono::steady_clock::now();

    // Background aged 120ms vs flush aged 20ms, no overdue required write -> background wins first grant.
    auto bg = DiskIoPoolCoreTestPeer::makeBackgroundPiece(7, base);
    auto flush = DiskIoPoolCoreTestPeer::makeFlushPiece(42, base + std::chrono::milliseconds(100), {});
    DiskIoPoolCoreTestPeer::pushBackground(pool, bg);
    DiskIoPoolCoreTestPeer::pushFlush(pool, flush);

    bool isWrite = false;
    ASSERT_TRUE(DiskIoPoolCoreTestPeer::hasWork(pool, base + std::chrono::milliseconds(120)));
    auto popped = DiskIoPoolCoreTestPeer::popNext(pool, base + std::chrono::milliseconds(120), isWrite);
    EXPECT_TRUE(isWrite);
    EXPECT_EQ(popped.kind, DiskIoPoolCoreTestPeer::QueueKind::kBackground);
    EXPECT_EQ(popped.task, 7u);

    // When both background and flush are >= 100ms old, flush still beats background.
    auto bg2 = DiskIoPoolCoreTestPeer::makeBackgroundPiece(8, base);
    DiskIoPoolCoreTestPeer::pushBackground(pool, bg2);
    ASSERT_TRUE(DiskIoPoolCoreTestPeer::hasWork(pool, base + std::chrono::milliseconds(200)));
    auto popped2 = DiskIoPoolCoreTestPeer::popNext(pool, base + std::chrono::milliseconds(200), isWrite);
    EXPECT_TRUE(isWrite);
    EXPECT_EQ(popped2.kind, DiskIoPoolCoreTestPeer::QueueKind::kFlush);
    EXPECT_EQ(popped2.flushSeq, 42u);

    // When a required write is overdue (>= 10ms), required write wins over aged background.
    auto req = DiskIoPoolCoreTestPeer::makeRequiredWritePiece(9, base + std::chrono::milliseconds(180));
    DiskIoPoolCoreTestPeer::pushWrite(pool, req);
    ASSERT_TRUE(DiskIoPoolCoreTestPeer::hasWork(pool, base + std::chrono::milliseconds(200)));
    auto popped3 = DiskIoPoolCoreTestPeer::popNext(pool, base + std::chrono::milliseconds(200), isWrite);
    EXPECT_TRUE(isWrite);
    EXPECT_EQ(popped3.kind, DiskIoPoolCoreTestPeer::QueueKind::kWrite);
    EXPECT_EQ(popped3.task, 9u);
}

TEST(DiskIoCoreTest, SingleWorkerLiveOlderWriterWaitAndOomEmergencyPinSerializeReplacement)
{
    for (int mode = 0; mode < 3; ++mode)
    {
        // mode 0: normal tracked failure pin, mode 1: managed file emergency bitmap detail + swap-erase,
        // mode 2: unregistered raw fd emergency fallback.
        bool const useOom = (mode != 0);
        bool const managedFile = (mode != 2);
        TempFile file(static_cast<size_t>(kTestPageBytes * 4));
        auto const oldData = makePattern(kTestPageBytes * 2, static_cast<uint8_t>(0x11 + mode));
        auto const newData = makePattern(kTestPageBytes * 2, static_cast<uint8_t>(0x77 + mode));
        std::vector<std::byte> readBuf(static_cast<size_t>(kTestPageBytes * 2), std::byte{0});

        DiskWriteBehindCore wb;
        DiskIoPoolCore pool(kTestPageBytes, &wb);
        ASSERT_EQ(pool.start(1, /*maxWriters=*/1, /*detach=*/false), 1u);

        auto inst = wb.registerInstance(0);
        std::shared_ptr<DiskFileHandle> handle;
        uint64_t fileGen = 0;
        if (managedFile)
        {
            fileGen = wb.registerFile(file.fd(), inst);
            handle = wb.resolveFileHandle(file.fd());
            ASSERT_NE(handle, nullptr);
            wb.reserveFileSlots(handle, static_cast<size_t>(kTestPageBytes * 2), 2);
        }

        // In mode 1, also record a failure on slot 1 and clear it mid-flight to exercise detail array swap-erase.
        if (mode == 1)
        {
            wb.injectFailureRecordAllocFailuresForTesting(1);
            wb.recordUntrackedWriteFailure(
                file.fd(), fileGen, kTestPageBytes * 2, wb.nextOrderSeq(), nullptr, false, kTestPageBytes * 2, handle);
        }

        if (useOom)
        {
            wb.injectFailureRecordAllocFailuresForTesting(1);
        }

        // Simulate an older 2-piece untracked write whose piece 0 failed and pinned an active writer,
        // while piece 1 is still actively running in a separate thread (real live older writer).
        uint64_t const oldSubmit = wb.nextOrderSeq();
        DiskUntrackedFailurePin oldPin;
        wb.recordUntrackedWriteFailure(
            file.fd(), fileGen, 0, oldSubmit, &oldPin, /*isRepeatPiece=*/false, kTestPageBytes * 2, handle);
        wb.injectFailureRecordAllocFailuresForTesting(0);
        ASSERT_TRUE(oldPin.slot != nullptr || oldPin.emergency);

        if (mode == 1)
        {
            // Clear slot 1 while slot 0's detail holds activeWriters == 1 (swaps last detail into index 0).
            uint64_t const repairOrder = wb.nextOrderSeq();
            uint64_t const repairStart = wb.nextOrderSeq();
            wb.clearUntrackedWriteFailure(
                file.fd(), fileGen, kTestPageBytes * 2, repairOrder, repairStart, kTestPageBytes * 2, handle);
            EXPECT_TRUE(wb.preflightReadSourceResolved(
                file.fd(), kTestPageBytes * 2, fileGen, inst, handle, kTestPageBytes * 2));
        }

        // Submit a newer tracked replacement onto the single worker while the older writer is still pinned.
        // The single worker must park with kWaitOlder and wake cleanly when endUntrackedWriteFailure runs.
        auto newer = std::make_shared<DiskIoTransfer>();
        newer->isRead = false;
        newer->writeBehind = &wb;
        newer->numBytes = kTestPageBytes * 2;
        newer->submitOrder = wb.nextOrderSeq();
        uint64_t newSeq = 0;
        auto slot = wb.prepareWriteSlotResolved(file.fd(), 0, /*requireSlot=*/true, fileGen, inst, handle, &newSeq);
        ASSERT_NE(slot, nullptr);
        newer->writes.push_back(
            DiskIoWriteTask{file.fd(), 0, newData.data(), fileGen, slot, newSeq, {}, false, handle});
        ASSERT_TRUE(newer->acquireFileOps());

        std::atomic<bool> newerStarted{false};
        wb.setPhysicalWriteHookForTesting(
            [&](int, ssize_t, uint64_t, bool) noexcept { newerStarted.store(true, std::memory_order_release); });
        pool.submit(newer);

        // Older live writer writes its stale second piece onto disk BEFORE releasing oldPin.
        ASSERT_TRUE(diskWriteAll(file.fd(), kTestPageBytes, oldData.data() + kTestPageBytes, kTestPageBytes));
        EXPECT_FALSE(newerStarted.load(std::memory_order_acquire));

        wb.endUntrackedWriteFailure(file.fd(), fileGen, 0, oldPin);
        newer->wait();
        pool.waitIdle();
        wb.setPhysicalWriteHookForTesting({});

        EXPECT_TRUE(newer->ok.load());
        EXPECT_TRUE(newerStarted.load(std::memory_order_acquire));
        EXPECT_TRUE(wb.preflightReadSourceResolved(file.fd(), 0, fileGen, inst, handle, kTestPageBytes * 2));
        ASSERT_TRUE(diskReadAll(file.fd(), 0, readBuf.data(), kTestPageBytes * 2));
        EXPECT_EQ(readBuf, newData);

        if (managedFile)
        {
            wb.discardPages(file.fd(), 0, fileGen);
            wb.unregisterFile(file.fd(), fileGen);
        }
        wb.unregisterInstance(std::move(inst));
    }
}

TEST(DiskIoCoreTest, ShorterWriteNeverClearsLongerFailureAndFullReplacementRepairs)
{
    constexpr ssize_t kLongBytes = kTestPageBytes * 2;
    constexpr ssize_t kShortBytes = kTestPageBytes;

    for (bool useOom : {false, true})
    {
        TempFile file(static_cast<size_t>(kLongBytes));
        auto const shortData = makePattern(kShortBytes, 0x41);
        auto const fullData = makePattern(kLongBytes, 0x82);
        std::vector<std::byte> readBuf(static_cast<size_t>(kLongBytes), std::byte{0});

        DiskWriteBehindCore wb;
        auto inst = wb.registerInstance(0);
        uint64_t const gen = wb.registerFile(file.fd(), inst);
        auto handle = wb.resolveFileHandle(file.fd());
        ASSERT_NE(handle, nullptr);
        wb.reserveFileSlots(handle, static_cast<size_t>(kLongBytes), 1);

        if (useOom)
        {
            wb.injectFailureRecordAllocFailuresForTesting(1);
        }
        wb.recordUntrackedWriteFailure(file.fd(), gen, 0, wb.nextOrderSeq(), nullptr, false, kLongBytes, handle);
        wb.injectFailureRecordAllocFailuresForTesting(0);
        EXPECT_FALSE(wb.preflightReadSourceResolved(file.fd(), 0, gen, inst, handle, kLongBytes));

        // A shorter 4 KiB write settles successfully on disk but must NOT clear the 8 KiB failure.
        uint64_t const shortOrder = wb.nextOrderSeq();
        ASSERT_TRUE(wb.writePageSync(nullptr, file.fd(), gen, 0, shortData.data(), kShortBytes, shortOrder, handle,
            /*leaseHeld=*/false));
        EXPECT_FALSE(wb.preflightReadSourceResolved(file.fd(), 0, gen, inst, handle, kLongBytes));
        EXPECT_FALSE(wb.preflightReadSourceResolved(file.fd(), 0, gen, inst, handle, kShortBytes));

        // A full 8 KiB replacement clears the failure and makes the slot readable with the new data.
        uint64_t const fullOrder = wb.nextOrderSeq();
        ASSERT_TRUE(wb.writePageSync(nullptr, file.fd(), gen, 0, fullData.data(), kLongBytes, fullOrder, handle,
            /*leaseHeld=*/false));
        EXPECT_TRUE(wb.preflightReadSourceResolved(file.fd(), 0, gen, inst, handle, kLongBytes));
        ASSERT_TRUE(wb.readPageSync(file.fd(), 0, readBuf.data(), kLongBytes, handle, /*leaseHeld=*/false, gen));
        EXPECT_EQ(readBuf, fullData);

        wb.discardPages(file.fd(), 0, gen);
        wb.unregisterFile(file.fd(), gen);
        wb.unregisterInstance(std::move(inst));
    }
}

TEST(DiskIoCoreTest, ChunkedFlushYieldsForQueuedReadAndOffHandleBitmapAndFileScopedRecovery)
{
    // 1. Chunked flush yields between chunks so a queued read runs before the second chunk.
    {
        constexpr ssize_t kPageBytes = kTestPageBytes * 2;
        TempFile file(static_cast<size_t>(kPageBytes * 2));
        auto const page0 = makePattern(kPageBytes, 0x21);
        auto const page1 = makePattern(kPageBytes, 0x52);
        ASSERT_TRUE(diskWriteAll(file.fd(), kPageBytes, page1.data(), kPageBytes));

        DiskWriteBehindCore wb;
        DiskIoPoolCore pool(kTestPageBytes, &wb);
        ASSERT_EQ(pool.start(1, /*maxWriters=*/1, /*detach=*/false), 1u);
        auto inst = wb.registerInstance(static_cast<size_t>(kPageBytes * 2));
        uint64_t const gen = wb.registerFile(file.fd(), inst);
        auto handle = wb.resolveFileHandle(file.fd());
        ASSERT_NE(handle, nullptr);

        std::vector<std::byte> readDst(static_cast<size_t>(kPageBytes), std::byte{0});
        auto readTransfer = std::make_shared<DiskIoTransfer>();
        readTransfer->isRead = true;
        readTransfer->writeBehind = &wb;
        readTransfer->numBytes = kPageBytes;
        readTransfer->reads.push_back(
            DiskIoReadTask{readDst.data(), file.fd(), kPageBytes, std::make_shared<DiskReadTaskPin>(), gen, handle});
        ASSERT_TRUE(readTransfer->acquireFileOps());

        std::atomic<int> flushChunksBeforeRead{0};
        std::atomic<bool> readSubmitted{false};
        std::atomic<bool> readCompletedBeforeSecondChunk{false};
        wb.setPhysicalWriteHookForTesting(
            [&](int, ssize_t pos, uint64_t, bool isFlush) noexcept
            {
                if (!isFlush)
                {
                    return;
                }
                if (pos == 0 && !readSubmitted.exchange(true, std::memory_order_acq_rel))
                {
                    flushChunksBeforeRead.store(1, std::memory_order_release);
                    pool.submit(readTransfer);
                }
                else if (pos == kTestPageBytes)
                {
                    readCompletedBeforeSecondChunk.store(
                        readTransfer->completed.load(std::memory_order_acquire), std::memory_order_release);
                }
            });

        auto stage = makeTrackedWriteTransfer(wb, file.fd(), 0, page0.data(), kPageBytes, true, true);
        ASSERT_TRUE(stage->hasStagedTasks());
        pool.submit(stage);
        stage->wait();
        readTransfer->wait();
        pool.waitIdle();
        wb.setPhysicalWriteHookForTesting({});

        EXPECT_EQ(flushChunksBeforeRead.load(), 1);
        EXPECT_TRUE(readCompletedBeforeSecondChunk.load());
        EXPECT_TRUE(readTransfer->ok.load());
        EXPECT_EQ(readDst, page1);

        wb.discardPages(file.fd(), 0, gen);
        wb.unregisterFile(file.fd(), gen);
        wb.unregisterInstance(std::move(inst));
    }

    // 2. Distinct handle lease acquisition, healthy sibling zero-recovery,
    // off-handle emergency bitmap reservation rollback/commit, and retired generation rejection.
    {
        TempFile fileA(static_cast<size_t>(kTestPageBytes * 8));
        TempFile fileB(static_cast<size_t>(kTestPageBytes * 8));
        DiskWriteBehindCore wb;
        auto inst = wb.registerInstance(0);
        uint64_t const genA = wb.registerFile(fileA.fd(), inst);
        uint64_t const genB = wb.registerFile(fileB.fd(), inst);
        auto hA = wb.resolveFileHandle(fileA.fd());
        auto hB = wb.resolveFileHandle(fileB.fd());
        ASSERT_NE(hA, nullptr);
        ASSERT_NE(hB, nullptr);

        // Reserve 4 slots on hA, record an OOM failure at slot 0, prepare grow to 128 slots without committing
        // (simulates resizeFile() failure), verify bitmap size & slot 0 failure bit stay intact; then commit cleanly.
        wb.reserveFileSlots(hA, static_cast<size_t>(kTestPageBytes), 4);
        wb.injectFailureRecordAllocFailuresForTesting(1);
        wb.recordUntrackedWriteFailure(fileA.fd(), genA, 0, wb.nextOrderSeq(), nullptr, false, kTestPageBytes, hA);
        wb.injectFailureRecordAllocFailuresForTesting(0);
        size_t const origWords = hA->emergencySlotBits.size();
        {
            auto abortedReservation = wb.prepareFileSlots(hA, static_cast<size_t>(kTestPageBytes), 128);
            EXPECT_GT(abortedReservation.bits.size(), origWords);
            EXPECT_EQ(hA->emergencySlotBits.size(), origWords);
            EXPECT_EQ(hA->emergencySlotCount, 4u);
        }
        EXPECT_EQ(hA->emergencySlotBits.size(), origWords);
        EXPECT_FALSE(wb.preflightReadSourceResolved(fileA.fd(), 0, genA, inst, hA, kTestPageBytes));

        auto committedReservation = wb.prepareFileSlots(hA, static_cast<size_t>(kTestPageBytes), 128);
        wb.commitFileSlots(hA, committedReservation);
        EXPECT_GE(hA->emergencySlotBits.size(), 2u);
        EXPECT_EQ(hA->emergencySlotCount, 128u);
        EXPECT_FALSE(wb.preflightReadSourceResolved(fileA.fd(), 0, genA, inst, hA, kTestPageBytes));

        // hA retains its failure while sibling hB stays clean.
        EXPECT_TRUE(wb.hasFailureState());
        EXPECT_TRUE(hA->hasFailureState());
        EXPECT_FALSE(hB->hasFailureState());

        // acquireFileOpsFromHandles marks acquired for both distinct handles and all-null list, and rejects retired.
        {
            DiskIoTransfer allNull;
            std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> nullHandles{{fileB.fd(), nullptr}};
            EXPECT_EQ(allNull.acquireFileOpsFromHandles(nullHandles), DiskIoTransfer::FileOpsAcquireStatus::kOk);
            EXPECT_TRUE(allNull.fileOpsAcquired);

            DiskIoTransfer managed;
            std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> oneHandle{{fileB.fd(), hB}};
            EXPECT_EQ(managed.acquireFileOpsFromHandles(oneHandle), DiskIoTransfer::FileOpsAcquireStatus::kOk);
            EXPECT_EQ(managed.fileOpLeases.size(), 1u);
            managed.releaseFileOps();
        }

        // Retiring hB rejects preflight & borrowed-lease sync read even if fd is re-registered.
        wb.retireFile(hB);
        EXPECT_FALSE(wb.preflightReadSourceResolved(fileB.fd(), 0, genB, inst, hB, kTestPageBytes));
        std::vector<std::byte> buf(static_cast<size_t>(kTestPageBytes), std::byte{0});
        EXPECT_FALSE(wb.readPageSync(fileB.fd(), 0, buf.data(), kTestPageBytes, hB, /*leaseHeld=*/true, genB));
        {
            DiskIoTransfer retired;
            std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> retiredHandles{{fileB.fd(), hB}};
            EXPECT_EQ(
                retired.acquireFileOpsFromHandles(retiredHandles), DiskIoTransfer::FileOpsAcquireStatus::kRetired);
            EXPECT_FALSE(retired.fileOpsAcquired);
        }

        wb.discardPages(fileA.fd(), 0, genA);
        wb.discardPages(fileB.fd(), 0, genB);
        wb.unregisterFile(fileA.fd(), genA);
        wb.unregisterFile(fileB.fd(), genB);
        wb.unregisterInstance(std::move(inst));
    }
}

TEST(DiskIoCoreTest, DeactivatedWriteBehindOwnerDropsChargePreservesCapAndNeverReactivates)
{
    TempFile fileA(static_cast<size_t>(kTestPageBytes * 4));
    TempFile fileB(static_cast<size_t>(kTestPageBytes * 4));
    DiskWriteBehindCore wb;

    constexpr size_t kInitialCap = static_cast<size_t>(kTestPageBytes * 4);
    auto failedOwner = wb.registerInstance(kInitialCap);
    uint64_t const genA = wb.registerFile(fileA.fd(), failedOwner);
    auto hA = wb.resolveFileHandle(fileA.fd());
    ASSERT_NE(hA, nullptr);
    EXPECT_EQ(wb.stats().activePositiveInstances, 1u);
    EXPECT_EQ(wb.processCapacityBytes(), kInitialCap);

    // Deactivate only this owner (modeling sync fallback when 0 disk workers start).
    wb.unregisterInstance(failedOwner);
    EXPECT_EQ(wb.stats().activePositiveInstances, 0u);
    EXPECT_EQ(wb.processCapacityBytes(), kInitialCap);
    EXPECT_FALSE(failedOwner->active.load(std::memory_order_acquire));
    EXPECT_EQ(failedOwner->effectiveLimit.load(std::memory_order_acquire), 0u);
    EXPECT_FALSE(wb.tryReserveStaging(failedOwner, static_cast<size_t>(kTestPageBytes)));

    // Registered file remains tracked for direct-write failure reporting while deactivated.
    wb.recordUntrackedWriteFailure(fileA.fd(), genA, 0, wb.nextOrderSeq(), nullptr, false, kTestPageBytes, hA);
    EXPECT_FALSE(wb.preflightReadSourceResolved(fileA.fd(), 0, genA, failedOwner, hA, kTestPageBytes));

    // A later owner with a larger request stages within the sticky cap while fileA stays non-staging.
    auto laterOwner = wb.registerInstance(kInitialCap * 2);
    uint64_t const genB = wb.registerFile(fileB.fd(), laterOwner);
    EXPECT_EQ(wb.stats().activePositiveInstances, 1u);
    EXPECT_EQ(wb.processCapacityBytes(), kInitialCap);
    EXPECT_EQ(laterOwner->effectiveLimit.load(std::memory_order_acquire), kInitialCap);
    EXPECT_FALSE(wb.tryReserveStaging(failedOwner, static_cast<size_t>(kTestPageBytes)));
    EXPECT_TRUE(wb.tryReserveStaging(laterOwner, static_cast<size_t>(kTestPageBytes)));
    wb.unreserveStaging(laterOwner, static_cast<size_t>(kTestPageBytes));

    wb.discardPages(fileA.fd(), 0, genA);
    wb.discardPages(fileB.fd(), 0, genB);
    wb.unregisterFile(fileA.fd(), genA);
    wb.unregisterFile(fileB.fd(), genB);
    wb.unregisterInstance(std::move(laterOwner));
    wb.unregisterInstance(std::move(failedOwner));
}

TEST(DiskIoCoreTest, SyncWriteDuringPausedRetirementDoesNotOverlapOrCorruptReusedOffset)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 2));
    auto const controlInit = makePattern(kTestPageBytes, 21);
    auto const controlUpdated = makePattern(kTestPageBytes, 22);
    auto const initialBytes = makePattern(kTestPageBytes, 23);
    auto const w1Bytes = makePattern(kTestPageBytes, 24);
    auto const staleBytes = makePattern(kTestPageBytes, 25);
    auto const reusedSyncBytes = makePattern(kTestPageBytes, 26);
    auto const reusedStagedBytes = makePattern(kTestPageBytes, 27);

    ASSERT_TRUE(diskWriteAll(file.fd(), 0, controlInit.data(), kTestPageBytes));
    ASSERT_TRUE(diskWriteAll(file.fd(), kTestPageBytes, initialBytes.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    // Run with a single worker thread to confirm retirement + rejection never deadlocks even with maxWorkers == 1.
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(1, /*maxWriters=*/1, /*detach=*/false), 1u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 4));
    uint64_t const gen = wb.registerFile(file.fd(), inst);
    auto handle = wb.resolveFileHandle(file.fd());
    ASSERT_NE(handle, nullptr);

    std::promise<void> flushEntered;
    auto flushEnteredFuture = flushEntered.get_future();
    std::promise<void> releaseFlush;
    auto releaseFlushFuture = releaseFlush.get_future().share();
    std::atomic<bool> hookedOnce{false};
    std::atomic<bool> flushReleased{false};
    auto releaseFlushOnce = [&]()
    {
        if (!flushReleased.exchange(true))
        {
            releaseFlush.set_value();
        }
    };

    struct HookGuard
    {
        DiskWriteBehindCore& wb;
        DiskIoPoolCore& pool;
        std::function<void()> release;

        ~HookGuard()
        {
            release();
            wb.setPhysicalWriteHookForTesting(nullptr);
            pool.waitIdle();
        }
    } hookGuard{wb, pool, releaseFlushOnce};

    wb.setPhysicalWriteHookForTesting(
        [&](int fd, ssize_t pos, uint64_t /*seq*/, bool isFlush)
        {
            if (isFlush && fd == file.fd() && pos == kTestPageBytes && !hookedOnce.exchange(true))
            {
                flushEntered.set_value();
                releaseFlushFuture.wait_for(std::chrono::seconds(5));
            }
        });

    auto w1 = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, w1Bytes.data(), kTestPageBytes, true, true);
    ASSERT_EQ(w1->writes.size(), 1u);
    auto retiringSlot = w1->writes[0].slot;
    ASSERT_NE(retiringSlot, nullptr);
    pool.submit(w1);
    w1->wait();
    ASSERT_TRUE(w1->ok.load());
    ASSERT_EQ(flushEnteredFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);

    // Pause discardPages(fd, minPos=kTestPageBytes) while W1's flush holds activePhysicalThreads == 1.
    std::promise<void> discardDonePromise;
    auto discardDoneFuture = discardDonePromise.get_future();
    std::atomic<bool> discardDone{false};
    std::thread discardThread(
        [&]()
        {
            wb.discardPages(file.fd(), kTestPageBytes, gen);
            discardDone.store(true, std::memory_order_release);
            discardDonePromise.set_value();
        });

    struct ThreadJoinGuard
    {
        std::function<void()> release;
        std::thread& thread;

        ~ThreadJoinGuard()
        {
            release();
            if (thread.joinable())
            {
                thread.join();
            }
        }
    } discardJoinGuard{releaseFlushOnce, discardThread};

    // Deterministically observe slot->retiring == true via preflight rejection (no sleep).
    auto const retireDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (wb.preflightReadSource(file.fd(), kTestPageBytes))
    {
        ASSERT_LT(std::chrono::steady_clock::now(), retireDeadline);
        std::this_thread::yield();
    }
    EXPECT_FALSE(discardDone.load(std::memory_order_acquire));

    // Null-slot synchronous write targeting the retiring offset must fail closed without blocking or writing disk.
    EXPECT_FALSE(wb.writePageSync(/*slot=*/nullptr, file.fd(), gen, kTestPageBytes, staleBytes.data(), kTestPageBytes,
        wb.nextOrderSeq(), handle, /*leaseHeld=*/false));
    // Tracked-slot synchronous write targeting the retiring offset matches the exact same fail-closed contract.
    EXPECT_FALSE(wb.writePageSync(retiringSlot, file.fd(), gen, kTestPageBytes, staleBytes.data(), kTestPageBytes,
        wb.nextOrderSeq(), handle, /*leaseHeld=*/false));

    // Non-overlapping offset (< minPos) on the same live file must remain fully writable and readable.
    EXPECT_TRUE(wb.writePageSync(/*slot=*/nullptr, file.fd(), gen, 0, controlUpdated.data(), kTestPageBytes,
        wb.nextOrderSeq(), handle, /*leaseHeld=*/false));
    std::vector<std::byte> controlRead(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(wb.readPageSync(file.fd(), 0, controlRead.data(), kTestPageBytes, handle, /*leaseHeld=*/false, gen));
    EXPECT_EQ(controlRead, controlUpdated);

    // Release the flush barrier and let retirement drain cleanly.
    EXPECT_FALSE(discardDone.load(std::memory_order_acquire));
    releaseFlushOnce();
    ASSERT_EQ(discardDoneFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    discardThread.join();
    wb.setPhysicalWriteHookForTesting(nullptr);
    pool.waitIdle();

    // Simulate DiskSlotPool::resize shrink + re-expand on the same live fd and verify file size at each step.
    ASSERT_EQ(::ftruncate(file.fd(), kTestPageBytes), 0);

    struct stat st
    {
    };

    ASSERT_EQ(::fstat(file.fd(), &st), 0);
    EXPECT_EQ(st.st_size, kTestPageBytes);

    ASSERT_EQ(::ftruncate(file.fd(), kTestPageBytes * 2), 0);
    ASSERT_EQ(::fstat(file.fd(), &st), 0);
    EXPECT_EQ(st.st_size, kTestPageBytes * 2);

    // Reuse the discarded offset via both null-slot sync write and staged pool write; verify contents & clean stats.
    EXPECT_TRUE(wb.writePageSync(/*slot=*/nullptr, file.fd(), gen, kTestPageBytes, reusedSyncBytes.data(),
        kTestPageBytes, wb.nextOrderSeq(), handle, /*leaseHeld=*/false));
    std::vector<std::byte> reusedRead(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(wb.readPageSync(
        file.fd(), kTestPageBytes, reusedRead.data(), kTestPageBytes, handle, /*leaseHeld=*/false, gen));
    EXPECT_EQ(reusedRead, reusedSyncBytes);

    auto wReuse
        = makeTrackedWriteTransfer(wb, file.fd(), kTestPageBytes, reusedStagedBytes.data(), kTestPageBytes, true, true);
    pool.submit(wReuse);
    wReuse->wait();
    EXPECT_TRUE(wReuse->ok.load());
    pool.waitIdle();

    std::vector<std::byte> finalControl(static_cast<size_t>(kTestPageBytes), std::byte{0});
    std::vector<std::byte> finalReused(static_cast<size_t>(kTestPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(file.fd(), 0, finalControl.data(), kTestPageBytes));
    ASSERT_TRUE(diskReadAll(file.fd(), kTestPageBytes, finalReused.data(), kTestPageBytes));
    EXPECT_EQ(finalControl, controlUpdated);
    EXPECT_EQ(finalReused, reusedStagedBytes);
    ASSERT_EQ(::fstat(file.fd(), &st), 0);
    EXPECT_EQ(st.st_size, kTestPageBytes * 2);

    auto const s = wb.stats();
    EXPECT_EQ(s.stagedPages, 0u);
    EXPECT_EQ(s.failedPages, 0u);
    EXPECT_EQ(s.logicalReservedBytes, 0u);

    wb.discardPages(file.fd(), 0, gen);
    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, QueuedReaderPreflightBlocksSamePageWithoutStallingCleanPages)
{
    TempFile file(static_cast<size_t>(kTestPageBytes * 6));
    auto const oldBytes = makePattern(kTestPageBytes, 31);
    auto const w0Bytes = makePattern(kTestPageBytes, 32);
    std::vector<std::vector<std::byte>> cleanPatterns;
    for (int i = 0; i < 4; ++i)
    {
        cleanPatterns.push_back(makePattern(kTestPageBytes, static_cast<uint8_t>(40 + i)));
        ASSERT_TRUE(diskWriteAll(
            file.fd(), static_cast<ssize_t>((2 + i) * kTestPageBytes), cleanPatterns.back().data(), kTestPageBytes));
    }
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kTestPageBytes));

    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(kTestPageBytes, &wb);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    auto inst = wb.registerInstance(static_cast<size_t>(kTestPageBytes * 2));
    uint64_t const gen = wb.registerFile(file.fd(), inst);

    std::promise<void> w0Entered;
    auto w0EnteredFuture = w0Entered.get_future();
    std::promise<void> releaseW0;
    auto releaseW0Future = releaseW0.get_future().share();
    std::atomic<bool> w0Hooked{false};
    std::atomic<bool> w0Released{false};
    auto releaseW0Once = [&]()
    {
        if (!w0Released.exchange(true))
        {
            releaseW0.set_value();
        }
    };

    struct HookGuard
    {
        DiskWriteBehindCore& wb;
        DiskIoPoolCore& pool;
        std::function<void()> release;

        ~HookGuard()
        {
            release();
            wb.setPhysicalWriteHookForTesting(nullptr);
            pool.waitIdle();
        }
    } hookGuard{wb, pool, releaseW0Once};

    wb.setPhysicalWriteHookForTesting(
        [&](int fd, ssize_t pos, uint64_t /*seq*/, bool isFlush)
        {
            if (!isFlush && fd == file.fd() && pos == 0 && !w0Hooked.exchange(true))
            {
                w0Entered.set_value();
                releaseW0Future.wait_for(std::chrono::seconds(5));
            }
        });

    auto w0 = makeTrackedWriteTransfer(wb, file.fd(), 0, w0Bytes.data(), kTestPageBytes, true, /*tryStage=*/false);
    ASSERT_EQ(w0->writes.size(), 1u);
    auto page0Slot = w0->writes[0].slot;
    ASSERT_NE(page0Slot, nullptr);
    pool.submit(w0);
    ASSERT_EQ(w0EnteredFuture.wait_for(std::chrono::seconds(2)), std::future_status::ready);

    std::promise<bool> reader0DonePromise;
    auto reader0Future = reader0DonePromise.get_future();
    std::atomic<bool> reader0Done{false};
    std::thread reader0(
        [&]()
        {
            bool const ok = wb.preflightReadSource(file.fd(), 0);
            reader0Done.store(true, std::memory_order_release);
            reader0DonePromise.set_value(ok);
        });

    struct ReaderJoinGuard
    {
        std::function<void()> release;
        std::thread& thread;

        ~ReaderJoinGuard()
        {
            release();
            if (thread.joinable())
            {
                thread.join();
            }
        }
    } readerJoinGuard{releaseW0Once, reader0};

    // Deterministically prove reader0 entered the preflight wait on page 0 before probing unrelated clean pages.
    auto const waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (page0Slot->urgentReaders.load(std::memory_order_acquire) == 0)
    {
        ASSERT_LT(std::chrono::steady_clock::now(), waitDeadline);
        std::this_thread::yield();
    }
    EXPECT_FALSE(reader0Done.load(std::memory_order_acquire));

    // Unrelated clean pages complete preflight and real worker-pool reads immediately while page 0 is parked.
    for (int i = 0; i < 4; ++i)
    {
        ssize_t const cleanPos = static_cast<ssize_t>((2 + i) * kTestPageBytes);
        EXPECT_TRUE(wb.preflightReadSource(file.fd(), cleanPos));
        std::vector<std::byte> dst(static_cast<size_t>(kTestPageBytes), std::byte{0});
        auto cleanRead = makeTrackedReadTransfer(wb, file.fd(), cleanPos, dst.data(), kTestPageBytes);
        pool.submit(cleanRead);
        cleanRead->wait();
        EXPECT_TRUE(cleanRead->ok.load());
        EXPECT_EQ(dst, cleanPatterns[static_cast<size_t>(i)]);
    }

    // Page 0 reader must still be waiting until the direct write settles, then unblock and expose only new bytes.
    EXPECT_FALSE(reader0Done.load(std::memory_order_acquire));
    releaseW0Once();
    w0->wait();
    ASSERT_TRUE(w0->ok.load());
    ASSERT_EQ(reader0Future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(reader0Future.get());
    reader0.join();

    std::vector<std::byte> page0Read(static_cast<size_t>(kTestPageBytes), std::byte{0});
    auto r0 = makeTrackedReadTransfer(wb, file.fd(), 0, page0Read.data(), kTestPageBytes);
    pool.submit(r0);
    r0->wait();
    EXPECT_TRUE(r0->ok.load());
    EXPECT_EQ(page0Read, w0Bytes);

    wb.setPhysicalWriteHookForTesting(nullptr);
    pool.waitIdle();
    wb.discardPages(file.fd(), 0, gen);
    auto const s = wb.stats();
    EXPECT_EQ(s.stagedPages, 0u);
    EXPECT_EQ(s.failedPages, 0u);
    EXPECT_EQ(s.logicalReservedBytes, 0u);

    wb.unregisterFile(file.fd(), gen);
    wb.unregisterInstance(std::move(inst));
}

TEST(DiskIoCoreTest, UnrepairableEmergencySlotFailsWritesClosedAndReleaseEpochTracksTrims)
{
    constexpr ssize_t kSlotBytes = 4096;
    constexpr size_t kSlots = 80;
    DiskWriteBehindCore wb;
    DiskIoPoolCore pool(/*chunkBytes=*/kSlotBytes, /*writeBehind=*/&wb);
    pool.start(/*numWorkers=*/2);

    auto inst = wb.registerInstance(static_cast<size_t>(4 * kSlotBytes));
    auto makeManagedFd = [&]()
    {
        TempFile tf(kSlots * static_cast<size_t>(kSlotBytes));
        int const ownedFd = ::dup(tf.fd());
        EXPECT_GE(ownedFd, 0);
        return ownedFd;
    };

    auto hA = wb.registerOwnedFile(makeManagedFd(), inst);
    wb.reserveFileSlots(hA, kSlotBytes, kSlots);

    // 65 simultaneous OOM failures exhaust the 64-entry detail table on hA, making slot 64 unrepairable.
    wb.injectFailureRecordAllocFailuresForTesting(65);
    for (size_t i = 0; i < 65; ++i)
    {
        wb.recordUntrackedWriteFailure(hA->fd, hA->fileGeneration, static_cast<ssize_t>(i * kSlotBytes));
    }
    ssize_t const unrepairablePos = static_cast<ssize_t>(64 * kSlotBytes);
    ssize_t const healthyPos = static_cast<ssize_t>(70 * kSlotBytes);
    EXPECT_TRUE(wb.isUnrepairableEmergencySlot(hA->fd, hA->fileGeneration, unrepairablePos, hA.get()));
    EXPECT_FALSE(wb.isUnrepairableEmergencySlot(hA->fd, hA->fileGeneration, healthyPos, hA.get()));

    auto const payload = makePattern(kSlotBytes, 0x3C);
    // Sync write to the unrepairable 65th slot must fail closed instead of returning success on an unreadable slot.
    EXPECT_FALSE(wb.writePageSync(nullptr, hA->fd, hA->fileGeneration, unrepairablePos, payload.data(), kSlotBytes));
    EXPECT_TRUE(wb.writePageSync(nullptr, hA->fd, hA->fileGeneration, healthyPos, payload.data(), kSlotBytes));
    EXPECT_TRUE(wb.preflightReadSource(hA->fd, healthyPos));

    // Async direct untracked write to the unrepairable slot must also fail closed.
    auto directTx = std::make_shared<DiskIoTransfer>();
    directTx->isRead = false;
    directTx->writeBehind = &wb;
    directTx->numBytes = kSlotBytes;
    directTx->writes.push_back(
        DiskIoWriteTask{hA->fd, unrepairablePos, payload.data(), hA->fileGeneration, nullptr, 0, {}, false, hA});
    ASSERT_TRUE(directTx->acquireFileOps());
    pool.submit(directTx);
    directTx->wait();
    EXPECT_FALSE(directTx->ok.load());

    // Async staged write to the unrepairable slot must fail closed and release its staging reservation cleanly.
    uint64_t stagedSeq = 0;
    auto stagedSlot = wb.prepareWriteSlotResolved(
        hA->fd, unrepairablePos, /*requireSlot=*/true, hA->fileGeneration, inst, hA, &stagedSeq);
    ASSERT_NE(stagedSlot, nullptr);
    ASSERT_EQ(wb.tryReserveStagingPages(inst, static_cast<size_t>(kSlotBytes), 1), 1u);
    auto stagedTx = std::make_shared<DiskIoTransfer>();
    stagedTx->isRead = false;
    stagedTx->writeBehind = &wb;
    stagedTx->numBytes = kSlotBytes;
    stagedTx->stagedTaskCount = 1;
    stagedTx->stagedInstance = inst;
    stagedTx->unconsumedStagingBytes.store(static_cast<size_t>(kSlotBytes), std::memory_order_relaxed);
    stagedTx->writes.push_back(DiskIoWriteTask{
        hA->fd, unrepairablePos, payload.data(), hA->fileGeneration, stagedSlot, stagedSeq, {}, false, hA});
    ASSERT_TRUE(stagedTx->acquireFileOps());
    pool.submit(stagedTx);
    stagedTx->wait();
    EXPECT_FALSE(stagedTx->ok.load());
    EXPECT_EQ(wb.stats().logicalReservedBytes, 0u);

    // Physical staging buffer release advances releaseBeginEpoch so concurrent budget samplers detect shrinkage.
    auto const snapBefore = wb.hostBudgetSnapshot();
    auto buf = wb.takeBuffer(static_cast<size_t>(kSlotBytes));
    ASSERT_NE(buf, nullptr);
    wb.returnPhysicalBuffer(std::move(buf), static_cast<size_t>(kSlotBytes));
    wb.trimIdleBuffers();
    auto const snapAfter = wb.hostBudgetSnapshot();
    EXPECT_GT(snapAfter.releaseBeginEpoch, snapBefore.releaseBeginEpoch);
    EXPECT_EQ(snapAfter.releasingBytes, 0u);

    pool.waitIdle();
    wb.retireFile(hA);
    wb.discardPages(hA->fd, 0, hA->fileGeneration);
    wb.unregisterFile(hA->fd, hA->fileGeneration);
    hA.reset();
    wb.unregisterInstance(std::move(inst));
    EXPECT_FALSE(wb.hasFailureState());
}

} // namespace
