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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/diskIoCore.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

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
    transfer->writes.push_back(DiskIoWriteTask{fd, pos, src});
    transfer->numBytes = numBytes;
    return transfer;
}

std::shared_ptr<DiskIoTransfer> makeReadTransfer(int fd, ssize_t pos, void* dst, ssize_t numBytes)
{
    auto transfer = std::make_shared<DiskIoTransfer>();
    transfer->isRead = true;
    transfer->reads.push_back(DiskIoReadTask{dst, fd, pos});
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

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(4, /*maxWriters=*/2, /*detach=*/false), 4u);

    std::vector<std::vector<std::byte>> writeBufs;
    std::vector<std::shared_ptr<DiskIoTransfer>> writeTransfers;
    for (int i = 0; i < 4; ++i)
    {
        writeBufs.push_back(makePattern(kTestPageBytes, static_cast<uint8_t>(20 + i)));
    }

    pool.holdWrites(std::chrono::seconds(5));
    for (int i = 0; i < 4; ++i)
    {
        auto transfer = makeWriteTransfer(file.fd(), static_cast<ssize_t>(i + 1) * kTestPageBytes,
            writeBufs[static_cast<size_t>(i)].data(), kTestPageBytes);
        pool.submit(transfer);
        writeTransfers.push_back(std::move(transfer));
    }

    ASSERT_TRUE(waitForPeakWriters(pool, 2, std::chrono::seconds(2)));

    std::vector<std::byte> readBack(static_cast<size_t>(kTestPageBytes), std::byte{0});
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

    pool.holdWrites(std::chrono::milliseconds(60));
    auto t0 = makeWriteTransfer(file.fd(), 0, buf0.data(), kTestPageBytes);
    auto t1 = makeWriteTransfer(file.fd(), kTestPageBytes, buf1.data(), kTestPageBytes);
    pool.submit(t0);
    pool.submit(t1);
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

    DiskIoPoolCore pool(kTestPageBytes);
    ASSERT_EQ(pool.start(2, /*maxWriters=*/2, /*detach=*/false), 2u);

    std::mutex failMutex;
    std::vector<std::pair<int, ssize_t>> failedPages;

    setInjectedDiskWriteFailures(1);
    auto transfer = makeWriteTransfer(file.fd(), 0, payload.data(), kTestPageBytes * 2);
    transfer->onWriteFailed = [&](int fd, ssize_t pos)
    {
        std::lock_guard<std::mutex> lock(failMutex);
        failedPages.emplace_back(fd, pos);
    };
    pool.submit(transfer);
    transfer->wait();
    pool.waitIdle();

    EXPECT_FALSE(transfer->ok.load());
    ASSERT_FALSE(failedPages.empty());
    EXPECT_EQ(failedPages.front(), std::make_pair(file.fd(), ssize_t{0}));
}

} // namespace
