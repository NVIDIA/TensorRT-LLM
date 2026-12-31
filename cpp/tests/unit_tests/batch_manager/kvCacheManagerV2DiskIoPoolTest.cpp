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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/copyUtils.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{

namespace kv = tensorrt_llm::batch_manager::kv_cache_manager_v2;

constexpr size_t kPageBytes = kv::kDirectIoAlignment; // 4 KiB

struct AlignedFree
{
    void operator()(std::byte* ptr) const noexcept
    {
        std::free(ptr);
    }
};

using AlignedBuffer = std::unique_ptr<std::byte, AlignedFree>;

AlignedBuffer makeAlignedBuffer(size_t numBytes)
{
    void* raw = nullptr;
    int const rc = ::posix_memalign(&raw, kv::kDirectIoAlignment, numBytes);
    EXPECT_EQ(rc, 0);
    std::memset(raw, 0, numBytes);
    return AlignedBuffer(static_cast<std::byte*>(raw));
}

void fillPattern(std::byte* buf, size_t numBytes, uint8_t seed)
{
    for (size_t i = 0; i < numBytes; ++i)
    {
        buf[i] = static_cast<std::byte>((i * 31 + seed) & 0xFFU);
    }
}

class TempDiskFile
{
public:
    TempDiskFile(size_t numBytes, bool requestDirectIo)
    {
        std::string tmpl = ::testing::TempDir() + "/kvcm2_disk_pool_test_XXXXXX";
        mFd = ::mkstemp(tmpl.data());
        EXPECT_GE(mFd, 0);
        if (mFd >= 0)
        {
            ::unlink(tmpl.c_str());
            EXPECT_EQ(::ftruncate(mFd, static_cast<off_t>(numBytes)), 0);
            if (requestDirectIo && numBytes >= kv::kDirectIoAlignment)
            {
                int const origFlags = ::fcntl(mFd, F_GETFL);
                if (origFlags >= 0 && ::fcntl(mFd, F_SETFL, origFlags | O_DIRECT) == 0)
                {
                    auto probeBuf = makeAlignedBuffer(kv::kDirectIoAlignment);
                    bool const probeOk = probeBuf != nullptr
                        && ::pwrite(mFd, probeBuf.get(), kv::kDirectIoAlignment, 0)
                            == static_cast<ssize_t>(kv::kDirectIoAlignment)
                        && ::pread(mFd, probeBuf.get(), kv::kDirectIoAlignment, 0)
                            == static_cast<ssize_t>(kv::kDirectIoAlignment);
                    if (probeOk)
                    {
                        mDirectIo = true;
                    }
                    else
                    {
                        static_cast<void>(::fcntl(mFd, F_SETFL, origFlags));
                    }
                }
            }
        }
    }

    ~TempDiskFile()
    {
        if (mFd >= 0)
        {
            ::close(mFd);
        }
    }

    TempDiskFile(TempDiskFile const&) = delete;
    TempDiskFile& operator=(TempDiskFile const&) = delete;

    [[nodiscard]] int fd() const noexcept
    {
        return mFd;
    }

    [[nodiscard]] bool directIo() const noexcept
    {
        return mDirectIo;
    }

private:
    int mFd{-1};
    bool mDirectIo{false};
};

class DiskIoDrainGuard
{
public:
    DiskIoDrainGuard() = default;
    DiskIoDrainGuard(DiskIoDrainGuard const&) = delete;
    DiskIoDrainGuard& operator=(DiskIoDrainGuard const&) = delete;

    ~DiskIoDrainGuard()
    {
        kv::setDiskIoPausedForTesting(false);
        kv::injectDiskIoFaultsForTesting(0, 0);
        kv::delayBackgroundDiskWritesForTesting(0.0);
        kv::waitForDiskIo();
    }
};

class DiskIoPoolTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        kv::configureAsyncDiskIo(4);
        kv::setDiskIoPausedForTesting(false);
        kv::injectDiskIoFaultsForTesting(0, 0);
        kv::delayBackgroundDiskWritesForTesting(0.0);
        kv::waitForDiskIo();
        static_cast<void>(kv::getAndResetDiskIoPoolStats());
    }

    void TearDown() override
    {
        kv::setDiskIoPausedForTesting(false);
        kv::injectDiskIoFaultsForTesting(0, 0);
        kv::delayBackgroundDiskWritesForTesting(0.0);
        kv::waitForDiskIo();
        static_cast<void>(kv::getAndResetDiskIoPoolStats());
    }
};

TEST(DiskIoReadWriteLoopTest, EofReturnsEioEvenWithStaleEintr)
{
    TempDiskFile file(kPageBytes / 2, /*requestDirectIo=*/false);
    ASSERT_GE(file.fd(), 0);
    auto buf = makeAlignedBuffer(kPageBytes);

    // Seed errno with EINTR before a read that hits EOF: loopedReadWrite must return EIO instead of looping forever.
    errno = EINTR;
    EXPECT_EQ(kv::diskReadAll(file.fd(), 0, buf.get(), static_cast<ssize_t>(kPageBytes)), EIO);

    errno = EINTR;
    EXPECT_EQ(
        kv::diskReadAll(file.fd(), static_cast<ssize_t>(kPageBytes * 4), buf.get(), static_cast<ssize_t>(kPageBytes)),
        EIO);

    EXPECT_EQ(kv::diskReadAll(-1, 0, buf.get(), static_cast<ssize_t>(kPageBytes)), EBADF);
}

TEST(DiskIoReadWriteLoopTest, DiskSlotPoolDirectIoAlignmentAndFallback)
{
    std::string const dir = ::testing::TempDir();
    // Aligned slot size with directIo=true requests O_DIRECT and falls back cleanly if the filesystem refuses it.
    kv::DiskSlotPool alignedPool(dir, kPageBytes * 2, 4, /*directIo=*/true);
    EXPECT_GE(alignedPool.fd(), 0);
    auto src = makeAlignedBuffer(kPageBytes * 2);
    auto dst = makeAlignedBuffer(kPageBytes * 2);
    fillPattern(src.get(), kPageBytes * 2, 7);
    auto const addr = std::get<kv::DiskAddress>(alignedPool.slotAddress(kv::SlotId{2}));
    EXPECT_EQ(addr.pos % static_cast<ssize_t>(kv::kDirectIoAlignment), 0);
    ASSERT_EQ(kv::diskWriteAll(addr.fd, addr.pos, src.get(), static_cast<ssize_t>(kPageBytes * 2)), 0);
    ASSERT_EQ(kv::diskReadAll(addr.fd, addr.pos, dst.get(), static_cast<ssize_t>(kPageBytes * 2)), 0);
    EXPECT_EQ(std::memcmp(src.get(), dst.get(), kPageBytes * 2), 0);
    alignedPool.destroy();

    // Unaligned slot size never uses O_DIRECT even when requested.
    kv::DiskSlotPool unalignedPool(dir, kPageBytes + 512, 2, /*directIo=*/true);
    EXPECT_FALSE(unalignedPool.directIo());
    unalignedPool.destroy();

    // Explicit directIo=false stays buffered even for aligned slot sizes.
    kv::DiskSlotPool bufferedPool(dir, kPageBytes, 2, /*directIo=*/false);
    EXPECT_FALSE(bufferedPool.directIo());
    bufferedPool.destroy();
}

TEST_F(DiskIoPoolTest, UnfencedReadWriteCopyRoundTripAndStats)
{
    ASSERT_TRUE(kv::asyncDiskIoEnabled());
    constexpr size_t kNumPages = 8;
    TempDiskFile srcFile(kNumPages * kPageBytes, /*requestDirectIo=*/true);
    TempDiskFile dstFile(kNumPages * kPageBytes, /*requestDirectIo=*/true);
    ASSERT_GE(srcFile.fd(), 0);
    ASSERT_GE(dstFile.fd(), 0);

    auto writeBuf = makeAlignedBuffer(kNumPages * kPageBytes);
    auto readBuf = makeAlignedBuffer(kNumPages * kPageBytes);
    DiskIoDrainGuard drainGuard;
    for (size_t i = 0; i < kNumPages; ++i)
    {
        fillPattern(writeBuf.get() + i * kPageBytes, kPageBytes, static_cast<uint8_t>(19 + i * 37));
    }

    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> writeTasks;
    for (size_t i = 0; i < kNumPages; ++i)
    {
        writeTasks.push_back(kv::Task<kv::DiskAddress, kv::MemAddress>{
            kv::DiskAddress{srcFile.fd(), static_cast<ssize_t>(i * kPageBytes)},
            reinterpret_cast<kv::MemAddress>(writeBuf.get() + i * kPageBytes)});
    }
    auto writeTicket = kv::copyHostToDiskUnfenced(std::move(writeTasks), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(writeTicket->wait(), kv::DiskReadStatus::kOk);
    EXPECT_EQ(writeTicket->error(), 0);

    std::vector<kv::Task<kv::DiskAddress, kv::DiskAddress>> copyTasks;
    for (size_t i = 0; i < kNumPages; ++i)
    {
        copyTasks.push_back(kv::Task<kv::DiskAddress, kv::DiskAddress>{
            kv::DiskAddress{dstFile.fd(), static_cast<ssize_t>(i * kPageBytes)},
            kv::DiskAddress{srcFile.fd(), static_cast<ssize_t>(i * kPageBytes)}});
    }
    auto copyTicket = kv::copyDiskToDiskUnfenced(std::move(copyTasks), static_cast<ssize_t>(kPageBytes), nullptr, true);
    ASSERT_EQ(copyTicket->wait(), kv::DiskReadStatus::kOk);
    EXPECT_EQ(copyTicket->error(), 0);

    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> readTasks;
    for (size_t i = 0; i < kNumPages; ++i)
    {
        readTasks.push_back(
            kv::Task<kv::MemAddress, kv::DiskAddress>{reinterpret_cast<kv::MemAddress>(readBuf.get() + i * kPageBytes),
                kv::DiskAddress{dstFile.fd(), static_cast<ssize_t>(i * kPageBytes)}});
    }
    auto readTicket = kv::copyDiskToHostUnfenced(std::move(readTasks), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(readTicket->wait(), kv::DiskReadStatus::kOk);
    EXPECT_EQ(readTicket->error(), 0);
    EXPECT_EQ(std::memcmp(writeBuf.get(), readBuf.get(), kNumPages * kPageBytes), 0);

    kv::waitForDiskIo();
    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.readBytes, 2 * kNumPages * kPageBytes);
    EXPECT_EQ(stats.writeBytes, 2 * kNumPages * kPageBytes);
    EXPECT_EQ(stats.requiredWriteBytes, kNumPages * kPageBytes);
    EXPECT_EQ(stats.backgroundWriteBytes, kNumPages * kPageBytes);
    EXPECT_EQ(stats.readOps, 2 * kNumPages);
    EXPECT_EQ(stats.writeOps, 2 * kNumPages);
    EXPECT_EQ(stats.readErrors, 0U);
    EXPECT_EQ(stats.writeErrors, 0U);
    EXPECT_EQ(stats.queueDepth, 0U);
    EXPECT_EQ(stats.pendingWriteBytes, 0U);

    auto const emptyStats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(emptyStats.readBytes, 0U);
    EXPECT_EQ(emptyStats.writeBytes, 0U);
}

TEST_F(DiskIoPoolTest, UnfencedTicketCallbacksKeepDeferredResourceAliveUntilDone)
{
    TempDiskFile file(kPageBytes, /*requestDirectIo=*/false);
    ASSERT_GE(file.fd(), 0);
    auto buf = makeAlignedBuffer(kPageBytes);
    std::atomic<int> cbCalls{0};
    std::atomic<int> cbStatus{-1};
    DiskIoDrainGuard drainGuard;
    fillPattern(buf.get(), kPageBytes, 33);

    kv::setDiskIoPausedForTesting(true);
    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> tasks{
        {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(buf.get())}};
    auto ticket = kv::copyHostToDiskUnfenced(std::move(tasks), static_cast<ssize_t>(kPageBytes));

    auto lifetimeToken = std::make_shared<int>(42);
    std::weak_ptr<int> weakToken = lifetimeToken;
    ticket->onComplete(
        [token = std::move(lifetimeToken), &cbCalls, &cbStatus](kv::DiskReadStatus status, int err)
        {
            EXPECT_EQ(err, 0);
            cbStatus.store(static_cast<int>(status), std::memory_order_relaxed);
            cbCalls.fetch_add(1, std::memory_order_relaxed);
            static_cast<void>(token);
        });
    EXPECT_EQ(ticket->query(), kv::DiskReadStatus::kPending);
    EXPECT_FALSE(weakToken.expired());
    EXPECT_EQ(kv::pendingDiskWriteBytes(), kPageBytes);

    kv::setDiskIoPausedForTesting(false);
    ASSERT_EQ(ticket->wait(), kv::DiskReadStatus::kOk);
    // Callback must finish and drop its captured token before wait() returns.
    EXPECT_EQ(cbCalls.load(), 1);
    EXPECT_EQ(cbStatus.load(), static_cast<int>(kv::DiskReadStatus::kOk));
    EXPECT_TRUE(weakToken.expired());
    EXPECT_EQ(kv::pendingDiskWriteBytes(), 0U);

    // Registering a callback after completion invokes it immediately.
    int lateCalls = 0;
    ticket->onComplete(
        [&lateCalls](kv::DiskReadStatus status, int err)
        {
            EXPECT_EQ(status, kv::DiskReadStatus::kOk);
            EXPECT_EQ(err, 0);
            ++lateCalls;
        });
    EXPECT_EQ(lateCalls, 1);
}

TEST_F(DiskIoPoolTest, InjectedReadAndWriteFailuresReportErrorsAndRecover)
{
    TempDiskFile file(2 * kPageBytes, /*requestDirectIo=*/false);
    ASSERT_GE(file.fd(), 0);
    auto writeBuf = makeAlignedBuffer(2 * kPageBytes);
    auto readBuf = makeAlignedBuffer(2 * kPageBytes);
    DiskIoDrainGuard drainGuard;
    fillPattern(writeBuf.get(), 2 * kPageBytes, 55);

    kv::injectDiskIoFaultsForTesting(/*readFailures=*/0, /*writeFailures=*/1);
    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> badWrite{
        {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}};
    auto failWriteTicket = kv::copyHostToDiskUnfenced(std::move(badWrite), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failWriteTicket->wait(), kv::DiskReadStatus::kFailed);
    EXPECT_EQ(failWriteTicket->error(), EIO);
    EXPECT_TRUE(kv::consumeFailedDiskWrite(file.fd(), 0));
    EXPECT_FALSE(kv::consumeFailedDiskWrite(file.fd(), 0));

    // Clean write succeeds and supersedes previous failure.
    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> goodWrite{
        {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}};
    auto okWriteTicket = kv::copyHostToDiskUnfenced(std::move(goodWrite), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(okWriteTicket->wait(), kv::DiskReadStatus::kOk);

    // Inject one read failure, then verify subsequent read succeeds.
    kv::injectDiskIoFaultsForTesting(/*readFailures=*/1, /*writeFailures=*/0);
    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> badRead{
        {reinterpret_cast<kv::MemAddress>(readBuf.get()), kv::DiskAddress{file.fd(), 0}}};
    auto failReadTicket = kv::copyDiskToHostUnfenced(std::move(badRead), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failReadTicket->wait(), kv::DiskReadStatus::kFailed);
    EXPECT_EQ(failReadTicket->error(), EIO);

    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> goodRead{
        {reinterpret_cast<kv::MemAddress>(readBuf.get()), kv::DiskAddress{file.fd(), 0}}};
    auto okReadTicket = kv::copyDiskToHostUnfenced(std::move(goodRead), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(okReadTicket->wait(), kv::DiskReadStatus::kOk);
    EXPECT_EQ(std::memcmp(writeBuf.get(), readBuf.get(), kPageBytes), 0);

    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.readErrors, 1U);
    EXPECT_EQ(stats.writeErrors, 1U);
    EXPECT_EQ(stats.readBytes, kPageBytes);
    EXPECT_EQ(stats.writeBytes, kPageBytes);

    // A disk-to-disk copy whose source read fails counts a read error (not a write error) and invalidates dst.
    kv::injectDiskIoFaultsForTesting(/*readFailures=*/1, /*writeFailures=*/0);
    std::vector<kv::Task<kv::DiskAddress, kv::DiskAddress>> badCopy{
        {kv::DiskAddress{file.fd(), static_cast<ssize_t>(kPageBytes)}, kv::DiskAddress{file.fd(), 0}}};
    auto failCopyTicket = kv::copyDiskToDiskUnfenced(std::move(badCopy), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failCopyTicket->wait(), kv::DiskReadStatus::kFailed);
    EXPECT_EQ(failCopyTicket->error(), EIO);
    EXPECT_TRUE(kv::consumeFailedDiskWrite(file.fd(), static_cast<ssize_t>(kPageBytes)));
    auto const copyStats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(copyStats.readOps, 1U);
    EXPECT_EQ(copyStats.readErrors, 1U);
    EXPECT_EQ(copyStats.writeOps, 0U);
    EXPECT_EQ(copyStats.writeErrors, 0U);
}

TEST_F(DiskIoPoolTest, BackgroundWriteScopePromotionBypassesDelayAndCountsRequired)
{
    TempDiskFile file(kPageBytes, /*requestDirectIo=*/false);
    ASSERT_GE(file.fd(), 0);
    auto writeBuf = makeAlignedBuffer(kPageBytes);
    DiskIoDrainGuard drainGuard;
    fillPattern(writeBuf.get(), kPageBytes, 77);

    kv::delayBackgroundDiskWritesForTesting(10.0);
    std::shared_ptr<kv::DiskIoTicket> bgTicket;
    std::shared_ptr<kv::BackgroundDiskWrites const> writes;
    {
        kv::BackgroundDiskWriteScope scope;
        std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> tasks{
            {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}};
        bgTicket = kv::copyHostToDiskUnfenced(std::move(tasks), static_cast<ssize_t>(kPageBytes));
        writes = scope.takeWrites();
    }
    ASSERT_NE(writes, nullptr);
    EXPECT_EQ(bgTicket->query(), kv::DiskReadStatus::kPending);

    // Promote to a required write so it finishes promptly without waiting for the 10-second background delay.
    auto const start = std::chrono::steady_clock::now();
    kv::promoteBackgroundDiskWrites(*writes);
    ASSERT_EQ(bgTicket->wait(), kv::DiskReadStatus::kOk);
    auto const elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_LT(elapsed, std::chrono::seconds(5));

    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.writeBytes, kPageBytes);
    EXPECT_EQ(stats.requiredWriteBytes, kPageBytes);
    EXPECT_EQ(stats.backgroundWriteBytes, 0U);
}

TEST_F(DiskIoPoolTest, BackgroundWriteBudgetAndPromoteCompactionPreservesRemainingWrites)
{
    constexpr size_t kExpectedBudget = size_t{16} << 30;
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kExpectedBudget);

    constexpr size_t kNumPagesPerBatch = 16;
    constexpr size_t kTotalPages = 3 * kNumPagesPerBatch;
    TempDiskFile file(kTotalPages * kPageBytes, /*requestDirectIo=*/false);
    ASSERT_GE(file.fd(), 0);
    auto writeBuf = makeAlignedBuffer(kTotalPages * kPageBytes);
    auto readBuf = makeAlignedBuffer(kTotalPages * kPageBytes);
    DiskIoDrainGuard drainGuard;
    for (size_t i = 0; i < kTotalPages; ++i)
    {
        fillPattern(writeBuf.get() + i * kPageBytes, kPageBytes, static_cast<uint8_t>(11 + i * 13));
    }

    auto makeTasks = [&](size_t startPage, size_t count)
    {
        std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> tasks;
        tasks.reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            size_t const p = startPage + i;
            tasks.push_back(kv::Task<kv::DiskAddress, kv::MemAddress>{
                kv::DiskAddress{file.fd(), static_cast<ssize_t>(p * kPageBytes)},
                reinterpret_cast<kv::MemAddress>(writeBuf.get() + p * kPageBytes)});
        }
        return tasks;
    };

    kv::delayBackgroundDiskWritesForTesting(10.0);
    std::shared_ptr<kv::DiskIoTicket> t0;
    std::shared_ptr<kv::DiskIoTicket> t1;
    std::shared_ptr<kv::DiskIoTicket> t2;
    std::shared_ptr<kv::BackgroundDiskWrites const> middleWrites;
    {
        kv::BackgroundDiskWriteScope s0;
        t0 = kv::copyHostToDiskUnfenced(makeTasks(0, kNumPagesPerBatch), static_cast<ssize_t>(kPageBytes));
    }
    {
        kv::BackgroundDiskWriteScope s1;
        t1 = kv::copyHostToDiskUnfenced(
            makeTasks(kNumPagesPerBatch, kNumPagesPerBatch), static_cast<ssize_t>(kPageBytes));
        middleWrites = s1.takeWrites();
    }
    {
        kv::BackgroundDiskWriteScope s2;
        t2 = kv::copyHostToDiskUnfenced(
            makeTasks(2 * kNumPagesPerBatch, kNumPagesPerBatch), static_cast<ssize_t>(kPageBytes));
    }
    ASSERT_NE(middleWrites, nullptr);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kExpectedBudget - kTotalPages * kPageBytes);

    // Promote only the middle transfer: it finishes promptly as required while t0 and t2 stay in mBackground.
    kv::promoteBackgroundDiskWrites(*middleWrites);
    ASSERT_EQ(t1->wait(), kv::DiskReadStatus::kOk);
    EXPECT_EQ(t0->query(), kv::DiskReadStatus::kPending);
    EXPECT_EQ(t2->query(), kv::DiskReadStatus::kPending);

    kv::delayBackgroundDiskWritesForTesting(0.0);
    ASSERT_EQ(t0->wait(), kv::DiskReadStatus::kOk);
    ASSERT_EQ(t2->wait(), kv::DiskReadStatus::kOk);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kExpectedBudget);

    for (size_t i = 0; i < kTotalPages; ++i)
    {
        ASSERT_EQ(kv::diskReadAll(file.fd(), static_cast<ssize_t>(i * kPageBytes), readBuf.get() + i * kPageBytes,
                      static_cast<ssize_t>(kPageBytes)),
            0);
    }
    EXPECT_EQ(std::memcmp(writeBuf.get(), readBuf.get(), kTotalPages * kPageBytes), 0);

    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.writeBytes, kTotalPages * kPageBytes);
    EXPECT_EQ(stats.requiredWriteBytes, kNumPagesPerBatch * kPageBytes);
    EXPECT_EQ(stats.backgroundWriteBytes, 2 * kNumPagesPerBatch * kPageBytes);
}

} // namespace
