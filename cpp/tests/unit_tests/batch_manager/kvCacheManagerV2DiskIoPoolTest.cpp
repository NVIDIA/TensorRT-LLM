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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/coldPageCodec.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/copyEngine.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/copyUtils.h"

#include <gtest/gtest.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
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
    if (rc != 0 || raw == nullptr)
    {
        return AlignedBuffer(nullptr);
    }
    std::memset(raw, 0, numBytes);
    return AlignedBuffer(static_cast<std::byte*>(raw));
}

void fillPattern(std::byte* buf, size_t numBytes, uint8_t seed)
{
    for (size_t i = 0; i < numBytes; ++i)
    {
        size_t const mixed = (i * 31) ^ ((i >> 8) * 17) ^ ((i >> 16) * 7) ^ ((i >> 22) * 13);
        buf[i] = static_cast<std::byte>((mixed + seed) & 0xFFU);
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
    EXPECT_EQ((::fcntl(alignedPool.fd(), F_GETFL) & O_DIRECT) != 0, alignedPool.directIo());
    auto src = makeAlignedBuffer(kPageBytes * 2);
    auto dst = makeAlignedBuffer(kPageBytes * 2);
    fillPattern(src.get(), kPageBytes * 2, 7);
    auto const addr = std::get<kv::DiskAddress>(alignedPool.slotAddress(kv::SlotId{2}));
    EXPECT_EQ(addr.pos % static_cast<ssize_t>(kv::kDirectIoAlignment), 0);
    ASSERT_EQ(kv::diskWriteAll(addr.fd, addr.pos, src.get(), static_cast<ssize_t>(kPageBytes * 2)), 0);
    ASSERT_EQ(kv::diskReadAll(addr.fd, addr.pos, dst.get(), static_cast<ssize_t>(kPageBytes * 2)), 0);
    EXPECT_EQ(std::memcmp(src.get(), dst.get(), kPageBytes * 2), 0);

    // Growing the pool preserves O_DIRECT state and new slots remain usable.
    bool const directBeforeResize = alignedPool.directIo();
    alignedPool.resize(6);
    EXPECT_EQ(alignedPool.directIo(), directBeforeResize);
    EXPECT_EQ((::fcntl(alignedPool.fd(), F_GETFL) & O_DIRECT) != 0, alignedPool.directIo());
    auto const grownAddr = std::get<kv::DiskAddress>(alignedPool.slotAddress(kv::SlotId{5}));
    ASSERT_EQ(kv::diskWriteAll(grownAddr.fd, grownAddr.pos, src.get(), static_cast<ssize_t>(kPageBytes * 2)), 0);
    ASSERT_EQ(kv::diskReadAll(grownAddr.fd, grownAddr.pos, dst.get(), static_cast<ssize_t>(kPageBytes * 2)), 0);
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

    // Shared staging alignment helper and aligned cold-page codec rounding.
    EXPECT_EQ(kv::directIoStagingAlignment(kPageBytes, 1), kv::kDirectIoAlignment);
    EXPECT_EQ(kv::directIoStagingAlignment(kPageBytes + 16, 16), 16U);
    EXPECT_EQ(kv::directIoStagingAlignment(0, 16), 16U);

    kv::SlotDescVariant variant{kv::LifeCycleId{0},
        kv::TypedVec<kv::PoolIndex, kv::CoalescedBuffer>{kv::CoalescedBuffer{1000, {kv::BufferId{0, "k"}}, false}}};
    kv::PoolGroupDesc desc{kv::PoolGroupIndex{0}, 2, kv::SlotDesc{{std::move(variant)}},
        kv::TypedVec<kv::PoolIndex, kv::PoolDesc>{
            kv::PoolDesc{kv::PoolIndex{0}, kv::MemAddress{0x1000}, 1000, kv::CacheTier::GPU_MEM, {}}}};
    auto codec = kv::createAlignedDefaultKvCacheColdPageCodec(kv::kDirectIoAlignment);
    ASSERT_TRUE(codec->configure(&desc, kv::PoolGroupIndex{1}));
    EXPECT_EQ(codec->queryColdPageBytes(kv::LayerGroupId{0}), kv::kDirectIoAlignment);
    auto defaultCodec = kv::createDefaultKvCacheColdPageCodec();
    ASSERT_TRUE(defaultCodec->configure(&desc, kv::PoolGroupIndex{1}));
    EXPECT_EQ(defaultCodec->queryColdPageBytes(kv::LayerGroupId{0}), 1000U);

    kv::DiskIoError const err("disk failure");
    EXPECT_STREQ(err.what(), "disk failure");
}

TEST(DiskIoReadWriteLoopTest, MultiPieceTransferAndCopyEngineTickets)
{
    // Runs on the synchronous path in default order before DiskIoPoolTest starts the async pool, and remains valid
    // under --gtest_shuffle or --gtest_repeat when the process-wide pool is already active.
    constexpr size_t kLargeBytes = (size_t{4} << 20) + kPageBytes; // > 4 MiB chunk size -> 2 pieces
    TempDiskFile srcFile(kLargeBytes, /*requestDirectIo=*/false);
    TempDiskFile dstFile(kLargeBytes, /*requestDirectIo=*/false);
    ASSERT_GE(srcFile.fd(), 0);
    ASSERT_GE(dstFile.fd(), 0);

    auto writeBuf = makeAlignedBuffer(kLargeBytes);
    auto readBuf = makeAlignedBuffer(kLargeBytes);
    fillPattern(writeBuf.get(), kLargeBytes, 91);

    // Exercise > 4 MiB host->disk, disk->disk, and disk->host transfers across multiple pieces.
    auto writeTicket = kv::copyHostToDiskUnfenced(
        {{kv::DiskAddress{srcFile.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}},
        static_cast<ssize_t>(kLargeBytes), /*stream=*/nullptr);
    ASSERT_EQ(writeTicket->wait(), kv::DiskIoStatus::kOk);

    auto copyTicket = kv::copyDiskToDiskUnfenced({{kv::DiskAddress{dstFile.fd(), 0}, kv::DiskAddress{srcFile.fd(), 0}}},
        static_cast<ssize_t>(kLargeBytes),
        /*stream=*/nullptr);
    ASSERT_EQ(copyTicket->wait(), kv::DiskIoStatus::kOk);

    auto readTicket = kv::copyDiskToHostUnfenced(
        {{reinterpret_cast<kv::MemAddress>(readBuf.get()), kv::DiskAddress{dstFile.fd(), 0}}},
        static_cast<ssize_t>(kLargeBytes), /*stream=*/nullptr);
    ASSERT_EQ(readTicket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(std::memcmp(writeBuf.get(), readBuf.get(), kLargeBytes), 0);

    // Exercise CopyEngine(nullptr).transfer() unfenced ticket output for host<->disk.
    constexpr size_t kTasks = 2;
    TempDiskFile engineFile(kTasks * kPageBytes, /*requestDirectIo=*/false);
    ASSERT_GE(engineFile.fd(), 0);
    auto engineSrc = makeAlignedBuffer(kTasks * kPageBytes);
    auto engineDst = makeAlignedBuffer(kTasks * kPageBytes);
    fillPattern(engineSrc.get(), kTasks * kPageBytes, 147);

    kv::CopyEngine engine(nullptr);
    std::vector<kv::CopyTask> toDisk;
    std::vector<kv::CopyTask> toHost;
    for (size_t i = 0; i < kTasks; ++i)
    {
        auto const offset = static_cast<ssize_t>(i * kPageBytes);
        toDisk.push_back({kv::Address{kv::DiskAddress{engineFile.fd(), offset}},
            kv::Address{reinterpret_cast<kv::MemAddress>(engineSrc.get() + i * kPageBytes)}});
        toHost.push_back({kv::Address{reinterpret_cast<kv::MemAddress>(engineDst.get() + i * kPageBytes)},
            kv::Address{kv::DiskAddress{engineFile.fd(), offset}}});
    }

    std::vector<std::shared_ptr<kv::DiskIoTicket>> writeTickets;
    engine.transfer(kv::CacheTier::DISK, kv::CacheTier::HOST_MEM, kPageBytes, toDisk, /*stream=*/nullptr, &writeTickets,
        /*fenceDisk=*/false, /*backgroundDiskWrite=*/false);
    ASSERT_EQ(writeTickets.size(), kTasks);
    for (auto const& t : writeTickets)
    {
        ASSERT_NE(t, nullptr);
        EXPECT_EQ(t->wait(), kv::DiskIoStatus::kOk);
    }

    std::vector<std::shared_ptr<kv::DiskIoTicket>> readTickets;
    engine.transfer(kv::CacheTier::HOST_MEM, kv::CacheTier::DISK, kPageBytes, toHost, /*stream=*/nullptr, &readTickets,
        /*fenceDisk=*/false, /*backgroundDiskWrite=*/false);
    ASSERT_EQ(readTickets.size(), kTasks);
    for (auto const& t : readTickets)
    {
        ASSERT_NE(t, nullptr);
        EXPECT_EQ(t->wait(), kv::DiskIoStatus::kOk);
    }
    EXPECT_EQ(std::memcmp(engineSrc.get(), engineDst.get(), kTasks * kPageBytes), 0);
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
    ASSERT_EQ(writeTicket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(writeTicket->error(), 0);

    std::vector<kv::Task<kv::DiskAddress, kv::DiskAddress>> copyTasks;
    for (size_t i = 0; i < kNumPages; ++i)
    {
        copyTasks.push_back(kv::Task<kv::DiskAddress, kv::DiskAddress>{
            kv::DiskAddress{dstFile.fd(), static_cast<ssize_t>(i * kPageBytes)},
            kv::DiskAddress{srcFile.fd(), static_cast<ssize_t>(i * kPageBytes)}});
    }
    auto copyTicket = kv::copyDiskToDiskUnfenced(
        std::move(copyTasks), static_cast<ssize_t>(kPageBytes), /*stream=*/nullptr, /*isBackground=*/true);
    ASSERT_EQ(copyTicket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(copyTicket->error(), 0);

    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> readTasks;
    for (size_t i = 0; i < kNumPages; ++i)
    {
        readTasks.push_back(
            kv::Task<kv::MemAddress, kv::DiskAddress>{reinterpret_cast<kv::MemAddress>(readBuf.get() + i * kPageBytes),
                kv::DiskAddress{dstFile.fd(), static_cast<ssize_t>(i * kPageBytes)}});
    }
    auto readTicket = kv::copyDiskToHostUnfenced(std::move(readTasks), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(readTicket->wait(), kv::DiskIoStatus::kOk);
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

TEST_F(DiskIoPoolTest, UnfencedTicketStaysPendingWhilePausedAndHandlesMultiPieceTransfer)
{
    constexpr size_t kLargeBytes = (size_t{4} << 20) + kPageBytes; // > 4 MiB chunk size -> 2 pieces
    TempDiskFile file(kLargeBytes, /*requestDirectIo=*/false);
    ASSERT_GE(file.fd(), 0);
    auto writeBuf = makeAlignedBuffer(kLargeBytes);
    auto readBuf = makeAlignedBuffer(kLargeBytes);
    DiskIoDrainGuard drainGuard;
    fillPattern(writeBuf.get(), kLargeBytes, 33);

    kv::setDiskIoPausedForTesting(true);
    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> writeTasks{
        {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}};
    auto ticket = kv::copyHostToDiskUnfenced(std::move(writeTasks), static_cast<ssize_t>(kLargeBytes));

    EXPECT_EQ(ticket->query(), kv::DiskIoStatus::kPending);
    EXPECT_EQ(kv::pendingDiskWriteBytes(), kLargeBytes);

    kv::setDiskIoPausedForTesting(false);
    ASSERT_EQ(ticket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(ticket->error(), 0);
    EXPECT_EQ(kv::pendingDiskWriteBytes(), 0U);

    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> readTasks{
        {reinterpret_cast<kv::MemAddress>(readBuf.get()), kv::DiskAddress{file.fd(), 0}}};
    auto readTicket = kv::copyDiskToHostUnfenced(std::move(readTasks), static_cast<ssize_t>(kLargeBytes));
    ASSERT_EQ(readTicket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(std::memcmp(writeBuf.get(), readBuf.get(), kLargeBytes), 0);

    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.writeOps, 2U);
    EXPECT_EQ(stats.readOps, 2U);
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
    EXPECT_EQ(failWriteTicket->wait(), kv::DiskIoStatus::kFailed);
    EXPECT_EQ(failWriteTicket->error(), EIO);
    EXPECT_TRUE(kv::consumeFailedDiskWrite(file.fd(), 0));
    EXPECT_FALSE(kv::consumeFailedDiskWrite(file.fd(), 0));

    // A subsequent clean write clears an unconsumed failure record via forgetFailedDiskWrites().
    kv::injectDiskIoFaultsForTesting(/*readFailures=*/0, /*writeFailures=*/1);
    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> unconsumedBadWrite{
        {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}};
    auto failAgainTicket = kv::copyHostToDiskUnfenced(std::move(unconsumedBadWrite), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failAgainTicket->wait(), kv::DiskIoStatus::kFailed);
    std::vector<kv::Task<kv::DiskAddress, kv::MemAddress>> goodWrite{
        {kv::DiskAddress{file.fd(), 0}, reinterpret_cast<kv::MemAddress>(writeBuf.get())}};
    auto okWriteTicket = kv::copyHostToDiskUnfenced(std::move(goodWrite), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(okWriteTicket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_FALSE(kv::consumeFailedDiskWrite(file.fd(), 0));

    // Inject one read failure, then verify subsequent read succeeds.
    kv::injectDiskIoFaultsForTesting(/*readFailures=*/1, /*writeFailures=*/0);
    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> badRead{
        {reinterpret_cast<kv::MemAddress>(readBuf.get()), kv::DiskAddress{file.fd(), 0}}};
    auto failReadTicket = kv::copyDiskToHostUnfenced(std::move(badRead), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failReadTicket->wait(), kv::DiskIoStatus::kFailed);
    EXPECT_EQ(failReadTicket->error(), EIO);

    std::vector<kv::Task<kv::MemAddress, kv::DiskAddress>> goodRead{
        {reinterpret_cast<kv::MemAddress>(readBuf.get()), kv::DiskAddress{file.fd(), 0}}};
    auto okReadTicket = kv::copyDiskToHostUnfenced(std::move(goodRead), static_cast<ssize_t>(kPageBytes));
    ASSERT_EQ(okReadTicket->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(std::memcmp(writeBuf.get(), readBuf.get(), kPageBytes), 0);

    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.readErrors, 1U);
    EXPECT_EQ(stats.writeErrors, 2U);
    EXPECT_EQ(stats.readBytes, kPageBytes);
    EXPECT_EQ(stats.writeBytes, kPageBytes);

    // A disk-to-disk copy whose source read fails counts a read error (not a write error) and invalidates dst.
    kv::injectDiskIoFaultsForTesting(/*readFailures=*/1, /*writeFailures=*/0);
    std::vector<kv::Task<kv::DiskAddress, kv::DiskAddress>> badCopy{
        {kv::DiskAddress{file.fd(), static_cast<ssize_t>(kPageBytes)}, kv::DiskAddress{file.fd(), 0}}};
    auto failCopyTicket = kv::copyDiskToDiskUnfenced(std::move(badCopy), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failCopyTicket->wait(), kv::DiskIoStatus::kFailed);
    EXPECT_EQ(failCopyTicket->error(), EIO);
    EXPECT_TRUE(kv::consumeFailedDiskWrite(file.fd(), static_cast<ssize_t>(kPageBytes)));
    auto const copyStats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(copyStats.readOps, 1U);
    EXPECT_EQ(copyStats.readErrors, 1U);
    EXPECT_EQ(copyStats.writeOps, 0U);
    EXPECT_EQ(copyStats.writeErrors, 0U);

    // A disk-to-disk copy whose destination write fails counts a read success, a write error, and invalidates dst.
    kv::injectDiskIoFaultsForTesting(/*readFailures=*/0, /*writeFailures=*/1);
    std::vector<kv::Task<kv::DiskAddress, kv::DiskAddress>> badCopyWrite{
        {kv::DiskAddress{file.fd(), static_cast<ssize_t>(kPageBytes)}, kv::DiskAddress{file.fd(), 0}}};
    auto failCopyWriteTicket = kv::copyDiskToDiskUnfenced(std::move(badCopyWrite), static_cast<ssize_t>(kPageBytes));
    EXPECT_EQ(failCopyWriteTicket->wait(), kv::DiskIoStatus::kFailed);
    EXPECT_EQ(failCopyWriteTicket->error(), EIO);
    EXPECT_TRUE(kv::consumeFailedDiskWrite(file.fd(), static_cast<ssize_t>(kPageBytes)));
    auto const copyWriteStats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(copyWriteStats.readOps, 1U);
    EXPECT_EQ(copyWriteStats.readErrors, 0U);
    EXPECT_EQ(copyWriteStats.writeOps, 1U);
    EXPECT_EQ(copyWriteStats.writeErrors, 1U);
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
    EXPECT_EQ(bgTicket->query(), kv::DiskIoStatus::kPending);

    // Promote to a required write so it finishes promptly without waiting for the 10-second background delay.
    auto const start = std::chrono::steady_clock::now();
    kv::promoteBackgroundDiskWrites(*writes);
    ASSERT_EQ(bgTicket->wait(), kv::DiskIoStatus::kOk);
    auto const elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_LT(elapsed, std::chrono::seconds(5));

    auto const stats = kv::getAndResetDiskIoPoolStats();
    EXPECT_EQ(stats.writeBytes, kPageBytes);
    EXPECT_EQ(stats.requiredWriteBytes, kPageBytes);
    EXPECT_EQ(stats.backgroundWriteBytes, 0U);
}

TEST_F(DiskIoPoolTest, BackgroundWriteBudgetAndPromoteCompactionPreservesRemainingWrites)
{
    EXPECT_EQ(kv::maxBackgroundDiskWriteBytes(), kv::kDefaultMaxBackgroundDiskWriteBytes);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kv::kDefaultMaxBackgroundDiskWriteBytes);

    constexpr size_t kConfiguredBudget = size_t{16} << 30;
    size_t const prevBudget = kv::setMaxBackgroundDiskWriteBytes(kConfiguredBudget);

    struct BudgetRestoreGuard
    {
        size_t prev;

        ~BudgetRestoreGuard()
        {
            kv::setMaxBackgroundDiskWriteBytes(prev);
        }
    } budgetGuard{prevBudget};

    EXPECT_EQ(kv::maxBackgroundDiskWriteBytes(), kConfiguredBudget);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kConfiguredBudget);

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
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kConfiguredBudget - kTotalPages * kPageBytes);

    // Promote only the middle transfer: it finishes promptly as required while t0 and t2 stay in mBackground.
    kv::promoteBackgroundDiskWrites(*middleWrites);
    ASSERT_EQ(t1->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(t0->query(), kv::DiskIoStatus::kPending);
    EXPECT_EQ(t2->query(), kv::DiskIoStatus::kPending);

    kv::delayBackgroundDiskWritesForTesting(0.0);
    ASSERT_EQ(t0->wait(), kv::DiskIoStatus::kOk);
    ASSERT_EQ(t2->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kConfiguredBudget);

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

    // Explicit isBackground=true transfers outside BackgroundDiskWriteScope also charge and release the budget.
    kv::setDiskIoPausedForTesting(true);
    auto explicitWrite = kv::copyHostToDiskUnfenced(
        makeTasks(0, 1), static_cast<ssize_t>(kPageBytes), /*stream=*/nullptr, /*isBackground=*/true);
    auto explicitCopy = kv::copyDiskToDiskUnfenced(
        {{kv::DiskAddress{file.fd(), static_cast<ssize_t>(kPageBytes)}, kv::DiskAddress{file.fd(), 0}}},
        static_cast<ssize_t>(kPageBytes), /*stream=*/nullptr, /*isBackground=*/true);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kConfiguredBudget - 2 * kPageBytes);
    kv::setDiskIoPausedForTesting(false);
    ASSERT_EQ(explicitWrite->wait(), kv::DiskIoStatus::kOk);
    ASSERT_EQ(explicitCopy->wait(), kv::DiskIoStatus::kOk);
    EXPECT_EQ(kv::backgroundDiskWriteBudget(), kConfiguredBudget);
}

} // namespace
