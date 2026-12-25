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

// Async disk I/O tests for KVCacheManagerV2's copy path.

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/copyUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/funcGuard.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/poison.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

constexpr ssize_t kPageBytes = ssize_t{1} << 20;

std::byte patternByte(size_t page, size_t offset, uint32_t seed)
{
    uint64_t x = (static_cast<uint64_t>(page) << 32) ^ offset ^ (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 32;
    return static_cast<std::byte>(x & 0xFF);
}

void fillPattern(std::vector<std::byte>& buffer, size_t numPages, uint32_t seed)
{
    for (size_t page = 0; page < numPages; ++page)
    {
        for (size_t offset = 0; offset < static_cast<size_t>(kPageBytes); ++offset)
        {
            buffer[page * kPageBytes + offset] = patternByte(page, offset, seed);
        }
    }
}

// The process-wide pool reads its cap only once. Re-exec without a CUDA fixture or cache allocation.
TEST(DiskIoPoolStartupDeathTest, WriterLimitFromEnvironment)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto const check = [](char const* value, size_t expected)
    {
        if ((value ? setenv(kDiskIoMaxWriteThreadsEnvVar, value, 1) : unsetenv(kDiskIoMaxWriteThreadsEnvVar)) != 0)
        {
            std::_Exit(1);
        }
        configureAsyncDiskIo(4);
        auto const stats = diskIoWriteCapStatsForTesting(false);
        std::_Exit(stats.threads == 4 && stats.maxWriters == expected ? 0 : 1);
    };
    EXPECT_EXIT(check(nullptr, 0), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check("3", 3), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check("3x", 0), ::testing::ExitedWithCode(0), "");
}

template <typename Fn>
class UnconditionalGuard
{
public:
    explicit UnconditionalGuard(Fn fn) noexcept
        : mFn(std::move(fn))
    {
    }

    ~UnconditionalGuard() noexcept
    {
        mFn();
    }

    UnconditionalGuard(UnconditionalGuard const&) = delete;
    UnconditionalGuard& operator=(UnconditionalGuard const&) = delete;

private:
    Fn mFn;
};

int openTempFd(size_t bytes)
{
    char name[] = "/tmp/kvcm2_copy_utils_owned_XXXXXX";
    int const fd = ::mkstemp(name);
    EXPECT_GE(fd, 0);
    ::unlink(name);
    EXPECT_EQ(::ftruncate(fd, static_cast<off_t>(bytes)), 0);
    return fd;
}

class TempFile
{
public:
    explicit TempFile(size_t bytes)
    {
        char name[] = "/tmp/kvcm2_copy_utils_XXXXXX";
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

class KvCacheManagerV2CopyUtilsTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaFree(nullptr), cudaSuccess); // make the primary context current
        ASSERT_EQ(cuStreamCreate(&mStream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    }

    void TearDown() override
    {
        if (mStream != nullptr)
        {
            EXPECT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
            EXPECT_EQ(cuStreamDestroy(mStream), CUDA_SUCCESS);
        }
    }

    CUstream mStream = nullptr;
};

// Under a writer cap below the pool thread count, held writes cannot occupy every worker and reads on another stream
// complete promptly without waiting for the write hold to expire.
TEST_F(KvCacheManagerV2CopyUtilsTest, WriterCapReservesReadWorkers)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    CUstream readStream = nullptr;
    ASSERT_EQ(cuStreamCreate(&readStream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    auto const destroyReadStream = FuncGuard([&readStream]() { static_cast<void>(cuStreamDestroy(readStream)); });

    waitForDiskIo();
    TempFile file(static_cast<size_t>(kPageBytes * 5));
    std::vector<std::byte> seed(static_cast<size_t>(kPageBytes));
    fillPattern(seed, 1, 101);
    std::vector<std::byte> writeBuf(static_cast<size_t>(kPageBytes * 4));
    fillPattern(writeBuf, 4, 202);
    std::vector<std::byte> readBack(static_cast<size_t>(kPageBytes), std::byte{0});

    size_t const previousCap = setDiskIoMaxWriteThreadsForTesting(2);
    auto const cleanup = FuncGuard(
        [this, &readStream, previousCap]()
        {
            holdDiskWritePiecesForTesting(0.0);
            setDiskIoMaxWriteThreadsForTesting(previousCap);
            static_cast<void>(cuStreamSynchronize(mStream));
            static_cast<void>(cuStreamSynchronize(readStream));
            waitForDiskIo();
        });

    ASSERT_TRUE(diskWriteAll(file.fd(), 0, seed.data(), kPageBytes));

    std::vector<Task<DiskAddress, MemAddress>> writeTasks;
    for (int i = 0; i < 4; ++i)
    {
        writeTasks.push_back(
            Task<DiskAddress, MemAddress>{DiskAddress{file.fd(), static_cast<ssize_t>(i + 1) * kPageBytes},
                reinterpret_cast<MemAddress>(writeBuf.data() + static_cast<size_t>(i) * kPageBytes)});
    }

    static_cast<void>(diskIoWriteCapStatsForTesting(true));
    holdDiskWritePiecesForTesting(5.0);
    ASSERT_EQ(copyHostToDisk(std::move(writeTasks), kPageBytes, mStream), CUDA_SUCCESS);

    auto const waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (diskIoWriteCapStatsForTesting(false).peakWriters < 2 && std::chrono::steady_clock::now() < waitDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_EQ(diskIoWriteCapStatsForTesting(false).peakWriters, 2u);

    std::vector<Task<MemAddress, DiskAddress>> readTasks{
        Task<MemAddress, DiskAddress>{reinterpret_cast<MemAddress>(readBack.data()), DiskAddress{file.fd(), 0}}};
    auto const start = std::chrono::steady_clock::now();
    ASSERT_EQ(copyDiskToHost(std::move(readTasks), kPageBytes, readStream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(readStream), CUDA_SUCCESS);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
    EXPECT_EQ(readBack, seed);

    auto const stats = diskIoWriteCapStatsForTesting(false);
    EXPECT_EQ(stats.peakWriters, 2u);
    EXPECT_GE(stats.readsPastCappedWrites, 1u);
    EXPECT_EQ(stats.expiredWriteHolds, 0u);
}

// End-to-end CUDA stream verification of write-behind double failure (staging saturated + direct write fails),
// queued-reader synchronous rejection via preflightReadSource, and recovery after overwrite.
TEST_F(KvCacheManagerV2CopyUtilsTest, WriteBehindDoubleFailureAndQueuedReadRejection)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    CUstream readStream = nullptr;
    ASSERT_EQ(cuStreamCreate(&readStream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    auto const destroyReadStream = FuncGuard([&readStream]() { static_cast<void>(cuStreamDestroy(readStream)); });

    waitForDiskIo();
    setDiskWriteBehindForTesting(static_cast<size_t>(kPageBytes));
    auto const resetWriteBehind = FuncGuard([]() { setDiskWriteBehindForTesting(0); });

    TempFile file(static_cast<size_t>(kPageBytes * 2));
    auto inst = registerDiskWriteBehindInstance(static_cast<size_t>(kPageBytes));
    uint64_t const gen = registerDiskWriteBehindFile(file.fd(), inst);
    auto const unreg = FuncGuard(
        [&]()
        {
            discardDiskWriteBehindPages(file.fd(), 0, gen);
            unregisterDiskWriteBehindFile(file.fd(), gen);
            unregisterDiskWriteBehindInstance(std::move(inst));
        });

    std::vector<std::byte> oldBytes(static_cast<size_t>(kPageBytes));
    std::vector<std::byte> fillerBytes(static_cast<size_t>(kPageBytes));
    std::vector<std::byte> newBytes(static_cast<size_t>(kPageBytes));
    std::vector<std::byte> poisonBytes(static_cast<size_t>(kPageBytes), std::byte{0xCC});
    std::vector<std::byte> readDst = poisonBytes;
    fillPattern(oldBytes, 1, 301);
    fillPattern(fillerBytes, 1, 302);
    fillPattern(newBytes, 1, 303);

    auto const cleanup = FuncGuard(
        [this, &readStream]()
        {
            delayDiskWriteBehindFlushesForTesting(0.0);
            setInjectedDiskWriteFailures(0);
            static_cast<void>(cuStreamSynchronize(mStream));
            static_cast<void>(cuStreamSynchronize(readStream));
            waitForDiskIo();
        });

    ASSERT_TRUE(diskWriteAll(file.fd(), 0, oldBytes.data(), kPageBytes));

    // Fill the 1-page staging pool with slot 1 while flushes are delayed.
    delayDiskWriteBehindFlushesForTesting(5.0);
    ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                 DiskAddress{file.fd(), kPageBytes}, reinterpret_cast<MemAddress>(fillerBytes.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);

    // W2 on slot 0 cannot stage and its direct write fails; immediately calling copyDiskToHost on readStream must wait
    // for W2 to settle and synchronously return an error without overwriting poisonBytes with stale oldBytes.
    setInjectedDiskWriteFailures(1);
    ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                 DiskAddress{file.fd(), 0}, reinterpret_cast<MemAddress>(newBytes.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);

    EXPECT_NE(copyDiskToHost({Task<MemAddress, DiskAddress>{
                                 reinterpret_cast<MemAddress>(readDst.data()), DiskAddress{file.fd(), 0}}},
                  kPageBytes, readStream),
        CUDA_SUCCESS);
    EXPECT_EQ(readDst, poisonBytes);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);

    // Retained-copy failure reporting consumes once, while normal reads remain rejected until overwritten.
    EXPECT_TRUE(consumeFailedDiskWrite(file.fd(), 0));
    EXPECT_FALSE(consumeFailedDiskWrite(file.fd(), 0));
    EXPECT_NE(copyDiskToHost({Task<MemAddress, DiskAddress>{
                                 reinterpret_cast<MemAddress>(readDst.data()), DiskAddress{file.fd(), 0}}},
                  kPageBytes, readStream),
        CUDA_SUCCESS);

    delayDiskWriteBehindFlushesForTesting(0.0);
    waitForDiskIo();

    // A later valid write clears the failure and serves newBytes via staging / disk.
    ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                 DiskAddress{file.fd(), 0}, reinterpret_cast<MemAddress>(newBytes.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    ASSERT_EQ(copyDiskToHost({Task<MemAddress, DiskAddress>{
                                 reinterpret_cast<MemAddress>(readDst.data()), DiskAddress{file.fd(), 0}}},
                  kPageBytes, readStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(readStream), CUDA_SUCCESS);
    EXPECT_EQ(readDst, newBytes);
}

// Verifies L2 physical/logical buffer reuse under cap and T9 zero-quota isolation through the CopyUtils API.
TEST_F(KvCacheManagerV2CopyUtilsTest, WriteBehindReuseAndZeroQuotaIsolation)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    waitForDiskIo();
    setDiskWriteBehindForTesting(static_cast<size_t>(kPageBytes));
    auto const resetWriteBehind = FuncGuard([]() { setDiskWriteBehindForTesting(0); });

    TempFile filePos(static_cast<size_t>(kPageBytes));
    TempFile fileZero(static_cast<size_t>(kPageBytes));
    auto instPos = registerDiskWriteBehindInstance(static_cast<size_t>(kPageBytes));
    auto instZero = registerDiskWriteBehindInstance(0);
    uint64_t const genPos = registerDiskWriteBehindFile(filePos.fd(), instPos);
    uint64_t const genZero = registerDiskWriteBehindFile(fileZero.fd(), instZero);
    auto const unreg = FuncGuard(
        [&]()
        {
            discardDiskWriteBehindPages(filePos.fd(), 0, genPos);
            discardDiskWriteBehindPages(fileZero.fd(), 0, genZero);
            unregisterDiskWriteBehindFile(filePos.fd(), genPos);
            unregisterDiskWriteBehindFile(fileZero.fd(), genZero);
            unregisterDiskWriteBehindInstance(std::move(instPos));
            unregisterDiskWriteBehindInstance(std::move(instZero));
        });

    std::vector<std::byte> payload(static_cast<size_t>(kPageBytes));
    fillPattern(payload, 1, 401);

    auto const cleanup = FuncGuard(
        [this]()
        {
            delayDiskWriteBehindFlushesForTesting(0.0);
            static_cast<void>(cuStreamSynchronize(mStream));
            waitForDiskIo();
        });

    // Zero-quota instance strictly bypasses staging even when flushes are delayed.
    delayDiskWriteBehindFlushesForTesting(5.0);
    ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                 DiskAddress{fileZero.fd(), 0}, reinterpret_cast<MemAddress>(payload.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    EXPECT_EQ(diskWriteBehindPagesForTesting(), 0u);
    delayDiskWriteBehindFlushesForTesting(0.0);

    // Positive-quota instance reuses the same physical buffer across repeated flushes without churn.
    static_cast<void>(diskWriteBehindStatsForTesting(true));
    for (int i = 0; i < 6; ++i)
    {
        ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                     DiskAddress{filePos.fd(), 0}, reinterpret_cast<MemAddress>(payload.data())}},
                      kPageBytes, mStream),
            CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
        waitForDiskIo();
    }
    auto const st = diskWriteBehindStatsForTesting(false);
    EXPECT_LE(st.peakPhysicalBytes, static_cast<size_t>(kPageBytes));
    EXPECT_LE(st.bufferAllocations, 1u);
    EXPECT_GE(st.bufferReuses, 5u);
}

// Verifies copyDiskToDisk EOF source failure poisons the process latch and rejects subsequent reads for both
// positive-quota and zero-quota destination instances.
TEST_F(KvCacheManagerV2CopyUtilsTest, DiskToDiskEofFailurePoisonsAndRejectsReads)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    waitForDiskIo();
    setDiskWriteBehindForTesting(static_cast<size_t>(kPageBytes));
    auto const resetWriteBehind = UnconditionalGuard(
        []() noexcept
        {
            setDiskWriteBehindForTesting(0);
            static_cast<void>(takePoison());
        });

    auto instPos = registerDiskWriteBehindInstance(static_cast<size_t>(kPageBytes));
    auto instZero = registerDiskWriteBehindInstance(0);
    auto hSrc = registerDiskWriteBehindOwnedFile(openTempFd(0), instZero);
    auto hDstPos = registerDiskWriteBehindOwnedFile(openTempFd(static_cast<size_t>(kPageBytes)), instPos);
    auto hDstZero = registerDiskWriteBehindOwnedFile(openTempFd(static_cast<size_t>(kPageBytes)), instZero);
    auto const cleanupHandles = UnconditionalGuard(
        [&]() noexcept
        {
            static_cast<void>(cuStreamSynchronize(mStream));
            for (auto* hp : {&hSrc, &hDstPos, &hDstZero})
            {
                if (*hp != nullptr)
                {
                    retireDiskWriteBehindFile(*hp);
                    waitForDiskFileIo(*hp);
                    discardDiskWriteBehindPages((*hp)->fd, 0, (*hp)->fileGeneration);
                    unregisterDiskWriteBehindFile((*hp)->fd, (*hp)->fileGeneration);
                    hp->reset();
                }
            }
            unregisterDiskWriteBehindInstance(std::move(instPos));
            unregisterDiskWriteBehindInstance(std::move(instZero));
            static_cast<void>(takePoison());
        });

    std::vector<std::byte> sentinel(static_cast<size_t>(kPageBytes), std::byte{0xAA});
    std::vector<std::byte> readDst = sentinel;

    for (auto const& hDst : {hDstPos, hDstZero})
    {
        static_cast<void>(takePoison());
        ASSERT_EQ(copyDiskToDisk({Task<DiskAddress, DiskAddress>{DiskAddress{hDst->fd, 0}, DiskAddress{hSrc->fd, 0}}},
                      kPageBytes, mStream),
            CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
        waitForDiskIo();

        auto const poison = takePoison();
        ASSERT_TRUE(poison.has_value());
        ASSERT_TRUE(isDiskPageKnownFailed(hDst->fd, 0));

        readDst = sentinel;
        EXPECT_NE(copyDiskToHost({Task<MemAddress, DiskAddress>{
                                     reinterpret_cast<MemAddress>(readDst.data()), DiskAddress{hDst->fd, 0}}},
                      kPageBytes, mStream),
            CUDA_SUCCESS);
        EXPECT_TRUE(consumeLastDiskPreflightRejected());
        EXPECT_EQ(readDst, sentinel);
    }
}

// Verifies waitForDiskFileIo drains a retired file independently without blocking on a sibling file's delayed flush.
TEST_F(KvCacheManagerV2CopyUtilsTest, WaitForDiskFileIoDoesNotBlockOnSiblingFile)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    waitForDiskIo();
    setDiskWriteBehindForTesting(static_cast<size_t>(kPageBytes * 2));
    auto const resetWriteBehind = FuncGuard([]() { setDiskWriteBehindForTesting(0); });

    std::vector<std::byte> dataA(static_cast<size_t>(kPageBytes));
    std::vector<std::byte> dataB(static_cast<size_t>(kPageBytes));
    fillPattern(dataA, 1, 501);
    fillPattern(dataB, 1, 502);

    auto inst = registerDiskWriteBehindInstance(static_cast<size_t>(kPageBytes * 2));
    auto hA = registerDiskWriteBehindOwnedFile(openTempFd(static_cast<size_t>(kPageBytes)), inst);
    auto hB = registerDiskWriteBehindOwnedFile(openTempFd(static_cast<size_t>(kPageBytes)), inst);
    auto const cleanup = FuncGuard(
        [&]()
        {
            delayDiskWriteBehindFlushesForTesting(0.0);
            static_cast<void>(cuStreamSynchronize(mStream));
            for (auto* hp : {&hA, &hB})
            {
                if (*hp != nullptr)
                {
                    retireDiskWriteBehindFile(*hp);
                    waitForDiskFileIo(*hp);
                    discardDiskWriteBehindPages((*hp)->fd, 0, (*hp)->fileGeneration);
                    unregisterDiskWriteBehindFile((*hp)->fd, (*hp)->fileGeneration);
                    hp->reset();
                }
            }
            unregisterDiskWriteBehindInstance(std::move(inst));
        });

    delayDiskWriteBehindFlushesForTesting(5.0);
    ASSERT_EQ(copyHostToDisk(
                  {Task<DiskAddress, MemAddress>{DiskAddress{hA->fd, 0}, reinterpret_cast<MemAddress>(dataA.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(copyHostToDisk(
                  {Task<DiskAddress, MemAddress>{DiskAddress{hB->fd, 0}, reinterpret_cast<MemAddress>(dataB.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    EXPECT_EQ(diskWriteBehindPagesForTesting(), 2u);

    auto const t0 = std::chrono::steady_clock::now();
    retireDiskWriteBehindFile(hA);
    waitForDiskFileIo(hA);
    discardDiskWriteBehindPages(hA->fd, 0, hA->fileGeneration);
    unregisterDiskWriteBehindFile(hA->fd, hA->fileGeneration);
    hA.reset();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(2));
    EXPECT_EQ(diskWriteBehindPagesForTesting(), 1u);

    delayDiskWriteBehindFlushesForTesting(0.0);
    waitForDiskIo();
    EXPECT_EQ(diskWriteBehindPagesForTesting(), 0u);

    std::vector<std::byte> readB(static_cast<size_t>(kPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(hB->fd, 0, readB.data(), kPageBytes));
    EXPECT_EQ(readB, dataB);
}

// Verifies a 2-page batch under a 1-page staging quota stages page 0 and writes page 1 directly to disk.
TEST_F(KvCacheManagerV2CopyUtilsTest, PrefixStagingTwoPagesUnderOnePageQuota)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    waitForDiskIo();
    setDiskWriteBehindForTesting(static_cast<size_t>(kPageBytes));
    auto const resetWriteBehind = FuncGuard([]() { setDiskWriteBehindForTesting(0); });

    std::vector<std::byte> payload(static_cast<size_t>(kPageBytes * 2));
    fillPattern(payload, 2, 601);

    auto inst = registerDiskWriteBehindInstance(static_cast<size_t>(kPageBytes));
    auto handle = registerDiskWriteBehindOwnedFile(openTempFd(static_cast<size_t>(kPageBytes * 2)), inst);
    auto const cleanup = FuncGuard(
        [&]()
        {
            delayDiskWriteBehindFlushesForTesting(0.0);
            static_cast<void>(cuStreamSynchronize(mStream));
            if (handle != nullptr)
            {
                retireDiskWriteBehindFile(handle);
                waitForDiskFileIo(handle);
                discardDiskWriteBehindPages(handle->fd, 0, handle->fileGeneration);
                unregisterDiskWriteBehindFile(handle->fd, handle->fileGeneration);
                handle.reset();
            }
            unregisterDiskWriteBehindInstance(std::move(inst));
        });

    delayDiskWriteBehindFlushesForTesting(5.0);
    ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                  DiskAddress{handle->fd, 0}, reinterpret_cast<MemAddress>(payload.data())},
                                 Task<DiskAddress, MemAddress>{DiskAddress{handle->fd, kPageBytes},
                                     reinterpret_cast<MemAddress>(payload.data() + kPageBytes)}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);

    // Page 0 is staged under the 5s delay; page 1 was written directly and is already on disk.
    EXPECT_EQ(diskWriteBehindPagesForTesting(), 1u);
    std::vector<std::byte> disk1(static_cast<size_t>(kPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(handle->fd, kPageBytes, disk1.data(), kPageBytes));
    EXPECT_TRUE(std::equal(disk1.begin(), disk1.end(), payload.begin() + kPageBytes));

    // Both pages read back accurately while page 0 is still staged.
    std::vector<std::byte> readBoth(static_cast<size_t>(kPageBytes * 2), std::byte{0});
    ASSERT_EQ(
        copyDiskToHost(
            {Task<MemAddress, DiskAddress>{reinterpret_cast<MemAddress>(readBoth.data()), DiskAddress{handle->fd, 0}},
                Task<MemAddress, DiskAddress>{
                    reinterpret_cast<MemAddress>(readBoth.data() + kPageBytes), DiskAddress{handle->fd, kPageBytes}}},
            kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    EXPECT_EQ(readBoth, payload);

    delayDiskWriteBehindFlushesForTesting(0.0);
    waitForDiskIo();
    EXPECT_EQ(diskWriteBehindPagesForTesting(), 0u);

    std::vector<std::byte> disk0(static_cast<size_t>(kPageBytes), std::byte{0});
    ASSERT_TRUE(diskReadAll(handle->fd, 0, disk0.data(), kPageBytes));
    EXPECT_TRUE(std::equal(disk0.begin(), disk0.end(), payload.begin()));
}

// Verifies cuStreamWaitValue64 + fallback cuStreamAddCallback failure settles both before and after submission starts.
TEST_F(KvCacheManagerV2CopyUtilsTest, LaunchDiskTransferFallbackCallbackFailureSettlesAndCleansUp)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());

    waitForDiskIo();
    setDiskWriteBehindForTesting(static_cast<size_t>(kPageBytes * 2));
    auto const resetWriteBehind = FuncGuard([]() { setDiskWriteBehindForTesting(0); });

    auto inst = registerDiskWriteBehindInstance(static_cast<size_t>(kPageBytes * 2));
    auto handle = registerDiskWriteBehindOwnedFile(openTempFd(static_cast<size_t>(kPageBytes)), inst);
    std::vector<std::byte> seed(static_cast<size_t>(kPageBytes));
    std::vector<std::byte> readBack(static_cast<size_t>(kPageBytes), std::byte{0});
    fillPattern(seed, 1, 701);

    auto const cleanup = FuncGuard(
        [&]()
        {
            delayDiskWriteBehindFlushesForTesting(0.0);
            static_cast<void>(cuStreamSynchronize(mStream));
            if (handle != nullptr)
            {
                retireDiskWriteBehindFile(handle);
                waitForDiskFileIo(handle);
                discardDiskWriteBehindPages(handle->fd, 0, handle->fileGeneration);
                unregisterDiskWriteBehindFile(handle->fd, handle->fileGeneration);
                handle.reset();
            }
            unregisterDiskWriteBehindInstance(std::move(inst));
        });

    ASSERT_EQ(copyHostToDisk({Task<DiskAddress, MemAddress>{
                                 DiskAddress{handle->fd, 0}, reinterpret_cast<MemAddress>(seed.data())}},
                  kPageBytes, mStream),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    waitForDiskIo();

    // Case 1: submit callback has not run yet; fallback wait callback fails -> transfer is cancelled cleanly.
    {
        auto src = std::make_unique<std::vector<std::byte>>(static_cast<size_t>(kPageBytes));
        fillPattern(*src, 1, 702);
        std::function<void()> deferredSubmit;
        auto const settleDeferred = FuncGuard(
            [&]()
            {
                if (deferredSubmit)
                {
                    auto cb = std::move(deferredSubmit);
                    cb();
                    waitForDiskIo();
                }
            });

        ASSERT_EQ(
            detail::copyHostToDiskWithWaitFallbackFailureForTesting(
                {Task<DiskAddress, MemAddress>{DiskAddress{handle->fd, 0}, reinterpret_cast<MemAddress>(src->data())}},
                kPageBytes, mStream, /*runSubmitImmediately=*/false, &deferredSubmit),
            CUDA_ERROR_NOT_SUPPORTED);
        ASSERT_TRUE(static_cast<bool>(deferredSubmit));

        // Destroy caller buffer before the queued submit callback fires: cancelled callback must not read src.
        src.reset();
        auto cb = std::move(deferredSubmit);
        cb();
        waitForDiskIo();

        auto const stats = diskWriteBehindStatsForTesting(false);
        EXPECT_EQ(stats.stagedPages, 0u);
        EXPECT_EQ(stats.logicalReservedBytes, 0u);

        // Preflight and subsequent read must remain unblocked and see the original seeded payload.
        std::fill(readBack.begin(), readBack.end(), std::byte{0});
        ASSERT_EQ(copyDiskToHost({Task<MemAddress, DiskAddress>{
                                     reinterpret_cast<MemAddress>(readBack.data()), DiskAddress{handle->fd, 0}}},
                      kPageBytes, mStream),
            CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
        EXPECT_EQ(readBack, seed);
    }

    // Case 2: submit callback already ran before wait/fallback failed -> launch waits for transfer to settle
    // before returning so destroying caller buffer immediately afterwards cannot UAF.
    {
        auto src = std::make_unique<std::vector<std::byte>>(static_cast<size_t>(kPageBytes));
        fillPattern(*src, 1, 703);
        std::vector<std::byte> expected = *src;
        ASSERT_EQ(
            detail::copyHostToDiskWithWaitFallbackFailureForTesting(
                {Task<DiskAddress, MemAddress>{DiskAddress{handle->fd, 0}, reinterpret_cast<MemAddress>(src->data())}},
                kPageBytes, mStream, /*runSubmitImmediately=*/true),
            CUDA_ERROR_NOT_SUPPORTED);

        // Caller frees source buffer immediately on error return; transfer->wait() already settled staging copy.
        src.reset();
        waitForDiskIo();

        auto const stats = diskWriteBehindStatsForTesting(false);
        EXPECT_EQ(stats.stagedPages, 0u);
        EXPECT_EQ(stats.logicalReservedBytes, 0u);

        std::fill(readBack.begin(), readBack.end(), std::byte{0});
        ASSERT_EQ(copyDiskToHost({Task<MemAddress, DiskAddress>{
                                     reinterpret_cast<MemAddress>(readBack.data()), DiskAddress{handle->fd, 0}}},
                      kPageBytes, mStream),
            CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
        EXPECT_EQ(readBack, expected);
    }
}

} // namespace
