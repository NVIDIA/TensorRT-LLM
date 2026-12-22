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

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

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
    EXPECT_EXIT(check("0", 0), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check("3", 3), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check("3x", 0), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check(" -1", 0), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check("99999999999999999999999", 0), ::testing::ExitedWithCode(0), "");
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

    TempFile file(static_cast<size_t>(kPageBytes * 5));
    std::vector<std::byte> seed(static_cast<size_t>(kPageBytes));
    fillPattern(seed, 1, 101);
    ASSERT_TRUE(diskWriteAll(file.fd(), 0, seed.data(), kPageBytes));

    std::vector<std::byte> writeBuf(static_cast<size_t>(kPageBytes * 4));
    fillPattern(writeBuf, 4, 202);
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

    std::vector<std::byte> readBack(static_cast<size_t>(kPageBytes), std::byte{0});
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

} // namespace
