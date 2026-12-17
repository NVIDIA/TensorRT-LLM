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

// Disk write-behind staging tests for KVCacheManagerV2's copy path.

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/copyUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/funcGuard.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

// Page A is staged and its flush held back, so it fills the staging; page B is then written to the same offset
// straight to the file. B must be what a read returns, and A's flush, once released, must not land over it.
TEST_F(KvCacheManagerV2CopyUtilsTest, DirectWriteRetiresAnOlderStagedCopy)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());
    std::vector<std::byte> a(kPageBytes);
    std::vector<std::byte> b(kPageBytes);
    fillPattern(a, 1, 7);
    fillPattern(b, 1, 8);
    std::vector<std::byte> back(kPageBytes, std::byte{0});
    TempFile file(kPageBytes);
    waitForDiskIo();
    size_t const stagedBefore = diskWriteBehindPagesForTesting();
    // One guard, run on every exit before the file closes: release the held flush, let the stream's callbacks submit
    // what they still hold, wait for the disk pool, and drop any page of this file still staged.
    auto const cleanup = FuncGuard(
        [this, &file]()
        {
            delayDiskWriteBehindFlushesForTesting(0);
            EXPECT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
            waitForDiskIo();
            discardDiskWriteBehind(file.fd(), 0);
            setDiskWriteBehindForTesting(0);
        });
    setDiskWriteBehindForTesting(kPageBytes); // room for one page: A takes all of it
    delayDiskWriteBehindFlushesForTesting(3600);
    auto const writePage = [&](std::vector<std::byte> const& src)
    {
        std::vector<Task<DiskAddress, MemAddress>> writes{
            {DiskAddress{file.fd(), 0}, reinterpret_cast<MemAddress>(src.data())}};
        return copyHostToDisk(std::move(writes), kPageBytes, mStream);
    };
    ASSERT_EQ(writePage(a), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    ASSERT_EQ(diskWriteBehindPagesForTesting(), stagedBefore + 1) << "A was not staged";
    // Prove the read of A is served from staging while the backing file still holds zeros.
    std::vector<Task<MemAddress, DiskAddress>> readA{
        {reinterpret_cast<MemAddress>(back.data()), DiskAddress{file.fd(), 0}}};
    ASSERT_EQ(copyDiskToHost(std::move(readA), kPageBytes, mStream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    EXPECT_EQ(std::memcmp(back.data(), a.data(), back.size()), 0) << "staged read of A failed";
    std::vector<std::byte> fileBytes(kPageBytes, std::byte{0xFF});
    ASSERT_EQ(::pread(file.fd(), fileBytes.data(), kPageBytes, 0), kPageBytes);
    std::vector<std::byte> zeros(kPageBytes, std::byte{0});
    EXPECT_EQ(std::memcmp(fileBytes.data(), zeros.data(), zeros.size()), 0) << "file was already written";
    ASSERT_EQ(writePage(b), CUDA_SUCCESS); // no staging left: B goes to the file
    std::vector<Task<MemAddress, DiskAddress>> reads{
        {reinterpret_cast<MemAddress>(back.data()), DiskAddress{file.fd(), 0}}};
    ASSERT_EQ(copyDiskToHost(std::move(reads), kPageBytes, mStream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    EXPECT_EQ(std::memcmp(back.data(), b.data(), back.size()), 0) << "the read returned the older staged page";
    EXPECT_EQ(diskWriteBehindPagesForTesting(), stagedBefore);
    delayDiskWriteBehindFlushesForTesting(0);
    waitForDiskIo();
    ASSERT_EQ(::pread(file.fd(), back.data(), kPageBytes, 0), kPageBytes);
    EXPECT_EQ(std::memcmp(back.data(), b.data(), back.size()), 0) << "the older page's flush landed over the newer one";
}

// A transient flush failure retries after a short backoff and releases staging once a retry succeeds.
TEST_F(KvCacheManagerV2CopyUtilsTest, TransientFlushFailureRetriesAndReleasesStaging)
{
    configureAsyncDiskIo(4);
    ASSERT_TRUE(asyncDiskIoEnabled());
    std::vector<std::byte> page(kPageBytes);
    fillPattern(page, 1, 11);
    std::vector<std::byte> back(kPageBytes, std::byte{0});
    TempFile file(kPageBytes);
    waitForDiskIo();
    size_t const stagedBefore = diskWriteBehindPagesForTesting();
    auto const cleanup = FuncGuard(
        [this, &file]()
        {
            injectDiskWriteFailuresForTesting(0);
            EXPECT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
            waitForDiskIo();
            discardDiskWriteBehind(file.fd(), 0);
            setDiskWriteBehindForTesting(0);
        });
    setDiskWriteBehindForTesting(kPageBytes);
    // Fail the initial flush attempt; the first retry should succeed and release staging.
    injectDiskWriteFailuresForTesting(1);
    std::vector<Task<DiskAddress, MemAddress>> writes{
        {DiskAddress{file.fd(), 0}, reinterpret_cast<MemAddress>(page.data())}};
    ASSERT_EQ(copyHostToDisk(std::move(writes), kPageBytes, mStream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(mStream), CUDA_SUCCESS);
    waitForDiskIo();
    EXPECT_EQ(diskWriteBehindPagesForTesting(), stagedBefore) << "retry did not release staging";
    ASSERT_EQ(::pread(file.fd(), back.data(), kPageBytes, 0), kPageBytes);
    EXPECT_EQ(std::memcmp(back.data(), page.data(), back.size()), 0) << "retried flush did not write the file";
}

} // namespace
