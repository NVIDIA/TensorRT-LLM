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

#include "kvCacheManagerV2TestUtils.h"
#include "kv_cache_manager_v2/config.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/introspection.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/stagingBuffer.h"
#include "kv_cache_manager_v2/storage/remoteIoPool.h"
#include "kv_cache_manager_v2/storage/remoteMem.h"
#include "kv_cache_manager_v2/storage/remoteTransfer.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"
#include "kv_cache_manager_v2/utils/poison.h"

#include "tensorrt_llm/common/logger.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
thread_local int gFailNextHostAllocs = 0;
thread_local bool gFailAllHostAllocs = false;
thread_local size_t gInjectedAllocFailures = 0;
} // namespace

void* operator new(std::size_t size)
{
    if (gFailAllHostAllocs)
    {
        ++gInjectedAllocFailures;
        throw std::bad_alloc();
    }
    if (gFailNextHostAllocs > 0)
    {
        --gFailNextHostAllocs;
        ++gInjectedAllocFailures;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(size == 0 ? 1 : size))
    {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
    if (gFailAllHostAllocs)
    {
        ++gInjectedAllocFailures;
        return nullptr;
    }
    if (gFailNextHostAllocs > 0)
    {
        --gFailNextHostAllocs;
        ++gInjectedAllocFailures;
        return nullptr;
    }
    return std::malloc(size == 0 ? 1 : size);
}

void operator delete(void* ptr) noexcept
{
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept
{
    std::free(ptr);
}

void operator delete(void* ptr, std::nothrow_t const&) noexcept
{
    std::free(ptr);
}

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

struct TempDir
{
    std::filesystem::path path;

    TempDir()
    {
        static std::atomic<uint64_t> sSeq{0};
        path = std::filesystem::temp_directory_path()
            / ("kvcm2_remote_io_pool_test_" + std::to_string(::getpid()) + "_"
                + std::to_string(sSeq.fetch_add(1, std::memory_order_relaxed)));
        std::filesystem::create_directories(path);
        ::chmod(path.c_str(), 0700);
    }

    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct CudaStreamGuard
{
    CUstream stream{nullptr};

    CudaStreamGuard()
    {
        EXPECT_EQ(cudaFree(nullptr), cudaSuccess);
        EXPECT_EQ(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    }

    ~CudaStreamGuard()
    {
        if (stream != nullptr)
        {
            cuStreamSynchronize(stream);
            cuStreamDestroy(stream);
        }
    }
};

class ImmediateAttempt final : public RemoteTransferAttempt
{
public:
    explicit ImmediateAttempt(std::string fault = {})
        : mFault(std::move(fault))
    {
    }

    std::optional<RemoteTransferOutcome> poll() override
    {
        return RemoteTransferOutcome{mFault};
    }

    bool quiesced() override
    {
        return true;
    }

    std::optional<RemoteTransferOutcome> wait(int64_t /*timeoutMs*/) override
    {
        return RemoteTransferOutcome{mFault};
    }

private:
    std::string mFault;
};

class ControlledAttempt final : public RemoteTransferAttempt
{
public:
    explicit ControlledAttempt(std::shared_ptr<std::atomic<bool>> doneFlag,
        std::shared_ptr<std::atomic<bool>> destroyedFlag = nullptr, std::string fault = {})
        : mDone(std::move(doneFlag))
        , mDestroyed(std::move(destroyedFlag))
        , mFault(std::move(fault))
    {
    }

    ~ControlledAttempt() override
    {
        if (mDestroyed)
        {
            mDestroyed->store(true, std::memory_order_release);
        }
    }

    std::optional<RemoteTransferOutcome> poll() override
    {
        if (mDone->load(std::memory_order_acquire))
        {
            return RemoteTransferOutcome{mFault};
        }
        return std::nullopt;
    }

    bool quiesced() override
    {
        return mDone->load(std::memory_order_acquire);
    }

    std::optional<RemoteTransferOutcome> wait(int64_t timeoutMs) override
    {
        auto const deadline = remoteDeadlineAfter(timeoutMs);
        while (!mDone->load(std::memory_order_acquire))
        {
            if (std::chrono::steady_clock::now() >= deadline)
            {
                return std::nullopt;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return RemoteTransferOutcome{mFault};
    }

private:
    std::shared_ptr<std::atomic<bool>> mDone;
    std::shared_ptr<std::atomic<bool>> mDestroyed;
    std::string mFault;
};

class FakeRemoteTransferBackend final : public RemoteTransferBackend
{
public:
    using SubmitFn = std::function<std::unique_ptr<RemoteTransferAttempt>(
        bool write, std::vector<RemoteIo> const& ios, size_t bytes)>;
    using PrepareHelperFn = std::function<void(tensorrt_llm::common::Logger::ThreadInitConfig const&)>;

    explicit FakeRemoteTransferBackend(SubmitFn fn, std::shared_ptr<std::atomic<bool>> destroyedFlag = nullptr,
        PrepareHelperFn prepareHelperFn = nullptr)
        : mSubmitFn(std::move(fn))
        , mDestroyed(std::move(destroyedFlag))
        , mPrepareHelperFn(std::move(prepareHelperFn))
    {
    }

    ~FakeRemoteTransferBackend() override
    {
        if (mDestroyed)
        {
            mDestroyed->store(true, std::memory_order_release);
        }
    }

    char const* kind() const noexcept override
    {
        return "nixl";
    }

    char const* payloadSuffix() const noexcept override
    {
        return "desc";
    }

    bool acceptPayload(RemoteDonor const& /*donor*/) const override
    {
        return true;
    }

    uint64_t attachChunk(RemoteDonor& donor, size_t chunk) override
    {
        return chunk < donor.chunks.size() ? donor.chunks[chunk].first : 0U;
    }

    bool streamOrdered() const noexcept override
    {
        return false;
    }

    std::unique_ptr<RemoteTransferAttempt> submit(bool write, std::vector<RemoteDonor> const& /*donors*/,
        std::vector<RemoteIo> const& ios, size_t bytes, CUstream /*stream*/) override
    {
        return mSubmitFn(write, ios, bytes);
    }

    void prepareHelperThread(tensorrt_llm::common::Logger::ThreadInitConfig const& loggerConfig) override
    {
        if (mPrepareHelperFn)
        {
            mPrepareHelperFn(loggerConfig);
        }
    }

private:
    SubmitFn mSubmitFn;
    std::shared_ptr<std::atomic<bool>> mDestroyed;
    PrepareHelperFn mPrepareHelperFn;
};

void publishFakeDonor(TempDir const& dir, std::string const& name, uint64_t chunkBytes, uint64_t numChunks)
{
    uint64_t const totalBytes = chunkBytes * numChunks;
    {
        std::ofstream meta(dir.path / ("donor." + name + ".meta"));
        meta << "version 1\n"
             << "name " << name << "\n"
             << "transport nixl\n"
             << "host localhost\n"
             << "chunk_bytes " << chunkBytes << "\n"
             << "segment 0 " << totalBytes << "\n";
    }
    {
        std::ofstream desc(dir.path / ("donor." + name + ".desc"));
        desc << "fake-desc\n";
    }
    {
        std::ofstream ready(dir.path / ("donor." + name + ".ready"));
    }
}

class SpyColdPageCodec final : public IKvCacheColdPageCodec
{
public:
    bool configure(PoolGroupDesc const* groups, PoolGroupIndex count) noexcept override
    {
        for (int i = 0; i < count.value(); ++i)
        {
            for (auto const& variant : groups[i].slotDesc.variants)
            {
                mLayouts.emplace(variant.lifeCycleId.value(), groups[i]);
            }
        }
        return true;
    }

    size_t queryColdPageBytes(LayerGroupId id) const noexcept override
    {
        auto const it = mLayouts.find(id.value());
        if (it == mLayouts.end())
        {
            return 0;
        }
        size_t bytes = 0;
        for (auto const& pool : it->second.pools)
        {
            bytes += pool.slotBytes;
        }
        return bytes;
    }

    PageIndexLocation queryPageIndexLocation(LayerGroupId) const noexcept override
    {
        return PageIndexLocation::kHost;
    }

    bool encode(
        LayerGroupId id, void* cold, PageIndexPair const* indices, size_t count, cudaStream_t stream) noexcept override
    {
        encodeCalls.fetch_add(1, std::memory_order_relaxed);
        return copy(id, cold, indices, count, stream, true);
    }

    bool decode(LayerGroupId id, void const* cold, PageIndexPair const* indices, size_t count,
        cudaStream_t stream) noexcept override
    {
        decodeCalls.fetch_add(1, std::memory_order_relaxed);
        return copy(id, const_cast<void*>(cold), indices, count, stream, false);
    }

    std::atomic<int> encodeCalls{0};
    std::atomic<int> decodeCalls{0};

private:
    bool copy(LayerGroupId id, void* cold, PageIndexPair const* indices, size_t count, cudaStream_t stream,
        bool encode) noexcept
    {
        auto const it = mLayouts.find(id.value());
        if (it == mLayouts.end())
        {
            return false;
        }
        size_t const coldBytes = queryColdPageBytes(id);
        for (size_t i = 0; i < count; ++i)
        {
            auto const hotIndex = encode ? indices[i].src : indices[i].dst;
            auto const coldIndex = encode ? indices[i].dst : indices[i].src;
            size_t offset = 0;
            for (auto const& pool : it->second.pools)
            {
                auto* hotPtr = reinterpret_cast<char*>(pool.baseAddress) + hotIndex * pool.slotBytes;
                auto* coldPtr = static_cast<char*>(cold) + coldIndex * coldBytes + offset;
                if (cudaMemcpyAsync(
                        encode ? coldPtr : hotPtr, encode ? hotPtr : coldPtr, pool.slotBytes, cudaMemcpyDefault, stream)
                    != cudaSuccess)
                {
                    return false;
                }
                offset += pool.slotBytes;
            }
        }
        return true;
    }

    std::unordered_map<int, PoolGroupDesc> mLayouts;
};

SharedPtr<RemoteMemClient> makeFakeClient(TempDir const& dir, FakeRemoteTransferBackend::SubmitFn submitFn)
{
    RemoteMemOptions opts;
    opts.directory = dir.path.string();
    RemoteTransferConfig tcfg;
    tcfg.transport = RemoteTransport::kNixl;
    auto ownedDir = openRendezvousDirectory(opts.directory);
    return makeShared<RemoteMemClient>("fake-client", opts, std::move(ownedDir), tcfg,
        std::make_unique<FakeRemoteTransferBackend>(std::move(submitFn)));
}

void reapAll(RemoteIoPool& pool)
{
    auto handles = pool.takeReapableStaging();
    for (auto& h : handles)
    {
        if (h && h->staging)
        {
            if (h->hasFinishEvent)
            {
                h->staging->setCompletionEvent(std::move(h->finishEvent));
            }
            h->staging.reset();
        }
    }
}

TEST(KvCacheManagerV2RemoteIoPoolTest, StreamOrderedAsyncRoundTripAndHugeTimeout)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;
    std::vector<uint8_t> remoteStore(kPageBytes, 0);

    auto client = makeFakeClient(dir,
        [&](bool write, std::vector<RemoteIo> const& ios, size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
        {
            EXPECT_EQ(ios.size(), 1U);
            EXPECT_EQ(bytes, kPageBytes);
            auto* localPtr = reinterpret_cast<uint8_t*>(ios[0].local);
            if (write)
            {
                std::memcpy(remoteStore.data(), localPtr, bytes);
            }
            else
            {
                std::memcpy(localPtr, remoteStore.data(), bytes);
            }
            return std::make_unique<ImmediateAttempt>();
        });

    StagingBufferManager stagingMgr(1U << 20U, StagingBufferMemory::kPinnedHost);
    RemoteIoPool pool(2);

    std::vector<uint8_t> hostSrc(kPageBytes);
    for (size_t i = 0; i < kPageBytes; ++i)
    {
        hostSrc[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
    }
    std::vector<uint8_t> hostDst(kPageBytes, 0);

    CUdeviceptr devBuf = 0;
    ASSERT_EQ(cuMemAlloc(&devBuf, kPageBytes), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoDAsync(devBuf, hostSrc.data(), kPageBytes, guard.stream), CUDA_SUCCESS);

    // Write path: GPU -> staging -> async remote write (with huge timeout that would wrap without clamping).
    {
        auto handle = std::make_shared<AsyncRemoteStagingHandle>();
        handle->staging = stagingMgr.tryAcquire(kPageBytes, kPageBytes, kPageBytes, 16, guard.stream);
        ASSERT_NE(handle->staging, nullptr);
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        ASSERT_EQ(
            cuMemcpyDtoHAsync(reinterpret_cast<void*>(handle->staging->address()), devBuf, kPageBytes, guard.stream),
            CUDA_SUCCESS);
        std::vector<RemoteIo> ios{RemoteIo{handle->staging->address(), 0U, 0U}};
        constexpr int64_t kHugeTimeoutMs = 10'000'000'000'000LL;
        ASSERT_EQ(
            pool.launch(*client, /*write=*/true, std::move(ios), kPageBytes, kHugeTimeoutMs, guard.stream, handle),
            CUDA_SUCCESS);
        setupGuard.markNoPostTransferGpuUse();
    }

    // Overwrite device buffer with zeros before reading back.
    ASSERT_EQ(cuMemsetD8Async(devBuf, 0, kPageBytes, guard.stream), CUDA_SUCCESS);

    // Read path: async remote read -> staging -> GPU -> hostDst, strictly stream-ordered.
    {
        auto handle = std::make_shared<AsyncRemoteStagingHandle>();
        handle->staging = stagingMgr.tryAcquire(kPageBytes, kPageBytes, kPageBytes, 16, guard.stream);
        ASSERT_NE(handle->staging, nullptr);
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        std::vector<RemoteIo> ios{RemoteIo{handle->staging->address(), 0U, 0U}};
        ASSERT_EQ(pool.launch(*client, /*write=*/false, std::move(ios), kPageBytes, 30'000, guard.stream, handle),
            CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoDAsync(
                      devBuf, reinterpret_cast<void const*>(handle->staging->address()), kPageBytes, guard.stream),
            CUDA_SUCCESS);
        setupGuard.recordCompletionEvent();
    }

    ASSERT_EQ(cuMemcpyDtoHAsync(hostDst.data(), devBuf, kPageBytes, guard.stream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);

    pool.waitIdle();
    reapAll(pool);
    EXPECT_FALSE(client->failed());
    EXPECT_EQ(remoteStore, hostSrc);
    EXPECT_EQ(hostDst, hostSrc);

    // Verify all staging leases were returned cleanly.
    auto fullLease = stagingMgr.tryAcquire(1U << 20U, 1U << 20U, 1U << 20U, 16, std::nullopt);
    ASSERT_NE(fullLease, nullptr);
    fullLease.reset();
    cuMemFree(devBuf);
}

TEST(KvCacheManagerV2RemoteIoPoolTest, MultiWorkerParallelExecution)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr int kWorkers = 4;
    constexpr size_t kPageBytes = 4096;

    // Each worker enters submit() serialized by RemoteMemClient::mMutex, returns a ControlledAttempt, and then
    // polls concurrently outside mMutex. Verify all 4 workers are polling simultaneously before releasing them.
    std::atomic<int> inFlight{0};
    std::atomic<int> peakInFlight{0};
    auto releaseFlag = std::make_shared<std::atomic<bool>>(false);

    class CountingAttempt final : public RemoteTransferAttempt
    {
    public:
        CountingAttempt(std::atomic<int>& inFlight, std::atomic<int>& peak, std::shared_ptr<std::atomic<bool>> release)
            : mInFlight(inFlight)
            , mPeak(peak)
            , mRelease(std::move(release))
        {
            int cur = mInFlight.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev = mPeak.load(std::memory_order_relaxed);
            while (cur > prev && !mPeak.compare_exchange_weak(prev, cur, std::memory_order_relaxed))
            {
            }
        }

        ~CountingAttempt() override
        {
            mInFlight.fetch_sub(1, std::memory_order_acq_rel);
        }

        std::optional<RemoteTransferOutcome> poll() override
        {
            if (mRelease->load(std::memory_order_acquire))
            {
                return RemoteTransferOutcome{};
            }
            return std::nullopt;
        }

        bool quiesced() override
        {
            return mRelease->load(std::memory_order_acquire);
        }

        std::optional<RemoteTransferOutcome> wait(int64_t /*timeoutMs*/) override
        {
            return RemoteTransferOutcome{};
        }

    private:
        std::atomic<int>& mInFlight;
        std::atomic<int>& mPeak;
        std::shared_ptr<std::atomic<bool>> mRelease;
    };

    auto client = makeFakeClient(dir,
        [&](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        { return std::make_unique<CountingAttempt>(inFlight, peakInFlight, releaseFlag); });

    RemoteIoPool pool(kWorkers);
    std::vector<RemoteIoTicket> tickets;
    for (int i = 0; i < kWorkers; ++i)
    {
        RemoteIoTicket ticket;
        std::vector<RemoteIo> ios{RemoteIo{0U, 0U, static_cast<uint64_t>(i)}};
        ASSERT_EQ(pool.enqueueOnStream(
                      *client, /*write=*/true, std::move(ios), kPageBytes, 10'000, guard.stream, nullptr, ticket),
            CUDA_SUCCESS);
        tickets.push_back(std::move(ticket));
    }
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);

    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (peakInFlight.load(std::memory_order_acquire) < kWorkers && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(peakInFlight.load(std::memory_order_acquire), kWorkers);

    releaseFlag->store(true, std::memory_order_release);
    for (auto const& t : tickets)
    {
        EXPECT_TRUE(pool.waitForResult(t).succeeded);
    }
    pool.waitIdle();
    EXPECT_FALSE(client->failed());
}

TEST(KvCacheManagerV2RemoteIoPoolTest, PriorityOrderPromoteAndBackgroundDelayCancel)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;

    std::mutex mu;
    std::vector<uint64_t> order;
    auto gateRelease = std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool> gateEntered{false};

    auto client = makeFakeClient(dir,
        [&](bool /*write*/, std::vector<RemoteIo> const& ios,
            size_t /*bytes*/) -> std::unique_ptr<RemoteTransferAttempt>
        {
            uint64_t const tag = ios[0].remoteAddr;
            if (tag == 0U)
            {
                gateEntered.store(true, std::memory_order_release);
                return std::make_unique<ControlledAttempt>(gateRelease);
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                order.push_back(tag);
            }
            return std::make_unique<ImmediateAttempt>();
        });

    RemoteIoPool pool(1);

    // 1. Occupy the single worker with tag 0 (gate).
    RemoteIoTicket gateTicket;
    ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/true, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 10'000, guard.stream,
                  nullptr, gateTicket),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    while (!gateEntered.load(std::memory_order_acquire))
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // 2. While worker is busy, enqueue: background(10), background(11, promoted), required write(20), read(30).
    BackgroundRemoteWrites bg1;
    BackgroundRemoteWrites bg2;
    RemoteIoTicket tBg1;
    RemoteIoTicket tBg2;
    RemoteIoTicket tWr;
    RemoteIoTicket tRd;
    {
        BackgroundRemoteWriteScope scope(bg1);
        ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/true, {RemoteIo{0U, 0U, 10U}}, kPageBytes, 10'000,
                      guard.stream, nullptr, tBg1),
            CUDA_SUCCESS);
    }
    {
        BackgroundRemoteWriteScope scope(bg2);
        ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/true, {RemoteIo{0U, 0U, 11U}}, kPageBytes, 10'000,
                      guard.stream, nullptr, tBg2),
            CUDA_SUCCESS);
    }
    ASSERT_EQ(pool.enqueueOnStream(
                  *client, /*write=*/true, {RemoteIo{0U, 0U, 20U}}, kPageBytes, 10'000, guard.stream, nullptr, tWr),
        CUDA_SUCCESS);
    ASSERT_EQ(pool.enqueueOnStream(
                  *client, /*write=*/false, {RemoteIo{0U, 0U, 30U}}, kPageBytes, 10'000, guard.stream, nullptr, tRd),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);

    // Promote bg2 (tag 11) into required writes; it should now run ahead of bg1 (tag 10).
    pool.promote(bg2);

    // Release gate and wait for all queued work.
    gateRelease->store(true, std::memory_order_release);
    pool.waitIdle();

    // Expected order: Read(30) first, then Required Writes (20, 11), then Background(10) last.
    ASSERT_EQ(order.size(), 4U);
    EXPECT_EQ(order[0], 30U);
    EXPECT_EQ(order[3], 10U);
    EXPECT_TRUE((order[1] == 20U && order[2] == 11U) || (order[1] == 11U && order[2] == 20U));

    // 3. Verify a delayed background write does not pin the single worker (reads bypass it immediately), and that
    //    promoteAllBackground() and clearing the delay both wake queued background writes promptly.
    pool.setBackgroundWriteDelayForTesting(std::chrono::seconds(10));
    BackgroundRemoteWrites bgDelayed;
    RemoteIoTicket tDelayed;
    {
        BackgroundRemoteWriteScope scope(bgDelayed);
        ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/true, {RemoteIo{0U, 0U, 40U}}, kPageBytes, 10'000,
                      guard.stream, nullptr, tDelayed),
            CUDA_SUCCESS);
    }
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // A required read must complete immediately even though a delayed background write is queued on this 1-worker pool.
    auto const tReadStart = std::chrono::steady_clock::now();
    RemoteIoTicket tFastRead;
    ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/false, {RemoteIo{0U, 0U, 41U}}, kPageBytes, 10'000, guard.stream,
                  nullptr, tFastRead),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    EXPECT_TRUE(pool.waitForResult(tFastRead).succeeded);
    EXPECT_LT(std::chrono::steady_clock::now() - tReadStart, std::chrono::seconds(2));

    auto const t0 = std::chrono::steady_clock::now();
    pool.promoteAllBackground();
    EXPECT_TRUE(pool.waitForResult(tDelayed).succeeded);
    auto const elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_LT(elapsed, std::chrono::seconds(2));

    BackgroundRemoteWrites bgClearDelay;
    RemoteIoTicket tClearDelay;
    {
        BackgroundRemoteWriteScope scope(bgClearDelay);
        ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/true, {RemoteIo{0U, 0U, 42U}}, kPageBytes, 10'000,
                      guard.stream, nullptr, tClearDelay),
            CUDA_SUCCESS);
    }
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    auto const tClearStart = std::chrono::steady_clock::now();
    pool.setBackgroundWriteDelayForTesting(std::chrono::nanoseconds(0));
    EXPECT_TRUE(pool.waitForResult(tClearDelay).succeeded);
    EXPECT_LT(std::chrono::steady_clock::now() - tClearStart, std::chrono::seconds(2));
    EXPECT_TRUE(pool.tryDrainAndStop(std::chrono::seconds(2)));
}

TEST(KvCacheManagerV2RemoteIoPoolTest, FailurePublishesTicketAndDoesNotDeadlockStream)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;

    auto done = std::make_shared<std::atomic<bool>>(false);
    auto client = makeFakeClient(dir,
        [done](bool, std::vector<RemoteIo> const&, size_t)
        { return std::make_unique<ControlledAttempt>(done, nullptr, "simulated NIXL transport failure"); });

    StagingBufferManager stagingMgr(1U << 20U, StagingBufferMemory::kPinnedHost);
    RemoteIoPool pool(2);
    RemoteIoTicket ticket;
    auto handle = std::make_shared<AsyncRemoteStagingHandle>();
    {
        handle->staging = stagingMgr.tryAcquire(kPageBytes, kPageBytes, kPageBytes, 16, guard.stream);
        ASSERT_NE(handle->staging, nullptr);
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        ASSERT_EQ(pool.launch(*client, /*write=*/true, {RemoteIo{handle->staging->address(), 0U, 0U}}, kPageBytes,
                      5'000, guard.stream, handle, &ticket),
            CUDA_SUCCESS);
        setupGuard.markNoPostTransferGpuUse();
    }

    // Let the worker release the last owner after the setup guard exits.
    done->store(true, std::memory_order_release);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    pool.waitIdle();

    auto const result = pool.waitForResult(ticket);
    EXPECT_EQ(result.cudaStatus, CUDA_SUCCESS);
    EXPECT_FALSE(result.succeeded);
    EXPECT_TRUE(client->failed());
    client->logPendingFailure();
    EXPECT_THROW(client->checkUsable(), RemoteMemError);
    EXPECT_TRUE(pool.takeUnquiescedTransfers().empty());

    auto reapable = pool.takeReapableStaging();
    ASSERT_EQ(reapable.size(), 1U);
    ASSERT_EQ(reapable.front(), handle);
    EXPECT_EQ(handle->activeOwners.load(std::memory_order_acquire), 0U);
    ASSERT_NE(handle->staging, nullptr);
    handle->staging.reset();
    auto const bytes = stagingMgr.totalSize();
    EXPECT_NE(stagingMgr.tryAcquire(bytes, bytes, bytes, 16, std::nullopt), nullptr);
}

TEST(KvCacheManagerV2RemoteIoPoolTest, BackgroundTicketsPreserveCudaFailureAcrossSuccessfulWrite)
{
    TempDir dir;
    CudaStreamGuard guard;
    std::atomic<int> submits{0};
    auto client = makeFakeClient(dir,
        [&](bool, std::vector<RemoteIo> const&, size_t)
        {
            ++submits;
            return std::make_unique<ImmediateAttempt>();
        });
    RemoteIoPool pool(1);
    BackgroundRemoteWrites writes;
    RemoteIoTicket failed;
    RemoteIoTicket successful;
    {
        BackgroundRemoteWriteScope scope(writes);
        RemoteIoPool::injectCallbackErrorForTesting();
        ASSERT_EQ(
            pool.enqueueOnStream(*client, true, {RemoteIo{0U, 0U, 0U}}, 4096, 5000, guard.stream, nullptr, failed),
            CUDA_SUCCESS);
        ASSERT_EQ(pool.enqueueOnStream(
                      *client, true, {RemoteIo{0U, 0U, 4096U}}, 4096, 5000, guard.stream, nullptr, successful),
            CUDA_SUCCESS);
    }
    ASSERT_TRUE(pool.tryDrainAndStop(std::chrono::seconds(2)));
    ASSERT_EQ(writes.tickets.size(), 2U);
    auto const result = pool.waitForAll(writes.tickets);
    EXPECT_EQ(result.cudaStatus, CUDA_ERROR_ILLEGAL_ADDRESS);
    EXPECT_FALSE(result.succeeded);
    EXPECT_FALSE(pool.allSucceeded(writes));
    EXPECT_EQ(pool.waitForResult(failed).cudaStatus, CUDA_ERROR_ILLEGAL_ADDRESS);
    EXPECT_TRUE(pool.waitForResult(successful).succeeded);
    EXPECT_EQ(submits.load(), 1);
    EXPECT_FALSE(client->failed());
    EXPECT_EQ(pool.backgroundWriteBytes(), 0U);
}

TEST(KvCacheManagerV2RemoteIoPoolTest, UnquiescedTimeoutQuarantinesStagingWithoutDeadlockingStream)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;

    auto lateDone = std::make_shared<std::atomic<bool>>(false);
    auto client = makeFakeClient(dir,
        [&](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        { return std::make_unique<ControlledAttempt>(lateDone); });

    StagingBufferManager stagingMgr(1U << 20U, StagingBufferMemory::kPinnedHost);
    RemoteIoPool pool(1);
    RemoteIoTicket ticket;

    std::shared_ptr<AsyncRemoteStagingHandle> observedHandle;
    {
        auto handle = std::make_shared<AsyncRemoteStagingHandle>();
        observedHandle = handle;
        handle->staging = stagingMgr.tryAcquire(kPageBytes, kPageBytes, kPageBytes, 16, guard.stream);
        ASSERT_NE(handle->staging, nullptr);
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        ASSERT_EQ(pool.launch(*client, /*write=*/true, {RemoteIo{handle->staging->address(), 0U, 0U}}, kPageBytes,
                      /*timeoutMs=*/25, guard.stream, handle, &ticket),
            CUDA_SUCCESS);
        setupGuard.markNoPostTransferGpuUse();
    }

    // Stream MUST unblock after the 25 ms timeout even though the transfer has not quiesced.
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    pool.waitIdle();

    EXPECT_FALSE(pool.waitForResult(ticket).succeeded);
    EXPECT_TRUE(client->failed());
    EXPECT_TRUE(observedHandle->quarantined.load(std::memory_order_acquire));
    EXPECT_TRUE(pool.takeReapableStaging().empty());

    auto unquiesced = pool.takeUnquiescedTransfers();
    ASSERT_EQ(unquiesced.size(), 1U);
    auto& entry = unquiesced.front();
    ASSERT_NE(entry.attempt, nullptr);
    EXPECT_FALSE(entry.attempt->quiesced());
    EXPECT_EQ(entry.asyncStaging.get(), observedHandle.get());
    EXPECT_EQ(entry.client, client.get());

    // Staging lease must still be held while unquiesced (full buffer cannot be acquired).
    EXPECT_EQ(stagingMgr.tryAcquire(1U << 20U, 1U << 20U, 1U << 20U, 16, std::nullopt), nullptr);

    // Once the backend finishes later, attempt quiesces and main thread can safely release staging.
    lateDone->store(true, std::memory_order_release);
    EXPECT_TRUE(entry.attempt->quiesced());
    entry.asyncStaging->staging.reset();
    unquiesced.clear();

    auto fullLease = stagingMgr.tryAcquire(1U << 20U, 1U << 20U, 1U << 20U, 16, std::nullopt);
    ASSERT_NE(fullLease, nullptr);
}

TEST(KvCacheManagerV2RemoteIoPoolTest, InjectedWriteFailureMarksClientFailed)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;
    std::atomic<int> submitCalls{0};

    auto client = makeFakeClient(dir,
        [&](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        {
            submitCalls.fetch_add(1, std::memory_order_relaxed);
            return std::make_unique<ImmediateAttempt>();
        });

    RemoteIoPool pool(1);
    RemoteIoTicket ticket;
    pool.injectWriteFailuresForTesting(1);
    ASSERT_EQ(
        pool.launch(*client, /*write=*/true, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 5'000, guard.stream, nullptr, &ticket),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    pool.waitIdle();

    EXPECT_FALSE(pool.waitForResult(ticket).succeeded);
    EXPECT_TRUE(client->failed());
    EXPECT_EQ(submitCalls.load(std::memory_order_relaxed), 0);
}

TEST(KvCacheManagerV2RemoteIoPoolTest, PerLegResultTracksSuccessAndFailureIndependently)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;

    auto clientOk = makeFakeClient(dir,
        [](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        { return std::make_unique<ImmediateAttempt>(); });
    auto clientFail = makeFakeClient(dir,
        [](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        { return std::make_unique<ImmediateAttempt>("leg-specific failure"); });

    RemoteIoPool pool(2);
    RemoteIoTicket tOk;
    RemoteIoTicket tFail;
    ASSERT_EQ(pool.enqueueOnStream(
                  *clientOk, /*write=*/false, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 5'000, guard.stream, nullptr, tOk),
        CUDA_SUCCESS);
    ASSERT_EQ(pool.enqueueOnStream(*clientFail, /*write=*/false, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 5'000,
                  guard.stream, nullptr, tFail),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);

    EXPECT_TRUE(pool.waitForResult(tOk).succeeded);
    EXPECT_FALSE(pool.waitForResult(tFail).succeeded);
    EXPECT_FALSE(clientOk->failed());
    EXPECT_TRUE(clientFail->failed());
    clientFail->logPendingFailure();
    pool.waitIdle();
}

TEST(KvCacheManagerV2RemoteIoPoolTest, AdmissionFailureRollbackPreservesRingSlotsAndBudget)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;

    auto client = makeFakeClient(dir,
        [](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        { return std::make_unique<ImmediateAttempt>(); });

    StagingBufferManager stagingMgr(1U << 20U, StagingBufferMemory::kPinnedHost);
    RemoteIoPool pool(2);

    // Inject admission failure inside a background write scope with a live staging handle + setup guard.
    pool.injectAdmissionFailuresForTesting(1);
    auto handle = std::make_shared<AsyncRemoteStagingHandle>();
    handle->staging = stagingMgr.tryAcquire(kPageBytes, kPageBytes, kPageBytes, 16, guard.stream);
    ASSERT_NE(handle->staging, nullptr);
    BackgroundRemoteWrites bg;
    RemoteIoTicket failedTicket;
    {
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        BackgroundRemoteWriteScope scope(bg);
        CUresult const res = pool.enqueueOnStream(*client, /*write=*/true,
            {RemoteIo{handle->staging->address(), 0U, 0U}}, kPageBytes, 5'000, guard.stream, handle, failedTicket);
        EXPECT_NE(res, CUDA_SUCCESS);
        setupGuard.markNoPostTransferGpuUse();
    }
    EXPECT_EQ(handle->activeOwners.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(handle->staging, nullptr);
    EXPECT_EQ(pool.backgroundWriteBytes(), 0U);
    EXPECT_TRUE(bg.tickets.empty());

    // Subsequent 4100+ tickets wrap past kNumCompletionFlags (4096) without any stranded ring slot.
    constexpr int kWrapCount = 4104;
    RemoteIoTicket lastTicket;
    for (int i = 0; i < kWrapCount; ++i)
    {
        ASSERT_EQ(pool.enqueueOnStream(*client, /*write=*/true, {RemoteIo{0U, 0U, static_cast<uint64_t>(i)}},
                      kPageBytes, 5'000, guard.stream, nullptr, lastTicket),
            CUDA_SUCCESS);
    }
    ASSERT_EQ(pool.waitOnStream(guard.stream, lastTicket.ticket), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    EXPECT_TRUE(pool.waitForResult(lastTicket).succeeded);
    pool.waitIdle();
    EXPECT_FALSE(client->failed());
}

TEST(KvCacheManagerV2RemoteIoPoolTest, MultiContextRingWrapAndHostWaitFallback)
{
    TempDir dir;
    ASSERT_EQ(cudaFree(nullptr), CUDA_SUCCESS);
    CUcontext primaryCtx = nullptr;
    ASSERT_EQ(cuCtxGetCurrent(&primaryCtx), CUDA_SUCCESS);
    ASSERT_NE(primaryCtx, nullptr);

    CUdevice dev = 0;
    ASSERT_EQ(cuCtxGetDevice(&dev), CUDA_SUCCESS);
    CUcontext secondCtx = nullptr;
#if CUDA_VERSION >= 13000
    ASSERT_EQ(cuCtxCreate(&secondCtx, nullptr, 0, dev), CUDA_SUCCESS);
#else
    ASSERT_EQ(cuCtxCreate(&secondCtx, 0, dev), CUDA_SUCCESS);
#endif
    ASSERT_EQ(cuCtxSetCurrent(primaryCtx), CUDA_SUCCESS);

    CUstream stream1 = nullptr;
    CUstream stream2 = nullptr;
    ASSERT_EQ(cuStreamCreate(&stream1, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    ASSERT_EQ(cuCtxPushCurrent(secondCtx), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamCreate(&stream2, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    CUcontext popped = nullptr;
    ASSERT_EQ(cuCtxPopCurrent(&popped), CUDA_SUCCESS);

    FuncGuard cleanup(
        [&]() noexcept
        {
            RemoteIoPool::setForceHostWaitFallbackForTesting(false);
            if (stream1 != nullptr)
            {
                cuCtxSetCurrent(primaryCtx);
                cuStreamSynchronize(stream1);
                cuStreamDestroy(stream1);
            }
            if (stream2 != nullptr)
            {
                cuCtxPushCurrent(secondCtx);
                cuStreamSynchronize(stream2);
                cuStreamDestroy(stream2);
                CUcontext tmp = nullptr;
                cuCtxPopCurrent(&tmp);
            }
            if (secondCtx != nullptr)
            {
                cuCtxDestroy(secondCtx);
            }
            cuCtxSetCurrent(primaryCtx);
        });

    constexpr size_t kPageBytes = 4096;
    std::vector<uint8_t> remoteStore(kPageBytes * 2, 0);
    auto client = makeFakeClient(dir,
        [&](bool write, std::vector<RemoteIo> const& ios, size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
        {
            for (auto const& io : ios)
            {
                auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                if (localPtr == nullptr)
                {
                    continue;
                }
                auto* remotePtr = remoteStore.data() + io.remoteAddr;
                if (write)
                {
                    std::memcpy(remotePtr, localPtr, bytes);
                }
                else
                {
                    std::memcpy(localPtr, remotePtr, bytes);
                }
            }
            return std::make_unique<ImmediateAttempt>();
        });

    RemoteIoPool pool(4);

    // 1. Cross the 4096 completion-flag ring boundary alternating across two CUDA contexts.
    constexpr int kTotalTickets = 4120;
    RemoteIoTicket last1;
    RemoteIoTicket last2;
    for (int i = 0; i < kTotalTickets; ++i)
    {
        bool const useSecond = (i % 2 == 1);
        if (useSecond)
        {
            ASSERT_EQ(cuCtxPushCurrent(secondCtx), CUDA_SUCCESS);
            ASSERT_EQ(pool.enqueueOnStream(
                          *client, /*write=*/true, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 5'000, stream2, nullptr, last2),
                CUDA_SUCCESS);
            ASSERT_EQ(cuCtxPopCurrent(&popped), CUDA_SUCCESS);
        }
        else
        {
            ASSERT_EQ(pool.enqueueOnStream(
                          *client, /*write=*/true, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 5'000, stream1, nullptr, last1),
                CUDA_SUCCESS);
        }
    }
    ASSERT_EQ(pool.waitOnStream(stream1, last1.ticket), CUDA_SUCCESS);
    ASSERT_EQ(cuCtxPushCurrent(secondCtx), CUDA_SUCCESS);
    ASSERT_EQ(pool.waitOnStream(stream2, last2.ticket), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(stream2), CUDA_SUCCESS);
    ASSERT_EQ(cuCtxPopCurrent(&popped), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(stream1), CUDA_SUCCESS);
    pool.waitIdle();

    // 2. Verify full GPU -> staging -> remote -> staging -> GPU payload parity on both contexts under both
    //    cuStreamWaitValue64 and forced host-wait fallback. Use portable pinned host memory so both primary and
    //    secondary contexts can access it without mixing CudaEventPool events across secondary contexts.
    void* rawPinned = nullptr;
    ASSERT_EQ(cuMemHostAlloc(&rawPinned, kPageBytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    FuncGuard freePinned([&]() noexcept { cuMemFreeHost(rawPinned); });
    auto const pinnedAddr = reinterpret_cast<uintptr_t>(rawPinned);
    for (bool forceFallback : {false, true})
    {
        RemoteIoPool::setForceHostWaitFallbackForTesting(forceFallback);
        for (int ctxIdx = 0; ctxIdx < 2; ++ctxIdx)
        {
            bool const useSecond = (ctxIdx == 1);
            CUstream const st = useSecond ? stream2 : stream1;
            if (useSecond)
            {
                ASSERT_EQ(cuCtxPushCurrent(secondCtx), CUDA_SUCCESS);
            }
            CUdeviceptr devBuf = 0;
            ASSERT_EQ(cuMemAlloc(&devBuf, kPageBytes), CUDA_SUCCESS);
            std::vector<uint8_t> src(kPageBytes);
            for (size_t b = 0; b < kPageBytes; ++b)
            {
                src[b] = static_cast<uint8_t>(
                    (b * 19U + static_cast<size_t>(ctxIdx) * 73U + (forceFallback ? 7U : 0U)) & 0xFFU);
            }
            std::vector<uint8_t> dst(kPageBytes, 0);
            uint64_t const remoteOff = static_cast<uint64_t>(ctxIdx) * kPageBytes;
            ASSERT_EQ(cuMemcpyHtoDAsync(devBuf, src.data(), kPageBytes, st), CUDA_SUCCESS);
            ASSERT_EQ(cuMemcpyDtoHAsync(rawPinned, devBuf, kPageBytes, st), CUDA_SUCCESS);
            ASSERT_EQ(pool.launch(*client, /*write=*/true, {RemoteIo{pinnedAddr, 0U, remoteOff}}, kPageBytes, 5'000, st,
                          nullptr),
                CUDA_SUCCESS);
            ASSERT_EQ(cuMemsetD8Async(devBuf, 0, kPageBytes, st), CUDA_SUCCESS);
            ASSERT_EQ(pool.launch(*client, /*write=*/false, {RemoteIo{pinnedAddr, 0U, remoteOff}}, kPageBytes, 5'000,
                          st, nullptr),
                CUDA_SUCCESS);
            ASSERT_EQ(cuMemcpyHtoDAsync(devBuf, rawPinned, kPageBytes, st), CUDA_SUCCESS);
            ASSERT_EQ(cuMemcpyDtoHAsync(dst.data(), devBuf, kPageBytes, st), CUDA_SUCCESS);
            ASSERT_EQ(cuStreamSynchronize(st), CUDA_SUCCESS);
            cuMemFree(devBuf);
            if (useSecond)
            {
                ASSERT_EQ(cuCtxPopCurrent(&popped), CUDA_SUCCESS);
            }
            pool.waitIdle();
            EXPECT_EQ(dst, src);
        }
    }
    RemoteIoPool::setForceHostWaitFallbackForTesting(false);
    EXPECT_FALSE(client->failed());
}

TEST(KvCacheManagerV2RemoteIoPoolTest, LockFreeAbandonDoesNotDeadlockWhileSubmitHoldsClientMutex)
{
    TempDir dir;
    CudaStreamGuard guard;
    constexpr size_t kPageBytes = 4096;

    std::atomic<bool> inSubmit{false};
    std::atomic<bool> releaseSubmit{false};
    auto client = makeFakeClient(dir,
        [&](bool /*write*/, std::vector<RemoteIo> const& /*ios*/, size_t /*bytes*/)
        {
            inSubmit.store(true, std::memory_order_release);
            while (!releaseSubmit.load(std::memory_order_acquire))
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return std::make_unique<ImmediateAttempt>();
        });

    RemoteIoPool pool(1);
    RemoteIoTicket ticket;
    ASSERT_EQ(pool.enqueueOnStream(
                  *client, /*write=*/true, {RemoteIo{0U, 0U, 0U}}, kPageBytes, 10'000, guard.stream, nullptr, ticket),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);

    auto const waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!inSubmit.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < waitDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(inSubmit.load(std::memory_order_acquire));

    // Worker currently holds RemoteMemClient::mMutex inside submit(). abandon() and releaseChunk() must return
    // immediately without deadlocking on mMutex.
    auto const t0 = std::chrono::steady_clock::now();
    client->abandon();
    client->releaseChunk(RemoteChunk{0U, 0U, kPageBytes});
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(1));
    EXPECT_TRUE(client->abandoned());
    EXPECT_TRUE(client->failed());

    releaseSubmit.store(true, std::memory_order_release);
    EXPECT_TRUE(pool.tryDrainAndStop(std::chrono::seconds(5)));
}

TEST(KvCacheManagerV2RemoteIoPoolTest, FailedAsyncRemoteReadNeverCallsColdPageCodecDecode)
{
    enum class Fault
    {
        kTransport,
        kTimeout,
        kCuda
    };
    for (auto const fault : {Fault::kTransport, Fault::kTimeout, Fault::kCuda})
    {
        SCOPED_TRACE(static_cast<int>(fault));
        bool const unquiescedTimeout = fault == Fault::kTimeout;
        TempDir dir;
        publishFakeDonor(dir, "fake0", 16ULL << 20U, 2U);
        CudaStreamGuard guard;

        std::vector<uint8_t> remoteMem(32ULL << 20U, 0);
        std::atomic<bool> failNextRead{false};
        auto releaseTimeout = std::make_shared<std::atomic<bool>>(false);
        std::atomic<int> readSubmits{0};

        ScopedRemoteTransferBackendFactoryForTesting factory(
            [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [&](bool write, std::vector<RemoteIo> const& ios,
                        size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        if (!write)
                        {
                            readSubmits.fetch_add(1, std::memory_order_relaxed);
                            if (failNextRead.load(std::memory_order_acquire))
                            {
                                if (unquiescedTimeout)
                                {
                                    return std::make_unique<ControlledAttempt>(releaseTimeout);
                                }
                                return std::make_unique<ImmediateAttempt>("injected read fault");
                            }
                        }
                        for (auto const& io : ios)
                        {
                            auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                            auto* remotePtr = remoteMem.data() + io.remoteAddr;
                            if (write)
                            {
                                std::memcpy(remotePtr, localPtr, bytes);
                            }
                            else
                            {
                                std::memcpy(localPtr, remotePtr, bytes);
                            }
                        }
                        return std::make_unique<ImmediateAttempt>();
                    });
            });

        KVCacheManagerConfig config = tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeConfig();
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 16ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 2;
        remoteCfg.transfer.timeoutMs = unquiescedTimeout ? 30 : 5'000;
        config.cacheTiers.emplace_back(remoteCfg);

        auto codec = std::make_unique<SpyColdPageCodec>();
        auto* spy = codec.get();
        auto manager = std::make_shared<KvCacheManager>(config, nullptr, std::move(codec));
        auto& storage = manager->storage();

        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < 8; ++i)
        {
            tokens.emplace_back(TokenId{i});
        }
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};

        auto src = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(src->resume(guard.stream));
        ASSERT_TRUE(src->resize(8));
        src->commit(span);
        src->close();

        // Evict GPU -> Remote.
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < goals.size(); ++pg)
        {
            goals[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, goals);
        storage.waitRemoteIoIdle();
        ASSERT_GT(spy->encodeCalls.load(std::memory_order_relaxed), 0);
        ASSERT_EQ(spy->decodeCalls.load(std::memory_order_relaxed), 0);

        // Fail the READ and try to restore: decode() MUST NOT be invoked before read validation succeeds.
        failNextRead.store(true, std::memory_order_release);
        auto dst = manager->createKvCache({}, span, 1);
        if (fault == Fault::kCuda)
        {
            RemoteIoPool::injectCallbackErrorForTesting();
            EXPECT_THROW(static_cast<void>(dst->resume(guard.stream)), CuError);
            EXPECT_EQ(readSubmits.load(), 0);
            EXPECT_FALSE(storage.anyRemoteLevelFailed());
        }
        else
        {
            EXPECT_THROW(static_cast<void>(dst->resume(guard.stream)), RemoteMemError);
            EXPECT_GT(readSubmits.load(), 0);
        }
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        EXPECT_EQ(spy->decodeCalls.load(std::memory_order_relaxed), 0);
        dst->close();

        if (unquiescedTimeout)
        {
            EXPECT_GE(storage.reapQuiescedRemoteTransfers(), 1U);
            releaseTimeout->store(true, std::memory_order_release);
        }
        manager->shutdown();
    }
}

TEST(KvCacheManagerV2RemoteIoPoolTest, FailedAsyncRemoteToRemoteReadNeverSubmitsDestinationWrite)
{
    TempDir dir1;
    TempDir dir2;
    publishFakeDonor(dir1, "src0", 16ULL << 20U, 2U);
    publishFakeDonor(dir2, "dst0", 16ULL << 20U, 2U);
    CudaStreamGuard guard;

    std::vector<uint8_t> remoteMem1(32ULL << 20U, 0);
    std::vector<uint8_t> remoteMem2(32ULL << 20U, 0);
    std::atomic<bool> failSrcRead{false};
    std::atomic<int> srcReadSubmits{0};
    std::atomic<int> dstWriteSubmits{0};
    std::atomic<int> backendIndex{0};

    ScopedRemoteTransferBackendFactoryForTesting factory(
        [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
        {
            int const idx = backendIndex.fetch_add(1, std::memory_order_relaxed);
            return std::make_unique<FakeRemoteTransferBackend>(
                [&, idx](bool write, std::vector<RemoteIo> const& ios,
                    size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                {
                    if (idx == 0 && !write)
                    {
                        srcReadSubmits.fetch_add(1, std::memory_order_relaxed);
                        if (failSrcRead.load(std::memory_order_acquire))
                        {
                            return std::make_unique<ImmediateAttempt>("src remote read fault");
                        }
                    }
                    if (idx == 1 && write)
                    {
                        dstWriteSubmits.fetch_add(1, std::memory_order_relaxed);
                    }
                    auto& mem = (idx == 0) ? remoteMem1 : remoteMem2;
                    for (auto const& io : ios)
                    {
                        auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                        auto* remotePtr = mem.data() + io.remoteAddr;
                        if (write)
                        {
                            std::memcpy(remotePtr, localPtr, bytes);
                        }
                        else
                        {
                            std::memcpy(localPtr, remotePtr, bytes);
                        }
                    }
                    return std::make_unique<ImmediateAttempt>();
                });
        });

    KVCacheManagerConfig config = tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeConfig();
    RemoteCacheTierConfig r1;
    r1.quota = 16ULL << 20U;
    r1.path = dir1.path.string();
    r1.transfer.transport = RemoteTransport::kNixl;
    r1.numIoThreads = 2;
    RemoteCacheTierConfig r2 = r1;
    r2.path = dir2.path.string();
    config.cacheTiers.emplace_back(r1);
    config.cacheTiers.emplace_back(r2);

    auto manager = std::make_shared<KvCacheManager>(config);
    auto& storage = manager->storage();

    std::vector<TokenIdExt> tokens;
    for (int i = 0; i < 8; ++i)
    {
        tokens.emplace_back(TokenId{i});
    }
    TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    auto src = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(src->resume(guard.stream));
    ASSERT_TRUE(src->resize(8));
    src->commit(span);
    src->close();

    auto const samples = KvCacheIntrospection::poolRebalanceSamples(*manager);
    ASSERT_GT(samples.first, 0);
    BackgroundPrefetch hit;
    ASSERT_TRUE(manager->prefetchReuse({}, span, kHotLevel, false, std::nullopt, &hit));
    EXPECT_EQ(hit.submittedPages, 0U);
    EXPECT_EQ(KvCacheIntrospection::poolRebalanceSamples(*manager), samples);

    // Evict GPU (level 0) -> Remote1 (level 1).
    TypedVec<PoolGroupIndex, SlotCount> goals0(storage.numPoolGroups(kHotLevel), SlotCount{0});
    for (PoolGroupIndex pg{0}; pg < goals0.size(); ++pg)
    {
        goals0[pg] = storage.getStatistics(kHotLevel, pg).total;
    }
    storage.prepareFreeSlots(kHotLevel, goals0);
    storage.waitRemoteIoIdle();
    ASSERT_EQ(dstWriteSubmits.load(std::memory_order_relaxed), 0);

    CacheLevel const remoteLevel1{1};
    TypedVec<PoolGroupIndex, SlotCount> goals1(storage.numPoolGroups(remoteLevel1), SlotCount{0});
    for (PoolGroupIndex pg{0}; pg < goals1.size(); ++pg)
    {
        goals1[pg] = storage.getStatistics(remoteLevel1, pg).total;
    }
    // Remote1 can migrate to Remote2. Background reads must leave it
    // untouched, including the cancellation hook after a staged read.
    BackgroundPrefetch read;
    bool checked = false;
    read.cancelled = [&]()
    {
        checked = true;
        return true;
    };
    auto const reads = srcReadSubmits.load(std::memory_order_relaxed);
    ASSERT_TRUE(manager->prefetchReuse({}, span, kHotLevel, false, std::nullopt, &read));
    storage.waitRemoteIoIdle();
    EXPECT_FALSE(checked);
    EXPECT_EQ(srcReadSubmits.load(std::memory_order_relaxed), reads);
    EXPECT_EQ(read.submittedPages, 0U);
    EXPECT_EQ(KvCacheIntrospection::poolRebalanceSamples(*manager), samples);
    EXPECT_EQ(dstWriteSubmits.load(std::memory_order_relaxed), 0);
    srcReadSubmits.store(0, std::memory_order_relaxed);

    // Fail Remote1 READ and pressure Remote1 -> Remote2: dstClient MUST NOT receive any WRITE.
    // On failure, prepareFreeSlots retires Remote1 (dropping its 2 pages and zeroing its capacity) and retries
    // the goal on Remote1, which then throws OutOfPagesError because Remote1 has 0 remaining slots.
    failSrcRead.store(true, std::memory_order_release);
    EXPECT_THROW(storage.prepareFreeSlots(remoteLevel1, goals1), OutOfPagesError);
    storage.waitRemoteIoIdle();

    EXPECT_GT(srcReadSubmits.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(dstWriteSubmits.load(std::memory_order_relaxed), 0);
    manager->shutdown();
}

TEST(KvCacheManagerV2RemoteIoPoolTest, PoisonedDestructorAbandonsAndLeaksUnquiescedTransferAndStaging)
{
    TempDir dir;
    publishFakeDonor(dir, "fake0", 16ULL << 20U, 2U);
    CudaStreamGuard guard;

    // Heap-allocate remote store so a leaked backend/attempt never dangles against test stack memory.
    auto remoteMem = std::make_shared<std::vector<uint8_t>>(32ULL << 20U, 0);
    auto failNextRead = std::make_shared<std::atomic<bool>>(false);
    auto neverDone = std::make_shared<std::atomic<bool>>(false);
    auto backendDestroyed = std::make_shared<std::atomic<bool>>(false);
    auto attemptDestroyed = std::make_shared<std::atomic<bool>>(false);
    auto lastReadLocalAddr = std::make_shared<std::atomic<uintptr_t>>(0);

    {
        ScopedRemoteTransferBackendFactoryForTesting factory(
            [=](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [=](bool write, std::vector<RemoteIo> const& ios,
                        size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        if (!write && failNextRead->load(std::memory_order_acquire))
                        {
                            if (!ios.empty())
                            {
                                lastReadLocalAddr->store(ios[0].local, std::memory_order_release);
                            }
                            return std::make_unique<ControlledAttempt>(neverDone, attemptDestroyed);
                        }
                        for (auto const& io : ios)
                        {
                            auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                            auto* remotePtr = remoteMem->data() + io.remoteAddr;
                            if (write)
                            {
                                std::memcpy(remotePtr, localPtr, bytes);
                            }
                            else
                            {
                                std::memcpy(localPtr, remotePtr, bytes);
                            }
                        }
                        return std::make_unique<ImmediateAttempt>();
                    },
                    backendDestroyed);
            });

        KVCacheManagerConfig config = tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeConfig();
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 16ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 2;
        remoteCfg.transfer.timeoutMs = 30;
        config.cacheTiers.emplace_back(remoteCfg);

        auto manager = std::make_shared<KvCacheManager>(config);
        auto& storage = manager->storage();

        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < 8; ++i)
        {
            tokens.emplace_back(TokenId{i});
        }
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};

        auto src = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(src->resume(guard.stream));
        ASSERT_TRUE(src->resize(8));
        src->commit(span);
        src->close();

        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < goals.size(); ++pg)
        {
            goals[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, goals);
        storage.waitRemoteIoIdle();

        failNextRead->store(true, std::memory_order_release);
        auto dst = manager->createKvCache({}, span, 1);
        EXPECT_THROW(static_cast<void>(dst->resume(guard.stream)), RemoteMemError);
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        ASSERT_GE(storage.reapQuiescedRemoteTransfers(), 1U);
        ASSERT_NE(lastReadLocalAddr->load(std::memory_order_acquire), 0U);
        dst->close();

        // Poison KVCM2 and destroy the manager WITHOUT shutdown() while the transfer remains unquiesced.
        Poison::set("KvCacheManagerV2RemoteIoPoolTest", "simulated poison with unquiesced remote transfer");
        manager.reset();
    }

    // Teardown MUST have abandoned the client and leaked backend, unquiesced attempt, and pinned staging memory.
    EXPECT_FALSE(backendDestroyed->load(std::memory_order_acquire));
    EXPECT_FALSE(attemptDestroyed->load(std::memory_order_acquire));
    EXPECT_TRUE(std::filesystem::exists(dir.path / "claim.fake0.0"));
    auto* volatile stagingByte
        = reinterpret_cast<uint8_t volatile*>(lastReadLocalAddr->load(std::memory_order_acquire));
    *stagingByte = 0x5AU;
    EXPECT_EQ(*stagingByte, 0x5AU);

    // Clear the poison latch now that all managers are destroyed so subsequent tests stay clean.
    auto const cleared = takePoison();
    EXPECT_TRUE(cleared.has_value());
    EXPECT_FALSE(Poison::poisoned());
}

TEST(KvCacheManagerV2RemoteIoPoolTest, HeldPagesSurviveFailedAsyncRemoteEvictionAndPromotedWriteThrough)
{
    for (bool promotedPendingWrite : {false, true})
    {
        SCOPED_TRACE(promotedPendingWrite ? "promoted_pending_write_through" : "direct_required_eviction");
        TempDir dir;
        publishFakeDonor(dir, "fake0", 16ULL << 20U, 2U);
        CudaStreamGuard guard;

        std::vector<uint8_t> remoteMem(32ULL << 20U, 0);
        std::atomic<bool> failWrites{false};
        std::atomic<int> writeFaults{0};
        std::mutex delayThreadsMutex;
        std::vector<std::thread> delayThreads;

        ScopedRemoteTransferBackendFactoryForTesting factory(
            [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [&](bool write, std::vector<RemoteIo> const& ios,
                        size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        if (write && failWrites.load(std::memory_order_acquire))
                        {
                            writeFaults.fetch_add(1, std::memory_order_relaxed);
                            auto done = std::make_shared<std::atomic<bool>>(false);
                            {
                                std::lock_guard<std::mutex> lock(delayThreadsMutex);
                                delayThreads.emplace_back(
                                    [done]()
                                    {
                                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                                        done->store(true, std::memory_order_release);
                                    });
                            }
                            return std::make_unique<ControlledAttempt>(done, nullptr, "delayed remote write fault");
                        }
                        for (auto const& io : ios)
                        {
                            auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                            auto* remotePtr = remoteMem.data() + io.remoteAddr;
                            if (write)
                            {
                                std::memcpy(remotePtr, localPtr, bytes);
                            }
                            else
                            {
                                std::memcpy(localPtr, remotePtr, bytes);
                            }
                        }
                        return std::make_unique<ImmediateAttempt>();
                    });
            });

        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        constexpr size_t kPageBytes = 512ULL << 10U;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{4ULL << 20U});
        config.cacheTiers.emplace_back(HostCacheTierConfig{4ULL << 20U});
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 16ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 2;
        remoteCfg.writeThrough = promotedPendingWrite;
        remoteCfg.stagingBufferBytes = 4ULL << 20U;
        config.cacheTiers.emplace_back(remoteCfg);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", static_cast<int>(kPageBytes), std::nullopt});
        config.layers.emplace_back(std::move(layer));
        config.enableStats = true;

        auto manager = std::make_shared<KvCacheManager>(config);
        auto& storage = manager->storage();
        auto const gpuBase = manager->getMemPoolBaseAddress(LayerId{0}, DataRole{"key"});
        auto const pageStride = static_cast<size_t>(manager->getPageStride(LayerId{0}, DataRole{"key"}));
        auto const lgId = manager->getBufferGroupId(LayerId{0}, DataRole{"key"});

        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < 8; ++i)
        {
            tokens.emplace_back(TokenId{100 + i});
        }
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};

        auto holder = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(holder->resume(guard.stream));
        ASSERT_TRUE(holder->resize(8));
        auto const initialIndices = holder->getBasePageIndices(lgId);
        ASSERT_EQ(initialIndices.size(), 2U);

        std::vector<std::vector<uint8_t>> expected(2, std::vector<uint8_t>(kPageBytes));
        for (size_t p = 0; p < 2; ++p)
        {
            for (size_t b = 0; b < kPageBytes; ++b)
            {
                expected[p][b] = static_cast<uint8_t>((0x30U + p * 0x40U + (b & 0x1FU)) & 0xFFU);
            }
            CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(initialIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyHtoDAsync(dstPtr, expected[p].data(), kPageBytes, guard.stream), CUDA_SUCCESS);
        }
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        holder->commit(span);
        // Suspend WITHOUT closing so holder's pages remain HELD (evictable, not droppable).
        holder->suspend();

        if (promotedPendingWrite)
        {
            storage.setBackgroundRemoteWriteDelayForTesting(std::chrono::seconds(10));
            failWrites.store(true, std::memory_order_release);
        }

        // Evict GPU -> HOST. For promotedPendingWrite, this queues a delayed background write-through for the HELD
        // pages that will fail asynchronously once promoted.
        TypedVec<PoolGroupIndex, SlotCount> gpuGoals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < gpuGoals.size(); ++pg)
        {
            gpuGoals[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, gpuGoals);

        if (promotedPendingWrite)
        {
            EXPECT_GE(storage.diskCopyCounters().writeThroughPages, 2U);
        }
        else
        {
            failWrites.store(true, std::memory_order_release);
        }

        // Pressure HOST so StorageManager attempts to evict holder's HELD pages HOST -> REMOTE.
        // Because the remote write fails, HELD pages must stay on HOST (never dropped or swapped to a bad remote slot),
        // so freeing ALL HOST slots throws OutOfPagesError after retiring the failed remote level.
        CacheLevel const hostLevel{1};
        TypedVec<PoolGroupIndex, SlotCount> hostGoals(storage.numPoolGroups(hostLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < hostGoals.size(); ++pg)
        {
            hostGoals[pg] = storage.getStatistics(hostLevel, pg).total;
        }
        EXPECT_THROW(storage.prepareFreeSlots(hostLevel, hostGoals), OutOfPagesError);
        EXPECT_GT(writeFaults.load(std::memory_order_relaxed), 0);

        if (promotedPendingWrite)
        {
            storage.setBackgroundRemoteWriteDelayForTesting(std::chrono::nanoseconds(0));
        }
        storage.waitRemoteIoIdle();

        // Resume holder and verify every byte of its HELD KV pages survived intact on HOST.
        ASSERT_TRUE(holder->resume(guard.stream));
        auto const resumedIndices = holder->getBasePageIndices(lgId);
        ASSERT_EQ(resumedIndices.size(), 2U);
        for (size_t p = 0; p < 2; ++p)
        {
            std::vector<uint8_t> actual(kPageBytes, 0);
            CUdeviceptr const srcPtr = gpuBase + static_cast<size_t>(resumedIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyDtoHAsync(actual.data(), srcPtr, kPageBytes, guard.stream), CUDA_SUCCESS);
            ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
            EXPECT_EQ(actual, expected[p]) << "byte mismatch on HELD page " << p;
        }

        holder->close();
        manager->shutdown();
        for (auto& th : delayThreads)
        {
            if (th.joinable())
            {
                th.join();
            }
        }
    }
}

KVCacheManagerConfig makeWriteThroughConfig(TempDir const& dir)
{
    KVCacheManagerConfig config;
    constexpr size_t kPageBytes = 512ULL << 10U;
    config.tokensPerBlock = 4;
    // 8 GPU slots and 8 HOST slots of 512 KiB; 4 MiB staging with 2 workers yields batchCap = 1 MiB (2 pages/batch)
    // and background budget = 2 MiB (4 pages), so a 4-page write-through splits cleanly into Batch 1 + Batch 2.
    config.cacheTiers.emplace_back(GpuCacheTierConfig{4ULL << 20U});
    config.cacheTiers.emplace_back(HostCacheTierConfig{4ULL << 20U});
    RemoteCacheTierConfig remoteCfg;
    remoteCfg.quota = 16ULL << 20U;
    remoteCfg.path = dir.path.string();
    remoteCfg.transfer.transport = RemoteTransport::kNixl;
    remoteCfg.numIoThreads = 2;
    remoteCfg.writeThrough = true;
    remoteCfg.stagingBufferBytes = 4ULL << 20U;
    config.cacheTiers.emplace_back(remoteCfg);
    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{"key", static_cast<int>(kPageBytes), std::nullopt});
    config.layers.emplace_back(std::move(layer));
    config.enableStats = true;
    return config;
}

TEST(KvCacheManagerV2RemoteIoPoolTest, EvictionPromotesPendingRemoteWriteOfClosedPage)
{
    TempDir dir;
    publishFakeDonor(dir, "fake0", 16ULL << 20U, 2U);
    CudaStreamGuard guard;
    std::atomic<size_t> writtenPages{0};
    std::promise<void> firstWrite;
    auto submitted = firstWrite.get_future();
    ScopedRemoteTransferBackendFactoryForTesting factory(
        [&](RemoteTransferConfig const&, std::string const&)
        {
            return std::make_unique<FakeRemoteTransferBackend>(
                [&](bool write, std::vector<RemoteIo> const& ios, size_t)
                {
                    if (write && writtenPages.fetch_add(ios.size()) == 0)
                    {
                        firstWrite.set_value();
                    }
                    return std::make_unique<ImmediateAttempt>();
                });
        });

    auto manager = std::make_shared<KvCacheManager>(makeWriteThroughConfig(dir));
    auto& storage = manager->storage();
    auto const evict = [&](CacheLevel level)
    {
        TypedVec<PoolGroupIndex, SlotCount> goals(storage.numPoolGroups(level), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < goals.size(); ++pg)
        {
            goals[pg] = storage.getStatistics(level, pg).total;
        }
        storage.prepareFreeSlots(level, goals);
    };

    // Close a full page so the HELD pre-pass cannot promote it. A single page leaves ample staging space.
    auto cache = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(cache->resume(guard.stream));
    ASSERT_TRUE(cache->resize(4));
    std::vector<TokenIdExt> tokens;
    for (int i = 0; i < 4; ++i)
    {
        tokens.emplace_back(TokenId{i});
    }
    cache->commit(TokenSpan{tokens.data(), 4});
    cache->close();

    storage.setBackgroundRemoteWriteDelayForTesting(std::chrono::seconds(10));
    auto resetDelay = FuncGuard([&]() { storage.setBackgroundRemoteWriteDelayForTesting(std::chrono::seconds(0)); });
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    evict(kHotLevel);
    auto const before = storage.diskCopyCounters();
    ASSERT_EQ(before.writeThroughPages, 1U);
    ASSERT_EQ(writtenPages.load(), 0U);

    evict(CacheLevel{1});
    auto const after = storage.diskCopyCounters();
    EXPECT_EQ(after.reused, before.reused + 1);
    EXPECT_EQ(after.reusedPending, before.reusedPending + 1);
    // Only promotion can submit this write before the background delay expires.
    EXPECT_EQ(submitted.wait_until(deadline), std::future_status::ready);
    EXPECT_LT(std::chrono::steady_clock::now(), deadline);
    resetDelay.run();
    storage.waitRemoteIoIdle();
    EXPECT_EQ(writtenPages.load(), 1U);
    manager->shutdown();
}

TEST(KvCacheManagerV2RemoteIoPoolTest, WriteThroughBatch2FailureFencesUntrackedHostSourcesBeforeChurn)
{
    TempDir dir;
    publishFakeDonor(dir, "fake0", 16ULL << 20U, 2U);
    CudaStreamGuard guard;
    CudaStreamGuard churnStreamGuard;
    CudaStreamGuard checkStreamGuard;

    constexpr size_t kPageBytes = 512ULL << 10U;
    std::vector<uint8_t> remoteMem(32ULL << 20U, 0);
    std::atomic<int> writeSubmits{0};
    std::atomic<bool> batch1Submitted{false};
    auto releaseBatch1 = std::make_shared<std::atomic<bool>>(false);
    std::mutex capturedMutex;
    std::vector<std::vector<uint8_t>> capturedBatch1Pages;

    ScopedRemoteTransferBackendFactoryForTesting factory(
        [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
        {
            return std::make_unique<FakeRemoteTransferBackend>(
                [&](bool write, std::vector<RemoteIo> const& ios,
                    size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                {
                    int const writeIdx = write ? writeSubmits.fetch_add(1, std::memory_order_relaxed) : -1;
                    for (auto const& io : ios)
                    {
                        auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                        auto* remotePtr = remoteMem.data() + io.remoteAddr;
                        if (write)
                        {
                            std::memcpy(remotePtr, localPtr, bytes);
                        }
                        else
                        {
                            std::memcpy(localPtr, remotePtr, bytes);
                        }
                    }
                    if (write && writeIdx == 0)
                    {
                        {
                            std::lock_guard<std::mutex> lock(capturedMutex);
                            for (auto const& io : ios)
                            {
                                auto const* p = reinterpret_cast<uint8_t const*>(io.local);
                                capturedBatch1Pages.emplace_back(p, p + bytes);
                            }
                        }
                        batch1Submitted.store(true, std::memory_order_release);
                        return std::make_unique<ControlledAttempt>(releaseBatch1);
                    }
                    return std::make_unique<ImmediateAttempt>();
                });
        });

    auto const config = makeWriteThroughConfig(dir);
    auto manager = std::make_shared<KvCacheManager>(config);
    auto& storage = manager->storage();
    auto const gpuBase = manager->getMemPoolBaseAddress(LayerId{0}, DataRole{"key"});
    auto const pageStride = static_cast<size_t>(manager->getPageStride(LayerId{0}, DataRole{"key"}));
    auto const lgId = manager->getBufferGroupId(LayerId{0}, DataRole{"key"});

    // Populate 4 pages (16 tokens) with unique pattern 0xA1..0xA4.
    std::vector<TokenIdExt> srcTokens;
    for (int i = 0; i < 16; ++i)
    {
        srcTokens.emplace_back(TokenId{1000 + i});
    }
    TokenSpan const srcSpan{srcTokens.data(), static_cast<int>(srcTokens.size())};
    auto src = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(src->resume(guard.stream));
    ASSERT_TRUE(src->resize(16));
    auto const srcIndices = src->getBasePageIndices(lgId);
    ASSERT_EQ(srcIndices.size(), 4U);
    std::vector<std::vector<uint8_t>> expectedSrc(4, std::vector<uint8_t>(kPageBytes));
    for (size_t p = 0; p < 4; ++p)
    {
        std::fill(expectedSrc[p].begin(), expectedSrc[p].end(), static_cast<uint8_t>(0xA1U + p));
        CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(srcIndices[p]) * pageStride;
        ASSERT_EQ(cuMemcpyHtoDAsync(dstPtr, expectedSrc[p].data(), kPageBytes, guard.stream), CUDA_SUCCESS);
    }
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    src->commit(srcSpan);
    src->close();

    // Allow Batch 1 (2 pages) admission to succeed and fail Batch 2 (2 pages) admission so write-through unwinds
    // without creating any RetainedCopy entries.
    storage.injectRemoteAdmissionFailuresForTesting(/*count=*/1, /*skip=*/1);

    TypedVec<PoolGroupIndex, SlotCount> gpuGoals(storage.numPoolGroups(kHotLevel), SlotCount{0});
    for (PoolGroupIndex pg{0}; pg < gpuGoals.size(); ++pg)
    {
        gpuGoals[pg] = storage.getStatistics(kHotLevel, pg).total;
    }
    storage.prepareFreeSlots(kHotLevel, gpuGoals);

    // Wait until Batch 1's remote write is actively held in flight (so write-through tempStream's finish event is still
    // incomplete while src's earlier GPU->HOST copy is already complete).
    auto const waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!batch1Submitted.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < waitDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(batch1Submitted.load(std::memory_order_acquire));

    // Immediately churn ALL 8 HOST slots with overwrite pattern 0x55 while Batch 1's tempStream finish event is still
    // stalled. Because _batchedMigrate's unwind fenced every untracked HOST source page with copyFinishEvent, churn's
    // reuse of those HOST slots MUST remain blocked until Batch 1's tempStream finishes.
    std::vector<TokenIdExt> churnTokens;
    for (int i = 0; i < 32; ++i)
    {
        churnTokens.emplace_back(TokenId{2000 + i});
    }
    TokenSpan const churnSpan{churnTokens.data(), static_cast<int>(churnTokens.size())};
    auto churn = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(churn->resume(churnStreamGuard.stream));
    ASSERT_TRUE(churn->resize(32));
    auto const churnIndices = churn->getBasePageIndices(lgId);
    ASSERT_EQ(churnIndices.size(), 8U);
    std::vector<uint8_t> const churnPattern(kPageBytes, 0x55U);
    for (size_t p = 0; p < 8; ++p)
    {
        CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(churnIndices[p]) * pageStride;
        ASSERT_EQ(cuMemcpyHtoDAsync(dstPtr, churnPattern.data(), kPageBytes, churnStreamGuard.stream), CUDA_SUCCESS);
    }
    ASSERT_EQ(cuStreamSynchronize(churnStreamGuard.stream), CUDA_SUCCESS);
    churn->commit(churnSpan);
    churn->close();

    // Evict all 8 churn pages GPU -> HOST, dropping src's 4 untracked HOST pages and reusing their exact HOST slots.
    storage.prepareFreeSlots(kHotLevel, gpuGoals);

    // Restore churn from HOST on checkStreamGuard and record an event: it MUST stay NOT_READY until releaseBatch1
    // allows Batch 1's tempStream (and thus src's fenced HOST readyEvents) to complete.
    auto churnReader = manager->createKvCache({}, churnSpan, 1);
    ASSERT_TRUE(churnReader->resume(checkStreamGuard.stream));
    CUevent churnDoneEvent = nullptr;
    ASSERT_EQ(cuEventCreate(&churnDoneEvent, CU_EVENT_DISABLE_TIMING), CUDA_SUCCESS);
    auto destroyEvent = FuncGuard([&]() noexcept { static_cast<void>(cuEventDestroy(churnDoneEvent)); });
    ASSERT_EQ(cuEventRecord(churnDoneEvent, checkStreamGuard.stream), CUDA_SUCCESS);

    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    EXPECT_EQ(cuEventQuery(churnDoneEvent), CUDA_ERROR_NOT_READY);

    // Release Batch 1 and verify both the remote write bytes (0xA1/0xA2) and the churned pages (0x55) are intact.
    releaseBatch1->store(true, std::memory_order_release);
    ASSERT_EQ(cuEventSynchronize(churnDoneEvent), CUDA_SUCCESS);
    storage.waitRemoteIoIdle();

    {
        std::lock_guard<std::mutex> lock(capturedMutex);
        ASSERT_EQ(capturedBatch1Pages.size(), 2U);
        // Eviction orders radix-tree blocks leaf-to-root, so Batch 1 carries two distinct pages from expectedSrc
        // and must contain zero churnPattern (0x55) corruption.
        EXPECT_NE(capturedBatch1Pages[0], capturedBatch1Pages[1]);
        for (auto const& captured : capturedBatch1Pages)
        {
            bool const matchesOriginal = std::any_of(expectedSrc.begin(), expectedSrc.end(),
                [&captured](std::vector<uint8_t> const& page) { return captured == page; });
            EXPECT_TRUE(matchesOriginal);
            EXPECT_NE(captured, churnPattern);
        }
    }

    auto const readerIndices = churnReader->getBasePageIndices(lgId);
    ASSERT_EQ(readerIndices.size(), 8U);
    for (size_t p = 0; p < 8; ++p)
    {
        std::vector<uint8_t> actual(kPageBytes, 0);
        CUdeviceptr const srcPtr = gpuBase + static_cast<size_t>(readerIndices[p]) * pageStride;
        ASSERT_EQ(cuMemcpyDtoHAsync(actual.data(), srcPtr, kPageBytes, checkStreamGuard.stream), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(checkStreamGuard.stream), CUDA_SUCCESS);
        EXPECT_EQ(actual, churnPattern) << "churn page " << p << " corrupted";
    }

    churnReader->close();
    manager->shutdown();
}

TEST(KvCacheManagerV2RemoteIoPoolTest, WaitInsertionFailureOrdersUncoveredWritesBeforeRemoteSlotReuse)
{
    for (bool viaHost : {false, true})
    {
        SCOPED_TRACE(viaHost ? "host_to_remote" : "hot_to_remote");
        TempDir dir;
        constexpr size_t kPageBytes = 512ULL << 10U;
        publishFakeDonor(dir, "d0", 4ULL << 20U, 2U);
        CudaStreamGuard guard;

        std::vector<uint8_t> remoteMem(8ULL << 20U, 0);
        auto releaseBatch2 = std::make_shared<std::atomic<bool>>(false);
        std::atomic<int> writeSubmits{0};
        std::atomic<bool> batch2Submitted{false};
        std::atomic<bool> batch2WriteCompleted{false};
        std::atomic<bool> evictReturned{false};
        std::atomic<bool> releaserSawEvictStillBlocked{false};

        class LateWriteControlledAttempt final : public RemoteTransferAttempt
        {
        public:
            LateWriteControlledAttempt(std::shared_ptr<std::atomic<bool>> release, std::function<void()> onRelease)
                : mRelease(std::move(release))
                , mOnRelease(std::move(onRelease))
            {
            }

            std::optional<RemoteTransferOutcome> poll() override
            {
                if (!mRelease->load(std::memory_order_acquire))
                {
                    return std::nullopt;
                }
                if (!mDone.exchange(true, std::memory_order_acq_rel))
                {
                    mOnRelease();
                }
                return RemoteTransferOutcome{""};
            }

            std::optional<RemoteTransferOutcome> wait(int64_t timeoutMs) override
            {
                auto const deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
                while (!mRelease->load(std::memory_order_acquire))
                {
                    if (std::chrono::steady_clock::now() >= deadline)
                    {
                        return std::nullopt;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return poll();
            }

            bool quiesced() override
            {
                return mDone.load(std::memory_order_acquire);
            }

        private:
            std::shared_ptr<std::atomic<bool>> mRelease;
            std::function<void()> mOnRelease;
            std::atomic<bool> mDone{false};
        };

        ScopedRemoteTransferBackendFactoryForTesting factory(
            [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [&](bool write, std::vector<RemoteIo> const& ios,
                        size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        if (write)
                        {
                            int const idx = writeSubmits.fetch_add(1, std::memory_order_relaxed);
                            if (idx == 1)
                            {
                                // Delay Batch 2's actual DMA into remoteMem until releaseBatch2 is flipped so any
                                // premature slot reuse would race this late write and corrupt the fresh pages.
                                std::vector<RemoteIo> savedIos = ios;
                                batch2Submitted.store(true, std::memory_order_release);
                                return std::make_unique<LateWriteControlledAttempt>(releaseBatch2,
                                    [savedIos = std::move(savedIos), bytes, &remoteMem, &batch2WriteCompleted]()
                                    {
                                        for (auto const& io : savedIos)
                                        {
                                            std::memcpy(remoteMem.data() + io.remoteAddr,
                                                reinterpret_cast<uint8_t const*>(io.local), bytes);
                                        }
                                        batch2WriteCompleted.store(true, std::memory_order_release);
                                    });
                            }
                        }
                        for (auto const& io : ios)
                        {
                            auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                            auto* remotePtr = remoteMem.data() + io.remoteAddr;
                            if (write)
                            {
                                std::memcpy(remotePtr, localPtr, bytes);
                            }
                            else
                            {
                                std::memcpy(localPtr, remotePtr, bytes);
                            }
                        }
                        return std::make_unique<ImmediateAttempt>();
                    });
            });

        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        // 8 GPU slots (and optional 8 HOST slots) + 8 REMOTE slots of 512 KiB; 4 MiB staging with 2 workers yields
        // batchCap = 1 MiB (2 pages/batch), so a 4-page eviction splits into Batch 1 + Batch 2.
        config.cacheTiers.emplace_back(GpuCacheTierConfig{4ULL << 20U});
        if (viaHost)
        {
            config.cacheTiers.emplace_back(HostCacheTierConfig{4ULL << 20U});
        }
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 4ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 2;
        remoteCfg.stagingBufferBytes = 4ULL << 20U;
        config.cacheTiers.emplace_back(remoteCfg);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", static_cast<int>(kPageBytes), std::nullopt});
        config.layers.emplace_back(std::move(layer));
        config.enableStats = true;

        auto manager = std::make_shared<KvCacheManager>(config);
        auto& storage = manager->storage();
        auto const gpuBase = manager->getMemPoolBaseAddress(LayerId{0}, DataRole{"key"});
        auto const pageStride = static_cast<size_t>(manager->getPageStride(LayerId{0}, DataRole{"key"}));
        auto const lgId = manager->getBufferGroupId(LayerId{0}, DataRole{"key"});

        std::vector<TokenIdExt> oldTokens;
        for (int i = 0; i < 16; ++i)
        {
            oldTokens.emplace_back(TokenId{3000 + i});
        }
        TokenSpan const oldSpan{oldTokens.data(), static_cast<int>(oldTokens.size())};
        auto oldCache = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(oldCache->resume(guard.stream));
        ASSERT_TRUE(oldCache->resize(16));
        auto const oldIndices = oldCache->getBasePageIndices(lgId);
        ASSERT_EQ(oldIndices.size(), 4U);
        std::vector<uint8_t> const oldPattern(kPageBytes, 0x33U);
        for (size_t p = 0; p < 4; ++p)
        {
            CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(oldIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyHtoDAsync(dstPtr, oldPattern.data(), kPageBytes, guard.stream), CUDA_SUCCESS);
        }
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        oldCache->commit(oldSpan);
        oldCache->close();

        CacheLevel const evictSrcLevel = viaHost ? CacheLevel{1} : kHotLevel;
        if (viaHost)
        {
            TypedVec<PoolGroupIndex, SlotCount> gpuGoals(storage.numPoolGroups(kHotLevel), SlotCount{0});
            for (PoolGroupIndex pg{0}; pg < gpuGoals.size(); ++pg)
            {
                gpuGoals[pg] = storage.getStatistics(kHotLevel, pg).total;
            }
            storage.prepareFreeSlots(kHotLevel, gpuGoals);
        }

        // Allow Batch 1 waitOnStream to succeed and fail Batch 2 waitOnStream so unwind must host-wait Batch 2
        // before prepareFreeSlots returns and releases the destination remote slots back to the pool.
        storage.injectRemoteWaitFailuresForTesting(/*count=*/1, /*skip=*/1);

        std::thread releaser(
            [&]()
            {
                auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!batch2Submitted.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                releaserSawEvictStillBlocked.store(
                    !evictReturned.load(std::memory_order_acquire), std::memory_order_release);
                releaseBatch2->store(true, std::memory_order_release);
            });

        TypedVec<PoolGroupIndex, SlotCount> evictGoals(storage.numPoolGroups(evictSrcLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < evictGoals.size(); ++pg)
        {
            evictGoals[pg] = storage.getStatistics(evictSrcLevel, pg).total;
        }
        EXPECT_THROW(storage.prepareFreeSlots(evictSrcLevel, evictGoals), CuOOMError);
        evictReturned.store(true, std::memory_order_release);
        releaser.join();

        EXPECT_TRUE(batch2Submitted.load(std::memory_order_acquire));
        EXPECT_TRUE(releaserSawEvictStillBlocked.load(std::memory_order_acquire));
        EXPECT_TRUE(batch2WriteCompleted.load(std::memory_order_acquire));
        storage.waitRemoteIoIdle();

        // Immediately reuse ALL 8 remote slots with fresh data 0x77 (4 pages for oldCache + 4 fresh pages or a fresh
        // 8-page cache after clearing oldCache via eviction): verify zero corruption from late DMA.
        std::vector<TokenIdExt> freshTokens;
        for (int i = 0; i < 32; ++i)
        {
            freshTokens.emplace_back(TokenId{4000 + i});
        }
        TokenSpan const freshSpan{freshTokens.data(), static_cast<int>(freshTokens.size())};
        auto fresh = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(fresh->resume(guard.stream));
        ASSERT_TRUE(fresh->resize(32));
        auto const freshIndices = fresh->getBasePageIndices(lgId);
        ASSERT_EQ(freshIndices.size(), 8U);
        std::vector<uint8_t> const freshPattern(kPageBytes, 0x77U);
        for (size_t p = 0; p < 8; ++p)
        {
            CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(freshIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyHtoDAsync(dstPtr, freshPattern.data(), kPageBytes, guard.stream), CUDA_SUCCESS);
        }
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        fresh->commit(freshSpan);
        fresh->close();

        // Evict all 8 fresh pages down to REMOTE (filling every remote slot) and restore them to verify byte integrity.
        TypedVec<PoolGroupIndex, SlotCount> gpuGoalsAll(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < gpuGoalsAll.size(); ++pg)
        {
            gpuGoalsAll[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, gpuGoalsAll);
        if (viaHost)
        {
            storage.prepareFreeSlots(evictSrcLevel, evictGoals);
        }
        storage.waitRemoteIoIdle();

        auto verify = manager->createKvCache({}, freshSpan, 1);
        ASSERT_TRUE(verify->resume(guard.stream));
        auto const verifyIndices = verify->getBasePageIndices(lgId);
        ASSERT_EQ(verifyIndices.size(), 8U);
        for (size_t p = 0; p < 8; ++p)
        {
            std::vector<uint8_t> actual(kPageBytes, 0);
            CUdeviceptr const srcPtr = gpuBase + static_cast<size_t>(verifyIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyDtoHAsync(actual.data(), srcPtr, kPageBytes, guard.stream), CUDA_SUCCESS);
            ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
            EXPECT_EQ(actual, freshPattern) << "fresh page " << p << " corrupted after slot reuse";
        }
        verify->close();
        manager->shutdown();
    }
}

TEST(KvCacheManagerV2RemoteIoPoolTest, WriteThroughRetainedCopyInsertFailureFencesFailedHostSourceBeforeChurn)
{
    using FaultStage = StorageManager::RetainedCopyInsertFaultStage;

    struct Case
    {
        FaultStage stage;
        size_t numPages;
        size_t skip;
        char const* label;
    };

    Case const cases[] = {
        {FaultStage::kListAlloc, 1, 0, "list_alloc_single_page_exact_source"},
        {FaultStage::kMapEmplace, 1, 0, "map_emplace_single_page_exact_source"},
        {FaultStage::kListAlloc, 4, 1, "list_alloc_mid_batch_partial"},
        {FaultStage::kMapEmplace, 4, 1, "map_emplace_mid_batch_partial"},
    };

    for (auto const& tc : cases)
    {
        SCOPED_TRACE(tc.label);
        TempDir dir;
        constexpr size_t kPageBytes = 512ULL << 10U;
        publishFakeDonor(dir, "d0", 16ULL << 20U, 2U);
        CudaStreamGuard guard;
        CudaStreamGuard churnStreamGuard;
        CudaStreamGuard checkStreamGuard;

        std::vector<uint8_t> remoteMem(16ULL << 20U, 0);
        auto releaseWrites = std::make_shared<std::atomic<bool>>(false);
        std::atomic<int> writeSubmits{0};

        ScopedRemoteTransferBackendFactoryForTesting factory(
            [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [&](bool write, std::vector<RemoteIo> const& ios,
                        size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        for (auto const& io : ios)
                        {
                            auto* localPtr = reinterpret_cast<uint8_t*>(io.local);
                            auto* remotePtr = remoteMem.data() + io.remoteAddr;
                            if (write)
                            {
                                std::memcpy(remotePtr, localPtr, bytes);
                            }
                            else
                            {
                                std::memcpy(localPtr, remotePtr, bytes);
                            }
                        }
                        if (write)
                        {
                            writeSubmits.fetch_add(1, std::memory_order_release);
                            return std::make_unique<ControlledAttempt>(releaseWrites);
                        }
                        return std::make_unique<ImmediateAttempt>();
                    });
            });

        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{4ULL << 20U});
        config.cacheTiers.emplace_back(HostCacheTierConfig{4ULL << 20U});
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 16ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 2;
        remoteCfg.writeThrough = true;
        remoteCfg.stagingBufferBytes = 4ULL << 20U;
        config.cacheTiers.emplace_back(remoteCfg);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", static_cast<int>(kPageBytes), std::nullopt});
        config.layers.emplace_back(std::move(layer));
        config.enableStats = true;

        auto manager = std::make_shared<KvCacheManager>(config);
        auto& storage = manager->storage();
        auto const gpuBase = manager->getMemPoolBaseAddress(LayerId{0}, DataRole{"key"});
        auto const pageStride = static_cast<size_t>(manager->getPageStride(LayerId{0}, DataRole{"key"}));
        auto const lgId = manager->getBufferGroupId(LayerId{0}, DataRole{"key"});
        CacheLevel const remoteLevel{2};
        SlotCount const remoteTotal = storage.getStatistics(remoteLevel, PoolGroupIndex{0}).total;

        std::vector<TokenIdExt> srcTokens;
        for (size_t i = 0; i < tc.numPages * 4; ++i)
        {
            srcTokens.emplace_back(TokenId{5000 + static_cast<int>(i)});
        }
        TokenSpan const srcSpan{srcTokens.data(), static_cast<int>(srcTokens.size())};
        auto src = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(src->resume(guard.stream));
        ASSERT_TRUE(src->resize(static_cast<int>(tc.numPages * 4)));
        auto const srcIndices = src->getBasePageIndices(lgId);
        ASSERT_EQ(srcIndices.size(), tc.numPages);
        for (size_t p = 0; p < tc.numPages; ++p)
        {
            std::vector<uint8_t> pattern(kPageBytes, static_cast<uint8_t>(0xB1U + p));
            CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(srcIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyHtoDAsync(dstPtr, pattern.data(), kPageBytes, guard.stream), CUDA_SUCCESS);
        }
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        src->commit(srcSpan);
        src->close();

        // Let _batchedMigrate succeed completely, then fail addRetainedCopy at the requested fault stage after
        // std::move(slots->at(tc.skip)) empties the caller slot.
        storage.injectRetainedCopyInsertFailureForTesting(tc.stage, /*count=*/1, tc.skip);

        TypedVec<PoolGroupIndex, SlotCount> gpuGoals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < gpuGoals.size(); ++pg)
        {
            gpuGoals[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, gpuGoals);

        // Exactly tc.skip pages were retained; the failed slot and all remaining slots were cleanly returned to the
        // remote pool (zero leaked or unreleased Slot).
        auto const counters = storage.diskCopyCounters();
        EXPECT_EQ(counters.writeThroughPages, tc.skip);
        EXPECT_EQ(counters.writeThroughSkipped, tc.numPages - tc.skip);
        EXPECT_EQ(
            storage.getStatistics(remoteLevel, PoolGroupIndex{0}).free, remoteTotal - static_cast<SlotCount>(tc.skip));

        auto const waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (writeSubmits.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < waitDeadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_GT(writeSubmits.load(std::memory_order_acquire), 0);

        // Disable further write-through skips/noise by keeping write-through inactive for churn? No — churn evicts all
        // 8 pages GPU -> HOST, immediately dropping src's untracked HOST page(s) and reusing their exact HOST slots.
        // Because writeThroughToCold preserved writeFinishEvent before any std::move, even the exact failed page at
        // idx == tc.skip (and in the single-page cases, the ONLY page in the batch, with zero RetainedCopy entries!)
        // MUST keep churn blocked until releaseWrites is flipped.
        std::vector<TokenIdExt> churnTokens;
        for (int i = 0; i < 32; ++i)
        {
            churnTokens.emplace_back(TokenId{6000 + i});
        }
        TokenSpan const churnSpan{churnTokens.data(), static_cast<int>(churnTokens.size())};
        auto churn = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(churn->resume(churnStreamGuard.stream));
        ASSERT_TRUE(churn->resize(32));
        auto const churnIndices = churn->getBasePageIndices(lgId);
        ASSERT_EQ(churnIndices.size(), 8U);
        std::vector<uint8_t> const churnPattern(kPageBytes, 0x66U);
        for (size_t p = 0; p < 8; ++p)
        {
            CUdeviceptr const dstPtr = gpuBase + static_cast<size_t>(churnIndices[p]) * pageStride;
            ASSERT_EQ(
                cuMemcpyHtoDAsync(dstPtr, churnPattern.data(), kPageBytes, churnStreamGuard.stream), CUDA_SUCCESS);
        }
        ASSERT_EQ(cuStreamSynchronize(churnStreamGuard.stream), CUDA_SUCCESS);
        churn->commit(churnSpan);
        churn->close();

        storage.prepareFreeSlots(kHotLevel, gpuGoals);

        auto churnReader = manager->createKvCache({}, churnSpan, 1);
        ASSERT_TRUE(churnReader->resume(checkStreamGuard.stream));
        CUevent churnDoneEvent = nullptr;
        ASSERT_EQ(cuEventCreate(&churnDoneEvent, CU_EVENT_DISABLE_TIMING), CUDA_SUCCESS);
        auto destroyEvent = FuncGuard([&]() noexcept { static_cast<void>(cuEventDestroy(churnDoneEvent)); });
        ASSERT_EQ(cuEventRecord(churnDoneEvent, checkStreamGuard.stream), CUDA_SUCCESS);

        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        EXPECT_EQ(cuEventQuery(churnDoneEvent), CUDA_ERROR_NOT_READY);

        releaseWrites->store(true, std::memory_order_release);
        ASSERT_EQ(cuEventSynchronize(churnDoneEvent), CUDA_SUCCESS);
        storage.waitRemoteIoIdle();

        auto const readerIndices = churnReader->getBasePageIndices(lgId);
        ASSERT_EQ(readerIndices.size(), 8U);
        for (size_t p = 0; p < 8; ++p)
        {
            std::vector<uint8_t> actual(kPageBytes, 0);
            CUdeviceptr const srcPtr = gpuBase + static_cast<size_t>(readerIndices[p]) * pageStride;
            ASSERT_EQ(cuMemcpyDtoHAsync(actual.data(), srcPtr, kPageBytes, checkStreamGuard.stream), CUDA_SUCCESS);
            ASSERT_EQ(cuStreamSynchronize(checkStreamGuard.stream), CUDA_SUCCESS);
            EXPECT_EQ(actual, churnPattern) << "churn page " << p << " corrupted";
        }
        churnReader->close();
        manager->shutdown();
    }
}

class ThrowingQuiescedAttempt final : public RemoteTransferAttempt
{
public:
    enum class WaitBehavior
    {
        kReturnOk,
        kThrow,
        kPoisonAndThrow,
        kTimeoutUnderOom,
        kTimeoutUnderPersistentOom,
    };

    ThrowingQuiescedAttempt(std::shared_ptr<std::atomic<bool>> throwOnQuiesced,
        std::shared_ptr<std::atomic<bool>> quiescedValue, std::shared_ptr<std::atomic<bool>> destroyedFlag,
        WaitBehavior waitBehavior = WaitBehavior::kReturnOk)
        : mThrowOnQuiesced(std::move(throwOnQuiesced))
        , mQuiescedValue(std::move(quiescedValue))
        , mDestroyed(std::move(destroyedFlag))
        , mWaitBehavior(waitBehavior)
    {
    }

    ~ThrowingQuiescedAttempt() override
    {
        if (mDestroyed)
        {
            mDestroyed->store(true, std::memory_order_release);
        }
    }

    std::optional<RemoteTransferOutcome> poll() override
    {
        return RemoteTransferOutcome{};
    }

    bool quiesced() override
    {
        if (mThrowOnQuiesced->load(std::memory_order_acquire))
        {
            throw std::runtime_error("injected quiesced() failure");
        }
        return mQuiescedValue->load(std::memory_order_acquire);
    }

    std::optional<RemoteTransferOutcome> wait(int64_t /*timeoutMs*/) override
    {
        switch (mWaitBehavior)
        {
        case WaitBehavior::kReturnOk: return RemoteTransferOutcome{};
        case WaitBehavior::kThrow: throw std::runtime_error("injected sync wait() failure");
        case WaitBehavior::kPoisonAndThrow:
            Poison::set("KvCacheManagerV2RemoteIoPoolTest", "simulated poison during sync wait");
            throw std::runtime_error("injected sync wait() failure while poisoned");
        case WaitBehavior::kTimeoutUnderOom:
            // Fail the very next allocation right as runRemoteTransfer() enters its timeout failure path.
            gFailNextHostAllocs = 1;
            return std::nullopt;
        case WaitBehavior::kTimeoutUnderPersistentOom:
            // Fail every allocation after wait() times out so both recordFailure() logging and RemoteMemError
            // construction hit OOM, verifying no std::terminate and that mFailed + quarantine still hold.
            gFailAllHostAllocs = true;
            return std::nullopt;
        }
        return RemoteTransferOutcome{};
    }

private:
    std::shared_ptr<std::atomic<bool>> mThrowOnQuiesced;
    std::shared_ptr<std::atomic<bool>> mQuiescedValue;
    std::shared_ptr<std::atomic<bool>> mDestroyed;
    WaitBehavior mWaitBehavior{WaitBehavior::kReturnOk};
};

class BlockingDtorAttempt final : public RemoteTransferAttempt
{
public:
    BlockingDtorAttempt(
        std::shared_ptr<std::atomic<bool>> enteredDtor, std::shared_ptr<std::atomic<bool>> allowDtorExit)
        : mEnteredDtor(std::move(enteredDtor))
        , mAllowDtorExit(std::move(allowDtorExit))
    {
    }

    ~BlockingDtorAttempt() override
    {
        mEnteredDtor->store(true, std::memory_order_release);
        while (!mAllowDtorExit->load(std::memory_order_acquire))
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    std::optional<RemoteTransferOutcome> poll() override
    {
        return RemoteTransferOutcome{};
    }

    bool quiesced() override
    {
        return true;
    }

    std::optional<RemoteTransferOutcome> wait(int64_t /*timeoutMs*/) override
    {
        return RemoteTransferOutcome{};
    }

private:
    std::shared_ptr<std::atomic<bool>> mEnteredDtor;
    std::shared_ptr<std::atomic<bool>> mAllowDtorExit;
};

TEST(KvCacheManagerV2RemoteIoPoolTest, ThrowingQuiescedQuarantinesStagingClearsSuccessAndSurvivesReap)
{
    TempDir dir;
    CudaStreamGuard guard;
    StagingBufferManager stagingMgr(4ULL << 20U, StagingBufferMemory::kPinnedHost);

    auto throwOnQuiesced = std::make_shared<std::atomic<bool>>(true);
    auto quiescedValue = std::make_shared<std::atomic<bool>>(false);
    auto attemptDestroyed = std::make_shared<std::atomic<bool>>(false);

    auto client = makeFakeClient(dir,
        [&](bool, std::vector<RemoteIo> const&, size_t) -> std::unique_ptr<RemoteTransferAttempt>
        { return std::make_unique<ThrowingQuiescedAttempt>(throwOnQuiesced, quiescedValue, attemptDestroyed); });

    RemoteIoPool pool(1);
    RemoteIoTicket ticket;
    std::shared_ptr<AsyncRemoteStagingHandle> observedHandle;
    {
        auto handle = std::make_shared<AsyncRemoteStagingHandle>();
        observedHandle = handle;
        handle->staging = stagingMgr.tryAcquire(1ULL << 20U, 1ULL << 20U, 1ULL << 20U, 16, guard.stream);
        ASSERT_NE(handle->staging, nullptr);
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        ASSERT_EQ(pool.launch(*client, /*write=*/false, {RemoteIo{handle->staging->address(), 0U, 0U}}, 1ULL << 20U,
                      /*timeoutMs=*/5000, guard.stream, handle, &ticket),
            CUDA_SUCCESS);
        setupGuard.markNoPostTransferGpuUse();
    }
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    // Ticket must still publish cleanly (no stream deadlock), but report failure even though poll() returned ok().
    EXPECT_FALSE(pool.waitForResult(ticket).succeeded);
    pool.waitIdle();

    EXPECT_TRUE(client->failed());
    EXPECT_TRUE(observedHandle->quarantined.load(std::memory_order_acquire));
    EXPECT_FALSE(attemptDestroyed->load(std::memory_order_acquire));
    EXPECT_TRUE(pool.takeReapableStaging().empty());

    auto unquiesced = pool.takeUnquiescedTransfers();
    ASSERT_EQ(unquiesced.size(), 1U);
    EXPECT_FALSE(queryQuiescedSafe(*unquiesced.front().attempt));

    // Once quiesced() stops throwing and reports true, reaping destroys the attempt and frees the staging lease.
    throwOnQuiesced->store(false, std::memory_order_release);
    quiescedValue->store(true, std::memory_order_release);
    EXPECT_TRUE(queryQuiescedSafe(*unquiesced.front().attempt));
    unquiesced.front().asyncStaging->staging.reset();
    unquiesced.clear();
    EXPECT_TRUE(attemptDestroyed->load(std::memory_order_acquire));
    pool.drainAndStop();
}

TEST(KvCacheManagerV2RemoteIoPoolTest, BlockingAttemptDestructorStaysInsideActiveTasksDuringTryDrainAndStop)
{
    TempDir dir;
    CudaStreamGuard guard;

    auto enteredDtor = std::make_shared<std::atomic<bool>>(false);
    auto allowDtorExit = std::make_shared<std::atomic<bool>>(false);

    auto client = makeFakeClient(dir,
        [&](bool, std::vector<RemoteIo> const&, size_t) -> std::unique_ptr<RemoteTransferAttempt>
        { return std::make_unique<BlockingDtorAttempt>(enteredDtor, allowDtorExit); });

    RemoteIoPool pool(1);
    RemoteIoTicket ticket;
    std::vector<uint8_t> buf(4096, 0);
    ASSERT_EQ(pool.launch(*client, /*write=*/true, {RemoteIo{reinterpret_cast<MemAddress>(buf.data()), 0U, 0U}},
                  buf.size(), /*timeoutMs=*/5000, guard.stream, nullptr, &ticket),
        CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
    EXPECT_TRUE(pool.waitForResult(ticket).succeeded);

    auto const waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!enteredDtor->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < waitDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(enteredDtor->load(std::memory_order_acquire));

    // Because attempt.reset() runs before --mActiveTasks, tryDrainAndStop(50ms) MUST time out and return false
    // instead of blocking indefinitely in worker.join().
    auto const t0 = std::chrono::steady_clock::now();
    EXPECT_FALSE(pool.tryDrainAndStop(std::chrono::milliseconds(50)));
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 1000);

    allowDtorExit->store(true, std::memory_order_release);
    EXPECT_TRUE(pool.tryDrainAndStop(std::chrono::seconds(5)));
}

TEST(KvCacheManagerV2RemoteIoPoolTest, PrepareHelperThreadFailureFailsClosedBeforeSubmit)
{
    TempDir dir;
    CudaStreamGuard guard;
    StagingBufferManager stagingMgr(4ULL << 20U, StagingBufferMemory::kPinnedHost);

    std::atomic<int> submitCalls{0};
    RemoteMemOptions opts;
    opts.directory = dir.path.string();
    RemoteTransferConfig tcfg;
    tcfg.transport = RemoteTransport::kNixl;
    auto ownedDir = openRendezvousDirectory(opts.directory);
    auto client = makeShared<RemoteMemClient>("fake-client", opts, std::move(ownedDir), tcfg,
        std::make_unique<FakeRemoteTransferBackend>(
            [&](bool, std::vector<RemoteIo> const&, size_t) -> std::unique_ptr<RemoteTransferAttempt>
            {
                submitCalls.fetch_add(1, std::memory_order_relaxed);
                return std::make_unique<ImmediateAttempt>();
            },
            /*destroyedFlag=*/nullptr,
            [](tensorrt_llm::common::Logger::ThreadInitConfig const&)
            { throw RemoteMemError("injected helper logger init failure"); }));

    RemoteIoPool pool(1);
    RemoteIoTicket ticket;
    auto handle = std::make_shared<AsyncRemoteStagingHandle>();
    {
        handle->staging = stagingMgr.tryAcquire(1ULL << 20U, 1ULL << 20U, 1ULL << 20U, 16, guard.stream);
        ASSERT_NE(handle->staging, nullptr);
        AsyncStagingSetupGuard setupGuard(handle, guard.stream);
        ASSERT_EQ(pool.launch(*client, /*write=*/true, {RemoteIo{handle->staging->address(), 0U, 0U}}, 1ULL << 20U,
                      /*timeoutMs=*/5000, guard.stream, handle, &ticket),
            CUDA_SUCCESS);
        setupGuard.markNoPostTransferGpuUse();

        // Keep the setup guard alive until the worker releases its owner.
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        pool.waitIdle();
        EXPECT_EQ(handle->activeOwners.load(std::memory_order_acquire), 1U);
        EXPECT_NE(handle->staging, nullptr);
    }

    EXPECT_FALSE(pool.waitForResult(ticket).succeeded);
    EXPECT_EQ(submitCalls.load(std::memory_order_relaxed), 0);
    EXPECT_TRUE(client->failed());
    EXPECT_TRUE(pool.takeUnquiescedTransfers().empty());
    EXPECT_TRUE(pool.takeReapableStaging().empty());
    EXPECT_EQ(handle->activeOwners.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(handle->staging, nullptr);
    auto const bytes = stagingMgr.totalSize();
    EXPECT_NE(stagingMgr.tryAcquire(bytes, bytes, bytes, 16, std::nullopt), nullptr);
    pool.drainAndStop();
}

TEST(KvCacheManagerV2RemoteIoPoolTest, PoisonedTeardownWithBlockedWorkerLeaksClientsSafely)
{
    TempDir dir;
    publishFakeDonor(dir, "d0", 16ULL << 20U, 2U);
    CudaStreamGuard guard;

    auto backendDestroyed = std::make_shared<std::atomic<bool>>(false);
    auto enteredSubmit = std::make_shared<std::atomic<bool>>(false);
    auto releaseSubmit = std::make_shared<std::atomic<bool>>(false);
    auto exitedSubmit = std::make_shared<std::atomic<bool>>(false);
    auto observedAliveAfterTeardown = std::make_shared<std::atomic<bool>>(false);

    {
        ScopedRemoteTransferBackendFactoryForTesting factory(
            [backendDestroyed, enteredSubmit, releaseSubmit, exitedSubmit, observedAliveAfterTeardown](
                RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [backendDestroyed, enteredSubmit, releaseSubmit, exitedSubmit, observedAliveAfterTeardown](
                        bool, std::vector<RemoteIo> const&, size_t) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        enteredSubmit->store(true, std::memory_order_release);
                        while (!releaseSubmit->load(std::memory_order_acquire))
                        {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        observedAliveAfterTeardown->store(
                            !backendDestroyed->load(std::memory_order_acquire), std::memory_order_release);
                        exitedSubmit->store(true, std::memory_order_release);
                        return std::make_unique<ImmediateAttempt>();
                    },
                    backendDestroyed);
            });

        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        constexpr size_t kPageBytes = 512ULL << 10U;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{4ULL << 20U});
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 16ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 1;
        remoteCfg.stagingBufferBytes = 4ULL << 20U;
        config.cacheTiers.emplace_back(remoteCfg);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", static_cast<int>(kPageBytes), std::nullopt});
        config.layers.emplace_back(std::move(layer));

        auto manager = std::make_shared<KvCacheManager>(config);
        auto& storage = manager->storage();
        storage.setPoisonTeardownTimeoutForTesting(std::chrono::milliseconds(80));

        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < 4; ++i)
        {
            tokens.emplace_back(TokenId{7100 + i});
        }
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
        auto kv = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(kv->resume(guard.stream));
        ASSERT_TRUE(kv->resize(4));
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        kv->commit(span);
        kv->close();

        TypedVec<PoolGroupIndex, SlotCount> gpuGoals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < gpuGoals.size(); ++pg)
        {
            gpuGoals[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, gpuGoals);

        auto const enterDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!enteredSubmit->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < enterDeadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(enteredSubmit->load(std::memory_order_acquire));

        // Poison and destroy manager while the worker thread is blocked inside client->submit().
        // Teardown must return promptly after mPoisonTeardownTimeout AND leak the client/backend/staging
        // without allocating or destroying them while the leaked worker holds RemoteMemClient*.
        Poison::set("KvCacheManagerV2RemoteIoPoolTest", "simulated poison with blocked submit worker");
        auto const t0 = std::chrono::steady_clock::now();
        manager.reset();
        auto const elapsedMs
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        EXPECT_LT(elapsedMs, 1500);
        EXPECT_FALSE(backendDestroyed->load(std::memory_order_acquire));
    }

    // Now unblock the leaked worker and confirm it exits cleanly against the still-alive leaked client/backend.
    releaseSubmit->store(true, std::memory_order_release);
    auto const exitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!exitedSubmit->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < exitDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(exitedSubmit->load(std::memory_order_acquire));
    EXPECT_TRUE(observedAliveAfterTeardown->load(std::memory_order_acquire));
    EXPECT_FALSE(backendDestroyed->load(std::memory_order_acquire));

    auto const cleared = takePoison();
    EXPECT_TRUE(cleared.has_value());
    EXPECT_FALSE(Poison::poisoned());
}

TEST(KvCacheManagerV2RemoteIoPoolTest, SyncRunRemoteTransferQuarantinesStagingOnWaitExceptionAndUnquiescedSuccess)
{
    using WaitBehavior = ThrowingQuiescedAttempt::WaitBehavior;

    struct Case
    {
        WaitBehavior waitBehavior;
        bool throwOnQuiesced;
        char const* label;
        bool background = false;
    };

    Case const cases[] = {
        {WaitBehavior::kPoisonAndThrow, false, "poison_during_background_read", true},
        {WaitBehavior::kThrow, false, "wait_throws_while_unquiesced"},
        {WaitBehavior::kPoisonAndThrow, false, "wait_poisons_and_throws_while_unquiesced"},
        {WaitBehavior::kTimeoutUnderOom, false, "wait_timeout_unquiesced_under_oom"},
        {WaitBehavior::kTimeoutUnderPersistentOom, false, "wait_timeout_unquiesced_under_persistent_oom"},
        {WaitBehavior::kReturnOk, false, "wait_ok_but_unquiesced"},
        {WaitBehavior::kReturnOk, true, "wait_ok_but_quiesced_throws"},
    };

    for (auto const& tc : cases)
    {
        SCOPED_TRACE(tc.label);
        TempDir dir;
        publishFakeDonor(dir, "d0", 16ULL << 20U, 2U);
        CudaStreamGuard guard;

        std::vector<uint8_t> remoteMem(16ULL << 20U, 0);
        auto throwOnQuiesced = std::make_shared<std::atomic<bool>>(tc.throwOnQuiesced);
        auto quiescedValue = std::make_shared<std::atomic<bool>>(false);
        auto readAttemptDestroyed = std::make_shared<std::atomic<bool>>(false);

        ScopedRemoteTransferBackendFactoryForTesting factory(
            [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
            {
                return std::make_unique<FakeRemoteTransferBackend>(
                    [&](bool write, std::vector<RemoteIo> const& ios,
                        size_t bytes) -> std::unique_ptr<RemoteTransferAttempt>
                    {
                        if (write)
                        {
                            for (auto const& io : ios)
                            {
                                std::memcpy(
                                    remoteMem.data() + io.remoteAddr, reinterpret_cast<uint8_t*>(io.local), bytes);
                            }
                            return std::make_unique<ImmediateAttempt>();
                        }
                        return std::make_unique<ThrowingQuiescedAttempt>(
                            throwOnQuiesced, quiescedValue, readAttemptDestroyed, tc.waitBehavior);
                    });
            });

        KVCacheManagerConfig config;
        config.tokensPerBlock = 4;
        constexpr size_t kPageBytes = 512ULL << 10U;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{4ULL << 20U});
        RemoteCacheTierConfig remoteCfg;
        remoteCfg.quota = 16ULL << 20U;
        remoteCfg.path = dir.path.string();
        remoteCfg.transfer.transport = RemoteTransport::kNixl;
        remoteCfg.numIoThreads = 0; // Synchronous runRemoteTransfer() path.
        remoteCfg.stagingBufferBytes = 4ULL << 20U;
        config.cacheTiers.emplace_back(remoteCfg);
        AttentionLayerConfig layer;
        layer.layerId = 0;
        layer.buffers.push_back(BufferConfig{"key", static_cast<int>(kPageBytes), std::nullopt});
        config.layers.emplace_back(std::move(layer));

        auto manager = std::make_shared<KvCacheManager>(config);
        auto& storage = manager->storage();

        std::vector<TokenIdExt> tokens;
        for (int i = 0; i < 4; ++i)
        {
            tokens.emplace_back(TokenId{7200 + i});
        }
        TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
        auto writer = manager->createKvCache({}, {}, 1);
        ASSERT_TRUE(writer->resume(guard.stream));
        ASSERT_TRUE(writer->resize(4));
        ASSERT_EQ(cuStreamSynchronize(guard.stream), CUDA_SUCCESS);
        writer->commit(span);
        writer->close();
        writer.reset();

        // Evict GPU -> REMOTE synchronously (succeeds).
        TypedVec<PoolGroupIndex, SlotCount> gpuGoals(storage.numPoolGroups(kHotLevel), SlotCount{0});
        for (PoolGroupIndex pg{0}; pg < gpuGoals.size(); ++pg)
        {
            gpuGoals[pg] = storage.getStatistics(kHotLevel, pg).total;
        }
        storage.prepareFreeSlots(kHotLevel, gpuGoals);

        if (tc.background)
        {
            BackgroundPrefetch progress;
            EXPECT_THROW(manager->prefetchReuse({}, span, kHotLevel, false, std::nullopt, &progress), RemoteMemError);
            EXPECT_FALSE(progress.read.expired());
            // Progress can outlive the allocator but must not retain its pages or staging lease.
            EXPECT_TRUE(Poison::poisoned());
            EXPECT_EQ(storage.reapQuiescedRemoteTransfers(), 0U);
            manager.reset();
            EXPECT_TRUE(progress.read.expired());
            EXPECT_EQ(PoisonHold::count(), 0U);
            EXPECT_FALSE(readAttemptDestroyed->load(std::memory_order_acquire));
            EXPECT_TRUE(takePoison().has_value());
            continue;
        }

        // Restore REMOTE -> GPU synchronously: runRemoteTransfer() MUST throw RemoteMemError (or std::bad_alloc under
        // persistent OOM, never returning normally with a moved-from staging unique_ptr), mark the remote level failed
        // before any heap allocation, and preserve attempt + staging in mUnquiescedRemoteTransfers even when KVCM2
        // becomes poisoned during wait().
        auto reader = manager->createKvCache({}, span, 1);
        auto disarmAllocFault = FuncGuard(
            []() noexcept
            {
                gFailNextHostAllocs = 0;
                gFailAllHostAllocs = false;
            });
        if (tc.waitBehavior == WaitBehavior::kTimeoutUnderPersistentOom)
        {
            bool caughtBadAlloc = false;
            try
            {
                static_cast<void>(reader->resume(guard.stream));
            }
            catch (std::bad_alloc const&)
            {
                disarmAllocFault.run();
                caughtBadAlloc = true;
            }
            disarmAllocFault.run();
            EXPECT_TRUE(caughtBadAlloc);
        }
        else
        {
            EXPECT_THROW(static_cast<void>(reader->resume(guard.stream)), RemoteMemError);
            if (tc.waitBehavior == WaitBehavior::kTimeoutUnderOom)
            {
                // Confirm the injected allocation failure fired inside recordFailure() AFTER mFailed was flipped.
                EXPECT_EQ(gFailNextHostAllocs, 0);
            }
            disarmAllocFault.run();
        }

        EXPECT_TRUE(storage.anyRemoteLevelFailed());
        EXPECT_FALSE(readAttemptDestroyed->load(std::memory_order_acquire));
        EXPECT_EQ(storage.reapQuiescedRemoteTransfers(), 1U);

        if (tc.waitBehavior == WaitBehavior::kPoisonAndThrow
            || (tc.waitBehavior == WaitBehavior::kTimeoutUnderPersistentOom && Poison::poisoned()))
        {
            // Destroy manager while still poisoned and unquiesced: ~StorageManager() must observe the quarantined
            // transfer and leak attempt + staging + client safely instead of destroying them.
            EXPECT_TRUE(Poison::poisoned());
            reader.reset();
            manager.reset();
            ASSERT_EQ(PoisonHold::count(), 0U);
            EXPECT_FALSE(readAttemptDestroyed->load(std::memory_order_acquire));
            auto const cleared = takePoison();
            EXPECT_TRUE(cleared.has_value());
            EXPECT_FALSE(Poison::poisoned());
            continue;
        }

        // Once the transfer quiesces, reaping destroys the attempt and returns the staging lease cleanly.
        throwOnQuiesced->store(false, std::memory_order_release);
        quiescedValue->store(true, std::memory_order_release);
        EXPECT_EQ(storage.reapQuiescedRemoteTransfers(), 0U);
        EXPECT_TRUE(readAttemptDestroyed->load(std::memory_order_acquire));

        reader->close();
        manager->shutdown();
    }
}

TEST(KvCacheManagerV2RemoteIoPoolTest, AbandonedRemoteMemClientDestructionSurvivesPersistentOom)
{
    TempDir dir;
    publishFakeDonor(dir, "d0", 4ULL << 20U, 1U);

    auto backendDestroyed = std::make_shared<std::atomic<bool>>(false);

    class TrackedBackend final : public RemoteTransferBackend
    {
    public:
        explicit TrackedBackend(std::shared_ptr<std::atomic<bool>> destroyed)
            : mDestroyed(std::move(destroyed))
        {
        }

        ~TrackedBackend() override
        {
            mDestroyed->store(true, std::memory_order_release);
        }

        char const* kind() const noexcept override
        {
            return "nixl";
        }

        char const* payloadSuffix() const noexcept override
        {
            return "desc";
        }

        bool streamOrdered() const noexcept override
        {
            return false;
        }

        bool acceptPayload(RemoteDonor const&) const override
        {
            return true;
        }

        uint64_t attachChunk(RemoteDonor& donor, size_t chunk) override
        {
            return donor.chunks[chunk].first;
        }

        void registerLocal(MemAddress, size_t) override {}

        void deregisterLocal(MemAddress, size_t) noexcept override {}

        std::unique_ptr<RemoteTransferAttempt> submit(
            bool, std::vector<RemoteDonor> const&, std::vector<RemoteIo> const&, size_t, CUstream) override
        {
            return std::make_unique<ImmediateAttempt>();
        }

        void drain() noexcept override {}

    private:
        std::shared_ptr<std::atomic<bool>> mDestroyed;
    };

    ScopedRemoteTransferBackendFactoryForTesting factory(
        [&](RemoteTransferConfig const&, std::string const&) -> std::unique_ptr<RemoteTransferBackend>
        { return std::make_unique<TrackedBackend>(backendDestroyed); });

    RemoteMemOptions opts;
    opts.directory = dir.path.string();
    opts.expectedDonors = 1;
    opts.waitTimeoutMs = 5000;
    RemoteTransferConfig xferCfg;
    xferCfg.transport = RemoteTransport::kNixl;
    xferCfg.timeoutMs = 5000;

    SharedPtr<RemoteMemClient> client = makeRemoteMemClient(opts, xferCfg);
    RemoteChunk const chunk = client->acquireChunk(1ULL << 20U);
    (void) chunk;
    EXPECT_TRUE(std::filesystem::exists(dir.path / "claim.d0.0"));

    // Abandon the client and destroy the final owning reference while warnings are enabled and every host allocation
    // fails: ~RemoteMemClient() must release (leak) mBackend, keep its claim file, and contain any OOM from
    // TLLM_LOG_WARNING without invoking std::terminate().
    client->abandon();
    auto* const logger = tensorrt_llm::common::Logger::getLogger();
    auto const prevLogLevel = logger->getLevel();
    auto restoreLogLevel = FuncGuard([logger, prevLogLevel]() noexcept { logger->setLevel(prevLogLevel); });
    logger->setLevel(tensorrt_llm::common::Logger::WARNING);
    gInjectedAllocFailures = 0;
    {
        auto disarm = FuncGuard([]() noexcept { gFailAllHostAllocs = false; });
        gFailAllHostAllocs = true;
        client.reset();
    }
    restoreLogLevel.run();

    EXPECT_GT(gInjectedAllocFailures, 0U);
    EXPECT_FALSE(backendDestroyed->load(std::memory_order_acquire));
    EXPECT_TRUE(std::filesystem::exists(dir.path / "claim.d0.0"));
}

} // namespace
