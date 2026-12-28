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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/introspection.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/hostMem.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/utils/poison.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

class ScopedEnv
{
public:
    ScopedEnv(char const* name, std::optional<std::string> value)
        : mName(name)
    {
        if (char const* oldValue = std::getenv(name); oldValue != nullptr)
        {
            mOldValue = oldValue;
        }
        if (value.has_value())
        {
            if (::setenv(name, value->c_str(), /*overwrite=*/1) != 0)
            {
                throw std::system_error(errno, std::generic_category(), "setenv failed");
            }
        }
        else if (::unsetenv(name) != 0)
        {
            throw std::system_error(errno, std::generic_category(), "unsetenv failed");
        }
    }

    ~ScopedEnv()
    {
        if (mOldValue.has_value())
        {
            ::setenv(mName.c_str(), mOldValue->c_str(), /*overwrite=*/1);
        }
        else
        {
            ::unsetenv(mName.c_str());
        }
    }

private:
    std::string mName;
    std::optional<std::string> mOldValue;
};

int gMadviseErrno = 0;
int gCapturedAdvice = 0;
int gMemsetCalls = 0;

int captureMadvise(void*, size_t, int advice)
{
    gCapturedAdvice = advice;
    return 0;
}

int failMadvise(void*, size_t, int)
{
    errno = gMadviseErrno;
    return -1;
}

void* countMemset(void* ptr, int value, size_t size)
{
    ++gMemsetCalls;
    return std::memset(ptr, value, size);
}

TEST(KvCacheManagerV2HostMemTest, SelectsConfiguredPageMode)
{
    hostMadvisePageMode(MemAddress{1}, HostMem::sizeGranularity(), true, captureMadvise);
    EXPECT_EQ(gCapturedAdvice, MADV_HUGEPAGE);
    hostMadvisePageMode(MemAddress{1}, HostMem::sizeGranularity(), false, captureMadvise);
    EXPECT_EQ(gCapturedAdvice, MADV_NOHUGEPAGE);

    {
        ScopedEnv defaultThp("TLLM_KV_CACHE_MANAGER_V2_THP", std::nullopt);
        EXPECT_TRUE(hostUseThp(true));
        EXPECT_FALSE(hostUseThp(false));
    }
    {
        ScopedEnv enableThp("TLLM_KV_CACHE_MANAGER_V2_THP", "1");
        EXPECT_TRUE(hostUseThp(true));
        EXPECT_TRUE(hostUseThp(false));
    }
    {
        ScopedEnv disableThp("TLLM_KV_CACHE_MANAGER_V2_THP", "0");
        EXPECT_FALSE(hostUseThp(true));
        EXPECT_FALSE(hostUseThp(false));
    }
}

class PrefaultFallbackTest : public testing::TestWithParam<int>
{
};

TEST_P(PrefaultFallbackTest, TouchesMemory)
{
    std::vector<unsigned char> data(HostMem::sizeGranularity(), 0xFF);
    gMadviseErrno = GetParam();
    gMemsetCalls = 0;
    hostPrefaultChunk(reinterpret_cast<MemAddress>(data.data()), data.size(), failMadvise, countMemset);
    EXPECT_EQ(gMemsetCalls, 1);
    EXPECT_TRUE(std::all_of(data.begin(), data.end(), [](unsigned char value) { return value == 0; }));
}

INSTANTIATE_TEST_SUITE_P(UnsupportedPopulateWrite, PrefaultFallbackTest, testing::Values(EINVAL, ENOSYS));

TEST(KvCacheManagerV2HostMemTest, ConvertsPrefaultEnomem)
{
    std::vector<unsigned char> data(HostMem::sizeGranularity());
    gMadviseErrno = ENOMEM;
    EXPECT_THROW(hostPrefaultChunk(reinterpret_cast<MemAddress>(data.data()), data.size(), failMadvise, countMemset),
        HostOOMError);
}

TEST(KvCacheManagerV2HostMemTest, PropagatesOtherPrefaultErrors)
{
    std::vector<unsigned char> data(HostMem::sizeGranularity());
    gMadviseErrno = EIO;
    try
    {
        hostPrefaultChunk(reinterpret_cast<MemAddress>(data.data()), data.size(), failMadvise, countMemset);
        FAIL() << "Expected std::system_error";
    }
    catch (std::system_error const& error)
    {
        EXPECT_EQ(error.code().value(), EIO);
    }
}

class HostMemPageModeTest : public testing::TestWithParam<char const*>
{
};

TEST_P(HostMemPageModeTest, AllocatesAndResizes)
{
    ScopedEnv thp("TLLM_KV_CACHE_MANAGER_V2_THP", std::string(GetParam()));
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    HostMem memory(4 * HostMem::sizeGranularity(), HostMem::sizeGranularity());
    EXPECT_NE(memory.address(), 0);
    EXPECT_EQ(memory.size(), HostMem::sizeGranularity());
    memory.resize(2 * HostMem::sizeGranularity());
    EXPECT_EQ(memory.size(), 2 * HostMem::sizeGranularity());
    auto const address = memory.address();
    for (int cycle = 0; cycle < 2; ++cycle)
    {
        memory.resize(0);
        EXPECT_EQ(memory.address(), address);
        EXPECT_EQ(memory.size(), 0);
        EXPECT_EQ(memory.vmSize(), 4 * HostMem::sizeGranularity());
        memory.resize(HostMem::sizeGranularity());
        EXPECT_EQ(memory.address(), address);
        EXPECT_EQ(memory.size(), HostMem::sizeGranularity());
        cudaPointerAttributes attributes{};
        ASSERT_EQ(cudaPointerGetAttributes(&attributes, reinterpret_cast<void*>(memory.address())), cudaSuccess);
        EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
    }
}

INSTANTIATE_TEST_SUITE_P(ThpModes, HostMemPageModeTest, testing::Values("0", "1"));

TEST(KvCacheManagerV2HostMemTest, AllocationSupportsGpuRoundTrip)
{
    ScopedEnv thp("TLLM_KV_CACHE_MANAGER_V2_THP", "1");
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

    constexpr size_t kSize = 4 << 20;
    HostMem memory(kSize);
    std::memset(reinterpret_cast<void*>(memory.address()), 0x5A, kSize);

    void* devicePtr = nullptr;
    ASSERT_EQ(cudaMalloc(&devicePtr, kSize), cudaSuccess);
    // A copy at a time, because the backing registers the range unit by unit and
    // the driver rejects one that straddles two registrations.
    size_t const unit = HostMem::sizeGranularity();
    for (size_t offset = 0; offset < kSize; offset += unit)
    {
        ASSERT_EQ(cudaMemcpy(static_cast<unsigned char*>(devicePtr) + offset,
                      reinterpret_cast<void*>(memory.address() + offset), unit, cudaMemcpyHostToDevice),
            cudaSuccess)
            << "offset " << offset;
    }
    std::memset(reinterpret_cast<void*>(memory.address()), 0, kSize);
    for (size_t offset = 0; offset < kSize; offset += unit)
    {
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(memory.address() + offset),
                      static_cast<unsigned char const*>(devicePtr) + offset, unit, cudaMemcpyDeviceToHost),
            cudaSuccess)
            << "offset " << offset;
    }

    auto const* bytes = reinterpret_cast<unsigned char const*>(memory.address());
    EXPECT_TRUE(std::all_of(bytes, bytes + kSize, [](unsigned char value) { return value == 0x5A; }));
    EXPECT_EQ(cudaFree(devicePtr), cudaSuccess);
}

//! A poisoned KVCM2 skips HostMem's cleanup, but the fill worker must still be
//! joined: destroying a joinable std::thread terminates the process.
TEST(KvCacheManagerV2HostMemTest, DestructionAfterPoisonDoesNotTerminate)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    {
        HostMem memory(HostMem::sizeGranularity());
        Poison::set("DestructionAfterPoisonDoesNotTerminate", "simulated invariant violation");
        ASSERT_TRUE(Poison::poisoned());
    }
    EXPECT_TRUE(takePoison().has_value());
}

//! Small pinned buffers, such as batch metadata staging, request arbitrary byte
//! counts through the single-size constructor.
TEST(KvCacheManagerV2HostMemTest, SingleSizeConstructorRoundsUpToAlignment)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    for (size_t const requested : {size_t{8}, HostMem::sizeGranularity() + 12})
    {
        HostMem memory(requested);
        size_t const expected
            = (requested + HostMem::sizeGranularity() - 1) / HostMem::sizeGranularity() * HostMem::sizeGranularity();
        EXPECT_EQ(memory.size(), expected);
        std::memset(reinterpret_cast<void*>(memory.address()), 0xA5, memory.size());
    }
}

//! Growing the host tier must not drop what it already holds, and must not move
//! it: the pool contains live KV pages and hands out pointers derived from the
//! base address.
TEST(KvCacheManagerV2HostMemTest, ResizeGrowPreservesContentsAndAddress)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kMax = 64 << 20;
    constexpr size_t kInitial = 8 << 20;
    constexpr size_t kGrown = 24 << 20;

    HostMem memory(kMax, kInitial);
    MemAddress const base = memory.address();
    auto* bytes = reinterpret_cast<unsigned char*>(base);
    for (size_t i = 0; i < kInitial; ++i)
    {
        bytes[i] = static_cast<unsigned char>(i & 0xFF);
    }

    memory.resize(kGrown);
    EXPECT_EQ(memory.size(), kGrown);
    ASSERT_EQ(memory.address(), base) << "resize moved the base address";

    for (size_t i = 0; i < kInitial; ++i)
    {
        ASSERT_EQ(bytes[i], static_cast<unsigned char>(i & 0xFF)) << "byte " << i << " lost by resize";
    }

    // The added tail is committed and writable.
    auto* tail = bytes + kInitial;
    std::memset(tail, 0xC3, kGrown - kInitial);
    EXPECT_TRUE(std::all_of(tail, tail + (kGrown - kInitial), [](unsigned char v) { return v == 0xC3; }));
}

//! One unit for every host tier, whatever its quota. madvise and mprotect take any
//! page-aligned range, so nothing about a larger tier asks for a larger unit -- unlike
//! the device tier, where the unit is also the mapping granularity.
TEST(KvCacheManagerV2HostMemTest, HostGranularityDoesNotFollowTierSize)
{
    EXPECT_EQ(tierAllocationGranularity(CacheTier::HOST_MEM, 256 << 20), HostMem::sizeGranularity());
    EXPECT_EQ(tierAllocationGranularity(CacheTier::HOST_MEM, size_t{4} << 30), HostMem::sizeGranularity());
    EXPECT_EQ(tierAllocationGranularity(CacheTier::HOST_MEM, size_t{1} << 40), HostMem::sizeGranularity());
    // The device tier does follow it: there the unit is what a mapping costs.
    EXPECT_GT(tierAllocationGranularity(CacheTier::GPU_MEM, size_t{1} << 40), HostMem::sizeGranularity());
}

TEST(KvCacheManagerV2HostMemTest, ResizeBeyondReservationIsRejected)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kMax = 16 << 20;
    HostMem memory(kMax, size_t{4} << 20);
    MemAddress const base = memory.address();

    EXPECT_EQ(memory.vmSize(), kMax);
    EXPECT_NO_THROW(memory.resize(kMax));
    EXPECT_THROW(memory.resize(kMax + HostMem::sizeGranularity()), std::exception);

    // The rejected resize left the object usable and unmoved.
    EXPECT_EQ(memory.address(), base);
    EXPECT_EQ(memory.size(), kMax);
}

//! Shrinking then regrowing stays inside the same reservation, so the address
//! survives a full cycle.
TEST(KvCacheManagerV2HostMemTest, AddressSurvivesShrinkAndRegrow)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kMax = 64 << 20;
    HostMem memory(kMax, size_t{32} << 20);
    MemAddress const base = memory.address();

    memory.resize(8 << 20);
    EXPECT_EQ(memory.address(), base);
    memory.resize(48 << 20);
    EXPECT_EQ(memory.address(), base);

    auto* bytes = reinterpret_cast<unsigned char*>(memory.address());
    std::memset(bytes, 0x2B, 48 << 20);
    EXPECT_TRUE(std::all_of(bytes, bytes + (48 << 20), [](unsigned char v) { return v == 0x2B; }));
}

TEST(KvCacheManagerV2HostMemTest, ResizeShrinkKeepsRetainedContents)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kInitial = 24 << 20;
    constexpr size_t kShrunk = 8 << 20;

    HostMem memory(kInitial);
    auto* bytes = reinterpret_cast<unsigned char*>(memory.address());
    std::memset(bytes, 0x7E, kInitial);

    memory.resize(kShrunk);
    EXPECT_EQ(memory.size(), kShrunk);

    auto const* retained = reinterpret_cast<unsigned char const*>(memory.address());
    EXPECT_TRUE(std::all_of(retained, retained + kShrunk, [](unsigned char v) { return v == 0x7E; }));
}

//! With waitForFill disabled the constructor returns before the range is
//! committed, and waitUsable is what makes a given offset safe to touch.
TEST(KvCacheManagerV2HostMemTest, DeferredFillIsUsableAfterWaitUsable)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Large enough to span several fill chunks, so the wait is not trivially
    // satisfied by the first commit.
    constexpr size_t kSize = size_t{3} * (512 << 20);

    HostMem memory(kSize, kSize, HostMemBackingOptions{}, /*waitForFill=*/false);
    ASSERT_NE(memory.address(), 0U);

    // Walk the range in ascending order, exactly as the slot allocator does.
    auto* bytes = reinterpret_cast<unsigned char*>(memory.address());
    for (size_t offset = 0; offset < kSize; offset += (64 << 20))
    {
        memory.waitUsable(offset + (64 << 20));
        bytes[offset] = static_cast<unsigned char>((offset >> 20) & 0xFF);
    }

    memory.waitUsable(kSize);
    for (size_t offset = 0; offset < kSize; offset += (64 << 20))
    {
        ASSERT_EQ(bytes[offset], static_cast<unsigned char>((offset >> 20) & 0xFF)) << "offset " << offset;
    }
}

//! waitUsable must be safe to call from many threads at once, and must stay
//! correct when the fill has already finished before the first call.
TEST(KvCacheManagerV2HostMemTest, ConcurrentWaitUsableFromManyThreads)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr size_t kSize = 64 << 20;
    constexpr int kThreads = 16;

    HostMem memory(kSize, kSize, HostMemBackingOptions{}, /*waitForFill=*/false);
    std::atomic<int> done{0};

    std::vector<std::thread> waiters;
    waiters.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        waiters.emplace_back(
            [&memory, &done, i]
            {
                memory.waitUsable(kSize);
                // Each waiter writes its own byte. waitUsable orders a waiter
                // against the fill worker but not against the other waiters, so
                // sharing one byte would be a data race even writing equal
                // values, and would say nothing about the rest of the range.
                *reinterpret_cast<unsigned char*>(memory.address() + kSize - 1 - i) = static_cast<unsigned char>(i);
                done.fetch_add(1, std::memory_order_relaxed);
            });
    }
    for (auto& waiter : waiters)
    {
        waiter.join();
    }
    EXPECT_EQ(done.load(), kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        EXPECT_EQ(
            *reinterpret_cast<unsigned char const*>(memory.address() + kSize - 1 - i), static_cast<unsigned char>(i))
            << "byte written by waiter " << i << " did not survive";
    }
}

//! Data written to the start of a deferred initial fill as soon as it is usable
//! must survive the helpers still populating the rest of it.
TEST(KvCacheManagerV2HostMemTest, DeferredParallelFillKeepsEarlyWrites)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // A fill advances the watermark one commit step at a time.
    size_t const kChunk = HostMemBacking::commitChunkSize();
    size_t const kSize = 4 * kChunk;

    HostMem memory(kSize, kSize, HostMemBackingOptions{}, /*waitForFill=*/false);
    auto* bytes = reinterpret_cast<unsigned char*>(memory.address());
    auto const pattern
        = [](size_t offset) { return static_cast<unsigned char>((offset / HostMem::sizeGranularity()) * 5 + 3); };
    for (size_t chunkEnd = kChunk; chunkEnd <= kSize; chunkEnd += kChunk)
    {
        memory.waitUsable(chunkEnd);
        for (size_t offset = chunkEnd - kChunk; offset < chunkEnd; offset += HostMem::sizeGranularity())
        {
            bytes[offset] = pattern(offset);
        }
    }

    memory.waitUsable(kSize);
    for (size_t offset = 0; offset < kSize; offset += HostMem::sizeGranularity())
    {
        ASSERT_EQ(bytes[offset], pattern(offset)) << "byte at " << offset << " lost during the fill";
    }
}

//! The initial fill is populated by helper threads ahead of the commits; a grow
//! is not. Either way every unit must end up registered, and the contents below
//! the old size must survive a grow from inside a fill chunk.
TEST(KvCacheManagerV2HostMemTest, ParallelInitialFillThenGrow)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    size_t const kChunk = HostMemBacking::commitChunkSize();
    size_t const kInitial = 2 * kChunk + kChunk / 2;
    size_t const kGrown = 4 * kChunk + kChunk / 4;

    HostMem memory(kGrown, kInitial);
    auto* bytes = reinterpret_cast<unsigned char*>(memory.address());
    for (size_t offset = 0; offset < kInitial; offset += HostMem::sizeGranularity())
    {
        bytes[offset] = static_cast<unsigned char>((offset / HostMem::sizeGranularity()) * 7 + 1);
    }

    memory.resize(kGrown);
    for (size_t offset = 0; offset < kGrown; offset += HostMem::sizeGranularity())
    {
        if (offset < kInitial)
        {
            ASSERT_EQ(bytes[offset], static_cast<unsigned char>((offset / HostMem::sizeGranularity()) * 7 + 1))
                << "byte at " << offset << " lost by the grow";
        }
        else
        {
            bytes[offset] = 0x5A;
        }
        unsigned int flags = 0;
        ASSERT_EQ(cudaHostGetFlags(&flags, bytes + offset), cudaSuccess) << "unit at " << offset << " not registered";
    }
}

KVCacheManagerConfig makeSparseHostBackingTestConfig(
    size_t gpuQuota = size_t{16} << 20, bool includeColdHostTier = true)
{
    KVCacheManagerConfig config;
    config.tokensPerBlock = 32;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{.quota = gpuQuota});
    if (includeColdHostTier)
    {
        config.cacheTiers.emplace_back(HostCacheTierConfig{.quota = size_t{16} << 20});
    }
    config.hostSparsePoolQuota = size_t{64} << 20;

    AttentionLayerConfig layer;
    layer.layerId = 0;
    layer.buffers.push_back(BufferConfig{.role = "indexer", .size = 128 * 1024, .isSparse = false});
    layer.buffers.push_back(BufferConfig{.role = "key", .size = 388 * 1024, .isSparse = true});
    config.layers.emplace_back(std::move(layer));
    return config;
}

TEST(KvCacheManagerV2HostMemTest, StorageManagerPropagatesHostMemBackingToHotSparseHostSlotPool)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

    auto findHotSparsePoolIndex = [](KvCacheManager const& manager) -> PoolIndex
    {
        auto const descs = manager.poolGroupDescs();
        EXPECT_EQ(descs.size(), PoolGroupIndex{1});
        for (auto const& pool : descs[PoolGroupIndex{0}].pools)
        {
            if (pool.storageMedium == CacheTier::HOST_MEM)
            {
                return pool.poolIndex;
            }
        }
        return PoolIndex{-1};
    };

    // Default HostMemBackingConfig: allowRemoteNumaFallback=true and numaNode=nullopt.
    {
        auto config = makeSparseHostBackingTestConfig();
        auto manager = std::make_shared<KvCacheManager>(config);
        PoolIndex const sparsePoolIdx = findHotSparsePoolIndex(*manager);
        ASSERT_GE(sparsePoolIdx.value(), 0);
        auto const hotSparseBacking
            = KvCacheIntrospection::hostPoolBackingConfig(*manager, kHotLevel, PoolGroupIndex{0}, sparsePoolIdx);
        auto const coldHostBacking
            = KvCacheIntrospection::hostPoolBackingConfig(*manager, CacheLevel{1}, PoolGroupIndex{0}, PoolIndex{0});
        EXPECT_TRUE(hotSparseBacking.allowRemoteNumaFallback);
        EXPECT_EQ(hotSparseBacking.numaNode, std::nullopt);
        EXPECT_TRUE(coldHostBacking.allowRemoteNumaFallback);
        EXPECT_EQ(coldHostBacking.numaNode, std::nullopt);
        manager->shutdown();
    }

    // Explicit numaNode with allowRemoteNumaFallback=true works on all hosts and containers.
    // Both the hot sparse pool and the cold host tier receive the same numaNode.
    {
        auto config = makeSparseHostBackingTestConfig();
        config.hostMemBacking.numaNode = 0;
        config.hostMemBacking.allowRemoteNumaFallback = true;
        auto manager = std::make_shared<KvCacheManager>(config);
        PoolIndex const sparsePoolIdx = findHotSparsePoolIndex(*manager);
        ASSERT_GE(sparsePoolIdx.value(), 0);
        auto const hotSparseBacking
            = KvCacheIntrospection::hostPoolBackingConfig(*manager, kHotLevel, PoolGroupIndex{0}, sparsePoolIdx);
        auto const coldHostBacking
            = KvCacheIntrospection::hostPoolBackingConfig(*manager, CacheLevel{1}, PoolGroupIndex{0}, PoolIndex{0});
        EXPECT_TRUE(hotSparseBacking.allowRemoteNumaFallback);
        EXPECT_EQ(hotSparseBacking.numaNode, std::optional<int>{0});
        EXPECT_TRUE(coldHostBacking.allowRemoteNumaFallback);
        EXPECT_EQ(coldHostBacking.numaNode, std::optional<int>{0});
        manager->shutdown();
    }

    // Probe whether strict MPOL_BIND construction works in this host or container.
    // Single-NUMA hosts skip mbind, and multi-NUMA hosts with CAP_SYS_NICE succeed.
    // Multi-NUMA containers without CAP_SYS_NICE throw LogicError.
    bool strictSupported = false;
    {
        HostMemBackingOptions probeOptions;
        probeOptions.allowRemoteNumaFallback = false;
        probeOptions.numaNode = 0;
        try
        {
            HostMemBacking probe(HostMem::sizeGranularity(), probeOptions);
            strictSupported = true;
        }
        catch (LogicError const&)
        {
            strictSupported = false;
        }
    }

    {
        auto config = makeSparseHostBackingTestConfig(/*gpuQuota=*/size_t{16} << 20, /*includeColdHostTier=*/false);
        config.hostMemBacking.numaNode = 0;
        config.hostMemBacking.allowRemoteNumaFallback = false;
        if (strictSupported)
        {
            auto manager = std::make_shared<KvCacheManager>(config);
            PoolIndex const sparsePoolIdx = findHotSparsePoolIndex(*manager);
            ASSERT_GE(sparsePoolIdx.value(), 0);
            auto const hotSparseBacking
                = KvCacheIntrospection::hostPoolBackingConfig(*manager, kHotLevel, PoolGroupIndex{0}, sparsePoolIdx);
            EXPECT_FALSE(hotSparseBacking.allowRemoteNumaFallback);
            EXPECT_EQ(hotSparseBacking.numaNode, std::optional<int>{0});
            manager->shutdown();
        }
        else
        {
            // Without a cold host tier, strict backing still propagates to the hot sparse pool.
            // StorageManager rejects strict binding with LogicError instead of dropping the option.
            EXPECT_THROW((void) std::make_shared<KvCacheManager>(config), LogicError);
        }
    }

    // When strict binding works, both hot sparse and cold host pools receive it.
    if (strictSupported)
    {
        auto config = makeSparseHostBackingTestConfig(/*gpuQuota=*/size_t{16} << 20, /*includeColdHostTier=*/true);
        config.hostMemBacking.numaNode = 0;
        config.hostMemBacking.allowRemoteNumaFallback = false;
        auto manager = std::make_shared<KvCacheManager>(config);
        PoolIndex const sparsePoolIdx = findHotSparsePoolIndex(*manager);
        ASSERT_GE(sparsePoolIdx.value(), 0);
        auto const hotSparseBacking
            = KvCacheIntrospection::hostPoolBackingConfig(*manager, kHotLevel, PoolGroupIndex{0}, sparsePoolIdx);
        auto const coldHostBacking
            = KvCacheIntrospection::hostPoolBackingConfig(*manager, CacheLevel{1}, PoolGroupIndex{0}, PoolIndex{0});
        EXPECT_FALSE(hotSparseBacking.allowRemoteNumaFallback);
        EXPECT_EQ(hotSparseBacking.numaNode, std::optional<int>{0});
        EXPECT_FALSE(coldHostBacking.allowRemoteNumaFallback);
        EXPECT_EQ(coldHostBacking.numaNode, std::optional<int>{0});
        manager->shutdown();
    }
}

} // namespace
