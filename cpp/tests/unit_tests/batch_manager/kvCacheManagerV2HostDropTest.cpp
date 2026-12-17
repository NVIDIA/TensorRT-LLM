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

// Host-drop hand-off of the last host-memory cache level through the pinned ring.

#include "kvCacheManagerV2TestUtils.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/page.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeHybridTieredConfig;
using tensorrt_llm::batch_manager::kv_cache_manager_v2::test::makeTieredConfig;

constexpr CacheLevel kHostLevel{1};
constexpr LifeCycleId kLifeCycle{0};

std::string keyOf(Block const& block)
{
    return std::string(reinterpret_cast<char const*>(block.key.data()), block.key.size());
}

bool allBytesEqual(void const* data, size_t size, uint8_t expected)
{
    auto const* bytes = static_cast<uint8_t const*>(data);
    return std::all_of(bytes, bytes + size, [expected](uint8_t byte) { return byte == expected; });
}

//! The pages the ring has finished copying, waiting (bounded) for at least `expected` records.
std::vector<HostDropRingRecord> drainAtLeast(StorageManager& storage, size_t expected)
{
    std::vector<HostDropRingRecord> out;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (out.size() < expected && std::chrono::steady_clock::now() < deadline)
    {
        auto batch = storage.drainHostDrops(4096);
        if (batch.empty())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (auto& record : batch)
        {
            out.push_back(std::move(record));
        }
    }
    return out;
}

//! Releases the ring slots of `records`, so teardown does not wait for them.
void releaseAll(StorageManager& storage, std::vector<HostDropRingRecord> const& records)
{
    std::vector<int32_t> slots;
    for (auto const& record : records)
    {
        slots.push_back(record.slot);
    }
    storage.releaseHostDropSlots(slots);
}

//! A worker that polls `stop`: on every exit path, a failed assertion or an exception included, it is told to stop
//! before it is joined, so the test reports its failure instead of hanging on the join.
class StoppingThread
{
public:
    template <typename F>
    StoppingThread(std::atomic<bool>& stop, F&& body)
        : mStop(stop)
        , mThread(std::forward<F>(body))
    {
    }

    ~StoppingThread()
    {
        stopAndJoin();
    }

    StoppingThread(StoppingThread const&) = delete;
    StoppingThread& operator=(StoppingThread const&) = delete;

    void stopAndJoin()
    {
        mStop.store(true);
        if (mThread.joinable())
        {
            mThread.join();
        }
    }

private:
    std::atomic<bool>& mStop;
    std::thread mThread;
};

//! makeTieredConfig(): two GPU slots and two host slots of 2 MiB for one life cycle. Every round commits a two-block
//! chain on the GPU; the next round's allocation offloads them to the host level, which drops the round before them.
class HostDropTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        mManager = std::make_shared<KvCacheManager>(makeTieredConfig());
        mRoot = &mManager->radixTree().addOrGetExisting({});
        auto& storage = mManager->storage();
        ASSERT_EQ(storage.getStatistics(kHotLevel).total, 2);
        ASSERT_EQ(storage.getStatistics(kHostLevel).total, 2);
        mHotBytes = storage.slotSize(storage.getPoolGroupIndex(kHotLevel, kLifeCycle)).at(PoolIndex{0});
    }

    void TearDown() override
    {
        mManager.reset();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    //! Allocates two GPU slots (pushing the previous round down a level) and commits two pages into them, filled
    //! with one byte pattern each. Returns the pages' radix keys, in commit order.
    std::vector<std::string> commitRound()
    {
        return commitChain(2);
    }

    //! commitRound() for a chain of `numPages` pages.
    std::vector<std::string> commitChain(int numPages)
    {
        auto& storage = mManager->storage();
        TypedVec<LifeCycleId, SlotCount> numSlots(LifeCycleId{1}, numPages);
        auto slots = storage.newGpuSlots(numSlots);
        // The slots may come straight from pages this allocation offloaded: a writer waits for those copies (their
        // ready event) before it overwrites the slot, as a model step would in-stream.
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        PoolGroupIndex const hotPoolGroup = storage.getPoolGroupIndex(kHotLevel, kLifeCycle);
        std::vector<std::string> keys;
        // Each round is its own chain under the root: a dropped round takes only its own blocks out of the tree.
        NodeBase* previous = mRoot;
        cudaStream_t fillStream{};
        EXPECT_EQ(cudaStreamCreate(&fillStream), cudaSuccess);
        for (auto& slot : slots[kLifeCycle])
        {
            std::vector<TokenIdExt> tokens;
            for (int i = 0; i < mManager->tokensPerBlock(); ++i)
            {
                tokens.emplace_back(TokenId{mNextToken++});
            }
            auto block = addOrGetExistingBlock(previous, std::move(tokens), /*knownNoDigest=*/true);
            auto page = makeShared<CommittedPage>(
                &storage, block, kLifeCycle, kHotLevel, static_cast<int>(block->tokens.size()), kPriorityDefault);
            page->setSlot(slot);
            block->storage[kLifeCycle] = page.get();
            uint8_t const pattern = mNextPattern++;
            MemAddress const address
                = std::get<MemAddress>(storage.slotAddress(kHotLevel, hotPoolGroup, page->slotId(), PoolIndex{0}));
            EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), pattern, mHotBytes, fillStream), cudaSuccess);
            mPatterns[keyOf(*block)] = pattern;
            keys.push_back(keyOf(*block));
            previous = block.get();
            // The eviction queue owns a droppable page; the block lives as long as its page.
            storage.scheduleForEviction(*page);
        }
        // The offload stream does not wait on these fills, so they must be complete before the next allocation.
        EXPECT_EQ(cudaStreamSynchronize(fillStream), cudaSuccess);
        EXPECT_EQ(cudaStreamDestroy(fillStream), cudaSuccess);
        return keys;
    }

    std::vector<HostDropRingRecord> drainAtLeast(size_t expected)
    {
        return ::drainAtLeast(mManager->storage(), expected);
    }

    std::shared_ptr<KvCacheManager> mManager;
    RootBlock* mRoot = nullptr;
    size_t mHotBytes = 0;
    int mNextToken = 0;
    uint8_t mNextPattern = 0x11;
    std::map<std::string, uint8_t> mPatterns; // radix key -> fill byte
};

TEST_F(HostDropTest, PagesPrunedWithADroppedParentAreHandedOff)
{
    auto& storage = mManager->storage();
    (void) storage.setUpHostDropRing(/*ringBytes=*/0);
    auto first = commitRound();
    commitRound(); // moves `first` down to the host level
    // A one-page round moves one page down, so the host level drops one page. Dropping the parent of `first` removes
    // its block's subtree, which frees the child too: it must be handed off with the parent, not lost silently.
    commitChain(1);
    auto const records = drainAtLeast(2);
    std::vector<std::string> handedKeys;
    for (auto const& record : records)
    {
        handedKeys.push_back(record.key);
    }
    std::sort(handedKeys.begin(), handedKeys.end());
    std::sort(first.begin(), first.end());
    EXPECT_EQ(handedKeys, first);
    EXPECT_EQ(storage.hostDropStats().handed.load(), 2);
    releaseAll(storage, records);
}

TEST_F(HostDropTest, TeardownClosesTheRing)
{
    auto& storage = mManager->storage();
    (void) storage.setUpHostDropRing(/*ringBytes=*/0);
    commitRound();
    commitRound();
    commitRound(); // the first round dropped into the ring
    auto const drained = drainAtLeast(2);
    ASSERT_EQ(drained.size(), 2U);
    commitRound(); // two more records, which the consumer never drains
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(storage.hostDropStats().handed.load(), 4);

    // The consumer still holds the drained slots when shutdown starts, and returns them a little later. Shutdown
    // waits for them instead of leaking the ring, and drops the undrained records.
    std::vector<int32_t> slots;
    for (auto const& record : drained)
    {
        slots.push_back(record.slot);
    }
    std::atomic<bool> stop{false};
    StoppingThread consumer(stop,
        [&]
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            storage.releaseHostDropSlots(slots);
        });
    auto const t0 = std::chrono::steady_clock::now();
    mManager->shutdown();
    auto const elapsed = std::chrono::steady_clock::now() - t0;
    consumer.stopAndJoin();

    EXPECT_LT(elapsed, std::chrono::duration<double>(kHostDropTeardownMaxWaitS / 2)) << "the ring was not leaked";
    EXPECT_TRUE(storage.drainHostDrops(4096).empty());
    auto const& stats = storage.hostDropStats();
    EXPECT_EQ(stats.handed.load(), 2);
    EXPECT_EQ(stats.ringFull.load(), 2) << "the undrained records are dropped";
    // After teardown a release is lenient: a repeated one is ignored instead of raised on the consumer's thread.
    EXPECT_NO_THROW(storage.releaseHostDropSlots(slots));
}

//! makeHybridTieredConfig(): full attention (life cycle 0) and SSM (life cycle 1) in separate pool groups, with 4 and
//! 1 GPU slots and 2 and 1 host slots.
class HybridHostDropTest : public ::testing::Test
{
protected:
    static constexpr LifeCycleId kAttention{0};
    static constexpr LifeCycleId kSsm{1};

    void SetUp() override
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        mManager = std::make_shared<KvCacheManager>(makeHybridTieredConfig());
        mRoot = &mManager->radixTree().addOrGetExisting({});
        auto& storage = mManager->storage();
        ASSERT_NE(storage.getPoolGroupIndex(kHostLevel, kAttention), storage.getPoolGroupIndex(kHostLevel, kSsm));
    }

    void TearDown() override
    {
        mManager.reset();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    //! Commits a chain of `numBlocks` blocks on the GPU, each with an attention page, and an SSM page on the last.
    //! Returns the blocks' radix keys, in chain order.
    std::vector<std::string> commitChain(int numBlocks)
    {
        auto& storage = mManager->storage();
        TypedVec<LifeCycleId, SlotCount> numSlots(LifeCycleId{2}, 0);
        numSlots[kAttention] = numBlocks;
        numSlots[kSsm] = 1;
        auto slots = storage.newGpuSlots(numSlots);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<std::string> keys;
        NodeBase* previous = mRoot;
        for (int i = 0; i < numBlocks; ++i)
        {
            std::vector<TokenIdExt> tokens;
            for (int j = 0; j < mManager->tokensPerBlock(); ++j)
            {
                tokens.emplace_back(TokenId{mNextToken++});
            }
            auto block = addOrGetExistingBlock(previous, std::move(tokens), /*knownNoDigest=*/true);
            commitPage(block, kAttention, slots[kAttention][static_cast<size_t>(i)]);
            if (i + 1 == numBlocks)
            {
                commitPage(block, kSsm, slots[kSsm][0]);
            }
            keys.push_back(keyOf(*block));
            previous = block.get();
        }
        return keys;
    }

    std::shared_ptr<KvCacheManager> mManager;
    RootBlock* mRoot = nullptr;
    int mNextToken = 0;

private:
    void commitPage(SharedPtr<Block> const& block, LifeCycleId lifeCycle, Slot& slot)
    {
        auto& storage = mManager->storage();
        auto page = makeShared<CommittedPage>(
            &storage, block, lifeCycle, kHotLevel, static_cast<int>(block->tokens.size()), kPriorityDefault);
        page->setSlot(slot);
        block->storage[lifeCycle] = page.get();
        // The eviction queue owns a droppable page; the block lives as long as its pages.
        storage.scheduleForEviction(*page);
    }
};

TEST_F(HybridHostDropTest, PagesOfEveryPoolGroupAreHandedOffBeforeAnyIsCleared)
{
    auto& storage = mManager->storage();
    (void) storage.setUpHostDropRing(/*ringBytes=*/0);
    // Chain A (two attention pages, an SSM page on its child) goes down to the host level, filling both of its pools.
    auto const chainA = commitChain(2);
    commitChain(4);
    ASSERT_TRUE(storage.drainHostDrops(4096).empty());
    ASSERT_EQ(storage.getStatistics(kHostLevel, storage.getPoolGroupIndex(kHostLevel, kSsm)).free, 0);
    // One more page of each life cycle comes down, so one eviction drops an attention page of chain A and its SSM
    // page together, from two pool groups. Clearing the attention group first prunes chain A's subtree, which would
    // unlink the SSM page already popped for the other group: every page of chain A must still be handed off.
    commitChain(1);
    auto const records = drainAtLeast(storage, 3);
    std::vector<std::pair<std::string, int32_t>> handed;
    for (auto const& record : records)
    {
        handed.emplace_back(record.key, record.lifeCycle);
    }
    std::sort(handed.begin(), handed.end());
    std::vector<std::pair<std::string, int32_t>> const expected{
        {chainA[0], kAttention.value()}, {chainA[1], kAttention.value()}, {chainA[1], kSsm.value()}};
    auto sortedExpected = expected;
    std::sort(sortedExpected.begin(), sortedExpected.end());
    EXPECT_EQ(handed, sortedExpected);
    EXPECT_EQ(storage.hostDropStats().handed.load(), 3);
    releaseAll(storage, records);
}

TEST_F(HostDropTest, RingCopiesDroppedPagesAndRecyclesSlots)
{
    auto& storage = mManager->storage();
    auto const info = storage.setUpHostDropRing(/*ringBytes=*/0);
    EXPECT_TRUE(storage.hostDropAsync());
    EXPECT_NE(info.address, 0U);
    EXPECT_EQ(info.numSlots, 16) << "the ring has at least 16 slots";
    EXPECT_GE(info.slotBytes, mHotBytes);
    EXPECT_EQ(info.slotBytes % 4096, 0U);

    auto const first = commitRound();
    commitRound();
    EXPECT_TRUE(storage.drainHostDrops(4096).empty());
    commitRound(); // first dropped into the ring

    auto records = drainAtLeast(2);
    ASSERT_EQ(records.size(), 2U);
    std::vector<int32_t> slots;
    for (auto const& record : records)
    {
        EXPECT_NE(std::find(first.begin(), first.end(), record.key), first.end());
        EXPECT_EQ(record.lifeCycle, kLifeCycle.value());
        EXPECT_EQ(record.numTokens, mManager->tokensPerBlock());
        ASSERT_GE(record.slot, 0);
        ASSERT_LT(record.slot, info.numSlots);
        EXPECT_GE(info.slotBytes, record.bytes);
        // The record is released only after its copy completed: the ring slot holds the page's bytes.
        void const* data
            = reinterpret_cast<void const*>(info.address + static_cast<uint64_t>(record.slot) * info.slotBytes);
        EXPECT_TRUE(allBytesEqual(data, mHotBytes, mPatterns.at(record.key)));
        slots.push_back(record.slot);
    }
    EXPECT_NE(slots[0], slots[1]);
    EXPECT_EQ(storage.hostDropStats().handed.load(), 2);
    storage.releaseHostDropSlots(slots);

    // Without releases the ring runs out after 16 pages; the rest are counted as ring-full drops.
    int64_t drained = 2;
    for (int round = 0; round < 10; ++round)
    {
        commitRound(); // two more drops per round
    }
    auto const more = drainAtLeast(16);
    drained += static_cast<int64_t>(more.size());
    EXPECT_EQ(more.size(), 16U);
    for (auto const& record : more)
    {
        void const* data
            = reinterpret_cast<void const*>(info.address + static_cast<uint64_t>(record.slot) * info.slotBytes);
        EXPECT_TRUE(allBytesEqual(data, mHotBytes, mPatterns.at(record.key)));
    }
    EXPECT_EQ(storage.hostDropStats().handed.load(), drained);
    EXPECT_EQ(storage.hostDropStats().ringFull.load(), 20 + 2 - drained);
    EXPECT_EQ(storage.hostDropStats().errors.load(), 0);

    // Released slots are reused.
    std::vector<int32_t> moreSlots;
    for (auto const& record : more)
    {
        moreSlots.push_back(record.slot);
    }
    storage.releaseHostDropSlots(moreSlots);
    commitRound();
    auto const last = drainAtLeast(2);
    EXPECT_EQ(last.size(), 2U);
    EXPECT_EQ(storage.hostDropStats().handed.load(), drained + 2);
    // Every drained slot is back, so teardown does not wait for the consumer.
    std::vector<int32_t> lastSlots;
    for (auto const& record : last)
    {
        lastSlots.push_back(record.slot);
    }
    storage.releaseHostDropSlots(lastSlots);
}

} // namespace
