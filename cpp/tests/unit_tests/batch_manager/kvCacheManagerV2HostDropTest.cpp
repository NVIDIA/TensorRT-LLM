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
#include <mutex>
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
        setUpWith(makeTieredConfig(), 2);
    }

    //! Builds the manager from `config`, which must give `slotsPerLevel` slots of 2 MiB on the GPU and on the host.
    void setUpWith(KVCacheManagerConfig const& config, int slotsPerLevel)
    {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        mManager = std::make_shared<KvCacheManager>(config);
        mRoot = &mManager->radixTree().addOrGetExisting({});
        auto& storage = mManager->storage();
        ASSERT_EQ(storage.getStatistics(kHotLevel).total, slotsPerLevel);
        ASSERT_EQ(storage.getStatistics(kHostLevel).total, slotsPerLevel);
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

TEST_F(HostDropTest, LosslessRingWaitsForReleasedSlotsInsteadOfDropping)
{
    auto& storage = mManager->storage();
    auto const info = storage.setUpHostDropRing(
        /*ringBytes=*/0, HostDropLosslessConfig{.enabled = true, .maxWaitS = 10.0, .minChunk = 2});
    ASSERT_EQ(info.numSlots, 16);

    // A consumer that gives slots back only once eviction is waiting for them, like the pool's put threads in a burst,
    // so the wait is certain. It records each slot's fill byte before releasing the slot (-1: not one pattern); the
    // patterns are checked after it stops.
    std::atomic<bool> stop{false};
    std::mutex recordsMutex;
    std::vector<std::pair<std::string, int>> seen;
    StoppingThread consumer(stop,
        [&]
        {
            while (!stop.load())
            {
                auto batch = storage.drainHostDrops(4096);
                if (batch.empty())
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                while (!stop.load() && storage.hostDropStats().waits.load() == 0)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                std::vector<int32_t> slots;
                {
                    std::lock_guard<std::mutex> lock(recordsMutex);
                    for (auto& record : batch)
                    {
                        auto const* data = reinterpret_cast<uint8_t const*>(
                            info.address + static_cast<uint64_t>(record.slot) * info.slotBytes);
                        seen.emplace_back(record.key, allBytesEqual(data, mHotBytes, data[0]) ? int{data[0]} : -1);
                        slots.push_back(record.slot);
                    }
                }
                storage.releaseHostDropSlots(slots);
            }
        });
    constexpr int kRounds = 14; // 2 drops per round after the first two: 24 drops through a 16-slot ring
    for (int round = 0; round < kRounds; ++round)
    {
        commitRound();
    }
    int64_t const drops = 2 * (kRounds - 2);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline)
    {
        {
            std::lock_guard<std::mutex> lock(recordsMutex);
            if (static_cast<int64_t>(seen.size()) >= drops)
            {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    consumer.stopAndJoin();
    for (auto const& [key, fill] : seen)
    {
        EXPECT_EQ(fill, int{mPatterns.at(key)}) << "the ring slot held the dropped page's bytes";
    }
    auto const& stats = storage.hostDropStats();
    EXPECT_EQ(stats.ringFull.load(), 0) << "no page is dropped without a hand-off";
    EXPECT_EQ(stats.handed.load(), drops);
    EXPECT_EQ(static_cast<int64_t>(seen.size()), drops);
    EXPECT_GT(stats.waits.load(), 0) << "the ring filled and eviction waited for released slots";
    EXPECT_EQ(stats.timeouts.load(), 0);
    EXPECT_EQ(stats.errors.load(), 0);
}

TEST_F(HostDropTest, LosslessWaitIsBoundedWhenSlotsNeverComeBack)
{
    auto& storage = mManager->storage();
    (void) storage.setUpHostDropRing(
        /*ringBytes=*/0, HostDropLosslessConfig{.enabled = true, .maxWaitS = 1.0, .minChunk = 2});
    auto const t0 = std::chrono::steady_clock::now();
    for (int round = 0; round < 14; ++round)
    {
        commitRound(); // nobody releases a slot: the ring fills after 16 drops
    }
    auto const elapsed = std::chrono::steady_clock::now() - t0;
    auto const& stats = storage.hostDropStats();
    EXPECT_EQ(stats.handed.load(), 16);
    EXPECT_EQ(stats.ringFull.load(), 2 * (14 - 2) - 16);
    // One wait spends the budget and pauses waiting; the remaining rounds, well within the pause, drop without one.
    EXPECT_EQ(stats.waits.load(), 1);
    EXPECT_EQ(stats.timeouts.load(), 1);
    EXPECT_LT(elapsed, std::chrono::seconds(5));
}

TEST_F(HostDropTest, LosslessBudgetHoldsOverAnySlidingInterval)
{
    auto& storage = mManager->storage();
    constexpr double kMaxWaitS = 0.5;
    (void) storage.setUpHostDropRing(
        /*ringBytes=*/0, HostDropLosslessConfig{.enabled = true, .maxWaitS = kMaxWaitS, .minChunk = 2});
    for (int round = 0; round < 2 + 8; ++round)
    {
        commitRound(); // 16 drops fill the ring; nobody releases a slot
    }
    ASSERT_EQ(storage.hostDropStats().waits.load(), 0);
    using Clock = std::chrono::steady_clock;
    auto const seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    // A wait that spends the whole budget ...
    auto const t0 = Clock::now();
    commitRound();
    auto const t1 = Clock::now();
    auto const& stats = storage.hostDropStats();
    ASSERT_EQ(stats.timeouts.load(), 1);
    double const firstWaitS = static_cast<double>(stats.waitNs.load()) * 1e-9;
    // ... then one about 2.5 x maxWaitS after it began, which gets the budget less the part of the first wait inside
    // the interval of 2 x maxWaitS ending at its start: about half of it. A budget reset per fixed window would grant
    // it all. The bounds use the measured times, so a late start only widens them.
    std::this_thread::sleep_until(
        t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(2.5 * kMaxWaitS)));
    auto const t2 = Clock::now();
    commitRound();
    auto const t3 = Clock::now();
    double const secondWaitS = static_cast<double>(stats.waitNs.load()) * 1e-9 - firstWaitS;
    EXPECT_EQ(stats.waits.load(), 2);
    EXPECT_EQ(stats.timeouts.load(), 2);
    // The first wait ends in [t0 + firstWaitS, t1]; the second starts in [t2, t3 - secondWaitS].
    auto const overlap = [&](double firstEndS, double secondStartS)
    { return std::clamp(firstEndS - (secondStartS - 2 * kMaxWaitS), 0.0, firstWaitS); };
    double const minOverlapS = overlap(firstWaitS, seconds(t3 - t0) - secondWaitS);
    double const maxOverlapS = overlap(seconds(t1 - t0), seconds(t2 - t0));
    double const slackS = 0.1 * kMaxWaitS;
    EXPECT_GE(secondWaitS, kMaxWaitS - maxOverlapS - slackS);
    EXPECT_LE(secondWaitS, kMaxWaitS - minOverlapS + slackS);
}

TEST_F(HostDropTest, RepeatedSetUpMustAskForTheSameLosslessRing)
{
    auto& storage = mManager->storage();
    HostDropLosslessConfig const lossless{.enabled = true, .maxWaitS = 1.0};
    auto const info = storage.setUpHostDropRing(/*ringBytes=*/0, lossless);
    EXPECT_EQ(storage.setUpHostDropRing(/*ringBytes=*/0, lossless).address, info.address);
    // Neither a ring that drops when full nor another budget is what the lossless ring was set up with.
    EXPECT_THROW((void) storage.setUpHostDropRing(/*ringBytes=*/0, HostDropLosslessConfig{}), std::exception);
    EXPECT_THROW((void) storage.setUpHostDropRing(
                     /*ringBytes=*/0, HostDropLosslessConfig{.enabled = true, .maxWaitS = 2.0}),
        std::exception);
}

TEST_F(HostDropTest, RepeatedSetUpOfARingThatDropsIgnoresTheBudget)
{
    auto& storage = mManager->storage();
    auto const info = storage.setUpHostDropRing(/*ringBytes=*/0, HostDropLosslessConfig{.maxWaitS = 1.0});
    // A ring that drops when full never reads the budget, so a repeated call may name another one, but may not make
    // the ring lossless.
    EXPECT_EQ(
        storage.setUpHostDropRing(/*ringBytes=*/0, HostDropLosslessConfig{.maxWaitS = 5.0}).address, info.address);
    EXPECT_THROW((void) storage.setUpHostDropRing(
                     /*ringBytes=*/0, HostDropLosslessConfig{.enabled = true, .maxWaitS = 1.0}),
        std::exception);
}

//! 20 GPU and 20 host slots: committing a third chain of 20 pages drops the first one from the host level in one
//! eviction, more pages than the 16-slot ring holds.
class HostDropLargeEvictionTest : public HostDropTest
{
protected:
    static constexpr int kSlotsPerLevel = 20;

    void SetUp() override
    {
        auto config = makeTieredConfig();
        config.cacheTiers.clear();
        config.cacheTiers.emplace_back(GpuCacheTierConfig{kSlotsPerLevel * (2UL << 20)});
        config.cacheTiers.emplace_back(HostCacheTierConfig{kSlotsPerLevel * (2UL << 20)});
        setUpWith(config, kSlotsPerLevel);
    }
};

TEST_F(HostDropLargeEvictionTest, LosslessEvictionLargerThanTheRingHandsOffEveryPage)
{
    auto& storage = mManager->storage();
    auto const info = storage.setUpHostDropRing(
        /*ringBytes=*/0, HostDropLosslessConfig{.enabled = true, .maxWaitS = 10.0, .minChunk = 2});
    ASSERT_EQ(info.numSlots, 16);

    // As in LosslessRingWaitsForReleasedSlotsInsteadOfDropping, slots come back only once eviction waits for them.
    std::atomic<bool> stop{false};
    std::mutex recordsMutex;
    std::map<std::string, int> seen; // key -> fill byte (-1: not one pattern)
    StoppingThread consumer(stop,
        [&]
        {
            while (!stop.load())
            {
                auto batch = storage.drainHostDrops(4096);
                if (batch.empty())
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                while (!stop.load() && storage.hostDropStats().waits.load() == 0)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                std::vector<int32_t> slots;
                {
                    std::lock_guard<std::mutex> lock(recordsMutex);
                    for (auto& record : batch)
                    {
                        auto const* data = reinterpret_cast<uint8_t const*>(
                            info.address + static_cast<uint64_t>(record.slot) * info.slotBytes);
                        seen[record.key] = allBytesEqual(data, mHotBytes, data[0]) ? int{data[0]} : -1;
                        slots.push_back(record.slot);
                    }
                }
                storage.releaseHostDropSlots(slots);
            }
        });
    auto const dropped = commitChain(kSlotsPerLevel);
    commitChain(kSlotsPerLevel); // moves `dropped` to the host level
    commitChain(kSlotsPerLevel); // drops `dropped` from the host level in one eviction
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline)
    {
        {
            std::lock_guard<std::mutex> lock(recordsMutex);
            if (seen.size() >= dropped.size())
            {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    consumer.stopAndJoin();
    std::map<std::string, int> expected;
    for (auto const& key : dropped)
    {
        expected[key] = int{mPatterns.at(key)};
    }
    EXPECT_EQ(seen, expected) << "every dropped page was handed off with its own bytes";
    auto const& stats = storage.hostDropStats();
    EXPECT_EQ(stats.handed.load(), kSlotsPerLevel);
    EXPECT_EQ(stats.ringFull.load(), 0);
    EXPECT_GT(stats.waits.load(), 0) << "the eviction staged a second chunk after waiting for released slots";
    EXPECT_EQ(stats.timeouts.load(), 0);
    EXPECT_EQ(stats.errors.load(), 0);
}

} // namespace
