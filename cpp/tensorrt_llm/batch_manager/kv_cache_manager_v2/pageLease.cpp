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

#include "kv_cache_manager_v2/pageLease.h"
#include "kv_cache_manager_v2/batch.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/cudaContextScope.h"

#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <new>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

PageLeaseId nextLeaseId() noexcept
{
    static std::atomic<PageLeaseId> sLast{0};
    return ++sLast;
}

CacheInstanceId nextCacheInstanceId() noexcept
{
    static std::atomic<CacheInstanceId> sLast{0};
    return ++sLast;
}

SharedPtr<UniqPageLock> lockInPlace(Page& page)
{
    auto holder = page.hold();
    auto lock = holder->uniqLock.lock();
    if (!lock)
    {
        lock = makeShared<UniqPageLock>(holder);
        holder->uniqLock = lock;
        if (page.scheduledForEviction())
        {
            page.manager->excludeFromEviction(page);
        }
        lock->notifyFinish(page.readyEvent);
    }
    return lock;
}

void releaseLocks(std::vector<SharedPtr<UniqPageLock>>& locks) noexcept
{
    for (auto& lock : locks)
    {
        SharedPtr<Page> const page = lock->page();
        lock.reset();
    }
    locks.clear();
}

bool mapsPage(KvCache const& cache, UncommittedPage const& page)
{
    if (cache.manager().lifeCycles().isSsm(page.lifeCycle))
    {
        return page.beamIndex < cache.ssmBlocks().size()
            && blockPageGetPage(cache.ssmBlocks()[page.beamIndex][page.lifeCycle]).get() == &page;
    }
    auto const& blocks = cache.blocks();
    if (page.ordinal < BlockOrdinal{0} || page.ordinal >= blocks.size())
    {
        return false;
    }
    auto const& beams = blocks[page.ordinal].pages;
    return page.beamIndex < beams.size() && blockPageGetPage(beams[page.beamIndex][page.lifeCycle]).get() == &page;
}

bool covers(std::vector<TokenRange> const& ranges, CacheGroupId cacheGroup, int begin, int end)
{
    for (bool moved = true; moved && begin < end;)
    {
        moved = false;
        for (auto const& range : ranges)
        {
            if (range.cacheGroup == cacheGroup && range.begin <= begin && begin < range.end)
            {
                begin = range.end;
                moved = true;
            }
        }
    }
    return begin >= end;
}

bool coversSsmCheckpoint(std::vector<TokenRange> const& ranges, CacheGroupId cacheGroup, int position)
{
    if (position == 0)
    {
        return true;
    }
    for (auto const& range : ranges)
    {
        if (range.cacheGroup == cacheGroup && range.end == position && (range.begin == position || range.begin == 0))
        {
            return true;
        }
    }
    return false;
}

std::vector<ContiguousSlotSpan> buildContiguousSpans(std::vector<ResidentPageLeaseEntry> const& entries)
{
    if (entries.empty())
    {
        return {};
    }
    using Key = std::tuple<CacheLevel, PoolGroupIndex, SlotId>;
    std::vector<Key> keys;
    keys.reserve(entries.size());
    for (auto const& e : entries)
    {
        keys.emplace_back(e.cacheLevel, e.poolGroupIndex, e.slotId);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    std::vector<ContiguousSlotSpan> spans;
    for (auto const& [lvl, pgIdx, slotId] : keys)
    {
        if (!spans.empty() && spans.back().cacheLevel == lvl && spans.back().poolGroupIndex == pgIdx
            && spans.back().startSlot.value() + spans.back().count == slotId.value())
        {
            ++spans.back().count;
        }
        else
        {
            spans.push_back(ContiguousSlotSpan{lvl, pgIdx, slotId, SlotCount{1}});
        }
    }
    return spans;
}

} // namespace

PageLeases::PageLeases(KvCacheManager& manager)
    : mManager(manager)
{
}

KvCache* PageLeases::find(CacheInstanceId cache) const noexcept
{
    auto const it = mNamedCaches.find(cache);
    return it != mNamedCaches.end() ? it->second : nullptr;
}

void PageLeases::checkRun(PageRun const& run) const
{
    TLLM_CHECK_WITH_INFO(run.cacheGroup >= CacheGroupId{0} && run.cacheGroup < mManager.numLifeCycles(),
        "A page run names cache group %d; the manager has %d", run.cacheGroup.value(),
        mManager.numLifeCycles().value());
    // Checked in a wider type: the last block of the run must still be a block ordinal.
    long long const lastBlock
        = static_cast<long long>(run.firstBlock.value()) + static_cast<long long>(run.pageIndices.size());
    TLLM_CHECK_WITH_INFO(run.firstBlock >= BlockOrdinal{0} && lastBlock <= std::numeric_limits<int>::max(),
        "A page run of %zu blocks cannot start at block %d", run.pageIndices.size(), run.firstBlock.value());
}

BlockPage const* PageLeases::entryOf(KvCache const& cache, PageRun const& run, std::size_t index)
{
    BlockOrdinal const ordinal = run.firstBlock + static_cast<int>(index);
    if (ordinal >= cache.mBlocks.size())
    {
        return nullptr;
    }
    return &cache.mBlocks[ordinal].pages[kDefaultBeamIndex][run.cacheGroup];
}

Page* PageLeases::mappedPage(BlockPage const& entry, int pageIndex)
{
    Page* const page = blockPageGetPage(entry).get();
    bool const mapped
        = page != nullptr && page->cacheLevel == kHotLevel && slotIdToPageIndexValue(page->slotId()) == pageIndex;
    return mapped ? page : nullptr;
}

bool PageLeases::hasLease(KvCache const& cache, bool exclusive) const noexcept
{
    return std::any_of(mLeases.begin(), mLeases.end(),
        [&](auto const& entry) { return entry.second.cache == &cache && (entry.second.exclusive || !exclusive); });
}

bool PageLeases::admits(KvCache const& cache, bool exclusive) const noexcept
{
    return !hasLease(cache, /*exclusive=*/!exclusive);
}

Page* PageLeases::leasablePage(KvCache const& cache, PageRun const& run, std::size_t index, bool exclusive)
{
    if (cache.mBeamWidth != BeamIndex{1})
    {
        return nullptr;
    }
    if (exclusive && cache.mBatch != nullptr)
    {
        // A seated Batch member must never receive out-of-band external writes.
        return nullptr;
    }
    int const pageIndex = run.pageIndices[index];
    auto const& lifeCycles = cache.mManager->lifeCycles();
    if (lifeCycles.isSsm(run.cacheGroup))
    {
        auto const* ssm = std::get_if<SsmLifeCycle>(&lifeCycles[run.cacheGroup]);
        if (ssm != nullptr && ssm->regionIndex.has_value())
        {
            // Request-private RegionConfig workspaces are never leased.
            return nullptr;
        }
        // E7: Exclusive leases target the live uncommitted SSM state slot (firstBlock == 0, len == 1);
        // shared read leases target ONLY frozen immutable CommittedPage SSM checkpoints (never mutable
        // live uncommitted slots that can be overwritten in place by subsequent decode steps).
        if (exclusive)
        {
            if (run.firstBlock != BlockOrdinal{0} || index != 0 || run.pageIndices.size() != 1)
            {
                return nullptr;
            }
            Page* const livePage = mappedPage(cache.mSsmBlocks[kDefaultBeamIndex][run.cacheGroup], pageIndex);
            return livePage != nullptr && !livePage->isCommitted() ? livePage : nullptr;
        }
        BlockOrdinal const ordinal = run.firstBlock + static_cast<int>(index);
        if (ordinal < cache.mBlocks.size())
        {
            auto const& treeBlock = cache.mBlocks[ordinal].treeBlock;
            if (treeBlock != nullptr)
            {
                CommittedPage* const ssmCheckpoint = treeBlock->getPage(run.cacheGroup);
                if (ssmCheckpoint != nullptr && ssmCheckpoint->cacheLevel == kHotLevel
                    && slotIdToPageIndexValue(ssmCheckpoint->slotId()) == pageIndex)
                {
                    int const checkpointEnd = ordinal.value() * cache.mTokensPerBlock + ssmCheckpoint->numTokensInBlock;
                    if (checkpointEnd <= cache.mHistoryLength)
                    {
                        return ssmCheckpoint;
                    }
                }
            }
        }
        if (run.firstBlock == BlockOrdinal{0} && run.pageIndices.size() == 1 && cache.mHistoryLength > 0)
        {
            Page* const livePage = mappedPage(cache.mSsmBlocks[kDefaultBeamIndex][run.cacheGroup], pageIndex);
            if (livePage != nullptr && livePage->isCommitted())
            {
                auto const* cp = static_cast<CommittedPage const*>(livePage);
                if (cp->block != nullptr
                    && cp->block->ordinal().value() * cache.mTokensPerBlock + cp->numTokensInBlock
                        <= cache.mHistoryLength)
                {
                    return livePage;
                }
            }
        }
        return nullptr;
    }

    BlockPage const* const entry = entryOf(cache, run, index);
    Page* const page = entry != nullptr ? mappedPage(*entry, pageIndex) : nullptr;
    if (page == nullptr)
    {
        return nullptr;
    }
    BlockOrdinal const ordinal = run.firstBlock + static_cast<int>(index);
    if (exclusive)
    {
        bool const behindWindow
            = cache._getStaleRange(cache.mHistoryLength, lifeCycles[run.cacheGroup]).contains(ordinal);
        return !page->isCommitted() && !behindWindow ? page : nullptr;
    }
    bool const written = ordinal.value() * cache.mTokensPerBlock < cache.mHistoryLength;
    if (!written || !(page->isCommitted() || cache._publishesNoMore()))
    {
        return nullptr;
    }
    // E7: For sparse pools on a seated Batch member, refuse shared read leases (and written()
    // reports) on blocks whose units have not yet been written back to host memory via
    // Batch::flushSparseUnits() (rounding down to complete units when partial units are excluded).
    if (cache.mBatch != nullptr && cache.mBatchRow.has_value()
        && cache.mManager->sparseCacheMaxUnits(run.cacheGroup) > 0)
    {
        int const flushed = cache.mBatch->flushedHistory(*cache.mBatchRow);
        int const unitTokens = cache.mManager->sparseCacheUnitTokens(run.cacheGroup);
        int const effectiveFlushed = cache.mManager->sparseCacheIncludesPartialUnits(run.cacheGroup)
            ? flushed
            : (flushed / unitTokens) * unitTokens;
        int const blockEnd = std::min((ordinal.value() + 1) * cache.mTokensPerBlock, cache.mHistoryLength);
        if (blockEnd > effectiveFlushed)
        {
            return nullptr;
        }
    }
    return page;
}

CacheInstanceId PageLeases::nameOf(KvCache& cache)
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager.lockExclusive();
    TLLM_CHECK_WITH_INFO(&cache.manager() == &mManager, "The KV cache belongs to another manager");
    TLLM_CHECK_WITH_INFO(!cache.isClosed(), "A closed KV cache has no name");
    if (cache.mInstanceId == 0)
    {
        cache.mInstanceId = nextCacheInstanceId();
        mNamedCaches.emplace(cache.mInstanceId, &cache);
    }
    return cache.mInstanceId;
}

void PageLeases::retire(CacheInstanceId cache)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager.lockExclusive();
    mNamedCaches.erase(cache);
}

std::optional<PageLeaseId> PageLeases::lease(
    CacheInstanceId cacheName, std::vector<PageRun> const& runs, bool exclusive)
{
    KVCM2_API_GUARD();
    CudaContextScope const context(mManager.cudaContext());
    auto const apiLock = mManager.lockExclusive();
    TLLM_CHECK_WITH_INFO(mManager.isMemoryReady(), "PageLeases::lease: cache manager is not active");
    for (auto const& run : runs)
    {
        checkRun(run);
    }
    KvCache* const cache = find(cacheName);
    if (cache == nullptr)
    {
        return std::nullopt;
    }
    if (!admits(*cache, exclusive))
    {
        return std::nullopt;
    }
    std::vector<Page*> pages;
    for (auto const& run : runs)
    {
        for (std::size_t index = 0; index < run.pageIndices.size(); ++index)
        {
            Page* const page = leasablePage(*cache, run, index, exclusive);
            if (page == nullptr)
            {
                return std::nullopt;
            }
            pages.push_back(page);
        }
    }
    if (pages.empty())
    {
        return std::nullopt;
    }
    bool pausedPublishing = false;
    if (exclusive && cache->mCommitState == KvCache::CommitState::ALLOWED)
    {
        cache->_pausePublishing();
        pausedPublishing = true;
    }
    Lease lease{.cache = cache, .exclusive = exclusive, .locks = {}, .coldPins = {}};
    auto rollbackGuard = FuncGuard(
        [&]()
        {
            releaseLocks(lease.locks);
            if (pausedPublishing && !hasLease(*cache, /*exclusive=*/true))
            {
                cache->_resumePublishing();
            }
        });
    lease.locks.reserve(pages.size());
    for (Page* page : pages)
    {
        lease.locks.push_back(lockInPlace(*page));
    }
    PageLeaseId const id = nextLeaseId();
    mLeases.emplace(id, std::move(lease));
    rollbackGuard.cancel();
    return id;
}

ResidentLeaseResult PageLeases::tryLeaseByResident(uint64_t expectedBootId, std::vector<BlockKey> const& blockKeys,
    std::vector<CacheGroupId> const& groups, bool allowColdLevel, bool preferColdShadow)
{
    KVCM2_API_GUARD();
    CudaContextScope const context(mManager.cudaContext());
    auto const apiLock = mManager.lockExclusive();
    TLLM_CHECK_WITH_INFO(mManager.isMemoryReady(), "PageLeases::tryLeaseByResident: cache manager is not active");

    ResidentLeaseResult result{};
    result.bootId = mManager.bootId();
    if (expectedBootId != mManager.bootId())
    {
        result.bootIdMismatch = true;
        return result;
    }

    std::vector<CacheGroupId> targetGroups = groups;
    if (targetGroups.empty())
    {
        for (LifeCycleId lc{0}; lc < mManager.numLifeCycles(); ++lc)
        {
            targetGroups.push_back(lc);
        }
    }
    else
    {
        for (CacheGroupId const group : targetGroups)
        {
            TLLM_CHECK_WITH_INFO(group >= CacheGroupId{0} && group < mManager.numLifeCycles(),
                "tryLeaseByResident: cache group %d out of range [0, %d)", group.value(),
                mManager.numLifeCycles().value());
        }
    }

    if (blockKeys.empty())
    {
        return result;
    }

    auto& storage = mManager.storage();
    auto const hostLevelOpt = storage.findHostCacheLevel();

    Lease lease{.cache = nullptr, .exclusive = false, .locks = {}, .coldPins = {}};
    auto rollbackGuard = FuncGuard(
        [&]()
        {
            releaseLocks(lease.locks);
            for (auto& coldPin : lease.coldPins)
            {
                storage.unpinColdSlot(coldPin);
            }
            lease.coldPins.clear();
        });
    for (size_t keyIdx = 0; keyIdx < blockKeys.size(); ++keyIdx)
    {
        Block* const block = mManager.radixTree().findBlock(blockKeys[keyIdx]);
        int const blkTokens = (block != nullptr && !block->isOrphan()) ? static_cast<int>(block->tokens.size()) : 0;
        for (CacheGroupId const group : targetGroups)
        {
            if (block == nullptr || block->isOrphan())
            {
                result.missed.emplace_back(keyIdx, group);
                continue;
            }
            CommittedPage* const page = block->getPage(group);
            if (page == nullptr || !page->hasValidSlot() || page->numTokensInBlock != blkTokens)
            {
                result.missed.emplace_back(keyIdx, group);
                continue;
            }

            if (page->cacheLevel == kHotLevel)
            {
                // Optional zero-GPU-interference shadow read when E4 Host RetainedCopy exists.
                if (allowColdLevel && preferColdShadow && hostLevelOpt.has_value())
                {
                    if (auto shadowPin = storage.pinRetainedColdShadow(*page, *hostLevelOpt))
                    {
                        auto const lvl = shadowPin->level;
                        auto const pgIdx = shadowPin->pgIdx;
                        auto const sId = shadowPin->slotId;
                        lease.coldPins.push_back(std::move(shadowPin));
                        result.entries.push_back(ResidentPageLeaseEntry{
                            .blockKey = blockKeys[keyIdx],
                            .cacheGroup = group,
                            .cacheLevel = lvl,
                            .poolGroupIndex = pgIdx,
                            .slotId = sId,
                            .numTokensInBlock = page->numTokensInBlock,
                            .blockTokens = blkTokens,
                            .isCold = true,
                            .isColdShadow = true,
                        });
                        continue;
                    }
                }
                // Synchronize any in-flight prefill/H2D/sparse write-back before exposing the hot
                // VRAM_SEG / host-backed sparse slot to an external RDMA/NIXL reader.
                page->readyEvent.synchronize();
                lease.locks.push_back(lockInPlace(*page));
                result.entries.push_back(ResidentPageLeaseEntry{
                    .blockKey = blockKeys[keyIdx],
                    .cacheGroup = group,
                    .cacheLevel = kHotLevel,
                    .poolGroupIndex = storage.getPoolGroupIndex(kHotLevel, page->lifeCycle),
                    .slotId = page->slotId(),
                    .numTokensInBlock = page->numTokensInBlock,
                    .blockTokens = blkTokens,
                    .isCold = false,
                    .isColdShadow = false,
                });
            }
            else if (allowColdLevel && storage.cacheTier(page->cacheLevel) == CacheTier::HOST_MEM)
            {
                // E2: Pin directly in HOST_MEM without promoting back to GPU.
                auto pin = storage.pinColdSlot(*page);
                auto const lvl = pin->level;
                auto const pgIdx = pin->pgIdx;
                auto const sId = pin->slotId;
                lease.coldPins.push_back(std::move(pin));
                result.entries.push_back(ResidentPageLeaseEntry{
                    .blockKey = blockKeys[keyIdx],
                    .cacheGroup = group,
                    .cacheLevel = lvl,
                    .poolGroupIndex = pgIdx,
                    .slotId = sId,
                    .numTokensInBlock = page->numTokensInBlock,
                    .blockTokens = blkTokens,
                    .isCold = true,
                    .isColdShadow = false,
                });
            }
            else
            {
                result.missed.emplace_back(keyIdx, group);
            }
        }
    }

    if (!result.entries.empty())
    {
        result.contiguousSpans = buildContiguousSpans(result.entries);
        PageLeaseId const id = nextLeaseId();
        mLeases.emplace(id, std::move(lease));
        result.leaseId = id;
    }
    rollbackGuard.cancel();
    return result;
}

std::vector<bool> PageLeases::giveBack(std::vector<PageLeaseId> const& leases)
{
    KVCM2_API_GUARD();
    CudaContextScope const context(mManager.cudaContext());
    auto const apiLock = mManager.lockExclusive();
    std::vector<bool> wasOut;
    wasOut.reserve(leases.size());
    for (PageLeaseId const id : leases)
    {
        auto const it = mLeases.find(id);
        wasOut.push_back(it != mLeases.end());
        if (it == mLeases.end())
        {
            continue;
        }
        Lease lease = std::move(it->second);
        mLeases.erase(it);
        auto cleanupLease = FuncGuard(
            [&]()
            {
                for (auto const& lock : lease.locks)
                {
                    if (Page& page = *lock->page(); !page.isCommitted())
                    {
                        auto& own = static_cast<UncommittedPage&>(page);
                        if (own.kvCache != nullptr && !mapsPage(*own.kvCache, own))
                        {
                            own.kvCache = nullptr;
                        }
                    }
                }
                releaseLocks(lease.locks);
                for (auto& coldPin : lease.coldPins)
                {
                    if (coldPin)
                    {
                        mManager.storage().unpinColdSlot(coldPin);
                        coldPin.reset();
                    }
                }
                lease.coldPins.clear();
            });
        cleanupLease.run();
        if (lease.cache != nullptr && lease.exclusive && !hasLease(*lease.cache, /*exclusive=*/true))
        {
            lease.cache->_resumePublishing();
        }
    }
    return wasOut;
}

std::vector<bool> PageLeases::areOut(std::vector<PageLeaseId> const& leases) const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager.lockShared();
    std::vector<bool> out;
    out.reserve(leases.size());
    for (PageLeaseId const id : leases)
    {
        out.push_back(mLeases.count(id) != 0);
    }
    return out;
}

std::size_t PageLeases::count() const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager.lockShared();
    return mLeases.size();
}

bool PageLeases::lentFrom(KvCache const& cache) const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager.lockShared();
    return hasLease(cache, /*exclusive=*/false);
}

std::vector<TokenRange> PageLeases::written(CacheInstanceId cacheName, std::vector<PageRun> const& runs) const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager.lockShared();
    for (auto const& run : runs)
    {
        checkRun(run);
    }
    std::vector<TokenRange> result;
    KvCache const* const cache = find(cacheName);
    if (cache == nullptr || !admits(*cache, /*exclusive=*/false))
    {
        return result;
    }
    int const tokensPerBlock = cache->mTokensPerBlock;
    for (auto const& run : runs)
    {
        bool const isSsm = mManager.lifeCycles().isSsm(run.cacheGroup);
        bool extendsLast = false;
        for (std::size_t index = 0; index < run.pageIndices.size(); ++index)
        {
            Page const* const readablePage = leasablePage(*cache, run, index, /*exclusive=*/false);
            bool const readable = readablePage != nullptr;
            if (readable)
            {
                if (isSsm)
                {
                    int endpoint = cache->mHistoryLength;
                    if (readablePage->isCommitted())
                    {
                        auto const* cp = static_cast<CommittedPage const*>(readablePage);
                        if (cp->block != nullptr)
                        {
                            endpoint = cp->block->ordinal().value() * tokensPerBlock + cp->numTokensInBlock;
                        }
                    }
                    result.push_back(TokenRange{.cacheGroup = run.cacheGroup, .begin = endpoint, .end = endpoint});
                }
                else
                {
                    int const begin = (run.firstBlock.value() + static_cast<int>(index)) * tokensPerBlock;
                    int const end = std::min(begin + tokensPerBlock, cache->mHistoryLength);
                    if (extendsLast)
                    {
                        result.back().end = end;
                    }
                    else
                    {
                        result.push_back(TokenRange{.cacheGroup = run.cacheGroup, .begin = begin, .end = end});
                    }
                }
            }
            extendsLast = readable && !isSsm;
        }
    }
    return result;
}

bool PageLeases::bringsAllBelow(
    KvCache const& cache, Lease const& lease, int position, std::vector<TokenRange> const& arrived)
{
    auto const& lifeCycles = cache.mManager->lifeCycles();
    std::vector<Page const*> leased;
    leased.reserve(lease.locks.size());
    for (auto const& lock : lease.locks)
    {
        leased.push_back(lock->page().get());
    }
    std::sort(leased.begin(), leased.end());
    int const tokensPerBlock = cache.mTokensPerBlock;
    BlockOrdinal const numBlocks{(position + tokensPerBlock - 1) / tokensPerBlock};
    for (auto [cacheGroup, lifeCycle] : lifeCycles)
    {
        if (lifeCycles.isSsm(cacheGroup))
        {
            auto const* ssm = std::get_if<SsmLifeCycle>(&lifeCycle);
            if (position == 0 || (ssm != nullptr && (ssm->regionIndex.has_value() || isPrivateLifeCycle(*ssm))))
            {
                continue;
            }
            Page const* const page = blockPageGetPage(cache.mSsmBlocks[kDefaultBeamIndex][cacheGroup]).get();
            if (page != nullptr && page->isCommitted())
            {
                continue;
            }
            if (ssm != nullptr && ssm->reusePolicy == ReusePolicy::OPTIONAL && cache._recoversGroup(cacheGroup))
            {
                continue;
            }
            if (page == nullptr || !std::binary_search(leased.begin(), leased.end(), page)
                || !coversSsmCheckpoint(arrived, cacheGroup, position))
            {
                return false;
            }
            continue;
        }

        auto const behindWindow = cache._getStaleRange(cache.mHistoryLength, lifeCycle);
        for (BlockOrdinal ordinal{0}; ordinal < numBlocks; ++ordinal)
        {
            if (behindWindow.contains(ordinal))
            {
                continue;
            }
            Page const* const page
                = blockPageGetPage(cache.mBlocks[ordinal].pages[kDefaultBeamIndex][cacheGroup]).get();
            if (page != nullptr && page->isCommitted())
            {
                continue;
            }
            int const begin = ordinal.value() * tokensPerBlock;
            if (page == nullptr || !std::binary_search(leased.begin(), leased.end(), page)
                || !covers(arrived, cacheGroup, begin, std::min(begin + tokensPerBlock, position)))
            {
                return false;
            }
        }
    }
    return true;
}

std::optional<bool> PageLeases::takeContent(
    PageLeaseId leaseId, int position, std::vector<TokenRange> const& arrived, bool reusable)
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager.lockExclusive();
    auto const it = mLeases.find(leaseId);
    if (it == mLeases.end() || !it->second.exclusive)
    {
        return std::nullopt;
    }
    KvCache* const cache = it->second.cache;
    if (cache == nullptr || cache->mBeamWidth != BeamIndex{1})
    {
        return false;
    }
    if (!reusable)
    {
        cache->mReuseWithheld = true;
    }
    return position == cache->mHistoryLength && bringsAllBelow(*cache, it->second, position, arrived);
}

void PageLeases::cacheClosed(KvCache& cache) noexcept
{
    mNamedCaches.erase(cache.mInstanceId);
    for (auto& [id, lease] : mLeases)
    {
        if (lease.cache != &cache)
        {
            continue;
        }
        lease.cache = nullptr;
        for (auto const& lock : lease.locks)
        {
            if (!lock->page()->isCommitted())
            {
                static_cast<UncommittedPage&>(*lock->page()).kvCache = nullptr;
            }
        }
    }
}

void PageLeases::leakAll() noexcept
{
    if (!mLeases.empty() && new (std::nothrow) std::map<PageLeaseId, Lease>(std::move(mLeases)) != nullptr)
    {
        mLeases.clear();
    }
}

bool KvCache::_hasUncommittedBlockBehindWindow() const
{
    for (auto [lcIdx, lc] : mManager->lifeCycles())
    {
        if (mManager->lifeCycles().isSsm(lcIdx))
        {
            continue;
        }
        auto const staleRange = _getStaleRange(mHistoryLength, lc);
        if (std::max(staleRange.beg, BlockOrdinal{mNumCommittedBlocks}) < staleRange.end)
        {
            return true;
        }
    }
    return false;
}

void KvCache::_pausePublishing()
{
    TLLM_CHECK_DEBUG(mCommitState == CommitState::ALLOWED);
    mCommitState = CommitState::VIRTUAL_STOP;
    if (_hasUncommittedBlockBehindWindow())
    {
        mReuseWithheld = true;
        _onStopCommitting();
    }
    else
    {
        _dropPendingSsmSnapshot();
    }
}

void KvCache::_resumePublishing() noexcept
{
    if (mCommitState != CommitState::VIRTUAL_STOP || mReuseWithheld)
    {
        return;
    }
    if (static_cast<int>(mCommittedTokens.size()) / mTokensPerBlock > mNumCommittedBlocks)
    {
        mReuseWithheld = true;
        return;
    }
    if (_hasUncommittedBlockBehindWindow())
    {
        mReuseWithheld = true;
        return;
    }
    mCommitState = CommitState::ALLOWED;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
