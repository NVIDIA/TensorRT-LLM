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

#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/chainAway.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

static double nowSeconds()
{
    return static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
                                   .count())
        / 1e6;
}

// ---------------------------------------------------------------------------
// PageIndexConverter
// ---------------------------------------------------------------------------

std::vector<int> PageIndexConverter::operator()(
    std::vector<int> const& baseIndices, std::optional<PageIndexMode> indexMode, ScratchDesc const* scratch) const
{
    if (!indexMode.has_value())
    {
        if (scratch)
        {
            throw std::invalid_argument("index_mode must be provided when scratch is active");
        }
        indexMode = PageIndexMode::SHARED;
    }

    int appliedLayerOffset = (*indexMode == PageIndexMode::PER_LAYER) ? layerOffset : 0;
    int scratchPages = scratchPagesPerBlock;

    std::vector<int> result;
    result.reserve(baseIndices.size() * static_cast<size_t>(expansion));

    for (BlockOrdinal ordinal{0}; ordinal < BlockOrdinal{static_cast<int>(baseIndices.size())}; ++ordinal)
    {
        int index;
        if (scratch && scratch->range.contains(ordinal))
        {
            // Scratch block: slot IDs come from ScratchDesc, not base_indices.
            int blockPos = ordinal - scratch->range.beg;
            int totalOffset = blockPos * scratchPages;
            int slotIdx = totalOffset / scale;
            int slotId = scratch->slotIds[static_cast<size_t>(slotIdx)];
            int offset = totalOffset % scale;
            index = slotId * scale + (offset + appliedLayerOffset) % scale;
        }
        else if (baseIndices[toSizeT(ordinal)] == kBadPageIndex.value())
        {
            index = kBadPageIndex.value();
        }
        else
        {
            index = baseIndices[toSizeT(ordinal)] * scale + appliedLayerOffset;
        }
        for (int i = 0; i < expansion; ++i)
        {
            result.push_back(index != kBadPageIndex.value() ? index * expansion + i : kBadPageIndex.value());
        }
    }
    return result;
}

std::vector<int> PageIndexConverter::operator()(int baseIndex) const
{
    return operator()(std::vector<int>{baseIndex}, std::nullopt, nullptr);
}

// ---------------------------------------------------------------------------
// KvCacheManager
// ---------------------------------------------------------------------------

uint32_t KvCacheManager::numLiveManagers() noexcept
{
    return PoisonHold::count();
}

KvCacheManager::KvCacheManager(KVCacheManagerConfig const& config, std::shared_ptr<EventSink> eventSink,
    std::unique_ptr<IKvCacheColdPageCodec> coldPageCodec)
    : mConfig(config)
    , mLifeCycles(config)
    , mEventSink(std::move(eventSink))
    , mAvgReusedLength(0.9999)
    , mAvgSqrCapacity(0.9999)
    , mAvgSqrHistoryLength(0.9999)
{
    mConfig.validate();

    mRadixTree = std::make_shared<BlockRadixTree>(mLifeCycles, mConfig.tokensPerBlock, mEventSink);

    StorageConfig storageConfig = createStorageConfig(mConfig);
    mStorage = std::make_shared<StorageManager>(mLifeCycles, storageConfig, mConfig.tokensPerBlock,
        std::move(coldPageCodec), mConfig.swaScratchReuse, mConfig.typicalStep, mConfig.constraints,
        mConfig.initialPoolRatio, mEventSink, mConfig.maxUtilForResume);

    mTargetRatioListHot = _currentHotRatio();
    mTargetRatioListCold = _currentColdRatios();
    _resetIterationPeakNumBlocks();

    mLastAdjustmentTime = nowSeconds();
}

KvCacheManager::~KvCacheManager()
{
    KVCM2_POISON_ON_EXCEPT([this]() { shutdown(); });
}

void KvCacheManager::_checkNoLivingKvCaches(char const* api) const
{
    TLLM_CHECK_WITH_INFO(mLivingKvCaches.empty(),
        "%s with %zu KV cache(s) still open; close them (or drain the engine) first", api, mLivingKvCaches.size());
}

void KvCacheManager::shutdown()
{
    // Disposal, not work: a caller that detects corruption still has to be able to tear the
    // manager down, so this succeeds while poisoned instead of rejecting. The cleanup below is
    // skipped for the same reason every poisoned destructor skips its own -- the structures it
    // would walk are known to be inconsistent -- so the manager's memory is leaked deliberately.
    //
    // The latch is read under the lock because it is normally set by a thread holding it: a read
    // taken before blocking would only say the cache was intact before this call started waiting.
    auto const apiLock = lockExclusive();
    if (Poison::poisoned())
    {
        return;
    }
    _checkNoLivingKvCaches("shutdown()");
    TLLM_CHECK_DEBUG(mStorage);
    // Store ops still in flight read or write host-tier slots and the staging buffer that destroy() frees.
    detachStoreLevelIo();
    mStorage->releaseAllExternal();
    clearReusableBlocks();

    // Post-condition: after clearing all reusable blocks and with no active KvCaches,
    // no evictable pages should remain.
    for (auto const& lvl : mStorage->mLevels)
    {
        for (PoolGroupIndex pgIdx{0}; pgIdx < lvl.numPoolGroups(); ++pgIdx)
        {
            TLLM_CHECK_DEBUG(lvl.controller.numEvictablePages(pgIdx) == 0);
        }
    }

    mStorage->destroy();
}

void KvCacheManager::clearReusableBlocks()
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    _checkNoLivingKvCaches("clear_reusable_blocks()");
    TLLM_CHECK_DEBUG(mRadixTree);
    mRadixTree->clear();
}

KvCacheManager::CommittedDropCounts KvCacheManager::dropCommittedBlocks(
    ReuseScope const& reuseScope, TokenSpan tokens, bool knownNoDigest, std::vector<int> const& blockRanges)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    if (blockRanges.size() % 2 != 0)
    {
        throw std::invalid_argument("dropCommittedBlocks: block ranges come in (begin, end) pairs");
    }
    CommittedDropCounts counts{};
    std::vector<Block*> const blocks = mRadixTree->walkFullBlocks(reuseScope, tokens, knownNoDigest);
    counts.matchedBlocks = static_cast<int>(blocks.size());
    // Strong references first: dropping one page can detach the rest of its subtree (whose blocks
    // then release their pages), so no Block* is read after the first drop.
    std::vector<SharedPtr<CommittedPage>> pages;
    for (size_t r = 0; r < blockRanges.size(); r += 2)
    {
        int const lo = std::max(blockRanges[r], 0);
        int const hi = std::min(blockRanges[r + 1], counts.matchedBlocks);
        for (int b = lo; b < hi; ++b)
        {
            Block* const blk = blocks[static_cast<size_t>(b)];
            for (LifeCycleId lc{0}; lc < mRadixTree->numLifeCycles(); ++lc)
            {
                CommittedPage* const page = blk->getPage(lc);
                if (page != nullptr)
                {
                    pages.push_back(dynamicPointerCast<CommittedPage>(page->sharedFromThis()));
                }
            }
        }
    }
    for (auto const& page : pages)
    {
        if (!page)
        {
            continue;
        }
        if (page->status() != PageStatus::DROPPABLE)
        {
            ++counts.held;
        }
        else if (!page->scheduledForEviction())
        {
            ++counts.unqueued;
        }
        else
        {
            page->manager->excludeFromEviction(*page);
            ++counts.dropped;
        }
    }
    pages.clear(); // the drops take effect here: pages unlink from the tree, slots go back to the pool
    return counts;
}

KvCacheManager::CommittedPriorityCounts KvCacheManager::reprioritizeCommittedBlocks(ReuseScope const& reuseScope,
    TokenSpan tokens, bool knownNoDigest, std::vector<int> const& blockRanges, Priority priority)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    if (blockRanges.size() % 2 != 0)
    {
        throw std::invalid_argument("reprioritizeCommittedBlocks: block ranges come in (begin, end) pairs");
    }
    if (priority < kPriorityMin || priority > kPriorityMax)
    {
        throw std::invalid_argument("reprioritizeCommittedBlocks: priority out of range");
    }
    CommittedPriorityCounts counts{};
    std::vector<Block*> const blocks = mRadixTree->walkFullBlocks(reuseScope, tokens, knownNoDigest);
    counts.matchedBlocks = static_cast<int>(blocks.size());
    for (size_t r = 0; r < blockRanges.size(); r += 2)
    {
        int const lo = std::max(blockRanges[r], 0);
        int const hi = std::min(blockRanges[r + 1], counts.matchedBlocks);
        for (int b = lo; b < hi; ++b)
        {
            Block* const blk = blocks[static_cast<size_t>(b)];
            for (LifeCycleId lc{0}; lc < mRadixTree->numLifeCycles(); ++lc)
            {
                CommittedPage* const page = blk->getPage(lc);
                if (page == nullptr)
                {
                    continue;
                }
                if (page->priority == priority)
                {
                    ++counts.unchanged;
                }
                else if (page->status() != PageStatus::DROPPABLE)
                {
                    page->priority = priority; // scheduled under it when the request releases it
                    ++counts.held;
                }
                else if (!page->scheduledForEviction())
                {
                    page->priority = priority;
                    ++counts.unqueued;
                }
                else
                {
                    // Out of the queue and back in under the new priority, a strong reference across: the queue's
                    // is the page's only owner, and nothing may drop it in between.
                    SharedPtr<Page> const keep = page->sharedFromThis();
                    page->manager->excludeFromEviction(*page);
                    page->priority = priority;
                    page->manager->scheduleForEviction(*page);
                    ++counts.requeued;
                }
            }
        }
    }
    return counts;
}

std::vector<uint64_t> KvCacheManager::borrowExternalPages(
    LifeCycleId lifeCycle, int count, Priority priority, Priority floor, CudaStream stream)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return mStorage->borrowExternal(lifeCycle, static_cast<SlotCount>(count), priority, floor, stream);
}

std::vector<bool> KvCacheManager::holdExternalPages(std::vector<uint64_t> const& tags)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return mStorage->holdExternal(tags);
}

int KvCacheManager::unholdExternalPages(std::vector<uint64_t> const& tags, Priority priority, CudaStream stream)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return static_cast<int>(mStorage->unholdExternal(tags, priority, stream));
}

int KvCacheManager::releaseExternalPages(std::vector<uint64_t> const& tags, CudaStream stream)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return static_cast<int>(mStorage->releaseExternal(tags, stream));
}

std::vector<uint64_t> KvCacheManager::takeRevokedExternalPages()
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return mStorage->takeRevokedExternal();
}

std::vector<int64_t> KvCacheManager::externalPageSlotIds(std::vector<uint64_t> const& tags)
{
    KVCM2_REJECT_IF_POISONED();
    // Exclusive: reading a WeakPtr takes a (non-atomic) reference.
    auto const apiLock = lockExclusive();
    return mStorage->externalSlotIds(tags);
}

int KvCacheManager::numExternalPages() const
{
    auto const apiLock = lockShared();
    return static_cast<int>(mStorage->numExternalPages());
}

int KvCacheManager::numEvictablePagesBelow(LifeCycleId lifeCycle, Priority bound) const
{
    auto const apiLock = lockShared();
    return static_cast<int>(mStorage->numEvictableBelow(lifeCycle, bound));
}

std::pair<uintptr_t, int64_t> KvCacheManager::externalPageGenerations(LifeCycleId lifeCycle)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return mStorage->externalGenerations(lifeCycle);
}

std::shared_ptr<KvCache> KvCacheManager::createKvCache(ReuseScope reuseScope, TokenSpan inputTokens,
    std::optional<RequestIdType> id, KvCache::PriorityCb priorityCb, std::optional<int> expectedPromptLength,
    std::optional<bool> textOnly, bool enableRequestStats)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    if (!priorityCb)
    {
        priorityCb = [](BlockOrdinal, LifeCycleId) { return kPriorityDefault; };
    }

    if (!expectedPromptLength.has_value() && inputTokens.size() != 0)
    {
        expectedPromptLength = static_cast<int>(inputTokens.size());
    }

    // Compute the reuse match once here (shared conceptually with probeReuse) and
    // hand it to the KvCache, rather than having the cache re-walk the radix tree.
    // Mirrors Python KVCacheManager.allocate() passing a ReuseMatch into _KVCache.
    std::optional<BlockRadixTree::ReuseMatch> reuseMatch;
    if (inputTokens.size() != 0)
    {
        // Store tier degrade fault mode: the match must see the latest store op outcomes (no-op otherwise).
        mStorage->reapStoreOps();
        reuseMatch = matchReuse(reuseScope, inputTokens, textOnly.value_or(this->textOnly()));
    }

    return std::make_shared<KvCache>(*this, std::move(reuseScope), std::move(reuseMatch), std::move(id),
        std::move(priorityCb), expectedPromptLength, textOnly, enableRequestStats);
}

BlockRadixTree::ReuseMatch KvCacheManager::matchReuse(
    ReuseScope const& reuseScope, TokenSpan inputTokens, bool knownNoDigest) const
{
    KVCM2_REJECT_IF_POISONED();
    return mRadixTree->match(reuseScope, inputTokens, knownNoDigest, enablePartialMatch(), mConfig.reuseMatchBackoff);
}

int KvCacheManager::probeReuse(ReuseScope reuseScope, TokenSpan inputTokens, bool knownNoDigest) const
{
    KVCM2_REJECT_IF_POISONED();
    // Shared: the traversal is read-only and the matched Block* never escape this call.
    auto const apiLock = lockShared();
    return matchReuse(reuseScope, inputTokens, knownNoDigest).numTokens;
}

std::optional<BlockKey> KvCacheManager::probeFirstNewBlockKey(
    ReuseScope reuseScope, TokenSpan inputTokens, bool knownNoDigest) const
{
    // The matched Block* remain protected until the key has been copied out.
    // Call matchReuse directly: probeReuse would nest shared-lock acquisitions.
    auto const apiLock = lockShared();
    auto const match = matchReuse(reuseScope, inputTokens, knownNoDigest);
    int const blockSize = tokensPerBlock();
    int const blockIndex = match.numTokens / blockSize;
    size_t const begin = static_cast<size_t>(blockIndex) * static_cast<size_t>(blockSize);
    if (begin + static_cast<size_t>(blockSize) > static_cast<size_t>(inputTokens.size()))
    {
        return std::nullopt;
    }

    // Derive the boundary from the final, pruned match, not the raw token path.
    // A partial match can end in a block with a different suffix, so only the
    // preceding fully matched block supplies the query's exact prefix key.
    BlockKey const previousKey
        = blockIndex == 0 ? RootBlock::makeKey(reuseScope) : match.blocks[BlockOrdinal{blockIndex - 1}]->key;
    return Block::makeKey(previousKey, inputTokens.begin() + begin, static_cast<size_t>(blockSize), knownNoDigest);
}

BlockRadixTree::AwayMatch KvCacheManager::probeAway(
    ReuseScope reuseScope, TokenSpan inputTokens, bool knownNoDigest) const
{
    KVCM2_REJECT_IF_POISONED();
    // Shared: the traversal is read-only and the matched Block* never escape this call.
    auto const apiLock = lockShared();
    return mRadixTree->matchAway(
        reuseScope, inputTokens, knownNoDigest, enablePartialMatch(), mConfig.reuseMatchBackoff);
}

std::shared_ptr<ReturnSlotReserve> KvCacheManager::createReturnSlotReserve(SlotCount targetSlots)
{
    KVCM2_REJECT_IF_POISONED();
    auto const fullLc = moveableFullAttentionLifeCycle(mLifeCycles);
    if (!fullLc.has_value())
    {
        return nullptr;
    }
    if (weak_from_this().expired())
    {
        // The reserve and its destinations keep the manager alive through shared_from_this().
        throw LogicError("createReturnSlotReserve: the KvCacheManager must be owned by a std::shared_ptr");
    }
    return std::make_shared<ReturnSlotReserve>(*this, *fullLc, targetSlots);
}

// ---- Memory pool queries --------------------------------------------------

MemAddress KvCacheManager::getMemPoolBaseAddress(
    LayerId layerId, DataRole role, std::optional<PageIndexMode> indexMode) const
{
    auto const& attr = mStorage->getBufferAttr(layerId, role);

    if (!indexMode.has_value())
    {
        if (mConfig.enableSwaScratchReuse())
        {
            throw std::invalid_argument("index_mode must be provided when SWA scratch reuse is enabled");
        }
        indexMode = PageIndexMode::SHARED;
    }

    PoolGroupIndex pgIdx = mStorage->getPoolGroupIndex(attr.lifeCycleId);
    MemAddress addr = mStorage->getMemPoolBaseAddress(pgIdx, attr.poolIndex);
    if (*indexMode == PageIndexMode::SHARED)
    {
        addr = MemAddress(addr + attr.offset);
    }
    return addr;
}

int KvCacheManager::getPageStride(LayerId layerId, DataRole role) const
{
    auto const& attr = mStorage->getBufferAttr(layerId, role);
    return exactDiv(static_cast<int>(attr.size), attr.expansion);
}

size_t KvCacheManager::getPageIndexUpperBound(LayerId layerId, DataRole role) const
{
    auto const apiLock = lockShared();
    auto const& attr = mStorage->getBufferAttr(layerId, role);
    LifeCycleId lc = attr.lifeCycleId;
    PoolGroupIndex pg = mStorage->getPoolGroupIndex(lc);
    SlotCount const numSlots = mStorage->numSlots(pg, kHotLevel);
    auto slotSizes = mStorage->slotSize(pg);
    size_t slotSize = slotSizes.at(attr.poolIndex);
    return (exactDiv(slotSize, attr.size) * slotCountToSizeT(numSlots) - exactDiv(attr.offset, attr.size))
        * static_cast<size_t>(attr.expansion);
}

int KvCacheManager::getPageIndexScale(LayerId layerId, DataRole role) const
{
    auto const& attr = mStorage->getBufferAttr(layerId, role);
    return mStorage->mSlotToPageIndices.at(attr.lifeCycleId).at(attr.poolIndex);
}

bool KvCacheManager::isSparse(LayerId layerId, DataRole role) const
{
    auto const& attr = mStorage->getBufferAttr(layerId, role);
    auto const* attn = std::get_if<AttnLifeCycle>(&mLifeCycles[attr.lifeCycleId]);
    return attn && attn->isSparse;
}

PageIndexConverter KvCacheManager::getPageIndexConverter(LayerId layerId, DataRole role) const
{
    auto const& attr = mStorage->getBufferAttr(layerId, role);
    auto const& layerAttr = mStorage->getLayerAttr(layerId);
    int scale = mStorage->mSlotToPageIndices.at(attr.lifeCycleId).at(attr.poolIndex);
    int offset = exactDiv(static_cast<int>(attr.offset), static_cast<int>(attr.size));
    int scratchPages = layerAttr.slotUtil.at(attr.poolIndex);
    return PageIndexConverter{scale, attr.expansion, offset, scratchPages};
}

std::optional<bool> KvCacheManager::supportsIndexMode(PageIndexMode mode) const
{
    switch (mode)
    {
    case PageIndexMode::PER_LAYER: return true;
    case PageIndexMode::SHARED: return mConfig.enableSwaScratchReuse() ? std::optional<bool>(std::nullopt) : true;
    }
    return std::nullopt;
}

// ---- getAggregatedPages ---------------------------------------------------

std::vector<AggregatedPageDesc> KvCacheManager::getAggregatedPages(std::vector<BufferId> const& buffers) const
{
    auto const apiLock = lockShared();
    using Key = std::pair<LifeCycleId, PoolIndex>;

    struct Entry
    {
        size_t start;
        size_t end;
        ExpandedBuffer eb;
    };

    std::map<Key, std::vector<Entry>> groups;

    for (auto const& bufferId : buffers)
    {
        auto it = mStorage->mBufferAttr.find(bufferId);
        if (it == mStorage->mBufferAttr.end())
            throw std::out_of_range("getAggregatedPages: unknown buffer id");

        auto const& attr = it->second;
        size_t start = attr.offset;
        size_t end = attr.offset + attr.size;
        Key key{attr.lifeCycleId, attr.poolIndex};
        groups[key].push_back({start, end, ExpandedBuffer{bufferId, attr.expansion}});
    }

    std::vector<AggregatedPageDesc> result;
    for (auto& [key, entries] : groups)
    {
        auto [lifeCycleId, poolIdx] = key;
        auto pgIdx = mStorage->getPoolGroupIndex(lifeCycleId);

        std::sort(entries.begin(), entries.end(), [](Entry const& a, Entry const& b) { return a.start < b.start; });

        auto const poolBase = mStorage->getMemPoolBaseAddress(pgIdx, poolIdx);
        size_t stride = mStorage->slotSize(pgIdx).at(poolIdx);

        auto flush
            = [&, lifeCycleId = lifeCycleId](size_t start, size_t end, std::vector<ExpandedBuffer>& buffersInRange)
        {
            result.push_back(AggregatedPageDesc{
                MemAddress(poolBase + start), end - start, stride, lifeCycleId, std::move(buffersInRange)});
        };

        size_t currentStart = entries.front().start;
        size_t currentEnd = entries.front().end;
        std::vector<ExpandedBuffer> currentBuffers{entries.front().eb};
        for (size_t i = 1; i < entries.size(); ++i)
        {
            if (entries[i].start == currentEnd)
            {
                currentEnd = entries[i].end;
                currentBuffers.push_back(entries[i].eb);
                continue;
            }

            flush(currentStart, currentEnd, currentBuffers);
            currentStart = entries[i].start;
            currentEnd = entries[i].end;
            currentBuffers = {entries[i].eb};
        }
        flush(currentStart, currentEnd, currentBuffers);
    }

    return result;
}

// ---- Pool group layout -----------------------------------------------------

TypedVec<PoolGroupIndex, PoolGroupDesc> KvCacheManager::poolGroupDescs() const
{
    // Shared: PoolGroupDesc carries numSlots, which _adjustLevel changes on a pool resize.
    auto const apiLock = lockShared();
    return mStorage->poolGroupDescs();
}

// ---- Query / info ---------------------------------------------------------

int KvCacheManager::tokensPerBlock() const noexcept
{
    return mRadixTree->tokensPerBlock();
}

bool KvCacheManager::enablePartialMatch() const noexcept
{
    return mConfig.enablePartialReuse;
}

bool KvCacheManager::enablePartialCommit() const noexcept
{
    return mConfig.enablePartialCommit;
}

int KvCacheManager::numLayers() const noexcept
{
    return static_cast<int>(mStorage->layerToLifeCycleIds().size());
}

std::vector<LayerId> KvCacheManager::layerIds() const
{
    std::vector<LayerId> ids;
    for (auto const& [lid, lc] : mStorage->layerToLifeCycleIds())
        ids.push_back(lid);
    return ids;
}

LayerGroupId KvCacheManager::getLayerGroupId(LayerId layerId) const
{
    return mStorage->layerToLifeCycleIds().at(layerId);
}

TypedVec<LayerGroupId, std::vector<LayerId>> KvCacheManager::layerGrouping() const
{
    LifeCycleId numLc = mLifeCycles.size();
    TypedVec<LayerGroupId, std::vector<LayerId>> result(numLc);
    for (auto const& [lid, lc] : mStorage->layerToLifeCycleIds())
    {
        result.at(lc).push_back(lid);
    }
    return result;
}

// ---- Resize ---------------------------------------------------------------

bool KvCacheManager::resize(CacheLevel level, size_t quota, bool bestEfforts)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    if (auto const storeLevel = mStorage->storeLevel();
        storeLevel.has_value() && (level == *storeLevel || level + 1 == *storeLevel))
    {
        throw std::invalid_argument(
            "Cache level " + std::to_string(level.value()) + " is not resizable while the store level is attached");
    }
    // Defragmentation relocates pages; slots lent outside the tree (external pages) must not move.
    TLLM_CHECK_WITH_INFO(mStorage->numExternalPages() == 0,
        "level adjustment with %lld external page(s) lent; release them first",
        static_cast<long long>(mStorage->numExternalPages()));
    // Same precondition as adjust(): _adjustLevel may defragment, invalidating any page index an
    // ACTIVE cache holds.
    for (KvCache* kvc : mLivingKvCaches)
        TLLM_CHECK_WITH_INFO(kvc->status() == KvCache::Status::SUSPENDED,
            "level adjustment requires every KvCache to be SUSPENDED: _adjustLevel may "
            "defragment, which relocates pages and invalidates indices an ACTIVE cache holds");
    if (bestEfforts)
        throw std::runtime_error("best_efforts resize not implemented");
    try
    {
        _adjustLevel(level, quota);
        return true;
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING("Failed to resize cache level %d to %zu: %s", level.value(), quota, e.what());
        return false;
    }
}

size_t KvCacheManager::getQuota(CacheLevel level) const
{
    auto const apiLock = lockShared();
    return mStorage->mLevels.at(level).storage->totalQuota();
}

// ---- Statistics ----------------------------------------------------------

void KvCacheManager::commitStats(
    KVCacheStatsDelta const& stats, IterationStatsByLifeCycle const& iterationStatsByLifeCycle)
{
    if (!mConfig.enableStats)
    {
        return;
    }

    _updateIterationPeakNumBlocks();
    mCommittedStats.add(stats);
    for (auto const& [lifeCycle, iterationStats] : iterationStatsByLifeCycle)
    {
        if (!iterationStats.empty())
        {
            mIterationStatsByLifeCycle[lifeCycle].add(iterationStats);
        }
    }
}

KVCacheStatsDelta KvCacheManager::getCommittedStats() const
{
    auto const apiLock = lockShared();
    return mCommittedStats.copy();
}

IterationStatsByLifeCycle KvCacheManager::getAndResetIterationStats()
{
    auto const apiLock = lockExclusive();
    IterationStatsByLifeCycle stats;
    for (auto const& [lifeCycle, delta] : mIterationStatsByLifeCycle)
    {
        if (!delta.empty())
        {
            stats.emplace(lifeCycle, delta.copy());
        }
    }
    mIterationStatsByLifeCycle.clear();
    return stats;
}

void KvCacheManager::commitSsmSnapshotIterationStats(SsmSnapshotIterationStatsByLifeCycle const& statsByLifeCycle)
{
    if (!mConfig.enableStats)
    {
        return;
    }
    for (auto const& [lifeCycle, iterationStats] : statsByLifeCycle)
    {
        if (!iterationStats.empty())
        {
            mSsmSnapshotIterationStatsByLifeCycle[lifeCycle].add(iterationStats);
        }
    }
}

SsmSnapshotIterationStatsByLifeCycle KvCacheManager::getAndResetSsmSnapshotIterationStats()
{
    auto const lock = lockExclusive();
    SsmSnapshotIterationStatsByLifeCycle stats;
    for (auto const& [lifeCycle, delta] : mSsmSnapshotIterationStatsByLifeCycle)
    {
        if (!delta.empty())
        {
            stats.emplace(lifeCycle, delta.copy());
        }
    }
    mSsmSnapshotIterationStatsByLifeCycle.clear();
    return stats;
}

TypedVec<PoolGroupIndex, StorageStatistics> KvCacheManager::getStorageStatistics(CacheLevel cacheLevel) const
{
    auto const apiLock = lockShared();
    TypedVec<PoolGroupIndex, StorageStatistics> result;
    PoolGroupIndex const numPoolGroups = mStorage->numPoolGroups(cacheLevel);
    result.reserve(numPoolGroups);
    for (PoolGroupIndex poolGroup{0}; poolGroup < numPoolGroups; ++poolGroup)
    {
        result.push_back(mStorage->getStatistics(cacheLevel, poolGroup));
    }
    return result;
}

TypedVec<LifeCycleId, PoolGroupIndex> KvCacheManager::getLifeCyclePoolGroupIndices(CacheLevel cacheLevel) const
{
    TypedVec<LifeCycleId, PoolGroupIndex> result;
    result.reserve(mLifeCycles.size());
    for (LifeCycleId lifeCycle{0}; lifeCycle < mLifeCycles.size(); ++lifeCycle)
    {
        result.push_back(mStorage->getPoolGroupIndex(cacheLevel, lifeCycle));
    }
    return result;
}

void KvCacheManager::commitReusedBlocksByLevel(ReusedBlocksByLevelByLifeCycle const& byLifeCycle)
{
    for (auto const& [lifeCycle, byLevel] : byLifeCycle)
    {
        if (!byLevel.empty())
        {
            mIterReusedBlocksByLevel[lifeCycle].add(byLevel);
        }
    }
}

ReusedBlocksByLevelByLifeCycle KvCacheManager::getAndResetIterationReusedBlocksByLevel()
{
    auto const apiLock = lockExclusive();
    ReusedBlocksByLevelByLifeCycle byLifeCycle;
    byLifeCycle.swap(mIterReusedBlocksByLevel);
    return byLifeCycle;
}

void KvCacheManager::recordRequestSuspended()
{
    auto const apiLock = lockExclusive();
    if (!mConfig.enableStats)
    {
        return;
    }
    ++mIterSuspendedRequests;
}

void KvCacheManager::recordRequestResumed()
{
    auto const apiLock = lockExclusive();
    if (!mConfig.enableStats)
    {
        return;
    }
    ++mIterResumedRequests;
}

void KvCacheManager::recordDiskPrefetchBlocks(int64_t numBlocks)
{
    TLLM_CHECK_DEBUG(numBlocks >= 0);
    if (!mConfig.enableStats)
    {
        return;
    }
    mIterDiskPrefetchBlocks += numBlocks;
}

int64_t KvCacheManager::getAndResetIterationDiskPrefetchBlocks()
{
    auto const apiLock = lockExclusive();
    auto const numBlocks = mIterDiskPrefetchBlocks;
    mIterDiskPrefetchBlocks = 0;
    return numBlocks;
}

void KvCacheManager::commitCachedTokensByLevel(CountsByLevel const& counts)
{
    TLLM_CHECK_DEBUG(std::all_of(counts.begin(), counts.end(), [](int64_t count) { return count >= 0; }));
    if (!mConfig.enableStats)
    {
        return;
    }
    addCountsByLevel(mIterCachedTokensByLevel, counts);
}

void KvCacheManager::recordRemoteHostHitTokens(int64_t numTokens) noexcept
{
    if (numTokens > 0)
    {
        mRemoteHostHitTokens.fetch_add(static_cast<uint64_t>(numTokens), std::memory_order_relaxed);
    }
}

KvCacheManager::RemoteHostTierStats KvCacheManager::remoteHostTierStats() const noexcept
{
    return {mStorage->remoteHostStats(), mRemoteHostHitTokens.load(std::memory_order_relaxed)};
}

std::vector<std::pair<MemAddress, size_t>> KvCacheManager::remoteHostAddressRanges() const
{
    return mStorage->remoteHostAddressRanges();
}

// ---- Store level -----------------------------------------------------------

void KvCacheManager::attachStoreLevelIo(std::uintptr_t table)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    StorageManager& storage = *mStorage;
    auto const storeLevel = storage.storeLevel();
    if (!storeLevel.has_value())
    {
        throw std::invalid_argument("attach_store_level_io: no store level is configured");
    }
    if (storage.storeIo().attached())
    {
        throw std::invalid_argument("attach_store_level_io: the store level IO is already attached");
    }

    // Every range a store op reads or writes: the host level's pools (H<->S rows point into them) and the page
    // staging buffer (G<->S rows point into it).
    std::vector<std::pair<MemAddress, size_t>> ranges;
    auto& hostStorage = *storage.mLevels.at(*storeLevel - 1).storage;
    for (PoolGroupIndex pgIdx{0}; pgIdx < hostStorage.numPoolGroups(); ++pgIdx)
    {
        auto const* hostGroup = dynamic_cast<HostPoolGroup const*>(&hostStorage.poolGroup(pgIdx));
        TLLM_CHECK_WITH_INFO(hostGroup != nullptr, "the level above the store level is not a local host level");
        for (PoolIndex poolIdx{0}; poolIdx < hostGroup->numPools(); ++poolIdx)
        {
            HostMem const* memory = hostGroup->hostMem(poolIdx);
            ranges.emplace_back(memory->address(), memory->size());
        }
    }
    auto const staging = storage.pageStagingRange();
    TLLM_CHECK_WITH_INFO(staging.second > 0, "the store level has no page staging buffer");
    ranges.push_back(staging);

    StoreLevelLayout layout;
    auto& storeStorage = *storage.mLevels.at(*storeLevel).storage;
    for (PoolGroupIndex pgIdx{0}; pgIdx < storeStorage.numPoolGroups(); ++pgIdx)
    {
        auto const sizes = storeStorage.slotSize(pgIdx);
        layout.slotBytes.push_back(std::accumulate(sizes.begin(), sizes.end(), uint64_t{0}));
        layout.numSlots.push_back(static_cast<uint64_t>(storeStorage.numSlots(pgIdx)));
    }
    storage.storeIo().attach(reinterpret_cast<TllmKvStoreLevelIoV1 const*>(table), ranges, layout);
}

void KvCacheManager::detachStoreLevelIo(double timeoutS)
{
    auto const apiLock = lockExclusive();
    if (!mStorage->storeLevel().has_value())
    {
        return;
    }
    mStorage->storeIo().detach(timeoutS);
}

SlotCount KvCacheManager::keepFreeBytes(CacheLevel level, size_t bytes)
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    return mStorage->keepFreeBytes(level, bytes);
}

StoreLevelStatsAll KvCacheManager::storeLevelStats() const noexcept
{
    StoreLevelStatsAll stats;
    stats.storage = mStorage->storeLevelStats();
    if (stats.storage.level >= 0)
    {
        auto const [attached, io] = mStorage->storeIo().ioStats();
        stats.ioAttached = attached;
        stats.io = io;
    }
    return stats;
}

CountsByLevel KvCacheManager::getAndResetIterationCachedTokensByLevel()
{
    auto const apiLock = lockExclusive();
    CountsByLevel counts;
    std::swap(counts, mIterCachedTokensByLevel);
    return counts;
}

StorageManager::DemotionStats KvCacheManager::demotionStats() const
{
    auto const apiLock = lockShared();
    return mStorage->demotionStats();
}

std::pair<int64_t, int64_t> KvCacheManager::getAndResetIterationSuspendResumeStats()
{
    auto const apiLock = lockExclusive();
    // Suspend/resume is a per-request, manager-level event (not per-pool-group), so it
    // is drained alongside getAndResetIterationStats once per iteration-stats fetch.
    auto const suspended = mIterSuspendedRequests;
    auto const resumed = mIterResumedRequests;
    mIterSuspendedRequests = 0;
    mIterResumedRequests = 0;
    return {suspended, resumed};
}

PeakBlockStatsByCacheLevel KvCacheManager::_currentBlockStatsByCacheLevel() const
{
    PeakBlockStatsByCacheLevel result(mStorage->numCacheLevels());
    for (CacheLevel cacheLevel{0}; cacheLevel < mStorage->numCacheLevels(); ++cacheLevel)
    {
        auto& levelStats = result[cacheLevel];
        levelStats.resize(mStorage->numPoolGroups(cacheLevel));
        for (PoolGroupIndex poolGroup{0}; poolGroup < mStorage->numPoolGroups(cacheLevel); ++poolGroup)
        {
            auto const stats = mStorage->getStatistics(cacheLevel, poolGroup);
            levelStats[poolGroup] = {stats.available(), stats.unavailable(), stats.evictable};
        }
    }
    return result;
}

void KvCacheManager::_resetIterationPeakNumBlocks(std::optional<CacheLevel> cacheLevel)
{
    if (!cacheLevel.has_value())
    {
        mIterationPeakNumBlocksByCacheLevel = _currentBlockStatsByCacheLevel();
        return;
    }

    PeakBlockStatsByPoolGroup levelStats(mStorage->numPoolGroups(*cacheLevel));
    for (PoolGroupIndex poolGroup{0}; poolGroup < mStorage->numPoolGroups(*cacheLevel); ++poolGroup)
    {
        auto const stats = mStorage->getStatistics(*cacheLevel, poolGroup);
        levelStats[poolGroup] = {stats.available(), stats.unavailable(), stats.evictable};
    }
    mIterationPeakNumBlocksByCacheLevel[*cacheLevel] = std::move(levelStats);
}

void KvCacheManager::_updateIterationPeakNumBlocks()
{
    auto const current = _currentBlockStatsByCacheLevel();
    for (CacheLevel cacheLevel{0}; cacheLevel < current.size(); ++cacheLevel)
    {
        auto& peakLevel = mIterationPeakNumBlocksByCacheLevel[cacheLevel];
        for (PoolGroupIndex poolGroup{0}; poolGroup < current[cacheLevel].size(); ++poolGroup)
        {
            auto& peak = peakLevel[poolGroup];
            auto const& value = current[cacheLevel][poolGroup];
            peak.available = std::max(peak.available, value.available);
            peak.unavailable = std::max(peak.unavailable, value.unavailable);
            peak.evictable = std::max(peak.evictable, value.evictable);
        }
    }
}

PeakBlockStatsByPoolGroup KvCacheManager::getAndResetIterationPeakBlockStats(CacheLevel cacheLevel)
{
    // Exclusive: samples live storage, then resets the accumulator.
    auto const apiLock = lockExclusive();
    _updateIterationPeakNumBlocks();
    PeakBlockStatsByPoolGroup peak = mIterationPeakNumBlocksByCacheLevel.at(cacheLevel);
    _resetIterationPeakNumBlocks(cacheLevel);
    return peak;
}

PeakBlockStatsByCacheLevel KvCacheManager::getAndResetIterationPeakBlockStatsByLevel()
{
    auto const apiLock = lockExclusive();
    _updateIterationPeakNumBlocks();
    PeakBlockStatsByCacheLevel peak = mIterationPeakNumBlocksByCacheLevel;
    _resetIterationPeakNumBlocks();
    return peak;
}

void KvCacheManager::markStatsDirty(std::optional<RequestIdType> kvCacheId)
{
    auto const apiLock = lockExclusive();
    if (kvCacheId.has_value())
    {
        mDirtyStatsKvCacheIds.insert(*kvCacheId);
    }
}

void KvCacheManager::clearStatsDirty(std::optional<RequestIdType> kvCacheId)
{
    auto const apiLock = lockExclusive();
    if (kvCacheId.has_value())
    {
        mDirtyStatsKvCacheIds.erase(*kvCacheId);
    }
}

std::unordered_set<RequestIdType> KvCacheManager::getDirtyStatsKvCacheIds() const
{
    auto const apiLock = lockShared();
    return mDirtyStatsKvCacheIds;
}

void KvCacheManager::markStatsExcluded(std::optional<RequestIdType> kvCacheId)
{
    auto const apiLock = lockExclusive();
    if (kvCacheId.has_value())
    {
        mStatsExcludedKvCacheIds.insert(*kvCacheId);
        clearStatsDirty(kvCacheId);
    }
}

void KvCacheManager::clearStatsExcluded(std::optional<RequestIdType> kvCacheId)
{
    auto const apiLock = lockExclusive();
    if (kvCacheId.has_value())
    {
        mStatsExcludedKvCacheIds.erase(*kvCacheId);
    }
}

bool KvCacheManager::isStatsExcluded(std::optional<RequestIdType> kvCacheId) const
{
    auto const apiLock = lockShared();
    return kvCacheId.has_value() && mStatsExcludedKvCacheIds.find(*kvCacheId) != mStatsExcludedKvCacheIds.end();
}

TypedVec<CacheLevel, CacheTier> KvCacheManager::cacheTierList() const
{
    TypedVec<CacheLevel, CacheTier> result;
    result.reserve(mStorage->mLevels.size());
    for (auto const& lvl : mStorage->mLevels)
    {
        result.push_back(lvl.cacheTier);
    }
    return result;
}

std::vector<BufferId> KvCacheManager::allBufferIds() const
{
    std::vector<BufferId> result;
    result.reserve(mStorage->mBufferAttr.size());
    for (auto const& item : mStorage->mBufferAttr)
        result.push_back(item.first);
    return result;
}

int KvCacheManager::clampMaxSeqLenForMem(int batchSize, int tokenNumUpperBound) const
{
    auto const apiLock = lockShared();
    TLLM_CHECK_DEBUG(batchSize > 0);
    int tokPerBlock = tokensPerBlock();
    PoolGroupIndex numPg = mStorage->numPoolGroups();
    auto const& lcs = mLifeCycles;
    auto const& lcGrouping = mStorage->lifeCycleGrouping(kHotLevel);

    // Remaining slot counts per pool group.
    TypedVec<PoolGroupIndex, SlotCount> remainingSlots(numPg);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        remainingSlots[pgIdx] = mStorage->numSlots(pgIdx);
    }

    // Compute required slot counts per pool group for a given seq_len.
    auto getNumSlots = [&](int seqLen) -> TypedVec<PoolGroupIndex, SlotCount>
    {
        TypedVec<PoolGroupIndex, SlotCount> ret(numPg, 0);
        for (LifeCycleId lifeCycleId{0}; lifeCycleId < lcs.size(); ++lifeCycleId)
        {
            auto staleRange = getStaleRange(lcs[lifeCycleId], seqLen, tokPerBlock);
            int numStaleBlocks = staleRange.end - staleRange.beg;
            int numSlots = divUp(seqLen, tokPerBlock) - numStaleBlocks;
            auto pgIdx = lcGrouping[lifeCycleId];
            ret[pgIdx] += numSlots;
        }
        return ret;
    };

    // Reserve slots for (batch_size - 1) minimal sequences.
    auto minSlots = getNumSlots(1);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
    {
        TLLM_CHECK_DEBUG(minSlots[pgIdx] >= 0);
        SlotCount const reservedSlots = minSlots[pgIdx] * (batchSize - 1);
        remainingSlots[pgIdx] -= reservedSlots;
        if (remainingSlots[pgIdx] < 0)
        {
            return 0;
        }
    }

    auto isEnough = [&](int numBlocks) -> bool
    {
        auto needed = getNumSlots(numBlocks * tokPerBlock);
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            TLLM_CHECK_DEBUG(needed[pgIdx] >= 0);
            if (needed[pgIdx] > remainingSlots[pgIdx])
            {
                return false;
            }
        }
        return true;
    };

    if (!isEnough(1))
    {
        return 0;
    }
    int lb = 1;
    int ub = divUp(tokenNumUpperBound, tokPerBlock);
    if (isEnough(ub))
    {
        return tokenNumUpperBound;
    }
    while (lb < ub - 1)
    {
        int mid = (lb + ub) / 2;
        if (isEnough(mid))
        {
            lb = mid;
        }
        else
        {
            ub = mid;
        }
    }
    return std::min(lb * tokPerBlock, tokenNumUpperBound);
}

void KvCacheManager::_adjustLevel(CacheLevel level, size_t quota)
{
    auto const& ratioList = _getTargetRatioList(level);
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const* persistent = nullptr;
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> persistentPages;
    if (mStorage->isLastLevel(level))
    {
        persistentPages = _gatherLastLevelPersistentPages();
        persistent = &persistentPages;
    }
    mStorage->adjustCacheLevel(level, quota, ratioList, persistent);
}

TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> KvCacheManager::_gatherLastLevelPersistentPages() const
{
    CacheLevel lastLevel = mStorage->numCacheLevels() - 1;
    PoolGroupIndex numPg = mStorage->numPoolGroups(lastLevel);
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> result(numPg);

    for (KvCache* kvc : mLivingKvCaches)
    {
        TLLM_CHECK_DEBUG(kvc->status() == KvCache::Status::SUSPENDED);
        for (auto const& sb : kvc->blocks())
        {
            for (auto const& beamPages : sb.pages)
            {
                for (LifeCycleId lc{0}; lc < beamPages.size(); ++lc)
                {
                    // Mirrors Python: holder must be _PageHolder type (suspended state).
                    if (blockPageIsNull(beamPages[lc]))
                    {
                        continue;
                    }
                    TLLM_CHECK_DEBUG_WITH_INFO(std::holds_alternative<SharedPtr<PageHolder>>(beamPages[lc]),
                        "Non-null holder must be PageHolder in suspended state");
                    auto const& pg = blockPageGetPage(beamPages[lc]);
                    if (!pg)
                    {
                        continue;
                    }
                    // Mirrors Python assertions for invariant checking.
                    TLLM_CHECK_DEBUG_WITH_INFO(
                        pg->status() == PageStatus::HELD, "Page in suspended KvCache must be HELD");
                    TLLM_CHECK_DEBUG_WITH_INFO((pg->scheduledForEviction() == (pg->cacheLevel != lastLevel)),
                        "Eviction scheduling invariant violated");
                    if (pg->scheduledForEviction())
                    {
                        continue;
                    }
                    PoolGroupIndex pgIdx = mStorage->getPoolGroupIndex(lastLevel, lc);
                    result[pgIdx].push_back(pg);
                }
            }
        }
    }
    return result;
}

// ---- KvCache registry -----------------------------------------------------

void KvCacheManager::registerKvCache(KvCache* kvc)
{
    auto const apiLock = lockExclusive();
    mLivingKvCaches.insert(kvc);
    ++mNumCreatedKvCaches;
}

void KvCacheManager::unregisterKvCache(KvCache* kvc)
{
    auto const apiLock = lockExclusive();
    mLivingKvCaches.erase(kvc);
}

void KvCacheManager::tryUpdateTargetRatios()
{
    if (mNumSampledKvCaches - mLastUpdateNumSampledKvCaches < 100)
        return;
    mLastUpdateNumSampledKvCaches = mNumSampledKvCaches;

    int tokensPerBlock = mConfig.tokensPerBlock;
    int avgReusedLength = static_cast<int>(std::round(mAvgReusedLength.value()));
    int avgCapacity = static_cast<int>(std::round(std::sqrt(mAvgSqrCapacity.value())));
    int avgHistoryLength = static_cast<int>(std::round(std::sqrt(mAvgSqrHistoryLength.value())));
    int avgBeamWidth = std::max(1, static_cast<int>(std::round(mAvgBeamWidth.value())));
    int avgPromptLength = std::max(0, static_cast<int>(std::round(mAvgPromptLength.value())));
    if (avgCapacity > 0)
    {
        auto const lifeCycleRatio = mStorage->ratioFromLength(
            kHotLevel, tokensPerBlock, avgHistoryLength, avgCapacity, avgBeamWidth, avgPromptLength);
        mTargetRatioListHot = mStorage->constrainPoolGroupRatio(mStorage->toPoolGroupRatio(kHotLevel, lifeCycleRatio));
    }
    if (avgReusedLength > 0)
    {
        CacheLevel const coldLevel = mStorage->numCacheLevels() > CacheLevel{1} ? CacheLevel{1} : kHotLevel;
        // The cold tiers hold committed pages, which are canonicalized to beam 0
        // (_commitBlock() truncates the other beams away), so they never carry a
        // beam factor no matter how wide the requests that produced them were.
        auto const lifeCycleRatio
            = mStorage->ratioFromLength(coldLevel, tokensPerBlock, avgReusedLength, avgReusedLength);
        mTargetRatioListCold = mStorage->toPoolGroupRatio(coldLevel, lifeCycleRatio);
    }
}

TypedVec<PoolGroupIndex, float> KvCacheManager::_currentHotRatio() const
{
    return mStorage->getRatioList(kHotLevel);
}

TypedVec<PoolGroupIndex, float> KvCacheManager::_currentColdRatios() const
{
    CacheLevel numLevels = mStorage->numCacheLevels();
    if (numLevels == CacheLevel{1})
    {
        return _currentHotRatio();
    }
    PoolGroupIndex numPg = mStorage->numPoolGroups(CacheLevel{1});
    TypedVec<PoolGroupIndex, float> result(numPg, 0.f);
    for (CacheLevel lvl{1}; lvl < numLevels; ++lvl)
    {
        auto ratios = mStorage->getRatioList(lvl);
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPg; ++pgIdx)
        {
            result[pgIdx] += ratios[pgIdx];
        }
    }
    float denom = static_cast<float>((numLevels - 1).value());
    for (auto& r : result)
    {
        r /= denom;
    }
    return result;
}

// ---- needAdjustment / adjust -----------------------------------------------

TypedVec<PoolGroupIndex, float> const& KvCacheManager::_getTargetRatioList(CacheLevel level) const
{
    return (level == kHotLevel) ? mTargetRatioListHot : mTargetRatioListCold;
}

bool KvCacheManager::_needAdjustment(CacheLevel level) const
{
    if (auto const storeLevel = mStorage->storeLevel();
        storeLevel.has_value() && (level == *storeLevel || level + 1 == *storeLevel))
    {
        // Neither the store level nor the host level it is registered with can be resized.
        return false;
    }
    auto const& target = _getTargetRatioList(level);
    auto current = (level == kHotLevel) ? _currentHotRatio() : _currentColdRatios();
    constexpr float kThreshold = 1.25f;
    for (PoolGroupIndex pgIdx{0}; pgIdx < target.size() && pgIdx < current.size(); ++pgIdx)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(current[pgIdx] > 0.f && target[pgIdx] > 0.f, "ratios must not be zero");
        float ratio = target[pgIdx] / current[pgIdx];
        if (ratio < 1.f / kThreshold || ratio > kThreshold)
            return true;
    }
    return false;
}

bool KvCacheManager::needAdjustment() const
{
    auto const apiLock = lockShared();
    if (mNumSampledKvCaches < 2000)
        return false;
    double now = nowSeconds();
    if (now - mLastAdjustmentTime < 120.0)
        return false;
    CacheLevel lastLevel = mStorage->numCacheLevels() - 1;
    return _needAdjustment(kHotLevel) || _needAdjustment(lastLevel);
}

void KvCacheManager::adjust()
{
    KVCM2_API_GUARD();
    auto const apiLock = lockExclusive();
    // Defragmentation relocates pages; slots lent outside the tree (external pages) must not move.
    TLLM_CHECK_WITH_INFO(mStorage->numExternalPages() == 0,
        "level adjustment with %lld external page(s) lent; release them first",
        static_cast<long long>(mStorage->numExternalPages()));
    for (KvCache* kvc : mLivingKvCaches)
        TLLM_CHECK_WITH_INFO(kvc->status() == KvCache::Status::SUSPENDED,
            "level adjustment requires every KvCache to be SUSPENDED: _adjustLevel may "
            "defragment, which relocates pages and invalidates indices an ACTIVE cache holds");

    CacheLevel numLevels = mStorage->numCacheLevels();
    for (CacheLevel level{0}; level < numLevels; ++level)
    {
        if (_needAdjustment(level))
            _adjustLevel(level, getQuota(level));
    }
    mLastAdjustmentTime = nowSeconds();
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
