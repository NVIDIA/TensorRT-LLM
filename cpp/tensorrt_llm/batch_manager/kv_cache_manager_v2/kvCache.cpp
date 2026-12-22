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

#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/batch.h"
#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/coldPageCodec.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/sparseCacheKernels.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/cudaContextScope.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"
#include "kv_cache_manager_v2/utils/math.h"
#include "kv_cache_manager_v2/utils/optionalGilRelease.h"
#include "kv_cache_manager_v2/utils/prefetch.h"

#include "tensorrt_llm/common/assert.h"
#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{
namespace
{

int64_t sumSlotBytes(StorageManager const& storage, CacheLevel level, LifeCycleId lifeCycle)
{
    PoolGroupIndex const poolGroup = storage.getPoolGroupIndex(level, lifeCycle);
    int64_t pageSize = 0;
    for (size_t const size : storage.slotSize(level, poolGroup))
    {
        pageSize += static_cast<int64_t>(size);
    }
    return pageSize;
}

} // namespace

// ---------------------------------------------------------------------------
// KvCache constructor
// ---------------------------------------------------------------------------

KvCache::KvCache(KvCacheManager& manager, ReuseScope reuseScope, std::optional<LocalityDomainId> localityDomainId,
    std::optional<BlockRadixTree::ReuseMatch> reuseMatch, std::optional<RequestIdType> mId, PriorityCb priorityCb,
    std::optional<int> expectedPromptLength, std::optional<bool> textOnly, bool enableRequestStats,
    std::optional<executor::KvCacheRetentionConfig> retentionConfig, bool isPrefetch, int optionalReuseMaxBacktrack)
    : id(mId)
    , mManager(manager.shared_from_this())
    , mReuseScope(std::move(reuseScope))
    , mLocalityDomainId(localityDomainId)
    , mPriorityCb(priorityCb ? std::move(priorityCb) : [](BlockOrdinal, LifeCycleId) { return kPriorityDefault; })
    , mRetentionConfig(std::move(retentionConfig))
    , mStatus(Status::SUSPENDED)
    , mCommitState(CommitState::ALLOWED)
    , mBeamWidth(BeamIndex{1})
    , mCapacity(0)
    , mHistoryLength(0)
    , mExpectedPromptLength(
          expectedPromptLength.has_value() ? std::optional<int>{std::max(*expectedPromptLength, 0)} : std::nullopt)
    , mNumReusableTokensBeforeHybridPruning(
          reuseMatch.has_value() ? reuseMatch->numReusableTokensBeforeHybridPruning : 0)
    , mNumReusableTokensBeforePruning(reuseMatch.has_value() ? reuseMatch->numReusableTokensBeforePruning : 0)
    , mNumReusableTokensBeforeAlignment(reuseMatch.has_value() ? reuseMatch->numReusableTokensBeforeAlignment : 0)
    , mEnableRequestStats(enableRequestStats)
    , mNumCommittedBlocks(0)
    , mTokensPerBlock(manager.tokensPerBlock())
{
    if (mRetentionConfig.has_value())
    {
        if (mRetentionConfig->getTransferMode() != executor::KvCacheTransferMode::DRAM)
        {
            throw std::invalid_argument(
                "KVCacheManagerV2 does not support per-request GDS/POSIX transfer_mode or directory; "
                "its offload storage is configured by the manager's cache tiers");
        }
        if (!expectedPromptLength.has_value())
        {
            throw std::invalid_argument("Retention requires the complete prompt length");
        }
        auto const priority = mRetentionConfig->getDecodeRetentionPriority();
        if (priority < kPriorityMin || priority > kPriorityMax)
        {
            throw std::invalid_argument("Decode retention priority must be between 0 and 100");
        }
        mPromptRetentions
            = mRetentionConfig->getPerBlockRetentionPriorityDuration(mTokensPerBlock, *expectedPromptLength);
    }
    LifeCycleId numLc = manager.storage().numLifeCycles();

    // Initialise page index buffers: [beamIdx][lcId] = empty vector
    mBasePageIndices.resize(mBeamWidth);
    for (auto& beamIndices : mBasePageIndices)
    {
        beamIndices.resize(numLc, PageIndexBuf{std::vector<int>{}});
    }

    // Always initialise mSsmBlocks (matching Python: no longer optional).
    mSsmBlocks.resize(mBeamWidth);
    for (auto& beam : mSsmBlocks)
    {
        beam.resize(numLc); // default-constructs to monostate
    }

    mEnableSwaScratchReuse = manager.isSwaScratchReuseEnabled();
    mScratchSlots.resize(manager.storage().numLifeCycles());

    TLLM_CHECK_WITH_INFO(!(manager.textOnly() && textOnly == std::optional<bool>{false}),
        "text_only=false is not allowed when the manager is configured text_only=true");
    mTextOnly = textOnly.value_or(manager.textOnly());

    if (reuseMatch.has_value())
    {
        _setupForReuse(*reuseMatch, !isPrefetch);
    }

    _collectReuseCandidates(
        reuseMatch ? reuseMatch->optionalEndpointRanges : TypedVec<LifeCycleId, std::vector<HalfOpenRange<int>>>{},
        optionalReuseMaxBacktrack);
    _refreshGenerationAllocReady();

    mAvgHistoryLength.update(static_cast<double>(mHistoryLength));

    mManager->registerKvCache(this);
    mManager->updateAvgReusedLength(static_cast<double>(mHistoryLength));
    TLLM_CHECK_DEBUG(_checkSanity());
}

KvCache::~KvCache()
{
    // A sleep transition may already be visiting this cache, even if another manager has poisoned KVCM2.
    OptionalGilRelease const gilRelease;
    auto const apiLock = mManager->lockExclusive();
    KVCM2_POISON_ON_EXCEPT(
        [this]()
        {
            // Before close(), so a Batch never holds a row pointing at a half-torn cache.
            if (mBatch != nullptr)
            {
                mBatch->_detach(*this);
            }
            // close() records the finish event that fences the page release. With no context to
            // push, close() fails and poisons KVCM2.
            CudaContextScope const context(mManager->cudaContext());
            close();
        });
    if (Poison::poisoned())
    {
        // close() skipped or failed its cleanup. Forget the observer without touching pages.
        mManager->unregisterKvCache(this);
    }
}

// ---------------------------------------------------------------------------
// State machine
// ---------------------------------------------------------------------------

CUstream KvCache::cudaStream() const
{
    TLLM_CHECK_DEBUG_WITH_INFO(mCudaStream.has_value(), "No CUDA stream attached");
    return *mCudaStream;
}

CachedCudaEvent KvCache::finishEvent() const
{
    return mFinishEvent.value();
}

Priority KvCache::getPriority(BlockOrdinal ordinal, LifeCycleId lc) const
{
    auto const retention = getRetention(ordinal);
    if (retention.retentionPriority.has_value())
    {
        return *retention.retentionPriority;
    }
    return mPriorityCb(ordinal, lc);
}

executor::RetentionPriorityAndDuration KvCache::getRetention(BlockOrdinal ordinal) const
{
    if (!mRetentionConfig.has_value() || ordinal.value() < 0)
    {
        return {std::nullopt, std::nullopt};
    }
    if (static_cast<size_t>(ordinal.value()) < mPromptRetentions.size())
    {
        return mPromptRetentions.at(ordinal.value());
    }
    return {mRetentionConfig->getDecodeRetentionPriority(), mRetentionConfig->getDecodeDurationMs()};
}

std::vector<Priority> KvCache::getPagePriorities(LayerGroupId layerGroupId, BeamIndex beamIndex) const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockShared();
    if (beamIndex < BeamIndex{0} || beamIndex >= mBeamWidth)
    {
        throw std::out_of_range("Beam index is outside the request's beam width");
    }
    if (layerGroupId.value() < 0 || layerGroupId >= mManager->storage().numLifeCycles())
    {
        throw std::out_of_range("Layer group is outside the configured life cycles");
    }
    std::vector<Priority> result;
    result.reserve(mBlocks.stdSize());
    bool const isSsm = std::holds_alternative<SsmLifeCycle>(mManager->storage().getLifeCycle(layerGroupId));
    for (auto const& block : mBlocks)
    {
        // Shared prompt blocks keep only beam 0; writable tails have a row per beam.
        auto const pageBeamIndex = block.pages.size() == BeamIndex{1} ? kDefaultBeamIndex : beamIndex;
        auto const* page = blockPageGetPage(block.pages[pageBeamIndex].at(layerGroupId)).get();
        if (isSsm && block.treeBlock)
            page = block.treeBlock->getPage(layerGroupId);
        // Preserve ordinals, including absent pages, just like getAggregatedPageIndices(validOnly=false).
        result.push_back(page ? page->priority() : kPriorityDefault);
    }
    return result;
}

StorageManager* KvCache::storageManager() const
{
    return &mManager->storage();
}

bool KvCache::_recoversGroup(LifeCycleId lc) const
{
    return lc < mGroupHistoryLengths.size() && mGroupHistoryLengths[lc] >= 0;
}

void KvCache::_collectReuseCandidates(
    TypedVec<LifeCycleId, std::vector<HalfOpenRange<int>>> const& endpointRanges, int maxBacktrack)
{
    int const prefix = numCommittedTokens();
    HalfOpenRange<int> const selectable{std::max(1, prefix - maxBacktrack), prefix + 1};
    auto const& lifeCycles = mManager->lifeCycles();
    mOptionalCandidates.resize(lifeCycles.size());
    for (LifeCycleId lc{0}; lc < lifeCycles.size(); ++lc)
    {
        auto const* attention = std::get_if<AttnLifeCycle>(&lifeCycles[lc]);
        auto const policy = reusePolicy(lifeCycles[lc]);
        ReuseGroupStatus status{lc, policy, prefix, prefix > 0 && policy == ReusePolicy::REQUIRED, {}, {}};
        if (attention && policy == ReusePolicy::OPTIONAL)
        {
            if (lc < endpointRanges.size())
            {
                for (auto const& range : endpointRanges[lc])
                {
                    auto const clipped = intersect(range, selectable);
                    if (!clipped.empty())
                        status.endpointRanges.push_back(clipped);
                }
            }
            status.complete = !status.endpointRanges.empty();
            status.endpoint = status.complete ? status.endpointRanges.back().end - 1 : 0;
            // Windows advance monotonically. Hold their union once, including sinks,
            // so any advertised endpoint survives until OPTIONAL selection at resume.
            std::vector<HalfOpenRange<BlockOrdinal>> ranges;
            for (auto const& [first, end] : status.endpointRanges)
            {
                auto const stale = getStaleRange(lifeCycles[lc], first, mTokensPerBlock);
                if (ranges.empty())
                    ranges.push_back({BlockOrdinal{0}, stale.beg});
                ranges.front().end
                    = std::max(ranges.front().end, getStaleRange(lifeCycles[lc], end - 1, mTokensPerBlock).beg);
                // Single-token windows on single-token blocks have no historical tail.
                if (mTokensPerBlock == 1 && attention->windowSize == 1)
                    continue;
                HalfOpenRange<BlockOrdinal> const window{stale.end, BlockOrdinal{divUp(end - 1, mTokensPerBlock)}};
                if (window.beg <= ranges.back().end)
                    ranges.back().end = std::max(ranges.back().end, window.end);
                else if (window.beg < window.end)
                    ranges.push_back(window);
            }
            for (auto const& range : ranges)
            {
                for (auto ordinal = range.beg; ordinal < range.end; ++ordinal)
                {
                    auto const& block = mBlocks[ordinal].treeBlock;
                    auto* page = block->getPage(lc);
                    TLLM_CHECK_DEBUG(page && !block->isOrphan() && page->numTokensInBlock > 0);
                    mOptionalCandidates[lc].emplace_back(ordinal, page->hold());
                }
            }
        }
        else if (attention && policy == ReusePolicy::SINK_REQUIRED_ONLY && prefix > 0 && attention->windowSize)
        {
            // The sinks were claimed with the prefix match; only the window at the prefix is a candidate.
            auto const stale = getStaleRange(lifeCycles[lc], prefix, mTokensPerBlock);
            auto& candidates = mOptionalCandidates[lc];
            status.complete = true;
            for (auto ordinal = stale.end; ordinal < BlockOrdinal{prefix / mTokensPerBlock}; ++ordinal)
            {
                auto const& block = mBlocks[ordinal].treeBlock;
                auto* page = block && !block->isOrphan() ? block->getPage(lc) : nullptr;
                if (!page || page->numTokensInBlock < mTokensPerBlock)
                {
                    status.complete = false;
                    break;
                }
                candidates.emplace_back(ordinal, page->hold());
            }
            // A partial window tail is copied before the request appends to it.
            BlockOrdinal const tail{prefix / mTokensPerBlock};
            if (status.complete && prefix % mTokensPerBlock != 0 && tail >= stale.end)
            {
                auto const& block = mBlocks[tail].treeBlock;
                auto* page = block && !block->isOrphan() ? block->getPage(lc) : nullptr;
                if (page && page->numTokensInBlock >= prefix - tail.value() * mTokensPerBlock)
                {
                    candidates.emplace_back(tail, page->hold());
                }
                else
                {
                    status.complete = false;
                }
            }
            if (status.complete)
            {
                status.endpointRanges.emplace_back(prefix, prefix + 1);
            }
            else
            {
                candidates.clear();
            }
        }
        else if (status.complete)
        {
            status.endpointRanges.emplace_back(prefix, prefix + 1);
        }
        if (status.complete)
        {
            int const end = status.endpoint;
            if (!attention)
                status.coverage.emplace_back(end, end);
            else
            {
                auto const stale = getStaleRange(lifeCycles[lc], end, mTokensPerBlock);
                if (stale.beg > BlockOrdinal{0})
                    status.coverage.emplace_back(0, std::min(end, stale.beg.value() * mTokensPerBlock));
                if (stale.end.value() * mTokensPerBlock < end)
                    status.coverage.emplace_back(stale.end.value() * mTokensPerBlock, end);
            }
        }
        if (!attention && policy == ReusePolicy::OPTIONAL && prefix > 0)
        {
            BlockOrdinal const ordinal{(prefix - 1) / mTokensPerBlock};
            auto const& block = mBlocks[ordinal].treeBlock;
            auto* page = block && !block->isOrphan() ? block->getPage(lc) : nullptr;
            if (page && page->numTokensInBlock == prefix - ordinal.value() * mTokensPerBlock)
            {
                mOptionalCandidates[lc].emplace_back(ordinal, page->hold());
                status.complete = true;
                status.endpointRanges.emplace_back(prefix, prefix + 1);
                status.coverage.emplace_back(prefix, prefix);
            }
        }
        mReuseStatus.push_back(std::move(status));
    }
}

bool KvCache::_needsFreshPrefixPages(LifeCycleId lc) const
{
    return !mManager->lifeCycles().isSsm(lc) && !requiresPrefixCoverage(mManager->lifeCycles()[lc])
        && std::find(mSelectedOptionalGroups.begin(), mSelectedOptionalGroups.end(), lc)
        == mSelectedOptionalGroups.end();
}

void KvCache::_selectOptionalGroups(std::map<LifeCycleId, int> const& endpoints)
{
    auto const isOptional = [](ReusePolicy policy)
    { return policy == ReusePolicy::OPTIONAL || policy == ReusePolicy::SINK_REQUIRED_ONLY; };
    // Validate before touching mappings retained by a failed admission.
    for (auto const& [lc, endpoint] : endpoints)
    {
        if (lc < LifeCycleId{0} || lc >= mOptionalCandidates.size())
            throw std::invalid_argument("Invalid OPTIONAL reuse group");
        auto const& status = mReuseStatus[lc.value()];
        if (!isOptional(status.policy) || !status.complete
            || !std::any_of(status.endpointRanges.begin(), status.endpointRanges.end(),
                [&](auto const& range) { return range.contains(endpoint); }))
            throw std::invalid_argument("Selected OPTIONAL endpoint has no reusable state");
    }
    auto const previousGroups = std::move(mSelectedOptionalGroups);
    mSelectedOptionalGroups.clear();
    for (auto lc : previousGroups)
    {
        if (endpoints.count(lc) == 0)
        {
            mOptionalPartialCopyRetentionHolds.erase(lc);
        }
        if (mManager->lifeCycles().isSsm(lc))
            mSsmBlocks[kDefaultBeamIndex][lc] = std::monostate{};
        else
            for (auto const& [ordinal, holder] : mOptionalCandidates[lc])
                mBlocks[ordinal].pages[kDefaultBeamIndex][lc] = std::monostate{};
    }
    mGroupHistoryLengths.clear();
    for (auto const& [lc, endpoint] : endpoints)
    {
        if (endpoint < numCommittedTokens())
        {
            if (mGroupHistoryLengths.empty())
                mGroupHistoryLengths.resize(mManager->lifeCycles().size(), -1);
            mGroupHistoryLengths[lc] = endpoint;
        }
        bool const isSsm = mManager->lifeCycles().isSsm(lc);
        bool const newlySelected = std::find(previousGroups.begin(), previousGroups.end(), lc) == previousGroups.end();
        auto const stale = getStaleRange(mManager->lifeCycles()[lc], endpoint, mTokensPerBlock);
        auto& candidates = mOptionalCandidates[lc];
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                             [&](auto const& candidate)
                             {
                                 return candidate.first >= BlockOrdinal{divUp(endpoint, mTokensPerBlock)}
                                 || (!isSsm && stale.contains(candidate.first));
                             }),
            candidates.end());
        for (auto const& [ordinal, holder] : candidates)
        {
            TLLM_CHECK_DEBUG(dynamicPointerCast<CommittedPage>(holder->page)->numTokensInBlock
                >= std::min(mTokensPerBlock, endpoint - ordinal.value() * mTokensPerBlock));
            if (newlySelected)
            {
                bool const partialCopy
                    = !isSsm && endpoint % mTokensPerBlock != 0 && ordinal == BlockOrdinal{endpoint / mTokensPerBlock};
                if (partialCopy)
                {
                    // Exclude this candidate's own holder when checking for other consumers.
                    mOptionalPartialCopyRetentionHolds.emplace(lc, holder->page->borrowRetentionForCopy());
                }
                if (!partialCopy || !holder->page->hasRetentionConsumers())
                {
                    auto const retention = getRetention(ordinal);
                    holder->page->claimRetention(retention.retentionPriority, retention.durationMs);
                }
            }
            auto& target = isSsm ? mSsmBlocks[kDefaultBeamIndex][lc] : mBlocks[ordinal].pages[kDefaultBeamIndex][lc];
            target = holder;
        }
        auto& status = mReuseStatus[lc.value()];
        status.endpoint = endpoint;
        status.endpointRanges = {{endpoint, endpoint + 1}};
        status.coverage.clear();
        if (isSsm)
            status.coverage.emplace_back(endpoint, endpoint);
        else if (stale.beg > BlockOrdinal{0})
            status.coverage.emplace_back(0, std::min(endpoint, stale.beg.value() * mTokensPerBlock));
        if (!isSsm && stale.end.value() * mTokensPerBlock < endpoint)
            status.coverage.emplace_back(stale.end.value() * mTokensPerBlock, endpoint);
        mSelectedOptionalGroups.push_back(lc);
    }
    for (LifeCycleId lc{0}; lc < mOptionalCandidates.size(); ++lc)
    {
        if (endpoints.count(lc) == 0 && isOptional(mReuseStatus[lc.value()].policy))
        {
            mOptionalCandidates[lc].clear();
            mReuseStatus[lc.value()].complete = false;
            mReuseStatus[lc.value()].coverage.clear();
            mReuseStatus[lc.value()].endpointRanges.clear();
        }
    }
}

std::vector<KvCache::ActivePage> KvCache::_activePages() const
{
    std::vector<ActivePage> result;

    auto const& lcs = mManager->lifeCycles();
    LifeCycleId numLc = mManager->storage().numLifeCycles();

    for (LifeCycleId lcId{0}; lcId < numLc; ++lcId)
    {
        // SSM lifecycle → yield from mSsmBlocks (check individual entries).
        if (mManager->lifeCycles().isSsm(lcId))
        {
            for (BeamIndex bi{0}; bi < mBeamWidth; ++bi)
            {
                if (!blockPageIsNull(mSsmBlocks[bi][lcId]))
                    result.push_back({kBadBlockOrdinal, bi, lcId});
            }
            continue;
        }

        // Attention lifecycle: yield non-stale blocks (sink + window).
        LifeCycle const& lc = lcs.getLifeCycle(lcId);
        // Allocated by first resume; private pages are never claimed from the tree. SINK_REQUIRED_ONLY
        // claimed its sinks with the prefix match, so only its window waits for the first resume.
        bool const freshWindow = mNeverResumed && _needsFreshPrefixPages(lcId);
        if (freshWindow && reusePolicy(lc) != ReusePolicy::SINK_REQUIRED_ONLY)
        {
            continue;
        }
        auto staleRange = _getStaleRange(mHistoryLength, lc);
        BlockOrdinal staleBeg = staleRange.beg;
        BlockOrdinal staleEnd = staleRange.end;
        auto scratchRange = _getScratchRange(lc);

        // Sink blocks: [0, staleBeg). Full prompt blocks intentionally keep
        // only beam 0 after generation beam expansion.
        for (BlockOrdinal ord{0}; ord < staleBeg; ++ord)
        {
            auto const& block = mBlocks[ord];
            for (BeamIndex bi{0}; bi < block.pages.size(); ++bi)
            {
                bool const isNull = blockPageIsNull(block.pages[bi][lcId]);
                if (isNull && mNeverResumed && _recoversGroup(lcId))
                    continue;
                TLLM_CHECK_DEBUG(!isNull);
                if (!isNull)
                    result.push_back({ord, bi, lcId});
            }
        }
        if (freshWindow)
        {
            continue;
        }

        // Window blocks: [staleEnd, numBlocks) — skip scratch blocks.
        for (BlockOrdinal ord{staleEnd}; ord < mBlocks.size(); ++ord)
        {
            auto& block = mBlocks[ord];
            for (BeamIndex bi{0}; bi < block.pages.size(); ++bi)
            {
                bool const isScratch = blockPageIsNull(block.pages[bi][lcId]);
                if (isScratch && mNeverResumed && _recoversGroup(lcId))
                    continue; // Recovery writes are allocated after source activation.
                TLLM_CHECK_DEBUG(!isScratch || scratchRange.contains(ord));
                if (!isScratch)
                    result.push_back({ord, bi, lcId});
            }
        }
    }
    return result;
}

SharedPtr<Page> KvCache::_page(BlockOrdinal ordinal, BeamIndex beamIdx, LifeCycleId lcId) const
{
    bool const isSsm = ordinal == kBadBlockOrdinal;

    TLLM_CHECK_DEBUG((mManager->lifeCycles().isSsm(lcId)) == isSsm);
    auto const& blockPage = isSsm ? mSsmBlocks.at(beamIdx).at(lcId) : mBlocks.at(ordinal).pages.at(beamIdx).at(lcId);
    return blockPageGetPage(blockPage);
}

std::optional<int> KvCache::maxInputLength() const
{
    // One token, not the reservation's spare width. A sparse request contributes exactly one
    // query token per step, because the fetch resolves one selection per request while an
    // attention kernel indexes its selection per query token; the two agree only at one
    // token each. Prefill and speculative decoding break that and are out of scope, so the
    // bound is a property of the supported shape rather than of how wide a cache is.
    return mManager->hasSparseCache() ? std::optional<int>{1} : std::nullopt;
}

void KvCache::activate()
{
    TLLM_CHECK_DEBUG(mStatus == Status::SUSPENDED);
    TLLM_CHECK_DEBUG_WITH_INFO(mCudaStream.has_value(), "cuda_stream must be set before activate()");

    mFinishEvent.reset();
    mFinishEventStream.reset();

    // Residency is a property of the life cycle: every page of a sparse buffer locks at the
    // host tier, written or not, and reaches the kernels through the per-request cache.
    auto activePages = _activePages();
    std::vector<BatchedLockTarget> targets;
    targets.reserve(activePages.size());

    size_t const numActive = activePages.size();
    auto const* const blocksData = mBlocks.raw().data();
    auto const* const ssmData = mSsmBlocks.raw().data();
    auto pagesRow = [&](size_t i) -> LifeCycleBlockPages const&
    {
        auto const& ap = activePages[i];
        return ap.ordinal == kBadBlockOrdinal ? ssmData[toSizeT(ap.beamIdx)]
                                              : blocksData[toSizeT(ap.ordinal)].pages.raw().data()[toSizeT(ap.beamIdx)];
    };
    auto pageSlot
        = [&](size_t i) -> BlockPage const& { return pagesRow(i).raw().data()[toSizeT(activePages[i].lcId)]; };
    auto prefetchHolder = [&](size_t idx, bool prefetchPage)
    {
        if (auto const* holder = std::get_if<SharedPtr<PageHolder>>(&pageSlot(idx)))
        {
            if (prefetchPage)
            {
                if (*holder)
                {
                    prefetchObject((*holder)->page.get(), sizeof(CommittedPage));
                }
            }
            else
            {
                prefetchObject(holder->get());
            }
        }
    };
    bool const usePrefetch = numActive > 4;
    if (usePrefetch)
    {
        for (size_t k = 0; k < std::min<size_t>(numActive, 16); ++k)
        {
            prefetchObject(&pagesRow(k));
        }
    }
    for (size_t i = 0; i < numActive; ++i)
    {
        auto const& ap = activePages[i];
        if (usePrefetch)
        {
            if (i + 16 < numActive)
            {
                prefetchObject(&pagesRow(i + 16));
            }
            if (i + 12 < numActive)
            {
                prefetchObject(&pageSlot(i + 12));
            }
            if (i + 8 < numActive)
            {
                prefetchHolder(i + 8, /*prefetchPage=*/false);
            }
            if (i + 4 < numActive)
            {
                prefetchHolder(i + 4, /*prefetchPage=*/true);
            }
        }
        auto const& holder = std::get<SharedPtr<PageHolder>>(pageSlot(i));
        TLLM_CHECK_DEBUG(holder);
        targets.push_back({holder->page, ap.beamIdx, ap.ordinal, ap.lcId});
    }

    {
        auto locks = batchedLockPages(*this, targets);
        size_t idx = 0;
        for (auto& t : targets)
        {
            TLLM_CHECK_DEBUG(t.page == locks[idx].page());
            BeamIndex bi = t.beamIndex;
            LifeCycleId lc = t.lifeCycle;
            if (t.ordinal == kBadBlockOrdinal)
                mSsmBlocks[bi][lc] = std::move(locks[idx++]);
            else
                mBlocks[t.ordinal].pages[bi][lc] = std::move(locks[idx++]);
        }
    }
}

bool KvCache::resume(std::optional<CUstream> stream, std::optional<std::vector<LifeCycleId>> optionalReuseGroups,
    std::optional<std::map<LifeCycleId, int>> optionalReuseEndpoints)
{
    KVCM2_API_GUARD();
    TLLM_CHECK(mStatus == Status::SUSPENDED);
    if (mBatch != nullptr)
    {
        throw LogicError("A KvCache in a Batch cannot be resumed; remove it from the Batch first");
    }

    // Set stream first (mirrors Python: self.cuda_stream = cuda_stream).
    if (stream.has_value())
    {
        _setCudaStream(*stream);
    }
    TLLM_CHECK_WITH_INFO(mCudaStream.has_value(), "cuda_stream is never set");
    TLLM_CHECK_DEBUG(!mFinishEvent.has_value());

    auto const apiLock = mManager->lockExclusive();
    if (mNeverResumed)
    {
        if (optionalReuseGroups && optionalReuseEndpoints)
            throw std::invalid_argument("Specify OPTIONAL groups or explicit endpoints, not both");
        auto selected = optionalReuseEndpoints.value_or(std::map<LifeCycleId, int>{});
        if (optionalReuseGroups)
        {
            for (auto lc : *optionalReuseGroups)
            {
                if (lc < LifeCycleId{0} || lc >= mOptionalCandidates.size())
                    throw std::invalid_argument("Invalid OPTIONAL reuse group");
                if (mReuseStatus[lc.value()].endpoint != numCommittedTokens())
                    throw std::invalid_argument(
                        "OPTIONAL groups require state at the REQUIRED prefix; use explicit endpoints for recovery");
                selected[lc] = numCommittedTokens();
            }
        }
        _selectOptionalGroups(selected);
    }
    else if (optionalReuseGroups.has_value() || optionalReuseEndpoints.has_value())
    {
        throw std::invalid_argument("OPTIONAL reuse selection is only valid before the first resume");
    }

    // Check utilization against threshold.
    auto const utilizations = mManager->storage().getUtilization(kHotLevel);
    float const utilization = utilizations.empty() ? 0.f : *std::max_element(utilizations.begin(), utilizations.end());
    if (!mResumeAfterSleep && utilization > mManager->config().maxUtilForResume)
    {
        return false;
    }

    auto& storageMgr = mManager->storage();

    LifeCycleId numLc = storageMgr.numLifeCycles();

    // Snapshot source levels before allocation or activation can migrate the selected pages.
    ReusedBlocksByLevelByLifeCycle optionalReusedByLevel;
    if (mNeverResumed && _shouldRecordStats())
    {
        for (auto lc : mSelectedOptionalGroups)
        {
            if (mManager->lifeCycles().isSsm(lc))
                continue;
            auto& byLevel = optionalReusedByLevel[lc];
            byLevel.full = CountsByLevel(storageMgr.numCacheLevels(), 0);
            byLevel.partial = CountsByLevel(storageMgr.numCacheLevels(), 0);
            auto const stale = _getStaleRange(mHistoryLength, mManager->lifeCycles()[lc]);
            for (auto const& [ordinal, holder] : mOptionalCandidates[lc])
            {
                if (!stale.contains(ordinal) && !blockPageIsNull(mBlocks[ordinal].pages[kDefaultBeamIndex][lc]))
                {
                    auto& counts = ordinal < BlockOrdinal{mReuseStatus[lc.value()].endpoint / mTokensPerBlock}
                        ? byLevel.full
                        : byLevel.partial;
                    ++counts.at(holder->page->cacheLevel);
                }
            }
        }
    }

    // Pre-allocate GPU slots for deferred copies (partial blocks + SSM) and scratch slots
    // before locking, so we never end up in a state where pages are locked but we can't allocate.
    TypedVec<LifeCycleId, std::optional<Slot>> deferredSlots(numLc);
    TypedVec<LifeCycleId, std::optional<BlockOrdinal>> deferredOrdinals(numLc);
    TypedVec<LifeCycleId, std::vector<BlockOrdinal>> privateOrdinals(numLc);
    TypedVec<LifeCycleId, std::vector<Slot>> privateSlots(numLc);
    auto releasePrivateSlots = FuncGuard(
        [&]()
        {
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                for (auto& slot : privateSlots[lc])
                {
                    if (slot.hasValidSlot())
                    {
                        storageMgr.releaseSlot(lc, kHotLevel, std::move(slot));
                    }
                }
            }
        });

    // Compute scratch slot deltas UNCONDITIONALLY (mirrors Python: _take_excess_scratch_slots
    // is called outside _never_resumed).
    auto [excessScratch, scratchDeltaCounts, scratchRanges] = _takeExcessScratchSlots(mCapacity, mHistoryLength);
    TLLM_CHECK_DEBUG(excessScratch.size() == numLc
        && std::all_of(excessScratch.begin(), excessScratch.end(), [](auto const& s) { return s.empty(); }));

    TypedVec<LifeCycleId, SlotCount> numSlotsNeeded(numLc, 0);
    bool hasPartial = false;
    // A partial tail claimed from the tree is copied before the request appends to it: the tail of every group
    // that keeps its claimed pages, and of an unselected SINK_REQUIRED_ONLY group whose prefix ends in its sinks.
    auto const copiesPartialTail = [&](LifeCycleId lc)
    {
        auto const* attn = std::get_if<AttnLifeCycle>(&mManager->lifeCycles()[lc]);
        BlockOrdinal const tail{numCommittedTokens() / mTokensPerBlock};
        bool const tailIsRequiredSink
            = attn && attn->reusePolicy == ReusePolicy::SINK_REQUIRED_ONLY && tail < BlockOrdinal{attn->numSinkBlocks};
        return hasPartial && (!_needsFreshPrefixPages(lc) || tailIsRequiredSink);
    };
    if (mNeverResumed)
    {
        TLLM_CHECK_DEBUG(mBeamWidth == BeamIndex{1});
        hasPartial = numCommittedTokens() % mTokensPerBlock != 0;
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            bool isSsm = mManager->lifeCycles().isSsm(lc);
            auto const& lifeCycle = mManager->lifeCycles()[lc];
            if (_recoversGroup(lc))
            {
                int const endpoint = mGroupHistoryLengths[lc];
                for (BlockOrdinal ord{divUp(endpoint, mTokensPerBlock)}; ord < mBlocks.size(); ++ord)
                    privateOrdinals[lc].push_back(ord);
                numSlotsNeeded[lc] += static_cast<SlotCount>(privateOrdinals[lc].size());
                if (endpoint % mTokensPerBlock != 0)
                {
                    deferredOrdinals[lc] = BlockOrdinal{endpoint / mTokensPerBlock};
                    numSlotsNeeded[lc] += 1;
                }
            }
            else if (_needsFreshPrefixPages(lc))
            {
                auto const stale = _getStaleRange(mHistoryLength, lifeCycle);
                // [0, stale.beg) are the sinks. SINK_REQUIRED_ONLY claimed them with the prefix match; only its
                // window is fresh.
                if (reusePolicy(lifeCycle) != ReusePolicy::SINK_REQUIRED_ONLY)
                {
                    for (BlockOrdinal ord{0}; ord < stale.beg; ++ord)
                    {
                        privateOrdinals[lc].push_back(ord);
                    }
                }
                for (BlockOrdinal ord = stale.end; ord < mBlocks.size(); ++ord)
                {
                    privateOrdinals[lc].push_back(ord);
                }
                numSlotsNeeded[lc] += static_cast<SlotCount>(privateOrdinals[lc].size());
            }
            if (!_recoversGroup(lc) && (isSsm || copiesPartialTail(lc)))
            {
                // Every SSM policy needs one writable state slot, independent of prefix length.
                deferredOrdinals[lc] = BlockOrdinal{std::max(0, numCommittedTokens() - 1) / mTokensPerBlock};
                numSlotsNeeded[lc] += 1;
            }
        }
    }

    // Add scratch slot needs UNCONDITIONALLY (mirrors Python: delta loop is outside _never_resumed).
    for (LifeCycleId lc{0}; lc < numLc; ++lc)
    {
        TLLM_CHECK_DEBUG(scratchDeltaCounts[lc] >= 0);
        numSlotsNeeded[lc] += scratchDeltaCounts[lc];
    }

    bool const anyResident
        = std::any_of(numSlotsNeeded.begin(), numSlotsNeeded.end(), [](SlotCount n) { return n > 0; });
    // Keep partial-reuse source pages out of the eviction queue while allocating private slots if their eviction
    // target has no return path to level 0 (under plain tiers every deeper level returns to level 0).
    EvictionLock partialSourceLock(storageMgr);
    if (mNeverResumed && hasPartial)
    {
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            if (!deferredOrdinals[lc].has_value() || mManager->lifeCycles().isSsm(lc))
                continue;
            auto const page = _page(*deferredOrdinals[lc], kDefaultBeamIndex, lc);
            if (!page)
                continue;
            auto const target = storageMgr.effectiveEvictionTarget(*page, page->cacheLevel);
            if (target.has_value() && !storageMgr.transition(*target, kHotLevel).allowRestore)
            {
                partialSourceLock.lock(page);
            }
        }
    }
    {
        TypedVec<LifeCycleId, std::vector<Slot>> tmpSlots(numLc);
        try
        {
            auto [migrationRecorder, dropRecorder] = _migrationRecorders();
            if (anyResident)
            {
                tmpSlots = storageMgr.newGpuSlots(numSlotsNeeded, migrationRecorder, dropRecorder, localityDomainId());
            }
        }
        catch (OutOfPagesError const&)
        {
            return false;
        }

        // Separate deferred vs scratch slots, and collect scratch ready events.
        std::vector<CUevent> scratchReadyEvents;
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            if (!tmpSlots[lc].empty())
            {
                bool const needsDeferred = deferredOrdinals[lc].has_value();
                for (size_t i = 0; i < privateOrdinals[lc].size(); ++i)
                {
                    privateSlots[lc].push_back(std::move(tmpSlots[lc].back()));
                    tmpSlots[lc].pop_back();
                }
                if (needsDeferred)
                {
                    // Python uses pop() here: reserve one slot for deferred copy, then treat the rest as scratch.
                    deferredSlots[lc] = std::move(tmpSlots[lc].back());
                    tmpSlots[lc].pop_back();
                }

                // Remaining slots are scratch slots.
                auto& scratchSlots = mScratchSlots[lc];
                scratchSlots.reserve(scratchSlots.size() + tmpSlots[lc].size());
                for (auto& slot : tmpSlots[lc])
                {
                    scratchSlots.emplaceBack(std::move(slot), *this, lc, /*skipWait=*/true);
                    scratchReadyEvents.push_back(scratchSlots.back().slot().readyEvent.handle());
                }
            }
        }

        // Wait only for newly-added scratch slots (mirrors Python's
        // stream_wait_events for scratch_slots_to_add).
        if (!scratchReadyEvents.empty())
            streamWaitEvents(reinterpret_cast<CudaStream>(cudaStream()), std::move(scratchReadyEvents));
    }

    auto const releaseDeferredSlots = [&]()
    {
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            if (deferredSlots[lc].has_value())
                storageMgr.releaseSlot(lc, kHotLevel, std::move(*deferredSlots[lc]));
        }
    };
    try
    {
        activate();
    }
    catch (OutOfPagesError const&)
    {
        releaseDeferredSlots();
        // Scratch slots stay in mScratchSlots — they'll be freed by close() inside
        // a recordEventScope, matching Python behavior.
        return false;
    }
    catch (...)
    {
        // E.g. a RemoteMemError reading pages back: the same rollback, then the error.
        releaseDeferredSlots();
        throw;
    }
    partialSourceLock.release(); // Pages are now locked by activate(); lock release re-queues them.

    // Private recovery pages have no reusable source. Their contents are
    // initialized by the caller before inference, after all allocations succeed.
    std::vector<CUevent> privateReadyEvents;
    for (auto const& slots : privateSlots)
    {
        for (auto const& slot : slots)
        {
            privateReadyEvents.push_back(slot.readyEvent.handle());
        }
    }
    streamWaitEvents(reinterpret_cast<CudaStream>(cudaStream()), std::move(privateReadyEvents));
    for (LifeCycleId lc{0}; lc < numLc; ++lc)
    {
        for (size_t i = 0; i < privateSlots[lc].size(); ++i)
        {
            auto const ordinal = privateOrdinals[lc][i];
            auto page = makeShared<UncommittedPage>(*this, ordinal, lc, kHotLevel, kDefaultBeamIndex);
            page->setSlot(privateSlots[lc][i]);
            mBlocks[ordinal].pages[kDefaultBeamIndex][lc]
                = page->lock(*this, kDefaultBeamIndex, ordinal, lc, /*skipWait=*/true);
            if (mPendingStats.recordAllocationRange(lc, ordinal, ordinal + 1,
                    /*beamWidth=*/1, /*countAsMissed=*/true, /*countAsGeneration=*/false, _shouldRecordManagerStats(),
                    _shouldRecordRequestStats()))
            {
                mManager->markStatsDirty(id);
            }
        }
    }

    // Deferred copy: for partial blocks and SSM, copy from now-locked source pages
    // to pre-allocated GPU slots, then unlock sources and replace with new pages.
    if (mNeverResumed)
    {
        BeamIndex beamIdx = kDefaultBeamIndex;
        auto const lastOrdinal = BlockOrdinal{mBlocks.empty() ? 0 : (numCommittedTokens() - 1) / mTokensPerBlock};
        CUstream cudaStr = cudaStream();
        bool const recordManagerStats = _shouldRecordManagerStats();
        bool const recordRequestStats = _shouldRecordRequestStats();

        // Wait for all new slots to be ready (deduplicated).
        {
            std::vector<CUevent> slotEvents;
            for (auto& optSlot : deferredSlots)
            {
                if (optSlot.has_value())
                    slotEvents.push_back(optSlot->readyEvent.handle());
            }
            streamWaitEvents(reinterpret_cast<CudaStream>(cudaStr), std::move(slotEvents));
        }

        // Phase 1: Copy locked sources into private GPU slots. A shared sparse
        // prefix may be locked on host by another request and must stay there.
        std::vector<SharedPageLock*> srcLocks;
        TypedVec<LifeCycleId, SharedPtr<Page>> copiedSources(numLc);
        for (LifeCycleId lcIdx{0}; lcIdx < numLc; ++lcIdx)
        {
            if (!deferredSlots[lcIdx].has_value())
                continue;
            auto& newSlot = *deferredSlots[lcIdx];
            auto const sourceOrdinal = *deferredOrdinals[lcIdx];

            BlockPage* sourcePage = nullptr;
            if (mManager->lifeCycles().isSsm(lcIdx))
            {
                if (blockPageIsNull(mSsmBlocks[beamIdx][lcIdx]))
                    continue; // Fresh or unselected SSM state is initialized by the caller.
                sourcePage = &mSsmBlocks[beamIdx][lcIdx];
            }
            else
            {
                sourcePage = &mBlocks[sourceOrdinal].pages[beamIdx][lcIdx];
            }
            auto* lock = std::get_if<SharedPageLock>(sourcePage);
            TLLM_CHECK_DEBUG(lock && lock->isValid());
            bool const hasPartialReuseSource = _hasReuseSource(*sourcePage);
            srcLocks.push_back(lock);
            copiedSources[lcIdx] = lock->page();

            CacheLevel const sourceLevel = lock->page()->cacheLevel;
            storageMgr.copySlotData(lcIdx, kHotLevel, sourceLevel, newSlot.slotId(), lock->page()->slotId(), cudaStr);
            if ((!mManager->lifeCycles().isSsm(lcIdx)) && (recordManagerStats || recordRequestStats))
            {
                bool const changed = mPendingStats.recordAllocationRange(lcIdx, sourceOrdinal, sourceOrdinal + 1,
                    /*beamWidth=*/1, /*countAsMissed=*/!hasPartialReuseSource, /*countAsGeneration=*/false,
                    recordManagerStats, recordRequestStats);
                if (changed)
                {
                    mManager->markStatsDirty(id);
                }
            }
            KVCacheIterationStatsDelta iterationStats;
            if (sourceLevel == kHotLevel)
            {
                iterationStats.iterIntraDeviceCopyBlocks = 1;
                iterationStats.iterIntraDeviceCopyBytes = sumSlotBytes(storageMgr, sourceLevel, lcIdx);
            }
            else if (!storageMgr.isDeviceLevel(sourceLevel))
            {
                iterationStats.iterOnboardBlocks = 1;
                iterationStats.iterOnboardBytes = sumSlotBytes(storageMgr, sourceLevel, lcIdx);
            }
            // else, level table only: decoded from the low GPU level, which is neither an onboard nor a plain
            // copy inside the hot level (StorageManager::deviceLevelMoves() counts it as promoted).
            _recordDirectIterationStats(lcIdx, iterationStats);
        }

        // Unlock source pages — recordEventScope captures all prior CUDA work
        // so the original pages know when we're done reading from them.
        if (!srcLocks.empty())
        {
            auto scope = recordEventScope();
            for (auto* lock : srcLocks)
                lock->unlock();
        }

        // Phase 2: Replace with new UncommittedPages (both copied and fresh SSM).
        for (LifeCycleId lcIdx{0}; lcIdx < numLc; ++lcIdx)
        {
            if (!deferredSlots[lcIdx].has_value())
                continue;
            auto& newSlot = *deferredSlots[lcIdx];

            BlockPage* targetBp;
            BlockOrdinal blockOrdinal;
            if (mManager->lifeCycles().isSsm(lcIdx))
            {
                targetBp = &mSsmBlocks[beamIdx][lcIdx];
                blockOrdinal = kBadBlockOrdinal;
            }
            else
            {
                blockOrdinal = *deferredOrdinals[lcIdx];
                targetBp = &mBlocks[blockOrdinal].pages[beamIdx][lcIdx];
            }

            auto newPage = makeShared<UncommittedPage>(*this, blockOrdinal, lcIdx, kHotLevel, beamIdx);
            if (blockOrdinal != kBadBlockOrdinal)
            {
                auto const& source = copiedSources[lcIdx];
                TLLM_CHECK_DEBUG(source);
                newPage->inheritRetention(*source);
            }
            newPage->setSlot(newSlot);
            auto newLock = newPage->lock(*this, beamIdx, blockOrdinal, lcIdx, /*skipWait=*/true);
            *targetBp = std::move(newLock);
        }

        // Clear treeBlock for partial last block (mirrors Python: partial block is uncommitted).
        if (numCommittedTokens() % mTokensPerBlock != 0)
            mBlocks[lastOrdinal].treeBlock = nullptr;
    }

    if (mNeverResumed && _shouldRecordStats())
    {
        for (auto const& [lc, byLevel] : optionalReusedByLevel)
        {
            int const full = static_cast<int>(countsByLevelTotal(byLevel.full));
            int const partial = static_cast<int>(countsByLevelTotal(byLevel.partial));
            if (mPendingStats.recordReuse(
                    lc, full, partial, byLevel, _shouldRecordManagerStats(), _shouldRecordRequestStats()))
            {
                mManager->markStatsDirty(id);
            }
        }
    }
    if (mNeverResumed && _shouldRecordManagerStats())
    {
        for (auto lc : mSelectedOptionalGroups)
        {
            if (!mManager->lifeCycles().isSsm(lc))
            {
                continue;
            }
            if (mPendingStats.recordSsmSnapshotLookup(lc, mNumLookupTokens, numCommittedTokens(), mTokensPerBlock))
            {
                mManager->markStatsDirty(id);
            }
        }
    }
    mOptionalCandidates.clear();
    // Deferred copies survive a failed decode admission and must not be repeated on retry.
    mPartialCopyRetentionHolds.clear();
    mOptionalPartialCopyRetentionHolds.clear();
    // A new cache is SUSPENDED until this resume() activates it, so only one that had
    // already resumed counts as a preemption recovery.
    bool const firstActivation = mNeverResumed;
    mNeverResumed = false;
    mStatus = Status::ACTIVE;
    mResumeAfterSleep = false;
    if (!firstActivation && _shouldRecordStats())
    {
        mManager->recordRequestResumed();
    }
    return true;
}

bool KvCache::prefetch(CacheLevel target)
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager->lockExclusive();
    if (mStatus == Status::UNMATERIALIZED)
    {
        throw LogicError("Cannot prefetch while cache memory is released");
    }
    TLLM_CHECK_DEBUG(mStatus == Status::SUSPENDED);
    auto& storageMgr = mManager->storage();
    CacheLevel const numTiers = storageMgr.numCacheLevels();
    TLLM_CHECK_DEBUG(kHotLevel <= target && target < numTiers);

    LifeCycleId const numLifeCycles = storageMgr.numLifeCycles();
    TypedVec<CacheLevel, std::vector<SharedPtr<Page>>> pagesByDestination(numTiers);
    std::set<Page*> seen;
    for (auto const& activePage : _activePages())
    {
        auto page = _page(activePage.ordinal, activePage.beamIdx, activePage.lcId);
        if (!page)
        {
            continue;
        }
        // Skip pages whose transition to `target` is disallowed by the transition matrix, whose layer group skips
        // `target`, or that cannot be restored from `target` (e.g. a partial page prefetching into a compressed level
        // without restore -> 0).
        if (page->cacheLevel < target
            || (page->cacheLevel != target
                && (!storageMgr.canPrefetch(page->cacheLevel, target) || !storageMgr.canRestoreFrom(*page, target)))
            || !storageMgr.supportsLayerGroup(target, page->lifeCycle) || !seen.insert(page.get()).second)
        {
            continue;
        }
        pagesByDestination.at(target).push_back(std::move(page));
    }

    try
    {
        for (CacheLevel destination = target; destination < numTiers; ++destination)
        {
            if (pagesByDestination[destination].empty())
                continue;
            // Earlier allocations may have evicted held pages in another group.
            // Read their source levels immediately before this migration.
            TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> allPages(
                numLifeCycles, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>(numTiers));
            for (auto const& page : pagesByDestination[destination])
                allPages.at(page->lifeCycle).at(page->cacheLevel).push_back(page);

            int64_t const diskBlocksMigrated = storageMgr.prefetch(destination, allPages, localityDomainId());
            if (diskBlocksMigrated > 0 && _shouldRecordManagerStats())
                mManager->recordDiskPrefetchBlocks(diskBlocksMigrated);
        }
    }
    catch (OutOfPagesError const&)
    {
        return false;
    }
    return true;
}

void KvCache::suspend()
{
    KVCM2_API_GUARD();
    // A member is removed from its Batch before it suspends; see the declaration.
    if (mBatch != nullptr)
    {
        throw LogicError("A KvCache in a Batch cannot be suspended; remove it from the Batch first");
    }
    auto const apiLock = mManager->lockExclusive();
    TLLM_CHECK_DEBUG(mStatus == Status::ACTIVE);
    mOptionalCandidates.clear();
    TLLM_CHECK_DEBUG(_checkSanity());
    TLLM_CHECK_DEBUG(!mFinishEvent.has_value());

    // Copy data from external buffers back to internal vectors (mirrors Python's suspend).
    for (BeamIndex bi{0}; bi < mBeamWidth; ++bi)
        for (LifeCycleId lcId{0}; lcId < mBasePageIndices[bi].size(); ++lcId)
            if (std::holds_alternative<Span<int>>(mBasePageIndices[bi][lcId]))
                setBasePageIndexBuf(bi, lcId, nullptr, 0);

    // Record event scope — mirrors Python's `with self._record_event()`.
    // SharedPageLock destructors inside the scope use finishEvent() to synchronize.
    {
        auto scope = recordEventScope();

        // Convert SharedPageLocks → PageHolders for active (non-stale) pages only.
        // Mirrors Python: for ordinal, beam_idx, lc_idx in self._active_pages()
        for (auto const& ap : _activePages())
        {
            auto& bp = (!mManager->lifeCycles().isSsm(ap.lcId)) ? mBlocks[ap.ordinal].pages[ap.beamIdx][ap.lcId]
                                                                : mSsmBlocks[ap.beamIdx][ap.lcId];
            // expect_type(_SharedPageLock, beam_block[lc_idx]) → std::get raises on wrong type
            auto& lock = std::get<SharedPageLock>(bp);
            auto holder = lock.page()->hold();
            bp = std::move(holder); // ~SharedPageLock calls unlock() → notifyFinish(finishEvent())
        }
        // Free scratch slots inside scope — unlock() needs finishEvent().
        // Mirrors Python: _free_scratch_slots() inside `with self._record_event()`.
        _freeReservedGpuSlots();
        // A pending SSM snapshot belongs to the step in flight; it cannot be committed later.
        mPendingSsmSnapshot.reset();
    }
    mStatus = Status::SUSPENDED;
    _onPageStorageChanged();
    if (_shouldRecordStats())
    {
        mManager->recordRequestSuspended();
    }
}

void KvCache::releaseMemory()
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager->lockExclusive();
    TLLM_CHECK_WITH_INFO(mStatus == Status::SUSPENDED && numCommittedTokens() == 0,
        "Releasing cache pages requires a suspended cache with no committed tokens");
    stopCommitting();
    mOptionalCandidates.clear();
    for (auto const& ap : _activePages())
    {
        auto& bp = ap.ordinal == kBadBlockOrdinal ? mSsmBlocks[ap.beamIdx][ap.lcId]
                                                  : mBlocks[ap.ordinal].pages[ap.beamIdx][ap.lcId];
        auto const page = blockPageGetPage(bp);
        TLLM_CHECK_DEBUG(page && !page->isCommitted());
        bp = UnmaterializedPage{page->cacheLevel};
    }
    mStatus = Status::UNMATERIALIZED;
    TLLM_CHECK_DEBUG(_checkSanity());
}

void KvCache::materializeMemory(std::vector<KvCache*> const& caches)
{
    KVCM2_API_GUARD();
    if (caches.empty())
    {
        return;
    }
    auto const apiLock = caches.front()->mManager->lockExclusive();
    auto& storage = caches.front()->mManager->storage();
    TypedVec<CacheLevel, TypedVec<LifeCycleId, SlotCount>> counts(
        storage.numCacheLevels(), TypedVec<LifeCycleId, SlotCount>(storage.numLifeCycles(), 0));

    struct ReleasedPage
    {
        KvCache* cache;
        ActivePage descriptor;
        BlockPage* target;
    };

    std::vector<ReleasedPage> released;
    for (auto* cache : caches)
    {
        TLLM_CHECK_WITH_INFO(cache->mStatus == Status::UNMATERIALIZED, "Cache pages have not been released");
        for (auto const& ap : cache->_activePages())
        {
            auto& bp = ap.ordinal == kBadBlockOrdinal ? cache->mSsmBlocks[ap.beamIdx][ap.lcId]
                                                      : cache->mBlocks[ap.ordinal].pages[ap.beamIdx][ap.lcId];
            ++counts[std::get<UnmaterializedPage>(bp).level][ap.lcId];
            released.push_back({cache, ap, &bp});
        }
    }

    struct PendingPage
    {
        BlockPage* target;
        SharedPtr<PageHolder> holder;
    };

    std::vector<PendingPage> pending;
    pending.reserve(released.size());
    // Cold initialization borrows a hot slot, so finish it for every cache before allocating hot pages.
    for (CacheLevel level{storage.numCacheLevels()}; level > kHotLevel;)
    {
        --level;
        auto slots = storage.newSlots(level, counts[level]);
        auto releaseSlots = FuncGuard(
            [&]()
            {
                for (LifeCycleId lc{0}; lc < slots.size(); ++lc)
                {
                    for (auto& slot : slots[lc])
                    {
                        if (slot.hasValidSlot())
                        {
                            storage.releaseSlot(lc, level, std::move(slot));
                        }
                    }
                }
            });
        for (auto const& entry : released)
        {
            if (std::get<UnmaterializedPage>(*entry.target).level != level)
            {
                continue;
            }
            auto const& ap = entry.descriptor;
            auto& slot = slots[ap.lcId].back();
            if (level != kHotLevel)
            {
                storage.initializeColdSlot(ap.lcId, level, slot);
            }
            auto page = makeShared<UncommittedPage>(*entry.cache, ap.ordinal, ap.lcId, level, ap.beamIdx);
            page->setSlot(slot);
            pending.push_back({entry.target, page->hold()});
            slots[ap.lcId].pop_back();
        }
    }
    // Publish only after allocation and eviction registration succeed. Temporary holders remove
    // their eviction entries and release their slots on failure, leaving every placeholder intact.
    for (auto const& entry : pending)
    {
        storage.scheduleForEviction(*entry.holder->page);
    }
    for (auto& entry : pending)
    {
        *entry.target = std::move(entry.holder);
    }
    for (auto* cache : caches)
    {
        cache->mStatus = Status::SUSPENDED;
        TLLM_CHECK_DEBUG(cache->_checkSanity());
    }
}

void KvCache::close()
{
    // Disposal, not work -- see KvCacheManager::shutdown(), including why the latch is read under
    // the lock.
    auto const apiLock = mManager->lockExclusive();
    if (Poison::poisoned())
    {
        return;
    }
    TLLM_CHECK_DEBUG(_checkSanity());
    if (mStatus == Status::CLOSED)
        return;
    // Clearing the blocks below writes the staged row of a seated member; the destructor
    // detaches first, so close() never arrives here seated.
    if (mBatch != nullptr)
    {
        throw LogicError("A KvCache in a Batch cannot be closed; remove it from the Batch first");
    }

    mOptionalCandidates.clear();
    discardPendingStats();
    stopCommitting();
    TLLM_CHECK_DEBUG(_checkSanity());

    // Dummy/warmup caches are reserved at the model's full declared context, not at a realistic
    // sequence length, and mAvgSqrCapacity is an RMS -- so a handful of them dominates the
    // statistic outright and the tuner sizes pools for sequences that never arrive. They are
    // already tracked as stats-excluded at creation; honour that here too.
    if (mCapacity > 0 && !mManager->isStatsExcluded(id))
    {
        mAvgCapacity.update(static_cast<double>(mCapacity));
        mManager->updateAvgSqrCapacity(mAvgCapacity.value() * mAvgCapacity.value());
        mManager->updateAvgSqrHistoryLength(mAvgHistoryLength.value() * mAvgHistoryLength.value());
        // Beam width and prompt length are sampled plainly rather than as an RMS:
        // the tuner uses them to split blocks into a shared prefix and a per-beam
        // tail, and over-weighting the wide/long tail there would inflate the beam
        // factor for the whole pool instead of just widening one request.
        mManager->updateAvgBeamWidth(static_cast<double>(mBeamWidth.value()));
        mManager->updateAvgPromptLength(static_cast<double>(mExpectedPromptLength.value_or(0)));
        mManager->incrementNumSampledKvCaches();
        mManager->tryUpdateTargetRatios();
    }

    // Record event scope — mirrors Python's `with self._record_event()`.
    // Python always enters _record_event() here; _cuda_stream is valid for both ACTIVE and SUSPENDED.
    {
        auto scope = recordEventScope();
        // Every block goes, so its page indices are invalidated in one pass afterwards rather than
        // per released lock. Debug mode keeps the per-lock path and its checks.
        BlockOrdinal const numBlocks = mBlocks.size();
        bool const bulkPageIndexRelease = !gDebug;
        _clearBlocks(bulkPageIndexRelease);
        if (bulkPageIndexRelease)
        {
            _invalidateBasePageIndices(numBlocks);
        }
        mGroupHistoryLengths.clear();
    }
    mStatus = Status::CLOSED;
    _onPageStorageChanged();
    mManager->unregisterKvCache(this);
}

KVCacheStatsDelta KvCache::commitPendingStats()
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    if (!_shouldRecordStats())
    {
        discardPendingStats();
        return {};
    }

    if (_shouldRecordManagerStats())
    {
        mManager->commitStats(mPendingStats.globalStats(), mPendingStats.iterationStatsByLifeCycle());
        mManager->commitSsmSnapshotIterationStats(mPendingStats.ssmSnapshotIterationStatsByLifeCycle());
        mManager->commitReusedBlocksByLevel(mPendingStats.reusedBlocksByLevelByLifeCycle());
        mManager->commitConnectorReusedBlocks(mPendingStats.connectorReusedBlocksByLifeCycle());
        mManager->commitCachedTokensByLevel(mPendingStats.cachedTokensByLevel());
        mManager->commitConnectorCachedTokens(mPendingStats.connectorCachedTokens());
    }
    KVCacheStatsDelta const requestStats
        = _shouldRecordRequestStats() ? mPendingStats.requestStats().copy() : KVCacheStatsDelta{};
    mPendingStats.clear();
    mManager->clearStatsDirty(id);
    return requestStats;
}

void KvCache::discardPendingStats()
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    mPendingStats.clear();
    mManager->clearStatsDirty(id);
}

void KvCache::recordConnectorReuse(int tokenBegin, int tokenEnd)
{
    KVCM2_REJECT_IF_POISONED();
    TLLM_CHECK_DEBUG(0 <= tokenBegin);
    if (tokenBegin >= tokenEnd)
    {
        return;
    }
    BlockOrdinal const blockBegin{divUp(tokenBegin, mTokensPerBlock)};
    BlockOrdinal const blockEnd{tokenEnd / mTokensPerBlock};
    bool changed = mPendingStats.recordConnectorReuse(blockBegin, blockEnd);
    if (_shouldRecordManagerStats())
    {
        changed |= mPendingStats.recordConnectorCachedTokens(tokenEnd - tokenBegin);
    }
    if (changed)
    {
        _refreshStatsDirtyState();
    }
}

bool KvCache::_shouldRecordStats() const
{
    return _shouldRecordManagerStats() || _shouldRecordRequestStats();
}

bool KvCache::_shouldRecordManagerStats() const
{
    return mManager->config().enableStats && !mManager->isStatsExcluded(id);
}

bool KvCache::_shouldRecordRequestStats() const
{
    // Manager stats historically also produced the request delta returned by
    // commitPendingStats().  Preserve that contract while allowing callers to
    // opt in to request-only accounting through mEnableRequestStats.
    return (mManager->config().enableStats || mEnableRequestStats) && !mManager->isStatsExcluded(id);
}

void KvCache::_refreshStatsDirtyState()
{
    if (!mPendingStats.empty())
    {
        mManager->markStatsDirty(id);
    }
    else
    {
        mManager->clearStatsDirty(id);
    }
}

void KvCache::_recordDirectIterationStats(LifeCycleId lifeCycle, KVCacheIterationStatsDelta const& iterationStats)
{
    // Every lifecycle is reported, including SSM / recurrent ones: iteration
    // statistics are keyed by lifecycle, so recurrent page movement stays
    // distinguishable from attention movement downstream.
    if (!_shouldRecordManagerStats() || iterationStats.empty())
    {
        return;
    }
    IterationStatsByLifeCycle iterationStatsByLifeCycle;
    iterationStatsByLifeCycle.emplace(lifeCycle, iterationStats.copy());
    mManager->commitStats({}, iterationStatsByLifeCycle);
}

void KvCache::_recordMigratedSlots(
    std::vector<SharedPtr<Page>> const& pages, std::vector<Slot> const& slots, CacheLevel srcLevel, CacheLevel dstLevel)
{
    if (!_shouldRecordManagerStats())
    {
        return;
    }
    TLLM_CHECK_DEBUG(pages.size() == slots.size());

    // One migration batch moves every page between the same pair of cache levels and does not
    // mutate the storage while we record, so the per-page contributions differ only by life
    // cycle. Aggregate them and commit once: commitStats() re-samples the peak block statistics
    // on every call, which is O(cache levels x pool groups), so committing per page turns a
    // long-sequence eviction into thousands of redundant full scans.
    KVCacheStatsDelta stats{};
    IterationStatsByLifeCycle iterationStatsByLifeCycle{};
    bool recorded = false;
    // Offload = leaving device levels; onboard = entering any device level (gpu:0 or gpu:1..k).
    // Intra-GPU moves between different device levels are counted by StorageManager::deviceLevelMoves().
    bool const srcOnDevice = mManager->storage().isDeviceLevel(srcLevel);
    bool const dstOnDevice = mManager->storage().isDeviceLevel(dstLevel);
    for (auto const& page : pages)
    {
        LifeCycleId const lifeCycle = page->lifeCycle;
        if (srcOnDevice && !dstOnDevice)
        {
            auto& iterationStats = iterationStatsByLifeCycle[lifeCycle];
            iterationStats.iterOffloadBlocks += 1;
            iterationStats.iterOffloadBytes += sumSlotBytes(mManager->storage(), dstLevel, lifeCycle);
            recorded = true;
        }
        else if (!srcOnDevice && dstOnDevice)
        {
            auto& iterationStats = iterationStatsByLifeCycle[lifeCycle];
            iterationStats.iterOnboardBlocks += 1;
            iterationStats.iterOnboardBytes += sumSlotBytes(mManager->storage(), srcLevel, lifeCycle);
            recorded = true;
        }

        if (dstLevel == kHotLevel)
        {
            // Global cache-hit accounting is attention-only. SSM movement is
            // reported by lifecycle/pool-group iteration statistics instead.
            if (std::holds_alternative<AttnLifeCycle>(mManager->lifeCycles().getLifeCycle(lifeCycle)))
            {
                stats.allocTotalBlocks += 1;
                stats.allocNewBlocks += 1;
            }
            auto& iterationStats = iterationStatsByLifeCycle[lifeCycle];
            iterationStats.iterAllocTotalBlocks += 1;
            iterationStats.iterAllocNewBlocks += 1;
            if (srcLevel == kHotLevel)
            {
                iterationStats.iterIntraDeviceCopyBlocks += 1;
                iterationStats.iterIntraDeviceCopyBytes += sumSlotBytes(mManager->storage(), kHotLevel, lifeCycle);
            }
            recorded = true;
        }
    }

    if (recorded)
    {
        mManager->commitStats(stats, iterationStatsByLifeCycle);
    }
}

void KvCache::_recordDroppedPages(std::vector<SharedPtr<Page>> const& pages, CacheLevel cacheLevel)
{
    if (!_shouldRecordManagerStats() || pages.empty()
        || mManager->storage().cacheTier(cacheLevel) != CacheTier::HOST_MEM)
    {
        return;
    }
    // Aggregate per life cycle and commit once — see _recordMigratedSlots for why.
    IterationStatsByLifeCycle iterationStatsByLifeCycle;
    for (auto const& page : pages)
    {
        LifeCycleId const lifeCycle = page->lifeCycle;
        auto& iterationStats = iterationStatsByLifeCycle[lifeCycle];
        iterationStats.iterHostDroppedBlocks += 1;
        iterationStats.iterHostDroppedBytes += sumSlotBytes(mManager->storage(), cacheLevel, lifeCycle);
    }
    mManager->commitStats({}, iterationStatsByLifeCycle);
}

std::pair<MigrationRecorder, DropRecorder> KvCache::_migrationRecorders()
{
    return {
        [this](std::vector<SharedPtr<Page>> const& pages, std::vector<Slot> const& slots, CacheLevel srcLevel,
            CacheLevel dstLevel) { _recordMigratedSlots(pages, slots, srcLevel, dstLevel); },
        [this](std::vector<SharedPtr<Page>> const& pages, CacheLevel cacheLevel)
        { _recordDroppedPages(pages, cacheLevel); },
    };
}

void KvCache::_recordResizePendingAllocations(BlockOrdinal blockBegin, BlockOrdinal blockEnd,
    TypedVec<LifeCycleId, HalfOpenRange<BlockOrdinal>> const& excludedRanges, bool countAsGeneration)
{
    bool const recordManagerStats = _shouldRecordManagerStats();
    bool const recordRequestStats = _shouldRecordRequestStats();
    if ((!recordManagerStats && !recordRequestStats) || blockBegin >= blockEnd)
    {
        return;
    }

    bool changed = false;
    for (auto const& [lifeCycle, unused] : mManager->lifeCycles().attentionLifeCycles())
    {
        (void) unused;
        auto const& excluded = excludedRanges[lifeCycle];
        BlockOrdinal const firstEnd = std::min(blockEnd, excluded.beg);
        if (blockBegin < firstEnd)
        {
            changed |= mPendingStats.recordAllocationRange(lifeCycle, blockBegin, firstEnd, mBeamWidth.value(),
                !countAsGeneration, countAsGeneration, recordManagerStats, recordRequestStats);
        }
        BlockOrdinal const secondBegin = std::max(blockBegin, excluded.end);
        if (secondBegin < blockEnd)
        {
            changed |= mPendingStats.recordAllocationRange(lifeCycle, secondBegin, blockEnd, mBeamWidth.value(),
                !countAsGeneration, countAsGeneration, recordManagerStats, recordRequestStats);
        }
    }
    if (changed)
    {
        mManager->markStatsDirty(id);
    }
}

void KvCache::_subtractPendingAllocationRange(BlockOrdinal blockBegin, BlockOrdinal blockEnd)
{
    if (mPendingStats.subtractAllocationRange(blockBegin, blockEnd))
    {
        _refreshStatsDirtyState();
    }
}

bool KvCache::_hasReuseSource(BlockPage const& page)
{
    // `block` is set only while the page occupies its block's slot, so this asks whether
    // the tree still offers the page.
    auto const committedPage = dynamicPointerCast<CommittedPage>(blockPageGetPage(page));
    return committedPage && committedPage->block != nullptr;
}

// ---------------------------------------------------------------------------
// _clearBlocks
// ---------------------------------------------------------------------------

void KvCache::_prefetchBlocksForRelease(size_t beg, size_t end) const noexcept
{
    // Uncommitted blocks release straight back to the pool without touching the radix tree or eviction controller,
    // so only prefetch committed blocks.
    size_t const committedEnd = mNumCommittedBlocks > 0 ? static_cast<size_t>(mNumCommittedBlocks) : 0;
    end = std::min(end, committedEnd);
    if (end <= beg + 2)
    {
        return;
    }
    auto const& blocks = mBlocks.raw();
    for (size_t i = beg; i < end; ++i)
    {
        prefetchObject(&blocks[i], sizeof(SeqBlock));
        if (isExternalStorage(blocks[i].pages.raw()))
        {
            prefetchObject(blocks[i].pages.raw().data(), blocks[i].pages.stdSize() * sizeof(LifeCycleBlockPages));
        }
    }
    for (size_t i = beg; i < end; ++i)
    {
        for (auto const& row : blocks[i].pages)
        {
            if (isExternalStorage(row.raw()))
            {
                prefetchObject(row.raw().data(), row.stdSize() * sizeof(BlockPage));
            }
        }
    }
    for (int stage = 0; stage < SharedPageLock::kReleasePrefetchStages; ++stage)
    {
        for (size_t i = beg; i < end; ++i)
        {
            for (auto const& row : blocks[i].pages)
            {
                for (auto const& bp : row)
                {
                    if (auto const* lock = std::get_if<SharedPageLock>(&bp))
                    {
                        lock->prefetchForRelease(stage);
                    }
                    else if (auto const* holder = std::get_if<SharedPtr<PageHolder>>(&bp))
                    {
                        if (stage == 0)
                        {
                            prefetchObject(holder->get());
                        }
                        else if (stage == 1 && *holder)
                        {
                            prefetchObject((*holder)->page.get(), sizeof(CommittedPage));
                        }
                    }
                }
            }
        }
    }
}

void KvCache::_clearBlocks(bool keepPageIndices)
{
    mPendingSsmSnapshot.reset();
    mPartialCopyRetentionHolds.clear();
    mOptionalPartialCopyRetentionHolds.clear();
    constexpr size_t kReleaseGroup = 32;
    // Drop last block first (mirrors Python: while self._blocks: self._blocks.pop()).
    while (!mBlocks.empty())
    {
        size_t const end = mBlocks.stdSize();
        size_t const beg = end > kReleaseGroup ? end - kReleaseGroup : 0;
        _prefetchBlocksForRelease(beg, end);
        while (mBlocks.stdSize() > beg)
        {
            if (keepPageIndices)
            {
                // The block's own destruction order (tree block, then pages), minus the index updates.
                auto& block = mBlocks.back();
                block.treeBlock.reset();
                for (auto& beamPages : block.pages)
                {
                    for (auto& bp : beamPages)
                    {
                        if (auto* lock = std::get_if<SharedPageLock>(&bp))
                        {
                            KVCM2_POISON_ON_EXCEPT([lock]() { lock->unlock(/*keepPageIndex=*/true); });
                        }
                        bp = std::monostate{};
                    }
                }
            }
            mBlocks.pop_back();
        }
    }
    _freeReservedGpuSlots();
    // Clear SSM blocks.

    for (auto lcId : mManager->lifeCycles().ssmLifeCycleIds())
    {
        for (auto& beamBlock : mSsmBlocks)
            beamBlock[lcId] = std::monostate{};
    }
}

// ---------------------------------------------------------------------------
// _copyPageToTreeBlock: copy a page into a new committed (or SSM committed) page
// attached to a radix tree block. Mirrors Python's _copy_page_to_tree_block.
// ---------------------------------------------------------------------------

CommittedPage* KvCache::_copyPageToTreeBlock(
    SharedPtr<Block> const& treeBlock, LifeCycleId lcIdx, SharedPtr<Page> const& srcPage, int numTokensInBlock)
{
    if (!treeBlock->canReplacePage(lcIdx, numTokensInBlock))
    {
        return treeBlock->getPage(lcIdx);
    }

    auto& storageMgr = mManager->storage();

    // The source page's level, then reachable eviction levels that hold this group and can restore a partial
    // snapshot back to level 0 (so partial snapshots never encode into an unrecoverable read-in-place GPU level).
    bool const isPartialSnapshot = !mManager->lifeCycles().isSsm(lcIdx) && numTokensInBlock < mTokensPerBlock;
    std::vector<CacheLevel> candidateLevels;
    auto const tryAddCandidate = [&](CacheLevel lvl)
    {
        if (std::find(candidateLevels.begin(), candidateLevels.end(), lvl) != candidateLevels.end())
        {
            return;
        }
        if (lvl != kHotLevel && !storageMgr.supportsLayerGroup(lvl, lcIdx))
        {
            return;
        }
        if (isPartialSnapshot && lvl != kHotLevel && !storageMgr.transition(lvl, kHotLevel).allowRestore)
        {
            return;
        }
        candidateLevels.push_back(lvl);
    };
    tryAddCandidate(srcPage->cacheLevel);
    if (isPartialSnapshot && srcPage->cacheLevel == kHotLevel)
    {
        for (CacheLevel const alt : storageMgr.transitionMatrix().evictionTargets(kHotLevel))
        {
            for (std::optional<CacheLevel> lvl = alt; lvl.has_value(); lvl = storageMgr.evictionSuccessor(*lvl))
            {
                tryAddCandidate(*lvl);
            }
        }
    }
    else
    {
        for (std::optional<CacheLevel> lvl = storageMgr.evictionSuccessor(srcPage->cacheLevel); lvl.has_value();
             lvl = storageMgr.evictionSuccessor(*lvl))
        {
            tryAddCandidate(*lvl);
        }
    }

    for (CacheLevel const lvl : candidateLevels)
    {
        PoolGroupIndex const pgIdx = storageMgr.getPoolGroupIndex(lvl, lcIdx);
        Slot newSlot;
        try
        {
            auto slots = storageMgr.newSlotsForPoolGroup(lvl, pgIdx, 1, {}, {}, localityDomainId());
            newSlot = std::move(slots[0]);
        }
        catch (OutOfPagesError const&)
        {
            continue;
        }
        catch (RemoteMemError const&)
        {
            continue; // a failed remote level holds no snapshot either
        }

        CUstream stream = cudaStream();
        newSlot.readyEvent.waitInStream(reinterpret_cast<CudaStream>(stream));
        auto const releaseNewSlot = [&]()
        {
            // Whatever the copy enqueued finishes before the slot is reused.
            newSlot.readyEvent = CachedCudaEvent(reinterpret_cast<CudaStream>(stream));
            storageMgr.releaseSlot(lcIdx, lvl, std::move(newSlot));
        };
        try
        {
            storageMgr.copySlotData(lcIdx, lvl, srcPage->cacheLevel, newSlot.slotId(), srcPage->slotId(), stream);
        }
        catch (RemoteMemError const&)
        {
            releaseNewSlot();
            continue; // the snapshot is optional: a failed remote level holds none, as for the allocation above
        }
        catch (...)
        {
            releaseNewSlot();
            throw;
        }

        newSlot.readyEvent = CachedCudaEvent(reinterpret_cast<CudaStream>(stream));
        auto committed = makeShared<CommittedPage>(
            &storageMgr, treeBlock, lcIdx, lvl, numTokensInBlock, getPriority(treeBlock->ordinal(), lcIdx));
        auto const retention = getRetention(treeBlock->ordinal());
        if (mManager->lifeCycles().isSsm(lcIdx))
        {
            committed->claimRetention(retention.retentionPriority, retention.durationMs);
        }
        else
        {
            committed->inheritRetention(*srcPage);
        }
        committed->setSlot(newSlot);
        // Drops the superseded page, deferred until the copy is issued: an
        // OutOfPagesError above must not destroy a usable shorter snapshot.
        treeBlock->replacePage(lcIdx, committed.get());

        // Schedule for eviction so eviction controller keeps a strong reference,
        // preventing the page from being destroyed.
        storageMgr.scheduleForEviction(*committed);
        return committed.get(); // success
    }
    // No pages available in any level, silently skip snapshot (matches Python).
    return nullptr;
}

// ---------------------------------------------------------------------------
// _snapshotSsmToTreeBlock: snapshot SSM state (live or pending page) to a radix
// tree block for the given committed token count. Mirrors Python's
// _snapshot_ssm_to_tree_block.
// ---------------------------------------------------------------------------

void KvCache::_snapshotSsmToTreeBlock(
    SharedPtr<Block> const& treeBlock, LifeCycleId ssmLcId, int numTokens, bool move, bool fromPending)
{
    if (isPrivateLifeCycle(mManager->lifeCycles()[ssmLcId]))
    {
        return;
    }
    int const numTokensInBlock = numTokens - treeBlock->ordinal().value() * mTokensPerBlock;
    TLLM_CHECK_DEBUG(0 < numTokensInBlock && numTokensInBlock <= mTokensPerBlock);

    if (treeBlock->pageCoverage(ssmLcId) >= numTokensInBlock)
    {
        return;
    }

    if (fromPending)
    {
        TLLM_CHECK_WITH_INFO(mPendingSsmSnapshot.has_value(), "No pending SSM snapshot page to commit");
        TLLM_CHECK_DEBUG(mPendingSsmSnapshot->page()->lifeCycle == ssmLcId);
        SharedPageLock pending = std::move(*mPendingSsmSnapshot);
        mPendingSsmSnapshot.reset();
        auto up = dynamicPointerCast<UncommittedPage>(pending.unlock());
        TLLM_CHECK_DEBUG(up != nullptr);
        // convertToCommitted() installs via replacePage(), dropping any shorter snapshot.
        auto committed = up->convertToCommitted(treeBlock, finishEvent(), numTokensInBlock);
        mManager->storage().scheduleForEviction(*committed);
        return;
    }

    auto& ssmBlock = mSsmBlocks[kDefaultBeamIndex];
    auto* ssmLock = std::get_if<SharedPageLock>(&ssmBlock[ssmLcId]);
    TLLM_CHECK_DEBUG(ssmLock && ssmLock->isValid());
    auto srcPage = ssmLock->page();
    if (move)
    {
        auto unlocked = ssmLock->unlock();
        auto up = dynamicPointerCast<UncommittedPage>(unlocked);
        TLLM_CHECK_DEBUG(up != nullptr);
        ssmBlock[ssmLcId] = std::monostate{};
        // convertToCommitted() installs via replacePage(), dropping any shorter snapshot.
        auto committed = up->convertToCommitted(treeBlock, finishEvent(), numTokensInBlock);
        mManager->storage().scheduleForEviction(*committed);
        return;
    }

    _copyPageToTreeBlock(treeBlock, ssmLcId, srcPage, numTokensInBlock);
}

void KvCache::_reattachOrphanTreeBlocks(BlockOrdinal lastOrdinal, RootBlock& root)
{
    if (lastOrdinal < 0)
    {
        return;
    }

    // Every block at or below `lastOrdinal` is committed, so `treeBlock` is non-null:
    // the walk below relies on that, since a null treeBlock would stop it early and then
    // be dereferenced as `prevNode`.
    auto isDetached = [this](BlockOrdinal ord)
    {
        auto const& sb = mBlocks[ord];
        TLLM_CHECK_DEBUG_WITH_INFO(sb.treeBlock, "committed block must have a tree block");
        return sb.treeBlock->isOrphan();
    };

    // Fast path: the block we are about to use as `prev` is still attached.
    if (!isDetached(lastOrdinal))
    {
        return;
    }

    // Walk back to the deepest ancestor that is still in the tree (or the root).
    BlockOrdinal first = lastOrdinal;
    while (first >= 0 && isDetached(first))
    {
        --first;
    }

    NodeBase* prevNode
        = (first < 0) ? static_cast<NodeBase*>(&root) : static_cast<NodeBase*>(mBlocks[first].treeBlock.get());

    for (BlockOrdinal ord = first + 1; ord <= lastOrdinal; ++ord)
    {
        auto& sb = mBlocks[ord];

        // detachNext() cleared `prev`, `root`, and the parent's map entry, so ordinal, tokens
        // and surviving pages are intact -- re-attaching is enough, nothing to rebuild.
        bool attached = false;
        SharedPtr<Block> inTree = attachOrGetExistingBlock(prevNode, sb.treeBlock, &attached);
        TLLM_CHECK_DEBUG(inTree);

        if (attached && inTree->eventSink)
        {
            // Balances the addRemovedBlock() from detachNext(). If some other block was
            // attached instead, it was already announced when it was created.
            inTree->eventSink->addStoredBlock(*inTree);
        }

        sb.treeBlock = inTree;
        prevNode = inTree.get();
    }
}

// ---------------------------------------------------------------------------
// _snapshotPartialBlockToTree: snapshot a partial final block into the radix
// tree. Mirrors Python's _snapshot_partial_block_to_tree.
// ---------------------------------------------------------------------------

void KvCache::_snapshotPartialBlockToTree(BlockOrdinal ordinal, bool commitSsm, bool ssmFromPending)
{
    int const start = ordinal.value() * mTokensPerBlock;
    int const end = std::min(start + mTokensPerBlock, static_cast<int>(mCommittedTokens.size()));
    std::vector<TokenIdExt> tokens(mCommittedTokens.begin() + start, mCommittedTokens.begin() + end);
    int const numTokens = static_cast<int>(tokens.size());
    TLLM_CHECK_DEBUG(0 < numTokens && numTokens < mTokensPerBlock);

    TLLM_CHECK_DEBUG(!mReuseStateInvalidated);
    NodeBase* prevNode = nullptr;
    RootBlock& root = mManager->radixTree().addOrGetExisting(mReuseScope);
    if (ordinal == BlockOrdinal{0})
    {
        prevNode = &root;
    }
    else
    {
        _reattachOrphanTreeBlocks(ordinal - 1, root);
        prevNode = _getTreeBlock(ordinal - 1).get();
    }

    bool isNew = false;
    SharedPtr<Block> treeBlock = addOrGetExistingBlock(prevNode, tokens, textOnly(), &isNew);
    TLLM_CHECK_DEBUG(treeBlock);
    // When not new we either matched exactly or were given a longer sibling that covers
    // these tokens, so our tokens are a prefix of the block we got back either way.
    TLLM_CHECK_DEBUG(isNew
        || (treeBlock->tokens.size() >= tokens.size()
            && std::equal(tokens.begin(), tokens.end(), treeBlock->tokens.begin())));

    auto& beamBlock = mBlocks.at(ordinal).pages[kDefaultBeamIndex];

    // `treeBlock` may be a longer existing sibling that covers these tokens. Attaching the
    // partial attention pages to it is still correct because each page records the token
    // span it covers, and prefix matching honours that span.
    std::vector<LifeCycleId> attachedLcs;
    for (auto const& [lcIdx, attn] : mManager->lifeCycles().attentionLifeCycles())
    {
        // Publish partial pages for REQUIRED, OPTIONAL, and SINK_REQUIRED_ONLY reuse.
        if (isPrivateLifeCycle(*attn))
        {
            continue;
        }
        auto& bp = beamBlock[lcIdx];
        if (blockPageIsNull(bp) || treeBlock->pageCoverage(lcIdx) >= numTokens)
        {
            continue;
        }
        if (_copyPageToTreeBlock(treeBlock, lcIdx, blockPageGetPage(bp), numTokens) != nullptr)
        {
            attachedLcs.push_back(lcIdx);
        }
    }
    if (commitSsm)
    {
        for (auto lcId : mManager->lifeCycles().ssmLifeCycleIds())
            _snapshotSsmToTreeBlock(treeBlock, lcId, start + numTokens, /*move=*/false, ssmFromPending);
    }
    if (treeBlock->eventSink)
    {
        if (isNew)
        {
            treeBlock->eventSink->addStoredBlock(*treeBlock);
        }
        else
        {
            // The block was already announced, so report just the life cycles this snapshot
            // added. The event manager itself drops the ones whose page does not span the
            // whole block: the payload carries the block's full token list and cannot
            // express a shorter valid prefix.
            for (auto lcIdx : attachedLcs)
            {
                treeBlock->eventSink->addStoredLifeCycle(*treeBlock, lcIdx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// resize
// ---------------------------------------------------------------------------

bool KvCache::resize(std::optional<int> capacity, std::optional<int> historyLength, bool completeOptionalRecovery,
    std::vector<std::vector<BlockOrdinal>> const& incomingBlocks, std::optional<CacheLevel> incomingLevel)
{
    KVCM2_API_GUARD();
    auto const lock = mManager->lockExclusive();
    if (mStatus == Status::UNMATERIALIZED)
    {
        throw LogicError("Cannot resize while cache memory is released");
    }
    bool const hasIncoming
        = std::any_of(incomingBlocks.begin(), incomingBlocks.end(), [](auto const& blocks) { return !blocks.empty(); });

    auto& storage = mManager->storage();
    auto const& lcs = mManager->lifeCycles();
    LifeCycleId const numLc = storage.numLifeCycles();
    std::optional<CacheLevel> inPlaceLevel;
    if (hasIncoming)
    {
        if (incomingBlocks.size() > toSizeT(numLc))
        {
            throw std::out_of_range("resize: no layer group " + std::to_string(numLc.value()));
        }
        inPlaceLevel = incomingLevel.has_value() ? incomingLevel : storage.firstReadInPlaceLevel();
        if (!inPlaceLevel.has_value() || !storage.isReadInPlaceLevel(*inPlaceLevel))
        {
            throw LogicError("resize: incoming_level is not a read-in-place GPU level");
        }
        if (mStatus != Status::ACTIVE)
        {
            throw LogicError("resize with incoming_blocks requires an ACTIVE KvCache");
        }
        if (mBatch != nullptr)
        {
            throw LogicError("A KvCache in a Batch cannot reserve incoming pages; remove it from the Batch first");
        }
        if (mBeamWidth != BeamIndex{1})
        {
            throw LogicError("resize: a request with more than one beam cannot reserve incoming pages");
        }
        if (mEnableSwaScratchReuse || hasScratchSlots())
        {
            throw LogicError(
                "resize: a request with SWA scratch reuse cannot reserve incoming pages; switch it off first");
        }
    }
    TLLM_CHECK_DEBUG(mStatus == Status::ACTIVE);
    TLLM_CHECK_DEBUG(mBlocks.size() == BlockOrdinal{divUp(mCapacity, mTokensPerBlock)});

    int newCap = capacity.value_or(mCapacity);
    int newHist = historyLength.value_or(mHistoryLength);

    if (newHist < mHistoryLength)
        throw std::invalid_argument("History length cannot be decreased");
    if (newCap < newHist)
        throw std::invalid_argument("History length cannot exceed capacity");
    if (hasIncoming && newCap < mCapacity)
        throw std::invalid_argument("resize with incoming_blocks cannot decrease the capacity");

    // A block must be in its host page before it can be selected, and selectable means
    // below the watermark. The write-back is the Batch's, so this only checks that one has
    // covered the move.
    //
    // Only a unit that was in flight has its one copy in a cell, and in flight means below
    // the capacity this resize starts from -- so a request arriving with a history, whose
    // units reached their host pages directly, crosses nothing and needs no flush. That is
    // also what lets a cache be seeded before it joins a Batch.
    if (newHist > mHistoryLength)
    {
        bool crosses = false;
        for (LifeCycleId lc{0}; mBatch != nullptr && lc < mManager->numLifeCycles() && !crosses; ++lc)
        {
            if (mManager->sparseCacheMaxUnits(lc) == 0)
            {
                continue;
            }
            int const unitTokens = mManager->sparseCacheUnitTokens(lc);
            crosses = std::min(newHist, mCapacity) / unitTokens > mHistoryLength / unitTokens;
            if (mManager->sparseCacheIncludesPartialUnits(lc))
            {
                crosses = std::min(newHist, mCapacity) > mHistoryLength;
            }
        }
        if (crosses)
        {
            // Not equality: a step may resize a row more than once, and a row whose growth
            // failed rolls back to a history below the one flushed for it.
            int const flushed = mBatch != nullptr ? mBatch->flushedHistory(*mBatchRow) : 0;
            TLLM_CHECK_WITH_INFO(newHist <= flushed,
                "A sparse KvCache cannot advance history past what has been written back; call "
                "Batch::flushSparseUnits() with the new history first");
        }
    }

    // Blocks above the watermark are in flight: their data lives only in sparse cache cells,
    // so the gap cannot exceed what the reservation can pin. The host-side counterpart of
    // the resolve kernel's in-flight overflow report.
    if (newCap != newHist)
    {
        auto const bound = maxInputLength();
        TLLM_CHECK_WITH_INFO(!bound.has_value() || newCap - newHist <= *bound,
            "capacity - history_length exceeds what the sparse cache can hold in flight");
    }

    bool const advanceGroupHistory = !mGroupHistoryLengths.empty() && completeOptionalRecovery;

    // Scratch reuse: enforce constraint.
    bool enableScratch = mEnableSwaScratchReuse;
    if (enableScratch && newCap < mCapacity && newHist == mHistoryLength)
    {
        // No input tokens become history, so the rewind bound does not apply.
        // Every retained input block must already have a normal page.
        BlockOrdinal const newNumBlocks{divUp(newCap, mTokensPerBlock)};
        auto const& lcs = mManager->lifeCycles();
        for (auto const& [lcId, lc] : lcs)
        {
            if (std::holds_alternative<SsmLifeCycle>(lc))
                continue;
            if (_getScratchRange(lc, newHist, newCap))
            {
                throw std::invalid_argument("Cannot shrink SWA scratch capacity while scratch blocks would remain");
            }
            for (BlockOrdinal ord{divUp(newHist, mTokensPerBlock)}; ord < newNumBlocks; ++ord)
            {
                for (auto const& beamBlock : mBlocks[ord].pages)
                {
                    if (blockPageIsNull(beamBlock[lcId]))
                    {
                        throw std::invalid_argument(
                            "Cannot shrink SWA scratch capacity: a retained live block has no normal page");
                    }
                }
            }
        }
        if (advanceGroupHistory)
        {
            auto backupHolders = _unlockStaleBlocks(newHist, /*advanceGroupHistory=*/true);
            mGroupHistoryLengths.clear();
            for (auto const& backup : backupHolders)
                backup.holder->page->claimRetention(std::nullopt, std::nullopt);
        }
        _subtractPendingAllocationRange(newNumBlocks, mBlocks.size());
        {
            auto scope = recordEventScope();
            _freeReservedGpuSlots();
            _decreaseCapacity(newNumBlocks);
        }
        mCapacity = newCap;
        _refreshGenerationAllocReady();
        TLLM_CHECK_DEBUG(_checkSanity());
        return true;
    }
    if (enableScratch && newCap != mCapacity)
    {
        int const maxRewindLen = _swaScratchMaxRewindLen();
        int const minHistoryLength = std::max(0, mCapacity - maxRewindLen);
        bool const validSwaScratchHistory = minHistoryLength <= newHist && newHist <= mCapacity;
        TLLM_CHECK_WITH_INFO(validSwaScratchHistory,
            "SWA scratch requires old_capacity - max_rewind_len <= history_length <= old_capacity");
        (void) validSwaScratchHistory;
    }

    BlockOrdinal oldNumBlocks{divUp(mCapacity, mTokensPerBlock)};
    BlockOrdinal newNumBlocks{divUp(newCap, mTokensPerBlock)};

    // Validate incoming compressed blocks (disaggregated decode) before mutating any state.
    struct IncomingExchange
    {
        BlockOrdinal ordinal;
        LifeCycleId lifeCycle;
    };

    auto const isIncoming = [&](LifeCycleId lc, BlockOrdinal ord)
    {
        if (!hasIncoming || toSizeT(lc) >= incomingBlocks.size())
        {
            return false;
        }
        auto const& blocks = incomingBlocks[toSizeT(lc)];
        return std::binary_search(blocks.begin(), blocks.end(), ord);
    };
    std::vector<IncomingExchange> exchanges;
    TypedVec<LifeCycleId, SlotCount> inPlaceCounts(numLc, 0);
    TypedVec<LifeCycleId, SlotCount> inPlaceNewCounts(numLc, 0);
    if (hasIncoming)
    {
        for (size_t index = 0; index < incomingBlocks.size(); ++index)
        {
            LifeCycleId const lc{static_cast<int>(index)};
            auto const& blocks = incomingBlocks[index];
            if (blocks.empty())
            {
                continue;
            }
            if (lcs.isSsm(lc) || !storage.isReadInPlaceLifeCycle(*inPlaceLevel, lc))
            {
                throw std::invalid_argument("resize: layer group " + std::to_string(lc.value())
                    + " is not read at cache level " + std::to_string(inPlaceLevel->value()));
            }
            auto const lcStale = _getStaleRange(newHist, lcs.getLifeCycle(lc));
            for (size_t i = 0; i < blocks.size(); ++i)
            {
                BlockOrdinal const ordinal = blocks[i];
                std::string const what = "resize: incoming block " + std::to_string(ordinal.value())
                    + " of layer group " + std::to_string(lc.value());
                if (i > 0 && ordinal <= blocks[i - 1])
                {
                    throw std::invalid_argument("resize: incoming blocks of a layer group must be strictly ascending");
                }
                if (ordinal < BlockOrdinal{0})
                {
                    throw std::invalid_argument(what + " does not exist");
                }
                if (ordinal < BlockOrdinal{mNumCommittedBlocks})
                {
                    throw std::invalid_argument(what + " is already committed");
                }
                if ((static_cast<int64_t>(ordinal.value()) + 1) * mTokensPerBlock > newHist)
                {
                    throw std::invalid_argument(
                        what + " is not a full block inside history length " + std::to_string(newHist));
                }
                if (lcStale.contains(ordinal))
                {
                    throw std::invalid_argument(what + " is outside the window of its layer group");
                }
                if (ordinal >= oldNumBlocks)
                {
                    ++inPlaceCounts[lc];
                    ++inPlaceNewCounts[lc];
                    continue;
                }
                auto const& blockPage = mBlocks[ordinal].pages[kDefaultBeamIndex][lc];
                auto const* pageLock = std::get_if<SharedPageLock>(&blockPage);
                if (pageLock == nullptr || !pageLock->isValid() || pageLock->page()->isCommitted())
                {
                    throw std::invalid_argument(what + " has no uncommitted page to exchange");
                }
                if (pageLock->page()->cacheLevel == *inPlaceLevel)
                {
                    continue;
                }
                ++inPlaceCounts[lc];
                exchanges.push_back({ordinal, lc});
            }
        }
    }

    if (capacity.has_value())
        mAvgCapacity.update(static_cast<double>(newCap));
    if (historyLength.has_value())
        mAvgHistoryLength.update(static_cast<double>(newHist));

    bool const recordGenerationAllocStats = mGenerationAllocReady && newCap > mCapacity;
    if (!hasIncoming && !advanceGroupHistory && !enableScratch && _canShortcutCapacity(newCap)
        && _canShortcutHistoryLength(newHist))
    {
        mCapacity = newCap;
        _publishHistoryLength(newHist);
        _refreshGenerationAllocReady();
        return true;
    }

    // Blocks are only ever appended past oldNumBlocks, and every appended block is
    // allocated for all mBeamWidth beams. That is only correct while the appended
    // ordinals all sit in the per-beam tail, i.e. at or after the shared/per-beam
    // boundary _appendBeams() uses. Beams are added once the prompt is fully
    // materialized (capacity >= promptLength), which puts oldNumBlocks at or past
    // that boundary. Widening a beam during prefill would break the invariant and
    // silently replicate the shared prompt prefix mBeamWidth times.
    TLLM_CHECK_DEBUG(mBeamWidth == BeamIndex{1}
        || oldNumBlocks >= BlockOrdinal{mExpectedPromptLength.value_or(0) / mTokensPerBlock});

    _checkPageIndexBufferCapacity(newNumBlocks);

    auto backupHolders = _unlockStaleBlocks(newHist, advanceGroupHistory);
    TypedVec<LifeCycleId, int> oldGroupHistories;
    if (advanceGroupHistory)
        oldGroupHistories = std::exchange(mGroupHistoryLengths, {});
    auto restoreGroupHistories = FuncGuard(
        [&]()
        {
            if (advanceGroupHistory)
                mGroupHistoryLengths = std::move(oldGroupHistories);
        });

    if (newNumBlocks < oldNumBlocks)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(!hasScratchSlots(), "Cannot shrink while scratch slots exist");
        _subtractPendingAllocationRange(newNumBlocks, oldNumBlocks);
        auto scope = recordEventScope();
        _decreaseCapacity(newNumBlocks);
    }

    auto [excessScratchSlots, deltaScratchSlots, scratchRanges] = _takeExcessScratchSlots(newCap, newHist);

    if (newNumBlocks >= oldNumBlocks)
    {
        // Compute new normal slots needed per lifecycle.
        TypedVec<LifeCycleId, SlotCount> numNewSlots(numLc, 0);
        TypedVec<LifeCycleId, HalfOpenRange<BlockOrdinal>> staleRanges(numLc);
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            if (mManager->lifeCycles().isSsm(lc))
                continue;
            staleRanges[lc] = _getStaleRange(newHist, lcs.getLifeCycle(lc));

            if (enableScratch)
            {
                HalfOpenRange<BlockOrdinal> const newBlockRange{oldNumBlocks, newNumBlocks};
                int const numNewBlocksUsingScratch = intersect(scratchRanges[lc], newBlockRange).length();
                int const numNewNormalBlocks = newBlockRange.length() - numNewBlocksUsingScratch;
                numNewSlots[lc] = static_cast<SlotCount>(numNewNormalBlocks) * mBeamWidth.value();
            }
            else
            {
                auto [staleBeg, staleEnd] = staleRanges[lc];
                int numNewBlocksToAdd;
                if (oldNumBlocks < staleBeg)
                {
                    TLLM_CHECK_DEBUG(newNumBlocks >= staleEnd);
                    numNewBlocksToAdd = (staleBeg - oldNumBlocks) + (newNumBlocks - staleEnd);
                }
                else
                {
                    numNewBlocksToAdd = newNumBlocks - std::max(staleEnd, oldNumBlocks);
                }
                numNewSlots[lc] = static_cast<SlotCount>(numNewBlocksToAdd) * mBeamWidth.value();
            }
        }

        // Incoming blocks reserve at *inPlaceLevel instead of level 0.
        if (hasIncoming)
        {
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                numNewSlots[lc] -= inPlaceNewCounts[lc];
            }
        }

        // Compute net allocation counts (normal + scratch delta).
        TypedVec<LifeCycleId, SlotCount> netAllocCounts(numLc, 0);
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
            netAllocCounts[lc] = numNewSlots[lc] + static_cast<SlotCount>(deltaScratchSlots[lc]);

        // Allocate compressed incoming slots (if any) and level-0 slots under one unified rollback path.
        TypedVec<LifeCycleId, std::vector<Slot>> inPlaceSlots(numLc);
        TypedVec<LifeCycleId, std::vector<Slot>> newSlots(numLc);
        auto const releaseInPlaceSlots = [&]()
        {
            if (!inPlaceLevel.has_value())
            {
                return;
            }
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                for (auto& slot : inPlaceSlots[lc])
                {
                    if (slot.hasValidSlot())
                    {
                        storage.releaseSlot(lc, *inPlaceLevel, std::move(slot));
                    }
                }
                inPlaceSlots[lc].clear();
            }
        };
        bool const anyInPlace
            = hasIncoming && std::any_of(inPlaceCounts.begin(), inPlaceCounts.end(), [](SlotCount c) { return c > 0; });
        bool const anyPositive
            = std::any_of(netAllocCounts.begin(), netAllocCounts.end(), [](SlotCount c) { return c > 0; });
        if (anyInPlace || anyPositive)
        {
            try
            {
                auto [migrationRecorder, dropRecorder] = _migrationRecorders();
                if (anyInPlace)
                {
                    inPlaceSlots = storage.newSlots(*inPlaceLevel, inPlaceCounts, migrationRecorder, dropRecorder);
                }
                if (anyPositive)
                {
                    TypedVec<LifeCycleId, SlotCount> allocCounts(numLc);
                    for (LifeCycleId lc{0}; lc < numLc; ++lc)
                        allocCounts[lc] = std::max(SlotCount{0}, netAllocCounts[lc]);
                    newSlots = storage.newGpuSlots(allocCounts, migrationRecorder, dropRecorder, localityDomainId());
                }
            }
            catch (OutOfPagesError const&)
            {
                releaseInPlaceSlots();
                _recoverExcessScratchSlots(excessScratchSlots);
                _lockHeldBlocks(backupHolders);
                return false;
            }
            catch (...)
            {
                releaseInPlaceSlots();
                _recoverExcessScratchSlots(excessScratchSlots);
                _lockHeldBlocks(backupHolders);
                throw;
            }
        }

        // Wait on newly allocated slots once here; excess scratch slots detached below
        // are waited on separately so we never re-scan or re-wait new slot events.
        {
            std::vector<CUevent> newSlotEvents;
            for (auto const& lcSlots : newSlots)
            {
                for (auto const& slot : lcSlots)
                {
                    if (CUevent const h = slot.readyEvent.handle())
                    {
                        newSlotEvents.push_back(h);
                    }
                }
            }
            if (!newSlotEvents.empty())
            {
                streamWaitEvents(reinterpret_cast<CudaStream>(cudaStream()), std::move(newSlotEvents));
            }
        }

        // Combine: new slots + excess scratch detached slots.
        TypedVec<LifeCycleId, std::vector<Slot>> slots(numLc);
        std::vector<CUevent> excessScratchEvents;
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            auto& combined = slots[lc];
            combined = std::move(newSlots[lc]);
            for (auto& lock : excessScratchSlots[lc])
            {
                auto slot = lock.detachSlot();
                if (CUevent const h = slot.readyEvent.handle())
                {
                    excessScratchEvents.push_back(h);
                }
                combined.push_back(std::move(slot));
            }
            excessScratchSlots[lc].clear();
        }
        if (!excessScratchEvents.empty())
        {
            streamWaitEvents(reinterpret_cast<CudaStream>(cudaStream()), std::move(excessScratchEvents));
        }

        // Release excess if net is negative.
        if (std::any_of(netAllocCounts.begin(), netAllocCounts.end(), [](SlotCount c) { return c < 0; }))
        {
            auto scope = recordEventScope();
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                for (SlotCount i = 0; i < -netAllocCounts[lc]; ++i)
                {
                    auto slot = std::move(slots[lc].back());
                    slots[lc].pop_back();
                    slot.readyEvent = finishEvent();
                    mManager->storage().releaseSlot(lc, kHotLevel, std::move(slot));
                }
            }
        }

        // Assert correct combined slot count.
        if (TLLM_UNLIKELY(gDebug))
        {
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                SlotCount const expected
                    = numNewSlots[lc] + std::max(SlotCount{0}, static_cast<SlotCount>(deltaScratchSlots[lc]));
                TLLM_CHECK(static_cast<SlotCount>(slots[lc].size()) == expected);
            }
        }

        // Fulfill additional scratch slots (pop from end of combined slots).
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            for (int i = 0; i < deltaScratchSlots[lc]; ++i)
            {
                auto slot = std::move(slots[lc].back());
                slots[lc].pop_back();
                mScratchSlots[lc].emplaceBack(std::move(slot), *this, lc, /*skipWait=*/true);
            }
        }

        // Wait for incoming read-in-place slots (level-0 newSlots and excess scratch slots were waited on above).
        if (anyInPlace)
        {
            std::vector<CUevent> readyEvents;
            for (auto const& lcSlots : inPlaceSlots)
                for (auto const& slot : lcSlots)
                    readyEvents.push_back(slot.readyEvent.handle());
            if (!readyEvents.empty())
                streamWaitEvents(reinterpret_cast<CudaStream>(cudaStream()), std::move(readyEvents));
        }
        // Scratch and stale blocks do not consume per-request KV pages, so exclude them from allocation stats.
        auto const& excludedRanges = enableScratch ? scratchRanges : staleRanges;
        _recordResizePendingAllocations(oldNumBlocks, newNumBlocks, excludedRanges, recordGenerationAllocStats);

        // Resize page index buffers.
        TLLM_CHECK_DEBUG(std::all_of(mBasePageIndices.begin(), mBasePageIndices.end(),
            [oldNumBlocks](auto const& beamIndices)
            {
                return std::all_of(beamIndices.begin(), beamIndices.end(),
                    [oldNumBlocks](auto const& buf)
                    {
                        auto const* vec = std::get_if<std::vector<int>>(&buf);
                        return !vec || vec->size() == toSizeT(oldNumBlocks);
                    });
            }));

        // Create SeqBlocks for new ordinals (pop slots from end, matching Python).
        _resizePageIndexBuffers(newNumBlocks);
        size_t numNewPages = 0;
        for (auto const& lcSlots : slots)
            numNewPages += lcSlots.size();
        if (hasIncoming)
        {
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
                numNewPages += static_cast<size_t>(inPlaceNewCounts[lc]);
        }
        PageSlab slab(numNewPages);
        // Geometric, so decode growth one block at a time does not move every block each time.
        if (toSizeT(newNumBlocks) > mBlocks.capacity())
        {
            mBlocks.reserve(BlockOrdinal{std::max(newNumBlocks.value(), 2 * oldNumBlocks.value())});
        }
        for (BlockOrdinal ord = oldNumBlocks; ord < newNumBlocks; ++ord)
        {
            SeqBlock sb;
            sb.pages.resize(mBeamWidth);
            for (auto& row : sb.pages)
                row.resize(numLc);
            for (BeamIndex bi{0}; bi < mBeamWidth; ++bi)
            {
                for (LifeCycleId lc{0}; lc < numLc; ++lc)
                {
                    if (mManager->lifeCycles().isSsm(lc))
                        continue; // SSM pages live in mSsmBlocks, not in mBlocks
                    if (enableScratch)
                    {
                        if (scratchRanges[lc].contains(ord))
                            continue; // Scratch block — no per-block page allocation.
                    }
                    else
                    {
                        auto [staleBeg, staleEnd] = staleRanges[lc];
                        if (staleBeg <= ord && ord < staleEnd)
                            continue;
                    }
                    bool const incoming = isIncoming(lc, ord);
                    auto& srcSlots = incoming ? inPlaceSlots[lc] : slots[lc];
                    auto slot = std::move(srcSlots.back());
                    srcSlots.pop_back();
                    auto page
                        = slab.makeShared<UncommittedPage>(*this, ord, lc, incoming ? *inPlaceLevel : kHotLevel, bi);
                    page->incoming = incoming;
                    page->setSlot(slot);
                    sb.pages[bi][lc] = page->lock(*this, bi, ord, lc, /*skipWait=*/true, &slab);
                }
            }
            mBlocks.push_back(std::move(sb));
        }

        // Exchange existing uncommitted level-0 pages named in incomingBlocks for reserved pages at *inPlaceLevel.
        if (!exchanges.empty())
        {
            std::vector<SharedPtr<UncommittedPage>> replacements;
            replacements.reserve(exchanges.size());
            for (auto const& ex : exchanges)
            {
                auto const& hotPage
                    = *std::get<SharedPageLock>(mBlocks[ex.ordinal].pages[kDefaultBeamIndex][ex.lifeCycle]).page();
                auto page
                    = makeShared<UncommittedPage>(*this, ex.ordinal, ex.lifeCycle, *inPlaceLevel, kDefaultBeamIndex);
                page->incoming = true;
                page->inheritRetention(hotPage);
                replacements.push_back(std::move(page));
            }
            auto scope = recordEventScope();
            bool cutsPartialMatch = false;
            for (size_t i = 0; i < exchanges.size(); ++i)
            {
                auto const& ex = exchanges[i];
                auto& blockPage = mBlocks[ex.ordinal].pages[kDefaultBeamIndex][ex.lifeCycle];
                SharedPtr<Page> hotPage = std::get<SharedPageLock>(blockPage).unlock();
                blockPage = std::monostate{};
                auto& page = replacements[i];
                page->setSlot(inPlaceSlots[ex.lifeCycle].back());
                inPlaceSlots[ex.lifeCycle].pop_back();
                hotPage.reset();
                blockPage = page->lock(*this, kDefaultBeamIndex, ex.ordinal, ex.lifeCycle, /*skipWait=*/true);
                cutsPartialMatch = cutsPartialMatch || ex.ordinal == BlockOrdinal{mNumCommittedBlocks};
            }
            size_t const boundary = static_cast<size_t>(mNumCommittedBlocks) * static_cast<size_t>(mTokensPerBlock);
            if (cutsPartialMatch && mCommittedTokens.size() > boundary)
            {
                mCommittedTokens.resize(boundary);
            }
        }
        TLLM_CHECK_DEBUG(std::all_of(slots.begin(), slots.end(), [](auto const& vec) { return vec.empty(); })
            && std::all_of(inPlaceSlots.begin(), inPlaceSlots.end(), [](auto const& vec) { return vec.empty(); }));
    }

    for (auto const& backup : backupHolders)
    {
        // Leaving the attention window ends the retention interval without changing priority.
        backup.holder->page->claimRetention(std::nullopt, std::nullopt);
    }
    restoreGroupHistories.cancel();
    mCapacity = newCap;
    _publishHistoryLength(newHist);
    _refreshGenerationAllocReady();
    if (hasIncoming)
    {
        _onPageStorageChanged();
    }
    TLLM_CHECK_DEBUG(_checkSanity());
    return true;
}

void KvCache::setCapacity(int cap)
{
    if (mEnableSwaScratchReuse)
    {
        throw std::invalid_argument(
            "Cannot use capacity setter when SWA scratch reuse is enabled. "
            "Use resize(capacity, history_length) instead.");
    }
    if (!resize(cap, std::nullopt))
        throw OutOfPagesError("Not enough pages in GPU memory");
}

void KvCache::setHistoryLength(int historyLength)
{
    if (!mGroupHistoryLengths.empty())
        throw LogicError("Pending OPTIONAL recovery requires resize() to explicitly preserve or complete recovery");
    if (!resize(std::nullopt, historyLength))
        throw OutOfPagesError("Not enough pages to advance history");
}

bool KvCache::_canShortcutCapacity(int newCap) const
{
    if (newCap == mCapacity)
        return true;
    return divUp(newCap, mTokensPerBlock) == divUp(mCapacity, mTokensPerBlock);
}

bool KvCache::_canShortcutHistoryLength(int newHist) const
{
    if (newHist == mHistoryLength)
        return true;
    // Check if stale range changes for any lifecycle.
    for (auto [lcId, lc] : mManager->lifeCycles())
    {
        bool changed = std::visit(
            [&](auto const& v) -> bool
            {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, SsmLifeCycle>)
                {
                    // history_length change does not impact blocks at all.
                    return false;
                }
                else
                {
                    static_assert(std::is_same_v<T, AttnLifeCycle>);
                    if (!v.windowSize.has_value())
                        return false;
                    return v.getStaleRange(newHist, mTokensPerBlock)
                        != v.getStaleRange(mHistoryLength, mTokensPerBlock);
                }
            },
            lc);
        if (changed)
            return false;
    }
    return true;
}

void KvCache::_refreshGenerationAllocReady()
{
    if (mExpectedPromptLength.has_value() && mHistoryLength >= *mExpectedPromptLength)
    {
        mGenerationAllocReady = true;
    }
}

void KvCache::_decreaseCapacity(BlockOrdinal newNumBlocks)
{
    while (mBlocks.size() > newNumBlocks)
    {
        auto& sb = mBlocks.back();
        for (auto& beamPages : sb.pages)
            for (auto& bp : beamPages)
                bp = std::monostate{};
        sb.treeBlock.reset();
        mBlocks.pop_back();
    }
    _resizePageIndexBuffers(newNumBlocks);
}

void KvCache::setBeamWidth(BeamIndex beamWidth)
{
    KVCM2_API_GUARD();
    if (beamWidth < BeamIndex{1})
        throw std::invalid_argument("beam_width must be positive");
    if (beamWidth == mBeamWidth)
        return;
    if (mStatus == Status::CLOSED)
        throw LogicError("Cannot change beam_width after close()");
    if (mStatus == Status::UNMATERIALIZED)
    {
        throw LogicError("Cannot change beam_width while cache memory is released");
    }
    auto const apiLock = mManager->lockExclusive();
    if (mManager->enablePartialCommit())
        throw AssertionError("beam_width changes are not supported with partial commit");

    if (beamWidth < mBeamWidth)
    {
        auto scope = recordEventScope();
        for (auto& block : mBlocks)
            _truncateBlockBeams(block, beamWidth);
        mSsmBlocks.resize(beamWidth);
        mBasePageIndices.resize(beamWidth);
    }
    else
    {
        _appendBeams(mBeamWidth, beamWidth);
    }
    mBeamWidth = beamWidth;
    _onPageStorageChanged();
    TLLM_CHECK_DEBUG(_checkSanity());
}

void KvCache::_truncateBlockBeams(SeqBlock& block, BeamIndex beamWidth)
{
    if (block.pages.size() <= beamWidth)
        return;
    BeamBlockPages removed;
    while (block.pages.size() > beamWidth)
    {
        removed.push_back(std::move(block.pages.back()));
        block.pages.pop_back();
    }
    // Destroy removed locks only after the owning block no longer exposes
    // their beam rows. UncommittedPage::~UncommittedPage() validates this.
}

void KvCache::_appendBeams(BeamIndex oldBeamWidth, BeamIndex newBeamWidth)
{
    TLLM_CHECK_DEBUG(oldBeamWidth == mBeamWidth && oldBeamWidth < newBeamWidth);
    if (mStatus != Status::ACTIVE)
    {
        bool const hasSsmPages = std::any_of(mSsmBlocks.begin(), mSsmBlocks.end(),
            [](auto const& beamBlock) {
                return std::any_of(
                    beamBlock.begin(), beamBlock.end(), [](auto const& bp) { return !blockPageIsNull(bp); });
            });
        if (!mBlocks.empty() || hasSsmPages)
        {
            throw LogicError("Changing beam_width on a suspended non-empty KV cache is not supported");
        }
    }

    auto& storage = mManager->storage();
    LifeCycleId const numLc = storage.numLifeCycles();
    int const numNewBeams = newBeamWidth - oldBeamWidth;
    int const promptLength = mExpectedPromptLength.value_or(0);
    BlockOrdinal const firstGenerationBlock{promptLength / mTokensPerBlock};

    // Slot accounting and the copy loops below must agree exactly, or the
    // trailing "all slots consumed" check trips and the surplus slots leak.
    // Both sides therefore key off blockPageGetPage(), which is stricter than
    // blockPageIsNull(): a slot holding an invalidated lock or an empty holder
    // is not a copy source.
    TypedVec<LifeCycleId, SlotCount> slotCounts(numLc, 0);
    for (BlockOrdinal ordinal = firstGenerationBlock; ordinal < mBlocks.size(); ++ordinal)
    {
        auto const& block = mBlocks[ordinal];
        // Committed blocks are canonicalized to beam 0 and shared through
        // cache indirection, even if the prompt-length hint is conservative.
        if (block.isCommitted())
            continue;
        auto const& sourceBeamBlock = block.pages[kDefaultBeamIndex];
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            if (auto const sourcePage = blockPageGetPage(sourceBeamBlock[lc]))
            {
                if (sourcePage->cacheLevel != kHotLevel)
                {
                    throw LogicError(
                        "Changing beam_width while uncommitted incoming pages reside at a compressed GPU level is "
                        "not supported");
                }
                slotCounts[lc] += numNewBeams;
            }
        }
    }

    TypedVec<LifeCycleId, SharedPtr<Page>> sourceSsmPages(numLc);
    for (auto lcId : mManager->lifeCycles().ssmLifeCycleIds())
    {
        sourceSsmPages[lcId] = blockPageGetPage(mSsmBlocks[kDefaultBeamIndex][lcId]);
        if (sourceSsmPages[lcId])
            slotCounts[lcId] += numNewBeams;
    }

    auto [migrationRecorder, dropRecorder] = _migrationRecorders();
    auto newSlots = storage.newGpuSlots(slotCounts, migrationRecorder, dropRecorder, localityDomainId());

    // Page-index rows must exist before locking the copied pages because lock()
    // immediately publishes the page index through updateBasePageIndex().
    for (BeamIndex bi = oldBeamWidth; bi < newBeamWidth; ++bi)
    {
        LifeCyclePageIndexBuffers pageIndices(numLc);
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
            pageIndices[lc] = std::vector<int>(mBlocks.stdSize(), kBadPageIndex.value());
        mBasePageIndices.push_back(std::move(pageIndices));
    }

    std::vector<CUevent> readyEvents;
    for (auto const& lcSlots : newSlots)
        for (auto const& slot : lcSlots)
            readyEvents.push_back(slot.readyEvent.handle());
    if (!readyEvents.empty())
        streamWaitEvents(reinterpret_cast<CudaStream>(cudaStream()), std::move(readyEvents));

    auto copyPage = [&](SharedPtr<Page> const& sourcePage, Slot& slot, BlockOrdinal ordinal, LifeCycleId lc,
                        BeamIndex beamIdx) -> BlockPage
    {
        TLLM_CHECK_DEBUG(sourcePage && sourcePage->cacheLevel == kHotLevel);
        storage.copySlotData(lc, kHotLevel, kHotLevel, slot.slotId(), sourcePage->slotId(), cudaStream());

        KVCacheIterationStatsDelta iterationStats;
        iterationStats.iterIntraDeviceCopyBlocks = 1;
        iterationStats.iterIntraDeviceCopyBytes = sumSlotBytes(storage, kHotLevel, lc);
        _recordDirectIterationStats(lc, iterationStats);

        auto page = makeShared<UncommittedPage>(*this, ordinal, lc, kHotLevel, beamIdx);
        page->setSlot(slot);
        return page->lock(*this, beamIdx, ordinal, lc, /*skipWait=*/true);
    };

    for (BlockOrdinal ordinal = firstGenerationBlock; ordinal < mBlocks.size(); ++ordinal)
    {
        auto& block = mBlocks[ordinal];
        if (block.isCommitted())
            continue;
        for (BeamIndex beamIdx = oldBeamWidth; beamIdx < newBeamWidth; ++beamIdx)
        {
            LifeCycleBlockPages newBeamBlock(numLc);
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                // By value: push_back() below may reallocate block.pages.
                auto const sourcePage = blockPageGetPage(block.pages[kDefaultBeamIndex][lc]);
                if (!sourcePage)
                    continue;
                auto& slot = newSlots[lc].back();
                newBeamBlock[lc] = copyPage(sourcePage, slot, ordinal, lc, beamIdx);
                newSlots[lc].pop_back();
                if (_shouldRecordStats())
                {
                    bool const changed = mPendingStats.recordAllocationRange(lc, ordinal, ordinal + 1,
                        /*beamWidth=*/1, /*countAsMissed=*/false, /*countAsGeneration=*/true,
                        /*recordManagerStats=*/_shouldRecordManagerStats(),
                        /*recordRequestStats=*/_shouldRecordRequestStats());
                    if (changed)
                        mManager->markStatsDirty(id);
                }
            }
            block.pages.push_back(std::move(newBeamBlock));
        }
    }

    for (BeamIndex beamIdx = oldBeamWidth; beamIdx < newBeamWidth; ++beamIdx)
    {
        LifeCycleBlockPages newSsmBlock(numLc);
        for (auto lcId : mManager->lifeCycles().ssmLifeCycleIds())
        {
            if (auto const& source = sourceSsmPages[lcId])
            {
                auto& slot = newSlots[lcId].back();
                newSsmBlock[lcId] = copyPage(source, slot, kBadBlockOrdinal, lcId, beamIdx);
                newSlots[lcId].pop_back();
            }
        }
        mSsmBlocks.push_back(std::move(newSsmBlock));
    }

    TLLM_CHECK_DEBUG(std::all_of(newSlots.begin(), newSlots.end(), [](auto const& slots) { return slots.empty(); }));
}

HalfOpenRange<BlockOrdinal> KvCache::_getStaleRange(int historyLength, LifeCycle const& lc) const
{
    if (!mGroupHistoryLengths.empty())
    {
        auto const group = mManager->lifeCycles().getId(lc);
        if (_recoversGroup(group))
            historyLength = std::min(historyLength, mGroupHistoryLengths[group]);
    }
    return kv_cache_manager_v2::getStaleRange(lc, historyLength, mTokensPerBlock);
}

std::vector<KvCache::StaleBackup> KvCache::_unlockStaleBlocks(int newHistoryLength, bool advanceGroupHistory)
{
    std::vector<StaleBackup> ret;
    if (newHistoryLength == mHistoryLength && !advanceGroupHistory)
        return ret;

    auto scope = recordEventScope();
    auto const& lcs = mManager->lifeCycles();
    LifeCycleId numLc = mManager->storage().numLifeCycles();

    for (LifeCycleId lcIdx{0}; lcIdx < numLc; ++lcIdx)
    {
        LifeCycle const& lc = lcs.getLifeCycle(lcIdx);
        // SSM pages live in mSsmBlocks, not _blocks — skip.
        if (std::holds_alternative<SsmLifeCycle>(lc))
            continue;
        // Full-attention (no SWA) has empty stale range — skip.
        auto const& alc = std::get<AttnLifeCycle>(lc);
        if (!alc.windowSize.has_value())
            continue;

        auto oldRange = _getStaleRange(mHistoryLength, lc);
        auto newRange = advanceGroupHistory ? getStaleRange(lc, newHistoryLength, mTokensPerBlock)
                                            : _getStaleRange(newHistoryLength, lc);

        BlockOrdinal unlockStart = std::max(oldRange.end, newRange.beg);
        BlockOrdinal unlockEnd = std::min(mBlocks.size(), newRange.end);

        for (BlockOrdinal ord = unlockStart; ord < unlockEnd; ++ord)
        {
            auto& sb = mBlocks[ord];
            bool isCommitted = sb.isCommitted();
            // A partial tail can expire pages still needed at the preceding
            // aligned checkpoint. Keep its entire live window until publication.
            int const alignedEnd = newHistoryLength / mTokensPerBlock * mTokensPerBlock;
            bool const keepAlignedCheckpoint = allowsCheckpoint(alc) && ord < BlockOrdinal{alignedEnd / mTokensPerBlock}
                && !(advanceGroupHistory ? getStaleRange(lc, alignedEnd, mTokensPerBlock)
                                         : _getStaleRange(alignedEnd, lc))
                        .contains(ord);
            bool holdForCommit = !isPrivateLifeCycle(alc) && (!mManager->commitMinSnapshot() || keepAlignedCheckpoint)
                && !isCommitted && (mCommitState == CommitState::ALLOWED);

            for (BeamIndex bi{0}; bi < sb.pages.size(); ++bi)
            {
                auto& bp = sb.pages[bi][lcIdx];
                if (blockPageIsNull(bp))
                {
                    // No page to unlock: scratch block, commit_min_snapshot early
                    // release, or a stale block created unallocated by resize().
                    continue;
                }
                TLLM_CHECK_DEBUG(std::holds_alternative<SharedPageLock>(bp));
                auto holder = blockPageGetPage(bp)->hold();
                ret.push_back({ord, bi, lcIdx, holder});
                bp = holdForCommit ? BlockPage{std::move(holder)} : BlockPage{std::monostate{}};
            }
        }
    }
    return ret;
}

void KvCache::_lockHeldBlocks(std::vector<StaleBackup> const& backup)
{
    std::vector<BatchedLockTarget> targets;
    targets.reserve(backup.size());
    for (auto const& b : backup)
        targets.push_back({b.holder->page, b.beamIdx, b.ordinal, b.lcId});

    auto locks = batchedLockPages(*this, targets);
    for (size_t i = 0; i < locks.size(); ++i)
    {
        auto const& t = backup[i];
        mBlocks[t.ordinal].pages[t.beamIdx][t.lcId] = std::move(locks[i]);
    }
}

// ---------------------------------------------------------------------------
// _takeUncommittedPage — extract uncommitted pages from a SeqBlock.
// Mirrors Python's _take_uncommitted_page().
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, KvCache::TakenPage> KvCache::_takeUncommittedPage(SeqBlock& sb, BeamIndex beamIdx)
{
    LifeCycleId numLc = mManager->storage().numLifeCycles();
    TypedVec<LifeCycleId, TakenPage> result(numLc, TakenPage{nullptr, false});
    for (LifeCycleId lc{0}; lc < numLc; ++lc)
    {
        if (mManager->lifeCycles().isSsm(lc) || isPrivateLifeCycle(mManager->lifeCycles()[lc]))
        {
            continue;
        }
        auto& bp = sb.pages[beamIdx][lc];
        if (auto* lock = std::get_if<SharedPageLock>(&bp))
        {
            auto up = dynamicPointerCast<UncommittedPage>(lock->page());
            TLLM_CHECK_WITH_INFO(up, "page must be UncommittedPage");
            result[lc] = {up, true};
        }
        else if (auto* holder = std::get_if<SharedPtr<PageHolder>>(&bp))
        {
            TLLM_CHECK_DEBUG(*holder);
            auto up = dynamicPointerCast<UncommittedPage>((*holder)->page);
            TLLM_CHECK_WITH_INFO(up, "page must be UncommittedPage");
            result[lc] = {up, false};
        }
        bp = std::monostate{};
    }
    return result;
}

SharedPageLock KvCache::_lockCommittedPage(
    SharedPtr<CommittedPage> const& committed, BlockOrdinal ordinal, LifeCycleId lc)
{
    CUevent const readyHandle = committed->readyEvent.handle();
    bool const ownEvent = mFinishEvent.has_value() && readyHandle == mFinishEvent->handle();
    bool const sameStream
        = mCudaStream.has_value() && mFinishEventStream.has_value() && *mFinishEventStream == *mCudaStream;
    TLLM_CHECK_DEBUG_WITH_INFO(
        !mFinishEvent.has_value() || ownEvent, "a page committed in this scope must carry the scope's finish event");
    bool const skipWait = (readyHandle == nullptr) || (ownEvent && sameStream);
    return committed->lock(*this, kDefaultBeamIndex, ordinal, lc, skipWait);
}

// ---------------------------------------------------------------------------
// _commitBlock — shared logic for committing a single block.
// Mirrors Python's _commit_block(ordinal, is_last).
// Caller must have recordEventScope() open so finishEvent() works.
// On VIRTUAL_STOP or when isLast is true, transitions to USER_STOP and
// calls _onStopCommitting() — callers do not need post-call cleanup.
// ---------------------------------------------------------------------------

void KvCache::_commitBlock(int ord, bool isLast, bool commitSsm, bool moveSsm, bool ssmFromPending)
{
    TLLM_CHECK_DEBUG(mCommitState == CommitState::ALLOWED);
    TLLM_CHECK_DEBUG(ord == mNumCommittedBlocks);

    auto& sb = mBlocks.at(BlockOrdinal{ord});

    // Build token block — always slice up to tokens_per_block; is_full tells us
    // whether we got a full block's worth.  Mirrors Python's:
    //   tokens = self._committed_tokens[start : start + tokens_per_block]
    //   is_full = len(tokens) == tokens_per_block
    int start = ord * mTokensPerBlock;
    int end = std::min(start + mTokensPerBlock, static_cast<int>(mCommittedTokens.size()));
    std::vector<TokenIdExt> tokenBlock(mCommittedTokens.begin() + start, mCommittedTokens.begin() + end);
    int const numTokens = static_cast<int>(tokenBlock.size());
    bool const isFull = (numTokens == mTokensPerBlock);

    if (!isLast && !isFull)
        throw LogicError("Cannot commit block that is not full except last block");

    // Prev node lookup (root or previous committed block).
    TLLM_CHECK_DEBUG(!mReuseStateInvalidated);
    RootBlock& root = mManager->radixTree().addOrGetExisting(mReuseScope);
    LifeCycleId numLc = mManager->storage().numLifeCycles();

    NodeBase* prevNode = &root;
    if (ord > 0)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(mBlocks[BlockOrdinal{ord - 1}].treeBlock, "prev block must be committed");
        _reattachOrphanTreeBlocks(BlockOrdinal{ord - 1}, root);
        prevNode = mBlocks[BlockOrdinal{ord - 1}].treeBlock.get();
    }

    // Find or create a block in the radix tree. A non-new result is either an exact match
    // or a longer sibling that covers these tokens; both are usable here.
    bool blockIsNew = false;
    SharedPtr<Block> newBlock = addOrGetExistingBlock(prevNode, tokenBlock, textOnly(), &blockIsNew);
    TLLM_CHECK_DEBUG(newBlock);
    TLLM_CHECK_DEBUG(newBlock->tokensPerBlock() == mTokensPerBlock);
    // In reuse case, verify token match (mirrors Python: tree_block.tokens[:num_tokens] == tokens).
    TLLM_CHECK_DEBUG(blockIsNew
        || (newBlock->tokens.size() >= tokenBlock.size()
            && std::equal(tokenBlock.begin(), tokenBlock.end(), newBlock->tokens.begin())));

    bool didCommit = false;

    if (blockIsNew)
    {
        // New block: take uncommitted pages, convert to committed.
        // Mirrors Python's _take_uncommitted_page + convert path.
        auto taken = _takeUncommittedPage(sb, kDefaultBeamIndex);
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            auto& [up, locked] = taken[lc];
            if (!up)
                continue;
            auto committed = up->convertToCommitted(newBlock, finishEvent(), numTokens);
            if (locked)
            {
                sb.pages[kDefaultBeamIndex][lc] = _lockCommittedPage(committed, static_cast<BlockOrdinal>(ord), lc);
            }
            else
            {
                sb.pages[kDefaultBeamIndex][lc] = committed->hold();
            }
        }
        sb.treeBlock = newBlock;
        ++mNumCommittedBlocks;
        if (newBlock->eventSink)
        {
            newBlock->eventSink->addStoredBlock(*newBlock);
        }
        didCommit = true;
    }
    else if (newBlock->isFull() && mManager->allowSeqRebasing() && isFull)
    {
        // Existing block: rebase — reuse existing block's committed pages.
        // Mirrors Python's `elif tree_block.is_full and allow_seq_rebasing and is_full` path.
        std::vector<BatchedLockTarget> reuseTasks;
        for (LifeCycleId lc{0}; lc < numLc; ++lc)
        {
            if (mManager->lifeCycles().isSsm(lc))
                continue;
            if (isPrivateLifeCycle(mManager->lifeCycles()[lc]))
            {
                continue;
            }
            auto& bp = sb.pages[kDefaultBeamIndex][lc];
            if (blockPageIsNull(bp))
                continue;
            // A page covering fewer tokens than this block spans (moved in from a shorter
            // sibling) is NOT a substitute for our own full page: adopting it would feed
            // uninitialized KV for the uncovered tail into a live request.
            auto* existingPage = newBlock->getPage(lc);
            if (existingPage != nullptr && existingPage->numTokensInBlock < numTokens)
            {
                existingPage = nullptr;
            }
            bool isLocked = std::holds_alternative<SharedPageLock>(bp);
            auto const& storage = mManager->storage();
            bool const upgradeEncoded = existingPage != nullptr && storage.usesExplicitRouting()
                && storage.cacheFormat(existingPage->cacheLevel) != kNativeFormat;
            if (existingPage != nullptr && existingPage->cacheLevel != kHotLevel
                && (storage.hasRemoteLevel() || upgradeEncoded
                    || (!storage.isReadInPlaceLevel(existingPage->cacheLevel)
                        && storage.lockLevel(*existingPage) != kHotLevel)))
            {
                // Keep the recomputed native page when the tree holds an encoded/remote/non-hot-lockable copy.
                // Other active requests retain their SharedPtr references to the old copy.
                if (auto* lock = std::get_if<SharedPageLock>(&bp))
                {
                    auto up = dynamicPointerCast<UncommittedPage>(lock->page());
                    if (up && up->cacheLevel == kHotLevel)
                    {
                        CacheLevel const coldLevel = existingPage->cacheLevel;
                        auto* superseded = newBlock->unlinkPage(lc, existingPage);
                        existingPage = nullptr;
                        // Kept until ours took over its retention, as reusing it would have kept it.
                        SharedPtr<Page> const supersededPage
                            = superseded != nullptr ? superseded->sharedFromThis() : SharedPtr<Page>{};
                        if (superseded != nullptr && superseded->scheduledForEviction() && !superseded->holder.lock())
                        {
                            superseded->manager->excludeFromEviction(*superseded);
                        }
                        bp = std::monostate{};
                        auto committed
                            = up->convertToCommitted(newBlock, finishEvent(), numTokens, supersededPage.get());
                        if (newBlock->eventSink)
                        {
                            newBlock->eventSink->addCacheLevelUpdated(newBlock->key, coldLevel, kHotLevel, lc);
                        }
                        bp = BlockPage{_lockCommittedPage(committed, static_cast<BlockOrdinal>(ord), lc)};
                        continue;
                    }
                }
                else if (_getStaleRange(mHistoryLength, mManager->lifeCycles()[lc]).contains(BlockOrdinal{ord}))
                {
                    // A stale block's page is held only to be committed, and the tree has a copy: ours is dropped.
                    // Locking that copy would read it back, a transfer the stale clear below then throws away.
                    bp = std::monostate{};
                    continue;
                }
            }
            if (existingPage == nullptr)
            {
                // Existing page gone — put our uncommitted page into the tree block.
                if (auto* lock = std::get_if<SharedPageLock>(&bp))
                {
                    auto up = dynamicPointerCast<UncommittedPage>(lock->page());
                    if (up)
                    {
                        bp = std::monostate{};
                        auto committed = up->convertToCommitted(newBlock, finishEvent(), numTokens);
                        if (newBlock->eventSink)
                        {
                            newBlock->eventSink->addStoredLifeCycle(*newBlock, lc);
                        }
                        bp = _lockCommittedPage(committed, static_cast<BlockOrdinal>(ord), lc);
                    }
                }
                else if (auto* holder = std::get_if<SharedPtr<PageHolder>>(&bp))
                {
                    if (*holder)
                    {
                        auto up = dynamicPointerCast<UncommittedPage>((*holder)->page);
                        if (up)
                        {
                            bp = std::monostate{};
                            auto committed = up->convertToCommitted(newBlock, finishEvent(), numTokens);
                            if (newBlock->eventSink)
                            {
                                newBlock->eventSink->addStoredLifeCycle(*newBlock, lc);
                            }
                            bp = committed->hold();
                        }
                    }
                }
            }
            else
            {
                // Downgrade lock to holder for our page; reuse the existing page.
                if (isLocked)
                {
                    auto holder = blockPageGetPage(bp)->hold();
                    bp = std::move(holder);
                }
                reuseTasks.push_back(
                    {existingPage->sharedFromThis(), kDefaultBeamIndex, static_cast<BlockOrdinal>(ord), lc});
            }
        }
        if (!reuseTasks.empty())
        {
            auto locks = batchedLockPages(*this, reuseTasks);
            for (size_t ri = 0; ri < reuseTasks.size(); ++ri)
            {
                LifeCycleId lc = reuseTasks[ri].lifeCycle;
                sb.pages[kDefaultBeamIndex][lc] = std::move(locks[ri]);
            }
        }
        // Don't clear SSM storage on rebase — the existing block may have a valid snapshot.
        sb.treeBlock = newBlock;
        ++mNumCommittedBlocks;
        didCommit = true;
    }
    else
    {
        // Can't commit and can't reuse existing block. Just stop committing.
        mCommitState = CommitState::VIRTUAL_STOP;
    }

    if (didCommit && sb.pages.size() > BeamIndex{1})
    {
        // A committed reusable block is canonicalized to beam 0. Other beams
        // are divergent generation alternatives and must be released.
        _truncateBlockBeams(sb, BeamIndex{1});
    }
    TLLM_CHECK_DEBUG(!didCommit || _getTreeBlock(static_cast<BlockOrdinal>(ord)) == newBlock);

    if (didCommit && commitSsm)
    {
        for (auto lcId : mManager->lifeCycles().ssmLifeCycleIds())
            _snapshotSsmToTreeBlock(
                newBlock, lcId, start + static_cast<int>(tokenBlock.size()), moveSsm, ssmFromPending);
    }

    if (sb.isCommitted())
    {
        auto const& lifeCycles = mManager->lifeCycles();
        for (LifeCycleId lcIdx{0}; lcIdx < numLc; ++lcIdx)
        {
            if (mManager->lifeCycles().isSsm(lcIdx))
            {
                continue;
            }
            LifeCycle const& lc = lifeCycles.getLifeCycle(lcIdx);
            if (!std::holds_alternative<AttnLifeCycle>(lc))
            {
                continue;
            }
            auto const staleRange = _getStaleRange(mHistoryLength, lc);
            if (staleRange.contains(BlockOrdinal{ord}))
            {
                for (auto& beamBlock : sb.pages)
                {
                    beamBlock[lcIdx] = std::monostate{};
                }
            }
        }
    }

    // Mirrors Python's tail of _commit_block:
    //   if is_last or self._commit_state == self.CommitState.VIRTUAL_STOP:
    //       self._commit_state = self.CommitState.USER_STOP
    //       self._on_stop_committing()
    if (isLast || mCommitState == CommitState::VIRTUAL_STOP)
    {
        mCommitState = CommitState::USER_STOP;
        _onStopCommitting();
    }
}

// ---------------------------------------------------------------------------
// commit
// ---------------------------------------------------------------------------

void KvCache::commit(TokenSpan tokens, bool isEnd, bool ssmFromPending)
{
    KVCM2_API_GUARD();
    TLLM_CHECK(isActive());
    auto const apiLock = mManager->lockExclusive();
    if (!ssmFromPending)
    {
        _commit(tokens, isEnd, /*ssmFromPending=*/false);
        return;
    }
    if (isEnd)
        throw LogicError("ssm_from_pending cannot be combined with is_end");
    if (!mPendingSsmSnapshot.has_value())
        throw LogicError("commit(ssm_from_pending=True) without a pending SSM snapshot page");
    // The pending page is released on every outcome that does not move it into the tree.
    try
    {
        _commit(tokens, isEnd, /*ssmFromPending=*/true);
    }
    catch (...)
    {
        _dropPendingSsmSnapshot();
        throw;
    }
    _dropPendingSsmSnapshot();
}

void KvCache::_commit(TokenSpan tokens, bool isEnd, bool ssmFromPending)
{
    if (tokens.size() == 0)
    {
        if (isEnd)
            stopCommitting();
        return;
    }
    if (mCommitState == CommitState::USER_STOP)
        throw LogicError("Cannot commit tokens after stop_committing()");

    TLLM_CHECK_DEBUG_WITH_INFO(
        !mTextOnly || std::none_of(tokens.begin(), tokens.end(), [](TokenIdExt const& t) { return t.isDigest(); }),
        "Cannot commit digest tokens to a text-only KV cache");

    bool const commitMinSnapshot = mManager->commitMinSnapshot();
    int const numCommitted = static_cast<int>(mCommittedTokens.size()) + static_cast<int>(tokens.size());
    if (commitMinSnapshot)
    {
        if (mHistoryLength != static_cast<int>(mCommittedTokens.size()) && mHistoryLength != numCommitted)
        {
            throw AssertionError("commit_min_snapshot requires commit() to start or end at history_length");
        }
    }

    // Update history before mutating the committed-token state so an invalid growth leaves commit() retryable.
    // Committed tokens are history under VIRTUAL_STOP as well: only the tree publication is suppressed, and the
    // num_committed_tokens <= history_length invariant that suspend() / close() check still has to hold.
    if (mHistoryLength < numCommitted || (mHistoryLength == numCommitted && !mGroupHistoryLengths.empty()))
    {
        if (!resize(std::nullopt, numCommitted, /*completeOptionalRecovery=*/true))
            throw OutOfPagesError("Not enough pages to advance history");
    }

    // Append tokens to committed list.
    mCommittedTokens.insert(mCommittedTokens.end(), tokens.begin(), tokens.end());
    if (mCommitState == CommitState::VIRTUAL_STOP)
    {
        if (isEnd)
            mCommitState = CommitState::USER_STOP;
        return;
    }

    int const numCommittedBlocksBefore = mNumCommittedBlocks;
    int const newNumFullBlocks = numCommitted / mTokensPerBlock;
    bool const hasPartialSnapshot = commitMinSnapshot && (numCommitted % mTokensPerBlock != 0) && numCommitted > 0;
    bool const hasNewFullBlocks = newNumFullBlocks > numCommittedBlocksBefore;
    if (hasNewFullBlocks || hasPartialSnapshot)
    {
        // Block whose end is the last committed token — where the SSM snapshot lives.
        int const ssmSnapshotOrdinal = (numCommitted - 1) / mTokensPerBlock;
        // Wrapped in recordEventScope() so SharedPageLock::unlock() shares one finish
        // event (mirrors Python's `with self._record_event()`).
        auto scope = recordEventScope();
        for (int ordinal = numCommittedBlocksBefore; ordinal < newNumFullBlocks; ++ordinal)
        {
            bool const commitSsm
                = commitMinSnapshot && mManager->lifeCycles().hasSSM() && ordinal == ssmSnapshotOrdinal;
            _commitBlock(ordinal, /*isLast=*/false, commitSsm, /*moveSsm=*/isEnd, ssmFromPending);
            // _commitBlock transitions to USER_STOP on VIRTUAL_STOP internally.
            if (mCommitState != CommitState::ALLOWED)
                break;
        }
        if (hasPartialSnapshot && mCommitState == CommitState::ALLOWED)
        {
            BlockOrdinal const partialOrdinal{newNumFullBlocks};
            if (isEnd && mManager->enablePartialCommit())
            {
                _commitBlock(newNumFullBlocks, /*isLast=*/true, /*commitSsm=*/mManager->lifeCycles().hasSSM(),
                    /*moveSsm=*/mManager->lifeCycles().hasSSM());
            }
            else if (!isEnd)
            {
                _snapshotPartialBlockToTree(
                    partialOrdinal, /*commitSsm=*/mManager->lifeCycles().hasSSM(), ssmFromPending);
            }
        }
    }

    if (isEnd && mCommitState != CommitState::USER_STOP)
        stopCommitting();
}

void KvCache::markReuseStateStale()
{
    mReuseStateInvalidated = true;
    if (mCommitState != CommitState::ALLOWED)
        return;
    mCommitState = CommitState::VIRTUAL_STOP;
    // Same bookkeeping as the commit path's own VIRTUAL_STOP transition (_commitBlock): with commit_min_snapshot off,
    // the out-of-window SWA pages of uncommitted blocks were held only for the commit that would publish them. No
    // commit follows, so release them now. Unlike stopCommitting() this takes no partial-block snapshot.
    _onStopCommitting();
}

void KvCache::stopCommitting()
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager->lockExclusive();
    TLLM_CHECK_DEBUG(mStatus != Status::CLOSED);
    if (mCommitState == CommitState::USER_STOP)
        return;
    TLLM_CHECK_DEBUG(_checkSanity());

    // Mirrors Python's stop_committing() which calls _commit_block(ordinal, True).
    if (mCommitState == CommitState::VIRTUAL_STOP)
    {
        mCommitState = CommitState::USER_STOP;
        _dropPendingSsmSnapshot();
        return;
    }

    TLLM_CHECK_DEBUG(mCommitState == CommitState::ALLOWED);

    int tokensLeft = static_cast<int>(mCommittedTokens.size()) - mNumCommittedBlocks * mTokensPerBlock;
    if (tokensLeft > 0 && mManager->enablePartialCommit())
    {
        TLLM_CHECK_DEBUG(BlockOrdinal{mNumCommittedBlocks} < mBlocks.size());
        auto scope = recordEventScope();
        // isLast=true: _commitBlock handles USER_STOP + _onStopCommitting() internally.
        _commitBlock(mNumCommittedBlocks, /*isLast=*/true);
    }
    else
    {
        mCommitState = CommitState::USER_STOP;
        _onStopCommitting();
    }
    TLLM_CHECK_DEBUG(mCommitState == CommitState::USER_STOP);
}

// ---------------------------------------------------------------------------
// Pending SSM snapshot page: a GPU SSM page that the next forward step fills with
// the recurrent state at a commit point inside the step.
// ---------------------------------------------------------------------------

std::optional<int> KvCache::acquireSsmSnapshotSlot()
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager->lockExclusive();
    if (!isActive())
        throw LogicError("acquire_ssm_snapshot_slot() requires an active KV cache");
    if (mPendingSsmSnapshot.has_value())
        throw LogicError("An SSM snapshot page is already pending");
    if (mBeamWidth != BeamIndex{1})
        throw LogicError("Not implemented yet for beam search");
    // The pending page stands in for the snapshot of one SSM life cycle. With several shared SSM
    // life cycles, the others would snapshot the live state at the end of the step, a different point.
    std::optional<LifeCycleId> ssmLcId;
    for (auto lcId : mManager->lifeCycles().ssmLifeCycleIds())
    {
        if (isPrivateLifeCycle(mManager->lifeCycles()[lcId]))
            continue;
        if (ssmLcId.has_value())
            throw LogicError("acquire_ssm_snapshot_slot() requires exactly one shared SSM life cycle");
        ssmLcId = lcId;
    }
    if (!ssmLcId.has_value())
        throw LogicError("acquire_ssm_snapshot_slot() requires a shared SSM life cycle");
    if (mCommitState != CommitState::ALLOWED)
        return std::nullopt;

    auto& storageMgr = mManager->storage();
    Slot slot;
    try
    {
        auto [migrationRecorder, dropRecorder] = _migrationRecorders();
        auto slots = storageMgr.newSlotsForPoolGroup(
            kHotLevel, storageMgr.getPoolGroupIndex(kHotLevel, *ssmLcId), 1, migrationRecorder, dropRecorder);
        slot = std::move(slots.at(0));
    }
    catch (OutOfPagesError const&)
    {
        return std::nullopt;
    }
    slot.readyEvent.waitInStream(reinterpret_cast<CudaStream>(cudaStream()));
    auto page = makeShared<UncommittedPage>(*this, kBadBlockOrdinal, *ssmLcId, kHotLevel, kDefaultBeamIndex);
    page->setSlot(slot);
    mPendingSsmSnapshot.emplace(page->lock(*this, kDefaultBeamIndex, kBadBlockOrdinal, *ssmLcId, /*skipWait=*/true));
    TLLM_CHECK_DEBUG(_checkSanity());
    return slotIdToPageIndexValue(page->slotId());
}

std::optional<int> KvCache::pendingSsmSnapshotSlot() const
{
    // Per-object state only, so no API lock.
    if (!mPendingSsmSnapshot.has_value())
        return std::nullopt;
    return slotIdToPageIndexValue(mPendingSsmSnapshot->page()->slotId());
}

void KvCache::releaseSsmSnapshotSlot()
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager->lockExclusive();
    _dropPendingSsmSnapshot();
}

void KvCache::_dropPendingSsmSnapshot()
{
    if (!mPendingSsmSnapshot.has_value())
        return;
    if (mFinishEvent.has_value())
    {
        mPendingSsmSnapshot.reset();
        return;
    }
    auto scope = recordEventScope();
    mPendingSsmSnapshot.reset();
}

// ---------------------------------------------------------------------------
// PlannedDropHandle — mirrors Python's PlannedDropHandle.
// ---------------------------------------------------------------------------

PlannedDropHandle::PlannedDropHandle(KvCacheManager& manager, std::vector<CommittedPage*> const& pages)
    : mManager(manager.shared_from_this())
{
    // Exclusive: mutates pages reachable from the radix tree and copies non-atomic refcounts.
    auto const apiLock = mManager->lockExclusive();

    // Deduplicate by identity (mirrors Python's {id(page): page} dict).
    std::vector<CommittedPage*> unique;
    std::unordered_set<CommittedPage*> seen;
    unique.reserve(pages.size());
    for (auto* page : pages)
    {
        if (seen.insert(page).second)
            unique.push_back(page);
    }

    std::vector<WeakPtr<CommittedPage>> refs;
    refs.reserve(unique.size());
    for (auto* page : unique)
    {
        auto ref = dynamicPointerCast<CommittedPage>(page->sharedFromThis());
        TLLM_CHECK_WITH_INFO(ref, "Planned drop target is not a CommittedPage");
        refs.emplace_back(std::move(ref));
        page->plannedDropCount += 1;
    }
    mPageRefs = std::move(refs);
}

void PlannedDropHandle::drop()
{
    // Exclusive: touches non-atomic refcounts and the shared eviction list. Reachable from any
    // thread -- the binding releases the GIL, and the destructor fires wherever CPython collects.
    auto const apiLock = mManager->lockExclusive();

    TLLM_CHECK_WITH_INFO(mPageRefs.has_value(), "Planned drop handle has already been dropped");

    std::vector<SharedPtr<CommittedPage>> pages;
    for (auto const& ref : *mPageRefs)
    {
        auto page = ref.lock();
        if (page)
        {
            TLLM_CHECK_WITH_INFO(page->plannedDropCount > 0, "Committed page has no planned drop");
            pages.push_back(std::move(page));
        }
    }

    mPageRefs.reset();
    for (auto const& page : pages)
    {
        page->plannedDropCount -= 1;
        if (page->plannedDropCount == 0 && page->status() == PageStatus::DROPPABLE && page->scheduledForEviction())
        {
            page->manager->excludeFromEviction(*page);
        }
    }
}

PlannedDropHandle::~PlannedDropHandle()
{
    if (mPageRefs.has_value())
    {
        // Mirror Python's __del__: apply the plan if not already dropped.
        KVCM2_POISON_ON_EXCEPT(
            [this]()
            {
                // drop() takes the exclusive API lock. The explicit drop() binding releases the
                // GIL, but this path runs from tp_dealloc/GC with the GIL held, so release it
                // here too.
                OptionalGilRelease const gilRelease;
                // drop() may free a page's last owner, and releasing its slot queries CUDA events.
                CudaContextScope const context(mManager->cudaContext());
                drop();
            });
    }
}

std::optional<BlockKey> KvCache::committedPrefixKey(int numTokens) const
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockShared();
    if (mStatus == Status::CLOSED || numTokens <= 0 || numTokens % mTokensPerBlock != 0
        || numTokens > numCommittedTokens())
    {
        return std::nullopt;
    }
    auto const& block = mBlocks[BlockOrdinal{numTokens / mTokensPerBlock - 1}].treeBlock;
    return block && block->tokens.size() == static_cast<size_t>(mTokensPerBlock) ? std::optional<BlockKey>{block->key}
                                                                                 : std::nullopt;
}

std::unique_ptr<PlannedDropHandle> KvCache::planCommittedBlockDrop()
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    if (mCommitState != CommitState::USER_STOP)
        throw LogicError("plan_committed_block_drop() requires stop_committing()");

    // A cache surviving clearReusableBlocks() belongs to the discarded tree and must not
    // match or drop pages published into the new tree.
    if (mReuseStateInvalidated)
        return nullptr;

    // A cache with no committed tokens has no preceding turn to drop.
    if (numCommittedTokens() == 0)
        return nullptr;

    auto const match = mManager->radixTree().match(
        mReuseScope, toSpan(mCommittedTokens), textOnly(), mManager->enablePartialMatch());
    if (match.numTokens != numCommittedTokens() || match.blocks.empty())
        return nullptr;

    BlockOrdinal const end = match.blocks.size();
    std::vector<CommittedPage*> pagesToDrop;
    for (auto const item : mManager->lifeCycles())
    {
        LifeCycleId const lcIdx = item.id;
        LifeCycle const& lc = item.lc;
        if (isPrivateLifeCycle(lc))
            continue;
        BlockOrdinal windowStart;
        if (auto const* attn = std::get_if<AttnLifeCycle>(&lc))
        {
            // Full-attention blocks may still be needed by later turns.
            if (!attn->windowSize.has_value())
                continue;
            auto const staleRange = _getStaleRange(numCommittedTokens(), lc);
            windowStart = std::min(staleRange.end, end);
        }
        else
        {
            // SSM: only the last committed block carries the reusable snapshot.
            windowStart = BlockOrdinal{end.value() - 1};
        }
        for (BlockOrdinal ordinal = windowStart; ordinal < end; ++ordinal)
        {
            CommittedPage* page = match.blocks[ordinal]->getPage(lcIdx);
            if (page == nullptr)
            {
                if (requiresPrefixCoverage(lc))
                    return nullptr;
                continue;
            }
            pagesToDrop.push_back(page);
        }
    }
    return std::make_unique<PlannedDropHandle>(*mManager, pagesToDrop);
}

// ---------------------------------------------------------------------------
// _onStopCommitting: release stale held uncommitted pages for SWA layers.
// Mirrors Python's _on_stop_committing().
// ---------------------------------------------------------------------------

void KvCache::_onStopCommitting()
{

    auto const& lcs = mManager->lifeCycles();

    for (auto [lcIdx, lc] : lcs)
    {
        if (mManager->lifeCycles().isSsm(lcIdx))
            continue; // SSM pages live in _ssm_blocks, not in _blocks

        auto staleRange = _getStaleRange(mHistoryLength, lc);
        BlockOrdinal start = std::max(staleRange.beg, BlockOrdinal{mNumCommittedBlocks});
        BlockOrdinal end = staleRange.end;

        TLLM_CHECK_DEBUG(end <= mBlocks.size());
        for (BlockOrdinal ord = start; ord < end; ++ord)
        {
            auto& sb = mBlocks[ord];
            TLLM_CHECK_DEBUG(!sb.isCommitted());
            for (auto& beamPages : sb.pages)
            {
                auto& bp = beamPages[lcIdx];
                if (blockPageIsNull(bp))
                {
                    // Nothing to release: scratch block, commit_min_snapshot early
                    // release, or a stale block created unallocated by resize().
                    continue;
                }
                TLLM_CHECK_DEBUG(std::holds_alternative<SharedPtr<PageHolder>>(bp));
                bp = std::monostate{};
            }
        }
    }
    _dropPendingSsmSnapshot();
    TLLM_CHECK_DEBUG(_checkSanity());
}

// ---------------------------------------------------------------------------
// _finalizeCachedTokensByLevel: turn the per-block cache levels collected while
// holding the matched pages into logical token counts.
//
// Cache levels are ordered hottest first, so the coldest level backing a block
// is simply the largest one. Working at level granularity (rather than at the
// coarser GPU/host/disk tier) keeps a hot and a cold GPU level distinct.
// ---------------------------------------------------------------------------

void KvCache::_finalizeCachedTokensByLevel(
    int numTokens, TypedVec<BlockOrdinal, CacheLevel> const& attentionLevels, std::optional<CacheLevel> ssmLevel)
{
    mCachedTokensByLevel = CountsByLevel(mManager->storage().numCacheLevels(), 0);
    mLastCachedTokenLevel.reset();
    if (numTokens == 0)
    {
        return;
    }

    for (BlockOrdinal ordinal{0}; ordinal < attentionLevels.size(); ++ordinal)
    {
        int const blockStart = ordinal.value() * mTokensPerBlock;
        int const blockEnd = std::min(numTokens, blockStart + mTokensPerBlock);
        if (blockStart >= blockEnd)
        {
            break;
        }
        CacheLevel sourceLevel = attentionLevels.at(ordinal);
        if (ssmLevel.has_value() && *ssmLevel > sourceLevel)
        {
            sourceLevel = *ssmLevel;
        }
        mLastCachedTokenLevel = sourceLevel;
        mCachedTokensByLevel.at(sourceLevel) += blockEnd - blockStart;
    }

    TLLM_CHECK_DEBUG(countsByLevelTotal(mCachedTokensByLevel) == numTokens);
    TLLM_CHECK_DEBUG(mLastCachedTokenLevel.has_value());

    // Stage the attribution alongside the reuse counters derived from the same walk, so it is
    // committed (or discarded) with them instead of being pushed back in through a public setter.
    if (_shouldRecordManagerStats() && mPendingStats.recordCachedTokensByLevel(mCachedTokensByLevel))
    {
        mManager->markStatsDirty(id);
    }
}

void KvCache::dropCachedTokenAttribution()
{
    mPendingStats.clearCachedTokensByLevel();
    _refreshStatsDirtyState();
}

void KvCache::dropPartialBlockCachedTokenAttribution()
{
    int64_t const partialTokens = countsByLevelTotal(mCachedTokensByLevel) % mTokensPerBlock;
    if (partialTokens == 0)
    {
        return;
    }
    // A partial cached prefix always has a final block, so it always has a level to discount.
    TLLM_CHECK_DEBUG(mLastCachedTokenLevel.has_value());
    if (!mLastCachedTokenLevel.has_value())
    {
        return;
    }
    // Admission can retry the same cache after resume/resize fails. Cap against the initial match
    // so repeated calls exclude the tail once, preserving full blocks on the same source level.
    int64_t const fullTokens = mCachedTokensByLevel.at(*mLastCachedTokenLevel) - partialTokens;
    mPendingStats.limitCachedTokensByLevel(*mLastCachedTokenLevel, fullTokens);
    _refreshStatsDirtyState();
}

// ---------------------------------------------------------------------------
// _setupForReuse: find existing blocks in radix tree matching input tokens.
// ---------------------------------------------------------------------------

void KvCache::_setupForReuse(BlockRadixTree::ReuseMatch const& match, bool claimRetention)
{
    BlockRadixTree::ReuseMatch effectiveMatch = match;
    auto& lifeCycles = mManager->lifeCycles();
    auto const& allLc = lifeCycles.getAll();
    LifeCycleId numLc = lifeCycles.size();
    auto& storageMgr = mManager->storage();

    BlockOrdinal fullReusedEnd{effectiveMatch.numTokens / mTokensPerBlock};
    bool hasPartialMatch = effectiveMatch.numTokens % mTokensPerBlock != 0;
    if (hasPartialMatch)
    {
        auto const& tailBlk = *effectiveMatch.blocks.at(fullReusedEnd);
        for (LifeCycleId lcId{0}; lcId < numLc; ++lcId)
        {
            if (lifeCycles.isSsm(lcId)
                || (!requiresPrefixCoverage(allLc[lcId])
                    && reusePolicy(allLc[lcId]) != ReusePolicy::SINK_REQUIRED_ONLY))
            {
                continue;
            }
            auto const* page = tailBlk.storage.at(lcId);
            if (page != nullptr && page->cacheLevel != kHotLevel
                && !storageMgr.transition(page->cacheLevel, kHotLevel).allowRestore)
            {
                effectiveMatch.blocks.resize(fullReusedEnd);
                effectiveMatch.numTokens = fullReusedEnd.value() * mTokensPerBlock;
                hasPartialMatch = false;
                // Revalidate required non-stale attention pages and required SSM checkpoint at the shortened endpoint;
                // fall back to full recomputation if truncation exposed a missing required page.
                bool valid = true;
                for (LifeCycleId checkLc{0}; checkLc < numLc && valid; ++checkLc)
                {
                    if (lifeCycles.isSsm(checkLc))
                    {
                        if (reusePolicy(allLc[checkLc]) == ReusePolicy::REQUIRED && fullReusedEnd > BlockOrdinal{0}
                            && effectiveMatch.blocks.at(fullReusedEnd - 1)->pageCoverage(checkLc) != mTokensPerBlock)
                        {
                            valid = false;
                        }
                        continue;
                    }
                    if (!requiresPrefixCoverage(allLc[checkLc])
                        && reusePolicy(allLc[checkLc]) != ReusePolicy::SINK_REQUIRED_ONLY)
                    {
                        continue;
                    }
                    auto const sr = getStaleRange(allLc[checkLc], effectiveMatch.numTokens, mTokensPerBlock);
                    for (BlockOrdinal ord{0}; ord < sr.beg && valid; ++ord)
                    {
                        valid = effectiveMatch.blocks.at(ord)->pageCoverage(checkLc) >= mTokensPerBlock;
                    }
                    if (reusePolicy(allLc[checkLc]) != ReusePolicy::SINK_REQUIRED_ONLY)
                    {
                        for (BlockOrdinal ord = sr.end; ord < fullReusedEnd && valid; ++ord)
                        {
                            valid = effectiveMatch.blocks.at(ord)->pageCoverage(checkLc) >= mTokensPerBlock;
                        }
                    }
                }
                if (!valid)
                {
                    effectiveMatch.blocks.clear();
                    effectiveMatch.numTokens = 0;
                    fullReusedEnd = BlockOrdinal{0};
                }
                break;
            }
        }
    }

    auto const& matched = effectiveMatch.blocks;
    int const numTokens = effectiveMatch.numTokens;
    mNumLookupTokens = effectiveMatch.numLookupTokens;

    bool const recordManagerStats = _shouldRecordManagerStats();
    bool const recordRequestStats = _shouldRecordRequestStats();
    bool const shouldRecordStats = recordManagerStats || recordRequestStats;

    // --- Build blocks with stale range handling ---

    BlockOrdinal const numMatchedBlocks = matched.size();
    _resizePageIndexBuffers(numMatchedBlocks);
    BlockOrdinal const expectedBlocks{
        mExpectedPromptLength.has_value() ? static_cast<int>(divUp(*mExpectedPromptLength, mTokensPerBlock)) : 0};
    mBlocks.reserve(std::max(numMatchedBlocks, expectedBlocks));

    for (BlockOrdinal i{0}; i < numMatchedBlocks; ++i)
    {
        SeqBlock sb;
        sb.treeBlock = matched[i]->sharedFromThis();
        sb.pages.resize(BeamIndex{1});
        sb.pages[kDefaultBeamIndex].resize(numLc);
        mBlocks.push_back(std::move(sb));
    }

    BeamIndex beamIdx = kDefaultBeamIndex;
    CacheLevel const numCacheLevels = storageMgr.numCacheLevels();

    // Source-level attribution for the reused tokens, merged across attention life cycles at block
    // granularity. It is observed in this same walk rather than in a separate pre-pass: hold() only
    // takes a PageHolder and unschedules eviction, it never migrates data, so a page still reports
    // the level it was matched on. Levels are ordered hottest first, so merging takes the max.
    TypedVec<BlockOrdinal, CacheLevel> attentionLevels(numMatchedBlocks, CacheLevel{0});

    for (LifeCycleId lcId{0}; lcId < numLc; ++lcId)
    {
        // SSM is handled separately below.
        if (mManager->lifeCycles().isSsm(lcId))
            continue;

        if (!requiresPrefixCoverage(allLc[lcId]) && reusePolicy(allLc[lcId]) != ReusePolicy::SINK_REQUIRED_ONLY)
        {
            continue;
        }
        auto staleRange = getStaleRange(allLc[lcId], numTokens, mTokensPerBlock);
        BlockOrdinal staleStart = staleRange.beg;
        BlockOrdinal staleEnd = staleRange.end;
        bool const isAttention = std::holds_alternative<AttnLifeCycle>(allLc[lcId]);
        int fullReusedBlocks = 0;
        int partialReusedBlocks = 0;
        // Indexed by CacheLevel, so entry i is the i-th configured tier rather than a fixed
        // GPU/host/disk bucket; a deployment with two GPU levels gets two distinct entries.
        ReusedBlocksByLevel reusedByLevel;
        if (shouldRecordStats && isAttention)
        {
            reusedByLevel.full = CountsByLevel(numCacheLevels, 0);
            reusedByLevel.partial = CountsByLevel(numCacheLevels, 0);
        }
        TypedVec<BlockOrdinal, std::optional<CacheLevel>> lifeCycleLevels;
        if (isAttention)
        {
            lifeCycleLevels.resize(numMatchedBlocks);
        }

        // Process a non-stale ordinal: hold the page.
        // For partial blocks (last block, not full), defer the copy to first resume().
        auto processOrdinal = [&](BlockOrdinal ordinal)
        {
            auto& blk = *matched.at(ordinal);
            auto* page = blk.storage.at(lcId);
            TLLM_CHECK_WITH_INFO(page, "Expected page in non-stale block");
            CacheLevel const level = page->cacheLevel;
            auto& bpSlot = mBlocks[ordinal].pages[beamIdx][lcId];
            bool const partialCopy = hasPartialMatch && ordinal == fullReusedEnd;
            bool const borrowPartial = partialCopy && page->hasRetentionConsumers();
            bpSlot = page->hold();
            if (claimRetention && !borrowPartial)
            {
                auto const retention = getRetention(ordinal);
                page->claimRetention(retention.retentionPriority, retention.durationMs);
            }
            if (partialCopy)
            {
                mPartialCopyRetentionHolds.push_back(page->borrowRetentionForCopy());
            }
            if (!isAttention)
            {
                return;
            }
            lifeCycleLevels.at(ordinal) = level;
            if (shouldRecordStats)
            {
                if (ordinal < fullReusedEnd)
                {
                    ++fullReusedBlocks;
                    ++reusedByLevel.full.at(level);
                }
                else if (hasPartialMatch && ordinal == fullReusedEnd && _hasReuseSource(bpSlot))
                {
                    partialReusedBlocks = 1;
                    ++reusedByLevel.partial.at(level);
                }
            }
        };

        for (BlockOrdinal ord{0}; ord < staleStart; ++ord)
            processOrdinal(ord);
        // A SINK_REQUIRED_ONLY window is not claimed here; it is an OPTIONAL candidate selected at resume.
        if (reusePolicy(allLc[lcId]) != ReusePolicy::SINK_REQUIRED_ONLY)
        {
            for (BlockOrdinal ord = staleEnd; ord < numMatchedBlocks; ++ord)
                processOrdinal(ord);
        }

        // For SWA, only sink and live-window pages at the matched endpoint are materialized. Stale
        // spans inherit the next live page's level, because that later anchor is what enables those
        // logical tokens to be skipped.
        if (isAttention)
        {
            std::optional<CacheLevel> nextAnchorLevel;
            for (int i = numMatchedBlocks.value() - 1; i >= 0; --i)
            {
                BlockOrdinal const ordinal{i};
                auto level = lifeCycleLevels.at(ordinal);
                if (level.has_value())
                {
                    nextAnchorLevel = level;
                }
                else
                {
                    level = nextAnchorLevel;
                }
                if (level.has_value() && *level > attentionLevels.at(ordinal))
                {
                    attentionLevels.at(ordinal) = *level;
                }
            }
        }

        if (shouldRecordStats && isAttention
            && mPendingStats.recordReuse(
                lcId, fullReusedBlocks, partialReusedBlocks, reusedByLevel, recordManagerStats, recordRequestStats))
        {
            mManager->markStatsDirty(id);
        }
    }

    // SSM reuse: hold the snapshot from the last matched block. Copy is deferred to first resume().
    // Reuse onboards only this final recurrent checkpoint, and it summarizes the entire matched
    // prefix, so its source tier applies to every logical reused token; older checkpoints are
    // traversal history, not inputs.
    std::optional<CacheLevel> ssmLevel;
    for (auto lcId : lifeCycles.ssmLifeCycleIds())
    {
        if (!requiresPrefixCoverage(lifeCycles[lcId]) || matched.empty())
            continue;
        auto& snapshotBlock = *matched.back();
        auto* snapshotPage = snapshotBlock.storage[lcId];
        TLLM_CHECK_WITH_INFO(snapshotPage, "Last matched block must have SSM snapshot after truncation");
        ssmLevel = snapshotPage->cacheLevel;
        mSsmBlocks[kDefaultBeamIndex][lcId] = snapshotPage->hold();
        if (claimRetention)
        {
            auto const retention = getRetention(snapshotBlock.ordinal());
            snapshotPage->claimRetention(retention.retentionPriority, retention.durationMs);
        }
    }

    _finalizeCachedTokensByLevel(numTokens, attentionLevels, ssmLevel);
    // Record one SSM snapshot lookup for this reuse-match onboarding (a miss when
    // nothing matched). Mirrors Python's record_ssm_snapshot_lookup call.
    for (auto lcId : lifeCycles.ssmLifeCycleIds())
    {
        if (!_shouldRecordManagerStats() || !requiresPrefixCoverage(lifeCycles[lcId]))
            continue;
        if (mPendingStats.recordSsmSnapshotLookup(lcId, match.numLookupTokens, numTokens, mTokensPerBlock))
        {
            mManager->markStatsDirty(id);
        }
    }

    // Append matched tokens (reconstructed from the matched blocks).
    mCommittedTokens = _getMatchedTokens(effectiveMatch);
    mNumCommittedBlocks = numTokens / mTokensPerBlock;
    _publishHistoryLength(numTokens);
    mCapacity = numTokens;
}

// ---------------------------------------------------------------------------
// _getMatchedTokens — reconstruct the committed token sequence from a match.
// Mirrors Python's _get_matched_tokens().
// ---------------------------------------------------------------------------

std::vector<TokenIdExt> KvCache::_getMatchedTokens(BlockRadixTree::ReuseMatch const& match) const
{
    std::vector<TokenIdExt> ret;
    // Room for the rest of the prompt, which commit() appends.
    ret.reserve(static_cast<size_t>(std::max(match.numTokens, mExpectedPromptLength.value_or(0))));
    int remaining = match.numTokens;
    for (auto const* block : match.blocks)
    {
        TLLM_CHECK_DEBUG(remaining > 0);
        int const numBlockTokens = std::min(remaining, static_cast<int>(block->tokens.size()));
        ret.insert(ret.end(), block->tokens.begin(), block->tokens.begin() + numBlockTokens);
        remaining -= numBlockTokens;
    }
    TLLM_CHECK_DEBUG(remaining == 0);
    return ret;
}

// ---------------------------------------------------------------------------
// _getTreeBlock — get and validate the tree block at a committed ordinal.
// Mirrors Python's _get_tree_block().
// ---------------------------------------------------------------------------

SharedPtr<Block> const& KvCache::_getTreeBlock(BlockOrdinal ordinal) const
{
    TLLM_CHECK_DEBUG(mBlocks[ordinal].isCommitted());
    auto const& ret = mBlocks[ordinal].treeBlock;
    TLLM_CHECK_DEBUG(ret);
    if (TLLM_UNLIKELY(gDebug))
    {

        auto const& beamBlock = mBlocks[ordinal].pages[kDefaultBeamIndex];
        for (LifeCycleId lcId{0}; lcId < beamBlock.size(); ++lcId)
        {
            if (mManager->lifeCycles().isSsm(lcId))
            {
                TLLM_CHECK_WITH_INFO(blockPageIsNull(beamBlock[lcId]), "SSM pages live in mSsmBlocks");
            }
            else if (!blockPageIsNull(beamBlock[lcId]))
            {
                auto page = blockPageGetPage(beamBlock[lcId]);
                // committed->block may differ from `ret`: a page can be moved to a longer
                // sibling block, or replaced there by one with larger token coverage.
                auto const* attention = std::get_if<AttnLifeCycle>(&mManager->lifeCycles()[lcId]);
                if (attention && allowsCheckpoint(*attention))
                {
                    TLLM_CHECK(dynamicPointerCast<UncommittedPage>(page) || dynamicPointerCast<CommittedPage>(page));
                }
                else if (!requiresPrefixCoverage(mManager->lifeCycles()[lcId]))
                {
                    TLLM_CHECK(dynamicPointerCast<UncommittedPage>(page));
                }
                else
                {
                    TLLM_CHECK(dynamicPointerCast<CommittedPage>(page));
                }
            }
        }
    }
    return ret;
}

// ---------------------------------------------------------------------------
// _checkSanity — comprehensive invariant check.
// Mirrors Python's _check_sanity().
// ---------------------------------------------------------------------------

bool KvCache::_checkSanity() const
{
    if (mStatus == Status::CLOSED)
        return numBlocks() == BlockOrdinal{0};

    TLLM_CHECK_DEBUG(numCommittedTokens() <= mHistoryLength && mHistoryLength <= mCapacity);
    TLLM_CHECK_DEBUG(numBlocks() == BlockOrdinal{divUp(mCapacity, mTokensPerBlock)});

    auto const& lcs = mManager->lifeCycles();
    LifeCycleId numLc = mManager->storage().numLifeCycles();

    // Precompute stale and scratch ranges for each lifecycle.
    TypedVec<LifeCycleId, HalfOpenRange<BlockOrdinal>> staleRanges(numLc);
    TypedVec<LifeCycleId, HalfOpenRange<BlockOrdinal>> scratchRangesVec(numLc);
    for (LifeCycleId lc{0}; lc < numLc; ++lc)
    {
        auto const& lifecycle = lcs.getLifeCycle(lc);
        staleRanges[lc] = _getStaleRange(mHistoryLength, lifecycle);
        scratchRangesVec[lc] = _getScratchRange(lifecycle);
    }

    for (BlockOrdinal ordinal{0}; ordinal < numBlocks(); ++ordinal)
    {
        auto const& block = mBlocks[ordinal];
        bool isCommitted = mNeverResumed || ordinal < BlockOrdinal{mNumCommittedBlocks};
        TLLM_CHECK_DEBUG(isCommitted == block.isCommitted());

        for (auto const& beamBlock : block.pages)
        {
            TLLM_CHECK_DEBUG(beamBlock.size() == numLc);
            for (LifeCycleId lc{0}; lc < numLc; ++lc)
            {
                auto const& bp = beamBlock[lc];
                if (mManager->lifeCycles().isSsm(lc))
                {
                    // SSM pages live in mSsmBlocks, not in mBlocks.
                    // When mNeverResumed and SSM snapshot is held, the block is committed
                    // but SSM page entry remains null (SSM is in mSsmBlocks).
                    TLLM_CHECK_DEBUG(blockPageIsNull(bp));
                    continue;
                }

                auto const& staleRange = staleRanges[lc];
                auto const& scratchRange = scratchRangesVec[lc];
                // SINK_REQUIRED_ONLY claims its sinks with the prefix match, as REQUIRED does.
                auto const* attn = std::get_if<AttnLifeCycle>(&lcs[lc]);
                bool const requiredSink = attn && attn->reusePolicy == ReusePolicy::SINK_REQUIRED_ONLY
                    && ordinal < BlockOrdinal{attn->numSinkBlocks};
                bool const isPrivate = !requiresPrefixCoverage(lcs[lc]) && !requiredSink;
                if (mNeverResumed && _recoversGroup(lc)
                    && ordinal >= BlockOrdinal{divUp(mGroupHistoryLengths[lc], mTokensPerBlock)})
                {
                    TLLM_CHECK_DEBUG(blockPageIsNull(bp));
                    continue;
                }
                if (_needsFreshPrefixPages(lc) && mNeverResumed && !requiredSink)
                {
                    TLLM_CHECK_DEBUG(blockPageIsNull(bp));
                    continue;
                }

                if (staleRange.beg <= ordinal && ordinal < staleRange.end)
                {
                    if (isPrivateLifeCycle(lcs[lc]) || isCommitted || mCommitState != CommitState::ALLOWED)
                    {
                        TLLM_CHECK_DEBUG(blockPageIsNull(bp));
                    }
                    else if (_getScratchRange(lcs.getLifeCycle(lc), 0).contains(ordinal))
                    {
                        // It is uncertain whether this block should hold a page: it may have
                        // been scratch-allocated by an earlier chunk, but the prior history
                        // length and capacity are not retained.
                    }
                    else
                    {
                        // For the decoder-side disagg case, for the first step, we will skip the
                        // out-of-window blocks.
                        TLLM_CHECK_DEBUG(std::holds_alternative<SharedPtr<PageHolder>>(bp)
                            || (blockPageIsNull(bp) && (mCommittedTokens.empty() || mManager->commitMinSnapshot())));
                    }
                }
                else if (blockPageIsNull(bp))
                {
                    TLLM_CHECK_DEBUG(scratchRange.contains(ordinal));
                }
                else if (mStatus == Status::UNMATERIALIZED)
                {
                    TLLM_CHECK_DEBUG(std::holds_alternative<UnmaterializedPage>(bp));
                }
                else
                {
                    // A prior speculative reservation can retain a normal page
                    // inside the current chunk's scratch range.
                    // The page must be present, and locked exactly when the cache is
                    // active; a suspended cache holds it instead.
                    TLLM_CHECK_DEBUG(!std::holds_alternative<std::monostate>(bp)
                        && ((mStatus == Status::ACTIVE) == std::holds_alternative<SharedPageLock>(bp)));
                }

                if (!blockPageIsNull(bp) && mStatus != Status::UNMATERIALIZED)
                {
                    auto page = blockPageGetPage(bp);
                    auto const* attention = std::get_if<AttnLifeCycle>(&lcs[lc]);
                    auto committed = dynamicPointerCast<CommittedPage>(page);
                    if (attention && allowsCheckpoint(*attention) && committed)
                    {
                        TLLM_CHECK_DEBUG(isCommitted && committed->numTokensInBlock > 0
                            && committed->numTokensInBlock <= mTokensPerBlock);
                    }
                    else
                    {
                        TLLM_CHECK_DEBUG((isCommitted && !isPrivate) == (committed != nullptr));
                    }
                }
            }
        }
    }

    // Each SSM lifecycle owns a separate writable state per beam.
    for (auto lcId : lcs.ssmLifeCycleIds())
    {
        for (BeamIndex bi{0}; bi < mBeamWidth; ++bi)
        {
            auto const& bp = mSsmBlocks[bi][lcId];
            if (mStatus == Status::UNMATERIALIZED)
            {
                TLLM_CHECK_DEBUG(mNeverResumed ? blockPageIsNull(bp) : std::holds_alternative<UnmaterializedPage>(bp));
                continue;
            }
            if (!blockPageIsNull(bp))
            {
                if (mNeverResumed)
                {
                    // Deferred copy: SSM holds CommittedPage from matched snapshot.
                    TLLM_CHECK_DEBUG(std::holds_alternative<SharedPtr<PageHolder>>(bp));
                    auto page = blockPageGetPage(bp);
                    TLLM_CHECK_DEBUG(dynamicPointerCast<CommittedPage>(page) != nullptr);
                }
                else
                {
                    // Working state is locked while active and held while suspended.
                    TLLM_CHECK_DEBUG((mStatus == Status::ACTIVE && std::holds_alternative<SharedPageLock>(bp))
                        || (mStatus == Status::SUSPENDED && std::holds_alternative<SharedPtr<PageHolder>>(bp)));
                    auto page = blockPageGetPage(bp);
                    TLLM_CHECK_DEBUG(dynamicPointerCast<UncommittedPage>(page) != nullptr);
                }
            }
        }
    }

    // Pending SSM snapshot page: a locked uncommitted GPU page of the SSM life cycle,
    // distinct from the live SSM pages.
    if (mPendingSsmSnapshot.has_value())
    {
        TLLM_CHECK_DEBUG(mStatus == Status::ACTIVE && mCommitState == CommitState::ALLOWED);
        TLLM_CHECK_DEBUG(mPendingSsmSnapshot->isValid());
        auto const& pendingPage = mPendingSsmSnapshot->page();
        TLLM_CHECK_DEBUG(dynamicPointerCast<UncommittedPage>(pendingPage) != nullptr);
        auto const pendingLc = pendingPage->lifeCycle;
        TLLM_CHECK_DEBUG(lcs.isSsm(pendingLc) && !isPrivateLifeCycle(lcs[pendingLc]));
        TLLM_CHECK_DEBUG(pendingPage->cacheLevel == kHotLevel);
        for (BeamIndex bi{0}; bi < mBeamWidth; ++bi)
        {
            TLLM_CHECK_DEBUG(blockPageGetPage(mSsmBlocks[bi][pendingLc]).get() != pendingPage.get());
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Page index tables
// ---------------------------------------------------------------------------

void KvCache::_checkPageIndexBufferCapacity(BlockOrdinal newNumBlocks) const
{
    for (auto const& beamIndices : mBasePageIndices)
    {
        for (auto const& buf : beamIndices)
        {
            if (auto const* ext = std::get_if<Span<int>>(&buf))
            {
                if (ext->len < newNumBlocks.value())
                {
                    throw std::invalid_argument("User-provided base page indices is too short");
                }
            }
        }
    }
}

void KvCache::_resizePageIndexBuffers(BlockOrdinal newNumBlocks)
{
    // External buffers keep their full allocation; the number of published entries still changes.
    _onPageStorageChanged();
    for (BeamIndex bi{0}; bi < mBeamWidth; ++bi)
    {
        for (LifeCycleId lcId{0}; lcId < mBasePageIndices[bi].size(); ++lcId)
        {
            auto& buf = mBasePageIndices[bi][lcId];
            if (auto* vec = std::get_if<std::vector<int>>(&buf))
            {
                // When shrinking, assert tail entries are already BAD (mirrors Python line ~432).
                auto const newSize = toSizeT(newNumBlocks);
                TLLM_CHECK_DEBUG(newSize >= vec->size()
                    || std::all_of(vec->begin() + static_cast<ptrdiff_t>(newSize), vec->end(),
                        [](int idx) { return idx == kBadPageIndex.value(); }));
                // Growing fills new entries with kBadPageIndex; shrinking truncates.
                vec->resize(newSize, kBadPageIndex.value());
            }
            else
            {
                // Span<int>: caller-provided buffer must be large enough,
                // and tail beyond active blocks must already be BAD
                // (lock destructors set indices via updateBasePageIndex).
                auto& ext = std::get<Span<int>>(buf);
                int const newLen = newNumBlocks.value();
                if (ext.len < newLen)
                {
                    throw std::invalid_argument("User-provided base page indices is too short");
                }
                for (int i = newLen; i < ext.len; ++i)
                    TLLM_CHECK_DEBUG(ext[i] == kBadPageIndex.value());
            }
        }
    }
}

int KvCache::updateBasePageIndex(BeamIndex bi, BlockOrdinal ord, LifeCycleId lc, int value)
{
    if (ord == kBadBlockOrdinal)
        return kBadPageIndex.value(); // SSM pages use BAD_BLOCK_ORDINAL
    // Every page-index write in the package arrives here, from SharedPageLock acquiring or
    // releasing. For a seated member the buffer below is the Batch's pinned staging row, so
    // writing while a publish still reads it uploads a torn table -- one that can pair one
    // request's residency with another's lease. Checked here rather than at each public
    // entry point because this is the one place they all funnel through, so a page-touching
    // API added later is covered without being enumerated.
    //
    // Gated on the package's cached gDebug rather than TLLM_CHECK_DEBUG_WITH_INFO, whose
    // gate is an out-of-line call into another TU. This runs once per page per life cycle.
    if (TLLM_UNLIKELY(gDebug))
    {
        TLLM_CHECK_WITH_INFO(mBatch == nullptr || !mBatch->_publishInFlight(),
            "A publish is still reading the staged page indices of Batch row %d; call Batch::waitPublished() before "
            "an operation that locks or unlocks a seated member's pages",
            mBatchRow.value_or(kNoBatchRow).value());
    }
    auto& buf = mBasePageIndices[bi][lc];
    int const previous = std::visit(
        [&](auto& b) -> int
        {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, std::vector<int>>)
            {
                TLLM_CHECK_DEBUG(b.size() > toSizeT(ord));
                int old = b[toSizeT(ord)];
                b[toSizeT(ord)] = value;
                return old;
            }
            else
            {
                TLLM_CHECK_DEBUG(ord < b.len);
                int old = b[ord.value()];
                b[ord.value()] = value;
                return old;
            }
        },
        buf);
    if (previous != value)
    {
        _onPageStorageChanged();
    }
    return previous;
}

Span<int const> KvCache::getBasePageIndices(LayerGroupId lgId, BeamIndex beamIdx) const
{
    auto const& buf = mBasePageIndices.at(beamIdx).at(lgId);
    auto result = std::visit(
        [](auto const& b) -> Span<int const> {
            return {b.data(), static_cast<int32_t>(b.size())};
        },
        buf);
    // Cross-validate cached indices against freshly computed reference (mirrors Python lines ~350-354).
    if (TLLM_UNLIKELY(gDebug) && isActive())
    {
        auto ref = getAggregatedPageIndices(lgId, beamIdx);
        auto len = static_cast<size_t>(std::min(result.len, static_cast<int32_t>(ref.size())));
        TLLM_CHECK(std::equal(result.data(), result.data() + len, ref.begin()));
    }
    return result;
}

std::vector<int> KvCache::getAggregatedPageIndices(LayerGroupId lgId, BeamIndex beamIdx, bool validOnly) const
{
    // Shared: reads each Page's slot id, which a concurrent migration reassigns. Returns by value.
    auto const apiLock = mManager->lockShared();
    std::vector<int> result;
    result.reserve(mBlocks.stdSize());
    // A page at a read-in-place GPU level has no hot slot, so it is a bad index here like an absent
    // page; getLevelPageIndices() reports it. Without any read-in-place level nothing is filtered.
    auto const& storage = mManager->storage();
    bool const hasInPlace = storage.hasReadInPlaceLevels();
    for (auto const& sb : mBlocks)
    {
        // Borrow under the shared lock. Copying SharedPtr would race on its non-atomic reference count
        // with concurrent readers; this cache keeps the page alive while we read its slot id.
        Page const* pg = nullptr;
        if (beamIdx < sb.pages.size())
        {
            pg = blockPageGetPage(sb.pages[beamIdx][lgId]).get();
        }
        if (!pg || (hasInPlace && storage.isReadInPlaceLevel(pg->cacheLevel)))
        {
            if (!validOnly)
                result.push_back(kBadPageIndex.value());
        }
        else
        {
            result.push_back(slotIdToPageIndexValue(pg->slotId()));
        }
    }
    return result;
}

std::vector<int> KvCache::getLevelPageIndices(CacheLevel level, LayerGroupId lgId, BeamIndex beamIdx) const
{
    // Shared: reads each Page's level and slot id, which a concurrent migration reassigns.
    auto const apiLock = mManager->lockShared();
    auto const& storage = mManager->storage();
    if (level < CacheLevel{0} || level >= storage.numCacheLevels())
    {
        throw std::out_of_range("getLevelPageIndices: cache level out of range");
    }
    if (lgId < LayerGroupId{0} || lgId >= storage.numLifeCycles())
    {
        throw std::out_of_range("getLevelPageIndices: layer group out of range");
    }
    if (beamIdx < BeamIndex{0} || beamIdx >= mBeamWidth)
    {
        throw std::out_of_range("getLevelPageIndices: beam index out of range");
    }
    std::vector<int> result(mBlocks.stdSize(), kBadPageIndex.value());
    if (level != kHotLevel && !storage.isReadInPlaceLevel(level))
    {
        return result;
    }
    size_t index = 0;
    for (auto const& sb : mBlocks)
    {
        // Shared prefix blocks store only beam 0; resolve non-zero beams against beam 0 (matching pageInfo()).
        BeamIndex const row = beamIdx < sb.pages.size() ? beamIdx : kDefaultBeamIndex;
        if (row < sb.pages.size())
        {
            // Only a locked page stays where it is; a held one may still be moved.
            auto const* lock = std::get_if<SharedPageLock>(&sb.pages[row][lgId]);
            if (lock != nullptr && lock->isValid() && lock->page()->cacheLevel == level)
            {
                result[index] = slotIdToPageIndexValue(lock->page()->slotId());
            }
        }
        ++index;
    }
    return result;
}

std::vector<BlockTransferResult> KvCache::transferBlocks(std::vector<KvCache*> const& caches,
    std::vector<std::vector<BlockOrdinal>> const& blocks, CacheLevel dstLevel,
    std::vector<LayerGroupId> const& layerGroups, bool allowDestinationEviction)
{
    KVCM2_API_GUARD();
    if (caches.size() != blocks.size())
    {
        throw std::invalid_argument("transferBlocks: one list of blocks per request");
    }
    if (caches.empty())
    {
        return {};
    }
    if (caches.front() == nullptr)
    {
        throw std::invalid_argument("transferBlocks: null KvCache");
    }
    KvCacheManager* const manager = caches.front()->mManager.get();
    std::unordered_set<KvCache const*> seenCaches;
    seenCaches.reserve(caches.size());
    for (size_t index = 0; index < caches.size(); ++index)
    {
        KvCache const* const cache = caches[index];
        if (cache == nullptr || cache->mManager.get() != manager)
        {
            throw std::invalid_argument("transferBlocks: the requests must belong to one manager");
        }
        if (!seenCaches.insert(cache).second)
        {
            throw std::invalid_argument("transferBlocks: a request is named twice");
        }
        for (size_t i = 1; i < blocks[index].size(); ++i)
        {
            if (blocks[index][i] <= blocks[index][i - 1])
            {
                throw std::invalid_argument("transferBlocks: the blocks of a request must be strictly ascending");
            }
        }
    }

    auto const apiLock = manager->lockExclusive();
    TLLM_CHECK_WITH_INFO(manager->isMemoryReady(), "Cache memory is not ready for a transfer");
    auto& storage = manager->storage();
    if (dstLevel < kHotLevel || dstLevel >= storage.numCacheLevels())
    {
        throw std::out_of_range("transferBlocks: no cache level " + std::to_string(dstLevel.value()));
    }
    std::vector<LayerGroupId> selected;
    if (layerGroups.empty())
    {
        selected = storage.transferableLayerGroups(dstLevel);
    }
    else
    {
        selected.reserve(layerGroups.size());
        for (LayerGroupId const layerGroup : layerGroups)
        {
            if (layerGroup < LayerGroupId{0} || layerGroup >= storage.numLifeCycles())
            {
                throw std::out_of_range("transferBlocks: no layer group " + std::to_string(layerGroup.value()));
            }
            if (std::find(selected.begin(), selected.end(), layerGroup) == selected.end())
            {
                selected.push_back(layerGroup);
            }
        }
    }

    // Flat storage for candidate block pages to avoid per-block heap allocations.
    struct Entry
    {
        size_t request;
        BlockOrdinal ordinal;
        size_t begin;
        size_t end;
    };

    std::vector<BlockTransferResult> results(caches.size());
    std::vector<Entry> entries;
    std::vector<BatchedLockTarget> pendingTargets;
    std::vector<uint8_t> pendingLocked;
    std::vector<SharedPtr<Page>> residentAtDst;

    // 1. Validate cache state and collect eligible candidate blocks (skip missing, disallowed, or already-resident).
    for (size_t request = 0; request < caches.size(); ++request)
    {
        KvCache& cache = *caches[request];
        if (cache.mBatch != nullptr)
        {
            throw LogicError("A KvCache in a Batch cannot move its pages; remove it from the Batch first");
        }
        if (cache.mStatus == Status::CLOSED || cache.mStatus == Status::UNMATERIALIZED)
        {
            throw LogicError("transferBlocks requires an ACTIVE or SUSPENDED KvCache");
        }
        for (BlockOrdinal const ordinal : blocks[request])
        {
            if (ordinal < BlockOrdinal{0} || ordinal >= cache.mBlocks.size())
            {
                continue;
            }
            size_t const begin = pendingTargets.size();
            bool anyPage = false;
            bool allowed = true;
            auto const& block = cache.mBlocks[ordinal];
            for (BeamIndex beam{0}; beam < block.pages.size(); ++beam)
            {
                for (LayerGroupId const layerGroup : selected)
                {
                    auto const& blockPage = block.pages[beam][layerGroup];
                    SharedPtr<Page> const& page = blockPageGetPage(blockPage);
                    if (!page)
                    {
                        continue;
                    }
                    anyPage = true;
                    if (page->cacheLevel == dstLevel)
                    {
                        if (page->scheduledForEviction())
                        {
                            residentAtDst.push_back(page);
                        }
                        continue;
                    }
                    bool const locked = std::holds_alternative<SharedPageLock>(blockPage);
                    allowed = allowed && storage.canTransfer(*page, dstLevel, locked);
                    pendingTargets.push_back({page, beam, ordinal, layerGroup});
                    pendingLocked.push_back(locked ? 1 : 0);
                }
            }
            if (anyPage && allowed && pendingTargets.size() > begin)
            {
                entries.push_back({request, ordinal, begin, pendingTargets.size()});
            }
            else
            {
                pendingTargets.resize(begin);
                pendingLocked.resize(begin);
            }
        }
    }
    if (entries.empty())
    {
        return results;
    }

    // 2. Every caller request releases its lock on its candidate blocks (as suspend() does) so shared-page
    //    contention from outside this call can be detected accurately in step 3.
    std::vector<std::vector<BatchedLockTarget>> released(caches.size());
    auto const relock = [&]()
    {
        for (size_t request = 0; request < caches.size(); ++request)
        {
            if (released[request].empty())
            {
                continue;
            }
            KvCache& cache = *caches[request];
            auto locks = batchedLockPages(cache, released[request]);
            for (size_t i = 0; i < released[request].size(); ++i)
            {
                auto const& target = released[request][i];
                cache.mBlocks[target.ordinal].pages[target.beamIndex][target.lifeCycle] = std::move(locks[i]);
            }
            cache._onPageStorageChanged();
        }
    };

    std::vector<StorageManager::TransferItem> items;
    std::vector<size_t> itemEntry;
    try
    {
        for (size_t e = 0; e < entries.size();)
        {
            size_t const request = entries[e].request;
            KvCache& cache = *caches[request];
            std::optional<decltype(cache.recordEventScope())> scope;
            for (; e < entries.size() && entries[e].request == request; ++e)
            {
                for (size_t i = entries[e].begin; i < entries[e].end; ++i)
                {
                    if (pendingLocked[i] == 0)
                    {
                        continue;
                    }
                    if (!scope.has_value())
                    {
                        scope.emplace(cache.recordEventScope());
                    }
                    auto const& target = pendingTargets[i];
                    cache.mBlocks[target.ordinal].pages[target.beamIndex][target.lifeCycle] = target.page->hold();
                    released[request].push_back(target);
                }
            }
        }
        // 3. Any page still locked belongs to a request outside this call (or one that did not name the block).
        items.reserve(entries.size());
        itemEntry.reserve(entries.size());
        for (size_t e = 0; e < entries.size(); ++e)
        {
            auto const& entry = entries[e];
            bool externalLock = false;
            for (size_t i = entry.begin; i < entry.end; ++i)
            {
                if (pendingTargets[i].page->status() == PageStatus::LOCKED)
                {
                    externalLock = true;
                    break;
                }
            }
            if (externalLock)
            {
                results[entry.request].retry = true;
                continue;
            }
            StorageManager::TransferItem item;
            item.pages.reserve(entry.end - entry.begin);
            for (size_t i = entry.begin; i < entry.end; ++i)
            {
                item.pages.push_back(pendingTargets[i].page);
            }
            items.push_back(std::move(item));
            itemEntry.push_back(e);
        }
        // 4. Move pages in one batched storage call while protecting already-resident pages at dstLevel.
        {
            EvictionLock residentLock(storage);
            for (auto const& page : residentAtDst)
            {
                residentLock.lock(page);
            }
            auto [migrationRecorder, dropRecorder] = caches.front()->_migrationRecorders();
            storage.transferPages(dstLevel, items, allowDestinationEviction, migrationRecorder, dropRecorder);
            residentLock.unlock();
        }
    }
    catch (...)
    {
        relock();
        throw;
    }
    // 5. Restore all caller locks (now locked at dstLevel for moved blocks) and report per-request outcomes.
    relock();
    for (size_t i = 0; i < items.size(); ++i)
    {
        auto const& entry = entries[itemEntry[i]];
        if (items[i].moved)
        {
            results[entry.request].moved.push_back(entry.ordinal);
        }
        else
        {
            results[entry.request].retry = true;
        }
    }
    return results;
}

int KvCache::setBlockEvictionTarget(std::vector<BlockOrdinal> const& blocks, std::optional<CacheLevel> level,
    std::vector<LayerGroupId> const& layerGroups)
{
    KVCM2_API_GUARD();
    auto const apiLock = mManager->lockExclusive();
    auto& storage = mManager->storage();
    if (level.has_value())
    {
        storage.validateEvictionTarget(*level, "setBlockEvictionTarget");
    }
    for (LayerGroupId const layerGroup : layerGroups)
    {
        if (layerGroup < LayerGroupId{0} || layerGroup >= storage.numLifeCycles())
        {
            throw std::out_of_range("setBlockEvictionTarget: no layer group " + std::to_string(layerGroup.value()));
        }
    }
    if (mStatus == Status::CLOSED || mStatus == Status::UNMATERIALIZED)
    {
        throw LogicError("setBlockEvictionTarget requires an ACTIVE or SUSPENDED KvCache");
    }
    int changed = 0;
    uint64_t const visit = storage.nextVisitStamp();
    for (BlockOrdinal const ordinal : blocks)
    {
        if (ordinal < BlockOrdinal{0} || ordinal >= mBlocks.size())
        {
            continue;
        }
        for (auto const& beamPages : mBlocks[ordinal].pages)
        {
            for (LayerGroupId layerGroup{0}; layerGroup < beamPages.size(); ++layerGroup)
            {
                if (!layerGroups.empty()
                    && std::find(layerGroups.begin(), layerGroups.end(), layerGroup) == layerGroups.end())
                {
                    continue;
                }
                SharedPtr<Page> const& page = blockPageGetPage(beamPages[layerGroup]);
                if (!page || page->visitStamp == visit)
                {
                    continue;
                }
                page->visitStamp = visit;
                changed += storage.setEvictionTarget(*page, level) ? 1 : 0;
            }
        }
    }
    return changed;
}

std::vector<PageInfo> KvCache::pageInfo(LayerGroupId layerGroup, BeamIndex beamIndex) const
{
    KVCM2_REJECT_IF_POISONED();
    // Exclusive: a page's status is read through its holder and lock, whose reference counts are not atomic.
    auto const apiLock = mManager->lockExclusive();
    auto const& storage = mManager->storage();
    if (beamIndex < BeamIndex{0} || beamIndex >= mBeamWidth)
    {
        throw std::out_of_range("Beam index is outside the request's beam width");
    }
    if (layerGroup < LayerGroupId{0} || layerGroup >= storage.numLifeCycles())
    {
        throw std::out_of_range("Layer group is outside the configured life cycles");
    }
    std::vector<PageInfo> result;
    result.reserve(mBlocks.stdSize());
    for (auto const& block : mBlocks)
    {
        // Shared prompt blocks keep only beam 0; writable tails have a row per beam.
        auto const pageBeamIndex = block.pages.size() == BeamIndex{1} ? kDefaultBeamIndex : beamIndex;
        auto const& blockPage = block.pages[pageBeamIndex].at(layerGroup);
        auto const* lock = std::get_if<SharedPageLock>(&blockPage);
        result.push_back(storage.pageInfo(blockPageGetPage(blockPage).get(), lock != nullptr && lock->isValid()));
    }
    return result;
}

// ---------------------------------------------------------------------------
// resize(incoming_blocks): resize() for a request that receives its blocks from a peer, with the pages that arrive in
// the format of the read-in-place level reserved at that level. resize() itself is not touched: with nothing named it
// is called; with something named the growth below follows its append branch (stale ranges, statistics, page-index
// buffers, one page per block and layer group), with the level of each new page taken from `incomingBlocks`.
void KvCache::_invalidateBasePageIndices(BlockOrdinal numBlocks)
{
    for (auto& beamIndices : mBasePageIndices)
    {
        for (auto& buf : beamIndices)
        {
            std::visit(
                [numBlocks](auto& b)
                {
                    auto const n = std::min(static_cast<size_t>(b.size()), toSizeT(numBlocks));
                    std::fill(b.data(), b.data() + n, kBadPageIndex.value());
                },
                buf);
        }
    }
    _onPageStorageChanged();
}

void KvCache::_publishHistoryLength(int historyLength) noexcept
{
    if (historyLength / mTokensPerBlock != mHistoryLength / mTokensPerBlock)
    {
        _onPageStorageChanged();
    }
    mHistoryLength = historyLength;
}

void KvCache::setBasePageIndexBuf(BeamIndex beamIdx, LayerGroupId lgId, int32_t* buf, int len)
{
    if (mBatch != nullptr)
    {
        throw LogicError(
            "setBasePageIndexBuf: this KvCache is a Batch member, so its page index buffer is the Batch's row; "
            "remove it from the Batch first");
    }

    auto& slot = mBasePageIndices[beamIdx][lgId];
    BlockOrdinal const numBlocks = mBlocks.size();

    if (!buf || len == 0)
    {
        // Revert to internal vector: copy current data out of the old buffer.
        auto const& old = slot;
        if (auto const* ext = std::get_if<Span<int>>(&old))
        {
            auto const n = std::min(toSizeT(numBlocks), static_cast<size_t>(ext->len));
            std::vector<int> vec(ext->ptr, ext->ptr + n);
            slot = std::move(vec);
            _onPageStorageChanged();
        }
        // If already a vector, nothing to do.
        return;
    }

    if (len < numBlocks.value())
    {
        throw std::invalid_argument("setBasePageIndexBuf: buffer length must be >= num_blocks");
    }

    // Copy current indices into the external buffer (mirrors Python: buf[:length] = old_indices[:length]).
    int const* oldData = nullptr;
    int oldLen = 0;
    if (auto* vec = std::get_if<std::vector<int>>(&slot))
    {
        oldData = vec->data();
        oldLen = static_cast<int>(vec->size());
    }
    else
    {
        auto& span = std::get<Span<int>>(slot);
        oldData = span.data();
        oldLen = span.len;
    }
    auto const copyLen = std::min(static_cast<size_t>(oldLen), toSizeT(numBlocks));
    std::copy(oldData, oldData + copyLen, buf);
    std::fill(buf + copyLen, buf + len, kBadPageIndex.value());
    slot = Span<int>{buf, len};
    _onPageStorageChanged();
}

int KvCache::getSsmBlockBaseIndex(LayerGroupId lgId, BeamIndex beamIdx) const
{
    // Lock-free: an ACTIVE cache holds its SSM page locked, so eviction cannot reassign the slot.
    TLLM_CHECK_WITH_INFO(isActive(), "getSsmBlockBaseIndex() requires an ACTIVE KvCache");
    auto const& bp = mSsmBlocks.at(beamIdx).at(lgId);
    if (blockPageIsNull(bp))
        return kBadPageIndex.value();
    TLLM_CHECK_WITH_INFO(
        std::holds_alternative<SharedPageLock>(bp), "SSM block must be locked before its index is read");
    auto const& pg = blockPageGetPage(bp);
    TLLM_CHECK_WITH_INFO(pg, "SSM block must have a valid page");
    return slotIdToPageIndexValue(pg->slotId()); // asserts valid slot
}

// ---------------------------------------------------------------------------
// SWA scratch slot methods
// ---------------------------------------------------------------------------

bool KvCache::hasScratchSlots() const
{
    return std::any_of(mScratchSlots.begin(), mScratchSlots.end(), [](auto const& v) { return !v.empty(); });
}

bool KvCache::isSwaScratchReuseEnabled() const noexcept
{
    return mEnableSwaScratchReuse;
}

bool KvCache::supportsIndexMode(PageIndexMode mode, LifeCycleId lcId) const
{
    switch (mode)
    {
    case PageIndexMode::PER_LAYER: return true;
    case PageIndexMode::SHARED: return mScratchSlots.at(lcId).empty();
    }
    return false;
}

HalfOpenRange<BlockOrdinal> KvCache::_getScratchRange(
    LifeCycle const& lc, std::optional<int> hlOverride, std::optional<int> capOverride) const
{
    if (!mEnableSwaScratchReuse)
        return {0, 0};
    int hist = hlOverride.value_or(mHistoryLength);
    int cap = capOverride.value_or(mCapacity);
    return computeScratchRange(lc, hist, cap, mTokensPerBlock, _swaScratchMaxRewindLen());
}

bool KvCache::_wouldUseSwaScratchBlocks() const
{
    int const maxRewindLen = _swaScratchMaxRewindLen();
    for (auto const& [lcId, lc] : mManager->lifeCycles())
    {
        if (computeScratchRange(lc, mHistoryLength, mCapacity, mTokensPerBlock, maxRewindLen))
            return true;
    }
    return false;
}

int KvCache::_swaScratchMaxRewindLen() const
{
    auto const& cfg = mManager->config().swaScratchReuse;
    TLLM_CHECK_DEBUG(cfg.has_value());
    return cfg->maxRewindLen;
}

void ScratchSlots::_mirrorBack()
{
    auto const index = mSlots.size() - 1;
    auto const value = slotIdToPageIndexValue(mSlots.back().slot().slotId());
    std::visit(
        [&](auto& buf)
        {
            using T = std::decay_t<decltype(buf)>;
            if constexpr (std::is_same_v<T, std::vector<int32_t>>)
            {
                if (buf.size() <= index)
                {
                    buf.resize(index + 1, kBadPageIndex.value());
                }
            }
            TLLM_CHECK_WITH_INFO(index < static_cast<size_t>(buf.size()),
                "Scratch slot count %zu exceeds the %zu the batch staged for this life cycle", index + 1,
                static_cast<size_t>(buf.size()));
            buf[index] = value;
        },
        mIndices);
}

void ScratchSlots::_mirrorSentinel(size_t from, std::optional<size_t> to)
{
    auto const mirror = std::visit(
        [](auto& buf) {
            return Span<int32_t>{buf.data(), static_cast<int32_t>(buf.size())};
        },
        mIndices);
    auto const end = to.value_or(static_cast<size_t>(mirror.len));
    TLLM_CHECK_DEBUG_WITH_INFO(from <= end && end <= static_cast<size_t>(mirror.len),
        "Scratch mirror range [%zu, %zu) outruns its %d entries", from, end, mirror.len);
    std::fill(mirror.ptr + from, mirror.ptr + end, kBadPageIndex.value());
}

ScratchSlotLock ScratchSlots::popBack()
{
    ScratchSlotLock lock = std::move(mSlots.back());
    mSlots.pop_back();
    _mirrorSentinel(mSlots.size(), mSlots.size() + 1);
    return lock;
}

void ScratchSlots::unlockAndClear()
{
    for (auto& lock : mSlots)
    {
        lock.unlock();
    }
    // The mirror already reads sentinel past the live count.
    auto const live = mSlots.size();
    mSlots.clear();
    _mirrorSentinel(0, live);
}

void ScratchSlots::setBuf(int32_t* buf, int len)
{
    auto const live = indices();
    if (buf == nullptr || len == 0)
    {
        std::vector<int32_t> owned(mSlots.size(), kBadPageIndex.value());
        std::copy(live.data(), live.data() + live.len, owned.begin());
        mIndices = std::move(owned);
        return;
    }
    TLLM_CHECK_WITH_INFO(static_cast<size_t>(len) >= mSlots.size(),
        "setScratchSlotBuf: buffer of %d is shorter than the %zu live scratch slots", len, mSlots.size());
    std::vector<int32_t> seed(live.data(), live.data() + live.len);
    std::fill(buf, buf + len, kBadPageIndex.value());
    std::ranges::copy(seed, buf);
    mIndices = Span<int32_t>{buf, len};
}

Span<int const> ScratchSlots::indices() const
{
    auto const result = std::visit(
        [this](auto const& buf) -> Span<int const> {
            return {buf.data(), static_cast<int32_t>(mSlots.size())};
        },
        mIndices);
    if (TLLM_UNLIKELY(gDebug))
    {
        for (size_t i = 0; i < mSlots.size(); ++i)
        {
            TLLM_CHECK(result[static_cast<int>(i)] == slotIdToPageIndexValue(mSlots[i].slot().slotId()));
        }
    }
    return result;
}

HalfOpenRange<BlockOrdinal> KvCache::getSwaScratchRange(LayerGroupId lgId) const
{
    // Lock-free: scratch slots are exclusively owned by this KvCache, and defrag-caused page
    // movement happens only when every KvCache is suspended, which means mScratchSlots is empty.
    TLLM_CHECK_WITH_INFO(isActive(), "getSwaScratchRange() requires an ACTIVE KvCache");
    return _getScratchRange(mManager->lifeCycles().getLifeCycle(lgId));
}

Span<int const> KvCache::getScratchSlots(LayerGroupId lgId) const
{
    return mScratchSlots[lgId].indices();
}

void KvCache::setScratchSlotBuf(LayerGroupId lgId, int32_t* buf, int len)
{
    TLLM_CHECK_WITH_INFO(mBatch == nullptr,
        "setScratchSlotBuf: this KvCache is a Batch member, so its scratch slots are the Batch's row; "
        "remove it from the Batch first");
    mScratchSlots[lgId].setBuf(buf, len);
}

void KvCache::setEnableSwaScratchReuse(bool enable)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    if (enable == mEnableSwaScratchReuse)
        return;
    if (enable)
    {
        if (!mManager->isSwaScratchReuseEnabled())
            throw std::invalid_argument(
                "Cannot enable SWA scratch reuse for a request when it is disabled in KV cache manager config");
        if (_wouldUseSwaScratchBlocks())
            throw std::invalid_argument(
                "Cannot enable SWA scratch reuse while the current request state would need scratch blocks");
        mEnableSwaScratchReuse = true;
        return;
    }
    if (_wouldUseSwaScratchBlocks())
        throw std::invalid_argument("Cannot disable SWA scratch reuse while scratch blocks are needed");
    TLLM_CHECK_DEBUG(!hasScratchSlots());
    mEnableSwaScratchReuse = false;
}

bool KvCache::textOnly() const noexcept
{
    return mTextOnly;
}

void KvCache::setTextOnly(bool textOnly)
{
    KVCM2_REJECT_IF_POISONED();
    auto const apiLock = mManager->lockExclusive();
    // A text-only deployment is a hard guarantee: a request may not opt out.
    if (!textOnly && mManager->textOnly())
    {
        throw std::invalid_argument(
            "Cannot set text_only=false for a request when the KV cache manager is configured text_only=true");
    }
    // Claiming text-only is a fast-path claim; verify the committed tokens are digest-free.
    if (textOnly)
    {
        bool const hasDigest = std::any_of(
            mCommittedTokens.begin(), mCommittedTokens.end(), [](TokenIdExt const& t) { return t.isDigest(); });
        if (hasDigest)
        {
            throw std::invalid_argument("Cannot set text_only=true: this sequence has already committed digest tokens");
        }
    }
    mTextOnly = textOnly;
}

KvCache::DeltaScratchSlots KvCache::_takeExcessScratchSlots(int capacity, int historyLength)
{
    LifeCycleId numLc = mManager->storage().numLifeCycles();
    DeltaScratchSlots result;
    result.excess.resize(numLc);
    result.deltaCnt.resize(numLc, 0);
    result.scratchRanges.resize(numLc);

    for (auto const& [lcIdx, lc] : mManager->lifeCycles())
    {
        auto scratchRange = _getScratchRange(lc, historyLength, capacity);
        result.scratchRanges[lcIdx] = scratchRange;
        int numScratchBlocks = scratchRange.length();
        auto const& fracMax = mManager->storage().slotUtilFracMax(lcIdx);
        int neededSlots = fracMax.ceilMul(numScratchBlocks);
        int existingSlots = static_cast<int>(mScratchSlots[lcIdx].size());
        int delta = neededSlots - existingSlots;
        result.deltaCnt[lcIdx] = delta;

        if (delta < 0)
        {
            for (int i = 0; i < -delta; ++i)
            {
                result.excess[lcIdx].push_back(mScratchSlots[lcIdx].popBack());
            }
        }
    }
    return result;
}

void KvCache::_recoverExcessScratchSlots(TypedVec<LifeCycleId, std::vector<ScratchSlotLock>>& excess)
{
    for (LifeCycleId lcId{0}; lcId < excess.size(); ++lcId)
    {
        for (auto& lock : excess[lcId])
        {
            mScratchSlots[lcId].emplaceBack(std::move(lock));
        }
        excess[lcId].clear();
    }
}

void KvCache::_freeReservedGpuSlots()
{
    for (auto& lcSlots : mScratchSlots)
    {
        lcSlots.unlockAndClear();
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
