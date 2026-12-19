/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/cache_transmission/cacheSplitConcat.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <sstream>

namespace tensorrt_llm::executor::kv_cache
{

namespace
{
inline bool isPowerOfTwo(int n)
{
    return n > 0 && (n & (n - 1)) == 0;
}
} // namespace

int getBlockNumAccountingForCP(int cpRank, int cpSize, int numTotalBlocks)
{
    TLLM_CHECK(cpRank >= 0 && cpRank < cpSize);
    if (cpSize == 1)
    {
        return numTotalBlocks;
    }
    // Blocks are distributed among CP ranks in a round-robin fashion. When the number of blocks is not
    // divisible by cpSize, the lowest-indexed CP ranks each receive one extra block.
    int numBlocksCurrRank = numTotalBlocks / cpSize;
    if (numTotalBlocks % cpSize > cpRank)
    {
        numBlocksCurrRank++;
    }
    return numBlocksCurrRank;
}

// inputBlockNums: [outputBlockNum, inputRanks.size]
// [PP, TP]
// Core implementation for computing target ranks info for data parallelism.
// Takes explicit layer vectors and head counts so it can be reused for both KV and RNN cache.
TargetRanksInfo TargetRanksInfoForDPImpl(kv_cache::CacheState const& peerCacheState,
    kv_cache::CacheState const& selfCacheState, int selfRank, std::vector<SizeType32> const& peerNumLayerPerPP,
    std::vector<SizeType32> const& selfNumLayerPerPP, SizeType32 peerNbHeadsPerLayer, SizeType32 selfNbHeadsPerLayer)
{
    auto const& peerParConfig = peerCacheState.getParallelConfig();
    auto const& selfParConfig = selfCacheState.getParallelConfig();

    validateParallelConfig(peerParConfig);
    validateParallelConfig(selfParConfig);
    TLLM_CHECK_WITH_INFO(selfRank >= 0, "Invalid selfRank: %d (must be non-negative)", selfRank);

    auto const peerPPNum = peerParConfig.mPipelineParallelism;
    auto const selfPPNum = selfParConfig.mPipelineParallelism;
    auto const peerTPNum = peerParConfig.mTensorParallelism;
    auto const selfTPNum = selfParConfig.mTensorParallelism;
    auto const peerCPNum = peerParConfig.mContextParallelism;
    auto const selfCPNum = selfParConfig.mContextParallelism;

    auto const selfCPRank = selfRank % selfCPNum;
    auto const selfTPRank = (selfRank % (selfTPNum * selfCPNum)) / selfCPNum;
    auto const selfPPRank = selfRank / (selfTPNum * selfCPNum);

    TLLM_CHECK(selfNumLayerPerPP.size() == static_cast<size_t>(selfPPNum));
    TLLM_CHECK_WITH_INFO(
        selfPPRank >= 0 && selfPPRank < selfPPNum, "Invalid selfPPRank %d for selfPPNum %d", selfPPRank, selfPPNum);

    int peerPPRankStart = 0;
    int mDomainPPSize = 1;
    int peerPPRankEnd = 0;

    if (selfNumLayerPerPP[selfPPRank] == 0)
    {
        return TargetRanksInfo{.mDomainPPSize = 0,
            .mDomainTPSize = 0,
            .mDomainCPSize = 0,
            .mIRanks = {}, // caller should handle this case. No transfer needed.
            .mDupHeadFactor = 1,
            .mPeerDupHeadFactor = 1,
            .mPeerLayerNumInDomainPP = {}};
    }

    TLLM_CHECK(peerNumLayerPerPP.size() == static_cast<size_t>(peerPPNum));
    int selfStartLayerId = 0;
    // global start layer id for selfPPrank, which is the sum of the layer num of the previous PP ranks.
    // compute the target PP ranks and layer num need to be fetched from each target PP rank, according to [global start
    // layer id, global end layer id)

    for (int ppRank = 0; ppRank < selfPPRank; ppRank++)
    {
        selfStartLayerId += selfNumLayerPerPP[ppRank];
    }
    int selfEndLayerId = selfStartLayerId + selfNumLayerPerPP[selfPPRank];

    int prePeerPPLayerId = 0;
    std::vector<int> targetPeerPPRanks;
    std::vector<int> targetPeerPPLayerNum;
    for (int ppRank = 0; ppRank < peerPPNum; ppRank++)
    {
        int peerPPStartLayerId = prePeerPPLayerId;
        int peerPPEndLayerId = peerPPStartLayerId + peerNumLayerPerPP[ppRank];

        prePeerPPLayerId += peerNumLayerPerPP[ppRank];

        if (selfStartLayerId < peerPPEndLayerId && selfEndLayerId > peerPPStartLayerId)
        {
            targetPeerPPRanks.push_back(ppRank);
            int layerNumInDomainPP
                = std::min(peerPPEndLayerId, selfEndLayerId) - std::max(peerPPStartLayerId, selfStartLayerId);
            targetPeerPPLayerNum.push_back(layerNumInDomainPP);
        }
    }
    mDomainPPSize = static_cast<int>(targetPeerPPRanks.size());
    TLLM_CHECK_WITH_INFO(mDomainPPSize > 0, "No overlapping peer PP ranks found");
    peerPPRankStart = targetPeerPPRanks.front();
    peerPPRankEnd = peerPPRankStart + mDomainPPSize;
    TLLM_CHECK(targetPeerPPLayerNum.size() == static_cast<size_t>(mDomainPPSize));

    int targetPeerPpLayerNumSum = std::accumulate(targetPeerPPLayerNum.begin(), targetPeerPPLayerNum.end(), 0);
    TLLM_CHECK(targetPeerPpLayerNumSum == selfNumLayerPerPP[selfPPRank]);

    TLLM_LOG_DEBUG(mpi::MpiComm::world().getRank(),
        "selfPPRank:%d,selfPPNum:%d,peerPPNum:%d,selfTPNum:%d,peerTPNum:%d,peerPPRankStart:%d,peerPPRankEnd:%d",
        selfPPRank, selfPPNum, peerPPNum, selfTPNum, peerTPNum, peerPPRankStart, peerPPRankEnd);
    int peerTPRankStart = 0;
    int mDomainTPSize = 1;
    int peerTPRankEnd = 0;

    int const peerDpRank = peerParConfig.mEnableAttentionDP ? peerParConfig.mDPrank : 0;
    int const selfTPSizePerDPGroup = selfParConfig.mEnableAttentionDP ? selfTPNum / selfParConfig.mDPsize : selfTPNum;
    int const peerTPSizePerDPGroup = peerParConfig.mEnableAttentionDP ? peerTPNum / peerParConfig.mDPsize : peerTPNum;

    int const selfTPrankInDPGroup = selfTPRank % selfTPSizePerDPGroup;
    for (auto val : {peerTPSizePerDPGroup, selfTPSizePerDPGroup})
    {
        TLLM_CHECK(isPowerOfTwo(val));
    }
    if (selfTPSizePerDPGroup <= peerTPSizePerDPGroup)
    {
        mDomainTPSize = peerTPSizePerDPGroup / selfTPSizePerDPGroup;
        peerTPRankStart = selfTPrankInDPGroup * mDomainTPSize + peerDpRank * peerTPSizePerDPGroup;
        peerTPRankEnd = peerTPRankStart + mDomainTPSize;
    }
    else
    {
        peerTPRankStart
            = selfTPrankInDPGroup / (selfTPSizePerDPGroup / peerTPSizePerDPGroup) + peerDpRank * peerTPSizePerDPGroup;
        peerTPRankEnd = peerTPRankStart + mDomainTPSize;
    }

    int mDomainCPSize = 1;
    int peerCPRankStart = 0;
    int peerCPRankEnd = 0;
    for (auto val : {peerCPNum, selfCPNum})
    {
        TLLM_CHECK(isPowerOfTwo(val));
    }
    if (selfCPNum <= peerCPNum)
    {
        mDomainCPSize = peerCPNum / selfCPNum;
        peerCPRankStart = selfCPRank * mDomainCPSize;
        peerCPRankEnd = (selfCPRank + 1) * mDomainCPSize;
    }
    else
    {
        peerCPRankStart = selfCPRank / (selfCPNum / peerCPNum);
        peerCPRankEnd = peerCPRankStart + mDomainCPSize;
    }

    std::vector<int> retRanks;
    for (int i = peerCPRankStart; i < peerCPRankEnd; i++)
    {
        for (int j = peerTPRankStart; j < peerTPRankEnd; j++)
        {
            for (int k = peerPPRankStart; k < peerPPRankEnd; k++)
            {
                // Rank formula: ppRank * (tpNum * cpNum) + tpRank * cpNum + cpRank.
                int irank = (k * peerTPNum * peerCPNum) + (j * peerCPNum) + i;
                retRanks.push_back(irank);
            }
        }
    }

    int mDupHeadFactor = 1;
    int mPeerDupHeadFactor = 1;

    int64_t const selfHeads = static_cast<int64_t>(selfNbHeadsPerLayer) * selfTPSizePerDPGroup;
    int64_t const peerHeads = static_cast<int64_t>(peerNbHeadsPerLayer) * peerTPSizePerDPGroup;
    auto const maxHeads = static_cast<int64_t>(std::numeric_limits<SizeType32>::max());
    if (selfHeads > peerHeads)
    {
        TLLM_CHECK_WITH_INFO(peerHeads > 0 && selfHeads <= maxHeads, "Invalid KV head counts: self %ld, peer %ld",
            static_cast<long>(selfHeads), static_cast<long>(peerHeads));
        mDupHeadFactor = static_cast<int>(selfHeads / peerHeads);
    }
    if (peerHeads > selfHeads)
    {
        TLLM_CHECK_WITH_INFO(selfHeads > 0 && peerHeads <= maxHeads, "Invalid KV head counts: self %ld, peer %ld",
            static_cast<long>(selfHeads), static_cast<long>(peerHeads));
        mPeerDupHeadFactor = static_cast<int>(peerHeads / selfHeads);
    }

    TLLM_LOG_DEBUG(mpi::MpiComm::world().getRank(),
        "mDomainPPSize:%d, mDomainTPSize:%d, mDupHeadFactor:%d, mPeerDupHeadFactor:%d, selfPPRank:%d, selfPPNum:%d, "
        "peerPPNum:%d, selfTPNum:%d, peerTPNum:%d, selfTPSizePerDPGroup:%d, peerTPSizePerDPGroup:%d, "
        "selfNbHeadsPerLayer:%d, peerNbHeadsPerLayer:%d, selfTPrankInDPGroup:%d, peerDpRank:%d, selfRank:%d",
        mDomainPPSize, mDomainTPSize, mDupHeadFactor, mPeerDupHeadFactor, selfPPRank, selfPPNum, peerPPNum, selfTPNum,
        peerTPNum, selfTPSizePerDPGroup, peerTPSizePerDPGroup, selfNbHeadsPerLayer, peerNbHeadsPerLayer,
        selfTPrankInDPGroup, peerDpRank, selfRank);

    auto vector_to_string = [](std::vector<int> const& vec)
    {
        std::stringstream ss;
        for (auto val : vec)
        {
            ss << val << ",";
        }
        return ss.str();
    };
    TLLM_LOG_DEBUG(mpi::MpiComm::world().getRank(), "retRanks:%s , targetPeerPPLayerNum:%s",
        vector_to_string(retRanks).c_str(), vector_to_string(targetPeerPPLayerNum).c_str());
    return {mDomainPPSize, mDomainTPSize, mDomainCPSize, std::move(retRanks), mDupHeadFactor, mPeerDupHeadFactor,
        std::move(targetPeerPPLayerNum)};
}

TargetRanksInfo targetIRanks(
    kv_cache::CacheState const& peerCacheState, kv_cache::CacheState const& selfCacheState, int selfRank)
{
    auto const& peerHeads = peerCacheState.getModelConfig().mNbKvHeadsPerLayer;
    auto const& selfHeads = selfCacheState.getModelConfig().mNbKvHeadsPerLayer;
    SizeType32 const peerNbHeads = peerHeads.empty() ? 0 : peerHeads[0];
    SizeType32 const selfNbHeads = selfHeads.empty() ? 0 : selfHeads[0];
    auto targetInfo = TargetRanksInfoForDPImpl(peerCacheState, selfCacheState, selfRank,
        peerCacheState.getParallelConfig().mAttentionLayerNumPerPP,
        selfCacheState.getParallelConfig().mAttentionLayerNumPerPP, peerNbHeads, selfNbHeads);
    if (!targetInfo.mIRanks.empty())
    {
        TLLM_CHECK_WITH_INFO(
            selfNbHeads > 0 && peerNbHeads > 0, "Invalid KV head counts: self %d, peer %d", selfNbHeads, peerNbHeads);
        auto const& peerPar = peerCacheState.getParallelConfig();
        auto const& selfPar = selfCacheState.getParallelConfig();
        int const selfTPPerDP
            = selfPar.mEnableAttentionDP ? selfPar.mTensorParallelism / selfPar.mDPsize : selfPar.mTensorParallelism;
        int const peerTPPerDP
            = peerPar.mEnableAttentionDP ? peerPar.mTensorParallelism / peerPar.mDPsize : peerPar.mTensorParallelism;
        int64_t const selfTotalHeads = static_cast<int64_t>(selfNbHeads) * selfTPPerDP;
        int64_t const peerTotalHeads = static_cast<int64_t>(peerNbHeads) * peerTPPerDP;
        TLLM_CHECK_WITH_INFO((selfTotalHeads >= peerTotalHeads && selfTotalHeads % peerTotalHeads == 0)
                || (peerTotalHeads > selfTotalHeads && peerTotalHeads % selfTotalHeads == 0),
            "Invalid KV head partition: total KV heads not evenly divisible (self %ld, peer %ld)",
            static_cast<long>(selfTotalHeads), static_cast<long>(peerTotalHeads));
        int const peerDomainTPSize = selfTPPerDP > peerTPPerDP ? selfTPPerDP / peerTPPerDP : 1;
        TLLM_CHECK_WITH_INFO(targetInfo.mPeerDupHeadFactor > 0
                && targetInfo.mDomainTPSize % targetInfo.mPeerDupHeadFactor == 0 && targetInfo.mDupHeadFactor > 0
                && peerDomainTPSize % targetInfo.mDupHeadFactor == 0,
            "Invalid KV head duplication factor (self dup %d for peer domain TP %d, peer dup %d for domain TP %d)",
            targetInfo.mDupHeadFactor, peerDomainTPSize, targetInfo.mPeerDupHeadFactor, targetInfo.mDomainTPSize);
        int const selfReducedTP = targetInfo.mDomainTPSize / targetInfo.mPeerDupHeadFactor;
        int const peerReducedTP = peerDomainTPSize / targetInfo.mDupHeadFactor;
        TLLM_CHECK_WITH_INFO(selfNbHeads >= selfReducedTP && selfNbHeads % selfReducedTP == 0
                && peerNbHeads >= peerReducedTP && peerNbHeads % peerReducedTP == 0
                && selfNbHeads / selfReducedTP == peerNbHeads / peerReducedTP,
            "Invalid KV head partition: group head counts disagree (self %d/%d, peer %d/%d)", selfNbHeads,
            selfReducedTP, peerNbHeads, peerReducedTP);
    }
    return targetInfo;
}

TargetRanksInfo targetIRanksForRnn(
    kv_cache::CacheState const& peerCacheState, kv_cache::CacheState const& selfCacheState, int selfRank)
{
    auto targetInfo = TargetRanksInfoForDPImpl(peerCacheState, selfCacheState, selfRank,
        peerCacheState.getRnnCacheState().mLayerNumPerPP, selfCacheState.getRnnCacheState().mLayerNumPerPP,
        peerCacheState.getRnnModelConfig().mNumHeads, selfCacheState.getRnnModelConfig().mNumHeads);
    targetInfo.mDupHeadFactor = 1;
    targetInfo.mPeerDupHeadFactor = 1; // RNN cache does not have head duplication.
    return targetInfo;
}

TargetRanksInfo targetIRanksForIndexerKCache(
    kv_cache::CacheState const& peerCacheState, kv_cache::CacheState const& selfCacheState, int selfRank)
{
    auto targetInfo = targetIRanks(peerCacheState, selfCacheState, selfRank);
    if (targetInfo.mIRanks.empty())
    {
        return targetInfo;
    }
    auto const& peerIndexerPerPP = peerCacheState.getIndexerLayerNumPerPP();
    auto const& selfIndexerPerPP = selfCacheState.getIndexerLayerNumPerPP();
    auto const& peerParConfig = peerCacheState.getParallelConfig();
    auto const& selfParConfig = selfCacheState.getParallelConfig();
    TLLM_CHECK(static_cast<SizeType32>(peerIndexerPerPP.size()) == peerParConfig.mPipelineParallelism);
    TLLM_CHECK(static_cast<SizeType32>(selfIndexerPerPP.size()) == selfParConfig.mPipelineParallelism);

    auto const selfPPRank = selfRank / (selfParConfig.mTensorParallelism * selfParConfig.mContextParallelism);
    int64_t selfStart = 0;
    for (int ppRank = 0; ppRank < selfPPRank; ppRank++)
    {
        selfStart += selfIndexerPerPP[ppRank];
    }
    int64_t const selfEnd = selfStart + selfIndexerPerPP[selfPPRank];

    // First peer PP rank of the attention domain (mIRanks is ordered CP-major, then TP, then
    // PP ascending from the domain start).
    auto const peerPPRankStart
        = targetInfo.mIRanks.front() / (peerParConfig.mTensorParallelism * peerParConfig.mContextParallelism);
    int64_t peerStart = 0;
    for (int ppRank = 0; ppRank < peerPPRankStart; ppRank++)
    {
        peerStart += peerIndexerPerPP[ppRank];
    }

    int64_t peerLayerNumSum = 0;
    for (int i = 0; i < targetInfo.mDomainPPSize; i++)
    {
        int64_t const peerEnd = peerStart + peerIndexerPerPP.at(peerPPRankStart + i);
        auto const overlap = std::max<int64_t>(0, std::min(peerEnd, selfEnd) - std::max(peerStart, selfStart));
        targetInfo.mPeerLayerNumInDomainPP.at(i) = static_cast<int>(overlap);
        peerLayerNumSum += overlap;
        peerStart = peerEnd;
    }
    TLLM_CHECK_WITH_INFO(peerLayerNumSum == selfIndexerPerPP[selfPPRank],
        "Indexer K cache layer counts are inconsistent between the two sides: the attention-domain peers cover "
        "%ld indexer layers but this rank owns %d. Both sides must derive the same per-layer indexer schedule.",
        static_cast<long>(peerLayerNumSum), selfIndexerPerPP[selfPPRank]);
    return targetInfo;
}

} // namespace tensorrt_llm::executor::kv_cache
