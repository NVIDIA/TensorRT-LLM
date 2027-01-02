/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "tensorrt_llm/batch_manager/llmRequest.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/executor/types.h"
#include "tensorrt_llm/runtime/modelConfig.h"
#include "tensorrt_llm/runtime/worldConfig.h"
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace tensorrt_llm::executor
{

class Serialization;

namespace kv_cache
{

// Describe the data structure for cache layout, which can be used to infer
// cache layouts and location associations between different processes, in order
// to determine suitable senders and receivers.
class CacheState final
{
public:
    struct ModelConfig;

    enum class AttentionType : std::uint8_t
    {
        kDEFAULT = 0,
        kMLA = 1,
    };

    CacheState(ModelConfig modelConfig, runtime::WorldConfig const& worldConfig,
        std::vector<SizeType32> const& attentionLayerNumPerPP, tensorrt_llm::DataType dataType,
        AttentionType attentionType = AttentionType::kDEFAULT, int kvFactor = 2, bool enableBlockReuse = false,
        bool enablePartialReuse = false, bool hasIndexerKCache = false, SizeType32 indexerDimPerHead = 0,
        SizeType32 indexerKCacheQuantBlockSize = 128, bool indexerKCacheUseFp4 = false,
        std::vector<SizeType32> const& indexerLayerNumPerPP = {})
        : mModelConfig(std::move(modelConfig))
        , mParallelConfig{worldConfig.getTensorParallelism(), worldConfig.getPipelineParallelism(),
              worldConfig.getContextParallelism(), worldConfig.enableAttentionDP(), worldConfig.getTensorParallelRank(),
              worldConfig.getTensorParallelism(), attentionLayerNumPerPP}
        , mDataType{dataType}
        , mAttentionConfig(attentionType, kvFactor)
    {
        mEnableBlockReuse = enableBlockReuse;
        mEnablePartialReuse = enablePartialReuse;
        mHasIndexerKCache = hasIndexerKCache;
        mIndexerDimPerHead = indexerDimPerHead;
        mIndexerKCacheQuantBlockSize = indexerKCacheQuantBlockSize;
        mIndexerKCacheUseFp4 = indexerKCacheUseFp4;
        mIndexerLayerNumPerPP = indexerLayerNumPerPP;
    }

    CacheState(std::vector<SizeType32> nbKvHeadPerLayer, SizeType32 sizePerHead, SizeType32 tokensPerBlock,
        SizeType32 tensorParallelism, SizeType32 pipelineParallelism, SizeType32 contextParallelism,
        std::vector<SizeType32> const& attentionLayerNumPerPP, tensorrt_llm::DataType dataType,
        AttentionType attentionType = AttentionType::kDEFAULT, int kvFactor = 2, bool enableAttentionDP = false,
        int DPrank = 0, int DPsize = 0, bool enableBlockReuse = false, bool enablePartialReuse = false,
        bool hasIndexerKCache = false, SizeType32 indexerDimPerHead = 0, SizeType32 indexerKCacheQuantBlockSize = 128,
        bool indexerKCacheUseFp4 = false, std::vector<SizeType32> const& indexerLayerNumPerPP = {})
        : mModelConfig{std::move(nbKvHeadPerLayer), sizePerHead, tokensPerBlock}
        , mParallelConfig{tensorParallelism, pipelineParallelism, contextParallelism, enableAttentionDP, DPrank, DPsize,
              attentionLayerNumPerPP}
        , mDataType{dataType}
        , mAttentionConfig(attentionType, kvFactor)
    {
        mEnableBlockReuse = enableBlockReuse;
        mEnablePartialReuse = enablePartialReuse;
        mHasIndexerKCache = hasIndexerKCache;
        mIndexerDimPerHead = indexerDimPerHead;
        mIndexerKCacheQuantBlockSize = indexerKCacheQuantBlockSize;
        mIndexerKCacheUseFp4 = indexerKCacheUseFp4;
        mIndexerLayerNumPerPP = indexerLayerNumPerPP;
    }

    CacheState(SizeType32 nbAttentionLayers, SizeType32 nbKvHeads, SizeType32 sizePerHead, SizeType32 tokensPerBlock,
        SizeType32 tensorParallelism, SizeType32 pipelineParallelism, SizeType32 contextParallelism,
        std::vector<SizeType32> const& attentionLayerNumPerPP, tensorrt_llm::DataType dataType,
        AttentionType attentionType = AttentionType::kDEFAULT, int kvFactor = 2, bool enableAttentionDP = false,
        int DPrank = 0, int DPsize = 0, bool enableBlockReuse = false, bool enablePartialReuse = false,
        bool hasIndexerKCache = false, SizeType32 indexerDimPerHead = 0, SizeType32 indexerKCacheQuantBlockSize = 128,
        bool indexerKCacheUseFp4 = false, std::vector<SizeType32> const& indexerLayerNumPerPP = {})
        : mModelConfig{std::vector(nbAttentionLayers, nbKvHeads), sizePerHead, tokensPerBlock}
        , mParallelConfig{tensorParallelism, pipelineParallelism, contextParallelism, enableAttentionDP, DPrank, DPsize,
              attentionLayerNumPerPP}
        , mDataType{dataType}
        , mAttentionConfig(attentionType, kvFactor)
    {
        mEnableBlockReuse = enableBlockReuse;
        mEnablePartialReuse = enablePartialReuse;
        mHasIndexerKCache = hasIndexerKCache;
        mIndexerDimPerHead = indexerDimPerHead;
        mIndexerKCacheQuantBlockSize = indexerKCacheQuantBlockSize;
        mIndexerKCacheUseFp4 = indexerKCacheUseFp4;
        mIndexerLayerNumPerPP = indexerLayerNumPerPP;
    }

    [[nodiscard]] bool operator==(kv_cache::CacheState const& other) const noexcept
    {
        return mModelConfig == other.mModelConfig && mParallelConfig == other.mParallelConfig
            && mAttentionConfig == other.mAttentionConfig && mDataType == other.mDataType
            && mRnnCacheState == other.mRnnCacheState && mEnableBlockReuse == other.mEnableBlockReuse
            && mEnablePartialReuse == other.mEnablePartialReuse && mHasIndexerKCache == other.mHasIndexerKCache
            && mIndexerDimPerHead == other.mIndexerDimPerHead
            && mIndexerKCacheQuantBlockSize == other.mIndexerKCacheQuantBlockSize
            && mIndexerKCacheUseFp4 == other.mIndexerKCacheUseFp4
            && mIndexerLayerNumPerPP == other.mIndexerLayerNumPerPP;
    }

    struct ModelConfig
    {
        std::vector<SizeType32> mNbKvHeadsPerLayer;
        SizeType32 mSizePerHead;
        SizeType32 mTokensPerBlock;

        [[nodiscard]] bool operator==(ModelConfig const& other) const noexcept
        {
            return mNbKvHeadsPerLayer == other.mNbKvHeadsPerLayer && mSizePerHead == other.mSizePerHead
                && mTokensPerBlock == other.mTokensPerBlock;
        }
    };

    struct ParallelConfig
    {
        SizeType32 mTensorParallelism;
        SizeType32 mPipelineParallelism;
        SizeType32 mContextParallelism;
        bool mEnableAttentionDP;
        SizeType32 mDPrank;
        SizeType32 mDPsize;
        // number of attention layers per pipeline parallelism rank, the size of the vector is equal to the pipeline
        // parallelism size.
        std::vector<SizeType32> mAttentionLayerNumPerPP;

        [[nodiscard]] bool operator==(ParallelConfig const& other) const noexcept
        {
            return mTensorParallelism == other.mTensorParallelism && mPipelineParallelism == other.mPipelineParallelism
                && mContextParallelism == other.mContextParallelism && mEnableAttentionDP == other.mEnableAttentionDP
                && mDPrank == other.mDPrank && mDPsize == other.mDPsize
                && mAttentionLayerNumPerPP == other.mAttentionLayerNumPerPP;
        }
    };

    struct AttentionConfig
    {

        AttentionConfig(AttentionType attentionType, int kvFactor)
            : mAttentionType(attentionType)
            , mKvFactor(kvFactor)

        {
        }

        [[nodiscard]] bool operator==(AttentionConfig const& other) const noexcept
        {
            return mAttentionType == other.mAttentionType && mKvFactor == other.mKvFactor;
        }

        // attentionType ;
        AttentionType mAttentionType;
        int mKvFactor;
    };

    struct RnnModelConfig
    {
        /// Conv state section layout for section-aware split/concat in TP mismatch.
        /// Conv state = [section0 | section1 | section2], always 3 sections.
        /// Each section is independently TP-sharded, so TP mismatch requires per-section split.
        /// Section dims are derived from mHiddenSize (= d_inner) and mNGroups * mDState (= ng_ds):
        ///   kXBC: [d_inner, ng_ds, ng_ds]  (x | B | C)
        ///   kQKV: [ng_ds, ng_ds, d_inner] (Q | K | V)
        enum class ConvSectionLayout : SizeType32
        {
            kNONE = 0, // Legacy / unknown — no section-aware split
            kXBC = 1,  // [d_inner, ng_ds, ng_ds]
            kQKV = 2,  // [ng_ds, ng_ds, d_inner]
        };

        static constexpr SizeType32 kNumConvSections = 3;

        SizeType32 mDState;      // SSM state dimension
        SizeType32 mDConv;       // Conv state dimension (convKernel - 1)
        SizeType32 mHiddenSize;  // Hidden dimension (= d_inner = head_dim * num_heads, GLOBAL)
        SizeType32 mHeadDim;     // Head dimension (0 for Mamba1, >0 for Mamba2)
        SizeType32 mConvDimSize; // Conv dimension size (GLOBAL, pre-TP-division)
        SizeType32 mNGroups;     // Number of groups (for Mamba2)
        SizeType32 mNumLayers;   // Number of layers
        SizeType32 mNumHeads;    // Number of heads (GLOBAL, pre-TP-division)

        ConvSectionLayout mConvSectionLayout{ConvSectionLayout::kNONE};

        /// Compute the 3 GLOBAL conv section element counts for the first dim.
        /// Returns {section0, section1, section2} in element counts (GLOBAL, pre-TP).
        [[nodiscard]] std::array<SizeType32, kNumConvSections> getConvSectionDims() const noexcept
        {
            SizeType32 const dInner = mHiddenSize;      // = head_dim * num_heads
            SizeType32 const ngDs = mNGroups * mDState; // n_groups * d_state
            switch (mConvSectionLayout)
            {
            case ConvSectionLayout::kXBC: return {dInner, ngDs, ngDs};
            case ConvSectionLayout::kQKV: return {ngDs, ngDs, dInner};
            default: return {0, 0, 0}; // ConvSectionLayout::kNONE
            }
        }

        [[nodiscard]] bool hasConvSections() const noexcept
        {
            return mConvSectionLayout != ConvSectionLayout::kNONE;
        }

        [[nodiscard]] bool operator==(RnnModelConfig const& other) const noexcept
        {
            return mDState == other.mDState && mDConv == other.mDConv && mHiddenSize == other.mHiddenSize
                && mHeadDim == other.mHeadDim && mConvDimSize == other.mConvDimSize && mNGroups == other.mNGroups
                && mNumLayers == other.mNumLayers && mNumHeads == other.mNumHeads
                && mConvSectionLayout == other.mConvSectionLayout;
        }
    };

    /// @brief Groups all RNN/Mamba cache configuration within CacheState.
    struct RnnCacheState
    {
        RnnModelConfig mModelConfig;
        /// Number of RNN layers per pipeline parallelism rank.
        std::vector<SizeType32> mLayerNumPerPP;
        tensorrt_llm::DataType mConvStateDataType;
        tensorrt_llm::DataType mSsmStateDataType;

        [[nodiscard]] bool operator==(RnnCacheState const& other) const noexcept
        {
            return mModelConfig == other.mModelConfig && mLayerNumPerPP == other.mLayerNumPerPP
                && mConvStateDataType == other.mConvStateDataType && mSsmStateDataType == other.mSsmStateDataType;
        }
    };

    [[nodiscard]] ModelConfig const& getModelConfig() const
    {
        return mModelConfig;
    }

    [[nodiscard]] ParallelConfig const& getParallelConfig() const
    {
        return mParallelConfig;
    }

    [[nodiscard]] AttentionConfig const& getAttentionConfig() const
    {
        return mAttentionConfig;
    }

    [[nodiscard]] tensorrt_llm::DataType const& getDataType() const
    {
        return mDataType;
    }

    [[nodiscard]] bool getEnableBlockReuse() const
    {
        return mEnableBlockReuse;
    }

    [[nodiscard]] bool getEnablePartialReuse() const
    {
        return mEnablePartialReuse;
    }

    [[nodiscard]] bool getHasIndexerKCache() const
    {
        return mHasIndexerKCache;
    }

    [[nodiscard]] SizeType32 getIndexerDimPerHead() const
    {
        return mIndexerDimPerHead;
    }

    [[nodiscard]] SizeType32 getIndexerKCacheQuantBlockSize() const
    {
        return mIndexerKCacheQuantBlockSize;
    }

    [[nodiscard]] bool getIndexerKCacheUseFp4() const
    {
        return mIndexerKCacheUseFp4;
    }

    //! \brief Per-PP-rank indexer K cache layer counts. With a masked indexer pool (per-layer
    //! indexer mask, e.g. GLM 5.2 cross-layer indexer sharing) only full-indexer layers own a
    //! pool row, so these counts can be smaller than the attention layer counts. Falls back to
    //! the attention layer counts when unset (dense legacy layout).
    [[nodiscard]] std::vector<SizeType32> const& getIndexerLayerNumPerPP() const
    {
        return mIndexerLayerNumPerPP.empty() ? mParallelConfig.mAttentionLayerNumPerPP : mIndexerLayerNumPerPP;
    }

    // =========================================================================
    // RNN/Mamba cache state (optional, present only for hybrid models)
    // =========================================================================

    [[nodiscard]] bool hasRnnConfig() const noexcept
    {
        return mRnnCacheState.has_value();
    }

    void setRnnConfig(RnnModelConfig rnnModelConfig, std::vector<SizeType32> rnnLayerNumPerPP,
        tensorrt_llm::DataType convStateDataType, tensorrt_llm::DataType ssmStateDataType)
    {
        mRnnCacheState = RnnCacheState{
            std::move(rnnModelConfig), std::move(rnnLayerNumPerPP), convStateDataType, ssmStateDataType};
    }

    [[nodiscard]] RnnCacheState const& getRnnCacheState() const
    {
        TLLM_CHECK(mRnnCacheState.has_value());
        return mRnnCacheState.value();
    }

    [[nodiscard]] RnnModelConfig const& getRnnModelConfig() const
    {
        return getRnnCacheState().mModelConfig;
    }

    [[nodiscard]] tensorrt_llm::DataType getConvStateDataType() const
    {
        return getRnnCacheState().mConvStateDataType;
    }

    [[nodiscard]] tensorrt_llm::DataType getSsmStateDataType() const
    {
        return getRnnCacheState().mSsmStateDataType;
    }

    [[nodiscard]] std::string toString() const
    {
        std::stringstream sstring;
        sstring << "numKvHeads\n";
        for (auto kvHead : mModelConfig.mNbKvHeadsPerLayer)
        {
            sstring << kvHead << "\n";
        }
        sstring << "sizePerHead:" << mModelConfig.mSizePerHead << "\n";
        sstring << "mTokensPerBlock:" << mModelConfig.mTokensPerBlock << "\n";
        sstring << "tp:" << mParallelConfig.mTensorParallelism << "\n";
        sstring << "pp:" << mParallelConfig.mPipelineParallelism << "\n";
        sstring << "cp:" << mParallelConfig.mContextParallelism << "\n";
        sstring << "enableAttentionDP:" << mParallelConfig.mEnableAttentionDP << "\n";
        sstring << "datatype:" << static_cast<int32_t>(mDataType) << "\n";
        sstring << "attentionType:" << static_cast<int32_t>(mAttentionConfig.mAttentionType) << "\n";
        sstring << "kvFactor:" << mAttentionConfig.mKvFactor << "\n";
        sstring << "dpRank:" << mParallelConfig.mDPrank << "\n";
        sstring << "dpSize:" << mParallelConfig.mDPsize << "\n";
        sstring << "enableBlockReuse:" << mEnableBlockReuse << "\n";
        sstring << "enablePartialReuse:" << mEnablePartialReuse << "\n";
        sstring << "hasIndexerKCache:" << mHasIndexerKCache << "\n";
        sstring << "indexerDimPerHead:" << mIndexerDimPerHead << "\n";
        sstring << "indexerKCacheQuantBlockSize:" << mIndexerKCacheQuantBlockSize << "\n";
        sstring << "indexerKCacheUseFp4:" << mIndexerKCacheUseFp4 << "\n";
        sstring << "indexerLayerNumPerPP:";
        for (auto layerNum : mIndexerLayerNumPerPP)
        {
            sstring << layerNum << ",";
        }
        sstring << "\n";
        if (mRnnCacheState.has_value())
        {
            auto const& rnn = mRnnCacheState.value();
            sstring << "RnnCacheState:\n";
            sstring << "  dState:" << rnn.mModelConfig.mDState << "\n";
            sstring << "  dConv:" << rnn.mModelConfig.mDConv << "\n";
            sstring << "  hiddenSize:" << rnn.mModelConfig.mHiddenSize << "\n";
            sstring << "  headDim:" << rnn.mModelConfig.mHeadDim << "\n";
            sstring << "  convDimSize:" << rnn.mModelConfig.mConvDimSize << "\n";
            sstring << "  nGroups:" << rnn.mModelConfig.mNGroups << "\n";
            sstring << "  numLayers:" << rnn.mModelConfig.mNumLayers << "\n";
            sstring << "  numHeads:" << rnn.mModelConfig.mNumHeads << "\n";
            sstring << "  convSectionLayout:" << static_cast<int32_t>(rnn.mModelConfig.mConvSectionLayout) << "\n";
            if (rnn.mModelConfig.hasConvSections())
            {
                auto const dims = rnn.mModelConfig.getConvSectionDims();
                sstring << "  convSectionDims:[";
                for (SizeType32 i = 0; i < RnnModelConfig::kNumConvSections; ++i)
                {
                    sstring << dims[i];
                    if (i + 1 < RnnModelConfig::kNumConvSections)
                        sstring << ",";
                }
                sstring << "]\n";
            }
            sstring << "  convStateDataType:" << static_cast<int32_t>(rnn.mConvStateDataType) << "\n";
            sstring << "  ssmStateDataType:" << static_cast<int32_t>(rnn.mSsmStateDataType) << "\n";
        }
        return sstring.str();
    }

private:
    friend class tensorrt_llm::executor::Serialization;
    ModelConfig mModelConfig;
    ParallelConfig mParallelConfig;
    tensorrt_llm::DataType mDataType;
    AttentionConfig mAttentionConfig;
    bool mEnableBlockReuse{false};
    bool mEnablePartialReuse{false};
    bool mHasIndexerKCache{false};
    SizeType32 mIndexerDimPerHead{0};
    SizeType32 mIndexerKCacheQuantBlockSize{128};
    bool mIndexerKCacheUseFp4{false};
    // Per-PP-rank indexer K cache layer counts (masked indexer pool). Empty = every attention
    // layer owns an indexer K cache row (dense legacy layout); see getIndexerLayerNumPerPP().
    std::vector<SizeType32> mIndexerLayerNumPerPP;
    // RNN/Mamba cache state (optional, for hybrid models)
    std::optional<RnnCacheState> mRnnCacheState;
};

/// @brief Validates a CacheState::ParallelConfig and returns an error reason if invalid.
/// @details Requires positive TP, PP, and CP whose product fits in SizeType32. When mEnableAttentionDP is true,
/// requires positive mDPsize dividing mTensorParallelism and mDPrank in [0, mDPsize). When mEnableAttentionDP is
/// false, default mDPsize == 0 is valid.
/// @param config Parallel configuration to check.
/// @return nullptr if valid; otherwise a static diagnostic string describing the violation.
[[nodiscard]] inline char const* checkParallelConfigError(CacheState::ParallelConfig const& config) noexcept
{
    if (config.mTensorParallelism <= 0)
    {
        return "tensorParallelism must be positive";
    }
    if (config.mPipelineParallelism <= 0)
    {
        return "pipelineParallelism must be positive";
    }
    if (config.mContextParallelism <= 0)
    {
        return "contextParallelism must be positive";
    }
    auto const maxSize = static_cast<int64_t>(std::numeric_limits<SizeType32>::max());
    int64_t const tpCp = static_cast<int64_t>(config.mTensorParallelism) * config.mContextParallelism;
    if (tpCp > maxSize || tpCp * config.mPipelineParallelism > maxSize)
    {
        return "TP * CP * PP overflows SizeType32";
    }
    if (config.mEnableAttentionDP)
    {
        if (config.mDPsize <= 0)
        {
            return "DPsize must be positive when attention DP is enabled";
        }
        if ((config.mTensorParallelism % config.mDPsize) != 0)
        {
            return "tensorParallelism must be divisible by DPsize";
        }
        if (config.mDPrank < 0 || config.mDPrank >= config.mDPsize)
        {
            return "DPrank must be in [0, DPsize)";
        }
    }
    return nullptr;
}

/// @brief Returns true if the given CacheState::ParallelConfig satisfies checkParallelConfigError().
/// @param config Parallel configuration to check.
[[nodiscard]] inline bool isValidParallelConfig(CacheState::ParallelConfig const& config) noexcept
{
    return checkParallelConfigError(config) == nullptr;
}

/// @brief Throws if the given CacheState::ParallelConfig is invalid according to checkParallelConfigError().
/// @param config Parallel configuration to validate.
inline void validateParallelConfig(CacheState::ParallelConfig const& config)
{
    if (char const* err = checkParallelConfigError(config); err != nullptr)
    {
        TLLM_THROW("Invalid parallel config: %s (TP=%d, PP=%d, CP=%d, enableAttentionDP=%d, DPrank=%d, DPsize=%d)", err,
            config.mTensorParallelism, config.mPipelineParallelism, config.mContextParallelism,
            static_cast<int>(config.mEnableAttentionDP), config.mDPrank, config.mDPsize);
    }
}

struct MpiState
{
    [[nodiscard]] bool operator==(MpiState const& other) const noexcept
    {
        return mRanks == other.mRanks;
    }

    [[nodiscard]] std::string toString() const
    {
        std::stringstream sstring;
        sstring << "[";
        for (auto rank : mRanks)
        {
            sstring << rank << ",";
        }
        sstring << "]";
        return sstring.str();
    }

    std::vector<SizeType32> mRanks;
};

struct SocketState
{
    [[nodiscard]] bool operator==(SocketState const& other) const noexcept
    {
        return mPort == other.mPort && mIp == other.mIp;
    }

    [[nodiscard]] std::string toString() const
    {
        return mIp + ":" + std::to_string(mPort);
    }

    std::uint16_t mPort;
    std::string mIp;
};

struct AgentState
{
    AgentState(std::string agentName, std::string connectionInfo)
        : mAgentName(std::move(agentName))
        , mConnectionInfo(std::move(connectionInfo))
    {
    }

    AgentState() = default;

    [[nodiscard]] bool operator==(AgentState const& other) const noexcept
    {
        return mAgentName == other.mAgentName && mConnectionInfo == other.mConnectionInfo;
    }

    [[nodiscard]] std::string toString() const
    {
        return mAgentName;
    }

    std::string mAgentName;
    std::string mConnectionInfo;
};

class CommState final
{
public:
    CommState() = default;

    explicit CommState(std::vector<SizeType32> ranks, int selfIdx = -1)
        : mState{MpiState{std::move(ranks)}}
        , mSelfIdx{selfIdx}
    {
    }

    explicit CommState(std::vector<SocketState> socketState, int selfIdx = -1)
        : mState{std::move(socketState)}
        , mSelfIdx{selfIdx}
    {
    }

    CommState(std::uint16_t port, std::string ip)
        : mState{std::vector<SocketState>{SocketState{port, std::move(ip)}}}
        , mSelfIdx{0}
    {
    }

    explicit CommState(std::vector<AgentState> agentState, int selfIdx = -1)
        : mState{std::move(agentState)}
        , mSelfIdx{selfIdx}
    {
    }

    [[nodiscard]] bool isMpiState() const noexcept
    {
        return std::holds_alternative<MpiState>(mState);
    }

    [[nodiscard]] bool isSocketState() const noexcept
    {
        return std::holds_alternative<std::vector<SocketState>>(mState);
    }

    [[nodiscard]] bool isAgentState() const noexcept
    {
        return std::holds_alternative<std::vector<AgentState>>(mState);
    }

    [[nodiscard]] MpiState const& getMpiState() const
    {
        TLLM_CHECK(isMpiState());
        return std::get<MpiState>(mState);
    }

    [[nodiscard]] std::vector<SocketState> const& getSocketState() const
    {
        TLLM_CHECK(isSocketState());
        return std::get<std::vector<SocketState>>(mState);
    }

    [[nodiscard]] std::vector<AgentState> const& getAgentState() const
    {
        TLLM_CHECK(isAgentState());
        return std::get<std::vector<AgentState>>(mState);
    }

    [[nodiscard]] int getSelfIdx() const noexcept
    {
        return mSelfIdx;
    }

    [[nodiscard]] bool operator==(CommState const& other) const noexcept
    {
        return mState == other.mState;
    }

    [[nodiscard]] std::string toString() const
    {
        if (isMpiState())
        {
            return "MPI:" + getMpiState().toString();
        }
        if (isSocketState())
        {
            std::stringstream sstring;
            sstring << "SOCKET:[";
            for (auto&& socket : getSocketState())
            {
                sstring << socket.toString() << ",";
            }
            sstring << "]";
            return sstring.str();
        }
        if (isAgentState())
        {
            std::stringstream sstring;
            sstring << "AGENT:[";
            for (auto&& agent : getAgentState())
            {
                sstring << agent.toString() << ",";
            }
            sstring << "]";
            return sstring.str();
        }

        return "";
    }

private:
    friend class tensorrt_llm::executor::Serialization;
    std::variant<std::monostate, MpiState, std::vector<SocketState>, std::vector<AgentState>> mState;
    int mSelfIdx{-1};
};

} // namespace kv_cache

class DataTransceiverState final
{
public:
    DataTransceiverState() = default;

    DataTransceiverState(kv_cache::CacheState cacheState, kv_cache::CommState commState)
        : mCacheState{std::move(cacheState)}
        , mCommState{std::move(commState)}
    {
    }

    void setCacheState(kv_cache::CacheState state)
    {
        mCacheState = std::move(state);
    }

    [[nodiscard]] std::optional<kv_cache::CacheState> const& getCacheState() const noexcept
    {
        return mCacheState;
    }

    void setCommState(kv_cache::CommState state)
    {
        mCommState = std::move(state);
    }

    [[nodiscard]] std::optional<kv_cache::CommState> const& getCommState() const noexcept
    {
        return mCommState;
    }

    /// @brief Check if the cache state has RNN configuration.
    [[nodiscard]] bool hasRnnCacheState() const noexcept
    {
        return mCacheState.has_value() && mCacheState->hasRnnConfig();
    }

    /// @brief Set only when exported via CacheTransceiver::getSerializedDataTransceiverState:
    /// transfers driven by such a state have no LlmRequest on the sender.
    [[nodiscard]] bool isArbitraryTransferState() const noexcept
    {
        return mIsArbitraryTransferState;
    }

    void setIsArbitraryTransferState(bool isArbitraryTransferState) noexcept
    {
        mIsArbitraryTransferState = isArbitraryTransferState;
    }

    [[nodiscard]] bool operator==(DataTransceiverState const& other) const noexcept
    {
        return mCacheState == other.mCacheState && mCommState == other.mCommState
            && mIsArbitraryTransferState == other.mIsArbitraryTransferState;
    }

    [[nodiscard]] std::string toString() const
    {
        std::stringstream sstring;
        if (mCacheState)
        {
            sstring << mCacheState.value().toString();
        }
        if (mCommState)
        {
            sstring << mCommState.value().toString();
        }
        return sstring.str();
    }

private:
    friend class Serialization;
    std::optional<kv_cache::CacheState> mCacheState;
    std::optional<kv_cache::CommState> mCommState;
    bool mIsArbitraryTransferState{false};
};

} // namespace tensorrt_llm::executor
