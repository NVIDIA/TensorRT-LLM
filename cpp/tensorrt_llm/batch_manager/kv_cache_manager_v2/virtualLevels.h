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

#pragma once

// Declarative multi-level routing compiled directly from KVCacheManagerConfig::cacheTiers.
//
// Each tier in cacheTiers optionally carries its own storage format (codecIndex), skipped layer
// groups (skipGroups), and outgoing routes (evict, transfer, restore). When no tier sets any of
// those fields, KVCM2 uses its legacy linear tier routing unchanged.
//
// Physical data movement is NOT hardcoded as a closed enum here: each allowed edge (src -> dst)
// in the matrix is bound at StorageManager construction to an executable transfer handler
// (raw copy, codec encode/decode, custom (src -> dst) converter, or composed fallback).

#include "kv_cache_manager_v2/common.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Wrap a nullable single codec pointer into the multi-codec vector accepted by KvCacheManager / StorageManager.
template <typename Codec>
[[nodiscard]] inline std::vector<std::unique_ptr<Codec>> wrapSingleCodec(std::unique_ptr<Codec> codec)
{
    std::vector<std::unique_ptr<Codec>> codecs;
    if (codec != nullptr)
    {
        codecs.push_back(std::move(codec));
    }
    return codecs;
}

//! Internal view of per-tier multi-level attributes extracted from CacheTierConfig.
struct TierLevelSpec
{
    CacheTier tier = CacheTier::GPU_MEM;
    std::optional<int> codecIndex;
    std::vector<int> evict;
    std::vector<int> transfer;
    std::vector<int> restore;
    std::vector<int> skipGroups;

    [[nodiscard]] bool hasExplicitFields() const noexcept
    {
        return codecIndex.has_value() || !evict.empty() || !transfer.empty() || !restore.empty() || !skipGroups.empty();
    }
};

inline constexpr int kMaxCodecIndex = 126; // ensures format id <= 127 (fits int8_t / bounded cold-layout vector)

[[nodiscard]] constexpr CacheFormat formatOf(std::optional<int> codecIndex) noexcept
{
    return codecIndex.has_value() ? static_cast<CacheFormat>(*codecIndex + 1) : kNativeFormat;
}

inline void checkCodecIndex(std::optional<int> codecIndex, std::string const& context)
{
    if (codecIndex.has_value() && (*codecIndex < 0 || *codecIndex > kMaxCodecIndex))
    {
        throw std::invalid_argument(
            context + ": codec_index must be in [0, " + std::to_string(kMaxCodecIndex) + "] when set");
    }
}

//! Compiled route permissions for one ordered pair (src -> dst). Physical execution is bound on the edge
//! by StorageManager rather than restricted to a closed conversion enum.
struct CompiledTransition
{
    bool allowEvict = false;    //!< default or alternate memory-pressure eviction edge
    bool allowTransfer = false; //!< explicit transferBlocks() / prefetch() edge
    bool allowRestore = false;  //!< resume() / prefix-reuse restore edge

    [[nodiscard]] bool isAllowed() const noexcept
    {
        return allowEvict || allowTransfer || allowRestore;
    }

    bool operator==(CompiledTransition const&) const = default;
};

using LevelSuccessors = TypedVec<CacheLevel, std::optional<CacheLevel>>;

[[nodiscard]] inline bool hasExplicitLevelSpecs(std::vector<TierLevelSpec> const& specs) noexcept
{
    return std::any_of(specs.begin(), specs.end(), [](TierLevelSpec const& s) { return s.hasExplicitFields(); });
}

[[nodiscard]] inline std::vector<CacheFormat> formatsOfSpecs(std::vector<TierLevelSpec> const& specs)
{
    std::vector<CacheFormat> formats;
    formats.reserve(specs.size());
    for (auto const& s : specs)
    {
        checkCodecIndex(s.codecIndex, "CacheTierConfig");
        formats.push_back(formatOf(s.codecIndex));
    }
    return formats;
}

//! Validate explicit per-tier level declarations. Throws std::invalid_argument.
inline void validateLevelSpecs(std::vector<TierLevelSpec> const& specs)
{
    std::set<std::pair<CacheTier, CacheFormat>> seen;
    for (size_t i = 0; i < specs.size(); ++i)
    {
        auto const& cfg = specs[i];
        std::string const name = "cache level " + std::to_string(i);
        checkCodecIndex(cfg.codecIndex, name);
        CacheFormat const format = formatOf(cfg.codecIndex);
        if (cfg.tier == CacheTier::REMOTE)
        {
            throw std::invalid_argument(name + ": a remote tier cannot be combined with explicit level routes");
        }
        if (i == 0 && format != kNativeFormat)
        {
            throw std::invalid_argument("cache level 0 must use native format (codec_index=None)");
        }
        if (i == 0 && !cfg.skipGroups.empty())
        {
            throw std::invalid_argument("cache level 0 cannot skip any layer groups");
        }
        if (std::any_of(cfg.skipGroups.begin(), cfg.skipGroups.end(), [](int g) { return g < 0; }))
        {
            throw std::invalid_argument(name + ": negative layer group id in skip_groups");
        }
        if (i > 0 && cfg.tier < specs[i - 1].tier)
        {
            throw std::invalid_argument(name + ": cache levels must be ordered GPU, host, disk");
        }
        if (!seen.emplace(cfg.tier, format).second)
        {
            throw std::invalid_argument(
                name + ": duplicate format " + std::to_string(format) + " within the same hardware tier");
        }
    }
}

[[nodiscard]] inline TypedVec<CacheLevel, bool> readInPlaceLevelsOf(std::vector<TierLevelSpec> const& specs)
{
    TypedVec<CacheLevel, bool> flags(CacheLevel{static_cast<int>(specs.size())}, false);
    for (size_t i = 1; i < specs.size(); ++i)
    {
        flags[CacheLevel{static_cast<int>(i)}]
            = (specs[i].tier == CacheTier::GPU_MEM && formatOf(specs[i].codecIndex) != kNativeFormat);
    }
    return flags;
}

//! Internal compiled routing table built once at config validation / StorageManager construction.
class LevelTransitionMatrix
{
public:
    LevelTransitionMatrix() = default;

    LevelTransitionMatrix(std::vector<TierLevelSpec> const& specs, std::vector<CacheFormat> const& legacyLabels = {})
    {
        size_t const count = specs.size();
        if (count == 0)
        {
            throw std::invalid_argument("transition matrix: no cache level");
        }
        bool const explicitMode = hasExplicitLevelSpecs(specs);
        std::vector<CacheFormat> formats;
        if (explicitMode)
        {
            validateLevelSpecs(specs);
            formats = formatsOfSpecs(specs);
        }
        else
        {
            if (!legacyLabels.empty() && legacyLabels.size() != count)
            {
                throw std::invalid_argument("transition matrix: one format label per cache level");
            }
            formats = legacyLabels.empty() ? std::vector<CacheFormat>(count, kNativeFormat) : legacyLabels;
        }

        mNumLevels = CacheLevel{static_cast<int>(count)};
        mFormats = TypedVec<CacheLevel, CacheFormat>{formats};
        mFormats[kHotLevel] = kNativeFormat;
        mReadInPlace = explicitMode ? readInPlaceLevelsOf(specs) : TypedVec<CacheLevel, bool>(mNumLevels, false);
        for (CacheLevel lv{1}; lv < mNumLevels; ++lv)
        {
            if (mReadInPlace[lv])
            {
                mReadInPlaceList.push_back(lv);
            }
        }

        mEntries.assign(count * count, CompiledTransition{});
        mPressureSuccessors = LevelSuccessors(mNumLevels, std::nullopt);
        mPressureTargets = TypedVec<CacheLevel, std::vector<CacheLevel>>(mNumLevels);
        mReturnTargets = TypedVec<CacheLevel, std::vector<CacheLevel>>(mNumLevels);

        if (explicitMode)
        {
            compileExplicitSpecs(specs);
        }
        else
        {
            compilePlainTiers();
        }
        validate(specs);
    }

    [[nodiscard]] CacheLevel numLevels() const noexcept
    {
        return mNumLevels;
    }

    [[nodiscard]] CacheFormat format(CacheLevel level) const
    {
        checkLevel(level);
        return mFormats[level];
    }

    [[nodiscard]] bool isReadInPlace(CacheLevel level) const
    {
        checkLevel(level);
        return mReadInPlace[level];
    }

    [[nodiscard]] std::vector<CacheLevel> const& readInPlaceLevels() const noexcept
    {
        return mReadInPlaceList;
    }

    [[nodiscard]] CompiledTransition at(CacheLevel src, CacheLevel dst) const
    {
        checkLevel(src);
        checkLevel(dst);
        return mEntries[index(src, dst)];
    }

    [[nodiscard]] std::optional<CacheLevel> pressureSuccessor(CacheLevel src) const
    {
        checkLevel(src);
        return mPressureSuccessors[src];
    }

    [[nodiscard]] LevelSuccessors const& pressureSuccessors() const noexcept
    {
        return mPressureSuccessors;
    }

    [[nodiscard]] bool pressureMay(CacheLevel src, CacheLevel dst) const
    {
        return at(src, dst).allowEvict;
    }

    [[nodiscard]] std::vector<CacheLevel> const& pressureTargets(CacheLevel src) const
    {
        checkLevel(src);
        return mPressureTargets[src];
    }

    [[nodiscard]] std::vector<CacheLevel> const& returnTargets(CacheLevel src) const
    {
        checkLevel(src);
        return mReturnTargets[src];
    }

    [[nodiscard]] bool algorithmMay(CacheLevel src, CacheLevel dst) const
    {
        return at(src, dst).allowTransfer;
    }

    [[nodiscard]] bool prefetchMay(CacheLevel src, CacheLevel dst) const
    {
        auto const entry = at(src, dst);
        return entry.allowTransfer || entry.allowRestore;
    }

    //! True when any allowed edge connects two non-hot levels holding different formats.
    [[nodiscard]] bool hasCrossFormatColdEdge() const noexcept
    {
        return mHasCrossFormatColdEdge;
    }

    [[nodiscard]] std::vector<CacheLevel> chainOf(CacheLevel level) const
    {
        std::vector<CacheLevel> chain;
        for (auto next = pressureSuccessor(level); next.has_value(); next = mPressureSuccessors[*next])
        {
            chain.push_back(*next);
        }
        return chain;
    }

    void validateLifeCycles(TypedVec<CacheLevel, std::vector<bool>> const& holds) const
    {
        if (holds.size() != mNumLevels)
        {
            throw std::invalid_argument("transition matrix: one list of life cycles per cache level");
        }
        for (CacheLevel level{0}; level < mNumLevels; ++level)
        {
            auto const chain = chainOf(level);
            if (chain.empty())
            {
                continue;
            }
            auto const& targets = mPressureTargets[level];
            for (size_t lc = 0; lc < holds[level].size(); ++lc)
            {
                if (!holds[level][lc])
                {
                    continue;
                }
                bool const reachesChain
                    = std::any_of(chain.begin(), chain.end(), [&](CacheLevel next) { return holds[next][lc]; });
                bool const reachesAlternate
                    = std::any_of(targets.begin() + 1, targets.end(), [&](CacheLevel alt) { return holds[alt][lc]; });
                if (!reachesChain && !reachesAlternate)
                {
                    throw std::invalid_argument("layer group " + std::to_string(lc)
                        + " has no slots at any eviction destination reachable from cache level "
                        + std::to_string(level.value()));
                }
            }
        }
    }

private:
    void compileExplicitSpecs(std::vector<TierLevelSpec> const& specs)
    {
        auto const registerEdges
            = [&](int s, std::vector<int> const& dsts, char const* field, bool deeperOnly, auto&& onDst)
        {
            std::set<int> seen;
            for (int d : dsts)
            {
                if (d < 0 || d >= mNumLevels.value() || d == s)
                {
                    throw std::invalid_argument("cache level " + std::to_string(s) + " " + field
                        + ": invalid destination " + std::to_string(d));
                }
                if (deeperOnly && d < s)
                {
                    throw std::invalid_argument("cache level " + std::to_string(s) + " " + field + " -> "
                        + std::to_string(d) + ": eviction must target a deeper level");
                }
                if (!seen.insert(d).second)
                {
                    throw std::invalid_argument("cache level " + std::to_string(s) + " " + field
                        + ": duplicate destination " + std::to_string(d));
                }
                onDst(CacheLevel{s}, CacheLevel{d});
            }
        };

        for (int s = 0; s < mNumLevels.value(); ++s)
        {
            auto const& cfg = specs[static_cast<size_t>(s)];
            registerEdges(s, cfg.evict, "evict", /*deeperOnly=*/true,
                [&](CacheLevel src, CacheLevel dst)
                {
                    mEntries[index(src, dst)].allowEvict = true;
                    mPressureTargets[src].push_back(dst);
                    if (!mPressureSuccessors[src].has_value())
                    {
                        mPressureSuccessors[src] = dst;
                    }
                });
            registerEdges(s, cfg.transfer, "transfer", /*deeperOnly=*/false,
                [&](CacheLevel src, CacheLevel dst) { mEntries[index(src, dst)].allowTransfer = true; });
            registerEdges(s, cfg.restore, "restore", /*deeperOnly=*/false,
                [&](CacheLevel src, CacheLevel dst)
                {
                    mEntries[index(src, dst)].allowRestore = true;
                    mReturnTargets[src].push_back(dst);
                });
        }
    }

    void compilePlainTiers()
    {
        for (CacheLevel src{0}; src < mNumLevels; ++src)
        {
            if (src + 1 < mNumLevels)
            {
                CacheLevel const next = src + 1;
                mPressureSuccessors[src] = next;
                mPressureTargets[src].push_back(next);
                mEntries[index(src, next)].allowEvict = true;
                if (src == kHotLevel && mFormats[next] != kNativeFormat)
                {
                    mEntries[index(src, next)].allowTransfer = true;
                }
            }
            for (CacheLevel dst{0}; dst < mNumLevels; ++dst)
            {
                if (src == dst)
                {
                    continue;
                }
                if (dst > src && dst != src + 1)
                {
                    mEntries[index(src, dst)].allowTransfer = true;
                }
                else if (dst < src)
                {
                    if (dst == kHotLevel)
                    {
                        mEntries[index(src, dst)].allowRestore = true;
                        mReturnTargets[src].push_back(kHotLevel);
                    }
                    else
                    {
                        mEntries[index(src, dst)].allowTransfer = true;
                    }
                }
            }
        }
    }

    void validate(std::vector<TierLevelSpec> const& specs)
    {
        mHasCrossFormatColdEdge = false;
        for (CacheLevel src{0}; src < mNumLevels; ++src)
        {
            for (CacheLevel dst{0}; dst < mNumLevels; ++dst)
            {
                if (src == dst)
                {
                    continue;
                }
                CompiledTransition const entry = mEntries[index(src, dst)];
                if (!entry.isAllowed())
                {
                    continue;
                }
                if (src != kHotLevel && dst != kHotLevel && mFormats[src] != mFormats[dst])
                {
                    mHasCrossFormatColdEdge = true;
                }
                if (entry.allowRestore && !(dst == kHotLevel || mReadInPlace[dst]))
                {
                    throw std::invalid_argument("cache level " + std::to_string(src.value()) + " restore -> "
                        + std::to_string(dst.value()) + ": restore must target level 0 or a read-in-place GPU level");
                }
            }
            if (src != kHotLevel && !mReadInPlace[src] && mReturnTargets[src].empty())
            {
                throw std::invalid_argument("cache level " + std::to_string(src.value())
                    + " has no restore destination: its pages could never be read again");
            }
        }
        if (auto first = mPressureSuccessors[kHotLevel];
            first.has_value() && mFormats[*first] != kNativeFormat && !mReadInPlace[*first])
        {
            for (auto level = first; level.has_value(); level = mPressureSuccessors[*level])
            {
                if (!mEntries[index(*level, kHotLevel)].allowRestore)
                {
                    throw std::invalid_argument("cache level " + std::to_string(level->value())
                        + " must declare restore -> 0 because default eviction from level 0 reaches it");
                }
            }
        }
        for (CacheLevel dst{1}; dst < mNumLevels; ++dst)
        {
            if (specs[toSizeT(dst)].tier != CacheTier::GPU_MEM || mFormats[dst] == kNativeFormat)
            {
                continue;
            }
            bool filled = false;
            for (CacheLevel src{0}; src < mNumLevels; ++src)
            {
                if (src != dst && (mEntries[index(src, dst)].allowEvict || mEntries[index(src, dst)].allowTransfer))
                {
                    filled = true;
                    break;
                }
            }
            if (!filled)
            {
                throw std::invalid_argument("cache level " + std::to_string(dst.value())
                    + " is a compressed GPU level with no incoming evict or transfer edge");
            }
        }
    }

    [[nodiscard]] size_t index(CacheLevel src, CacheLevel dst) const noexcept
    {
        return toSizeT(src) * toSizeT(mNumLevels) + toSizeT(dst);
    }

    void checkLevel(CacheLevel level) const
    {
        if (level < CacheLevel{0} || level >= mNumLevels)
        {
            throw std::out_of_range("transition matrix: no cache level " + std::to_string(level.value()));
        }
    }

    CacheLevel mNumLevels{0};
    bool mHasCrossFormatColdEdge = false;
    TypedVec<CacheLevel, CacheFormat> mFormats;
    TypedVec<CacheLevel, bool> mReadInPlace;
    std::vector<CacheLevel> mReadInPlaceList;
    std::vector<CompiledTransition> mEntries; // row-major: [src][dst]
    LevelSuccessors mPressureSuccessors;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mReturnTargets;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mPressureTargets;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
