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

// Declarative multi-level cache configuration and compiled transition routing.
//
// Each entry of KVCacheManagerConfig::levels pairs 1-to-1 with KVCacheManagerConfig::cacheTiers:
//   - codecIndex: nullopt for native format, or 0-based index into cold_page_codecs
//   - evict:      ordered eviction destinations (evict[0] = default successor, evict[1..] = alternates)
//   - transfer:   destinations permitted for explicit transferBlocks() / prefetch()
//   - restore:    ordered destinations permitted for resume() / prefix reuse restoration
//   - skipGroups: layer groups that hold no slots at this level
//
// Pure functions and plain data: config validation, planLayerGroups(), StorageManager, and unit
// tests share one authoritative compiler.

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

//! Declarative specification of one cache level (1-to-1 with KVCacheManagerConfig::cacheTiers).
struct CacheLevelConfig
{
    std::optional<int> codecIndex; //!< nullopt = native format, 0..K-1 = index into cold_page_codecs
    std::vector<int> evict;        //!< evict[0] = default successor; evict[1..] = alternate targets
    std::vector<int> transfer;     //!< destinations permitted for explicit transferBlocks() / prefetch()
    std::vector<int> restore;      //!< ordered destinations permitted on resume() / prefix reuse
    std::vector<int> skipGroups;   //!< layer groups that allocate no slots at this level

    bool operator==(CacheLevelConfig const&) const = default;
};

//! Internal physical conversion performed when moving a page between two cache levels.
enum class LevelConversion : int
{
    kRawCopy = 0,   //!< identical physical representation on both sides
    kEncode = 1,    //!< level 0 -> format f below it (default lossless packer for f=0, codec f-1 for f>0)
    kDecode = 2,    //!< format f below level 0 -> level 0
    kTranscode = 3, //!< between two different formats below level 0 (composed decode -> scratch -> encode)
};
inline constexpr size_t kNumLevelConversions = 4;

[[nodiscard]] constexpr CacheFormat formatOf(std::optional<int> codecIndex) noexcept
{
    return codecIndex.has_value() ? static_cast<CacheFormat>(*codecIndex + 1) : kNativeFormat;
}

[[nodiscard]] constexpr LevelConversion conversionBetween(
    bool srcIsLevel0, CacheFormat srcFormat, bool dstIsLevel0, CacheFormat dstFormat) noexcept
{
    if (srcIsLevel0 && dstIsLevel0)
    {
        return LevelConversion::kRawCopy;
    }
    if (srcIsLevel0)
    {
        return LevelConversion::kEncode;
    }
    if (dstIsLevel0)
    {
        return LevelConversion::kDecode;
    }
    return srcFormat == dstFormat ? LevelConversion::kRawCopy : LevelConversion::kTranscode;
}

//! Compiled permissions and physical conversion for one ordered pair (src -> dst).
struct CompiledTransition
{
    bool allowEvict = false;    //!< default or alternate memory-pressure eviction edge
    bool allowTransfer = false; //!< explicit transferBlocks() / prefetch() edge
    bool allowRestore = false;  //!< resume() / prefix-reuse restore edge
    LevelConversion op = LevelConversion::kRawCopy;

    [[nodiscard]] bool isAllowed() const noexcept
    {
        return allowEvict || allowTransfer || allowRestore;
    }

    bool operator==(CompiledTransition const&) const = default;
};

using LevelSuccessors = TypedVec<CacheLevel, std::optional<CacheLevel>>;

[[nodiscard]] inline std::vector<CacheFormat> formatsOfLevels(std::vector<CacheLevelConfig> const& levels)
{
    std::vector<CacheFormat> formats;
    formats.reserve(levels.size());
    for (auto const& lvl : levels)
    {
        if (lvl.codecIndex.has_value() && *lvl.codecIndex < 0)
        {
            throw std::invalid_argument("CacheLevelConfig: codec_index must be >= 0 when set");
        }
        formats.push_back(formatOf(lvl.codecIndex));
    }
    return formats;
}

//! Validate a declarative level list against cacheTiers. Throws std::invalid_argument.
inline void validateLevelConfigs(std::vector<CacheTier> const& tiers, std::vector<CacheLevelConfig> const& levels)
{
    if (levels.size() != tiers.size())
    {
        throw std::invalid_argument("KVCacheManagerConfig: levels must have one entry per cache tier");
    }
    std::set<std::pair<CacheTier, CacheFormat>> seen;
    for (size_t i = 0; i < tiers.size(); ++i)
    {
        auto const& cfg = levels[i];
        std::string const name = "cache level " + std::to_string(i);
        if (cfg.codecIndex.has_value() && *cfg.codecIndex < 0)
        {
            throw std::invalid_argument(name + ": codec_index must be >= 0 when set");
        }
        CacheFormat const format = formatOf(cfg.codecIndex);
        if (tiers[i] == CacheTier::REMOTE)
        {
            throw std::invalid_argument(name + ": a remote tier cannot be combined with explicit levels");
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
        if (i > 0 && tiers[i] < tiers[i - 1])
        {
            throw std::invalid_argument(name + ": cache levels must be ordered GPU, host, disk");
        }
        if (!seen.emplace(tiers[i], format).second)
        {
            throw std::invalid_argument(
                name + ": duplicate format " + std::to_string(format) + " within the same hardware tier");
        }
    }
}

[[nodiscard]] inline TypedVec<CacheLevel, bool> readInPlaceLevelsOf(
    std::vector<CacheTier> const& tiers, std::vector<CacheFormat> const& formats)
{
    TypedVec<CacheLevel, bool> flags(CacheLevel{static_cast<int>(tiers.size())}, false);
    for (size_t i = 1; i < tiers.size() && i < formats.size(); ++i)
    {
        flags[CacheLevel{static_cast<int>(i)}] = (tiers[i] == CacheTier::GPU_MEM && formats[i] != kNativeFormat);
    }
    return flags;
}

//! Internal compiled routing table built once at config validation / StorageManager construction.
class LevelTransitionMatrix
{
public:
    LevelTransitionMatrix() = default;

    LevelTransitionMatrix(std::vector<CacheTier> const& tiers, std::vector<CacheLevelConfig> const& levels,
        std::vector<CacheFormat> const& labels)
    {
        size_t const count = tiers.size();
        if (count == 0)
        {
            throw std::invalid_argument("transition matrix: no cache level");
        }
        bool const hasLevels = !levels.empty();
        std::vector<CacheFormat> formats;
        if (hasLevels)
        {
            validateLevelConfigs(tiers, levels);
            formats = formatsOfLevels(levels);
        }
        else
        {
            if (labels.size() != count)
            {
                throw std::invalid_argument("transition matrix: one format label per cache level");
            }
            formats = labels;
        }

        mNumLevels = CacheLevel{static_cast<int>(count)};
        mFormats = TypedVec<CacheLevel, CacheFormat>{formats};
        mFormats[kHotLevel] = kNativeFormat;
        mReadInPlace = hasLevels ? readInPlaceLevelsOf(tiers, formats) : TypedVec<CacheLevel, bool>(mNumLevels, false);
        for (CacheLevel lv{1}; lv < mNumLevels; ++lv)
        {
            if (mReadInPlace[lv])
            {
                mReadInPlaceList.push_back(lv);
            }
        }

        mEntries.assign(count * count, CompiledTransition{});
        for (CacheLevel src{0}; src < mNumLevels; ++src)
        {
            for (CacheLevel dst{0}; dst < mNumLevels; ++dst)
            {
                mEntries[index(src, dst)].op
                    = conversionBetween(src == kHotLevel, mFormats[src], dst == kHotLevel, mFormats[dst]);
            }
        }

        mPressureSuccessors = LevelSuccessors(mNumLevels, std::nullopt);
        mPressureTargets = TypedVec<CacheLevel, std::vector<CacheLevel>>(mNumLevels);
        mReturnTargets = TypedVec<CacheLevel, std::vector<CacheLevel>>(mNumLevels);

        if (hasLevels)
        {
            compileDeclarativeLevels(levels);
        }
        else
        {
            compilePlainTiers();
        }
        validate(tiers);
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

    [[nodiscard]] bool hasTranscodeEdge() const noexcept
    {
        return mHasTranscodeEdge;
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
    void compileDeclarativeLevels(std::vector<CacheLevelConfig> const& levels)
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
            auto const& cfg = levels[static_cast<size_t>(s)];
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
                if (mEntries[index(src, next)].op == LevelConversion::kEncode && mFormats[next] != kNativeFormat)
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

    void validate(std::vector<CacheTier> const& tiers)
    {
        mHasTranscodeEdge = false;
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
                mHasTranscodeEdge = mHasTranscodeEdge || entry.op == LevelConversion::kTranscode;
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
        // Writable pages evicted from level 0 along a non-read-in-place compressed chain must be restorable to level 0.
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
        // Every compressed GPU level must have at least one incoming evict or transfer edge.
        for (CacheLevel dst{1}; dst < mNumLevels; ++dst)
        {
            if (tiers[toSizeT(dst)] != CacheTier::GPU_MEM || mFormats[dst] == kNativeFormat)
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
    bool mHasTranscodeEdge = false;
    TypedVec<CacheLevel, CacheFormat> mFormats;
    TypedVec<CacheLevel, bool> mReadInPlace;
    std::vector<CacheLevel> mReadInPlaceList;
    std::vector<CompiledTransition> mEntries; // row-major: [src][dst]
    LevelSuccessors mPressureSuccessors;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mReturnTargets;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mPressureTargets;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
