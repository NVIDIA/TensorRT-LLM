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

// Level table: the rules of a cache level list where every level has a hardware group (from its CacheTier) and a
// storage format ID (CacheFormat: 0 = native, 1, 2, ... = arbitrary compressed/transformed formats). Pure functions
// and plain data: nothing here needs a StorageManager, so config validation, storage manager and tests share it.
//
//   1. which level lists are valid                      validateLevelFormats
//   2. what a migration between two levels does          conversionBetween
//   3. where the pages evicted from a level fall         defaultEvictionSuccessors (the base default)
//   4. which levels still have somewhere to evict to     computeHasLiveSuccessor
//   5. which levels are read in place                    readInPlaceLevelsOf
//   6. who may take each ordered pair of levels          LevelTransitionMatrix (kind + conversion per pair)

#include "kv_cache_manager_v2/common.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! What a migration between two cache levels does to the page bytes.
enum class LevelConversion : int
{
    kRawCopy = 0,     //!< same format on both sides: level 0 <-> 0, or two lower levels of the same format
    kEncode = 1,      //!< level 0 -> format f below it (lossless pack for f=0, compression codec for f>0)
    kDecode = 2,      //!< format f below level 0 -> level 0 (lossless unpack for f=0, decompression codec for f>0)
    kUnsupported = 3, //!< between two different formats below level 0: refused
};
inline constexpr size_t kNumLevelConversions = 3; // kUnsupported never runs, so it is never counted

//! The one conversion rule. "Level 0" is the first cache level (always kNativeFormat, holding the hot multi-pool
//! pages); the format argument of a level-0 side is ignored.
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
    return srcFormat == dstFormat ? LevelConversion::kRawCopy : LevelConversion::kUnsupported;
}

//! Policy for redistributing physical quota between cache levels after construction.
//! Only fixed post-construction quotas are currently implemented; dynamic rebalancing is reserved for future work.
enum class LevelQuotaPolicy : uint8_t
{
    kFixed = 0, //!< Quotas remain fixed after construction (explicit suspended-cache resize still supported)
};

//! Who may take an ordered pair of levels (source -> destination). One kind per pair, in the LevelTransitionMatrix.
enum class TransitionKind : uint8_t
{
    kForbidden = 0, //!< nobody: no conversion exists for the pair, or the configuration took it away
    kPressure = 1,  //!< memory pressure only: the pages evicted from the source fall into the destination
    kAlgorithm = 2, //!< an algorithm only, through the general transfer (and main's prefetch)
    kBoth = 3,      //!< memory pressure and an algorithm
    kReturn = 4,    //!< a request that needs the page back (resume, reuse), and main's prefetch
    //! Memory pressure, only for a page that names the destination as its pressure target (Page::pressureTarget)
    //! or whose layer group has no slots at the row's kPressure / kBoth destination and has some at this one
    //! (StorageManager::pressureTarget); every other page evicted from the source takes the row's kPressure /
    //! kBoth entry. Never generated: a method defines it (a LevelTransitionCell).
    kPagePressure = 5,
};

//! One entry of the LevelTransitionMatrix: who may take the pair and what the move does to the page bytes.
struct Transition
{
    TransitionKind kind = TransitionKind::kForbidden;
    LevelConversion op = LevelConversion::kUnsupported;

    bool operator==(Transition const&) const = default;
};

//! One cell a method defines: the kind of one ordered pair of levels (KVCacheManagerConfig::transitionCells). The
//! conversion of a pair is fixed by the two levels and cannot be set. Cells are applied in order after the base
//! default: a kPressure / kBoth cell makes its destination the pressure successor of its source (the cell that
//! was it is no longer defined); a cell that takes kPressure / kBoth away from the successor leaves the source
//! without one; a kPagePressure cell adds a pressure destination that only a page that names it takes, or a
//! page of a layer group that has no slots at the row's successor.
struct LevelTransitionCell
{
    int src = 0;
    int dst = 0;
    TransitionKind kind = TransitionKind::kForbidden;

    bool operator==(LevelTransitionCell const&) const = default;
};

//! Per cache level: default eviction successor level, or nullopt when there is no default successor.
using LevelSuccessors = TypedVec<CacheLevel, std::optional<CacheLevel>>;

//! The base default. Every level, level 0 included: the next deeper level of its own format (level 0 is kNativeFormat).
//! A level without one ends its chain: a page nobody holds is dropped there and a held page stays.
[[nodiscard]] inline LevelSuccessors defaultEvictionSuccessors(TypedVec<CacheLevel, CacheFormat> const& formats)
{
    LevelSuccessors successors(formats.size(), std::nullopt);
    for (CacheLevel level{0}; level < formats.size(); ++level)
    {
        CacheFormat const target = level == kHotLevel ? kNativeFormat : formats[level];
        for (CacheLevel next = level + 1; next < formats.size(); ++next)
        {
            if (formats[next] == target)
            {
                successors[level] = next;
                break;
            }
        }
    }
    return successors;
}

//! Whether each level still has a level to evict into: some level later in its chain that has not failed. A level
//! without one is the last live level of its chain: pages evicted from it are dropped, and held pages stay.
[[nodiscard]] inline TypedVec<CacheLevel, bool> computeHasLiveSuccessor(
    LevelSuccessors const& successors, TypedVec<CacheLevel, bool> const& failed)
{
    TypedVec<CacheLevel, bool> live(successors.size(), false);
    for (CacheLevel level{0}; level < successors.size(); ++level)
    {
        for (auto next = successors[level]; next.has_value(); next = successors[*next])
        {
            if (!failed[*next])
            {
                live[level] = true;
                break;
            }
        }
    }
    return live;
}

//! Checks a level list given as (tier, format) per level. Throws std::invalid_argument.
//! Rules: one non-negative format per tier; level 0 is kNativeFormat (0); hardware groups in the order GPU, host,
//! disk; no duplicate (hardware group, format) pair; no remote tier (first version). Any number of distinct formats
//! may coexist on the same hardware tier.
inline void validateLevelFormats(std::vector<CacheTier> const& tiers, std::vector<CacheFormat> const& formats)
{
    if (formats.size() != tiers.size())
    {
        throw std::invalid_argument("level_formats must have one entry per cache tier");
    }
    std::set<std::pair<LevelMemory, CacheFormat>> seen;
    for (size_t i = 0; i < tiers.size(); ++i)
    {
        CacheFormat const format = formats[i];
        std::string const level = "cache level " + std::to_string(i);
        if (format < kNativeFormat)
        {
            throw std::invalid_argument(level + ": cache format must be non-negative");
        }
        if (tiers[i] == CacheTier::REMOTE)
        {
            throw std::invalid_argument(level + ": a remote tier cannot be combined with level_formats");
        }
        if (i == 0 && format != kNativeFormat)
        {
            throw std::invalid_argument("the first cache level must use native format (0)");
        }
        LevelMemory const group = levelMemoryOf(tiers[i]);
        if (i > 0 && group < levelMemoryOf(tiers[i - 1]))
        {
            throw std::invalid_argument(level + ": cache levels must be ordered GPU, host, disk");
        }
        if (!seen.emplace(group, format).second)
        {
            throw std::invalid_argument(
                level + ": duplicate format " + std::to_string(format) + " within the same hardware group");
        }
    }
}

//! Which levels have committed attention pages read in place: every non-hot GPU level with a compressed format
//! (format != kNativeFormat). Multiple compressed formats may coexist on GPU and be read in place simultaneously.
[[nodiscard]] inline TypedVec<CacheLevel, bool> readInPlaceLevelsOf(
    std::vector<CacheTier> const& tiers, std::vector<CacheFormat> const& formats)
{
    TypedVec<CacheLevel, bool> flags(CacheLevel{static_cast<int>(tiers.size())}, false);
    for (size_t i = 1; i < tiers.size() && i < formats.size(); ++i)
    {
        if (levelMemoryOf(tiers[i]) == LevelMemory::GPU && formats[i] != kNativeFormat)
        {
            flags[CacheLevel{static_cast<int>(i)}] = true;
        }
    }
    return flags;
}

// ---------------------------------------------------------------------------
// The transition matrix
// ---------------------------------------------------------------------------

//! For every ordered pair of cache levels: who may take it (TransitionKind) and what the move does to the page
//! (LevelConversion). One per manager, the same for every life cycle; every entry is a direct transfer (one
//! conversion, one copy). Memory pressure follows only kPressure / kBoth entries (and, for a page that names the
//! destination as its pressure target or whose layer group has no slots at the successor, a kPagePressure
//! entry), a request that needs a page back only kReturn entries, an algorithm's transfer only kAlgorithm /
//! kBoth entries.
//!
//! Construction builds the base defaults (B1-B4 with explicit formats, M1-M2 without explicit formats), applies
//! method-defined overrides (LevelTransitionCell) in order, and validates invariants V1-V7 (throwing
//! std::invalid_argument on any violation).
//!
//!   op(src, dst) = conversionBetween(src, dst) (fixed by the two levels; overrides only change TransitionKind).
//!
//!   Defaults with explicit level formats (no base-default edge changes format):
//!   B1  pressure: src -> next deeper level of the same format (kPressure); otherwise src has no default successor.
//!   B2  return: native-format level below level 0 -> level 0 (kReturn); any level -> a read-in-place GPU level
//!       of the same format via raw copy (kReturn).
//!   B3  prefetch: non-GPU level -> shallower non-GPU level of the same format (kAlgorithm).
//!   B4  all other edges are kForbidden; cross-format encode/decode edges must be declared by overrides.
//!
//!   Defaults without explicit level formats (legacy tier list, no overrides accepted):
//!   M1  pressure: src -> src + 1 (kBoth when encoding into a compressed format, else kPressure); other deeper
//!       convertible pairs are kAlgorithm.
//!   M2  return: every deeper level -> level 0 (kReturn); other shallower pairs are kAlgorithm (prefetch).
//!
//!   Return targets per row are ordered with raw-copy read-in-place destinations first and level 0 last.
//!
//!   Validation invariants:
//!   V1  explicit format lists pass validateLevelFormats().
//!   V2  every non-kForbidden edge has a supported conversion (no cross-format conversion between two non-0 levels).
//!   V3  each row has at most one default pressure successor (kPressure / kBoth), to a deeper level; kPagePressure
//!       entries also go deeper and require the row to have a default successor.
//!   V4  every kReturn edge targets level 0 or a raw-copy read-in-place level; every non-read-in-place level below
//!       level 0 has at least one kReturn edge.
//!   V5  validateLifeCycles(): no eviction chain ends at a level where an incoming life cycle has no slots.
//!   V6  every compressed GPU level has at least one incoming kPressure / kAlgorithm / kBoth edge.
//!   V7  when memory pressure sends the pages of level 0 into a compressed level (the kPressure / kBoth entry of row
//!       0) that is NOT read in place, that level and every level on its chain has a kReturn entry to level 0:
//!       a page a request still writes, and a page that is not read in place, fall along that chain and must
//!       come back. (A kPagePressure entry is taken only by the pages a method marked, which are its own to
//!       choose.) When that compressed level IS read in place, the matrix needs no entry back to level 0: memory
//!       pressure moves only pages that can return from their destination (StorageManager::comesBackFrom); final
//!       committed pages are read in place or via raw copy, while writable pages stay at level 0 while held and are
//!       dropped when unreferenced. Nothing is decoded.
//!   Between GPU levels of different formats, the base default defines no transitions (B1-B3 never emit one).
//!   Pages move between them only along explicit method-defined transitions (kPressure, kPagePressure, kBoth,
//!   kReturn, or kAlgorithm), including decoding a compressed GPU level back to level 0 if desired.
class LevelTransitionMatrix
{
public:
    LevelTransitionMatrix() = default;

    //! `formats` empty = no level table: `labels` (one per level; level 0 is taken as kNativeFormat) give the
    //! format of every level, every successor is the next level and `cells` must be empty.
    LevelTransitionMatrix(std::vector<CacheTier> const& tiers, std::vector<CacheFormat> const& formats,
        std::vector<CacheFormat> const& labels, std::vector<LevelTransitionCell> const& cells = {})
    {
        size_t const count = tiers.size();
        if (count == 0)
        {
            throw std::invalid_argument("transition matrix: no cache level");
        }
        bool const hasList = !formats.empty();
        if (hasList)
        {
            validateLevelFormats(tiers, formats); // V1
        }
        else
        {
            if (labels.size() != count)
            {
                throw std::invalid_argument("transition matrix: one format label per cache level");
            }
            if (!cells.empty())
            {
                throw std::invalid_argument("transition_cells needs level_formats");
            }
        }
        mNumLevels = CacheLevel{static_cast<int>(count)};
        mFormats = TypedVec<CacheLevel, CacheFormat>{hasList ? formats : labels};
        mFormats[kHotLevel] = kNativeFormat;
        mReadInPlace = hasList ? readInPlaceLevelsOf(tiers, formats) : TypedVec<CacheLevel, bool>(mNumLevels, false);
        mCompressedGpuLevels = TypedVec<CacheLevel, bool>(mNumLevels, false);
        for (CacheLevel level{1}; level < mNumLevels; ++level)
        {
            mCompressedGpuLevels[level]
                = levelMemoryOf(tiers[toSizeT(level)]) == LevelMemory::GPU && mFormats[level] != kNativeFormat;
        }

        // The pressure successor of every level: the base default (B1), or main's "next level" (M1).
        LevelSuccessors successors(mNumLevels, std::nullopt);
        if (hasList)
        {
            successors = defaultEvictionSuccessors(mFormats);
        }
        else
        {
            for (CacheLevel level{0}; level + 1 < mNumLevels; ++level)
            {
                successors[level] = level + 1;
            }
        }

        // The method's cells, first half: one that gives or takes the pressure kind moves the successor of its row.
        mEntries.assign(count * count, Transition{});
        std::vector<std::optional<TransitionKind>> overridden(count * count);
        for (auto const& entry : cells)
        {
            std::string const pair = pairName(entry.src, entry.dst);
            if (entry.src < 0 || entry.dst < 0 || entry.src >= mNumLevels.value() || entry.dst >= mNumLevels.value()
                || entry.src == entry.dst)
            {
                throw std::invalid_argument(pair + " does not name two different cache levels");
            }
            if (static_cast<int>(entry.kind) < 0
                || static_cast<int>(entry.kind) > static_cast<int>(TransitionKind::kPagePressure))
            {
                throw std::invalid_argument(pair + ": invalid transition kind");
            }
            CacheLevel const src{entry.src};
            CacheLevel const dst{entry.dst};
            if (isPressure(entry.kind))
            {
                if (dst < src)
                {
                    throw std::invalid_argument(pair + ": memory pressure only moves pages to a deeper level"); // V3
                }
                successors[src] = dst;
            }
            else if (successors[src] == dst)
            {
                successors[src] = std::nullopt;
            }
            overridden[index(src, dst)] = entry.kind;
        }

        // The base default (B1 to B4), or main's tiers (M1, M2), and the second half of the method's cells.
        for (CacheLevel src{0}; src < mNumLevels; ++src)
        {
            for (CacheLevel dst{0}; dst < mNumLevels; ++dst)
            {
                Transition& entry = mEntries[index(src, dst)];
                if (src == dst)
                {
                    entry = Transition{TransitionKind::kForbidden, LevelConversion::kRawCopy};
                    continue;
                }
                entry.op = conversionBetween(src == kHotLevel, mFormats[src], dst == kHotLevel, mFormats[dst]);
                if (auto const& kind = overridden[index(src, dst)]; kind.has_value())
                {
                    entry.kind = *kind;
                }
                else if (entry.op == LevelConversion::kUnsupported)
                {
                    entry.kind = TransitionKind::kForbidden;
                }
                else if (hasList)
                {
                    entry.kind = baseDefaultKind(tiers, src, dst, entry.op, successors[src]);
                }
                else
                {
                    entry.kind = plainTiersKind(src, dst, entry.op, successors[src]);
                }
            }
        }
        validate();

        // The views: one successor per level, the return destinations of every row (G5), and the pressure
        // destinations of every row (the successor first, then the ones a page has to name).
        mPressureSuccessors = LevelSuccessors(mNumLevels, std::nullopt);
        mReturnTargets = TypedVec<CacheLevel, std::vector<CacheLevel>>(mNumLevels);
        mPressureTargets = TypedVec<CacheLevel, std::vector<CacheLevel>>(mNumLevels);
        for (CacheLevel src{0}; src < mNumLevels; ++src)
        {
            for (CacheLevel dst{0}; dst < mNumLevels; ++dst)
            {
                Transition const entry = at(src, dst);
                if (isPressure(entry.kind))
                {
                    mPressureSuccessors[src] = dst;
                    mPressureTargets[src].insert(mPressureTargets[src].begin(), dst);
                }
                if (entry.kind == TransitionKind::kPagePressure)
                {
                    mPressureTargets[src].push_back(dst);
                }
                if (entry.kind == TransitionKind::kReturn && dst != kHotLevel)
                {
                    mReturnTargets[src].push_back(dst);
                }
            }
            if (src != kHotLevel && at(src, kHotLevel).kind == TransitionKind::kReturn)
            {
                mReturnTargets[src].push_back(kHotLevel);
            }
        }
    }

    [[nodiscard]] CacheLevel numLevels() const noexcept
    {
        return mNumLevels;
    }

    //! The entry of a pair. For src == dst: {kForbidden, kRawCopy}.
    [[nodiscard]] Transition at(CacheLevel src, CacheLevel dst) const
    {
        checkLevel(src);
        checkLevel(dst);
        return mEntries[index(src, dst)];
    }

    //! The one kPressure / kBoth destination of the row, or nullopt: pages evicted from `src` are dropped.
    [[nodiscard]] std::optional<CacheLevel> pressureSuccessor(CacheLevel src) const
    {
        checkLevel(src);
        return mPressureSuccessors[src];
    }

    [[nodiscard]] LevelSuccessors const& pressureSuccessors() const noexcept
    {
        return mPressureSuccessors;
    }

    //! Whether memory pressure may move a page from `src` to `dst`: the successor of the row (kPressure / kBoth),
    //! or a kPagePressure entry, which only a page that names `dst` as its pressure target takes.
    [[nodiscard]] bool pressureMay(CacheLevel src, CacheLevel dst) const
    {
        auto const kind = at(src, dst).kind;
        return isPressure(kind) || kind == TransitionKind::kPagePressure;
    }

    //! The destinations of the pressure entries of the row: the successor first (when the row has one), then the
    //! kPagePressure destinations in level order.
    [[nodiscard]] std::vector<CacheLevel> const& pressureTargets(CacheLevel src) const
    {
        checkLevel(src);
        return mPressureTargets[src];
    }

    //! The kReturn destinations of the row, in the order they are tried: the plain-copy destination first, level
    //! 0 last. Empty for level 0.
    [[nodiscard]] std::vector<CacheLevel> const& returnTargets(CacheLevel src) const
    {
        checkLevel(src);
        return mReturnTargets[src];
    }

    //! Whether an algorithm's transfer may take the pair (kAlgorithm or kBoth).
    [[nodiscard]] bool algorithmMay(CacheLevel src, CacheLevel dst) const
    {
        auto const kind = at(src, dst).kind;
        return kind == TransitionKind::kAlgorithm || kind == TransitionKind::kBoth;
    }

    //! Whether main's prefetch may take the pair: any entry that is not kForbidden and not pressure-only.
    [[nodiscard]] bool prefetchMay(CacheLevel src, CacheLevel dst) const
    {
        auto const kind = at(src, dst).kind;
        return kind != TransitionKind::kForbidden && kind != TransitionKind::kPressure
            && kind != TransitionKind::kPagePressure;
    }

    //! The levels below `level` on its pressure chain, in order.
    [[nodiscard]] std::vector<CacheLevel> chainOf(CacheLevel level) const
    {
        std::vector<CacheLevel> chain;
        for (auto next = pressureSuccessor(level); next.has_value(); next = mPressureSuccessors[*next])
        {
            chain.push_back(*next);
        }
        return chain;
    }

    //! V5. `holds[level][life cycle index]`: whether the life cycle has slots at the level. For every level a life
    //! cycle holds: the level ends its chain (a page nobody holds is dropped there, a held page stays), or some level
    //! later on its chain holds the life cycle, or a kPagePressure destination of its row does (the life cycle's
    //! own pressure target when the successor holds none of its pages). Otherwise a held page evicted from it would
    //! have nowhere to go and the level could never make room again. Throws std::invalid_argument naming the level
    //! and life cycle.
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
            auto const& targets = pressureTargets(level); // the successor first, then the kPagePressure destinations
            for (size_t lifeCycle = 0; lifeCycle < holds[level].size(); ++lifeCycle)
            {
                if (!holds[level][lifeCycle])
                {
                    continue;
                }
                auto const holdsIt
                    = [&](CacheLevel next) { return lifeCycle < holds[next].size() && holds[next][lifeCycle]; };
                if (std::none_of(chain.begin(), chain.end(), holdsIt)
                    && std::none_of(targets.begin(), targets.end(), holdsIt))
                {
                    throw std::invalid_argument("layer group " + std::to_string(lifeCycle)
                        + " has no slots at any level its pages fall into from cache level "
                        + std::to_string(level.value()) + " (chain ends at level "
                        + std::to_string(chain.back().value())
                        + "): do not skip a layer group at the level that ends its pressure chain");
                }
            }
        }
    }

private:
    [[nodiscard]] static bool isPressure(TransitionKind kind) noexcept
    {
        return kind == TransitionKind::kPressure || kind == TransitionKind::kBoth;
    }

    //! B1 to B4: base-default transition kind for a convertible level pair when a format list is configured.
    [[nodiscard]] TransitionKind baseDefaultKind(std::vector<CacheTier> const& tiers, CacheLevel src, CacheLevel dst,
        LevelConversion op, std::optional<CacheLevel> successor) const
    {
        if (dst > src)
        {
            // B1 (and a method's pressure cell): the one pressure successor. No other deeper cell is defined.
            return successor == dst ? TransitionKind::kPressure : TransitionKind::kForbidden;
        }
        if (dst == kHotLevel)
        {
            // B2: a native-format page comes back lossless. Decoding a compressed page into level 0 is a method's cell.
            return mFormats[src] == kNativeFormat ? TransitionKind::kReturn : TransitionKind::kForbidden;
        }
        if (op != LevelConversion::kRawCopy)
        {
            return TransitionKind::kForbidden;
        }
        if (mReadInPlace[dst])
        {
            return TransitionKind::kReturn; // B2: a compressed page is read where a plain copy brings it
        }
        // B3: main's prefetch, between two levels below the GPU.
        bool const belowGpu = levelMemoryOf(tiers[toSizeT(src)]) != LevelMemory::GPU
            && levelMemoryOf(tiers[toSizeT(dst)]) != LevelMemory::GPU;
        return belowGpu ? TransitionKind::kAlgorithm : TransitionKind::kForbidden;
    }

    //! M1, M2: the kind of a pair that has a conversion when there is no format list: what main's manager does
    //! with its tier list.
    [[nodiscard]] TransitionKind plainTiersKind(
        CacheLevel src, CacheLevel dst, LevelConversion op, std::optional<CacheLevel> successor) const noexcept
    {
        if (dst > src)
        {
            if (successor != dst)
            {
                return TransitionKind::kAlgorithm;
            }
            return (op == LevelConversion::kEncode && mFormats[dst] != kNativeFormat) ? TransitionKind::kBoth
                                                                                      : TransitionKind::kPressure;
        }
        return dst == kHotLevel ? TransitionKind::kReturn : TransitionKind::kAlgorithm;
    }

    [[nodiscard]] static std::string pairName(int src, int dst)
    {
        return "transition " + std::to_string(src) + " -> " + std::to_string(dst);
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

    void validate() const
    {
        for (CacheLevel src{0}; src < mNumLevels; ++src)
        {
            int pressureEntries = 0;
            int pagePressureEntries = 0;
            int returnEntries = 0;
            for (CacheLevel dst{0}; dst < mNumLevels; ++dst)
            {
                if (src == dst)
                {
                    continue;
                }
                Transition const entry = mEntries[index(src, dst)];
                std::string const pair = pairName(src.value(), dst.value());
                if (entry.kind == TransitionKind::kForbidden)
                {
                    continue;
                }
                if (entry.op == LevelConversion::kUnsupported)
                {
                    throw std::invalid_argument(pair + ": the two levels hold different formats and neither is "
                        + "level 0; that conversion does not exist yet"); // V2
                }
                returnEntries += entry.kind == TransitionKind::kReturn ? 1 : 0;
                if (isPressure(entry.kind) || entry.kind == TransitionKind::kPagePressure)
                {
                    ++(isPressure(entry.kind) ? pressureEntries : pagePressureEntries);
                    if (dst < src)
                    {
                        throw std::invalid_argument(
                            pair + ": memory pressure only moves pages to a deeper level"); // V3
                    }
                }
                if (entry.kind == TransitionKind::kReturn
                    && !(dst == kHotLevel || (mReadInPlace[dst] && entry.op == LevelConversion::kRawCopy)))
                {
                    throw std::invalid_argument(pair
                        + ": a page returns to level 0, or by a plain copy to a level where it is read in place"); // V4
                }
            }
            if (pressureEntries > 1)
            {
                throw std::invalid_argument(
                    "cache level " + std::to_string(src.value()) + " has more than one pressure successor"); // V3
            }
            if (pagePressureEntries > 0 && pressureEntries == 0)
            {
                throw std::invalid_argument("cache level " + std::to_string(src.value())
                    + " has a pressure entry that only a page that names it takes, but no pressure successor: the "
                    + "pages that name no pressure target need one"); // V3
            }
            if (src != kHotLevel && !mReadInPlace[src] && returnEntries == 0)
            {
                throw std::invalid_argument("cache level " + std::to_string(src.value())
                    + " has no return entry: its pages could never be used again; the method that fills the level "
                    + "defines how a request gets a page back (transition_cells)"); // V4
            }
        }
        // V8: where memory pressure can send a page of level 0 into a compressed level, every level it can reach from
        // there returns to level 0 (a page a request still writes is never read in place). Not asked of a chain
        // that starts in a read-in-place level: only pages that are read there, or come back to where they are
        // read by the entries the matrix has, are taken along it (StorageManager::comesBackFrom).
        for (CacheLevel first{1}; first < mNumLevels; ++first)
        {
            if (mFormats[first] == kNativeFormat || !isPressure(mEntries[index(kHotLevel, first)].kind)
                || mReadInPlace[first])
            {
                continue;
            }
            std::string path = "0";
            std::optional<CacheLevel> level = first;
            for (int hops = 0; level.has_value() && hops < mNumLevels.value(); ++hops)
            {
                path += " -> " + std::to_string(level->value());
                if (mEntries[index(*level, kHotLevel)].kind != TransitionKind::kReturn)
                {
                    throw std::invalid_argument("cache level " + std::to_string(level->value())
                        + " has no return entry to level 0, but memory pressure sends pages of level 0 there (" + path
                        + "): a page a request still writes could never come back; the method that defines "
                        + pairName(0, first.value()) + " also defines " + pairName(level->value(), 0) + " as RETURN");
                }
                std::optional<CacheLevel> next;
                for (CacheLevel dst = *level + 1; dst < mNumLevels; ++dst)
                {
                    if (isPressure(mEntries[index(*level, dst)].kind))
                    {
                        next = dst;
                    }
                }
                level = next;
            }
        }
        // V6: a compressed GPU level that no behavior fills.
        for (CacheLevel dst{1}; dst < mNumLevels; ++dst)
        {
            if (!mCompressedGpuLevels[dst])
            {
                continue;
            }
            bool filled = false;
            for (CacheLevel src{0}; src < mNumLevels; ++src)
            {
                auto const kind = mEntries[index(src, dst)].kind;
                filled
                    = filled || (src != dst && kind != TransitionKind::kForbidden && kind != TransitionKind::kReturn);
            }
            if (!filled)
            {
                throw std::invalid_argument("cache level " + std::to_string(dst.value())
                    + " is a compressed GPU level that nothing fills: no pressure or algorithm entry leads into "
                    + "it; configure a behavior that defines one, or do not build the level");
            }
        }
    }

    CacheLevel mNumLevels{0};
    TypedVec<CacheLevel, CacheFormat> mFormats;
    TypedVec<CacheLevel, bool> mReadInPlace;
    TypedVec<CacheLevel, bool> mCompressedGpuLevels;
    std::vector<Transition> mEntries; // row-major: [src][dst]
    LevelSuccessors mPressureSuccessors;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mReturnTargets;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mPressureTargets;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
