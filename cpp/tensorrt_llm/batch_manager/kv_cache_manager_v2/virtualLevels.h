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
// precision class (CachePrecision). Pure functions and plain data: nothing here needs a StorageManager, so the
// config validation, the storage manager and the tests all run the same code.
//
//   1. which level lists are valid                      validateLevelPrecisions
//   2. what a migration between two levels does          conversionBetween
//   3. where the pages evicted from a level fall         defaultEvictionSuccessors (the base default)
//   4. which levels still have somewhere to evict to     computeHasLiveSuccessor
//   5. which level is read in place                      readInPlaceLevelOf
//   6. who may take each ordered pair of levels          LevelTransitionMatrix (kind + conversion per pair)

#include "kv_cache_manager_v2/common.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! What a migration between two cache levels does to the page bytes.
enum class LevelConversion : int
{
    kRawCopy = 0,     //!< same representation on both sides: level 0 to level 0, or two lower levels of one precision
    kEncodeHigh = 1,  //!< level 0 -> HIGH level below it: the lossless default codec packs the pools into one blob
    kEncodeLow = 2,   //!< level 0 -> LOW level: the configured cold-page codec encodes
    kDecodeHigh = 3,  //!< HIGH level below level 0 -> level 0: the lossless default codec unpacks
    kDecodeLow = 4,   //!< LOW level -> level 0: the configured cold-page codec decodes
    kUnsupported = 5, //!< between a HIGH and a LOW level below level 0: refused
};
inline constexpr size_t kNumLevelConversions = 5; // kUnsupported never runs, so it is never counted

//! The one conversion rule. "Level 0" is the first cache level, which is always HIGH and holds the hot multi-pool
//! pages; the precision argument of a level-0 side is ignored.
[[nodiscard]] constexpr LevelConversion conversionBetween(
    bool dstIsLevel0, CachePrecision dstPrecision, bool srcIsLevel0, CachePrecision srcPrecision) noexcept
{
    if (srcIsLevel0 && dstIsLevel0)
    {
        return LevelConversion::kRawCopy;
    }
    if (srcIsLevel0)
    {
        return dstPrecision == CachePrecision::HIGH ? LevelConversion::kEncodeHigh : LevelConversion::kEncodeLow;
    }
    if (dstIsLevel0)
    {
        return srcPrecision == CachePrecision::HIGH ? LevelConversion::kDecodeHigh : LevelConversion::kDecodeLow;
    }
    return srcPrecision == dstPrecision ? LevelConversion::kRawCopy : LevelConversion::kUnsupported;
}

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

//! Per cache level: the level its evicted pages fall into, or nullopt when they are dropped.
using LevelSuccessors = TypedVec<CacheLevel, std::optional<CacheLevel>>;

namespace level_table_detail
{
inline std::optional<CacheLevel> nextLevelOfPrecision(
    TypedVec<CacheLevel, CachePrecision> const& precisions, CacheLevel after, CachePrecision precision)
{
    for (CacheLevel next = after + 1; next < precisions.size(); ++next)
    {
        if (precisions[next] == precision)
        {
            return next;
        }
    }
    return std::nullopt;
}

//! The base default: a level hands its pages on unchanged, so only to the next deeper level of its own precision
//! (level 0 is HIGH); levels of the other precision in between are passed by. Memory pressure never changes a
//! precision.
inline std::optional<CacheLevel> defaultEvictionSuccessor(
    TypedVec<CacheLevel, CachePrecision> const& precisions, CacheLevel level)
{
    return nextLevelOfPrecision(precisions, level, level == kHotLevel ? CachePrecision::HIGH : precisions[level]);
}
} // namespace level_table_detail

//! The base default. Every level, level 0 included: the next deeper level of its own precision. A level without
//! one ends its chain: a page nobody holds is dropped there and a held page stays. With only HIGH levels every
//! successor is the next level, which is main's manager.
[[nodiscard]] inline LevelSuccessors defaultEvictionSuccessors(TypedVec<CacheLevel, CachePrecision> const& precisions)
{
    LevelSuccessors successors(precisions.size(), std::nullopt);
    for (CacheLevel level{0}; level < precisions.size(); ++level)
    {
        successors[level] = level_table_detail::defaultEvictionSuccessor(precisions, level);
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

//! Checks a level list given as (tier, precision) per level. Throws std::invalid_argument.
//! Rules: one precision per tier; level 0 is HIGH; hardware groups in the order GPU, host, disk; a group holds at
//! most one HIGH level followed by at most one LOW level; no remote tier (first version).
inline void validateLevelPrecisions(std::vector<CacheTier> const& tiers, std::vector<CachePrecision> const& precisions)
{
    if (precisions.size() != tiers.size())
    {
        throw std::invalid_argument("level_precisions must have one entry per cache tier");
    }
    for (size_t i = 0; i < tiers.size(); ++i)
    {
        CachePrecision const precision = precisions[i];
        std::string const level = "cache level " + std::to_string(i);
        if (precision != CachePrecision::HIGH && precision != CachePrecision::LOW)
        {
            throw std::invalid_argument(level + ": invalid cache precision");
        }
        if (tiers[i] == CacheTier::REMOTE)
        {
            throw std::invalid_argument(level + ": a remote tier cannot be combined with level_precisions");
        }
        if (i == 0)
        {
            if (precision != CachePrecision::HIGH)
            {
                throw std::invalid_argument("the first cache level must be HIGH precision");
            }
            continue;
        }
        LevelMemory const group = levelMemoryOf(tiers[i]);
        LevelMemory const previousGroup = levelMemoryOf(tiers[i - 1]);
        if (group < previousGroup)
        {
            throw std::invalid_argument(level + ": cache levels must be ordered GPU, host, disk");
        }
        if (group == previousGroup)
        {
            bool const third = i >= 2 && levelMemoryOf(tiers[i - 2]) == group;
            if (third || precisions[i - 1] != CachePrecision::HIGH || precision != CachePrecision::LOW)
            {
                throw std::invalid_argument(
                    level + ": a hardware group holds at most one HIGH level followed by one LOW level");
            }
        }
    }
}

//! The level whose committed attention pages a request reads where they are: the LOW level of the GPU group of a
//! valid precision list (at most one). nullopt without a list or without such a level.
[[nodiscard]] inline std::optional<CacheLevel> readInPlaceLevelOf(
    std::vector<CacheTier> const& tiers, std::vector<CachePrecision> const& precisions)
{
    for (size_t i = 1; i < tiers.size() && i < precisions.size(); ++i)
    {
        if (levelMemoryOf(tiers[i]) == LevelMemory::GPU && precisions[i] == CachePrecision::LOW)
        {
            return CacheLevel{static_cast<int>(i)};
        }
    }
    return std::nullopt;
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
//! THE RULE: a cell can be taken exactly when a behaviour defines it. The matrix is the BASE DEFAULT of the level
//! list (B1 to B4), then the cells of the configured method (LevelTransitionCell, in order). The constructor validates
//! the result (V1 to V8) and throws std::invalid_argument with one sentence that names the pair or the level.
//! Nothing falls back at run time.
//!
//!   op(S, D) = conversionBetween (fixed by the two levels; a cell cannot choose it).
//!
//!   With a precision list (the base default = today's engine for the levels that are built; no cell of it
//!   changes a precision):
//!   B1  pressure: S -> the next deeper level of S's own precision (level 0 is HIGH): kPressure. Without such a
//!       level S ends its chain: a page nobody holds is dropped there, a held page stays.
//!   B2  return: a HIGH level below level 0 -> level 0 (kReturn, lossless unpack); a level -> a read-in-place
//!       level it reaches by a plain copy (kReturn).
//!   B3  prefetch: a level below the GPU -> a shallower level below the GPU of the same precision (kAlgorithm).
//!   B4  every other cell is not defined (kForbidden). Level 0 -> a LOW level (the codec encodes) and a LOW level
//!       -> level 0 (the codec decodes) exist only as cells of a method. So a level list with a LOW level is not
//!       valid with the base default alone (V4, V7).
//!   The read-in-place level is the LOW level of the GPU group (readInPlaceLevelOf).
//!
//!   Without a precision list (main's tier lists; nothing configured, or main's cold-page codec) the matrix says
//!   what main's manager does, has no read-in-place level and takes no cells:
//!   M1  pressure: S -> the next level (kPressure; kBoth when the move encodes into LOW); any other deeper pair
//!       that has a conversion is kAlgorithm.
//!   M2  return: every level -> level 0 (kReturn); any other shallower pair is kAlgorithm (prefetch).
//!
//!   The kReturn destinations of a row are ordered: the plain-copy destination first, level 0 last.
//!
//!   V1  with a precision list the level list is valid (validateLevelPrecisions).
//!   V2  an entry that is not kForbidden has a conversion: HIGH <-> LOW between two levels below level 0 is not
//!       implemented, and a method that declares such a cell fails with "... does not exist yet".
//!   V3  a row has at most one kPressure / kBoth entry (its successor), and its destination is deeper. A row may
//!       also hold kPagePressure entries, each to a deeper level: they need the row to have its successor, which
//!       is where every page that names no pressure target goes.
//!   V4  a kReturn entry ends at level 0, or at a read-in-place level by a plain copy; every level below level 0
//!       that is not read in place has at least one kReturn entry.
//!   V6  validateLifeCycles(): no chain ends in a level where a life cycle that can fall into it has no slots.
//!   V7  a LOW level of the GPU group has at least one kPressure / kAlgorithm / kBoth entry into it: a low GPU
//!       level that no behaviour fills is a configuration error.
//!   V8  when memory pressure sends the pages of level 0 into a LOW level (the kPressure / kBoth entry of row
//!       0) that is NOT read in place, that level and every level on its chain has a kReturn entry to level 0:
//!       a page a request still writes, and a page that is not read in place, fall along that chain and must
//!       come back. (A kPagePressure entry is taken only by the pages a method marked, which are its own to
//!       choose.) When that LOW level IS read in place, the matrix needs no entry back to level 0: memory
//!       pressure then takes along that chain only a page a request can take back from where it lands
//!       (StorageManager::comesBackFrom): a page whose content is final is read where it lands or where a plain
//!       copy brings it; a page a request can still write stays at level 0 while a request holds it and is
//!       dropped when nobody does. Nothing is decoded.
//!   Between two levels of the GPU group (gpu.hi, gpu.lo) the base default defines no cell (B1 to B3 never
//!   produce one) and nothing implicit moves a page there: a page moves between them only through a cell of a
//!   method, of any kind the method declares (kPressure, kPagePressure, kBoth, kReturn, kAlgorithm). A method may
//!   define any cell that has a conversion, also one that decodes a LOW page (LOW -> level 0).
class LevelTransitionMatrix
{
public:
    LevelTransitionMatrix() = default;

    //! `precisions` empty = no precision list: `labels` (one per level; level 0 is taken as HIGH) give the
    //! representation of every level, every successor is the next level and `cells` must be empty.
    LevelTransitionMatrix(std::vector<CacheTier> const& tiers, std::vector<CachePrecision> const& precisions,
        std::vector<CachePrecision> const& labels, std::vector<LevelTransitionCell> const& cells = {})
    {
        size_t const count = tiers.size();
        if (count == 0)
        {
            throw std::invalid_argument("transition matrix: no cache level");
        }
        bool const hasList = !precisions.empty();
        if (hasList)
        {
            validateLevelPrecisions(tiers, precisions); // V1
        }
        else
        {
            if (labels.size() != count)
            {
                throw std::invalid_argument("transition matrix: one precision label per cache level");
            }
            if (!cells.empty())
            {
                throw std::invalid_argument("transition_cells needs level_precisions");
            }
        }
        mNumLevels = CacheLevel{static_cast<int>(count)};
        mPrecisions = TypedVec<CacheLevel, CachePrecision>{hasList ? precisions : labels};
        mPrecisions[kHotLevel] = CachePrecision::HIGH;
        mReadInPlace = TypedVec<CacheLevel, bool>(mNumLevels, false);
        mLowGpuLevels = TypedVec<CacheLevel, bool>(mNumLevels, false);
        for (CacheLevel level{0}; level < mNumLevels; ++level)
        {
            mLowGpuLevels[level]
                = levelMemoryOf(tiers[toSizeT(level)]) == LevelMemory::GPU && mPrecisions[level] == CachePrecision::LOW;
        }
        if (hasList)
        {
            if (auto const inPlace = readInPlaceLevelOf(tiers, precisions); inPlace.has_value())
            {
                mReadInPlace[*inPlace] = true;
            }
        }

        // The pressure successor of every level: the base default (B1), or main's "next level" (M1).
        LevelSuccessors successors(mNumLevels, std::nullopt);
        if (hasList)
        {
            successors = defaultEvictionSuccessors(mPrecisions);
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
                entry.op = conversionBetween(dst == kHotLevel, mPrecisions[dst], src == kHotLevel, mPrecisions[src]);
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

    //! V6. `holds[level][life cycle index]`: whether the life cycle has slots at the level. For every level a life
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

    //! B1 to B4: the kind of a pair that has a conversion, in the base default of a precision list.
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
            // B2: a HIGH page comes back lossless. Decoding a LOW page into level 0 is a method's cell.
            return op == LevelConversion::kDecodeHigh ? TransitionKind::kReturn : TransitionKind::kForbidden;
        }
        if (op != LevelConversion::kRawCopy)
        {
            return TransitionKind::kForbidden;
        }
        if (mReadInPlace[dst])
        {
            return TransitionKind::kReturn; // B2: a LOW page is read where a plain copy brings it
        }
        // B3: main's prefetch, between two levels below the GPU.
        bool const belowGpu = levelMemoryOf(tiers[toSizeT(src)]) != LevelMemory::GPU
            && levelMemoryOf(tiers[toSizeT(dst)]) != LevelMemory::GPU;
        return belowGpu ? TransitionKind::kAlgorithm : TransitionKind::kForbidden;
    }

    //! M1, M2: the kind of a pair that has a conversion when there is no precision list: what main's manager does
    //! with its tier list.
    [[nodiscard]] static TransitionKind plainTiersKind(
        CacheLevel src, CacheLevel dst, LevelConversion op, std::optional<CacheLevel> successor) noexcept
    {
        if (dst > src)
        {
            if (successor != dst)
            {
                return TransitionKind::kAlgorithm;
            }
            return op == LevelConversion::kEncodeLow ? TransitionKind::kBoth : TransitionKind::kPressure;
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
                    throw std::invalid_argument(pair + ": the two levels hold different precisions and neither is "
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
        // V8: where memory pressure can send a page of level 0 into a LOW level, every level it can reach from
        // there returns to level 0 (a page a request still writes is never read in place). Not asked of a chain
        // that starts in a read-in-place level: only pages that are read there, or come back to where they are
        // read by the entries the matrix has, are taken along it (StorageManager::comesBackFrom).
        for (CacheLevel first{1}; first < mNumLevels; ++first)
        {
            if (mPrecisions[first] != CachePrecision::LOW || !isPressure(mEntries[index(kHotLevel, first)].kind)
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
        // V7: a low GPU level that no behaviour fills.
        for (CacheLevel dst{1}; dst < mNumLevels; ++dst)
        {
            if (!mLowGpuLevels[dst])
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
                    + " is a low-precision GPU level that nothing fills: no pressure or algorithm entry leads into "
                    + "it; configure a behaviour that defines one, or do not build the level");
            }
        }
    }

    CacheLevel mNumLevels{0};
    TypedVec<CacheLevel, CachePrecision> mPrecisions;
    TypedVec<CacheLevel, bool> mReadInPlace;
    TypedVec<CacheLevel, bool> mLowGpuLevels;
    std::vector<Transition> mEntries; // row-major: [src][dst]
    LevelSuccessors mPressureSuccessors;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mReturnTargets;
    TypedVec<CacheLevel, std::vector<CacheLevel>> mPressureTargets;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
