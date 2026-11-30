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

#include "kv_cache_manager_v2/storage/relayout.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace kv = tensorrt_llm::batch_manager::kv_cache_manager_v2;

namespace
{

bool overlaps(kv::MemAddress a, size_t an, kv::MemAddress b, size_t bn)
{
    return a < b + bn && b < a + an;
}

//! Run a plan on host memory: each wave reads a snapshot taken at its start (its copies run together), after
//! checking that its copies touch disjoint memory. Returns the memory afterwards.
//! `base` is the address the plan's offsets are relative to (the original buffer, not this copy).
std::vector<uint8_t> execute(
    std::vector<uint8_t> mem, kv::MemAddress base, std::vector<std::vector<kv::ByteMove>> const& waves)
{
    for (auto const& wave : waves)
    {
        for (size_t i = 0; i < wave.size(); ++i)
        {
            for (size_t j = 0; j < wave.size(); ++j)
            {
                if (i == j)
                    continue;
                EXPECT_FALSE(overlaps(wave[i].dst, wave[i].size, wave[j].src, wave[j].size))
                    << "a wave writes what another copy of it reads";
                EXPECT_FALSE(overlaps(wave[i].dst, wave[i].size, wave[j].dst, wave[j].size))
                    << "two copies of a wave write the same bytes";
            }
            EXPECT_FALSE(overlaps(wave[i].dst, wave[i].size, wave[i].src, wave[i].size)) << "a copy overlaps itself";
        }
        std::vector<uint8_t> const snapshot = mem;
        for (auto const& m : wave)
        {
            EXPECT_GE(m.src, base);
            EXPECT_LE(m.src + m.size, base + mem.size());
            EXPECT_GE(m.dst, base);
            EXPECT_LE(m.dst + m.size, base + mem.size());
            std::copy_n(snapshot.begin() + static_cast<std::ptrdiff_t>(m.src - base), m.size,
                mem.begin() + static_cast<std::ptrdiff_t>(m.dst - base));
        }
    }
    return mem;
}

//! Plan and run `moves` (offsets into a buffer of `bytes` bytes, the last `stagingBytes` of it staging) and check
//! that every destination holds its source's original bytes.
size_t check(std::vector<kv::ByteMove> moves, size_t bytes, size_t stagingBytes, uint32_t seed)
{
    std::vector<uint8_t> mem(bytes + stagingBytes);
    std::mt19937 rng(seed);
    for (auto& b : mem)
        b = static_cast<uint8_t>(rng());
    auto const base = reinterpret_cast<kv::MemAddress>(mem.data());
    for (auto& m : moves)
    {
        m.dst += base;
        m.src += base;
    }
    auto const waves = kv::planRelayout(moves, base + bytes, stagingBytes);
    auto const after = execute(mem, base, waves);
    for (auto const& m : moves)
    {
        for (size_t k = 0; k < m.size; ++k)
        {
            EXPECT_EQ(after[m.dst - base + k], mem[m.src - base + k]) << "byte " << k << " of a move";
            if (after[m.dst - base + k] != mem[m.src - base + k])
                return waves.size();
        }
    }
    return waves.size();
}

//! A random permutation of `k` of `cells` cells (cycles and chains) of `cell` bytes.
std::vector<kv::ByteMove> randomCellPermutation(size_t cells, size_t k, size_t cell, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::vector<size_t> all(cells);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<size_t> src(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k));
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<size_t> dst(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k));
    std::vector<kv::ByteMove> moves;
    for (size_t i = 0; i < k; ++i)
        moves.push_back(kv::ByteMove{dst[i] * cell, src[i] * cell, cell});
    return moves;
}

} // namespace

TEST(RelayoutTest, EmptyAndIdentity)
{
    EXPECT_TRUE(kv::planRelayout({}).empty());
    EXPECT_TRUE(kv::planRelayout({kv::ByteMove{64, 64, 16}, kv::ByteMove{0, 0, 0}}).empty());
}

TEST(RelayoutTest, DisjointMovesTakeOneWave)
{
    std::vector<kv::ByteMove> moves{{1000, 0, 100}, {2000, 100, 100}, {3000, 200, 50}};
    EXPECT_EQ(check(moves, 4096, 0, 1), 1U);
}

TEST(RelayoutTest, ChainRunsInOrder)
{
    // a -> b -> c -> free: the copy into a's old place must wait for a to be read, and so on.
    std::vector<kv::ByteMove> moves{{100, 0, 100}, {200, 100, 100}, {300, 200, 100}};
    // Merged into one run overlapping itself, then cut at its shift of 100 bytes: three waves.
    EXPECT_EQ(check(moves, 512, 0, 2), 3U);
}

TEST(RelayoutTest, SelfOverlappingShiftUpAndDown)
{
    check({{48, 0, 1000}}, 2048, 0, 3);   // up by 48
    check({{0, 48, 1000}}, 2048, 0, 4);   // down by 48
    check({{1, 0, 1000}}, 2048, 0, 5);    // up by one byte
    check({{999, 0, 1000}}, 4096, 0, 6);  // up by almost its length
}

TEST(RelayoutTest, SwapNeedsStaging)
{
    std::vector<kv::ByteMove> swap{{0, 100, 100}, {100, 0, 100}};
    EXPECT_THROW(static_cast<void>(kv::planRelayout(swap)), std::exception);
    check(swap, 256, 100, 7);
    // A granule of the swap is 100 bytes (the gcd of sizes and offsets): less staging cannot break the cycle.
    EXPECT_THROW(static_cast<void>(kv::planRelayout(swap, 1000, 30)), std::exception);
    // Moves of 100 bytes at 50-byte offsets: granule 50, so 50 bytes of staging do.
    check({{0, 150, 100}, {150, 0, 100}}, 256, 50, 8);
}

TEST(RelayoutTest, RandomCellPermutations)
{
    for (uint32_t seed = 0; seed < 200; ++seed)
    {
        size_t const cells = 4 + seed % 61;
        size_t const k = 1 + seed % cells;
        size_t const cell = 1 + seed % 17;
        check(randomCellPermutation(cells, k, cell, seed), cells * cell, 3 * cell, seed);
    }
}

TEST(RelayoutTest, LaneRelayout)
{
    // A group of `lanes` lanes, `c` slots each, at `begin`, re-laid out to `c2` slots at `begin2`: slot s of lane p
    // moves from begin + p * (c + gap) + s to begin2 + p * (c2 + gap2) + s'. Occupied slots are a random subset,
    // and a few move to another slot id (s' != s), as a shrink would.
    std::mt19937 rng(11);
    for (int trial = 0; trial < 60; ++trial)
    {
        size_t const slot = 1 + rng() % 8;
        size_t const lanes = 1 + rng() % 9;
        size_t const c = 8 + rng() % 40;
        size_t const c2 = std::max<size_t>(4, c + rng() % 21) - std::min<size_t>(10, c - 4);
        size_t const gap = rng() % 3;
        size_t const gap2 = rng() % 3;
        size_t const begin = rng() % 50;
        size_t const begin2 = rng() % 50;
        size_t const total = std::max(begin + lanes * (c + gap), begin2 + lanes * (c2 + gap2)) + 8;
        std::vector<size_t> ids(c);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        size_t const occupied = std::min(c2, 1 + rng() % c);
        // Occupied ids below c2 keep their id; the others take free ids below c2.
        std::vector<size_t> used(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(occupied));
        std::vector<uint8_t> taken(c2, 0);
        for (size_t s : used)
            if (s < c2)
                taken[s] = 1;
        std::vector<kv::ByteMove> moves;
        size_t freeId = 0;
        for (size_t s : used)
        {
            size_t target = s;
            if (s >= c2)
            {
                while (taken[freeId])
                    ++freeId;
                target = freeId;
                taken[freeId] = 1;
            }
            for (size_t p = 0; p < lanes; ++p)
            {
                moves.push_back(kv::ByteMove{(begin2 + p * (c2 + gap2) + target) * slot,
                    (begin + p * (c + gap) + s) * slot, slot});
            }
        }
        check(moves, total * slot, 4 * slot, 100 + static_cast<uint32_t>(trial));
    }
}
