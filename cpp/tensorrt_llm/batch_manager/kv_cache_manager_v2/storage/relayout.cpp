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
#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

void checkDisjoint(std::vector<ByteMove> moves, bool bySource)
{
    auto key = [bySource](ByteMove const& m) { return bySource ? m.src : m.dst; };
    std::ranges::sort(moves, {}, key);
    for (size_t i = 1; i < moves.size(); ++i)
    {
        TLLM_CHECK_WITH_INFO(key(moves[i - 1]) + moves[i - 1].size <= key(moves[i]),
            "planRelayout: two moves share %s bytes", bySource ? "source" : "destination");
    }
}

//! Adjacent moves whose sources and destinations both continue each other become one.
std::vector<ByteMove> mergeRuns(std::vector<ByteMove> moves)
{
    std::ranges::sort(moves, {}, &ByteMove::src);
    std::vector<ByteMove> runs;
    for (auto const& m : moves)
    {
        if (!runs.empty() && runs.back().src + runs.back().size == m.src && runs.back().dst + runs.back().size == m.dst)
        {
            runs.back().size += m.size;
        }
        else
        {
            runs.push_back(m);
        }
    }
    return runs;
}

//! A run whose destination overlaps its own source is cut into pieces as long as its shift: a piece then
//! never overlaps itself, and the order between pieces becomes an ordinary dependency.
std::vector<ByteMove> splitSelfOverlapping(std::vector<ByteMove> const& runs)
{
    std::vector<ByteMove> out;
    for (auto const& r : runs)
    {
        size_t const shift = r.dst > r.src ? r.dst - r.src : r.src - r.dst;
        if (shift >= r.size)
        {
            out.push_back(r);
            continue;
        }
        for (size_t offset = 0; offset < r.size; offset += shift)
        {
            out.push_back(ByteMove{r.dst + offset, r.src + offset, std::min(shift, r.size - offset)});
        }
    }
    return out;
}

//! Largest piece every move can be cut into: the gcd of every size and of every address's distance from the lowest.
size_t granuleOf(std::vector<ByteMove> const& moves)
{
    if (moves.empty())
        return 0;
    MemAddress lowest = std::numeric_limits<MemAddress>::max();
    for (auto const& m : moves)
        lowest = std::min({lowest, m.src, m.dst});
    size_t g = 0;
    for (auto const& m : moves)
        g = std::gcd(std::gcd(g, m.size), std::gcd(m.src - lowest, m.dst - lowest));
    return g;
}

std::vector<ByteMove> cutInto(std::vector<ByteMove> const& moves, size_t piece)
{
    std::vector<ByteMove> out;
    for (auto const& m : moves)
    {
        for (size_t offset = 0; offset < m.size; offset += piece)
            out.push_back(ByteMove{m.dst + offset, m.src + offset, std::min(piece, m.size - offset)});
    }
    return out;
}

//! Copies of one wave that continue each other become one (pieces cut for a cycle, chunks of one run).
std::vector<ByteMove> mergeWave(std::vector<ByteMove> wave)
{
    return mergeRuns(std::move(wave));
}

} // namespace

std::vector<std::vector<ByteMove>> planRelayout(std::vector<ByteMove> moves, MemAddress staging, size_t stagingBytes)
{
    std::erase_if(moves, [](ByteMove const& m) { return m.size == 0 || m.dst == m.src; });
    checkDisjoint(moves, true);
    checkDisjoint(moves, false);
    size_t const granule = granuleOf(moves);
    std::vector<ByteMove> pending = splitSelfOverlapping(mergeRuns(std::move(moves)));
    std::vector<std::vector<ByteMove>> waves;
    bool cut = false; // whether the moves left are cut into granules
    size_t stagingUsed = 0;
    auto inStaging = [&](MemAddress a) { return stagingBytes > 0 && a >= staging && a < staging + stagingBytes; };

    while (!pending.empty())
    {
        // Y -> X when X's destination overlaps Y's source: X must wait until Y has read.
        size_t const n = pending.size();
        std::ranges::sort(pending, {}, &ByteMove::src);
        std::vector<size_t> inDegree(n, 0);
        std::vector<std::vector<size_t>> readersBefore(n); // X -> the Ys it waits for
        std::vector<std::vector<size_t>> waiters(n);       // Y -> the Xs waiting for it
        for (size_t x = 0; x < n; ++x)
        {
            MemAddress const begin = pending[x].dst;
            MemAddress const end = begin + pending[x].size;
            // Sources are disjoint and sorted, so their ends are sorted too.
            auto it = std::ranges::upper_bound(pending, begin, {}, [](ByteMove const& m) { return m.src + m.size; });
            for (; it != pending.end() && it->src < end; ++it)
            {
                auto const y = static_cast<size_t>(it - pending.begin());
                if (y == x)
                    continue;
                waiters[y].push_back(x);
                readersBefore[x].push_back(y);
                ++inDegree[x];
            }
        }

        // Kahn's algorithm, one wave per round; ties broken by source address.
        std::vector<std::uint8_t> done(n, 0);
        std::vector<size_t> ready;
        for (size_t i = 0; i < n; ++i)
        {
            if (inDegree[i] == 0)
                ready.push_back(i);
        }
        while (!ready.empty())
        {
            std::vector<ByteMove> wave;
            std::vector<size_t> next;
            for (size_t const y : ready)
            {
                wave.push_back(pending[y]);
                done[y] = 1;
                for (size_t const x : waiters[y])
                {
                    if (--inDegree[x] == 0)
                        next.push_back(x);
                }
            }
            waves.push_back(mergeWave(std::move(wave)));
            std::ranges::sort(next);
            ready = std::move(next);
        }

        std::vector<ByteMove> rest;
        std::vector<size_t> restIndex(n, n);
        for (size_t i = 0; i < n; ++i)
        {
            if (!done[i])
            {
                restIndex[i] = rest.size();
                rest.push_back(pending[i]);
            }
        }
        if (rest.empty())
            break;
        if (!cut)
        {
            // A cycle of whole runs may hide moves that are free: cut every move left into granules, so that each
            // piece waits only for the pieces it really overlaps, and look again before routing anything.
            pending = cutInto(rest, granule);
            cut = true;
            continue;
        }

        // Every move left waits for another one left, so following waits from any of them reaches a cycle.
        size_t y = n;
        for (size_t i = 0; i < n && y == n; ++i)
        {
            if (!done[i])
                y = i;
        }
        std::vector<std::uint8_t> seen(n, 0);
        while (!seen[y])
        {
            seen[y] = 1;
            auto const& before = readersBefore[y];
            auto const pred = std::ranges::find_if(before, [&](size_t p) { return !done[p]; });
            TLLM_CHECK_WITH_INFO(pred != before.end(), "planRelayout: a blocked move has nothing to wait for");
            y = *pred;
        }
        // Staging holds only routed moves still pending; once none is, it is free again.
        if (std::ranges::none_of(rest, [&](ByteMove const& m) { return inStaging(m.src); }))
            stagingUsed = 0;
        TLLM_CHECK_WITH_INFO(stagingUsed < stagingBytes,
            "planRelayout: a dependency cycle needs staging memory (%zu bytes given, %zu in use)", stagingBytes,
            stagingUsed);
        // A granule (or less) goes through staging whole; a smaller staging cannot break the cycle.
        ByteMove const routed = rest[restIndex[y]];
        TLLM_CHECK_WITH_INFO(routed.size <= stagingBytes - stagingUsed,
            "planRelayout: a dependency cycle needs %zu bytes of staging, %zu are free", routed.size,
            stagingBytes - stagingUsed);
        MemAddress const slot = staging + stagingUsed;
        stagingUsed += routed.size;
        // Read the routed piece now; its write waits like any other move.
        waves.push_back({ByteMove{slot, routed.src, routed.size}});
        rest[restIndex[y]] = ByteMove{routed.dst, slot, routed.size};
        pending = std::move(rest);
    }
    return waves;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
