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

#include <algorithm>
#include <cstdint>
#include <limits>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Whether [address, address + length) lies in [base, base + size). No sum in the check can overflow.
[[nodiscard]] constexpr bool rangeContains(
    std::uint64_t base, std::uint64_t size, std::uint64_t address, std::uint64_t length) noexcept
{
    return address >= base && address - base <= size && length <= size - (address - base);
}

//! The entry of `ranges` that contains [address, address + length), or end(). `ranges` is a map keyed by
//! (base, size). The search walks back from the nearest range that starts at or below the address. Usually that range
//! contains it; only a miss or nested registrations walk further.
template <typename Map>
[[nodiscard]] typename Map::const_iterator findContaining(
    Map const& ranges, std::uint64_t address, std::uint64_t length)
{
    auto it = ranges.upper_bound(typename Map::key_type{address, std::numeric_limits<std::uint64_t>::max()});
    while (it != ranges.begin())
    {
        --it;
        if (rangeContains(it->first.first, it->first.second, address, length))
        {
            return it;
        }
    }
    return ranges.end();
}

//! Append `pin` unless `pins` holds it already. A request touches few regions, so a linear search is enough.
template <typename Pins, typename Pin>
void addPinOnce(Pins& pins, Pin const& pin)
{
    if (std::none_of(pins.begin(), pins.end(), [&pin](auto const& held) { return held == pin; }))
    {
        pins.push_back(pin);
    }
}

} // namespace tensorrt_llm::executor::kv_cache::direct
