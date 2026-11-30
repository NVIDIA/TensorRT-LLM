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

#include "kv_cache_manager_v2/common.h"

#include <cstddef>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! One copy of `size` bytes from `src` to `dst`.
struct ByteMove
{
    MemAddress dst = 0;
    MemAddress src = 0;
    size_t size = 0;

    bool operator==(ByteMove const&) const = default;
};

//! Order a set of moves within one memory so that every source is read before anything overwrites it.
//!
//! Sources must be pairwise disjoint, and so must destinations (each byte is read once and written once); a
//! destination may overlap any source, its own included. The result is a list of waves. The copies of a wave
//! touch pairwise disjoint memory, read only bytes no copy of a later wave writes before them, and may run
//! together; waves must run in order (for example one after another on one stream).
//!
//! Moves are merged into runs. A run that overlaps itself is split into pieces as long as its shift, so a short
//! shift of a long run takes many waves. When only cycles are left, the moves left are cut into granules (the gcd
//! of every size and address offset: the slot size for slot-aligned moves) and one granule at a time is routed
//! through `[staging, staging + stagingBytes)`, which must be disjoint from every move and hold a granule; with less
//! staging a cycle throws. Copies of one wave that continue each other are merged again.
//! The plan depends only on its input, never on timing, so every TP rank derives the same one.
[[nodiscard]] std::vector<std::vector<ByteMove>> planRelayout(
    std::vector<ByteMove> moves, MemAddress staging = 0, size_t stagingBytes = 0);

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
