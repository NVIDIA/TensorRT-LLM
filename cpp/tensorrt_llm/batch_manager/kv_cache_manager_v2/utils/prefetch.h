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

#include <cstddef>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Prefetch the cache line(s) covering `bytes` bytes at `p` for reading (no-op for nullptr).
inline void prefetchObject(void const* p, size_t bytes = 64) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    if (p == nullptr)
    {
        return;
    }
    auto const* c = static_cast<char const*>(p);
    for (size_t off = 0; off < bytes; off += 64)
    {
        __builtin_prefetch(c + off, 0, 3);
    }
#else
    (void) p;
    (void) bytes;
#endif
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
