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

#include "tensorrt_llm/common/assert.h"

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Both defined in common.cpp, gDebug first (one translation unit, so in that order). Declared here as well as in
// common.h because typedIndex.h and sharedPtr.h, which common.h itself includes, use the macros below.
extern bool const gDebug;
//! TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES=1 (read once at load): trim per-page host work on the paths that create or
//! drop many pages in one call -- a long prompt's admission resize, close -- and on every resize that changes the
//! block count. Host bookkeeping only: the same slots, page indices, events, orderings and debug checks.
extern bool const gFastPages;

//! Whether the debug checks on per-page paths run. The value is DebugConfig::isCheckDebugEnabled() either way
//! (TLLM_DEBUG_MODE, read once); with gFastPages it comes from gDebug, a plain load, instead of an out-of-line call
//! (through the PLT, with a static-init guard) per check -- about a tenth of an admission resize or close.
inline bool hotDebugChecks() noexcept
{
    return gFastPages ? gDebug : ::tensorrt_llm::DebugConfig::isCheckDebugEnabled();
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2

//! TLLM_CHECK_DEBUG / TLLM_CHECK_DEBUG_WITH_INFO for per-page paths (see hotDebugChecks()).
#define KVCM2_HOT_CHECK_DEBUG(val)                                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        if (TLLM_UNLIKELY(::tensorrt_llm::batch_manager::kv_cache_manager_v2::hotDebugChecks()))                       \
        {                                                                                                              \
            TLLM_CHECK(val);                                                                                           \
        }                                                                                                              \
    } while (0)

#define KVCM2_HOT_CHECK_DEBUG_WITH_INFO(val, info, ...)                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (TLLM_UNLIKELY(::tensorrt_llm::batch_manager::kv_cache_manager_v2::hotDebugChecks()))                       \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(val, info, ##__VA_ARGS__);                                                            \
        }                                                                                                              \
    } while (0)
