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

#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/utils/hotCheck.h"
#include "tensorrt_llm/common/assert.h"

#include <cstdlib>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

bool const gDebug = tensorrt_llm::DebugConfig::isCheckDebugEnabled();

// After gDebug in this translation unit, so hotDebugChecks() never reads gDebug before it is set: before this
// initializer runs gFastPages is false and the checks ask DebugConfig directly.
bool const gFastPages = []()
{
    // Default on; TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES=0 turns it off.
    char const* value = std::getenv("TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES");
    return value == nullptr || !(value[0] == '0' && value[1] == '\0');
}();

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
