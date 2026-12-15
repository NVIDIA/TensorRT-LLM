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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceToken.h"

#include "tensorrt_llm/common/tllmException.h"

#include <sys/random.h>

#include <cerrno>
#include <cstring>

namespace tensorrt_llm::executor::kv_cache::bounce
{

void fillRandom(TokenBytes& bytes)
{
    std::size_t filled = 0;
    while (filled < bytes.size())
    {
        auto const got = getrandom(bytes.data() + filled, bytes.size() - filled, /*flags=*/0);
        if (got < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            TLLM_THROW("bounce: getrandom failed: %s", std::strerror(errno));
        }
        filled += static_cast<std::size_t>(got);
    }
}

bool equalInConstantTime(TokenBytes const& lhs, TokenBytes const& rhs) noexcept
{
    unsigned difference = 0;
    for (std::size_t i = 0; i < lhs.size(); ++i)
    {
        difference |= static_cast<unsigned>(lhs[i] ^ rhs[i]);
    }
    return difference == 0;
}

} // namespace tensorrt_llm::executor::kv_cache::bounce
