/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/runtime/utils/pgUtils.h"
#include "tensorrt_llm/common/logger.h"

namespace tensorrt_llm::pg_utils
{

c10::intrusive_ptr<c10d::ProcessGroup> pg_world;
c10::intrusive_ptr<c10d::ProcessGroup> pg_local;
std::unordered_set<int> pg_local_world_ranks;

c10::intrusive_ptr<c10d::ProcessGroup> get_world_pg()
{
    return pg_world;
}

c10::intrusive_ptr<c10d::ProcessGroup> get_local_pg()
{
    return pg_local;
}

std::unordered_set<int> const& get_local_world_ranks()
{
    return pg_local_world_ranks;
}

void init_pg(c10::intrusive_ptr<c10d::ProcessGroup> const& process_group_world,
    c10::intrusive_ptr<c10d::ProcessGroup> const& process_group_local, std::vector<int> local_world_ranks)
{
    TLLM_CHECK_WITH_INFO(process_group_world != nullptr, "World process group cannot be null");
    int const worldRank = process_group_world->getRank();
    TLLM_CHECK_WITH_INFO(process_group_local == nullptr || !local_world_ranks.empty(),
        "init_pg requires non-empty local_world_ranks when a local process group is supplied");
    std::unordered_set<int> newLocalWorldRanks(local_world_ranks.begin(), local_world_ranks.end());
    TLLM_CHECK_WITH_INFO(newLocalWorldRanks.empty() || newLocalWorldRanks.count(worldRank) > 0,
        "local_world_ranks must contain the current world rank");
    TLLM_CHECK_WITH_INFO(process_group_local == nullptr
            || newLocalWorldRanks.size() == static_cast<size_t>(process_group_local->getSize()),
        "local_world_ranks size must match local process group size");
    TLLM_LOG_DEBUG(worldRank, "Init process group on rank %d", worldRank);
    pg_world = process_group_world;
    pg_local = process_group_local;
    pg_local_world_ranks = std::move(newLocalWorldRanks);
}

void shutdown_pg()
{
    pg_world.reset();
    pg_local.reset();
    pg_local_world_ranks.clear();
}

} // namespace tensorrt_llm::pg_utils
