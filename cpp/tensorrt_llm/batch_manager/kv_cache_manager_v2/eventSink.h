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
#include "kv_cache_manager_v2/lifeCycleRegistry.h"

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

struct Block;
class LifeCycleRegistry;

// Boundary between the cache implementation and the native event manager.
class EventSink
{
public:
    virtual ~EventSink() = default;

    //! Whether blocks should retain the latest digest token in their prefix for event decoding.
    virtual bool needsTokenDigestContext() const
    {
        return false;
    }

    //! Called once by the owning KvCacheManager with its life cycle registry, before any block is
    //! announced. Sinks derive what each life cycle caches from it (attention, sliding-window
    //! attention, recurrent state) instead of being told by the caller.
    virtual void declareLifeCycles(LifeCycleRegistry const&) {}

    //! Whether recurrent-state (SSM) snapshots are announced as checkpoints through
    //! addStoredLifeCycle. Off by default: the default event stream never mentions them.
    virtual bool publishesRecurrentCheckpoints() const
    {
        return false;
    }

    virtual void addStoredBlock(Block const& block) = 0;
    //! A page of `lifeCycle` became part of an already announced block: the cache installed it, or a
    //! withdrawn page of the target life cycle came back. For recurrent-state life cycles this is
    //! called once per installed snapshot page, so a sink may count per-snapshot statistics here.
    //! addStoredBlock() is not an install: a block announced with pages already attached (adopted
    //! from a partial block, re-attached after being orphaned, restored after a target-page
    //! withdrawal) carries pages that were counted when they were installed.
    virtual void addStoredLifeCycle(Block const& block, LifeCycleId lifeCycle) = 0;
    virtual void addRemovedBlock(Digest const& blockKey) = 0;
    virtual void addRemovedLifeCycle(Digest const& blockKey, LifeCycleId lifeCycle) = 0;
    virtual void addCacheLevelUpdated(
        Digest const& blockKey, CacheLevel oldLevel, CacheLevel newLevel, LifeCycleId lifeCycle)
        = 0;

    //! Protocols that expose retention metadata receive native page priority changes.
    virtual void addPriorityUpdated(Digest const&, Priority, Priority, LifeCycleId) {}

    //! Notify streaming consumers after the complete reuse tree has been cleared.
    virtual void addAllBlocksCleared() {}
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
