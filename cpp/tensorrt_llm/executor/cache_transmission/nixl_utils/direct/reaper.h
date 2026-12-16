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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/regionMapping.h"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Work submitted to a stream whose completion must be proven before its resources are released.
class PendingCompletion
{
public:
    enum class Progress
    {
        //! Not proven complete yet.
        kPending,
        //! Proven complete; the resources are released.
        kProven,
        //! Completion can never be proven (for example after a CUDA sticky error); the resources stay held.
        kUnprovable,
    };

    virtual ~PendingCompletion() = default;

    //! Thread-safe. Blocks only when `mayBlock` is true (on the reaper thread, to drain a stream).
    virtual Progress poll(bool mayBlock) = 0;
};

//! The background thread that owns every teardown that must wait for the GPU:
//! - it watches every submitted copy and releases its pins as soon as its completion is proven, so a status that
//!   the caller keeps does not hold mappings;
//! - it unmaps a mapping once its last reference is gone. While the thread runs, the unmap happens on the reaper
//!   thread; after stop(), it happens on the thread that drops the last reference.
class Reaper : public std::enable_shared_from_this<Reaper>
{
public:
    //! Start the thread. While copies are in flight, it polls them every `pollInterval`.
    [[nodiscard]] static std::shared_ptr<Reaper> start(std::chrono::milliseconds pollInterval);

    ~Reaper();
    Reaper(Reaper const&) = delete;
    Reaper& operator=(Reaper const&) = delete;

    //! Take ownership of a new mapping. When the returned pointer and all its copies are gone, the reaper thread
    //! destroys it, which unmaps it.
    [[nodiscard]] std::shared_ptr<RegionMapping> track(std::unique_ptr<RegionMapping> mapping);

    //! Poll `completion` until it is proven complete (or can never be).
    void watch(std::shared_ptr<PendingCompletion> completion);

    //! Retired mappings that are not unmapped yet.
    [[nodiscard]] std::size_t pendingUnmaps() const;

    //! Block until every watched completion is proven, at most until `deadline`. False on timeout or when a
    //! completion can never be proven.
    [[nodiscard]] bool waitAllProven(std::chrono::steady_clock::time_point deadline);

    //! Stop the thread and unmap the mappings that are already unreferenced. A mapping that a completion still pins
    //! is never unmapped: an unproven completion leaks its pins. Idempotent.
    void stop();

private:
    explicit Reaper(std::chrono::milliseconds pollInterval);
    void run();
    void onUnreferenced(RegionMapping* mapping);
    void destroy(RegionMapping* mapping);

    std::chrono::milliseconds mPollInterval;

    mutable std::mutex mMutex;
    std::condition_variable mWake;
    std::condition_variable mChanged;
    bool mStopping{false};
    bool mStopped{false};
    //! A completion was added since the thread last looked.
    bool mWatchedAdded{false};
    std::unordered_set<RegionMapping*> mLive;
    std::vector<RegionMapping*> mUnreferenced;
    std::vector<std::shared_ptr<PendingCompletion>> mWatched;
    std::size_t mUnprovable{0};
    std::thread mThread;
};

} // namespace tensorrt_llm::executor::kv_cache::direct
