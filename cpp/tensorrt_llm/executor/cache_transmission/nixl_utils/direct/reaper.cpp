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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/reaper.h"

#include <algorithm>

namespace tensorrt_llm::executor::kv_cache::direct
{

std::shared_ptr<Reaper> Reaper::start(std::chrono::milliseconds pollInterval)
{
    std::shared_ptr<Reaper> reaper(new Reaper(pollInterval));
    reaper->mThread = std::thread([raw = reaper.get()] { raw->run(); });
    return reaper;
}

Reaper::Reaper(std::chrono::milliseconds pollInterval)
    : mPollInterval{pollInterval}
{
}

Reaper::~Reaper()
{
    stop();
}

std::shared_ptr<RegionMapping> Reaper::track(std::unique_ptr<RegionMapping> mapping)
{
    RegionMapping* raw = mapping.get();
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mLive.insert(raw);
    }
    std::weak_ptr<Reaper> weak = weak_from_this();
    std::shared_ptr<RegionMapping> tracked(mapping.release(),
        [weak](RegionMapping* unreferenced)
        {
            if (auto reaper = weak.lock())
            {
                reaper->onUnreferenced(unreferenced);
                return;
            }
            // The reaper is gone (final teardown): nothing references the mapping, so no copy uses it.
            delete unreferenced;
        });
    return tracked;
}

void Reaper::onUnreferenced(RegionMapping* mapping)
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mStopped)
        {
            mUnreferenced.push_back(mapping);
            mWake.notify_one();
            return;
        }
    }
    // After stop no thread is left; an unreferenced mapping has no copy in flight, so it is safe to unmap here.
    destroy(mapping);
}

void Reaper::destroy(RegionMapping* mapping)
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mLive.erase(mapping);
    }
    // The destructor unmaps.
    delete mapping;
}

void Reaper::watch(std::shared_ptr<PendingCompletion> completion)
{
    std::lock_guard<std::mutex> lock(mMutex);
    mWatched.push_back(std::move(completion));
    mWatchedAdded = true;
    mWake.notify_one();
}

std::size_t Reaper::pendingUnmaps() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return static_cast<std::size_t>(
        std::count_if(mLive.begin(), mLive.end(), [](RegionMapping const* mapping) { return mapping->retired(); }));
}

bool Reaper::waitAllProven(std::chrono::steady_clock::time_point deadline)
{
    std::unique_lock<std::mutex> lock(mMutex);
    while (!mWatched.empty() && mUnprovable == 0 && !mStopped)
    {
        if (mChanged.wait_until(lock, deadline) == std::cv_status::timeout)
        {
            break;
        }
    }
    return mWatched.empty() && mUnprovable == 0;
}

void Reaper::stop()
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mStopping)
        {
            return;
        }
        mStopping = true;
        mWake.notify_one();
    }
    if (mThread.joinable())
    {
        mThread.join();
    }
    std::vector<RegionMapping*> unreferenced;
    std::vector<std::shared_ptr<PendingCompletion>> watched;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mStopped = true;
        unreferenced.swap(mUnreferenced);
        watched.swap(mWatched);
    }
    for (auto& completion : watched)
    {
        (void) completion->poll(/*mayBlock=*/false);
    }
    for (RegionMapping* mapping : unreferenced)
    {
        destroy(mapping);
    }
    mChanged.notify_all();
}

void Reaper::run()
{
    std::vector<RegionMapping*> unreferenced;
    std::vector<std::shared_ptr<PendingCompletion>> watched;
    std::unordered_set<PendingCompletion*> finished;
    while (true)
    {
        {
            std::unique_lock<std::mutex> lock(mMutex);
            auto const woken = [this] { return mStopping || mWatchedAdded || !mUnreferenced.empty(); };
            if (mWatched.empty())
            {
                mWake.wait(lock, woken);
            }
            else
            {
                mWake.wait_for(lock, mPollInterval, woken);
            }
            mWatchedAdded = false;
            if (mStopping)
            {
                return;
            }
            unreferenced.swap(mUnreferenced);
            // Completions stay in mWatched while they are polled, so waitAllProven never sees them missing.
            watched = mWatched;
        }
        for (RegionMapping* mapping : unreferenced)
        {
            destroy(mapping);
        }
        unreferenced.clear();

        std::size_t unprovable = 0;
        for (auto const& completion : watched)
        {
            auto const progress = completion->poll(/*mayBlock=*/true);
            if (progress != PendingCompletion::Progress::kPending)
            {
                finished.insert(completion.get());
                unprovable += progress == PendingCompletion::Progress::kUnprovable ? 1 : 0;
            }
        }
        if (!finished.empty())
        {
            std::vector<std::shared_ptr<PendingCompletion>> released;
            {
                std::lock_guard<std::mutex> lock(mMutex);
                auto const kept = std::partition(mWatched.begin(), mWatched.end(),
                    [&finished](std::shared_ptr<PendingCompletion> const& completion)
                    { return finished.count(completion.get()) == 0; });
                released.assign(std::make_move_iterator(kept), std::make_move_iterator(mWatched.end()));
                mWatched.erase(kept, mWatched.end());
                mUnprovable += unprovable;
            }
            finished.clear();
            // The last references (and with them the pins) go away outside the lock.
            released.clear();
            mChanged.notify_all();
        }
        watched.clear();
    }
}

} // namespace tensorrt_llm::executor::kv_cache::direct
