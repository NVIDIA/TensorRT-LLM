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

#include <cassert>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <optional>
#include <system_error>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2::detail
{

//! An invalid value returns nullopt. Zero means every worker can write, so the pool need not count writers.
[[nodiscard]] inline std::optional<size_t> parseDiskWriterLimit(char const* value, size_t numThreads) noexcept
{
    if (value == nullptr || *value == '\0')
    {
        return 0;
    }
    size_t limit = 0;
    auto const* end = value + std::strlen(value);
    auto const result = std::from_chars(value, end, limit);
    if (result.ec != std::errc{} || result.ptr != end)
    {
        return std::nullopt;
    }
    return limit < numThreads ? limit : 0;
}

//! The pool mutex protects queue selection and writer accounting together.
class DiskIoScheduler
{
public:
    explicit DiskIoScheduler(size_t maxWriters = 0) noexcept
        : mMaxWriters(maxWriters)
    {
    }

    [[nodiscard]] bool canStartWrite() const noexcept
    {
        return mMaxWriters == 0 || mActiveWriters < mMaxWriters;
    }

    //! Reserve the next piece, or return null if no queue can run. The caller removes the piece under the same lock.
    template <typename Queue>
    [[nodiscard]] Queue* nextQueue(Queue& reads, Queue& writes, Queue& background,
        std::chrono::steady_clock::time_point now, std::chrono::steady_clock::duration backgroundDelay) noexcept
    {
        bool const readsWaiting = !reads.empty();
        if (canStartWrite() && (!readsWaiting || !mServedAgedPiece))
        {
            auto const reserve = [this, readsWaiting](Queue& queue)
            {
                if (mMaxWriters != 0)
                {
                    ++mActiveWriters;
                }
                // After an aged write jumps ahead of waiting reads, give the next turn to a read.
                mServedAgedPiece = readsWaiting;
                return &queue;
            };
            // Required writes free host slots for restores, so they age sooner than write-through copies.
            if (!writes.empty() && now - writes.front().queued >= kRequiredWriteMaxWait)
            {
                return reserve(writes);
            }
            bool const backgroundReady = !background.empty() && now - background.front().queued >= backgroundDelay;
            if (backgroundReady && now - background.front().queued >= kBackgroundWriteMaxWait)
            {
                return reserve(background);
            }
            if (!readsWaiting)
            {
                if (!writes.empty())
                {
                    return reserve(writes);
                }
                return backgroundReady ? reserve(background) : nullptr;
            }
        }
        mServedAgedPiece = false;
        return readsWaiting ? &reads : nullptr;
    }

    //! Return true if a waiting writer can use the released slot, even if the piece failed or was skipped.
    [[nodiscard]] bool complete(bool isRead) noexcept
    {
        if (mMaxWriters == 0 || isRead)
        {
            return false;
        }
        assert(mActiveWriters > 0);
        --mActiveWriters;
        return true;
    }

private:
    static constexpr auto kRequiredWriteMaxWait = std::chrono::milliseconds(10);
    static constexpr auto kBackgroundWriteMaxWait = std::chrono::milliseconds(100);

    size_t mMaxWriters;
    size_t mActiveWriters = 0;
    bool mServedAgedPiece = false;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2::detail
