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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/cudaDriverOps.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! The mapping in this process of one region that a peer exported. It is one VA reservation with every chunk of the
//! region mapped read-write for the local device. The reaper manages its lifetime (see reaper.h): it is destroyed only
//! after the last reference is gone. A copy that can still use it keeps a reference, which is leaked when the copy is
//! never proven complete.
class RegionMapping
{
public:
    RegionMapping(std::shared_ptr<DeviceContext> device, std::uint64_t remoteStart, std::uint64_t length,
        CUdeviceptr localBase, std::size_t chunks);

    //! Unmaps every chunk and frees the VA reservation.
    ~RegionMapping();
    RegionMapping(RegionMapping const&) = delete;
    RegionMapping& operator=(RegionMapping const&) = delete;

    //! Bytes mapped (from the first chunk start to the last chunk end).
    [[nodiscard]] std::uint64_t length() const noexcept
    {
        return mLength;
    }

    [[nodiscard]] std::size_t chunks() const noexcept
    {
        return mChunks;
    }

    //! Local address of `remoteAddress`, which must lie in the mapped range of the remote chunks.
    [[nodiscard]] std::uint64_t translate(std::uint64_t remoteAddress) const noexcept
    {
        return static_cast<std::uint64_t>(mLocalBase) + (remoteAddress - mRemoteStart);
    }

    //! The mapping left the peer table; once unreferenced it is unmapped.
    void markRetired() noexcept
    {
        mRetired.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool retired() const noexcept
    {
        return mRetired.load(std::memory_order_acquire);
    }

private:
    std::shared_ptr<DeviceContext> mDevice;
    //! Remote address of the first mapped chunk.
    std::uint64_t mRemoteStart;
    std::uint64_t mLength;
    CUdeviceptr mLocalBase;
    std::size_t mChunks;
    std::atomic<bool> mRetired{false};
};

//! What importRegion needs besides the region itself.
struct ImportContext
{
    std::shared_ptr<DeviceContext> device;
    //! Polled between chunks; true stops the import.
    std::function<bool()> cancelled;
    //! Called between batches of chunks; blocks while the agent loads a peer through NIXL.
    std::function<void()> yieldToRemoteLoads;
    //! Bound on each POSIX_FD fetch from the handle server of the peer.
    std::chrono::milliseconds fdFetchTimeout;
};

//! Why a peer or one of its regions cannot be mapped.
struct ImportFailure
{
    //! The stats key: a CUDA error name (for example "CUDA_ERROR_NOT_PERMITTED") or a short name (for example
    //! "uds_connect_failed").
    std::string key;
    //! What failed, for the log.
    std::string detail;
};

struct ImportOutcome
{
    //! Set on success.
    std::unique_ptr<RegionMapping> mapping;
    bool cancelled{false};
    //! Set when the import neither succeeded nor was cancelled.
    ImportFailure failure;
    double milliseconds{0.0};
};

//! Import and map every chunk of `region`. The first chunk is imported first, so a peer this process cannot map
//! (another IMEX channel: CUDA_ERROR_NOT_PERMITTED) fails before any other work. Mapping is all or nothing: on
//! failure or cancellation, everything done so far is undone. Call it only on a background thread.
[[nodiscard]] ImportOutcome importRegion(
    ImportContext const& context, ExportHeader const& header, ExportedRegion const& region);

} // namespace tensorrt_llm::executor::kv_cache::direct
