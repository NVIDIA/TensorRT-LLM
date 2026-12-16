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
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fdExchange.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! A VRAM region registered with the agent on this device: the local side of a copy. A copy in flight holds a
//! reference to it, and its deregistration waits until those references are gone.
struct LocalRegion
{
    std::uint64_t base{0};
    std::uint64_t size{0};
    //! Registrations of exactly [base, base + size) not yet deregistered.
    std::uint32_t registrations{1};
    //! What peers map, when the region is exportable.
    std::optional<ExportedRegion> exported;
};

//! The registered VRAM of this agent. It holds the local side of each copy, the export that peers map, and the handle
//! server for the POSIX_FD handles of that export.
class LocalMemory
{
public:
    LocalMemory(std::shared_ptr<DeviceContext> device, ExportHeader header, bool fabricExportable,
        bool posixFdExportable, std::string agentName);
    //! Stops the handle server before the regions it exports go away.
    ~LocalMemory();
    LocalMemory(LocalMemory const&) = delete;
    LocalMemory& operator=(LocalMemory const&) = delete;

    //! Add the VRAM descriptors of `descs` that belong to this device as local regions, and export the ones backed by
    //! shareable VMM allocations. Other descriptors are ignored.
    void add(RegisterDescs const& descs);

    //! Remove the VRAM descriptors of `descs` from the local regions and the export, then wait up to `timeout` for the
    //! copies that use them. Returns false when that wait timed out.
    [[nodiscard]] bool remove(RegisterDescs const& descs, std::chrono::milliseconds timeout);

    //! The encoded export; empty when no region is exportable.
    [[nodiscard]] std::string exportBlob() const;

    //! For each descriptor of `descs`, find the local region that contains it and pin it. `regionOfDesc[i]` is the
    //! region of descriptor i (nullptr for zero-length descriptors). Returns false, with nothing pinned, when a
    //! descriptor lies in no single local region.
    [[nodiscard]] bool pinLocal(std::vector<MemoryDesc> const& descs,
        std::vector<std::shared_ptr<LocalRegion const>>& pins, std::vector<LocalRegion const*>& regionOfDesc) const;

    //! Stop the handle server for good: peers can no longer import the POSIX_FD regions of this agent.
    void stopServingHandles();

private:
    using Key = std::pair<std::uint64_t, std::uint64_t>;

    //! The exportable description of [base, base + size), or nullopt with `reason` set.
    [[nodiscard]] std::optional<ExportedRegion> probeRegion(
        std::uint64_t base, std::uint64_t size, std::string& reason) const;
    //! Check one chunk of a region and add what its export needs. The first chunk decides `type`: FABRIC when it can
    //! export a FABRIC handle, else POSIX_FD. Every later chunk must allow it. Returns why the chunk cannot be
    //! exported, or an empty string.
    [[nodiscard]] std::string probeChunk(
        CUmemGenericAllocationHandle handle, bool first, HandleType& type, ExportedChunk& chunk) const;
    //! Start the handle server on first use. True while it runs; false once it failed to start or was stopped.
    [[nodiscard]] bool ensureHandleServer();
    //! FdExporter of the handle server: export POSIX file descriptors of chunks of a POSIX_FD region.
    [[nodiscard]] bool exportFds(std::uint64_t regionBase, std::uint64_t epoch, std::uint32_t first,
        std::uint32_t count, std::vector<int>& fds, std::string& error) const;
    void rebuildExportLocked();

    std::shared_ptr<DeviceContext> mDevice;
    ExportHeader mHeader;
    bool mFabricExportable;
    bool mPosixFdExportable;
    std::string mAgentName;

    std::mutex mHandleServerMutex;
    bool mHandleServerTried{false};
    std::unique_ptr<HandleServer> mHandleServer;

    mutable std::shared_mutex mMutex;
    std::map<Key, std::shared_ptr<LocalRegion>> mRegions;
    std::string mExportBlob;
};

//! A new registration epoch. It is process-wide, so regions of different agents in one process never share one.
[[nodiscard]] std::uint64_t nextRegistrationEpoch() noexcept;

} // namespace tensorrt_llm::executor::kv_cache::direct
