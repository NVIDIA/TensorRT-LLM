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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/localMemory.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/addressRanges.h"

#include <unistd.h>

#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

namespace tensorrt_llm::executor::kv_cache::direct
{

std::uint64_t nextRegistrationEpoch() noexcept
{
    static std::atomic<std::uint64_t> sEpoch{0};
    return sEpoch.fetch_add(1, std::memory_order_relaxed) + 1;
}

LocalMemory::LocalMemory(std::shared_ptr<DeviceContext> device, ExportHeader header, bool fabricExportable,
    bool posixFdExportable, std::string agentName)
    : mDevice{std::move(device)}
    , mHeader{std::move(header)}
    , mFabricExportable{fabricExportable}
    , mPosixFdExportable{posixFdExportable}
    , mAgentName{std::move(agentName)}
{
}

LocalMemory::~LocalMemory()
{
    stopServingHandles();
}

bool LocalMemory::ensureHandleServer()
{
    std::lock_guard<std::mutex> lock(mHandleServerMutex);
    if (mHandleServerTried)
    {
        return mHandleServer != nullptr;
    }
    mHandleServerTried = true;
    std::string error;
    mHandleServer = HandleServer::start(
        mHeader.socketAddress,
        [this](std::uint64_t base, std::uint64_t epoch, std::uint32_t first, std::uint32_t count, std::vector<int>& fds,
            std::string& reason) { return exportFds(base, epoch, first, count, fds, reason); },
        error);
    if (!mHandleServer)
    {
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): the POSIX_FD handle server did not start (%s); POSIX_FD memory is not exported",
            mAgentName.c_str(), error.c_str());
        return false;
    }
    TLLM_LOG_DEBUG(
        "DirectPeerCopy(%s): POSIX_FD handle server listens on %s", mAgentName.c_str(), mHeader.socketAddress.c_str());
    return true;
}

void LocalMemory::stopServingHandles()
{
    std::lock_guard<std::mutex> lock(mHandleServerMutex);
    mHandleServerTried = true;
    // The destructor stops the thread and closes the socket, which removes its name: new clients fail to connect.
    mHandleServer.reset();
}

std::optional<ExportedRegion> LocalMemory::probeRegion(
    std::uint64_t base, std::uint64_t size, std::string& reason) const
{
    auto const& ops = mDevice->ops();
    ExportedRegion region;
    region.base = base;
    region.size = size;
    std::uint64_t const end = base + size;
    for (std::uint64_t address = base; address < end;)
    {
        CUdeviceptr chunkBase = 0;
        std::size_t chunkSize = 0;
        CUresult result = ops.memGetAddressRange(&chunkBase, &chunkSize, static_cast<CUdeviceptr>(address));
        if (result != CUDA_SUCCESS || chunkSize == 0 || chunkBase > address || address - chunkBase >= chunkSize
            || chunkSize > std::numeric_limits<std::uint64_t>::max() - chunkBase)
        {
            reason = "cuMemGetAddressRange failed: " + cuErrorName(ops, result);
            return std::nullopt;
        }
        CUmemGenericAllocationHandle handle = 0;
        result = ops.memRetainAllocationHandle(&handle, reinterpret_cast<void*>(chunkBase));
        if (result != CUDA_SUCCESS)
        {
            reason = "not a VMM allocation (cuMemRetainAllocationHandle: " + cuErrorName(ops, result) + ")";
            return std::nullopt;
        }
        ExportedChunk chunk{chunkBase, chunkSize, {}};
        reason = probeChunk(handle, region.chunks.empty(), region.handleType, chunk);
        (void) ops.memRelease(handle);
        if (!reason.empty())
        {
            return std::nullopt;
        }
        region.chunks.push_back(chunk);
        address = chunkBase + chunkSize;
    }
    return region;
}

std::string LocalMemory::probeChunk(
    CUmemGenericAllocationHandle handle, bool first, HandleType& type, ExportedChunk& chunk) const
{
    auto const& ops = mDevice->ops();
    CUmemAllocationProp prop{};
    if (CUresult const result = ops.memGetAllocationPropertiesFromHandle(&prop, handle); result != CUDA_SUCCESS)
    {
        return "cuMemGetAllocationPropertiesFromHandle failed: " + cuErrorName(ops, result);
    }
    if (prop.location.id != mDevice->ordinal())
    {
        return "allocated on device " + std::to_string(prop.location.id);
    }
    auto const types = static_cast<unsigned>(prop.requestedHandleTypes);
    bool const fabric = mFabricExportable && (types & static_cast<unsigned>(CU_MEM_HANDLE_TYPE_FABRIC)) != 0;
    bool const posixFd
        = mPosixFdExportable && (types & static_cast<unsigned>(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) != 0;
    auto const exportFabric = [&]
    {
        CUmemFabricHandle exported{};
        if (ops.memExportToShareableHandle(&exported, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0) != CUDA_SUCCESS)
        {
            return false;
        }
        std::memcpy(chunk.fabricHandle.data(), &exported, kFabricHandleBytes);
        return true;
    };
    if (first)
    {
        // FABRIC when the first chunk can export it, else POSIX_FD.
        type = fabric && exportFabric() ? HandleType::kFabric : HandleType::kPosixFd;
        if (type == HandleType::kFabric || posixFd)
        {
            return {};
        }
        return "it allows no FABRIC or POSIX_FD handle this device can export";
    }
    if (type == HandleType::kFabric ? fabric && exportFabric() : posixFd)
    {
        return {};
    }
    return std::string("a chunk does not allow the ") + handleTypeName(type) + " handle of the first chunk";
}

void LocalMemory::add(RegisterDescs const& descs)
{
    if (descs.getType() != MemoryType::kVRAM)
    {
        return;
    }
    for (auto const& desc : descs.getDescs())
    {
        std::uint64_t const base = desc.getAddr();
        std::uint64_t const size = desc.getLen();
        if (desc.getDeviceId() != static_cast<std::uint32_t>(mDevice->ordinal()) || size == 0
            || size > std::numeric_limits<std::uint64_t>::max() - base)
        {
            continue;
        }
        Key const key{base, size};
        {
            std::unique_lock<std::shared_mutex> lock(mMutex);
            if (auto it = mRegions.find(key); it != mRegions.end())
            {
                ++it->second->registrations;
                continue;
            }
        }
        std::optional<ExportedRegion> region;
        std::string reason;
        {
            ScopedContext scope(*mDevice);
            region = scope.ok() ? probeRegion(base, size, reason) : std::nullopt;
            if (!scope.ok())
            {
                reason = "cannot make the device context current";
            }
        }
        if (region && region->handleType == HandleType::kPosixFd && !ensureHandleServer())
        {
            reason = "the POSIX_FD handle server does not run";
            region.reset();
        }
        std::unique_lock<std::shared_mutex> lock(mMutex);
        auto [local, inserted] = mRegions.try_emplace(key, std::make_shared<LocalRegion>());
        if (!inserted)
        {
            // Registered again by another thread while this one probed.
            ++local->second->registrations;
            continue;
        }
        local->second->base = base;
        local->second->size = size;
        if (region)
        {
            region->epoch = nextRegistrationEpoch();
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): exporting VRAM region 0x%llx (%llu B, %zu chunks) via %s, epoch %llu",
                mAgentName.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                region->chunks.size(), handleTypeName(region->handleType),
                static_cast<unsigned long long>(region->epoch));
            local->second->exported = std::move(region);
            rebuildExportLocked();
        }
        else
        {
            TLLM_LOG_WARNING_ONCE("direct_peer_copy_region_not_exported",
                "DirectPeerCopy(%s): VRAM region 0x%llx (%llu B) is not exported (%s); peers write it through bounce "
                "or NIXL. Other regions that are not exported log at DEBUG level.",
                mAgentName.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                reason.c_str());
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): VRAM region 0x%llx (%llu B) is not exported (%s)", mAgentName.c_str(),
                static_cast<unsigned long long>(base), static_cast<unsigned long long>(size), reason.c_str());
        }
    }
}

bool LocalMemory::remove(RegisterDescs const& descs, std::chrono::milliseconds timeout)
{
    if (descs.getType() != MemoryType::kVRAM)
    {
        return true;
    }
    // After the erase no new reference can appear, so each count only falls.
    std::vector<std::weak_ptr<LocalRegion const>> removed;
    {
        std::unique_lock<std::shared_mutex> lock(mMutex);
        bool exportChanged = false;
        auto erase = [&](std::map<Key, std::shared_ptr<LocalRegion>>::iterator it)
        {
            removed.emplace_back(it->second);
            exportChanged = exportChanged || it->second->exported.has_value();
            return mRegions.erase(it);
        };
        for (auto const& desc : descs.getDescs())
        {
            std::uint64_t const base = desc.getAddr();
            std::uint64_t const size = desc.getLen();
            if (desc.getDeviceId() != static_cast<std::uint32_t>(mDevice->ordinal()) || size == 0)
            {
                continue;
            }
            if (auto it = mRegions.find(Key{base, size}); it != mRegions.end())
            {
                if (--it->second->registrations == 0)
                {
                    erase(it);
                }
                continue;
            }
            // No exact registration: stop using every region the descriptor overlaps.
            for (auto it = mRegions.begin(); it != mRegions.end();)
            {
                bool const overlaps = it->first.first < base + size && base < it->first.first + it->first.second;
                it = overlaps ? erase(it) : std::next(it);
            }
        }
        if (exportChanged)
        {
            rebuildExportLocked();
        }
    }
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    for (auto const& region : removed)
    {
        while (!region.expired())
        {
            if (std::chrono::steady_clock::now() >= deadline)
            {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

void LocalMemory::rebuildExportLocked()
{
    PeerExport exported;
    exported.header = mHeader;
    bool hasPosixFd = false;
    for (auto const& [key, region] : mRegions)
    {
        if (region->exported)
        {
            hasPosixFd = hasPosixFd || region->exported->handleType == HandleType::kPosixFd;
            exported.regions.push_back(*region->exported);
        }
    }
    if (exported.regions.empty())
    {
        mExportBlob.clear();
        return;
    }
    if (!hasPosixFd)
    {
        exported.header.socketAddress.clear();
    }
    mExportBlob = encodeExport(exported);
}

std::string LocalMemory::exportBlob() const
{
    std::shared_lock<std::shared_mutex> lock(mMutex);
    return mExportBlob;
}

bool LocalMemory::pinLocal(std::vector<MemoryDesc> const& descs, std::vector<std::shared_ptr<LocalRegion const>>& pins,
    std::vector<LocalRegion const*>& regionOfDesc) const
{
    pins.clear();
    regionOfDesc.assign(descs.size(), nullptr);
    LocalRegion const* region = nullptr;
    std::shared_lock<std::shared_mutex> lock(mMutex);
    for (std::size_t i = 0; i < descs.size(); ++i)
    {
        std::uint64_t const address = descs[i].getAddr();
        std::uint64_t const length = descs[i].getLen();
        if (length == 0)
        {
            continue;
        }
        if (region == nullptr || !rangeContains(region->base, region->size, address, length))
        {
            auto const found = findContaining(mRegions, address, length);
            if (found == mRegions.end())
            {
                pins.clear();
                return false;
            }
            region = found->second.get();
            addPinOnce(pins, std::shared_ptr<LocalRegion const>(found->second));
        }
        regionOfDesc[i] = region;
    }
    return true;
}

bool LocalMemory::exportFds(std::uint64_t regionBase, std::uint64_t epoch, std::uint32_t first, std::uint32_t count,
    std::vector<int>& fds, std::string& error) const
{
    auto const& ops = mDevice->ops();
    std::shared_lock<std::shared_mutex> lock(mMutex);
    ExportedRegion const* region = nullptr;
    for (auto it = mRegions.lower_bound(Key{regionBase, 0}); it != mRegions.end() && it->first.first == regionBase;
         ++it)
    {
        auto const& exported = it->second->exported;
        if (exported && exported->epoch == epoch && exported->handleType == HandleType::kPosixFd)
        {
            region = &*exported;
            break;
        }
    }
    if (region == nullptr)
    {
        error = "no POSIX_FD region at this address with this epoch (deregistered?)";
        return false;
    }
    if (count == 0 || first >= region->chunks.size() || count > region->chunks.size() - first)
    {
        error = "chunk range out of bounds";
        return false;
    }
    ScopedContext scope(*mDevice);
    if (!scope.ok())
    {
        error = "cannot make the device context current";
        return false;
    }
    for (std::uint32_t i = first; i < first + count; ++i)
    {
        CUmemGenericAllocationHandle handle = 0;
        CUresult result = ops.memRetainAllocationHandle(&handle, reinterpret_cast<void*>(region->chunks[i].base));
        int fd = -1;
        if (result == CUDA_SUCCESS)
        {
            result = ops.memExportToShareableHandle(&fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
            (void) ops.memRelease(handle);
        }
        if (result != CUDA_SUCCESS)
        {
            for (int exported : fds)
            {
                ::close(exported);
            }
            fds.clear();
            error = "exporting chunk " + std::to_string(i) + " failed: " + cuErrorName(ops, result);
            return false;
        }
        fds.push_back(fd);
    }
    return true;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
