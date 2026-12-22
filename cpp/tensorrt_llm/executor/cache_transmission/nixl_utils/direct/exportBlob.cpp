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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"

#include <cstring>
#include <limits>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

// The export is fixed records in host byte order: a Header, then a Region record for each region. A kFabric record
// is followed by chunkCount FabricHandles. Peers that can map the memory of each other share the byte order.
struct Header
{
    std::uint64_t exporterId;
    char pciBusId[kPciBusIdBytes];
    std::uint32_t regionCount;
    std::uint32_t reserved;
    ExportSecret secret;
};

struct Region
{
    std::uint64_t base;
    std::uint64_t size;
    std::uint64_t epoch;
    std::uint64_t chunkBase;
    std::uint64_t chunkSize;
    std::uint32_t kind;
    std::uint32_t chunkCount;
};

template <typename T>
void append(std::string& out, T const& value)
{
    out.append(reinterpret_cast<char const*>(&value), sizeof(T));
}

//! Move the first sizeof(T) bytes of `in` into `value`. False when `in` is shorter.
template <typename T>
[[nodiscard]] bool take(std::string_view& in, T& value)
{
    if (in.size() < sizeof(T))
    {
        return false;
    }
    std::memcpy(&value, in.data(), sizeof(T));
    in.remove_prefix(sizeof(T));
    return true;
}

//! The record has a known handle kind, its chunks are exactly those that hold bytes of the region, and no address
//! overflows.
[[nodiscard]] bool isValid(Region const& r) noexcept
{
    constexpr auto kMax = std::numeric_limits<std::uint64_t>::max();
    bool const known = r.kind == static_cast<std::uint32_t>(HandleKind::kFabric)
        || r.kind == static_cast<std::uint32_t>(HandleKind::kPosixFd);
    if (!known || r.size == 0 || r.chunkSize == 0 || r.chunkCount == 0 || r.base < r.chunkBase
        || r.base - r.chunkBase >= r.chunkSize || r.size > kMax - r.base || r.chunkCount > kMax / r.chunkSize
        || r.chunkCount * r.chunkSize > kMax - r.chunkBase)
    {
        return false;
    }
    std::uint64_t const regionEnd = r.base + r.size;
    std::uint64_t const chunksEnd = r.chunkBase + r.chunkCount * r.chunkSize;
    return regionEnd <= chunksEnd && regionEnd > chunksEnd - r.chunkSize;
}

} // namespace

char const* handleKindName(HandleKind kind) noexcept
{
    return kind == HandleKind::kFabric ? "FABRIC" : "POSIX_FD";
}

std::string encodeExport(PeerExport const& exported)
{
    Header header{};
    header.exporterId = exported.exporterId;
    exported.pciBusId.copy(header.pciBusId, sizeof(header.pciBusId) - 1);
    header.regionCount = static_cast<std::uint32_t>(exported.regions.size());
    header.secret = exported.secret;
    std::string out;
    append(out, header);
    for (auto const& region : exported.regions)
    {
        append(out,
            Region{region.base, region.size, region.epoch, region.chunkBase, region.chunkSize,
                static_cast<std::uint32_t>(region.kind), region.chunkCount});
        for (auto const& handle : region.fabricHandles)
        {
            append(out, handle);
        }
    }
    return out;
}

std::optional<PeerExport> decodeExport(std::string_view blob)
{
    Header header{};
    // Each count is checked against the bytes left before anything is allocated for it.
    if (!take(blob, header) || header.regionCount == 0 || header.regionCount > blob.size() / sizeof(Region))
    {
        return std::nullopt;
    }
    PeerExport exported;
    exported.exporterId = header.exporterId;
    exported.pciBusId.assign(header.pciBusId, ::strnlen(header.pciBusId, sizeof(header.pciBusId)));
    exported.secret = header.secret;
    exported.regions.resize(header.regionCount);
    for (auto& region : exported.regions)
    {
        Region record{};
        if (!take(blob, record) || !isValid(record))
        {
            return std::nullopt;
        }
        region = ExportedRegion{record.base, record.size, record.epoch, static_cast<HandleKind>(record.kind),
            record.chunkBase, record.chunkSize, record.chunkCount, {}};
        if (region.kind == HandleKind::kFabric)
        {
            if (record.chunkCount > blob.size() / sizeof(FabricHandle))
            {
                return std::nullopt;
            }
            region.fabricHandles.resize(record.chunkCount);
            for (auto& handle : region.fabricHandles)
            {
                (void) take(blob, handle);
            }
        }
    }
    if (!blob.empty())
    {
        return std::nullopt;
    }
    return exported;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
