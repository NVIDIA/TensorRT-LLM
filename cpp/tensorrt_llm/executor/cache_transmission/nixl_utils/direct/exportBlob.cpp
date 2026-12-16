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
#include <type_traits>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

// Layout (host byte order; peers that can map the memory of each other share it):
//   u64 exporterId, u8[16] gpuUuid, str pciBusId, str bootId, u32 uid, str socketAddress, u32 regionCount,
//   regions: u32 recordBytes, then the record:
//     u32 handleType, u64 base, u64 size, u64 epoch, u32 chunkCount,
//     chunks: u64 base, u64 size, u8[64] fabricHandle (FABRIC regions only)
// where str is u32 length followed by that many bytes. The length of each record lets a reader skip a region of a
// handle type it does not know.
constexpr std::uint32_t kMaxStringBytes = 4096;
constexpr std::uint32_t kMaxRegions = 1U << 16;
constexpr std::uint32_t kMaxChunksPerRegion = 1U << 20;
//! Bytes of the smallest region record (with its length) and of a chunk record. A declared count beyond what the blob
//! can hold is refused before anything is allocated for it.
constexpr std::size_t kMinRegionBytes = 2 * sizeof(std::uint32_t);
constexpr std::size_t kMinChunkBytes = 2 * sizeof(std::uint64_t);

class Writer
{
public:
    template <typename T>
    void put(T const& value)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        mOut.append(reinterpret_cast<char const*>(&value), sizeof(T));
    }

    void putString(std::string const& value)
    {
        put(static_cast<std::uint32_t>(value.size()));
        mOut.append(value);
    }

    [[nodiscard]] std::string take()
    {
        return std::move(mOut);
    }

private:
    std::string mOut;
};

class Reader
{
public:
    explicit Reader(std::string_view in)
        : mIn{in}
    {
    }

    template <typename T>
    [[nodiscard]] bool get(T& value)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        if (mIn.size() < sizeof(T))
        {
            return false;
        }
        std::memcpy(&value, mIn.data(), sizeof(T));
        mIn.remove_prefix(sizeof(T));
        return true;
    }

    [[nodiscard]] bool getString(std::string& value)
    {
        std::uint32_t length = 0;
        if (!get(length) || length > kMaxStringBytes || mIn.size() < length)
        {
            return false;
        }
        value.assign(mIn.data(), length);
        mIn.remove_prefix(length);
        return true;
    }

    //! The next `length` bytes as a reader of their own.
    [[nodiscard]] bool take(std::size_t length, Reader& part)
    {
        if (mIn.size() < length)
        {
            return false;
        }
        part = Reader{mIn.substr(0, length)};
        mIn.remove_prefix(length);
        return true;
    }

    [[nodiscard]] bool done() const noexcept
    {
        return mIn.empty();
    }

    [[nodiscard]] std::size_t remaining() const noexcept
    {
        return mIn.size();
    }

private:
    std::string_view mIn;
};

//! A region record, without its length.
void putRegion(Writer& writer, ExportedRegion const& region)
{
    writer.put(static_cast<std::uint32_t>(region.handleType));
    writer.put(region.base);
    writer.put(region.size);
    writer.put(region.epoch);
    writer.put(static_cast<std::uint32_t>(region.chunks.size()));
    for (auto const& chunk : region.chunks)
    {
        writer.put(chunk.base);
        writer.put(chunk.size);
        if (region.handleType == HandleType::kFabric)
        {
            writer.put(chunk.fabricHandle);
        }
    }
}

[[nodiscard]] bool endOf(std::uint64_t base, std::uint64_t size, std::uint64_t& end) noexcept
{
    if (size == 0 || size > std::numeric_limits<std::uint64_t>::max() - base)
    {
        return false;
    }
    end = base + size;
    return true;
}

//! The chunks must be contiguous and cover the region: the first contains its start, the last its end.
[[nodiscard]] bool chunksCoverRegion(ExportedRegion const& region) noexcept
{
    std::uint64_t regionEnd = 0;
    if (!endOf(region.base, region.size, regionEnd) || region.chunks.empty())
    {
        return false;
    }
    std::uint64_t previousEnd = 0;
    for (std::size_t i = 0; i < region.chunks.size(); ++i)
    {
        auto const& chunk = region.chunks[i];
        std::uint64_t end = 0;
        if (!endOf(chunk.base, chunk.size, end) || (i > 0 && chunk.base != previousEnd))
        {
            return false;
        }
        previousEnd = end;
    }
    auto const& first = region.chunks.front();
    auto const& last = region.chunks.back();
    return first.base <= region.base && region.base < first.base + first.size && last.base < regionEnd
        && regionEnd <= previousEnd;
}

[[nodiscard]] bool knownHandleType(std::uint32_t type) noexcept
{
    return type == static_cast<std::uint32_t>(HandleType::kFabric)
        || type == static_cast<std::uint32_t>(HandleType::kPosixFd);
}

//! Parse the rest of a region record of a known handle type. The record must hold nothing more.
[[nodiscard]] bool getRegion(Reader& record, ExportedRegion& region)
{
    std::uint32_t chunkCount = 0;
    if (!record.get(region.base) || !record.get(region.size) || !record.get(region.epoch) || !record.get(chunkCount)
        || chunkCount == 0 || chunkCount > kMaxChunksPerRegion || chunkCount > record.remaining() / kMinChunkBytes)
    {
        return false;
    }
    region.chunks.resize(chunkCount);
    for (auto& chunk : region.chunks)
    {
        if (!record.get(chunk.base) || !record.get(chunk.size))
        {
            return false;
        }
        if (region.handleType == HandleType::kFabric && !record.get(chunk.fabricHandle))
        {
            return false;
        }
    }
    return record.done() && chunksCoverRegion(region);
}

//! Strictly increasing by (base, size), so no two regions share a key.
[[nodiscard]] bool follows(ExportedRegion const& previous, ExportedRegion const& next) noexcept
{
    return previous.base < next.base || (previous.base == next.base && previous.size < next.size);
}

} // namespace

char const* handleTypeName(HandleType type) noexcept
{
    switch (type)
    {
    case HandleType::kFabric: return "FABRIC";
    case HandleType::kPosixFd: return "POSIX_FD";
    }
    return "UNKNOWN";
}

std::string encodeExport(PeerExport const& exported)
{
    Writer writer;
    writer.put(exported.header.exporterId);
    writer.put(exported.header.gpuUuid);
    writer.putString(exported.header.pciBusId);
    writer.putString(exported.header.bootId);
    writer.put(exported.header.uid);
    writer.putString(exported.header.socketAddress);
    writer.put(static_cast<std::uint32_t>(exported.regions.size()));
    for (auto const& region : exported.regions)
    {
        Writer record;
        putRegion(record, region);
        writer.putString(record.take());
    }
    return writer.take();
}

std::optional<PeerExport> decodeExport(std::string_view blob)
{
    Reader reader{blob};
    PeerExport exported;
    auto& header = exported.header;
    std::uint32_t regionCount = 0;
    if (!reader.get(header.exporterId) || !reader.get(header.gpuUuid) || !reader.getString(header.pciBusId)
        || !reader.getString(header.bootId) || !reader.get(header.uid) || !reader.getString(header.socketAddress)
        || !reader.get(regionCount) || regionCount > kMaxRegions || regionCount > reader.remaining() / kMinRegionBytes)
    {
        return std::nullopt;
    }
    for (std::uint32_t i = 0; i < regionCount; ++i)
    {
        std::uint32_t recordBytes = 0;
        Reader record{std::string_view{}};
        std::uint32_t type = 0;
        if (!reader.get(recordBytes) || !reader.take(recordBytes, record) || !record.get(type))
        {
            return std::nullopt;
        }
        if (!knownHandleType(type))
        {
            continue;
        }
        ExportedRegion region;
        region.handleType = static_cast<HandleType>(type);
        if (!getRegion(record, region) || (!exported.regions.empty() && !follows(exported.regions.back(), region)))
        {
            return std::nullopt;
        }
        exported.regions.push_back(std::move(region));
    }
    if (!reader.done())
    {
        return std::nullopt;
    }
    return exported;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
