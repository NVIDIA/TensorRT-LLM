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

#include <gtest/gtest.h>

#include <cstring>

using namespace tensorrt_llm::executor::kv_cache::direct;

namespace
{

constexpr std::uint64_t kChunk = 32ULL << 20;
//! A region record: its u32 length, then u32 handle type, u64 base, u64 size, u64 epoch, u32 chunk count, chunks.
constexpr std::size_t kRegionRecordBytes = 4 + 4 + 3 * 8 + 4;
constexpr std::size_t kPosixFdChunkBytes = 16;
constexpr std::size_t kFabricChunkBytes = 16 + kFabricHandleBytes;

PeerExport sampleExport()
{
    PeerExport exported;
    exported.header.exporterId = 0x1234;
    exported.header.gpuUuid = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6};
    exported.header.pciBusId = "00000000:1b:00.0";
    exported.header.bootId = "boot";
    exported.header.uid = 1000;
    exported.header.socketAddress = "@trtllm-dpc-test";

    ExportedRegion fabric;
    fabric.base = 0x100000000ULL + 4096; // Starts inside its first chunk.
    fabric.size = 2 * kChunk;
    fabric.epoch = 7;
    fabric.handleType = HandleType::kFabric;
    for (int i = 0; i < 3; ++i)
    {
        ExportedChunk chunk{0x100000000ULL + i * kChunk, kChunk, {}};
        chunk.fabricHandle.fill(static_cast<std::uint8_t>(i + 1));
        fabric.chunks.push_back(chunk);
    }
    ExportedRegion posixFd;
    posixFd.base = 0x200000000ULL;
    posixFd.size = kChunk;
    posixFd.epoch = 8;
    posixFd.handleType = HandleType::kPosixFd;
    posixFd.chunks.push_back(ExportedChunk{0x200000000ULL, kChunk, {}});
    exported.regions = {fabric, posixFd};
    return exported;
}

} // namespace

TEST(DirectPeerCopyExportBlobTest, RoundTripKeepsEveryField)
{
    auto const original = sampleExport();
    auto const decoded = decodeExport(encodeExport(original));
    ASSERT_TRUE(decoded.has_value());
    EXPECT_EQ(decoded->header.exporterId, original.header.exporterId);
    EXPECT_EQ(decoded->header.gpuUuid, original.header.gpuUuid);
    EXPECT_EQ(decoded->header.pciBusId, original.header.pciBusId);
    EXPECT_EQ(decoded->header.bootId, "boot");
    EXPECT_EQ(decoded->header.uid, 1000U);
    EXPECT_EQ(decoded->header.socketAddress, "@trtllm-dpc-test");
    ASSERT_EQ(decoded->regions.size(), 2U);
    for (std::size_t r = 0; r < 2; ++r)
    {
        auto const& a = decoded->regions[r];
        auto const& b = original.regions[r];
        EXPECT_EQ(a.base, b.base);
        EXPECT_EQ(a.size, b.size);
        EXPECT_EQ(a.epoch, b.epoch);
        EXPECT_EQ(a.handleType, b.handleType);
        ASSERT_EQ(a.chunks.size(), b.chunks.size());
        for (std::size_t c = 0; c < a.chunks.size(); ++c)
        {
            EXPECT_EQ(a.chunks[c].base, b.chunks[c].base);
            EXPECT_EQ(a.chunks[c].size, b.chunks[c].size);
            EXPECT_EQ(a.chunks[c].fabricHandle, b.chunks[c].fabricHandle);
        }
    }
}

TEST(DirectPeerCopyExportBlobTest, ARegionOfAnUnknownHandleTypeIsSkipped)
{
    auto blob = encodeExport(sampleExport());
    // The FABRIC region record of three chunks comes before the POSIX_FD record of one chunk, which ends the blob.
    std::size_t const posixFdRecord = kRegionRecordBytes + kPosixFdChunkBytes;
    std::size_t const fabricType = blob.size() - posixFdRecord - (kRegionRecordBytes + 3 * kFabricChunkBytes) + 4;
    std::uint32_t const unknown = 99;
    std::memcpy(blob.data() + fabricType, &unknown, sizeof(unknown));
    auto const decoded = decodeExport(blob);
    ASSERT_TRUE(decoded.has_value());
    ASSERT_EQ(decoded->regions.size(), 1U);
    EXPECT_EQ(decoded->regions[0].handleType, HandleType::kPosixFd);
}

TEST(DirectPeerCopyExportBlobTest, MalformedBlobsAreRejected)
{
    auto const blob = encodeExport(sampleExport());
    EXPECT_FALSE(decodeExport("").has_value());
    EXPECT_FALSE(decodeExport(blob.substr(0, blob.size() - 1)).has_value());
    EXPECT_FALSE(decodeExport(blob + "x").has_value());

    // Chunks must cover the region contiguously.
    auto gap = sampleExport();
    gap.regions[0].chunks[1].base += 2ULL << 20;
    EXPECT_FALSE(decodeExport(encodeExport(gap)).has_value());
    auto shortChunks = sampleExport();
    shortChunks.regions[0].chunks.pop_back();
    EXPECT_FALSE(decodeExport(encodeExport(shortChunks)).has_value());
    auto unsorted = sampleExport();
    std::swap(unsorted.regions[0], unsorted.regions[1]);
    EXPECT_FALSE(decodeExport(encodeExport(unsorted)).has_value());
    // Two regions with the same (base, size) would share one slot of the peer table.
    auto duplicate = sampleExport();
    duplicate.regions[1] = duplicate.regions[0];
    duplicate.regions[1].epoch += 1;
    EXPECT_FALSE(decodeExport(encodeExport(duplicate)).has_value());
}

TEST(DirectPeerCopyExportBlobTest, DeclaredCountsBeyondTheBlobAreRefused)
{
    auto exported = sampleExport();
    exported.regions.resize(1);
    auto blob = encodeExport(exported);
    // The region count sits right before the first region record.
    std::size_t const countOffset = blob.size() - (kRegionRecordBytes + 3 * kFabricChunkBytes) - 4;
    std::uint32_t const huge = 60000;
    std::memcpy(blob.data() + countOffset, &huge, sizeof(huge));
    EXPECT_FALSE(decodeExport(blob).has_value());
}
