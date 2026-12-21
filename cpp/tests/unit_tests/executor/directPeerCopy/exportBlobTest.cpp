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
//! The header: u64 exporter id, char[32] PCI bus id, u32 region count, u32 reserved, u8[32] secret.
constexpr std::size_t kHeaderBytes = 80;
//! A region record: u64 base, size, epoch, chunk base, chunk size; u32 kind, chunk count.
constexpr std::size_t kRegionBytes = 48;

PeerExport sampleExport()
{
    PeerExport exported;
    exported.exporterId = 0x1234;
    exported.pciBusId = "00000000:1B:00.0";
    for (std::size_t i = 0; i < exported.secret.size(); ++i)
    {
        exported.secret[i] = static_cast<std::uint8_t>(0xA0 + i);
    }
    ExportedRegion fabric;
    fabric.base = 0x100000000ULL + 4096; // Starts inside its first chunk, so it needs three chunks.
    fabric.size = 2 * kChunk;
    fabric.epoch = 7;
    fabric.kind = HandleKind::kFabric;
    fabric.chunkBase = 0x100000000ULL;
    fabric.chunkSize = kChunk;
    fabric.chunkCount = 3;
    for (std::uint8_t i = 0; i < 3; ++i)
    {
        fabric.fabricHandles.emplace_back().fill(static_cast<std::uint8_t>(i + 1));
    }
    ExportedRegion posixFd;
    posixFd.base = 0x200000000ULL;
    posixFd.size = kChunk;
    posixFd.epoch = 8;
    posixFd.kind = HandleKind::kPosixFd;
    posixFd.chunkBase = posixFd.base;
    posixFd.chunkSize = kChunk;
    posixFd.chunkCount = 1;
    exported.regions = {fabric, posixFd};
    return exported;
}

} // namespace

TEST(DirectPeerCopyExportBlobTest, RoundTripKeepsEveryField)
{
    auto const original = sampleExport();
    auto const decoded = decodeExport(encodeExport(original));
    ASSERT_TRUE(decoded.has_value());
    EXPECT_EQ(decoded->exporterId, original.exporterId);
    EXPECT_EQ(decoded->pciBusId, original.pciBusId);
    EXPECT_EQ(decoded->secret, original.secret);
    ASSERT_EQ(decoded->regions.size(), 2U);
    for (std::size_t r = 0; r < 2; ++r)
    {
        auto const& a = decoded->regions[r];
        auto const& b = original.regions[r];
        EXPECT_EQ(a.base, b.base);
        EXPECT_EQ(a.size, b.size);
        EXPECT_EQ(a.epoch, b.epoch);
        EXPECT_EQ(a.kind, b.kind);
        EXPECT_EQ(a.chunkBase, b.chunkBase);
        EXPECT_EQ(a.chunkSize, b.chunkSize);
        EXPECT_EQ(a.chunkCount, b.chunkCount);
        EXPECT_EQ(a.fabricHandles, b.fabricHandles);
    }
}

TEST(DirectPeerCopyExportBlobTest, MalformedExportsAreRejected)
{
    auto const blob = encodeExport(sampleExport());
    EXPECT_FALSE(decodeExport("").has_value());
    EXPECT_FALSE(decodeExport(blob.substr(0, blob.size() - 1)).has_value());
    EXPECT_FALSE(decodeExport(blob + "x").has_value());
    EXPECT_FALSE(decodeExport(encodeExport(PeerExport{1, "bus", {}, {}})).has_value());

    // The chunks must be exactly the ones that hold the region.
    auto tooFew = sampleExport();
    tooFew.regions[0].chunkCount = 2;
    tooFew.regions[0].fabricHandles.pop_back();
    EXPECT_FALSE(decodeExport(encodeExport(tooFew)).has_value());
    auto tooMany = sampleExport();
    tooMany.regions[1].chunkCount = 2;
    EXPECT_FALSE(decodeExport(encodeExport(tooMany)).has_value());
    auto startsAfterBase = sampleExport();
    startsAfterBase.regions[1].chunkBase += 4096;
    EXPECT_FALSE(decodeExport(encodeExport(startsAfterBase)).has_value());
    auto overflows = sampleExport();
    overflows.regions[1].base = ~0ULL - 16;
    overflows.regions[1].chunkBase = overflows.regions[1].base;
    EXPECT_FALSE(decodeExport(encodeExport(overflows)).has_value());

    // An unknown handle kind rejects the whole export.
    auto blobWithUnknownKind = blob;
    std::uint32_t const unknown = 99;
    std::memcpy(blobWithUnknownKind.data() + kHeaderBytes + 40, &unknown, sizeof(unknown));
    EXPECT_FALSE(decodeExport(blobWithUnknownKind).has_value());
}

TEST(DirectPeerCopyExportBlobTest, DeclaredCountsBeyondTheBlobAreRefused)
{
    auto blob = encodeExport(sampleExport());
    std::uint32_t const huge = 60000;
    // The region count follows the exporter id and the PCI bus id.
    auto manyRegions = blob;
    std::memcpy(manyRegions.data() + 40, &huge, sizeof(huge));
    EXPECT_FALSE(decodeExport(manyRegions).has_value());
    // The chunk count of the FABRIC region is the last field of its record.
    auto manyChunks = blob;
    std::memcpy(manyChunks.data() + kHeaderBytes + kRegionBytes - 4, &huge, sizeof(huge));
    EXPECT_FALSE(decodeExport(manyChunks).has_value());
    // A FABRIC region with a valid layout but one handle less than its chunks. The export ends after a full handle.
    auto fabricOnly = sampleExport();
    fabricOnly.regions.pop_back();
    auto const fabricBlob = encodeExport(fabricOnly);
    ASSERT_TRUE(decodeExport(fabricBlob).has_value());
    EXPECT_FALSE(decodeExport(fabricBlob.substr(0, fabricBlob.size() - sizeof(FabricHandle))).has_value());
}
