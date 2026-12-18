/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/common/tllmException.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

#include <unistd.h>

using namespace tensorrt_llm::executor::kv_cache;
using tensorrt_llm::common::TllmException;
using ::testing::HasSubstr;

namespace
{
// Append a size field as AgentDesc's wire format stores it.
void appendSize(std::string& wire, std::size_t value)
{
    wire.append(reinterpret_cast<char const*>(&value), sizeof(value));
}

// The message of the TllmException that AgentDesc::deserialize throws for `wire`, or an empty string if it throws none.
std::string deserializeError(std::string const& wire)
{
    try
    {
        static_cast<void>(AgentDesc::deserialize(wire));
    }
    catch (TllmException const& e)
    {
        return e.what();
    }
    return {};
}
} // namespace

// ── AgentDesc serialization tests (no backend needed) ──

TEST(AgentDescTest, SerializeDeserializeEmpty)
{
    std::string nixlBlob = "some_nixl_metadata_blob";
    AgentDesc original{nixlBlob};
    auto serialized = original.serialize();

    auto decoded = AgentDesc::deserialize(serialized);
    EXPECT_EQ(decoded.getBackendAgentDesc(), nixlBlob);
    EXPECT_TRUE(decoded.getVramRegions().empty());
}

TEST(AgentDescTest, SerializeDeserializeWithRegions)
{
    std::string nixlBlob = "nixl_blob_data_here";
    std::vector<VramRegionMeta> regions{
        {0x7f0000000000UL, 67108864, 2097152},   // 64MB pool, 2MB chunks
        {0x7f0004000000UL, 134217728, 33554432}, // 128MB pool, 32MB chunks
    };
    AgentDesc original{nixlBlob, regions};
    auto serialized = original.serialize();

    auto decoded = AgentDesc::deserialize(serialized);
    EXPECT_EQ(decoded.getBackendAgentDesc(), nixlBlob);
    ASSERT_EQ(decoded.getVramRegions().size(), 2);
    EXPECT_EQ(decoded.getVramRegions()[0].baseAddr, 0x7f0000000000UL);
    EXPECT_EQ(decoded.getVramRegions()[0].totalLen, 67108864);
    EXPECT_EQ(decoded.getVramRegions()[0].chunkSize, 2097152);
    EXPECT_EQ(decoded.getVramRegions()[1].baseAddr, 0x7f0004000000UL);
    EXPECT_EQ(decoded.getVramRegions()[1].totalLen, 134217728);
    EXPECT_EQ(decoded.getVramRegions()[1].chunkSize, 33554432);
}

TEST(AgentDescTest, SerializeDeserializeBinaryBlob)
{
    // NIXL blob can contain arbitrary binary data including null bytes
    std::string nixlBlob(256, '\0');
    for (size_t i = 0; i < nixlBlob.size(); ++i)
    {
        nixlBlob[i] = static_cast<char>(i);
    }
    std::vector<VramRegionMeta> regions{{0xdeadbeefUL, 4096, 4096}};
    AgentDesc original{nixlBlob, regions};
    auto serialized = original.serialize();

    auto decoded = AgentDesc::deserialize(serialized);
    EXPECT_EQ(decoded.getBackendAgentDesc(), nixlBlob);
    ASSERT_EQ(decoded.getVramRegions().size(), 1);
    EXPECT_EQ(decoded.getVramRegions()[0].baseAddr, 0xdeadbeefUL);
}

TEST(AgentDescTest, SerializeDeserializeUnalignedBase)
{
    // Simulate an unaligned VMM pool base (what happens with cuMemAddressReserve alignment=0)
    uintptr_t unalignedBase = 0x7f0000200000UL; // 2MB aligned but not 32MB aligned
    size_t chunkSize = 33554432;                // 32MB
    size_t totalLen = chunkSize * 4;            // 128MB pool

    std::vector<VramRegionMeta> regions{{unalignedBase, totalLen, chunkSize}};
    AgentDesc original{"blob", regions};
    auto serialized = original.serialize();

    auto decoded = AgentDesc::deserialize(serialized);
    ASSERT_EQ(decoded.getVramRegions().size(), 1);
    auto const& r = decoded.getVramRegions()[0];
    EXPECT_EQ(r.baseAddr, unalignedBase);
    EXPECT_EQ(r.totalLen, totalLen);
    EXPECT_EQ(r.chunkSize, chunkSize);

    // Verify chunk boundary calculation: (addr - base) % chunkSize
    uintptr_t addr = unalignedBase + chunkSize + 100;
    size_t offsetInChunk = (addr - r.baseAddr) % r.chunkSize;
    EXPECT_EQ(offsetInChunk, 100);

    // addr % chunkSize would give the WRONG answer for unaligned base
    size_t wrongOffset = addr % chunkSize;
    // wrongOffset != 100 in general for unaligned base
    // (only equal if base happens to be chunk-aligned)
    EXPECT_NE(wrongOffset, offsetInChunk);
}

// Each count, length or size field that the record cannot hold is refused by its own check, before anything is
// allocated for it: for the largest sizes, an allocation made first would throw std::length_error instead.
TEST(AgentDescTest, DeclaredSizesBeyondTheRecordAreRefusedBeforeAllocation)
{
    // A table this large exceeds a vector's maximum size, and its size in bytes wraps to 0 in 64 bits.
    std::string hugeRegions;
    appendSize(hugeRegions, 0); // empty backend blob
    appendSize(hugeRegions, std::size_t{1} << 61);
    EXPECT_THAT(deserializeError(hugeRegions), HasSubstr("regions declared"));

    // Two regions declared, one present.
    std::string regions;
    appendSize(regions, 0); // empty backend blob
    appendSize(regions, 2);
    regions.append(sizeof(uintptr_t) + 2 * sizeof(std::size_t), '\0');
    EXPECT_THAT(deserializeError(regions), HasSubstr("2 regions declared"));

    // A short overrun first: a reader that appends past the end of the record fails here quickly, before the
    // largest length below.
    std::string backendOverrun;
    appendSize(backendOverrun, std::size_t{1} << 20);
    ASSERT_THAT(deserializeError(backendOverrun), HasSubstr("the backend descriptor declares"));

    std::string backend;
    appendSize(backend, std::numeric_limits<std::size_t>::max());
    EXPECT_THAT(deserializeError(backend), HasSubstr("the backend descriptor declares"));

    // The handshake declares one byte more than the record still holds.
    std::string const kBody = "short";
    std::string handshake;
    appendSize(handshake, 0); // empty backend blob
    appendSize(handshake, 0); // no regions
    appendSize(handshake, kBody.size() + 1);
    handshake += kBody;
    EXPECT_THAT(deserializeError(handshake), HasSubstr("the bounce handshake declares"));

    // The record ends three bytes into the handshake's length.
    std::string truncatedSize;
    appendSize(truncatedSize, 0); // empty backend blob
    appendSize(truncatedSize, 0); // no regions
    truncatedSize.append(3, '\0');
    EXPECT_THAT(deserializeError(truncatedSize), HasSubstr("before the size of the bounce handshake"));
}

// Transfers to and from a peer are split at its regions' chunk boundaries, so a peer must not declare a chunk size
// below 4 KiB or a region that ends beyond the address space. A chunk size of 0 marks memory that is not split.
TEST(AgentDescTest, RegionGeometryIsChecked)
{
    AgentDesc const unsplit{"backend", {{0x200000, 64ULL << 20, 0}}};
    EXPECT_EQ(AgentDesc::deserialize(unsplit.serialize()).getVramRegions().at(0).chunkSize, 0U);
    AgentDesc const subPage{"backend", {{0x200000, 64ULL << 20, 4095}}};
    EXPECT_THROW(static_cast<void>(AgentDesc::deserialize(subPage.serialize())), TllmException);
    AgentDesc const wrapping{"backend", {{std::numeric_limits<uintptr_t>::max() - 16, 32, 0}}};
    EXPECT_THROW(static_cast<void>(AgentDesc::deserialize(wrapping.serialize())), TllmException);
}

TEST(AgentDescTest, DeserializeTruncatedData)
{
    // Serialize a valid AgentDesc, then truncate the data
    std::string nixlBlob = "nixl_blob_data";
    std::vector<VramRegionMeta> regions{{0x1000UL, 4096, 4096}};
    AgentDesc original{nixlBlob, regions};
    auto serialized = original.serialize();

    // Truncate to half the data
    std::string truncated = serialized.substr(0, serialized.size() / 2);
    EXPECT_THROW(static_cast<void>(AgentDesc::deserialize(truncated)), std::exception);
}

TEST(AgentDescTest, SerializeDeserializeWithDramRegions)
{
    std::string const nixlBlob = "nixl_blob_dram";
    std::vector<VramRegionMeta> const vramRegions{{0x7f0000000000UL, 67108864, 2097152}};
    std::vector<VramRegionMeta> const dramRegions{
        {0x550000000000UL, 1073741824, 0},
        {0x550040000000UL, 536870912, 0},
    };
    AgentDesc const original{nixlBlob, vramRegions, /*bounceHandshake=*/"", dramRegions};
    auto const serialized = original.serialize();

    auto const decoded = AgentDesc::deserialize(serialized);
    EXPECT_EQ(decoded.getBackendAgentDesc(), nixlBlob);
    ASSERT_EQ(decoded.getVramRegions().size(), 1);
    ASSERT_EQ(decoded.getDramRegions().size(), 2);
    EXPECT_EQ(decoded.getDramRegions()[0].baseAddr, 0x550000000000UL);
    EXPECT_EQ(decoded.getDramRegions()[0].totalLen, 1073741824U);
    EXPECT_EQ(decoded.getDramRegions()[0].chunkSize, 0U);
    EXPECT_EQ(decoded.getDramRegions()[1].baseAddr, 0x550040000000UL);
    EXPECT_EQ(decoded.getDramRegions()[1].totalLen, 536870912U);

    // Empty DRAM regions must keep the legacy wire representation byte-for-byte unchanged
    // (no trailing tag or count), while non-empty DRAM regions are prefixed by the 8-byte tag.
    AgentDesc const noDram{nixlBlob, vramRegions};
    std::string legacyWithoutDram;
    appendSize(legacyWithoutDram, nixlBlob.size());
    legacyWithoutDram += nixlBlob;
    appendSize(legacyWithoutDram, vramRegions.size());
    for (auto const& r : vramRegions)
    {
        legacyWithoutDram.append(reinterpret_cast<char const*>(&r.baseAddr), sizeof(r.baseAddr));
        appendSize(legacyWithoutDram, r.totalLen);
        appendSize(legacyWithoutDram, r.chunkSize);
    }
    appendSize(legacyWithoutDram, 0); // empty bounce handshake
    EXPECT_EQ(noDram.serialize(), legacyWithoutDram);
    EXPECT_TRUE(AgentDesc::deserialize(noDram.serialize()).getDramRegions().empty());

    // Optional DRAM tail parsing is lenient: unknown tags, truncated tails, or malformed DRAM
    // entries degrade gracefully to an empty DRAM table while preserving backend blob, VRAM table,
    // and bounce handshake intact.
    std::string const baseWithHandshake = AgentDesc{nixlBlob, vramRegions, "bounce_hs"}.serialize();
    auto const expectLenientEmptyDram = [&](std::string const& wire)
    {
        auto const res = AgentDesc::deserialize(wire);
        EXPECT_EQ(res.getBackendAgentDesc(), nixlBlob);
        ASSERT_EQ(res.getVramRegions().size(), 1U);
        EXPECT_EQ(res.getVramRegions()[0].baseAddr, vramRegions[0].baseAddr);
        EXPECT_EQ(res.getBounceHandshake(), "bounce_hs");
        EXPECT_TRUE(res.getDramRegions().empty());
    };

    constexpr std::uint64_t kDramTag = 0x4452414D52454731ULL;
    auto const appendTag
        = [](std::string& wire, std::uint64_t tag) { wire.append(reinterpret_cast<char const*>(&tag), sizeof(tag)); };

    // 1. Short truncated tail (< 8-byte tag).
    expectLenientEmptyDram(baseWithHandshake + std::string("\x01\x02\x03", 3));

    // 2. Unknown future tail tag.
    std::string unknownTag = baseWithHandshake;
    appendTag(unknownTag, 0x4655545552453939ULL);
    appendSize(unknownTag, 42);
    expectLenientEmptyDram(unknownTag);

    // 3. Valid DRAM tag with truncated count (< sizeof(size_t)).
    std::string truncatedCount = baseWithHandshake;
    appendTag(truncatedCount, kDramTag);
    truncatedCount.append("\x01\x02", 2);
    expectLenientEmptyDram(truncatedCount);

    // 4. Valid DRAM tag with huge declared region count (must refuse before allocation).
    std::string hugeDram = baseWithHandshake;
    appendTag(hugeDram, kDramTag);
    appendSize(hugeDram, std::size_t{1} << 61);
    expectLenientEmptyDram(hugeDram);

    // 5. Valid DRAM tag with address-wrapping region.
    AgentDesc const wrappingDram{
        nixlBlob, vramRegions, "bounce_hs", {{std::numeric_limits<uintptr_t>::max() - 16, 32, 0}}};
    expectLenientEmptyDram(wrappingDram.serialize());

    // 6. Valid DRAM tag with nonzero DRAM chunkSize.
    AgentDesc const chunkedDram{nixlBlob, vramRegions, "bounce_hs", {{0x550000000000UL, 65536, 4096}}};
    expectLenientEmptyDram(chunkedDram.serialize());

    // 7. Valid first DRAM entry followed by a bad second entry discards the whole DRAM table.
    AgentDesc const laterBadDram{
        nixlBlob, vramRegions, "bounce_hs", {{0x550000000000UL, 65536, 0}, {0x550010000000UL, 65536, 4096}}};
    expectLenientEmptyDram(laterBadDram.serialize());
}

TEST(AgentDescTest, DirectPeerCopyExportFollowsTheDramTable)
{
    std::string const nixlBlob = "nixl_blob_direct";
    std::vector<VramRegionMeta> const vramRegions{{0x7f0000000000UL, 67108864, 2097152}};
    std::vector<VramRegionMeta> const dramRegions{{0x550000000000UL, 1073741824, 0}};
    std::string const exported("direct\0export", 13);

    for (auto const& dram : {std::vector<VramRegionMeta>{}, dramRegions})
    {
        AgentDesc const withExport{nixlBlob, vramRegions, "bounce_hs", dram, exported};
        auto const decoded = AgentDesc::deserialize(withExport.serialize());
        EXPECT_EQ(decoded.getBackendAgentDesc(), nixlBlob);
        EXPECT_EQ(decoded.getBounceHandshake(), "bounce_hs");
        EXPECT_EQ(decoded.getDramRegions().size(), dram.size());
        EXPECT_EQ(decoded.getDirectPeerCopyExport(), exported);

        // The section is appended after everything an older reader parses, so those bytes do not change.
        AgentDesc const withoutExport{nixlBlob, vramRegions, "bounce_hs", dram};
        auto const legacy = withoutExport.serialize();
        auto const extended = withExport.serialize();
        ASSERT_GT(extended.size(), legacy.size());
        EXPECT_EQ(extended.substr(0, legacy.size()), legacy);
        EXPECT_TRUE(AgentDesc::deserialize(legacy).getDirectPeerCopyExport().empty());
    }
    // An empty export writes nothing.
    EXPECT_EQ(
        (AgentDesc{nixlBlob, vramRegions, "", {}, ""}.serialize()), (AgentDesc{nixlBlob, vramRegions}.serialize()));
}

TEST(AgentDescTest, OptionalTailParsingStopsAtUnknownOrBrokenSections)
{
    std::string const nixlBlob = "nixl_blob_tail";
    std::vector<VramRegionMeta> const vramRegions{{0x7f0000000000UL, 67108864, 2097152}};
    std::vector<VramRegionMeta> const dramRegions{{0x550000000000UL, 65536, 0}};
    std::string const exported = "export-bytes";
    constexpr std::uint64_t kDirectTag = 0x4450434F50593031ULL;
    auto const appendU64 = [](std::string& wire, std::uint64_t value)
    { wire.append(reinterpret_cast<char const*>(&value), sizeof(value)); };

    // An unknown tag after the export: the export is kept, the rest is ignored.
    std::string unknownAfter = AgentDesc{nixlBlob, vramRegions, "", dramRegions, exported}.serialize();
    appendU64(unknownAfter, 0x4655545552453939ULL);
    appendU64(unknownAfter, 4);
    auto decoded = AgentDesc::deserialize(unknownAfter);
    EXPECT_EQ(decoded.getDirectPeerCopyExport(), exported);
    EXPECT_EQ(decoded.getDramRegions().size(), 1U);

    // An unknown tag before the export: parsing stops there, as nothing after an unknown tag can be skipped.
    std::string unknownBefore = AgentDesc{nixlBlob, vramRegions, "", dramRegions}.serialize();
    appendU64(unknownBefore, 0x4655545552453939ULL);
    appendU64(unknownBefore, kDirectTag);
    appendU64(unknownBefore, exported.size());
    unknownBefore += exported;
    decoded = AgentDesc::deserialize(unknownBefore);
    EXPECT_TRUE(decoded.getDirectPeerCopyExport().empty());
    EXPECT_EQ(decoded.getDramRegions().size(), 1U);

    // A length one byte beyond the record or far beyond it, or a zero length: no export, every other field intact.
    for (std::uint64_t const length : {std::uint64_t{3}, std::uint64_t{1} << 40, std::uint64_t{0}})
    {
        std::string broken = AgentDesc{nixlBlob, vramRegions, "bounce_hs", dramRegions}.serialize();
        appendU64(broken, kDirectTag);
        appendU64(broken, length);
        broken += "xy";
        decoded = AgentDesc::deserialize(broken);
        EXPECT_TRUE(decoded.getDirectPeerCopyExport().empty()) << "length " << length;
        EXPECT_EQ(decoded.getBackendAgentDesc(), nixlBlob);
        EXPECT_EQ(decoded.getBounceHandshake(), "bounce_hs");
        EXPECT_EQ(decoded.getVramRegions().size(), 1U);
        EXPECT_EQ(decoded.getDramRegions().size(), 1U);
    }

    // A truncated length.
    std::string truncated = AgentDesc{nixlBlob, vramRegions, "bounce_hs", dramRegions}.serialize();
    appendU64(truncated, kDirectTag);
    truncated += "abc";
    decoded = AgentDesc::deserialize(truncated);
    EXPECT_TRUE(decoded.getDirectPeerCopyExport().empty());
    EXPECT_EQ(decoded.getDramRegions().size(), 1U);
}

// A peer of another build can write its export under another tag. The section is ignored with a warning. Each case
// runs in a new process, because the warning is logged once per process.
TEST(AgentDescTest, AnUnknownTailSectionLogsAWarning)
{
    std::string const nixlBlob = "nixl_blob_other_build";
    std::vector<VramRegionMeta> const vramRegions{{0x7f0000000000UL, 67108864, 2097152}};
    std::vector<VramRegionMeta> const dramRegions{{0x550000000000UL, 65536, 0}};
    auto const appendU64 = [](std::string& wire, std::uint64_t value)
    { wire.append(reinterpret_cast<char const*>(&value), sizeof(value)); };
    std::string const payload = "export-bytes";
    std::string otherExport = AgentDesc{nixlBlob, vramRegions, "", dramRegions}.serialize();
    appendU64(otherExport, 0x4450434F50593032ULL); // "DPCOPY02"
    appendU64(otherExport, payload.size());
    otherExport += payload;
    std::string otherFirstSection = AgentDesc{nixlBlob, vramRegions}.serialize();
    appendU64(otherFirstSection, 0x4655545552453939ULL);
    std::string const withoutTail = AgentDesc{nixlBlob, vramRegions, "bounce_hs"}.serialize();

    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto const parse = [](std::string const& wire, std::size_t dramRegionCount)
    {
        // The death test reads stderr only, and the logger can write to stdout.
        ::dup2(STDERR_FILENO, STDOUT_FILENO);
        auto const decoded = AgentDesc::deserialize(wire);
        std::exit(decoded.getBackendAgentDesc() == "nixl_blob_other_build" && decoded.getDirectPeerCopyExport().empty()
                    && decoded.getDramRegions().size() == dramRegionCount
                ? 0
                : 1);
    };
    EXPECT_EXIT(parse(otherExport, 1), ::testing::ExitedWithCode(0), "unknown tag 0x4450434f50593032");
    EXPECT_EXIT(parse(otherFirstSection, 0), ::testing::ExitedWithCode(0), "unknown tag 0x4655545552453939");
    EXPECT_EXIT(parse(withoutTail, 0), ::testing::ExitedWithCode(0), ::testing::Not(HasSubstr("unknown tag")));
}

// ── VmmDescSplitter tests (backend-agnostic, no NIXL dependency) ──

TEST(VmmDescSplitterTest, LookupChunkInfoHit)
{
    VramRegionMap regionMap;
    regionMap[0x100000] = {0x300000, 0x100000}; // base=1MB, len=3MB, chunk=1MB
    auto [chunkSize, base] = VmmDescSplitter::lookupChunkInfo(0x200000, regionMap);
    EXPECT_EQ(chunkSize, 0x100000);
    EXPECT_EQ(base, 0x100000);
}

TEST(VmmDescSplitterTest, LookupChunkInfoMiss)
{
    VramRegionMap regionMap;
    regionMap[0x100000] = {0x100000, 0x100000};
    // Address outside the region
    auto [chunkSize, base] = VmmDescSplitter::lookupChunkInfo(0x300000, regionMap);
    EXPECT_EQ(chunkSize, 0u);
    EXPECT_EQ(base, 0u);
}

TEST(VmmDescSplitterTest, LookupChunkInfoMultipleRegions)
{
    VramRegionMap regionMap;
    regionMap[0x100000] = {0x200000, 0x100000}; // region1: [0x100000, 0x300000)
    regionMap[0x400000] = {0x200000, 0x80000};  // region2: [0x400000, 0x600000)

    auto [cs1, b1] = VmmDescSplitter::lookupChunkInfo(0x150000, regionMap);
    EXPECT_EQ(cs1, 0x100000);
    EXPECT_EQ(b1, 0x100000);

    auto [cs2, b2] = VmmDescSplitter::lookupChunkInfo(0x500000, regionMap);
    EXPECT_EQ(cs2, 0x80000);
    EXPECT_EQ(b2, 0x400000);

    // Gap between regions
    auto [cs3, b3] = VmmDescSplitter::lookupChunkInfo(0x350000, regionMap);
    EXPECT_EQ(cs3, 0u);
}

TEST(VmmDescSplitterTest, SplitDescsAlignedBase)
{
    // Pool base is chunk-aligned: base=0x200000, chunkSize=0x100000 (1MB)
    VramRegionMap regionMap;
    regionMap[0x200000] = {0x400000, 0x100000}; // 4MB pool, 1MB chunks

    // A 2.5MB descriptor spanning 3 chunks
    std::vector<MemoryDesc> descs{{0x200000, 0x280000, 0}};
    MemoryDescs input{MemoryType::kVRAM, descs};

    auto result = VmmDescSplitter::splitDescsWithRegionMap(input, regionMap);
    auto const& out = result.getDescs();

    ASSERT_EQ(out.size(), 3);
    EXPECT_EQ(out[0].getAddr(), 0x200000);
    EXPECT_EQ(out[0].getLen(), 0x100000); // first full chunk
    EXPECT_EQ(out[1].getAddr(), 0x300000);
    EXPECT_EQ(out[1].getLen(), 0x100000); // second full chunk
    EXPECT_EQ(out[2].getAddr(), 0x400000);
    EXPECT_EQ(out[2].getLen(), 0x80000);  // remaining 0.5MB
}

TEST(VmmDescSplitterTest, SplitDescsUnalignedBase)
{
    // Pool base is NOT chunk-aligned: base=0x200000 (2MB), chunkSize=0x2000000 (32MB)
    uintptr_t base = 0x200000;
    size_t chunkSize = 0x2000000;
    VramRegionMap regionMap;
    regionMap[base] = {chunkSize * 3, chunkSize};

    // Descriptor starting at base, spanning 2.5 chunks
    size_t descLen = chunkSize * 2 + chunkSize / 2;
    std::vector<MemoryDesc> descs{{base, descLen, 0}};
    MemoryDescs input{MemoryType::kVRAM, descs};

    auto result = VmmDescSplitter::splitDescsWithRegionMap(input, regionMap);
    auto const& out = result.getDescs();

    ASSERT_EQ(out.size(), 3);
    EXPECT_EQ(out[0].getAddr(), base);
    EXPECT_EQ(out[0].getLen(), chunkSize);
    EXPECT_EQ(out[1].getAddr(), base + chunkSize);
    EXPECT_EQ(out[1].getLen(), chunkSize);
    EXPECT_EQ(out[2].getAddr(), base + chunkSize * 2);
    EXPECT_EQ(out[2].getLen(), chunkSize / 2);
}

TEST(VmmDescSplitterTest, SplitDescsNonVmm)
{
    VramRegionMap regionMap;
    // Address not in any region → no split
    std::vector<MemoryDesc> descs{{0x1000, 4096, 0}};
    MemoryDescs input{MemoryType::kVRAM, descs};

    auto result = VmmDescSplitter::splitDescsWithRegionMap(input, regionMap);
    ASSERT_EQ(result.getDescs().size(), 1);
    EXPECT_EQ(result.getDescs()[0].getLen(), 4096);
}

TEST(VmmDescSplitterTest, SplitDescsNonVramPassthrough)
{
    VramRegionMap regionMap;
    regionMap[0x100000] = {0x200000, 0x100000};
    // DRAM descs should pass through unchanged regardless of region map
    std::vector<MemoryDesc> descs{{0x100000, 0x200000, 0}};
    MemoryDescs input{MemoryType::kDRAM, descs};

    auto result = VmmDescSplitter::splitDescsWithRegionMap(input, regionMap);
    ASSERT_EQ(result.getDescs().size(), 1);
    EXPECT_EQ(result.getDescs()[0].getLen(), 0x200000);
}

TEST(VmmDescSplitterTest, SplitTransferDescsDifferentChunkSizes)
{
    // src: 1MB chunks, dst: 512KB chunks
    VramRegionMap localMap, remoteMap;
    localMap[0x100000] = {0x400000, 0x100000}; // 4MB, 1MB chunks
    remoteMap[0x800000] = {0x400000, 0x80000}; // 4MB, 512KB chunks

    // Transfer 2MB from src to dst
    std::vector<MemoryDesc> srcDescs{{0x100000, 0x200000, 0}};
    std::vector<MemoryDesc> dstDescs{{0x800000, 0x200000, 0}};
    MemoryDescs srcInput{MemoryType::kVRAM, srcDescs};
    MemoryDescs dstInput{MemoryType::kVRAM, dstDescs};

    auto [splitSrc, splitDst] = VmmDescSplitter::splitAndCoalesceTransferDescs(srcInput, dstInput, localMap, remoteMap);

    // dst has smaller chunks (512KB), so we get 4 pieces: 512K, 512K, 512K, 512K
    ASSERT_EQ(splitSrc.getDescs().size(), 4);
    ASSERT_EQ(splitDst.getDescs().size(), 4);
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(splitSrc.getDescs()[i].getLen(), 0x80000);
        EXPECT_EQ(splitDst.getDescs()[i].getLen(), 0x80000);
        EXPECT_EQ(splitSrc.getDescs()[i].getAddr(), 0x100000 + i * 0x80000);
        EXPECT_EQ(splitDst.getDescs()[i].getAddr(), 0x800000 + i * 0x80000);
    }
}

TEST(VmmDescSplitterTest, SplitTransferDescsUnalignedBothSides)
{
    // Both src and dst have unaligned bases with different chunk sizes
    uintptr_t srcBase = 0x200000;  // 2MB (not 4MB aligned)
    uintptr_t dstBase = 0x1800000; // 24MB (not 32MB aligned)
    size_t srcChunk = 0x400000;    // 4MB
    size_t dstChunk = 0x200000;    // 2MB

    VramRegionMap localMap, remoteMap;
    localMap[srcBase] = {srcChunk * 4, srcChunk};
    remoteMap[dstBase] = {dstChunk * 8, dstChunk};

    // Transfer exactly 4MB
    std::vector<MemoryDesc> srcDescs{{srcBase, 0x400000, 0}};
    std::vector<MemoryDesc> dstDescs{{dstBase, 0x400000, 0}};
    MemoryDescs srcInput{MemoryType::kVRAM, srcDescs};
    MemoryDescs dstInput{MemoryType::kVRAM, dstDescs};

    auto [splitSrc, splitDst] = VmmDescSplitter::splitAndCoalesceTransferDescs(srcInput, dstInput, localMap, remoteMap);

    // src has 4MB chunks starting at srcBase → 1 piece from src side
    // dst has 2MB chunks starting at dstBase → 2 pieces from dst side
    // min produces 2 pieces: 2MB, 2MB
    ASSERT_EQ(splitSrc.getDescs().size(), 2);
    ASSERT_EQ(splitDst.getDescs().size(), 2);
    EXPECT_EQ(splitSrc.getDescs()[0].getLen(), 0x200000);
    EXPECT_EQ(splitSrc.getDescs()[1].getLen(), 0x200000);
}

TEST(VmmDescSplitterTest, SplitTransferDescsNoDstRegion)
{
    // src has VMM chunks, dst has no VMM info (empty remote map) → only src boundaries
    VramRegionMap localMap;
    VramRegionMap emptyRemoteMap;
    localMap[0x100000] = {0x400000, 0x100000}; // 4MB, 1MB chunks

    std::vector<MemoryDesc> srcDescs{{0x100000, 0x200000, 0}};
    std::vector<MemoryDesc> dstDescs{{0x900000, 0x200000, 0}};
    MemoryDescs srcInput{MemoryType::kVRAM, srcDescs};
    MemoryDescs dstInput{MemoryType::kVRAM, dstDescs};

    auto [splitSrc, splitDst]
        = VmmDescSplitter::splitAndCoalesceTransferDescs(srcInput, dstInput, localMap, emptyRemoteMap);

    // Only src boundaries: 2 pieces of 1MB each
    ASSERT_EQ(splitSrc.getDescs().size(), 2);
    ASSERT_EQ(splitDst.getDescs().size(), 2);
    EXPECT_EQ(splitSrc.getDescs()[0].getLen(), 0x100000);
    EXPECT_EQ(splitSrc.getDescs()[1].getLen(), 0x100000);
    EXPECT_EQ(splitDst.getDescs()[0].getLen(), 0x100000);
    EXPECT_EQ(splitDst.getDescs()[1].getLen(), 0x100000);
}
