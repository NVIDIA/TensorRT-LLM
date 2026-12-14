/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/executor/transferAgent.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/serializeUtils.h"

#include <algorithm>
#include <cuda.h>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <tuple>

namespace tensorrt_llm::executor::kv_cache
{

void promoteHostLibraryToGlobalScope()
{
    static std::once_flag once;
    std::call_once(once,
        []()
        {
            Dl_info info{};
            if (dladdr(reinterpret_cast<void*>(&promoteHostLibraryToGlobalScope), &info) == 0
                || info.dli_fname == nullptr)
            {
                TLLM_LOG_DEBUG("dladdr failed; skipping global-scope promotion");
                return;
            }
            // RTLD_NOLOAD promotes the visibility of the already-loaded library without
            // loading a second copy. It fails when this code is statically linked into an
            // executable (e.g. unit tests) — nothing to promote there.
            void* handle = dlopen(info.dli_fname, RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
            if (handle == nullptr)
            {
                TLLM_LOG_DEBUG("global-scope promotion skipped for %s: %s", info.dli_fname, dlerror());
                return;
            }
            TLLM_LOG_DEBUG("promoted %s to the global symbol scope", info.dli_fname);
            // Keep the extra reference: the library must stay resident for the wrappers.
        });
}

[[nodiscard]] DynLibLoader& DynLibLoader::getInstance()
{
    static DynLibLoader instance;
    return instance;
}

[[nodiscard]] void* DynLibLoader::getHandle(std::string const& name)
{
    promoteHostLibraryToGlobalScope();
    std::lock_guard<std::mutex> lock(mDllMutex);
    auto it = mHandlers.find(name);
    if (it != mHandlers.end())
    {
        return it->second;
    }
    TLLM_LOG_INFO("dlopen: " + name);
    void* handler = dlopen(name.c_str(), RTLD_LAZY);
    TLLM_CHECK_WITH_INFO(handler, "%s can not be loaded correctly: %s", name.c_str(), dlerror());
    mHandlers[name] = handler;
    return handler;
}

[[nodiscard]] void* DynLibLoader::dlSym(void* handle, char const* symbol)
{
    return dlsym(handle, symbol);
}

DynLibLoader::~DynLibLoader()
{
    std::lock_guard<std::mutex> lock(mDllMutex);
    for (auto const& pair : mHandlers)
    {
        dlclose(pair.second);
    }
}

namespace
{
// A region's chunk size is 0 unless its registered range spans several allocations, and is then the size of the
// first one (see detectVramRegionMap). The registrations that span allocations are VMM mappings, whose allocations
// are never smaller than 4 KiB.
constexpr size_t kMinRegionChunkBytes = 4096;
// Magic tag ("DRAMREG1") prefixing the optional DRAM region table after mBounceHandshake.
// Omitted when mDramRegions is empty so legacy wire bytes stay identical.
constexpr uint64_t kDramRegionsTag = 0x4452414D52454731ULL;
// Magic tag ("FABREG01") prefixing the optional length-prefixed fabric-region tail.
// Omitted when mFabricRegions is empty so legacy wire bytes stay identical.
constexpr uint64_t kFabricRegionsTag = 0x4641425245473031ULL;
} // namespace

std::string AgentDesc::serialize() const
{
    namespace su = executor::serialize_utils;
    std::ostringstream os;
    su::serialize(mBackendAgentDesc, os);
    size_t numRegions = mVramRegions.size();
    su::serialize(numRegions, os);
    for (auto const& r : mVramRegions)
    {
        su::serialize(r.baseAddr, os);
        su::serialize(r.totalLen, os);
        su::serialize(r.chunkSize, os);
    }
    su::serialize(mBounceHandshake, os); // NIXL-bounce capability handshake (empty when bounce disabled)
    if (!mDramRegions.empty())
    {
        su::serialize(kDramRegionsTag, os);
        size_t const numDramRegions = mDramRegions.size();
        su::serialize(numDramRegions, os);
        for (auto const& r : mDramRegions)
        {
            su::serialize(r.baseAddr, os);
            su::serialize(r.totalLen, os);
            su::serialize(r.chunkSize, os);
        }
    }
    if (!mFabricRegions.empty())
    {
        su::serialize(kFabricRegionsTag, os);
        su::serialize(mFabricRegions, os);
    }
    return os.str();
}

AgentDesc AgentDesc::deserialize(std::string const& data)
{
    namespace su = executor::serialize_utils;
    std::istringstream is(data);
    // A peer declares every count and length, so each is checked against the bytes the record still holds
    // before anything is allocated for it.
    auto const remainingBytes
        = [&is]() { return static_cast<size_t>(std::max<std::streamsize>(is.rdbuf()->in_avail(), 0)); };
    // A count or length that the record cuts short is incomplete, so it is refused without being used.
    auto const readSize = [&](char const* field)
    {
        auto const size = su::deserialize<size_t>(is);
        TLLM_CHECK_WITH_INFO(!is.fail(),
            "AgentDesc::deserialize failed: the record ends before the size of the %s (data size=%zu)", field,
            data.size());
        return size;
    };
    auto const readBytes = [&](char const* field)
    {
        auto const size = readSize(field);
        TLLM_CHECK_WITH_INFO(size <= remainingBytes(),
            "AgentDesc::deserialize failed: the %s declares %zu bytes but the record holds %zu more (data size=%zu)",
            field, size, remainingBytes(), data.size());
        std::string bytes(size, '\0');
        is.read(bytes.data(), static_cast<std::streamsize>(size));
        return bytes;
    };
    auto backendAgentDesc = readBytes("backend descriptor");
    constexpr size_t regionBytes = sizeof(uintptr_t) + 2 * sizeof(size_t);
    auto const numRegions = readSize("region table");
    TLLM_CHECK_WITH_INFO(numRegions <= remainingBytes() / regionBytes,
        "AgentDesc::deserialize failed: %zu regions declared in region table but the record holds %zu more bytes "
        "(data size=%zu)",
        numRegions, remainingBytes(), data.size());
    std::vector<VramRegionMeta> regions;
    regions.reserve(numRegions);
    for (size_t i = 0; i < numRegions; ++i)
    {
        auto const baseAddr = su::deserialize<uintptr_t>(is);
        auto const totalLen = su::deserialize<size_t>(is);
        auto const chunkSize = su::deserialize<size_t>(is);
        // Transfers to and from the peer are split at its chunk boundaries, so a chunk size below 4 KiB would
        // multiply the descriptors of every transfer. A chunk size of 0 marks memory that is not split.
        TLLM_CHECK_WITH_INFO(chunkSize == 0 || chunkSize >= kMinRegionChunkBytes,
            "AgentDesc::deserialize failed: region table region %zu declares a chunk size of %zu bytes (must be 0 or "
            "at least %zu)",
            i, chunkSize, kMinRegionChunkBytes);
        TLLM_CHECK_WITH_INFO(totalLen <= std::numeric_limits<uintptr_t>::max() - baseAddr,
            "AgentDesc::deserialize failed: region table region %zu ends beyond the address space", i);
        regions.push_back({baseAddr, totalLen, chunkSize});
    }
    // Peers built before the handshake field existed end the stream right after the regions. An empty handshake
    // means "bounce not advertised" and the peer stays on standard NIXL (registerPeerHandshake treats it that way).
    std::string bounceHandshake;
    if (is.peek() != std::char_traits<char>::eof())
    {
        bounceHandshake = readBytes("bounce handshake");
    }
    // Optional tagged extension sections after the bounce handshake (DRAMREG1, FABREG01, or future
    // TLV sections). Parsed leniently in a loop in any order so unknown or malformed optional tails
    // never reject the peer's valid backend blob, VRAM table, or bounce handshake.
    std::vector<VramRegionMeta> dramRegions;
    std::string fabricRegions;
    while (is.peek() != std::char_traits<char>::eof())
    {
        if (remainingBytes() < sizeof(uint64_t))
        {
            TLLM_LOG_WARNING_ONCE("agent_desc_short_optional_tail",
                "AgentDesc::deserialize: ignoring truncated optional tail (%zu bytes remaining)", remainingBytes());
            break;
        }
        auto const tailTag = su::deserialize<uint64_t>(is);
        if (is.fail())
        {
            TLLM_LOG_WARNING_ONCE("agent_desc_tail_tag_read_fail",
                "AgentDesc::deserialize: failed to read optional tail tag; ignoring remaining tail");
            break;
        }
        if (tailTag == kDramRegionsTag)
        {
            if (remainingBytes() < sizeof(size_t))
            {
                TLLM_LOG_WARNING_ONCE("agent_desc_dram_truncated_count",
                    "AgentDesc::deserialize: truncated DRAM region count (%zu bytes remaining); DRAM coalescing "
                    "disabled for this peer",
                    remainingBytes());
                break;
            }
            auto const numDramRegions = su::deserialize<size_t>(is);
            if (is.fail() || numDramRegions > remainingBytes() / regionBytes)
            {
                TLLM_LOG_WARNING_ONCE("agent_desc_dram_bad_count",
                    "AgentDesc::deserialize: invalid DRAM region count %zu (%zu bytes remaining); DRAM coalescing "
                    "disabled for this peer",
                    numDramRegions, remainingBytes());
                break;
            }
            std::vector<VramRegionMeta> parsedDram;
            parsedDram.reserve(numDramRegions);
            bool dramValid = true;
            for (size_t i = 0; i < numDramRegions; ++i)
            {
                auto const baseAddr = su::deserialize<uintptr_t>(is);
                auto const totalLen = su::deserialize<size_t>(is);
                auto const chunkSize = su::deserialize<size_t>(is);
                if (is.fail() || chunkSize != 0 || totalLen > std::numeric_limits<uintptr_t>::max() - baseAddr)
                {
                    TLLM_LOG_WARNING_ONCE("agent_desc_dram_bad_region",
                        "AgentDesc::deserialize: invalid DRAM region entry %zu (chunkSize=%zu); DRAM "
                        "coalescing disabled for this peer",
                        i, chunkSize);
                    dramValid = false;
                    // Skip any remaining unread entries so following tagged sections stay aligned.
                    auto const unreadEntries = numDramRegions - i - 1;
                    if (!is.fail() && unreadEntries > 0)
                    {
                        is.seekg(static_cast<std::streamoff>(unreadEntries * regionBytes), std::ios::cur);
                    }
                    break;
                }
                parsedDram.push_back({baseAddr, totalLen, chunkSize});
            }
            if (dramValid)
            {
                dramRegions = std::move(parsedDram);
            }
            if (is.fail())
            {
                break;
            }
        }
        else if (tailTag == kFabricRegionsTag)
        {
            if (remainingBytes() < sizeof(size_t))
            {
                TLLM_LOG_WARNING_ONCE("agent_desc_fabric_truncated_len",
                    "AgentDesc::deserialize: truncated fabric regions length (%zu bytes remaining); ignoring",
                    remainingBytes());
                break;
            }
            auto const fabricLen = su::deserialize<size_t>(is);
            if (is.fail() || fabricLen > remainingBytes())
            {
                TLLM_LOG_WARNING_ONCE("agent_desc_fabric_bad_len",
                    "AgentDesc::deserialize: fabric regions declares %zu bytes but only %zu remain; ignoring",
                    fabricLen, remainingBytes());
                break;
            }
            std::string parsed(fabricLen, '\0');
            is.read(parsed.data(), static_cast<std::streamsize>(fabricLen));
            if (is.fail())
            {
                break;
            }
            fabricRegions = std::move(parsed);
        }
        else
        {
            if (remainingBytes() < sizeof(size_t))
            {
                TLLM_LOG_DEBUG("AgentDesc::deserialize: ignoring unrecognized short optional tail tag 0x%llx",
                    static_cast<unsigned long long>(tailTag));
                break;
            }
            auto const skipLen = su::deserialize<size_t>(is);
            if (is.fail() || skipLen > remainingBytes())
            {
                TLLM_LOG_DEBUG("AgentDesc::deserialize: stopping on unrecognized tail tag 0x%llx (len=%zu, rem=%zu)",
                    static_cast<unsigned long long>(tailTag), skipLen, remainingBytes());
                break;
            }
            is.seekg(static_cast<std::streamoff>(skipLen), std::ios::cur);
        }
    }
    return AgentDesc{std::move(backendAgentDesc), std::move(regions), std::move(bounceHandshake),
        std::move(dramRegions), std::move(fabricRegions)};
}

// ── VmmDescSplitter utilities (backend-agnostic, no NIXL dependency) ──

std::pair<size_t, uintptr_t> VmmDescSplitter::lookupChunkInfo(uintptr_t addr, VramRegionMap const& regionMap)
{
    auto it = regionMap.upper_bound(addr);
    if (it != regionMap.begin())
    {
        --it;
        if (addr >= it->first && addr < it->first + it->second.totalLen)
        {
            return {it->second.chunkSize, it->first};
        }
    }
    return {0, 0};
}

MemoryDescs VmmDescSplitter::splitDescsWithRegionMap(MemoryDescs const& descs, VramRegionMap const& regionMap)
{
    if (descs.getType() != MemoryType::kVRAM)
        return descs;

    auto const& descVec = descs.getDescs();
    if (descVec.empty())
        return descs;

    std::vector<MemoryDesc> result;
    result.reserve(descVec.size());

    for (auto const& desc : descVec)
    {
        auto [chunkSize, regionBase] = lookupChunkInfo(desc.getAddr(), regionMap);
        if (chunkSize == 0)
        {
            result.push_back(desc);
            continue;
        }

        uintptr_t addr = desc.getAddr();
        size_t remaining = desc.getLen();
        uint32_t deviceId = desc.getDeviceId();

        while (remaining > 0)
        {
            size_t offsetInChunk = static_cast<size_t>((addr - regionBase) % chunkSize);
            size_t pieceSize = std::min(remaining, chunkSize - offsetInChunk);
            result.emplace_back(addr, pieceSize, deviceId);
            addr += pieceSize;
            remaining -= pieceSize;
        }
    }

    return MemoryDescs{descs.getType(), std::move(result)};
}

std::pair<MemoryDescs, MemoryDescs> VmmDescSplitter::splitAndCoalesceTransferDescs(MemoryDescs const& srcDescs,
    MemoryDescs const& dstDescs, VramRegionMap const& localRegionMap, VramRegionMap const& remoteRegionMap,
    bool enableCoalesce)
{
    bool const isVram = (srcDescs.getType() == MemoryType::kVRAM);
    bool const isDramCoalesceEligible
        = (srcDescs.getType() == MemoryType::kDRAM && dstDescs.getType() == MemoryType::kDRAM && enableCoalesce
            && !localRegionMap.empty() && !remoteRegionMap.empty());
    if (!isVram && !isDramCoalesceEligible)
    {
        return {srcDescs, dstDescs};
    }

    auto const& srcVec = srcDescs.getDescs();
    auto const& dstVec = dstDescs.getDescs();
    TLLM_CHECK(srcVec.size() == dstVec.size());
    if (srcVec.empty())
        return {srcDescs, dstDescs};

    if (!isVram)
    {
        for (size_t i = 0; i < srcVec.size(); ++i)
        {
            if (srcVec[i].getLen() != dstVec[i].getLen() || srcVec[i].getLen() == 0)
            {
                return {srcDescs, dstDescs};
            }
        }
    }

    // Sort pair indices by (src deviceId, src addr) so pairs that are contiguous in memory become
    // adjacent, maximizing coalescing regardless of input order. Pairs are independent transfers,
    // so reordering is safe. The sort only serves coalescing; with it disabled, keep input order.
    std::vector<size_t> order(srcVec.size());
    std::iota(order.begin(), order.end(), 0);
    if (enableCoalesce)
    {
        std::sort(order.begin(), order.end(),
            [&srcVec](size_t lhs, size_t rhs)
            {
                if (srcVec[lhs].getDeviceId() != srcVec[rhs].getDeviceId())
                {
                    return srcVec[lhs].getDeviceId() < srcVec[rhs].getDeviceId();
                }
                return srcVec[lhs].getAddr() < srcVec[rhs].getAddr();
            });
    }

    std::vector<MemoryDesc> outSrc, outDst;
    outSrc.reserve(srcVec.size());
    outDst.reserve(dstVec.size());

    // Region info of the last emitted piece. Invariant: every emitted desc lies within a single
    // chunk and a single registered region on both sides, so a merge is legal iff the new piece
    // is contiguous, in the same region, stays within that region's totalLen, and does not start
    // on a chunk boundary (starting on a boundary means the merge would cross it).
    size_t prevSrcChunkSize = 0, prevDstChunkSize = 0;
    uintptr_t prevSrcBase = 0, prevDstBase = 0;
    size_t prevSrcTotalLen = 0, prevDstTotalLen = 0;

    auto emitPiece = [&](uintptr_t srcAddr, uintptr_t dstAddr, size_t len, uint32_t srcDev, uint32_t dstDev,
                         size_t srcChunkSize, uintptr_t srcBase, size_t srcTotalLen, size_t dstChunkSize,
                         uintptr_t dstBase, size_t dstTotalLen, bool regionsKnown)
    {
        if (enableCoalesce && regionsKnown && !outSrc.empty())
        {
            auto const& lastSrc = outSrc.back();
            auto const& lastDst = outDst.back();
            bool contiguous = lastSrc.getAddr() + lastSrc.getLen() == srcAddr && lastSrc.getDeviceId() == srcDev
                && lastDst.getAddr() + lastDst.getLen() == dstAddr && lastDst.getDeviceId() == dstDev;
            bool sameSrcRegion
                = srcChunkSize == prevSrcChunkSize && srcBase == prevSrcBase && srcTotalLen == prevSrcTotalLen;
            bool sameDstRegion
                = dstChunkSize == prevDstChunkSize && dstBase == prevDstBase && dstTotalLen == prevDstTotalLen;
            bool srcWithinChunk = srcChunkSize == 0 || (srcAddr - srcBase) % srcChunkSize != 0;
            bool dstWithinChunk = dstChunkSize == 0 || (dstAddr - dstBase) % dstChunkSize != 0;
            bool const srcWithinRegion = lastSrc.getAddr() >= prevSrcBase
                && lastSrc.getLen() <= prevSrcTotalLen - (lastSrc.getAddr() - prevSrcBase)
                && len <= prevSrcTotalLen - (lastSrc.getAddr() - prevSrcBase) - lastSrc.getLen();
            bool const dstWithinRegion = lastDst.getAddr() >= prevDstBase
                && lastDst.getLen() <= prevDstTotalLen - (lastDst.getAddr() - prevDstBase)
                && len <= prevDstTotalLen - (lastDst.getAddr() - prevDstBase) - lastDst.getLen();
            if (contiguous && sameSrcRegion && sameDstRegion && srcWithinChunk && dstWithinChunk && srcWithinRegion
                && dstWithinRegion)
            {
                outSrc.back() = MemoryDesc{lastSrc.getAddr(), lastSrc.getLen() + len, srcDev};
                outDst.back() = MemoryDesc{lastDst.getAddr(), lastDst.getLen() + len, dstDev};
                return;
            }
        }
        outSrc.emplace_back(srcAddr, len, srcDev);
        outDst.emplace_back(dstAddr, len, dstDev);
        prevSrcChunkSize = srcChunkSize;
        prevSrcBase = srcBase;
        prevSrcTotalLen = srcTotalLen;
        prevDstChunkSize = dstChunkSize;
        prevDstBase = dstBase;
        prevDstTotalLen = dstTotalLen;
    };

    // One-entry region cache per side: after sorting, consecutive pairs almost always fall in the
    // same region (typically one KV pool), so the O(log R) map lookup is skipped on cache hits.
    struct RegionCache
    {
        uintptr_t base = 0;
        size_t totalLen = 0;
        size_t chunkSize = 0;
        bool valid = false;
    };

    // Returns {chunkSize, regionBase, totalLen, found}. A miss means the address (or full span when
    // requireFullSpan is true) is not covered by a single known registration (e.g. overlapping DRAM
    // registrations or a peer without region metadata). Two misses both look like {0, 0, 0} yet may
    // belong to distinct regions, so pieces with a missed lookup on either side are never merged.
    auto const cachedLookup
        = [](uintptr_t addr, size_t len, bool requireFullSpan, VramRegionMap const& regionMap, RegionCache& cache)
    {
        auto const covers = [addr, len, requireFullSpan](uintptr_t base, size_t totalLen) noexcept -> bool
        {
            if (addr < base || addr - base >= totalLen)
            {
                return false;
            }
            return !requireFullSpan || len <= totalLen - (addr - base);
        };
        if (cache.valid && covers(cache.base, cache.totalLen))
        {
            return std::tuple<size_t, uintptr_t, size_t, bool>{cache.chunkSize, cache.base, cache.totalLen, true};
        }
        auto it = regionMap.upper_bound(addr);
        if (it != regionMap.begin())
        {
            --it;
            if (covers(it->first, it->second.totalLen))
            {
                cache = {it->first, it->second.totalLen, it->second.chunkSize, true};
                return std::tuple<size_t, uintptr_t, size_t, bool>{cache.chunkSize, cache.base, cache.totalLen, true};
            }
        }
        return std::tuple<size_t, uintptr_t, size_t, bool>{0, 0, 0, false};
    };

    RegionCache srcCache, dstCache;
    size_t numPieces = 0;
    for (size_t idx : order)
    {
        auto const& src = srcVec[idx];
        auto const& dst = dstVec[idx];
        auto [srcChunkSize, srcBase, srcTotalLen, srcFound]
            = cachedLookup(src.getAddr(), src.getLen(), /*requireFullSpan=*/!isVram, localRegionMap, srcCache);
        auto [dstChunkSize, dstBase, dstTotalLen, dstFound]
            = cachedLookup(dst.getAddr(), dst.getLen(), /*requireFullSpan=*/!isVram, remoteRegionMap, dstCache);

        uintptr_t srcAddr = src.getAddr();
        uintptr_t dstAddr = dst.getAddr();
        size_t remaining = src.getLen();

        while (remaining > 0)
        {
            size_t srcPieceSize = remaining;
            if (srcChunkSize > 0)
            {
                srcPieceSize = srcChunkSize - static_cast<size_t>((srcAddr - srcBase) % srcChunkSize);
            }

            size_t dstPieceSize = remaining;
            if (dstChunkSize > 0)
            {
                dstPieceSize = dstChunkSize - static_cast<size_t>((dstAddr - dstBase) % dstChunkSize);
            }

            size_t pieceSize = std::min({remaining, srcPieceSize, dstPieceSize});
            emitPiece(srcAddr, dstAddr, pieceSize, src.getDeviceId(), dst.getDeviceId(), srcChunkSize, srcBase,
                srcTotalLen, dstChunkSize, dstBase, dstTotalLen, srcFound && dstFound);
            srcAddr += pieceSize;
            dstAddr += pieceSize;
            remaining -= pieceSize;
            ++numPieces;
        }
    }

    if (outSrc.size() != srcVec.size())
    {
        TLLM_LOG_DEBUG("VmmDescSplitter::splitAndCoalesceTransferDescs: %zu pairs -> %zu pieces -> %zu transfers",
            srcVec.size(), numPieces, outSrc.size());
    }

    return {MemoryDescs{srcDescs.getType(), std::move(outSrc)}, MemoryDescs{dstDescs.getType(), std::move(outDst)}};
}

MemoryDescs VmmDescSplitter::splitVmmDescs(MemoryDescs const& descs, size_t& detectedChunkSize)
{
    detectedChunkSize = 0;
    auto const& descVec = descs.getDescs();
    if (descVec.empty() || descs.getType() != MemoryType::kVRAM)
        return descs;

    std::vector<MemoryDesc> result;
    result.reserve(descVec.size());

    for (auto const& desc : descVec)
    {
        uintptr_t addr = desc.getAddr();
        size_t len = desc.getLen();
        uint32_t deviceId = desc.getDeviceId();

        if (len == 0)
            continue;

        // Query start and end of the descriptor
        CUdeviceptr startBase = 0;
        size_t startSize = 0;
        CUresult startErr = cuMemGetAddressRange(&startBase, &startSize, static_cast<CUdeviceptr>(addr));

        CUdeviceptr endBase = 0;
        size_t endSize = 0;
        CUresult endErr = cuMemGetAddressRange(&endBase, &endSize, static_cast<CUdeviceptr>(addr + len - 1));

        // If either query fails, or both are in the same allocation -> no split needed
        if (startErr != CUDA_SUCCESS || endErr != CUDA_SUCCESS || startBase == endBase)
        {
            result.emplace_back(addr, len, deviceId);
            continue;
        }

        // Multi-chunk VMM detected: use first chunk's size as uniform chunk size
        size_t chunkSize = startSize;

        TLLM_CHECK_WITH_INFO(endSize == chunkSize,
            "VMM chunk size mismatch: first chunk %zu bytes, last chunk %zu bytes. "
            "All VMM chunks must be the same size.",
            chunkSize, endSize);

        TLLM_CHECK_WITH_INFO(addr == static_cast<uintptr_t>(startBase),
            "VMM descriptor start address 0x%lx does not match chunk base 0x%lx. "
            "Descriptor must start at a chunk boundary.",
            static_cast<unsigned long>(addr), static_cast<unsigned long>(startBase));

        if (detectedChunkSize > 0)
        {
            TLLM_CHECK_WITH_INFO(chunkSize == detectedChunkSize,
                "Inconsistent VMM chunk sizes across descriptors: %zu vs %zu. "
                "All VMM pools must use the same chunk size.",
                chunkSize, detectedChunkSize);
        }
        detectedChunkSize = chunkSize;

        uintptr_t current = addr;
        size_t remaining = len;

        while (remaining > 0)
        {
            size_t offsetInChunk = static_cast<size_t>((current - static_cast<uintptr_t>(startBase)) % chunkSize);
            size_t pieceSize = std::min(remaining, chunkSize - offsetInChunk);
            result.emplace_back(current, pieceSize, deviceId);
            current += pieceSize;
            remaining -= pieceSize;
        }
    }

    if (result.size() != descVec.size())
    {
        TLLM_LOG_DEBUG("VmmDescSplitter::splitVmmDescs: split %zu -> %zu VRAM entries (chunkSize=%zu)", descVec.size(),
            result.size(), detectedChunkSize);
    }

    return MemoryDescs{descs.getType(), std::move(result)};
}

VramRegionMap VmmDescSplitter::detectVramRegionMap(MemoryDescs const& descs)
{
    VramRegionMap regionMap;
    if (descs.getType() != MemoryType::kVRAM)
        return regionMap;

    for (auto const& desc : descs.getDescs())
    {
        uintptr_t addr = desc.getAddr();
        size_t len = desc.getLen();
        size_t chunkSize = 0;

        if (len > 1)
        {
            CUdeviceptr startBase = 0, endBase = 0;
            size_t startSize = 0, endSize = 0;
            CUresult startErr = cuMemGetAddressRange(&startBase, &startSize, static_cast<CUdeviceptr>(addr));
            CUresult endErr = cuMemGetAddressRange(&endBase, &endSize, static_cast<CUdeviceptr>(addr + len - 1));
            if (startErr == CUDA_SUCCESS && endErr == CUDA_SUCCESS && startBase != endBase)
            {
                chunkSize = startSize;
            }
        }

        regionMap[addr] = {len, chunkSize};
    }
    return regionMap;
}

} // namespace tensorrt_llm::executor::kv_cache
