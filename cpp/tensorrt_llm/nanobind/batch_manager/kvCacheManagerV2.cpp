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

#include "tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.h"

#include "kv_cache_manager_v2/batch.h"
#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/chainAway.h"
#include "kv_cache_manager_v2/coldPageCodec.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/config.h"
#include "kv_cache_manager_v2/cudaVirtMem.h"
#include "kv_cache_manager_v2/eventManager.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/introspection.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/stats.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/streamingEventSink.h"
#include "kv_cache_manager_v2/utils/optionalGilRelease.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace kv = tensorrt_llm::batch_manager::kv_cache_manager_v2;

namespace tensorrt_llm::nanobind::batch_manager
{
namespace
{

//! A DLPack view keeps the batch's device allocation alive without importing torch.
struct BatchDeviceArray
{
    std::shared_ptr<kv::Batch> batch;
    kv::LayerGroupId group;
    bool counts;
};

// Exposed via introspection sub-module for tests.
class TestPaddingColdPageCodec final : public kv::IKvCacheColdPageCodec
{
public:
    explicit TestPaddingColdPageCodec(std::map<int, size_t> coldPageBytesByLayer)
        : mColdPageBytesByLayer(std::move(coldPageBytesByLayer))
    {
    }

    bool configure(kv::PoolGroupDesc const* gpuDescs, kv::PoolGroupIndex numGpuDescs) noexcept override
    {
        try
        {
            if (gpuDescs == nullptr || numGpuDescs <= kv::PoolGroupIndex{0})
            {
                return false;
            }

            kv::LifeCycleId numLifeCycles{0};
            for (kv::PoolGroupIndex poolGroup{0}; poolGroup < numGpuDescs; ++poolGroup)
            {
                for (auto const& variant : gpuDescs[poolGroup.value()].slotDesc.variants)
                {
                    if (variant.lifeCycleId.value() < 0)
                    {
                        return false;
                    }
                    numLifeCycles = std::max(numLifeCycles, kv::LifeCycleId{variant.lifeCycleId.value() + 1});
                }
            }
            mLayouts = kv::TypedVec<kv::LifeCycleId, Layout>(numLifeCycles);

            for (kv::PoolGroupIndex poolGroup{0}; poolGroup < numGpuDescs; ++poolGroup)
            {
                auto const& desc = gpuDescs[poolGroup.value()];
                if (desc.poolGroupIndex != poolGroup || desc.pools.size() != kv::PoolIndex{1})
                {
                    return false;
                }
                auto const& pool = desc.pools[kv::PoolIndex{0}];
                for (auto const& variant : desc.slotDesc.variants)
                {
                    if (variant.coalescedBuffers.size() != kv::PoolIndex{1})
                    {
                        return false;
                    }
                    auto const& buffer = variant.coalescedBuffers[kv::PoolIndex{0}];
                    if (buffer.bufferIds.size() != 1 || buffer.size() != pool.slotBytes)
                    {
                        return false;
                    }
                    auto const coldBytes = mColdPageBytesByLayer.find(buffer.bufferIds.front().layerId);
                    if (coldBytes == mColdPageBytesByLayer.end() || coldBytes->second < pool.slotBytes)
                    {
                        return false;
                    }
                    mLayouts.at(variant.lifeCycleId) = Layout{pool.baseAddress, pool.slotBytes, coldBytes->second};
                }
            }
            return std::all_of(
                mLayouts.begin(), mLayouts.end(), [](Layout const& layout) { return layout.hotBase != 0; });
        }
        catch (...)
        {
            return false;
        }
    }

    size_t queryColdPageBytes(kv::LayerGroupId layerGroupId) const noexcept override
    {
        auto const* layout = findLayout(layerGroupId);
        return layout == nullptr ? 0 : layout->coldPageBytes;
    }

    kv::PageIndexLocation queryPageIndexLocation(kv::LayerGroupId layerGroupId) const noexcept override
    {
        return findLayout(layerGroupId) == nullptr ? kv::PageIndexLocation::kBadLocation : kv::PageIndexLocation::kHost;
    }

    bool encode(kv::LayerGroupId layerGroupId, void* dstBasePtr, kv::PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept override
    {
        return transform(layerGroupId, dstBasePtr, pageIndices, numBasePages, stream, true);
    }

    bool decode(kv::LayerGroupId layerGroupId, void const* srcBasePtr, kv::PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept override
    {
        return transform(layerGroupId, srcBasePtr, pageIndices, numBasePages, stream, false);
    }

private:
    struct Layout
    {
        kv::MemAddress hotBase = 0;
        size_t hotPageBytes = 0;
        size_t coldPageBytes = 0;
    };

    Layout const* findLayout(kv::LayerGroupId layerGroupId) const noexcept
    {
        if (layerGroupId.value() < 0 || layerGroupId >= mLayouts.size())
        {
            return nullptr;
        }
        auto const& layout = mLayouts.at(layerGroupId);
        return layout.hotBase == 0 ? nullptr : &layout;
    }

    bool transform(kv::LayerGroupId layerGroupId, void const* coldBasePtr, kv::PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream, bool encode) const noexcept
    {
        auto const* layout = findLayout(layerGroupId);
        if (numBasePages == 0)
        {
            return layout != nullptr;
        }
        if (layout == nullptr || coldBasePtr == nullptr || pageIndices == nullptr || stream == nullptr)
        {
            return false;
        }

        auto* const coldBase = static_cast<std::byte*>(const_cast<void*>(coldBasePtr));
        auto* const hotBase = reinterpret_cast<std::byte*>(layout->hotBase);
        for (size_t page = 0; page < numBasePages; ++page)
        {
            auto const [dst, src] = pageIndices[page];
            if (dst < 0 || src < 0)
            {
                return false;
            }
            auto* const hotPtr = hotBase + static_cast<size_t>(encode ? src : dst) * layout->hotPageBytes;
            auto* const coldPtr = coldBase + static_cast<size_t>(encode ? dst : src) * layout->coldPageBytes;
            if (cudaMemcpyAsync(encode ? coldPtr : hotPtr, encode ? hotPtr : coldPtr, layout->hotPageBytes,
                    cudaMemcpyDefault, stream)
                != cudaSuccess)
            {
                return false;
            }
            size_t const paddingBytes = layout->coldPageBytes - layout->hotPageBytes;
            if (encode && paddingBytes > 0
                && cudaMemsetAsync(coldPtr + layout->hotPageBytes, 0, paddingBytes, stream) != cudaSuccess)
            {
                return false;
            }
        }
        return true;
    }

    std::map<int, size_t> mColdPageBytesByLayer;
    kv::TypedVec<kv::LifeCycleId, Layout> mLayouts;
};

} // namespace

// Helper: convert a Python iterable of int|bytes to a token vector, and report
// whether it is digest-free (knownNoDigest). A normal int becomes a 31-bit token id
// (range-checked); 32 bytes become a digest. The digest-free flag is computed for free
// here while iterating, feeding the hashing fast path. Python contract: `int | bytes(32)`.
static std::pair<std::vector<kv::TokenIdExt>, bool> castTokenIterable(nb::handle tokens)
{
    std::vector<kv::TokenIdExt> vec;
    bool knownNoDigest = true;
    for (auto item : nb::cast<nb::iterable>(tokens))
    {
        if (nb::isinstance<nb::bytes>(item))
        {
            auto b = nb::cast<nb::bytes>(item);
            if (nb::len(b) != kv::kDIGEST_LEN)
            {
                throw std::invalid_argument("Token bytes must have length kDIGEST_LEN");
            }
            kv::Digest digest;
            std::memcpy(digest.data(), b.c_str(), kv::kDIGEST_LEN);
            vec.emplace_back(digest);
            knownNoDigest = false;
        }
        else
        {
            auto const tokenId = nb::cast<int64_t>(item);
            if (tokenId < 0 || tokenId > static_cast<int64_t>(kv::TokenIdExt::kMaxValue))
            {
                throw std::invalid_argument("Token id out of range [0, 2^31)");
            }
            vec.emplace_back(static_cast<kv::TokenId>(tokenId));
        }
    }
    return {std::move(vec), knownNoDigest};
}

// Zero-copy-friendly token ingestion. Invokes fn(TokenSpan, knownNoDigest) with a non-owning
// view of the tokens; fn must consume it synchronously (it may release the GIL — the backing
// buffer must outlive the call).
//
// Fast path: a contiguous 1-D int32 CPU buffer (numpy view, memoryview, array.array, torch CPU
// tensor) is reinterpret_cast to TokenIdExt const* — no copy, no per-token boxing — since a normal
// token id is bit-identical to a 4-byte TokenIdExt (see tokenIdExt.h). convert=false keeps it
// strictly zero-copy; a non-int32 / non-contiguous input falls through.
//
// Fallback: any int|bytes(32) iterable via castTokenIterable — the multimodal/digest path.
template <class Fn>
static auto withTokens(nb::handle tokens, Fn&& fn)
{
    nb::ndarray<int32_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu> arr;
    if (nb::try_cast(tokens, arr, /*convert=*/false))
    {
        auto const count = static_cast<int32_t>(arr.shape(0));
        auto const* raw = arr.data();
        // Every element must be a normal id (high/digest bit clear); a negative int32 would look
        // like a pooled digest (see tokenIdExt.h) and corrupt the hash. Digests never reach here —
        // they take the fallback — so knownNoDigest=true holds; this asserts it in debug builds.
        TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(raw, raw + count, [](int32_t id) { return id >= 0; }),
            "token id must be in [0, 2^31) for the zero-copy path");
        // Sound reinterpret: TokenIdExt is bit-identical to its int32 id (tokenIdExt.h) and this
        // buffer is only ever read const (never written through the alias).
        auto const* data = reinterpret_cast<kv::TokenIdExt const*>(raw);
        return fn(kv::TokenSpan{data, count}, /*knownNoDigest=*/true);
    }
    auto [vec, knownNoDigest] = castTokenIterable(tokens);
    return fn(kv::toSpan(vec), knownNoDigest);
}

static kv::TypedVec<kv::PoolIndex, size_t> typedPoolSizeList(std::vector<size_t> const& slotSizeList)
{
    return kv::TypedVec<kv::PoolIndex, size_t>{slotSizeList};
}

static kv::TypedVec<kv::PoolGroupIndex, kv::TypedVec<kv::PoolIndex, size_t>> typedSlotSizeLists(
    std::vector<std::vector<size_t>> const& slotSizeLists)
{
    kv::TypedVec<kv::PoolGroupIndex, kv::TypedVec<kv::PoolIndex, size_t>> result;
    for (auto const& slotSizeList : slotSizeLists)
    {
        result.push_back(typedPoolSizeList(slotSizeList));
    }
    return result;
}

static kv::TypedVec<kv::PoolGroupIndex, kv::SlotCount> typedSlotCounts(std::vector<kv::SlotCount> const& slotCounts)
{
    kv::TypedVec<kv::PoolGroupIndex, kv::SlotCount> result;
    for (kv::SlotCount slotCount : slotCounts)
    {
        if (slotCount < 0)
        {
            throw std::invalid_argument("slot counts must be non-negative");
        }
        result.push_back(slotCount);
    }
    return result;
}

static nb::object castLifeCycle(kv::LifeCycle const& lifeCycle)
{
    return std::visit([](auto const& concreteLifeCycle) { return nb::cast(concreteLifeCycle); }, lifeCycle);
}

namespace
{
//! Native SWA-endpoint page priority (TRTLLM_KV_NATIVE_SWA_PRIORITY): the Python `_swa_endpoint_priority` /
//! `priority_with_branch` closures of kv_cache_manager_v2.py, evaluated in C++ for every new page, without the GIL.
//! The fields the Python cells carry (fork point, branch point, a session-lease retarget) are atomics the Python side
//! sets through the bound object; a page reads them under the manager lock like the closure reads its cells.
struct SwaEndpointPriorityState
{
    std::atomic<int64_t> promptLength;
    int64_t tokensPerBlock;
    int64_t rewindTokens;
    std::atomic<bool> hasFork;
    std::atomic<int64_t> forkPoint{0};    // the fork cell's value (0 = unset, as `fork_point[0]`)
    std::atomic<bool> hasBranch;
    std::atomic<int64_t> branchPoint{-1}; // -1 = None
    //! Tests: every value a page got through the C++ callback, as (ordinal, window or -1, sink blocks, priority).
    std::atomic<bool> traceOn{false};
    std::mutex traceMutex;
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> trace;

    void record(int64_t ordinal, std::optional<int64_t> window, int64_t sinks, kv::Priority value)
    {
        if (traceOn.load(std::memory_order_relaxed))
        {
            std::lock_guard<std::mutex> guard(traceMutex);
            trace.emplace_back(ordinal, window.value_or(-1), sinks, static_cast<int64_t>(value));
        }
    }

    SwaEndpointPriorityState(int64_t prompt, int64_t tpb, int64_t rewind, bool fork, bool branch)
        : promptLength(prompt)
        , tokensPerBlock(tpb)
        , rewindTokens(rewind)
        , hasFork(fork)
        , hasBranch(branch)
    {
    }

    //! `priority(ordinal, life_cycle)` [+ `priority_with_branch`]: 35 for a life cycle that is not a sliding-window
    //! attention one, 70 for sink blocks and the endpoint (fork, branch) windows, else 0.
    kv::Priority evaluate(int64_t ordinal, bool isAttn, std::optional<int64_t> windowSize, int64_t numSinkBlocks) const
    {
        if (!isAttn || !windowSize.has_value())
        {
            return 35;
        }
        int64_t const window = *windowSize;
        int64_t const tpb = tokensPerBlock;
        int64_t const prompt = promptLength.load(std::memory_order_relaxed);
        int64_t const firstProtected = std::max<int64_t>(0, prompt - rewindTokens - window);
        int64_t const blockStart = ordinal * tpb;
        int64_t const blockEnd = blockStart + tpb;
        kv::Priority value = 0;
        if (ordinal < numSinkBlocks || (blockStart < prompt && blockEnd > firstProtected))
        {
            value = 70;
        }
        else if (hasFork.load(std::memory_order_relaxed))
        {
            int64_t const fork = forkPoint.load(std::memory_order_relaxed);
            if (fork > 0 && blockStart < fork && blockEnd > std::max<int64_t>(0, fork - window - tpb))
            {
                value = 70;
            }
        }
        if (value == 0 && hasBranch.load(std::memory_order_relaxed))
        {
            int64_t const point = branchPoint.load(std::memory_order_relaxed);
            if (point >= 0 && blockStart < point && blockStart + tpb > point - window)
            {
                return 70;
            }
        }
        return value;
    }
};

//! The bound object (`SwaEndpointPriority`) shares its state with every priority callback made from it.
struct SwaEndpointPriority
{
    std::shared_ptr<SwaEndpointPriorityState> state;
};
} // namespace

static kv::KvCache::PriorityCb castPriorityCallback(kv::KvCacheManager const& manager, nb::object callback)
{
    if (callback.is_none())
    {
        return {};
    }
    if (nb::isinstance<SwaEndpointPriority>(callback))
    {
        // Native policy: no Python call (and no GIL) per page. Same values as the Python closure.
        std::shared_ptr<SwaEndpointPriorityState> state = nb::cast<SwaEndpointPriority const&>(callback).state;
        kv::LifeCycleRegistry const* lifeCycles = &manager.lifeCycles();
        return [state = std::move(state), lifeCycles](kv::BlockOrdinal ordinal, kv::LifeCycleId lifeCycleId)
        {
            kv::LifeCycle const& lifeCycle = lifeCycles->getLifeCycle(lifeCycleId);
            if (auto const* attn = std::get_if<kv::AttnLifeCycle>(&lifeCycle))
            {
                std::optional<int64_t> window;
                if (attn->windowSize.has_value())
                {
                    window = static_cast<int64_t>(*attn->windowSize);
                }
                kv::Priority const value
                    = state->evaluate(static_cast<int64_t>(ordinal.value()), true, window, attn->numSinkBlocks);
                state->record(static_cast<int64_t>(ordinal.value()), window, attn->numSinkBlocks, value);
                return value;
            }
            kv::Priority const value = state->evaluate(static_cast<int64_t>(ordinal.value()), false, std::nullopt, 0);
            state->record(static_cast<int64_t>(ordinal.value()), std::nullopt, -1, value);
            return value;
        };
    }
    if (!PyCallable_Check(callback.ptr()))
    {
        throw std::invalid_argument("custom_priority_callback must be callable");
    }

    kv::LifeCycleRegistry const* lifeCycles = &manager.lifeCycles();
    return [callback = std::move(callback), lifeCycles](kv::BlockOrdinal ordinal, kv::LifeCycleId lifeCycleId)
    {
        nb::gil_scoped_acquire acquire;
        return nb::cast<kv::Priority>(callback(ordinal.value(), castLifeCycle(lifeCycles->getLifeCycle(lifeCycleId))));
    };
}

static nb::tuple bufferIdTuple(kv::BufferId const& self)
{
    return nb::make_tuple(self.layerId, self.role);
}

static nb::object optionalIntToObject(std::optional<std::uint64_t> value)
{
    if (!value.has_value())
    {
        return nb::none();
    }
    return nb::cast(*value);
}

static nb::tuple reuseScopeTuple(kv::ReuseScope const& self)
{
    return nb::make_tuple(optionalIntToObject(self.loraId), optionalIntToObject(self.salt));
}

static nb::list tokenList(std::vector<kv::TokenIdExt> const& tokens)
{
    nb::list result;
    for (auto const& tok : tokens)
    {
        if (!tok.isDigest())
        {
            result.append(tok.tokenId());
        }
        else
        {
            auto const& digest = tok.digest();
            result.append(nb::bytes(reinterpret_cast<char const*>(digest.data()), digest.size()));
        }
    }
    return result;
}

static nb::list committedTokensList(kv::KvCache const& self)
{
    return tokenList(self.committedTokens());
}

static nb::bytes digestBytes(kv::Digest const& digest)
{
    return nb::bytes(reinterpret_cast<char const*>(digest.data()), digest.size());
}

static kv::Digest castDigest(nb::handle value)
{
    if (!nb::isinstance<nb::bytes>(value))
    {
        throw std::invalid_argument("block hash must be bytes");
    }
    auto bytes = nb::cast<nb::bytes>(value);
    if (nb::len(bytes) != kv::kDIGEST_LEN)
    {
        throw std::invalid_argument("block hash bytes must have length kDIGEST_LEN");
    }
    kv::Digest digest;
    std::memcpy(digest.data(), bytes.c_str(), digest.size());
    return digest;
}

static bool hasDigestSize(nb::handle value)
{
    return nb::len(value) == kv::kDIGEST_LEN;
}

static kv::EventBlockHash castEventBlockHash(nb::handle value)
{
    if (PyLong_Check(value.ptr()))
    {
        return nb::cast<uint64_t>(value);
    }
    return nb::cast<std::string>(value);
}

static std::optional<kv::EventBlockHash> castOptionalEventBlockHash(nb::handle value)
{
    return value.is_none() ? std::nullopt : std::optional<kv::EventBlockHash>{castEventBlockHash(value)};
}

static std::vector<kv::KVCacheStoredBlockData> castStoredBlocks(nb::handle values)
{
    std::vector<kv::KVCacheStoredBlockData> result;
    for (nb::handle value : nb::cast<nb::iterable>(values))
    {
        result.push_back(nb::cast<kv::KVCacheStoredBlockData>(value));
    }
    return result;
}

static std::vector<kv::MmKey> castMmKeys(nb::handle values)
{
    std::vector<kv::MmKey> result;
    for (nb::handle value : nb::cast<nb::iterable>(values))
    {
        nb::tuple tuple = nb::cast<nb::tuple>(value);
        if (tuple.size() != 2 && tuple.size() != 3)
        {
            throw std::invalid_argument("mm_key must have two or three entries");
        }
        std::optional<std::string> uuid;
        if (tuple.size() == 3 && !tuple[2].is_none())
        {
            uuid = nb::cast<std::string>(tuple[2]);
        }
        if (!nb::isinstance<nb::bytes>(tuple[0]))
        {
            throw std::invalid_argument("mm_key hash must be bytes");
        }
        auto hash = nb::cast<nb::bytes>(tuple[0]);
        result.push_back(kv::MmKey{std::string(hash.c_str(), static_cast<size_t>(nb::len(hash))),
            nb::cast<int>(tuple[1]), std::move(uuid), tuple.size() == 3});
    }
    return result;
}

static nb::list castMmKeys(std::vector<kv::MmKey> const& mmKeys)
{
    nb::list result;
    for (auto const& mmKey : mmKeys)
    {
        auto hash = nb::bytes(mmKey.hash.data(), mmKey.hash.size());
        if (mmKey.hasUuidField)
        {
            result.append(nb::make_tuple(std::move(hash), mmKey.startOffset, mmKey.uuid));
        }
        else
        {
            result.append(nb::make_tuple(std::move(hash), mmKey.startOffset));
        }
    }
    return result;
}

static nb::list castMmKeys(kv::KVCacheStoredBlockData const& data)
{
    return castMmKeys(data.mmKeys);
}

static nb::list castStreamingMmKeys(kv::StreamingBlockStoredData const& data)
{
    nb::list result;
    for (auto const& mmKeys : data.mmKeys)
    {
        result.append(castMmKeys(mmKeys));
    }
    return result;
}

static nb::object castEventData(kv::KVCacheEventData const& data)
{
    return std::visit([](auto const& concreteData) { return nb::cast(concreteData); }, data);
}

static kv::KVCacheEventData castEventData(nb::handle data)
{
    if (nb::isinstance<kv::KVCacheCreatedData>(data))
    {
        return nb::cast<kv::KVCacheCreatedData>(data);
    }
    if (nb::isinstance<kv::KVCacheStoredData>(data))
    {
        return nb::cast<kv::KVCacheStoredData>(data);
    }
    if (nb::isinstance<kv::KVCacheRemovedData>(data))
    {
        return nb::cast<kv::KVCacheRemovedData>(data);
    }
    if (nb::isinstance<kv::KVCacheUpdatedData>(data))
    {
        return nb::cast<kv::KVCacheUpdatedData>(data);
    }
    throw std::invalid_argument("Unsupported KV cache event data type");
}

static std::string pythonHandleRepr(nb::handle value)
{
    nb::object result = nb::steal<nb::object>(PyObject_Repr(value.ptr()));
    if (!result)
    {
        throw nb::python_error();
    }
    return nb::cast<std::string>(result);
}

template <typename T>
static std::string pythonRepr(T const& value)
{
    return pythonHandleRepr(nb::cast(value));
}

class PythonAttentionDpGather
{
public:
    explicit PythonAttentionDpGather(nb::handle callback)
        : mCallback(callback.ptr())
    {
        Py_INCREF(mCallback);
    }

    ~PythonAttentionDpGather()
    {
        if (Py_IsInitialized())
        {
            nb::gil_scoped_acquire acquire;
            Py_DECREF(mCallback);
        }
    }

    PythonAttentionDpGather(PythonAttentionDpGather const&) = delete;
    PythonAttentionDpGather& operator=(PythonAttentionDpGather const&) = delete;

    std::vector<std::vector<kv::KVCacheEvent>> operator()(std::vector<kv::KVCacheEvent> const& events) const
    {
        nb::gil_scoped_acquire acquire;
        return nb::cast<std::vector<std::vector<kv::KVCacheEvent>>>(nb::borrow<nb::object>(mCallback)(events));
    }

private:
    PyObject* mCallback;
};

static kv::EventManager::AttentionDpGatherFn castAttentionDpGather(nb::handle callback)
{
    if (callback.is_none())
    {
        return {};
    }
    if (!PyCallable_Check(callback.ptr()))
    {
        throw std::invalid_argument("attention_dp_gather must be callable");
    }
    auto gather = std::make_shared<PythonAttentionDpGather>(callback);
    return [gather = std::move(gather)](std::vector<kv::KVCacheEvent> const& events) { return (*gather)(events); };
}

static nb::dict castIterationStatsByLifeCycle(kv::IterationStatsByLifeCycle const& statsByLifeCycle)
{
    nb::dict result;
    for (auto const& [lifeCycle, stats] : statsByLifeCycle)
    {
        result[nb::int_(lifeCycle.value())] = nb::cast(stats);
    }
    return result;
}

static nb::dict castSsmSnapshotIterationStatsByLifeCycle(
    kv::SsmSnapshotIterationStatsByLifeCycle const& statsByLifeCycle)
{
    nb::dict result;
    for (auto const& [lifeCycle, stats] : statsByLifeCycle)
    {
        result[nb::int_(lifeCycle.value())] = nb::cast(stats);
    }
    return result;
}

static nb::list castPeakBlockStats(kv::PeakBlockStatsByPoolGroup const& statsByPoolGroup)
{
    nb::list result;
    for (auto const& stats : statsByPoolGroup)
    {
        result.append(nb::cast(stats));
    }
    return result;
}

static std::string statsDeltaRepr(kv::KVCacheStatsDelta const& stats)
{
    std::ostringstream stream;
    stream << "KVCacheStatsDelta(alloc_total_blocks=" << stats.allocTotalBlocks
           << ", alloc_new_blocks=" << stats.allocNewBlocks << ", reused_blocks=" << stats.reusedBlocks
           << ", missed_blocks=" << stats.missedBlocks << ')';
    return stream.str();
}

static std::string iterationStatsDeltaRepr(kv::KVCacheIterationStatsDelta const& stats)
{
    std::ostringstream stream;
    stream << "KVCacheIterationStatsDelta(iter_alloc_total_blocks=" << stats.iterAllocTotalBlocks
           << ", iter_alloc_new_blocks=" << stats.iterAllocNewBlocks
           << ", iter_reused_blocks=" << stats.iterReusedBlocks
           << ", iter_full_reused_blocks=" << stats.iterFullReusedBlocks
           << ", iter_partial_reused_blocks=" << stats.iterPartialReusedBlocks
           << ", iter_missed_blocks=" << stats.iterMissedBlocks
           << ", iter_gen_alloc_blocks=" << stats.iterGenAllocBlocks
           << ", iter_onboard_blocks=" << stats.iterOnboardBlocks << ", iter_onboard_bytes=" << stats.iterOnboardBytes
           << ", iter_offload_blocks=" << stats.iterOffloadBlocks << ", iter_offload_bytes=" << stats.iterOffloadBytes
           << ", iter_intra_device_copy_blocks=" << stats.iterIntraDeviceCopyBlocks
           << ", iter_intra_device_copy_bytes=" << stats.iterIntraDeviceCopyBytes
           << ", iter_host_dropped_blocks=" << stats.iterHostDroppedBlocks
           << ", iter_host_dropped_bytes=" << stats.iterHostDroppedBytes << ')';
    return stream.str();
}

static std::string ssmSnapshotStatsDeltaRepr(kv::SsmSnapshotIterationStatsDelta const& stats)
{
    std::ostringstream stream;
    stream << "SsmSnapshotIterationStatsDelta(iter_snapshot_lookups=" << stats.iterSnapshotLookups
           << ", iter_snapshot_hits=" << stats.iterSnapshotHits << ", iter_snapshot_misses=" << stats.iterSnapshotMisses
           << ", iter_reused_tokens=" << stats.iterReusedTokens << ", iter_unreused_tokens=" << stats.iterUnreusedTokens
           << ", iter_aligned_snapshot_hits=" << stats.iterAlignedSnapshotHits
           << ", iter_unaligned_snapshot_hits=" << stats.iterUnalignedSnapshotHits << ')';
    return stream.str();
}

static std::string peakBlockStatsRepr(kv::PoolGroupPeakBlockStats const& stats)
{
    std::ostringstream stream;
    stream << "PoolGroupPeakBlockStats(available=" << stats.available << ", unavailable=" << stats.unavailable
           << ", evictable=" << stats.evictable << ')';
    return stream.str();
}

static nb::object castRequestIds(std::unordered_set<kv::RequestIdType> const& requestIds)
{
    nb::object result = nb::module_::import_("builtins").attr("set")();
    for (kv::RequestIdType const requestId : requestIds)
    {
        result.attr("add")(requestId);
    }
    return result;
}

static std::optional<std::uint64_t> castOptionalIntAttr(nb::handle obj, char const* attrName)
{
    nb::object attr = nb::steal(PyObject_GetAttrString(obj.ptr(), attrName));
    if (!attr)
    {
        throw nb::python_error();
    }
    if (attr.is_none())
    {
        return std::nullopt;
    }
    return nb::cast<std::uint64_t>(attr);
}

static kv::ReuseScope castReuseScope(nb::object reuseScope)
{
    if (reuseScope.is_none())
    {
        return {};
    }
    if (nb::isinstance<kv::ReuseScope>(reuseScope))
    {
        return nb::cast<kv::ReuseScope>(reuseScope);
    }
    // Backward-compatible bridge for old callers that still pass lora_task_id as the first argument.
    if (PyLong_Check(reuseScope.ptr()))
    {
        return {nb::cast<kv::LoraTaskIdType>(reuseScope), std::nullopt};
    }
    if (PyObject_HasAttrString(reuseScope.ptr(), "lora_id") && PyObject_HasAttrString(reuseScope.ptr(), "salt"))
    {
        return {castOptionalIntAttr(reuseScope, "lora_id"), castOptionalIntAttr(reuseScope, "salt")};
    }
    throw std::invalid_argument(
        "reuse_scope must be None, ReuseScope, an int lora_task_id, or an object with lora_id and salt");
}

class EventManagerTestBlock
{
public:
    EventManagerTestBlock(kv::SharedPtr<kv::Block> block_, std::vector<kv::SharedPtr<kv::CommittedPage>> pages_)
        : block(std::move(block_))
        , pages(std::move(pages_))
    {
    }

    ~EventManagerTestBlock()
    {
        try
        {
            close();
        }
        catch (...)
        {
        }
    }

    void close()
    {
        for (auto const& page : pages)
        {
            block->unlinkPage(page->lifeCycle, page.get());
        }
        pages.clear();
    }

    kv::SharedPtr<kv::Block> block;
    std::vector<kv::SharedPtr<kv::CommittedPage>> pages;
};

// Lazy Python iterator over a token sequence's blockchain keys. Each __next__ pulls
// one key from the C++ generator (one SHA-256 hash), so a caller that stops early
// (e.g. on the first cache-key mismatch) skips the remaining hashing. Yields
// (token_block, key) pairs matching Python's sequence_to_blockchain_keys: root
// ([], reuseScope digest) first, then one per tokensPerBlock chunk.
class BlockchainKeyIterator
{
public:
    BlockchainKeyIterator(
        int tokensPerBlock, kv::ReuseScope const& reuseScope, std::vector<kv::TokenIdExt> tokens, bool knownNoDigest)
        : mTokens(std::move(tokens))
        , mGen(kv::sequenceToBlockchainKeys(tokensPerBlock, reuseScope, mTokens.data(), mTokens.size(), knownNoDigest))
    {
    }

    nb::object next()
    {
        std::optional<kv::BlockchainKeyStep> const step = mGen();
        if (!step)
        {
            throw nb::stop_iteration();
        }
        nb::bytes keyBytes(reinterpret_cast<char const*>(step->key.data()), step->key.size());
        // The step carries its token range, so the root naturally yields the empty [0,0) block.
        std::vector<kv::TokenIdExt> block(mTokens.begin() + static_cast<ptrdiff_t>(step->tokens.beg),
            mTokens.begin() + static_cast<ptrdiff_t>(step->tokens.end));
        return nb::make_tuple(tokenList(block), std::move(keyBytes));
    }

private:
    // Concrete generator (closure) type — sequenceToBlockchainKeys's return type is
    // fixed, so decltype deduces it directly, avoiding std::function's type erasure and
    // per-iterator heap allocation (the closure captures a 32-byte key, over the SBO limit).
    using KeyGen = decltype(kv::sequenceToBlockchainKeys(std::declval<int>(), std::declval<kv::ReuseScope>(),
        std::declval<kv::TokenIdExt const*>(), std::declval<size_t>(), std::declval<bool>()));

    std::vector<kv::TokenIdExt> mTokens; // owned; mGen holds a stable pointer into it
    KeyGen mGen;                         // declared after mTokens (init order)
};

// nanobind move-constructs the iterator from the factory return; that must stay valid,
// since mGen captures mTokens.data() and vector-move preserves the buffer address. Adding
// a non-movable member would silently force a copy and dangle that pointer — forbid it.
static_assert(std::is_move_constructible_v<BlockchainKeyIterator>,
    "BlockchainKeyIterator must be move-constructible (mGen captures mTokens.data())");

namespace
{
//! Supplies kv_cache_manager_v2's GIL hooks. Py_IsInitialized() is safe without an interpreter, and
//! PyGILState_Check() answers the question that matters: does *this* thread hold the GIL right now.
void* releaseGilIfHeld() noexcept
{
    if (Py_IsInitialized() != 0 && PyGILState_Check() != 0)
    {
        return PyEval_SaveThread();
    }
    return nullptr;
}

void restoreGil(void* token) noexcept
{
    PyEval_RestoreThread(static_cast<PyThreadState*>(token));
}

// Static storage duration: the core holds this pointer for the lifetime of the process.
constexpr kv::GilHooks kGilHooks{&releaseGilIfHeld, &restoreGil};
} // namespace

void KvCacheManagerV2Bindings::initBindings(nb::module_& m)
{
    // Let the core release the GIL from destructors without depending on the Python C API.
    kv::setGilHooks(&kGilHooks);

    // Export the C++ debug mode as an immutable Python bool snapshot.
    m.attr("NDEBUG") = nb::bool_(!kv::gDebug);

    // ---- Exceptions --------------------------------------------------------
    static nb::object sOutOfMemoryError = nb::exception<kv::OutOfMemoryError>(m, "OutOfMemoryError");
    static nb::object sHostOOMError = nb::exception<kv::HostOOMError>(m, "HostOOMError", sOutOfMemoryError);
    static nb::object sDiskOOMError = nb::exception<kv::DiskOOMError>(m, "DiskOOMError", sOutOfMemoryError);
    static nb::object sCuOOMError = nb::exception<kv::CuOOMError>(m, "CuOOMError", sOutOfMemoryError);
    static nb::object sLogicError = nb::exception<kv::LogicError>(m, "LogicError");
    static nb::object sResourceBusyError = nb::exception<kv::ResourceBusyError>(m, "ResourceBusyError");
    static nb::object sOutOfPagesError = nb::exception<kv::OutOfPagesError>(m, "OutOfPagesError");
    static nb::object sCuError = nb::exception<kv::CuError>(m, "CuError");
    static nb::object sCorruptedError = nb::exception<kv::CorruptedError>(m, "CorruptedError");
    // Default attribute so the class mirrors the pure-Python CuError surface.
    sCuError.attr("error_code") = nb::none();

    // Translate kv::CuError so the Python instance carries the numeric CUDA
    // error code (mirrors the pure-Python CuError.error_code). Registered after
    // the nb::exception<kv::CuError> auto-translator so it is tried first.
    nb::register_exception_translator(
        [](std::exception_ptr const& p, void*)
        {
            try
            {
                if (p)
                {
                    std::rethrow_exception(p);
                }
            }
            catch (kv::CuError const& e)
            {
                nb::object inst = sCuError(nb::str(e.what()));
                // Match Python's error_code type (cuda.bindings.driver.CUresult)
                // when available; fall back to a plain int otherwise.
                nb::object code;
                try
                {
                    nb::object cuResult = nb::module_::import_("cuda.bindings.driver").attr("CUresult");
                    code = cuResult(static_cast<int>(e.errorCode));
                }
                catch (nb::python_error const&)
                {
                    PyErr_Clear();
                    code = nb::cast(static_cast<int>(e.errorCode));
                }
                inst.attr("error_code") = code;
                PyErr_SetObject(sCuError.ptr(), inst.ptr());
            }
        });

    // Map kv::AssertionError to Python's builtin AssertionError so shared tests see
    // the same exception type as the pure-Python backend (which uses `assert`).
    // Registered last so it is tried before the generic std::exception fallback.
    nb::register_exception_translator(
        [](std::exception_ptr const& p, void*)
        {
            try
            {
                if (p)
                {
                    std::rethrow_exception(p);
                }
            }
            catch (kv::AssertionError const& e)
            {
                PyErr_SetString(PyExc_AssertionError, e.what());
            }
        });

    // ---- Enums -------------------------------------------------------------
    nb::enum_<kv::PageStatus>(m, "PageStatus")
        .value("LOCKED", kv::PageStatus::LOCKED)
        .value("HELD", kv::PageStatus::HELD)
        .value("DROPPABLE", kv::PageStatus::DROPPABLE)
        .export_values();

    nb::enum_<kv::CacheTier>(m, "CacheTier")
        .value("GPU_MEM", kv::CacheTier::GPU_MEM)
        .value("HOST_MEM", kv::CacheTier::HOST_MEM)
        .value("DISK", kv::CacheTier::DISK)
        .export_values();

    // ---- KvCache::Status enum (also accessible as _KVCache.Status) ---------
    auto kvCacheStatus = nb::enum_<kv::KvCache::Status>(m, "KvCacheStatus")
                             .value("ACTIVE", kv::KvCache::Status::ACTIVE)
                             .value("SUSPENDED", kv::KvCache::Status::SUSPENDED)
                             .value("CLOSED", kv::KvCache::Status::CLOSED);

    // ---- KV cache events ----------------------------------------------------
    nb::class_<kv::UniqueToken>(m, "UniqueToken")
        .def(nb::init<kv::EventTokenId, int64_t>(), nb::arg("token_id"), nb::arg("token_extra_id") = 0)
        .def_ro("token_id", &kv::UniqueToken::tokenId)
        .def_ro("token_extra_id", &kv::UniqueToken::tokenExtraId)
        .def("__eq__", &kv::UniqueToken::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::UniqueToken const& self)
            {
                return "UniqueToken(token_id=" + pythonRepr(self.tokenId)
                    + ", token_extra_id=" + pythonRepr(self.tokenExtraId) + ")";
            })
        .def("__reduce__",
            [](kv::UniqueToken const& self)
            { return nb::make_tuple(nb::type<kv::UniqueToken>(), nb::make_tuple(self.tokenId, self.tokenExtraId)); });

    nb::class_<kv::KVCacheCreatedData>(m, "KVCacheCreatedData")
        .def(nb::init<std::vector<int>>(), nb::arg("num_blocks_per_cache_level"))
        .def_ro("num_blocks_per_cache_level", &kv::KVCacheCreatedData::numBlocksPerCacheLevel)
        .def("__eq__", &kv::KVCacheCreatedData::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheCreatedData const& self) {
                return "KVCacheCreatedData(num_blocks_per_cache_level=" + pythonRepr(self.numBlocksPerCacheLevel) + ")";
            })
        .def("__reduce__",
            [](kv::KVCacheCreatedData const& self) {
                return nb::make_tuple(nb::type<kv::KVCacheCreatedData>(), nb::make_tuple(self.numBlocksPerCacheLevel));
            });

    nb::class_<kv::KVCacheStoredBlockData>(m, "KVCacheStoredBlockData")
        .def(
            "__init__",
            [](kv::KVCacheStoredBlockData* self, kv::EventBlockHash blockHash, std::vector<kv::UniqueToken> tokens,
                int cacheLevel, int priority, nb::handle mmKeys, std::optional<std::string> cacheSalt)
            {
                new (self) kv::KVCacheStoredBlockData{std::move(blockHash), std::move(tokens), cacheLevel, priority,
                    castMmKeys(mmKeys), std::move(cacheSalt)};
            },
            nb::arg("block_hash"), nb::arg("tokens"), nb::arg("cache_level"), nb::arg("priority"),
            nb::arg("mm_keys") = nb::make_tuple(), nb::arg("cache_salt") = std::nullopt)
        .def_ro("block_hash", &kv::KVCacheStoredBlockData::blockHash)
        .def_ro("tokens", &kv::KVCacheStoredBlockData::tokens)
        .def_ro("cache_level", &kv::KVCacheStoredBlockData::cacheLevel)
        .def_ro("priority", &kv::KVCacheStoredBlockData::priority)
        .def_prop_ro("mm_keys", [](kv::KVCacheStoredBlockData const& self) { return castMmKeys(self); })
        .def_ro("cache_salt", &kv::KVCacheStoredBlockData::cacheSalt)
        .def("__eq__", &kv::KVCacheStoredBlockData::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheStoredBlockData const& self)
            {
                return "KVCacheStoredBlockData(block_hash=" + pythonRepr(self.blockHash)
                    + ", tokens=" + pythonRepr(self.tokens) + ", cache_level=" + pythonRepr(self.cacheLevel)
                    + ", priority=" + pythonRepr(self.priority) + ", mm_keys=" + pythonHandleRepr(castMmKeys(self))
                    + ", cache_salt=" + pythonRepr(self.cacheSalt) + ")";
            })
        .def("__reduce__",
            [](kv::KVCacheStoredBlockData const& self)
            {
                return nb::make_tuple(nb::type<kv::KVCacheStoredBlockData>(),
                    nb::make_tuple(
                        self.blockHash, self.tokens, self.cacheLevel, self.priority, castMmKeys(self), self.cacheSalt));
            });

    nb::class_<kv::KVCacheStoredData>(m, "KVCacheStoredData")
        .def(
            "__init__",
            [](kv::KVCacheStoredData* self, nb::object parentHash, nb::object blocks) {
                new (self) kv::KVCacheStoredData{castOptionalEventBlockHash(parentHash), castStoredBlocks(blocks)};
            },
            nb::arg("parent_hash").none(), nb::arg("blocks"))
        .def_ro("parent_hash", &kv::KVCacheStoredData::parentHash)
        .def_ro("blocks", &kv::KVCacheStoredData::blocks)
        .def("__eq__", &kv::KVCacheStoredData::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheStoredData const& self)
            {
                return "KVCacheStoredData(parent_hash=" + pythonRepr(self.parentHash)
                    + ", blocks=" + pythonRepr(self.blocks) + ")";
            })
        .def("__reduce__",
            [](kv::KVCacheStoredData const& self) {
                return nb::make_tuple(nb::type<kv::KVCacheStoredData>(), nb::make_tuple(self.parentHash, self.blocks));
            });

    nb::class_<kv::KVCacheRemovedData>(m, "KVCacheRemovedData")
        .def(nb::init<std::vector<kv::EventBlockHash>>(), nb::arg("block_hashes"))
        .def_ro("block_hashes", &kv::KVCacheRemovedData::blockHashes)
        .def("__eq__", &kv::KVCacheRemovedData::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheRemovedData const& self)
            { return "KVCacheRemovedData(block_hashes=" + pythonRepr(self.blockHashes) + ")"; })
        .def("__reduce__",
            [](kv::KVCacheRemovedData const& self)
            { return nb::make_tuple(nb::type<kv::KVCacheRemovedData>(), nb::make_tuple(self.blockHashes)); });

    nb::class_<kv::KVCacheEventDiff>(m, "KVCacheEventDiff")
        .def(nb::init<int, int>(), nb::arg("old_value"), nb::arg("new_value"))
        .def_ro("old_value", &kv::KVCacheEventDiff::oldValue)
        .def_ro("new_value", &kv::KVCacheEventDiff::newValue)
        .def("__eq__", &kv::KVCacheEventDiff::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheEventDiff const& self)
            {
                return "KVCacheEventDiff(old_value=" + pythonRepr(self.oldValue)
                    + ", new_value=" + pythonRepr(self.newValue) + ")";
            })
        .def("__reduce__",
            [](kv::KVCacheEventDiff const& self)
            { return nb::make_tuple(nb::type<kv::KVCacheEventDiff>(), nb::make_tuple(self.oldValue, self.newValue)); });

    nb::class_<kv::KVCacheUpdatedData>(m, "KVCacheUpdatedData")
        .def(nb::init<kv::EventBlockHash, std::optional<kv::KVCacheEventDiff>, std::optional<kv::KVCacheEventDiff>>(),
            nb::arg("block_hash"), nb::arg("cache_level").none(), nb::arg("priority").none())
        .def_ro("block_hash", &kv::KVCacheUpdatedData::blockHash)
        .def_ro("cache_level", &kv::KVCacheUpdatedData::cacheLevel)
        .def_ro("priority", &kv::KVCacheUpdatedData::priority)
        .def("__eq__", &kv::KVCacheUpdatedData::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheUpdatedData const& self)
            {
                return "KVCacheUpdatedData(block_hash=" + pythonRepr(self.blockHash)
                    + ", cache_level=" + pythonRepr(self.cacheLevel) + ", priority=" + pythonRepr(self.priority) + ")";
            })
        .def("__reduce__",
            [](kv::KVCacheUpdatedData const& self)
            {
                return nb::make_tuple(
                    nb::type<kv::KVCacheUpdatedData>(), nb::make_tuple(self.blockHash, self.cacheLevel, self.priority));
            });

    nb::class_<kv::KVCacheEvent>(m, "KVCacheEvent")
        .def(
            "__init__",
            [](kv::KVCacheEvent* self, int64_t eventId, nb::handle data, int windowSize,
                std::optional<std::string> hashAlgo, std::optional<int> attentionDpRank,
                kv::EventLayerGroupId layerGroupId)
            {
                new (self) kv::KVCacheEvent{
                    eventId, castEventData(data), windowSize, std::move(hashAlgo), attentionDpRank, layerGroupId};
            },
            nb::arg("event_id"), nb::arg("data"), nb::arg("window_size"), nb::arg("hash_algo") = std::nullopt,
            nb::arg("attention_dp_rank") = std::nullopt, nb::arg("layer_group_id") = std::nullopt)
        .def_ro("event_id", &kv::KVCacheEvent::eventId)
        .def_prop_ro("data", [](kv::KVCacheEvent const& self) { return castEventData(self.data); })
        .def_ro("window_size", &kv::KVCacheEvent::windowSize)
        .def_ro("hash_algo", &kv::KVCacheEvent::hashAlgo)
        .def_ro("attention_dp_rank", &kv::KVCacheEvent::attentionDpRank)
        .def_ro("layer_group_id", &kv::KVCacheEvent::layerGroupId)
        .def("__eq__", &kv::KVCacheEvent::operator==, nb::arg("other"))
        .def("__repr__",
            [](kv::KVCacheEvent const& self)
            {
                return "KVCacheEvent(event_id=" + pythonRepr(self.eventId) + ", data="
                    + pythonHandleRepr(castEventData(self.data)) + ", window_size=" + pythonRepr(self.windowSize)
                    + ", hash_algo=" + pythonRepr(self.hashAlgo) + ", attention_dp_rank="
                    + pythonRepr(self.attentionDpRank) + ", layer_group_id=" + pythonRepr(self.layerGroupId) + ")";
            })
        .def("__reduce__",
            [](kv::KVCacheEvent const& self)
            {
                return nb::make_tuple(nb::type<kv::KVCacheEvent>(),
                    nb::make_tuple(self.eventId, castEventData(self.data), self.windowSize, self.hashAlgo,
                        self.attentionDpRank, self.layerGroupId));
            });

    nb::class_<kv::EventSink>(m, "KVCacheEventSink");

    nb::class_<kv::StreamingBlockStoredData>(m, "StreamingBlockStoredData")
        .def_ro("block_hashes", &kv::StreamingBlockStoredData::blockHashes)
        .def_ro("parent_block_hash", &kv::StreamingBlockStoredData::parentBlockHash)
        .def_ro("token_ids", &kv::StreamingBlockStoredData::tokenIds)
        .def_ro("lora_id", &kv::StreamingBlockStoredData::loraId)
        .def_prop_ro("mm_keys", [](kv::StreamingBlockStoredData const& self) { return castStreamingMmKeys(self); });

    nb::class_<kv::StreamingBlockRemovedData>(m, "StreamingBlockRemovedData")
        .def_ro("block_hashes", &kv::StreamingBlockRemovedData::blockHashes);

    nb::class_<kv::StreamingEventStats>(m, "StreamingEventStats")
        .def_ro("stored_blocks", &kv::StreamingEventStats::storedBlocks)
        .def_ro("removed_blocks", &kv::StreamingEventStats::removedBlocks)
        .def_ro("partial_blocks_suppressed", &kv::StreamingEventStats::partialBlocksSuppressed)
        .def_ro("non_target_life_cycles_ignored", &kv::StreamingEventStats::nonTargetLifeCyclesIgnored)
        .def_ro("dropped_events", &kv::StreamingEventStats::droppedEvents);

    nb::class_<kv::StreamingEventSink, kv::EventSink>(m, "StreamingEventSink")
        .def(nb::init<int, std::optional<int>>(), nb::arg("max_entries") = 50'000,
            nb::arg("mm_token_id_offset") = std::nullopt)
        .def(
            "set_target_life_cycle",
            [](kv::StreamingEventSink& self, int lifeCycleId)
            { self.setTargetLifeCycle(kv::LifeCycleId{lifeCycleId}); },
            nb::arg("life_cycle_id"), nb::call_guard<nb::gil_scoped_release>())
        .def("drain_iteration_events", &kv::StreamingEventSink::drainIterationEvents,
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("stats", &kv::StreamingEventSink::getStats, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<kv::EventManager, kv::EventSink>(m, "KVCacheEventManager")
        .def(
            "__init__",
            [](kv::EventManager* self, int maxKvEventEntries, int windowSize, std::optional<int> attentionDpRank,
                nb::handle attentionDpGather, std::string hashAlgo, nb::handle windowSizeByLayerGroup,
                std::optional<int> mmTokenIdOffset)
            {
                std::map<int, int> windowSizes;
                if (!windowSizeByLayerGroup.is_none())
                {
                    windowSizes = nb::cast<std::map<int, int>>(windowSizeByLayerGroup);
                }
                new (self) kv::EventManager(maxKvEventEntries, windowSize, attentionDpRank,
                    castAttentionDpGather(attentionDpGather), std::move(hashAlgo), std::move(windowSizes),
                    mmTokenIdOffset);
            },
            nb::arg("max_kv_event_entries"), nb::kw_only(), nb::arg("window_size") = 0,
            nb::arg("attention_dp_rank") = std::nullopt, nb::arg("attention_dp_gather") = nb::none(),
            nb::arg("hash_algo") = "v2_sha256", nb::arg("window_size_by_layer_group").none() = nb::none(),
            nb::arg("mm_token_id_offset") = std::nullopt)
        .def("add_created_event", &kv::EventManager::addCreatedEvent, nb::arg("num_blocks_per_cache_level"),
            nb::arg("layer_group_ids") = std::nullopt, nb::call_guard<nb::gil_scoped_release>())
        .def("set_layer_group_window_sizes", &kv::EventManager::setLayerGroupWindowSizes, nb::arg("window_sizes"),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "add_stored_event",
            [](kv::EventManager& self, nb::object parentHash, nb::object blocks, kv::EventLayerGroupId layerGroupId)
            {
                self.addStoredEvent(
                    kv::KVCacheStoredData{castOptionalEventBlockHash(parentHash), castStoredBlocks(blocks)},
                    layerGroupId);
            },
            nb::arg("parent_hash").none(), nb::arg("blocks"), nb::arg("layer_group_id") = std::nullopt)
        .def(
            "add_removed_event",
            [](kv::EventManager& self, nb::handle blockHashes)
            {
                if (nb::isinstance<nb::bytes>(blockHashes))
                {
                    if (hasDigestSize(blockHashes))
                    {
                        self.addRemovedBlock(castDigest(blockHashes));
                    }
                    return;
                }
                if (PyLong_Check(blockHashes.ptr()) || nb::isinstance<nb::str>(blockHashes))
                {
                    self.addRemovedEvent({castEventBlockHash(blockHashes)});
                    return;
                }
                for (nb::handle blockHash : nb::cast<nb::iterable>(blockHashes))
                {
                    if (nb::isinstance<nb::bytes>(blockHash))
                    {
                        if (hasDigestSize(blockHash))
                        {
                            self.addRemovedBlock(castDigest(blockHash));
                        }
                    }
                    else
                    {
                        self.addRemovedEvent({castEventBlockHash(blockHash)});
                    }
                }
            },
            nb::arg("block_hashes"))
        .def(
            "add_removed_life_cycle_event",
            [](kv::EventManager& self, nb::handle blockHash, int lifeCycleId)
            {
                if (!nb::isinstance<nb::bytes>(blockHash))
                {
                    throw std::invalid_argument("block hash must be bytes");
                }
                if (hasDigestSize(blockHash))
                {
                    self.addRemovedLifeCycle(castDigest(blockHash), kv::LifeCycleId{lifeCycleId});
                }
            },
            nb::arg("block_hash"), nb::arg("life_cycle_id"))
        .def(
            "add_updated_event",
            [](kv::EventManager& self, nb::handle blockHash, std::optional<kv::KVCacheEventDiff> cacheLevel,
                std::optional<kv::KVCacheEventDiff> priority, kv::EventLayerGroupId layerGroupId)
            {
                if (!cacheLevel.has_value() && !priority.has_value())
                {
                    return;
                }
                if (nb::isinstance<nb::bytes>(blockHash))
                {
                    if (!hasDigestSize(blockHash))
                    {
                        return;
                    }
                    auto digest = castDigest(blockHash);
                    nb::gil_scoped_release release;
                    self.addUpdatedEvent(digest, cacheLevel, priority, layerGroupId);
                    return;
                }
                auto eventBlockHash = castEventBlockHash(blockHash);
                nb::gil_scoped_release release;
                self.addUpdatedEvent(std::move(eventBlockHash), cacheLevel, priority, layerGroupId);
            },
            nb::arg("block_hash"), nb::kw_only(), nb::arg("cache_level") = std::nullopt,
            nb::arg("priority") = std::nullopt, nb::arg("layer_group_id") = std::nullopt)
        .def(
            "flush_iteration_events", &kv::EventManager::flushIterationEvents, nb::call_guard<nb::gil_scoped_release>())
        .def("get_latest_events", &kv::EventManager::getLatestEvents, nb::arg("timeout_ms") = std::nullopt,
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("hash_algo", &kv::EventManager::hashAlgorithm)
        .def_prop_ro("_hash_algo", &kv::EventManager::hashAlgorithm)
        .def_static("_hash_block_key", &kv::EventManager::hashV1BlockKey, nb::arg("tokens"), nb::arg("parent_hash") = 0,
            nb::arg("lora_task_id") = std::nullopt, nb::arg("cache_salt_id") = std::nullopt);

    // ---- Statistics --------------------------------------------------------
    nb::class_<kv::KVCacheStatsDelta>(m, "KVCacheStatsDelta")
        .def(
            "__init__",
            [](kv::KVCacheStatsDelta* self, int64_t allocTotalBlocks, int64_t allocNewBlocks, int64_t reusedBlocks,
                int64_t missedBlocks)
            {
                new (self) kv::KVCacheStatsDelta{};
                self->allocTotalBlocks = allocTotalBlocks;
                self->allocNewBlocks = allocNewBlocks;
                self->reusedBlocks = reusedBlocks;
                self->missedBlocks = missedBlocks;
            },
            nb::arg("alloc_total_blocks") = 0, nb::arg("alloc_new_blocks") = 0, nb::arg("reused_blocks") = 0,
            nb::arg("missed_blocks") = 0)
        .def_rw("alloc_total_blocks", &kv::KVCacheStatsDelta::allocTotalBlocks)
        .def_rw("alloc_new_blocks", &kv::KVCacheStatsDelta::allocNewBlocks)
        .def_rw("reused_blocks", &kv::KVCacheStatsDelta::reusedBlocks)
        .def_rw("missed_blocks", &kv::KVCacheStatsDelta::missedBlocks)
        .def("add", &kv::KVCacheStatsDelta::add, nb::arg("other"))
        .def("subtract", &kv::KVCacheStatsDelta::subtract, nb::arg("other"))
        .def("clear", &kv::KVCacheStatsDelta::clear)
        .def("copy", &kv::KVCacheStatsDelta::copy)
        .def_prop_ro("empty", &kv::KVCacheStatsDelta::empty)
        .def("__eq__", &kv::KVCacheStatsDelta::operator==, nb::arg("other"))
        .def("__repr__", &statsDeltaRepr);

    // Drained snapshots only: callers read the per-level counts, the accumulation itself stays
    // in C++.
    nb::class_<kv::ReusedBlocksByLevel>(m, "ReusedBlocksByLevel")
        .def_prop_ro("full", [](kv::ReusedBlocksByLevel const& self) { return self.full.raw(); })
        .def_prop_ro("partial", [](kv::ReusedBlocksByLevel const& self) { return self.partial.raw(); });

    nb::class_<kv::KVCacheIterationStatsDelta>(m, "KVCacheIterationStatsDelta")
        .def(
            "__init__",
            [](kv::KVCacheIterationStatsDelta* self, int64_t iterAllocTotalBlocks, int64_t iterAllocNewBlocks,
                int64_t iterReusedBlocks, int64_t iterFullReusedBlocks, int64_t iterPartialReusedBlocks,
                int64_t iterMissedBlocks, int64_t iterGenAllocBlocks, int64_t iterOnboardBlocks,
                int64_t iterOnboardBytes, int64_t iterOffloadBlocks, int64_t iterOffloadBytes,
                int64_t iterIntraDeviceCopyBlocks, int64_t iterIntraDeviceCopyBytes, int64_t iterHostDroppedBlocks,
                int64_t iterHostDroppedBytes)
            {
                new (self) kv::KVCacheIterationStatsDelta{};
                self->iterAllocTotalBlocks = iterAllocTotalBlocks;
                self->iterAllocNewBlocks = iterAllocNewBlocks;
                self->iterReusedBlocks = iterReusedBlocks;
                self->iterFullReusedBlocks = iterFullReusedBlocks;
                self->iterPartialReusedBlocks = iterPartialReusedBlocks;
                self->iterMissedBlocks = iterMissedBlocks;
                self->iterGenAllocBlocks = iterGenAllocBlocks;
                self->iterOnboardBlocks = iterOnboardBlocks;
                self->iterOnboardBytes = iterOnboardBytes;
                self->iterOffloadBlocks = iterOffloadBlocks;
                self->iterOffloadBytes = iterOffloadBytes;
                self->iterIntraDeviceCopyBlocks = iterIntraDeviceCopyBlocks;
                self->iterIntraDeviceCopyBytes = iterIntraDeviceCopyBytes;
                self->iterHostDroppedBlocks = iterHostDroppedBlocks;
                self->iterHostDroppedBytes = iterHostDroppedBytes;
            },
            nb::arg("iter_alloc_total_blocks") = 0, nb::arg("iter_alloc_new_blocks") = 0,
            nb::arg("iter_reused_blocks") = 0, nb::arg("iter_full_reused_blocks") = 0,
            nb::arg("iter_partial_reused_blocks") = 0, nb::arg("iter_missed_blocks") = 0,
            nb::arg("iter_gen_alloc_blocks") = 0, nb::arg("iter_onboard_blocks") = 0, nb::arg("iter_onboard_bytes") = 0,
            nb::arg("iter_offload_blocks") = 0, nb::arg("iter_offload_bytes") = 0,
            nb::arg("iter_intra_device_copy_blocks") = 0, nb::arg("iter_intra_device_copy_bytes") = 0,
            nb::arg("iter_host_dropped_blocks") = 0, nb::arg("iter_host_dropped_bytes") = 0)
        .def_rw("iter_alloc_total_blocks", &kv::KVCacheIterationStatsDelta::iterAllocTotalBlocks)
        .def_rw("iter_alloc_new_blocks", &kv::KVCacheIterationStatsDelta::iterAllocNewBlocks)
        .def_rw("iter_reused_blocks", &kv::KVCacheIterationStatsDelta::iterReusedBlocks)
        .def_rw("iter_full_reused_blocks", &kv::KVCacheIterationStatsDelta::iterFullReusedBlocks)
        .def_rw("iter_partial_reused_blocks", &kv::KVCacheIterationStatsDelta::iterPartialReusedBlocks)
        .def_rw("iter_missed_blocks", &kv::KVCacheIterationStatsDelta::iterMissedBlocks)
        .def_rw("iter_gen_alloc_blocks", &kv::KVCacheIterationStatsDelta::iterGenAllocBlocks)
        .def_rw("iter_onboard_blocks", &kv::KVCacheIterationStatsDelta::iterOnboardBlocks)
        .def_rw("iter_onboard_bytes", &kv::KVCacheIterationStatsDelta::iterOnboardBytes)
        .def_rw("iter_offload_blocks", &kv::KVCacheIterationStatsDelta::iterOffloadBlocks)
        .def_rw("iter_offload_bytes", &kv::KVCacheIterationStatsDelta::iterOffloadBytes)
        .def_rw("iter_intra_device_copy_blocks", &kv::KVCacheIterationStatsDelta::iterIntraDeviceCopyBlocks)
        .def_rw("iter_intra_device_copy_bytes", &kv::KVCacheIterationStatsDelta::iterIntraDeviceCopyBytes)
        .def_rw("iter_host_dropped_blocks", &kv::KVCacheIterationStatsDelta::iterHostDroppedBlocks)
        .def_rw("iter_host_dropped_bytes", &kv::KVCacheIterationStatsDelta::iterHostDroppedBytes)
        .def("add", &kv::KVCacheIterationStatsDelta::add, nb::arg("other"))
        .def("subtract", &kv::KVCacheIterationStatsDelta::subtract, nb::arg("other"))
        .def("clear", &kv::KVCacheIterationStatsDelta::clear)
        .def("copy", &kv::KVCacheIterationStatsDelta::copy)
        .def_prop_ro("empty", &kv::KVCacheIterationStatsDelta::empty)
        .def_prop_ro("iter_cache_hit_rate", &kv::KVCacheIterationStatsDelta::iterCacheHitRate)
        .def("__eq__", &kv::KVCacheIterationStatsDelta::operator==, nb::arg("other"))
        .def("__repr__", &iterationStatsDeltaRepr);

    m.attr("KVCacheIterationStatsDelta").attr("_field_names") = nb::make_tuple("iter_alloc_total_blocks",
        "iter_alloc_new_blocks", "iter_reused_blocks", "iter_full_reused_blocks", "iter_partial_reused_blocks",
        "iter_missed_blocks", "iter_gen_alloc_blocks", "iter_onboard_blocks", "iter_onboard_bytes",
        "iter_offload_blocks", "iter_offload_bytes", "iter_intra_device_copy_blocks", "iter_intra_device_copy_bytes",
        "iter_host_dropped_blocks", "iter_host_dropped_bytes");

    nb::class_<kv::SsmSnapshotIterationStatsDelta>(m, "SsmSnapshotIterationStatsDelta")
        .def(
            "__init__",
            [](kv::SsmSnapshotIterationStatsDelta* self, int64_t iterSnapshotLookups, int64_t iterSnapshotHits,
                int64_t iterSnapshotMisses, int64_t iterReusedTokens, int64_t iterUnreusedTokens,
                int64_t iterAlignedSnapshotHits, int64_t iterUnalignedSnapshotHits)
            {
                new (self) kv::SsmSnapshotIterationStatsDelta{};
                self->iterSnapshotLookups = iterSnapshotLookups;
                self->iterSnapshotHits = iterSnapshotHits;
                self->iterSnapshotMisses = iterSnapshotMisses;
                self->iterReusedTokens = iterReusedTokens;
                self->iterUnreusedTokens = iterUnreusedTokens;
                self->iterAlignedSnapshotHits = iterAlignedSnapshotHits;
                self->iterUnalignedSnapshotHits = iterUnalignedSnapshotHits;
            },
            nb::arg("iter_snapshot_lookups") = 0, nb::arg("iter_snapshot_hits") = 0,
            nb::arg("iter_snapshot_misses") = 0, nb::arg("iter_reused_tokens") = 0, nb::arg("iter_unreused_tokens") = 0,
            nb::arg("iter_aligned_snapshot_hits") = 0, nb::arg("iter_unaligned_snapshot_hits") = 0)
        .def_rw("iter_snapshot_lookups", &kv::SsmSnapshotIterationStatsDelta::iterSnapshotLookups)
        .def_rw("iter_snapshot_hits", &kv::SsmSnapshotIterationStatsDelta::iterSnapshotHits)
        .def_rw("iter_snapshot_misses", &kv::SsmSnapshotIterationStatsDelta::iterSnapshotMisses)
        .def_rw("iter_reused_tokens", &kv::SsmSnapshotIterationStatsDelta::iterReusedTokens)
        .def_rw("iter_unreused_tokens", &kv::SsmSnapshotIterationStatsDelta::iterUnreusedTokens)
        .def_rw("iter_aligned_snapshot_hits", &kv::SsmSnapshotIterationStatsDelta::iterAlignedSnapshotHits)
        .def_rw("iter_unaligned_snapshot_hits", &kv::SsmSnapshotIterationStatsDelta::iterUnalignedSnapshotHits)
        .def("add", &kv::SsmSnapshotIterationStatsDelta::add, nb::arg("other"))
        .def("subtract", &kv::SsmSnapshotIterationStatsDelta::subtract, nb::arg("other"))
        .def("clear", &kv::SsmSnapshotIterationStatsDelta::clear)
        .def("copy", &kv::SsmSnapshotIterationStatsDelta::copy)
        .def_prop_ro("empty", &kv::SsmSnapshotIterationStatsDelta::empty)
        .def_prop_ro("iter_snapshot_hit_rate", &kv::SsmSnapshotIterationStatsDelta::iterSnapshotHitRate)
        .def("__eq__", &kv::SsmSnapshotIterationStatsDelta::operator==, nb::arg("other"))
        .def("__repr__", &ssmSnapshotStatsDeltaRepr);

    nb::class_<kv::StorageStatistics>(m, "StorageStatistics")
        .def_prop_ro("slot_sizes", [](kv::StorageStatistics const& self) { return self.slotSizes.raw(); })
        .def_ro("total", &kv::StorageStatistics::total)
        .def_ro("free", &kv::StorageStatistics::free)
        .def_ro("evictable", &kv::StorageStatistics::evictable)
        .def_prop_ro("available", &kv::StorageStatistics::available)
        .def_prop_ro("unavailable", &kv::StorageStatistics::unavailable);

    nb::class_<kv::PoolGroupPeakBlockStats>(m, "PoolGroupPeakBlockStats")
        .def(
            "__init__",
            [](kv::PoolGroupPeakBlockStats* self, kv::SlotCount available, kv::SlotCount unavailable,
                kv::SlotCount evictable) {
                new (self) kv::PoolGroupPeakBlockStats{available, unavailable, evictable};
            },
            nb::arg("available"), nb::arg("unavailable"), nb::arg("evictable"))
        .def_ro("available", &kv::PoolGroupPeakBlockStats::available)
        .def_ro("unavailable", &kv::PoolGroupPeakBlockStats::unavailable)
        .def_ro("evictable", &kv::PoolGroupPeakBlockStats::evictable)
        .def("__eq__", &kv::PoolGroupPeakBlockStats::operator==, nb::arg("other"))
        .def("__repr__", &peakBlockStatsRepr);

    // ---- Life cycle helpers ------------------------------------------------
    using BlockRange = kv::HalfOpenRange<kv::BlockOrdinal>;
    nb::class_<BlockRange>(m, "HalfOpenRange")
        .def(nb::init<int, int>(), nb::arg("beg"), nb::arg("end"))
        .def_prop_ro("beg", [](BlockRange const& self) { return self.beg.value(); })
        .def_prop_ro("end", [](BlockRange const& self) { return self.end.value(); })
        .def("__bool__", [](BlockRange const& self) { return static_cast<bool>(self); })
        .def("__len__", &BlockRange::length)
        .def("__eq__", [](BlockRange const& self, BlockRange const& other) { return self == other; })
        .def(
            "__contains__", [](BlockRange const& self, int item) { return self.contains(kv::BlockOrdinal{item}); },
            nb::arg("item"));

    nb::enum_<kv::PageIndexMode>(m, "PageIndexMode")
        .value("SHARED", kv::PageIndexMode::SHARED)
        .value("PER_LAYER", kv::PageIndexMode::PER_LAYER);

    nb::class_<kv::ScratchDesc>(m, "ScratchDesc")
        .def_ro("range", &kv::ScratchDesc::range)
        .def_ro("slot_ids", &kv::ScratchDesc::slotIds)
        .def("__bool__", [](kv::ScratchDesc const& self) { return static_cast<bool>(self); });

    nb::class_<SwaEndpointPriority>(m, "SwaEndpointPriority")
        .def(
            "__init__",
            [](SwaEndpointPriority* self, int64_t promptLength, int64_t tokensPerBlock, int64_t rewindTokens,
                bool hasFork, bool hasBranch)
            {
                new (self) SwaEndpointPriority{std::make_shared<SwaEndpointPriorityState>(
                    promptLength, tokensPerBlock, rewindTokens, hasFork, hasBranch)};
            },
            nb::arg("prompt_length"), nb::arg("tokens_per_block"), nb::arg("rewind_tokens"),
            nb::arg("has_fork") = false, nb::arg("has_branch") = false)
        .def_prop_rw(
            "fork_point", [](SwaEndpointPriority const& self) { return self.state->forkPoint.load(); },
            [](SwaEndpointPriority& self, int64_t value) { self.state->forkPoint.store(value); })
        .def_prop_rw(
            "branch_point",
            [](SwaEndpointPriority const& self) -> std::optional<int64_t>
            {
                int64_t const value = self.state->branchPoint.load();
                return value < 0 ? std::nullopt : std::optional<int64_t>(value);
            },
            [](SwaEndpointPriority& self, int64_t value) { self.state->branchPoint.store(value < 0 ? -1 : value); })
        .def_prop_ro("prompt_length", [](SwaEndpointPriority const& self) { return self.state->promptLength.load(); })
        .def(
            "retarget",
            [](SwaEndpointPriority& self, int64_t promptLength)
            {
                // A session-lease takeover: the Python path swaps in `_swa_endpoint_priority(prompt_len, tpb, rewind)`,
                // a closure with no fork and no branch cell.
                self.state->hasFork.store(false);
                self.state->hasBranch.store(false);
                self.state->forkPoint.store(0);
                self.state->branchPoint.store(-1);
                self.state->promptLength.store(promptLength);
            },
            nb::arg("prompt_length"))
        .def(
            "evaluate",
            [](SwaEndpointPriority const& self, int64_t ordinal, bool isAttn, std::optional<int64_t> windowSize,
                int64_t numSinkBlocks) { return self.state->evaluate(ordinal, isAttn, windowSize, numSinkBlocks); },
            nb::arg("ordinal"), nb::arg("is_attn"), nb::arg("window_size").none(), nb::arg("num_sink_blocks"),
            "The priority a page of this ordinal gets in a life cycle like this one (tests).")
        .def(
            "set_trace", [](SwaEndpointPriority& self, bool on) { self.state->traceOn.store(on); }, nb::arg("on"),
            "Tests: record every value the manager's callback returns.")
        .def(
            "trace",
            [](SwaEndpointPriority const& self)
            {
                std::lock_guard<std::mutex> guard(self.state->traceMutex);
                return self.state->trace;
            },
            "Tests: the recorded (ordinal, window or -1, sink blocks or -1, priority) tuples, in call order.");

    nb::class_<kv::AttnLifeCycle>(m, "AttnLifeCycle")
        .def(nb::init<std::optional<int>, int, bool>(), nb::arg("window_size").none(), nb::arg("num_sink_blocks"),
            nb::arg("is_sparse") = false)
        // Sink tokens round up to whole blocks. Bound rather than repeated in Python so the
        // connector's view of a life cycle is built by the same code as the allocator's.
        .def_static("make", &kv::AttnLifeCycle::make, nb::arg("window_size").none(), nb::arg("num_sink_tokens").none(),
            nb::arg("tokens_per_block"), nb::arg("is_sparse") = false)
        .def_prop_ro("window_size", [](kv::AttnLifeCycle const& self) { return self.windowSize; })
        .def_ro("num_sink_blocks", &kv::AttnLifeCycle::numSinkBlocks)
        .def_ro("is_sparse", &kv::AttnLifeCycle::isSparse)
        .def("get_stale_range", &kv::AttnLifeCycle::getStaleRange, nb::arg("history_length"),
            nb::arg("tokens_per_block"))
        .def("__eq__", &kv::AttnLifeCycle::operator==);

    nb::class_<kv::SsmLifeCycle>(m, "SsmLifeCycle")
        .def(nb::init<>())
        .def(
            "get_stale_range", &kv::SsmLifeCycle::getStaleRange, nb::arg("history_length"), nb::arg("tokens_per_block"))
        .def("__eq__", &kv::SsmLifeCycle::operator==);

    // ---- ReuseScope --------------------------------------------------------
    nb::class_<kv::ReuseScope>(m, "ReuseScope")
        .def(nb::init<std::optional<kv::LoraTaskIdType>, std::optional<std::uint64_t>>(),
            nb::arg("lora_id").none() = std::nullopt, nb::arg("salt").none() = std::nullopt)
        .def_ro("lora_id", &kv::ReuseScope::loraId)
        .def_ro("salt", &kv::ReuseScope::salt)
        .def("__len__", [](kv::ReuseScope const&) { return 2; })
        .def(
            "__getitem__",
            [](kv::ReuseScope const& self, int index) -> nb::object
            {
                if (index < 0)
                {
                    index += 2;
                }
                if (index == 0)
                {
                    return optionalIntToObject(self.loraId);
                }
                if (index == 1)
                {
                    return optionalIntToObject(self.salt);
                }
                throw nb::index_error("ReuseScope index out of range");
            },
            nb::arg("index"))
        .def("__iter__",
            [](kv::ReuseScope const& self)
            { return nb::steal<nb::iterator>(PyObject_GetIter(reuseScopeTuple(self).ptr())); })
        .def("__hash__", [](kv::ReuseScope const& self) { return PyObject_Hash(reuseScopeTuple(self).ptr()); })
        .def(
            "__eq__",
            [](kv::ReuseScope const& self, nb::object other) -> nb::object
            {
                if (nb::isinstance<kv::ReuseScope>(other))
                {
                    return nb::bool_(self == nb::cast<kv::ReuseScope>(other));
                }
                if (PyTuple_Check(other.ptr()) && PyTuple_GET_SIZE(other.ptr()) == 2)
                {
                    return nb::bool_(PyObject_RichCompareBool(reuseScopeTuple(self).ptr(), other.ptr(), Py_EQ) == 1);
                }
                return nb::not_implemented();
            },
            nb::arg("other"))
        .def("__repr__",
            [](kv::ReuseScope const& self)
            {
                std::string repr = "ReuseScope(lora_id=";
                repr += self.loraId.has_value() ? std::to_string(*self.loraId) : "None";
                repr += ", salt=";
                repr += self.salt.has_value() ? std::to_string(*self.salt) : "None";
                repr += ")";
                return repr;
            });

    // ---- BufferId ----------------------------------------------------------
    nb::class_<kv::BufferId>(m, "BufferId")
        .def(nb::init<kv::LayerId, kv::DataRole>(), nb::arg("layer_id"), nb::arg("role"))
        .def_ro("layer_id", &kv::BufferId::layerId)
        .def_ro("role", &kv::BufferId::role)
        .def("__len__", [](kv::BufferId const&) { return 2; })
        .def(
            "__getitem__",
            [](kv::BufferId const& self, int index) -> nb::object
            {
                if (index < 0)
                {
                    index += 2;
                }
                if (index == 0)
                {
                    return nb::cast(self.layerId);
                }
                if (index == 1)
                {
                    return nb::cast(self.role);
                }
                throw nb::index_error("BufferId index out of range");
            },
            nb::arg("index"))
        .def("__iter__",
            [](kv::BufferId const& self)
            { return nb::steal<nb::iterator>(PyObject_GetIter(bufferIdTuple(self).ptr())); })
        .def("__hash__", [](kv::BufferId const& self) { return PyObject_Hash(bufferIdTuple(self).ptr()); })
        .def(
            "__eq__",
            [](kv::BufferId const& self, nb::object other) -> nb::object
            {
                if (nb::isinstance<kv::BufferId>(other))
                {
                    return nb::bool_(self == nb::cast<kv::BufferId>(other));
                }
                if (PyTuple_Check(other.ptr()) && PyTuple_GET_SIZE(other.ptr()) == 2)
                {
                    return nb::bool_(PyObject_RichCompareBool(bufferIdTuple(self).ptr(), other.ptr(), Py_EQ) == 1);
                }
                return nb::not_implemented();
            },
            nb::arg("other"));

    // ---- Storage layout structs -------------------------------------------
    nb::class_<kv::CoalescedBuffer>(m, "CoalescedBuffer")
        .def_ro("single_buffer_size", &kv::CoalescedBuffer::singleBufferSize)
        .def_ro("buffer_ids", &kv::CoalescedBuffer::bufferIds)
        .def_prop_ro("size", &kv::CoalescedBuffer::size)
        .def_prop_ro("num_buffers", &kv::CoalescedBuffer::numBuffers);

    nb::class_<kv::SlotDescVariant>(m, "SlotDescVariant")
        .def_prop_ro("layer_group_id", [](kv::SlotDescVariant const& self) { return self.lifeCycleId.value(); })
        .def_prop_ro("coalesced_buffers", [](kv::SlotDescVariant const& self) { return self.coalescedBuffers.raw(); })
        .def_prop_ro("slot_size_list",
            [](kv::SlotDescVariant const& self)
            {
                auto sizes = self.slotSizeList();
                return std::vector<int>(sizes.begin(), sizes.end());
            });

    nb::class_<kv::SlotDesc>(m, "SlotDesc")
        .def_ro("variants", &kv::SlotDesc::variants)
        .def_prop_ro("slot_size_list",
            [](kv::SlotDesc const& self)
            {
                auto sizes = self.slotSizeList();
                return std::vector<int>(sizes.begin(), sizes.end());
            });

    nb::class_<kv::PoolDesc>(m, "PoolDesc")
        .def_prop_ro("pool_index", [](kv::PoolDesc const& self) { return self.poolIndex.value(); })
        .def_ro("base_address", &kv::PoolDesc::baseAddress)
        .def_ro("slot_bytes", &kv::PoolDesc::slotBytes);

    nb::class_<kv::PoolGroupDesc>(m, "PoolGroupDesc")
        .def_prop_ro("pool_group_index", [](kv::PoolGroupDesc const& self) { return self.poolGroupIndex.value(); })
        .def_ro("num_slots", &kv::PoolGroupDesc::numSlots)
        .def_ro("slot_desc", &kv::PoolGroupDesc::slotDesc)
        .def_prop_ro("pools", [](kv::PoolGroupDesc const& self) { return self.pools.raw(); });

    nb::class_<kv::ExpandedBuffer>(m, "ExpandedBuffer")
        .def_ro("id", &kv::ExpandedBuffer::id)
        .def_ro("expansion", &kv::ExpandedBuffer::expansion)
        .def("__eq__",
            [](kv::ExpandedBuffer const& a, kv::ExpandedBuffer const& b)
            { return a.id == b.id && a.expansion == b.expansion; });

    nb::class_<kv::AggregatedPageDesc>(m, "AggregatedPageDesc")
        .def_ro("base", &kv::AggregatedPageDesc::base)
        .def_ro("size", &kv::AggregatedPageDesc::size)
        .def_ro("stride", &kv::AggregatedPageDesc::stride)
        .def_prop_ro("layer_group_id", [](kv::AggregatedPageDesc const& self) { return self.layerGroupId.value(); })
        .def_ro("buffers", &kv::AggregatedPageDesc::buffers);

    // ---- Config structs ----------------------------------------------------
    // Helper: add __copy__ and __deepcopy__ for aggregate config types.
    // All config structs are simple aggregates — default copy construction works.
#define DEF_COPY(cls)                                                                                                  \
    .def("__copy__", [](cls const& self) { return cls(self); })                                                        \
        .def(                                                                                                          \
            "__deepcopy__", [](cls const& self, nb::dict) { return cls(self); }, nb::arg("memo"))

    nb::class_<kv::GpuCacheTierConfig>(m, "GpuCacheTierConfig")
        .def(nb::init<size_t>(), nb::arg("quota"))
        .def_rw("quota", &kv::GpuCacheTierConfig::quota)
        .def_prop_ro("tier", &kv::GpuCacheTierConfig::tier)
        .def("assert_valid", &kv::GpuCacheTierConfig::assertValid) DEF_COPY(kv::GpuCacheTierConfig);

    nb::class_<kv::RemoteHostTierConfig>(m, "RemoteHostTierConfig")
        .def(
            "__init__",
            [](kv::RemoteHostTierConfig* self, std::vector<nb::bytes> const& fabricHandles, size_t chunkBytes,
                uint64_t verifyNonce)
            {
                std::vector<std::string> handles;
                handles.reserve(fabricHandles.size());
                for (auto const& handle : fabricHandles)
                {
                    handles.emplace_back(handle.c_str(), handle.size());
                }
                new (self) kv::RemoteHostTierConfig{std::move(handles), chunkBytes, verifyNonce};
            },
            nb::arg("fabric_handles"), nb::arg("chunk_bytes"), nb::arg("verify_nonce") = 0)
        .def_prop_ro("fabric_handles",
            [](kv::RemoteHostTierConfig const& self)
            {
                std::vector<nb::bytes> handles;
                handles.reserve(self.fabricHandles.size());
                for (auto const& handle : self.fabricHandles)
                {
                    handles.emplace_back(handle.data(), handle.size());
                }
                return handles;
            })
        .def_rw("chunk_bytes", &kv::RemoteHostTierConfig::chunkBytes)
        .def_rw("verify_nonce", &kv::RemoteHostTierConfig::verifyNonce)
        .def_prop_ro("capacity", &kv::RemoteHostTierConfig::capacity)
        .def("assert_valid", &kv::RemoteHostTierConfig::assertValid) DEF_COPY(kv::RemoteHostTierConfig);

    nb::class_<kv::HostCacheTierConfig>(m, "HostCacheTierConfig")
        .def(nb::init<size_t, std::optional<kv::RemoteHostTierConfig>>(), nb::arg("quota"),
            nb::arg("remote").none() = nb::none())
        .def_rw("quota", &kv::HostCacheTierConfig::quota)
        .def_rw("remote", &kv::HostCacheTierConfig::remote)
        .def_prop_ro("is_remote", &kv::HostCacheTierConfig::isRemote)
        .def_prop_ro("tier", &kv::HostCacheTierConfig::tier)
        .def("assert_valid", &kv::HostCacheTierConfig::assertValid) DEF_COPY(kv::HostCacheTierConfig);

    nb::class_<kv::StoreTierConfig>(m, "StoreTierConfig")
        .def(nb::init<std::string, size_t>(), nb::arg("label") = "store", nb::arg("staging_bytes") = 0)
        .def_rw("label", &kv::StoreTierConfig::label)
        .def_rw("staging_bytes", &kv::StoreTierConfig::stagingBytes) DEF_COPY(kv::StoreTierConfig);

    nb::class_<kv::DiskCacheTierConfig>(m, "DiskCacheTierConfig")
        .def(nb::init<size_t, std::string, std::optional<kv::StoreTierConfig>>(), nb::arg("quota"),
            nb::arg("path") = "", nb::arg("store").none() = nb::none())
        .def_rw("quota", &kv::DiskCacheTierConfig::quota)
        .def_rw("path", &kv::DiskCacheTierConfig::path)
        .def_rw("store", &kv::DiskCacheTierConfig::store)
        .def_prop_ro("is_store", &kv::DiskCacheTierConfig::isStore)
        .def_prop_ro("tier", &kv::DiskCacheTierConfig::tier)
        .def("assert_valid", &kv::DiskCacheTierConfig::assertValid) DEF_COPY(kv::DiskCacheTierConfig);

    nb::class_<kv::BufferConfig>(m, "BufferConfig")
        .def(nb::init<kv::DataRole, size_t, std::optional<int>, bool, int>(), nb::arg("role"), nb::arg("size"),
            nb::arg("tokens_per_block_override") = std::nullopt, nb::arg("is_sparse") = false,
            nb::arg("coalescing_group") = 0)
        .def_rw("role", &kv::BufferConfig::role)
        .def_rw("size", &kv::BufferConfig::size)
        .def_rw("tokens_per_block_override", &kv::BufferConfig::tokensPerBlockOverride)
        .def_rw("is_sparse", &kv::BufferConfig::isSparse)
        .def_rw("coalescing_group", &kv::BufferConfig::coalescingGroup) DEF_COPY(kv::BufferConfig);

    nb::class_<kv::AttentionLayerConfig>(m, "AttentionLayerConfig")
        .def(nb::init<kv::LayerId, std::vector<kv::BufferConfig>, std::optional<int>, std::optional<int>>(),
            nb::arg("layer_id"), nb::arg("buffers"), nb::arg("sliding_window_size") = std::nullopt,
            nb::arg("num_sink_tokens") = std::nullopt)
        .def_rw("layer_id", &kv::AttentionLayerConfig::layerId)
        .def_rw("buffers", &kv::AttentionLayerConfig::buffers)
        .def_rw("sliding_window_size", &kv::AttentionLayerConfig::slidingWindowSize)
        .def_rw("num_sink_tokens", &kv::AttentionLayerConfig::numSinkTokens)
        .def_prop_ro("window_size", &kv::AttentionLayerConfig::windowSize) DEF_COPY(kv::AttentionLayerConfig);

    nb::enum_<kv::LayerType>(m, "LayerType")
        .value("ATTENTION", kv::LayerType::ATTENTION)
        .value("SSM", kv::LayerType::SSM);

    nb::class_<kv::SsmLayerConfig>(m, "SsmLayerConfig")
        .def(nb::init<kv::LayerId, std::vector<kv::BufferConfig>>(), nb::arg("layer_id"), nb::arg("buffers"))
        .def_rw("layer_id", &kv::SsmLayerConfig::layerId)
        .def_rw("buffers", &kv::SsmLayerConfig::buffers) DEF_COPY(kv::SsmLayerConfig);

    nb::class_<kv::KVCacheDesc>(m, "KVCacheDesc")
        .def(nb::init<int, int, int, int>(), nb::arg("capacity"), nb::arg("history_length"), nb::arg("beam_width") = 1,
            nb::arg("prompt_length") = 0)
        .def_rw("capacity", &kv::KVCacheDesc::capacity)
        .def_rw("history_length", &kv::KVCacheDesc::historyLength)
        .def_rw("beam_width", &kv::KVCacheDesc::beamWidth)
        .def_rw("prompt_length", &kv::KVCacheDesc::promptLength)
        .def("__eq__",
            [](kv::KVCacheDesc const& self, nb::handle other)
            {
                if (!nb::isinstance<kv::KVCacheDesc>(other))
                {
                    return false;
                }
                return self == nb::cast<kv::KVCacheDesc>(other);
            })
        .def("__repr__",
            [](kv::KVCacheDesc const& self)
            {
                return "KVCacheDesc(capacity=" + std::to_string(self.capacity) + ", history_length="
                    + std::to_string(self.historyLength) + ", beam_width=" + std::to_string(self.beamWidth)
                    + ", prompt_length=" + std::to_string(self.promptLength) + ")";
            }) DEF_COPY(kv::KVCacheDesc);

    nb::class_<kv::BatchDesc>(m, "BatchDesc")
        .def(
            "__init__",
            [](kv::BatchDesc* bd, std::vector<kv::KVCacheDesc> kvCaches, int systemPromptLength)
            {
                new (bd) kv::BatchDesc();
                bd->kvCaches = std::move(kvCaches);
                bd->systemPromptLength = systemPromptLength;
            },
            nb::arg("kv_caches"), nb::arg("system_prompt_length") = 0)
        .def_rw("kv_caches", &kv::BatchDesc::kvCaches)
        .def_rw("system_prompt_length", &kv::BatchDesc::systemPromptLength)
        .def("__eq__",
            [](kv::BatchDesc const& self, nb::handle other)
            {
                if (!nb::isinstance<kv::BatchDesc>(other))
                {
                    return false;
                }
                return self == nb::cast<kv::BatchDesc>(other);
            })
        .def("__repr__",
            [](kv::BatchDesc const& self)
            {
                std::string repr = "BatchDesc(kv_caches=[";
                for (size_t i = 0; i < self.kvCaches.size(); ++i)
                {
                    if (i != 0)
                    {
                        repr += ", ";
                    }
                    repr += "KVCacheDesc(capacity=" + std::to_string(self.kvCaches[i].capacity)
                        + ", history_length=" + std::to_string(self.kvCaches[i].historyLength) + ")";
                }
                repr += "], system_prompt_length=" + std::to_string(self.systemPromptLength) + ")";
                return repr;
            }) DEF_COPY(kv::BatchDesc);

    nb::class_<kv::SwaScratchReuseConfig>(m, "SwaScratchReuseConfig")
        .def(
            "__init__",
            [](kv::SwaScratchReuseConfig* cfg, int maxRewindLen)
            {
                new (cfg) kv::SwaScratchReuseConfig();
                cfg->maxRewindLen = maxRewindLen;
                cfg->validate();
            },
            nb::arg("max_rewind_len") = 0)
        .def_rw("max_rewind_len", &kv::SwaScratchReuseConfig::maxRewindLen) DEF_COPY(kv::SwaScratchReuseConfig);

    nb::class_<kv::KVCacheManagerConfig>(m, "KVCacheManagerConfig")
        .def(
            "__init__",
            [](kv::KVCacheManagerConfig* cfg, int tokensPerBlock, std::vector<kv::CacheTierConfig> cacheTiers,
                nb::list layers, float maxUtilForResume, bool enablePartialReuse, int reuseMatchBackoff,
                std::vector<kv::BatchDesc> constraints, std::optional<kv::BatchDesc> typicalStep,
                std::optional<std::vector<float>> initialPoolRatio,
                std::optional<kv::SwaScratchReuseConfig> swaScratchReuse, bool commitMinSnapshot, bool enableStats,
                bool textOnly, bool enablePartialCommit)
            {
                new (cfg) kv::KVCacheManagerConfig();
                cfg->tokensPerBlock = tokensPerBlock;
                cfg->cacheTiers = std::move(cacheTiers);
                // Convert Python list of AttentionLayerConfig|SsmLayerConfig to vector<LayerConfig>.
                for (auto item : layers)
                {
                    if (nb::isinstance<kv::SsmLayerConfig>(item))
                        cfg->layers.push_back(nb::cast<kv::SsmLayerConfig>(item));
                    else
                        cfg->layers.push_back(nb::cast<kv::AttentionLayerConfig>(item));
                }
                cfg->maxUtilForResume = maxUtilForResume;
                cfg->enablePartialReuse = enablePartialReuse;
                cfg->reuseMatchBackoff = reuseMatchBackoff;
                cfg->typicalStep = std::move(typicalStep);
                cfg->constraints = std::move(constraints);
                cfg->initialPoolRatio = std::move(initialPoolRatio);
                cfg->swaScratchReuse = std::move(swaScratchReuse);
                cfg->commitMinSnapshot = commitMinSnapshot;
                cfg->enableStats = enableStats;
                cfg->textOnly = textOnly;
                cfg->enablePartialCommit = enablePartialCommit;
                // Mirror Python's __post_init__: validate at construction. Config-integrity
                // failures raise AssertionError (translated below).
                cfg->validate();
            },
            nb::arg("tokens_per_block"), nb::arg("cache_tiers"), nb::arg("layers"),
            nb::arg("max_util_for_resume") = 0.97f, nb::arg("enable_partial_reuse") = true,
            nb::arg("reuse_match_backoff") = 0, nb::arg("constraints") = std::vector<kv::BatchDesc>{},
            nb::arg("typical_step") = std::nullopt, nb::arg("initial_pool_ratio").none() = std::nullopt,
            nb::arg("swa_scratch_reuse").none() = std::nullopt, nb::arg("commit_min_snapshot") = false,
            nb::arg("enable_stats") = true, nb::arg("text_only") = false, nb::arg("enable_partial_commit") = true)
        .def_rw("tokens_per_block", &kv::KVCacheManagerConfig::tokensPerBlock)
        .def_rw("cache_tiers", &kv::KVCacheManagerConfig::cacheTiers)
        .def_rw("layers", &kv::KVCacheManagerConfig::layers)
        .def_rw("max_util_for_resume", &kv::KVCacheManagerConfig::maxUtilForResume)
        .def_rw("enable_partial_reuse", &kv::KVCacheManagerConfig::enablePartialReuse)
        .def_rw("reuse_match_backoff", &kv::KVCacheManagerConfig::reuseMatchBackoff)
        .def_rw("enable_partial_commit", &kv::KVCacheManagerConfig::enablePartialCommit)
        .def_rw("typical_step", &kv::KVCacheManagerConfig::typicalStep)
        .def_rw("constraints", &kv::KVCacheManagerConfig::constraints)
        .def_rw("initial_pool_ratio", &kv::KVCacheManagerConfig::initialPoolRatio,
            "One positive, normalized cache-tier quota weight per layer group.")
        .def_rw("swa_scratch_reuse", &kv::KVCacheManagerConfig::swaScratchReuse)
        .def_rw("commit_min_snapshot", &kv::KVCacheManagerConfig::commitMinSnapshot)
        .def_rw("enable_stats", &kv::KVCacheManagerConfig::enableStats)
        .def_rw("text_only", &kv::KVCacheManagerConfig::textOnly)
        .def_prop_ro("enable_swa_scratch_reuse", &kv::KVCacheManagerConfig::enableSwaScratchReuse)
        .def("validate", &kv::KVCacheManagerConfig::validate) DEF_COPY(kv::KVCacheManagerConfig);

#undef DEF_COPY

    // ---- PlannedDropHandle -------------------------------------------------
    nb::class_<kv::PlannedDropHandle>(m, "PlannedDropHandle")
        .def("drop", &kv::PlannedDropHandle::drop, nb::call_guard<nb::gil_scoped_release>());

    // ---- ChainDemoteHandle -------------------------------------------------
    nb::class_<kv::ChainDemoteHandle>(m, "ChainDemoteHandle")
        .def("absorb", &kv::ChainDemoteHandle::absorb, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("release", &kv::ChainDemoteHandle::release, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "demote",
            [](kv::ChainDemoteHandle& self)
            {
                kv::ChainDemoteResult result;
                {
                    nb::gil_scoped_release release;
                    result = self.demote();
                }
                return nb::make_tuple(result.planBlocks, result.demotedBlocks, result.demotedPages,
                    result.demotedPagesHot, result.keptSharedBlocks, result.keptHeldBlocks);
            },
            "Demote the chain's subtree-closed, unheld blocks evict-first and invalidate the handle. Returns "
            "(plan_blocks, demoted_blocks, demoted_pages, demoted_pages_gpu, kept_shared_blocks, kept_held_blocks).")
        .def_prop_ro("valid", &kv::ChainDemoteHandle::valid)
        .def_prop_ro("num_refs", &kv::ChainDemoteHandle::numRefs);

    // ---- Hand-off move: ReturnDestination, ReturnSlotReserve, ChainAwayHandle ----------------------------
    // Every method that takes the API lock is bound with the GIL released: KvCacheManager calls back into Python
    // while holding that lock. Results are converted to Python after the guard, with the GIL held.
    nb::class_<kv::ReturnDestination>(m, "ReturnDestination")
        .def_prop_ro("level", [](kv::ReturnDestination const& self) { return static_cast<int>(self.level().value()); })
        .def_prop_ro("ordinals", [](kv::ReturnDestination const& self) { return self.ordinals(); })
        .def_prop_ro("num_slots", &kv::ReturnDestination::numSlots)
        .def_prop_ro("from_reserve", &kv::ReturnDestination::fromReserve)
        .def_prop_ro("base_page_indices", &kv::ReturnDestination::basePageIndices)
        .def("all_ready", &kv::ReturnDestination::pagesReady, nb::call_guard<nb::gil_scoped_release>())
        .def("num_pending_events", &kv::ReturnDestination::numPendingEvents, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "wait_in_stream",
            [](kv::ReturnDestination const& self, intptr_t stream)
            { self.waitInStream(static_cast<kv::CudaStream>(stream)); },
            nb::arg("cuda_stream"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "slot_addresses",
            [](kv::ReturnDestination const& self, int poolIndex)
            {
                std::vector<kv::MemAddress> addresses;
                {
                    nb::gil_scoped_release release;
                    addresses = self.slotAddresses(kv::PoolIndex{poolIndex});
                }
                return addresses;
            },
            nb::arg("pool_index") = 0,
            "Address of buffer `pool_index` in each slot at the destination's level (takes the shared API lock).");

    nb::class_<kv::ReturnSlotReserve>(m, "ReturnSlotReserve")
        .def("refill", &kv::ReturnSlotReserve::refill, nb::call_guard<nb::gil_scoped_release>(),
            "Top the reserve up to its target (may evict) or release free slots above it; returns the change.")
        .def("take", &kv::ReturnSlotReserve::take, nb::arg("ordinals"), nb::arg("require_ready"),
            nb::arg("prefer_runs") = false, nb::call_guard<nb::gil_scoped_release>(),
            "One free slot per ordinal, or None when short. Never takes the API lock.")
        .def("give_back", &kv::ReturnSlotReserve::giveBack, nb::arg("dest"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "quarantine", &kv::ReturnSlotReserve::quarantine, nb::arg("dest"), nb::call_guard<nb::gil_scoped_release>())
        .def("stats",
            [](kv::ReturnSlotReserve const& self)
            {
                kv::ReturnSlotReserveStats st;
                {
                    nb::gil_scoped_release release;
                    st = self.stats();
                }
                nb::dict d;
                d["target"] = st.target;
                d["owned"] = st.owned;
                d["free"] = st.free;
                d["free_ready"] = st.freeReady;
                d["granted"] = st.granted;
                d["quarantined"] = st.quarantined;
                d["takes"] = st.takes;
                d["take_misses"] = st.takeMisses;
                d["fed_by_away"] = st.fedByAway;
                d["refilled"] = st.refilled;
                d["released"] = st.released;
                d["landed"] = st.landed;
                d["given_back"] = st.givenBack;
                d["dropped_unconsumed"] = st.droppedUnconsumed;
                return d;
            })
        // The reserve mutex is a leaf held only for list operations; the GIL is released anyway while waiting.
        .def_prop_ro("deficit",
            [](kv::ReturnSlotReserve const& self)
            {
                nb::gil_scoped_release release;
                return self.deficit();
            })
        .def_prop_rw("target", &kv::ReturnSlotReserve::target, &kv::ReturnSlotReserve::setTarget)
        .def_prop_ro("life_cycle", [](kv::ReturnSlotReserve const& self) { return self.lifeCycle().value(); });

    nb::enum_<kv::ChainAwayHandle::State>(m, "ChainAwayState")
        .value("PLANNED", kv::ChainAwayHandle::State::kPlanned)
        .value("AWAY", kv::ChainAwayHandle::State::kAway)
        .value("LANDED", kv::ChainAwayHandle::State::kLanded)
        .value("DROPPED", kv::ChainAwayHandle::State::kDropped)
        .value("RELEASED", kv::ChainAwayHandle::State::kReleased);

    nb::class_<kv::ChainAwayHandle>(m, "ChainAwayHandle")
        .def(
            "away",
            [](kv::ChainAwayHandle& self, int minOrdinal, int endOrdinal, kv::ReturnSlotReserve* reserve,
                bool relaxPartialLeaves)
            {
                kv::ChainAwayResult r;
                {
                    nb::gil_scoped_release release;
                    r = self.away(minOrdinal, endOrdinal, reserve, relaxPartialLeaves);
                }
                nb::dict d;
                d["plan_blocks"] = r.planBlocks;
                d["first_away_ordinal"] = r.firstAwayOrdinal;
                d["away_blocks"] = r.awayBlocks;
                d["away_pages_by_level"] = nb::make_tuple(
                    r.awayPagesByLevel[0], r.awayPagesByLevel[1], r.awayPagesByLevel[2], r.awayPagesByLevel[3]);
                d["slots_to_reserve"] = r.slotsToReserve;
                d["kept_shared_blocks"] = r.keptSharedBlocks;
                d["kept_held_blocks"] = r.keptHeldBlocks;
                d["kept_missing_blocks"] = r.keptMissingBlocks;
                d["ignored_partial_leaf_siblings"] = r.ignoredPartialLeafSiblings;
                return d;
            },
            nb::arg("min_ordinal") = 0, nb::arg("end_ordinal") = -1, nb::arg("reserve") = nb::none(),
            nb::arg("relax_partial_leaves") = true,
            "Release the FA pages of the chain's unshared, idle suffix restricted to [min_ordinal, end_ordinal).")
        .def("away_ordinals", &kv::ChainAwayHandle::awayOrdinals, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "prepare_return",
            [](kv::ChainAwayHandle& self, int level, std::vector<int> const& ordinals)
            { return self.prepareReturn(kv::CacheLevel{level}, ordinals); },
            nb::arg("level"), nb::arg("ordinals"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "land",
            [](kv::ChainAwayHandle& self, kv::ReturnDestination& dest, std::optional<intptr_t> copyStream,
                int lastBlockValid, kv::ReturnSlotReserve* reserve)
            {
                kv::ChainLandResult r;
                {
                    nb::gil_scoped_release release;
                    std::optional<kv::CudaStream> stream;
                    if (copyStream.has_value())
                    {
                        stream = static_cast<kv::CudaStream>(*copyStream);
                    }
                    r = self.land(dest, stream, lastBlockValid, reserve);
                }
                nb::dict d;
                d["landed"] = r.landed;
                d["skipped_not_away"] = r.skippedNotAway;
                d["skipped_orphan"] = r.skippedOrphan;
                d["skipped_last_block"] = r.skippedLastBlock;
                d["slots_back"] = r.slotsBack;
                d["refreshed_pages"] = r.refreshedPages;
                d["still_away"] = r.stillAway;
                return d;
            },
            nb::arg("dest"), nb::arg("copy_stream") = nb::none(), nb::arg("last_block_valid") = -1,
            nb::arg("reserve") = nb::none(), "Install the returned pages as most-recently-used; consumes dest.")
        .def("abandon", &kv::ChainAwayHandle::abandon, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "touch",
            [](kv::ChainAwayHandle& self, int fromOrdinal, int endOrdinal)
            {
                kv::ChainTouchResult r;
                {
                    nb::gil_scoped_release release;
                    r = self.touch(fromOrdinal, endOrdinal);
                }
                nb::dict d;
                d["plan_blocks"] = r.planBlocks;
                d["touched_pages"] = r.touchedPages;
                d["refreshed_pages"] = r.refreshedPages;
                return d;
            },
            nb::arg("from_ordinal") = 0, nb::arg("end_ordinal") = -1,
            "Move the chain's FA pages in [from_ordinal, end_ordinal) and its windowed pages to the most-recently-used "
            "end, as a land would, without landing anything.")
        .def("plan_chain_demote", &kv::ChainAwayHandle::planChainDemote, nb::arg("from_block"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("release", &kv::ChainAwayHandle::release, nb::call_guard<nb::gil_scoped_release>())
        .def("away_token_count", &kv::ChainAwayHandle::awayTokenCount, nb::arg("ordinal"),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("state", &kv::ChainAwayHandle::state)
        .def_prop_ro("tag", &kv::ChainAwayHandle::tag)
        .def_prop_ro("num_blocks", &kv::ChainAwayHandle::numBlocks)
        .def_prop_ro("first_away_ordinal", &kv::ChainAwayHandle::firstAwayOrdinal);

    nb::class_<kv::PageStorageSnapshot>(m, "PageStorageSnapshot")
        .def_prop_ro("version", &kv::PageStorageSnapshot::version)
        .def_prop_ro("row", &kv::PageStorageSnapshot::row)
        .def_prop_ro("base_page_indices", &kv::PageStorageSnapshot::basePageIndices)
        .def_prop_ro("cache_levels",
            [](kv::PageStorageSnapshot const& self)
            {
                std::vector<std::optional<int>> levels;
                levels.reserve(self.cacheLevels().size());
                for (auto const& level : self.cacheLevels())
                    levels.push_back(level ? std::optional<int>{level->value()} : std::nullopt);
                return levels;
            })
        .def_prop_ro("eligible_history_blocks", &kv::PageStorageSnapshot::eligibleHistoryBlocks)
        .def("wait_ready", &kv::PageStorageSnapshot::waitReady, nb::arg("cuda_stream"),
            nb::call_guard<nb::gil_scoped_release>());

    nb::class_<BatchDeviceArray>(m, "BatchDeviceArray")
        .def("__dlpack_device__",
            [](BatchDeviceArray const& self)
            { return std::make_pair(nb::device::cuda::value, self.batch->deviceId()); })
        .def(
            "__dlpack__",
            [](BatchDeviceArray const& self, std::optional<intptr_t> stream, nb::kwargs kwargs)
            {
                if (kwargs.contains("copy") && !kwargs["copy"].is_none() && nb::cast<bool>(kwargs["copy"]))
                {
                    throw std::invalid_argument("Batch arrays support only zero-copy DLPack export");
                }
                if (kwargs.contains("dl_device") && !kwargs["dl_device"].is_none()
                    && nb::cast<std::pair<int, int>>(kwargs["dl_device"])
                        != std::make_pair(nb::device::cuda::value, self.batch->deviceId()))
                {
                    throw std::invalid_argument("Batch arrays cannot be exported to a different device");
                }
                // DLPack 1/2 denote the legacy/per-thread default CUDA streams.
                auto cudaStream = stream.value_or(1);
                if (cudaStream == 0 || cudaStream < -1)
                {
                    throw std::invalid_argument("Invalid DLPack CUDA stream");
                }
                if (cudaStream != -1)
                {
                    auto const consumerStream = cudaStream == 1 ? CU_STREAM_LEGACY
                        : cudaStream == 2                       ? CU_STREAM_PER_THREAD
                                                                : reinterpret_cast<CUstream>(cudaStream);
                    nb::gil_scoped_release release;
                    self.batch->waitReady(reinterpret_cast<kv::CudaStream>(consumerStream));
                }
                else
                {
                    nb::gil_scoped_release release;
                    if (!self.batch->dirtyRows().empty())
                    {
                        throw kv::LogicError("Publish Batch metadata before exporting it");
                    }
                }
                std::vector<size_t> shape{
                    static_cast<size_t>(self.batch->maxRows()), static_cast<size_t>(self.batch->maxBeamWidth())};
                auto address
                    = self.counts ? self.batch->numBlocksAddress(self.group) : self.batch->pageTableAddress(self.group);
                if (!self.counts)
                {
                    shape.push_back(self.batch->maxBlocks());
                }
                return nb::ndarray<int32_t, nb::device::cuda>(reinterpret_cast<int32_t*>(address), shape.size(),
                    shape.data(), nb::cast(self.batch), nullptr, nb::dtype<int32_t>(), nb::device::cuda::value,
                    self.batch->deviceId());
            },
            nb::arg("stream").none() = nb::none(), nb::arg("kwargs"));

    nb::class_<kv::Batch>(m, "Batch")
        .def(nb::init<std::shared_ptr<kv::KvCacheManager>, int, int, int>(), nb::arg("manager"), nb::arg("max_rows"),
            nb::arg("max_blocks"), nb::arg("max_beam_width") = 1, nb::call_guard<nb::gil_scoped_release>())
        .def("add", &kv::Batch::add, nb::arg("kv_cache"), nb::arg("row").none() = std::nullopt,
            nb::call_guard<nb::gil_scoped_release>())
        .def("remove", &kv::Batch::remove, nb::arg("kv_cache"), nb::call_guard<nb::gil_scoped_release>())
        .def("close", &kv::Batch::close, nb::call_guard<nb::gil_scoped_release>())
        .def("publish", &kv::Batch::publish, nb::arg("cuda_stream"), nb::call_guard<nb::gil_scoped_release>())
        .def("wait_ready", &kv::Batch::waitReady, nb::arg("cuda_stream"), nb::call_guard<nb::gil_scoped_release>())
        .def("record_read", &kv::Batch::recordRead, nb::arg("cuda_stream"), nb::call_guard<nb::gil_scoped_release>())
        .def("resize", &kv::Batch::resize, nb::arg("capacities"), nb::arg("history_lengths"), nb::arg("cuda_stream"),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("dirty_rows", &kv::Batch::dirtyRows, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("max_rows", &kv::Batch::maxRows)
        .def_prop_ro("max_blocks", &kv::Batch::maxBlocks)
        .def_prop_ro("max_beam_width", &kv::Batch::maxBeamWidth)
        .def_prop_ro("num_layer_groups", &kv::Batch::numLayerGroups)
        .def(
            "page_table",
            [](std::shared_ptr<kv::Batch> self, int group)
            {
                self->pageTableAddress(kv::LayerGroupId{group});
                return BatchDeviceArray{std::move(self), kv::LayerGroupId{group}, false};
            },
            nb::arg("layer_group_id"))
        .def(
            "num_blocks",
            [](std::shared_ptr<kv::Batch> self, int group)
            {
                self->numBlocksAddress(kv::LayerGroupId{group});
                return BatchDeviceArray{std::move(self), kv::LayerGroupId{group}, true};
            },
            nb::arg("layer_group_id"));

    // ---- KvCache -----------------------------------------------------------
    nb::class_<kv::KvCache>(m, "_KVCache")
        .def(
            "resume",
            [](kv::KvCache& self, nb::object stream, std::optional<bool> isDecoding)
            {
                std::optional<CUstream> optStream;
                if (!stream.is_none())
                    optStream = reinterpret_cast<CUstream>(nb::cast<intptr_t>(stream));
                nb::gil_scoped_release rel;
                return self.resume(optStream, isDecoding);
            },
            nb::arg("cuda_stream") = nb::none(), nb::arg("is_decoding") = nb::none())
        .def("enter_decode", &kv::KvCache::enterDecode, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("is_decoding", &kv::KvCache::isDecoding)
        .def_prop_ro("page_storage_version", &kv::KvCache::pageStorageVersion, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("page_storage_dirty", &kv::KvCache::pageStorageDirty, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("page_storage_row", &kv::KvCache::pageStorageRow, nb::call_guard<nb::gil_scoped_release>())
        .def("bind_page_storage_row", &kv::KvCache::bindPageStorageRow, nb::arg("row").none(),
            nb::call_guard<nb::gil_scoped_release>())
        .def("acknowledge_page_storage", &kv::KvCache::acknowledgePageStorage, nb::arg("version"),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_page_storage_snapshot",
            [](kv::KvCache const& self, int layerGroupId, int beamIdx)
            { return self.getPageStorageSnapshot(kv::LayerGroupId{layerGroupId}, kv::BeamIndex{beamIdx}); },
            nb::arg("layer_group_id"), nb::arg("beam_id") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("record_page_storage_read", &kv::KvCache::recordPageStorageRead, nb::arg("cuda_stream"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("suspend", &kv::KvCache::suspend, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "prefetch", [](kv::KvCache& self, int target) { return self.prefetch(kv::CacheLevel{target}); },
            nb::arg("target"), nb::call_guard<nb::gil_scoped_release>())
        .def("close", &kv::KvCache::close, nb::call_guard<nb::gil_scoped_release>())
        .def("commit_pending_stats", &kv::KvCache::commitPendingStats, nb::call_guard<nb::gil_scoped_release>())
        .def("discard_pending_stats", &kv::KvCache::discardPendingStats, nb::call_guard<nb::gil_scoped_release>())
        .def("drop_cached_token_attribution", &kv::KvCache::dropCachedTokenAttribution,
            nb::call_guard<nb::gil_scoped_release>())
        .def("drop_partial_block_cached_token_attribution", &kv::KvCache::dropPartialBlockCachedTokenAttribution,
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "resize",
            [](kv::KvCache& self, std::optional<int> capacity, std::optional<int> historyLength) -> bool
            { return self.resize(capacity, historyLength); },
            nb::arg("capacity") = std::nullopt, nb::arg("history_length") = std::nullopt,
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "commit",
            [](kv::KvCache& self, nb::object acceptedInputTokens, nb::object beamSearchIndices, bool isEnd)
            {
                // An empty token list with is_end=True must still stop committing, so we do not
                // early-return on empty; commit() handles it. beam_search_indices is only
                // rejected when there are tokens, matching the reference ordering.
                withTokens(acceptedInputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        if (view.size() != 0 && !beamSearchIndices.is_none())
                        {
                            PyErr_SetString(PyExc_AssertionError, "beam_search_indices must be None");
                            throw nb::python_error();
                        }
                        // commit() sources knownNoDigest from the KvCache's text_only flag. Guard
                        // that claim against the actual tokens: a text_only sequence committing a
                        // digest would silently corrupt the block-key hash.
                        TLLM_CHECK_WITH_INFO(!(self.textOnly() && !knownNoDigest),
                            "commit() received a digest token on a text_only sequence — hashing would be corrupted");
                        nb::gil_scoped_release release;
                        self.commit(view, isEnd);
                    });
            },
            nb::arg("accepted_input_tokens"), nb::arg("beam_search_indices").none() = nb::none(),
            nb::arg("is_end") = false)
        .def("stop_committing", &kv::KvCache::stopCommitting, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "release_block_pages",
            [](kv::KvCache& self, int layerGroupId, int begin, int end)
            { return self.releaseBlockPages(kv::LayerGroupId{layerGroupId}, begin, end); },
            nb::arg("layer_group_id"), nb::arg("begin"), nb::arg("end"), nb::call_guard<nb::gil_scoped_release>(),
            "Release this active cache's pages of blocks [begin, end) of one attention layer group: a "
            "full-attention group's after their bytes were copied off the GPU, a window group's (after "
            "stop_committing()) once nothing reads the window again. The base page indices become BAD; the cache may "
            "then only be closed (after a window group's release, resize and resume raise). Returns the number of "
            "pages released.")
        .def(
            "get_base_page_indices",
            [](kv::KvCache const& self, int layerGroupId, int beamIdx)
            {
                kv::Span<int const> span;
                {
                    nb::gil_scoped_release release;
                    span = self.getBasePageIndices(kv::LayerGroupId{layerGroupId}, kv::BeamIndex{beamIdx});
                }
                // Zero-copy: return a read-only numpy ndarray referencing the internal buffer.
                // nb::handle() = no owner; the returned array does not own the data.
                // Contract: callers must keep the KvCache alive and must not mutate/resize it
                // while using this view. The view is intended for read-only use, matching the
                // practical use of Python's array.array/memoryview index buffers.
                // TODO: switch to nb::ndarray<nb::memview> when we have nanobind >= 2.9.0,
                // or nb::memoryview for nanobind >= 2.12.0.
                return nb::ndarray<nb::numpy, int const, nb::ndim<1>>(
                    span.ptr, {static_cast<size_t>(span.len)}, nb::handle());
            },
            nb::arg("layer_group_id"), nb::arg("beam_id") = 0)
        .def(
            "get_ssm_block_base_index",
            [](kv::KvCache const& self, int layerGroupId, int beamId)
            { return self.getSsmBlockBaseIndex(kv::LayerGroupId{layerGroupId}, kv::BeamIndex{beamId}); },
            nb::arg("layer_group_id"), nb::arg("beam_id") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_scratch_desc",
            [](kv::KvCache const& self, int layerGroupId)
            { return self.getScratchDesc(kv::LayerGroupId{layerGroupId}); },
            nb::arg("layer_group_id"), nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("has_scratch_slots", &kv::KvCache::hasScratchSlots)
        .def_prop_rw("enable_swa_scratch_reuse", &kv::KvCache::isSwaScratchReuseEnabled,
            [](kv::KvCache& self, bool enable)
            {
                nb::gil_scoped_release release;
                self.setEnableSwaScratchReuse(enable);
            })
        .def_prop_rw("text_only", &kv::KvCache::textOnly,
            [](kv::KvCache& self, bool textOnly)
            {
                nb::gil_scoped_release release;
                self.setTextOnly(textOnly);
            })
        .def("supports_index_mode", &kv::KvCache::supportsIndexMode, nb::arg("mode"))
        .def_prop_ro("status", [](kv::KvCache const& kvc) { return kvc.status(); })
        .def_prop_ro("is_active", &kv::KvCache::isActive)
        .def_prop_ro("num_blocks", [](kv::KvCache const& self) { return self.numBlocks().value(); })
        .def_prop_ro("num_committed_blocks", &kv::KvCache::numCommittedBlocks)
        .def_prop_ro("num_committed_tokens", &kv::KvCache::numCommittedTokens)
        .def_prop_ro("cached_tokens_by_level", [](kv::KvCache const& self) { return self.cachedTokensByLevel().raw(); })
        .def("_get_last_cached_token_level",
            [](kv::KvCache const& self) -> std::optional<int>
            {
                auto const level = self.lastCachedTokenLevel();
                if (!level.has_value())
                {
                    return std::nullopt;
                }
                return level->value();
            })
        .def("_get_num_reusable_tokens_before_hybrid_pruning", &kv::KvCache::numReusableTokensBeforeHybridPruning)
        .def("_get_num_reusable_tokens_before_pruning", &kv::KvCache::numReusableTokensBeforePruning)
        // Opt-in superseded sliding-window anchor demotion applied by close() (eviction order only).
        .def_prop_ro("superseded_anchor_priority", &kv::KvCache::supersededAnchorPriority)
        .def(
            "set_superseded_anchor_priority",
            [](kv::KvCache& self, std::optional<kv::Priority> priority) { self.setSupersededAnchorPriority(priority); },
            nb::arg("priority").none())
        .def_prop_ro("num_demoted_anchor_pages", &kv::KvCache::numDemotedAnchorPages)
        // Both setters reach resize(), which takes the exclusive API lock: release the GIL first.
        .def_prop_rw("history_length", &kv::KvCache::historyLength,
            [](kv::KvCache& self, int hist)
            {
                nb::gil_scoped_release release;
                self.setHistoryLength(hist);
            })
        .def_prop_rw("capacity", &kv::KvCache::capacity,
            [](kv::KvCache& self, int cap)
            {
                nb::gil_scoped_release release;
                self.setCapacity(cap);
            })
        .def_prop_ro("tokens_per_block", &kv::KvCache::tokensPerBlock)
        .def_prop_rw(
            "beam_width", [](kv::KvCache const& self) { return self.beamWidth().value(); },
            [](kv::KvCache& self, int beamWidth)
            {
                nb::gil_scoped_release release;
                self.setBeamWidth(kv::BeamIndex{beamWidth});
            })
        .def_prop_rw(
            "cuda_stream",
            [](kv::KvCache const& self) -> intptr_t { return reinterpret_cast<intptr_t>(self.cudaStream()); },
            [](kv::KvCache& self, intptr_t stream) { self.setCudaStream(reinterpret_cast<CUstream>(stream)); })
        .def_rw("id", &kv::KvCache::id)
        .def_prop_ro(
            "manager", [](kv::KvCache& self) -> kv::KvCacheManager& { return self.manager(); },
            nb::rv_policy::reference_internal)
        .def_prop_ro("committed_tokens", &committedTokensList)
        .def_prop_ro("reuse_scope", &kv::KvCache::reuseScope)
        .def(
            "plan_committed_block_drop", [](kv::KvCache& self) { return self.planCommittedBlockDrop(); },
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "plan_committed_chain_demote",
            [](kv::KvCache& self, int fromBlock) { return self.planCommittedChainDemote(fromBlock); },
            nb::arg("from_block"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "plan_committed_chain_away",
            [](kv::KvCache& self, uint64_t tag) { return self.planCommittedChainAway(tag); }, nb::arg("tag"),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_aggregated_page_indices",
            [](kv::KvCache const& self, int layerGroupId, int beamIdx, bool validOnly) {
                return self.getAggregatedPageIndices(kv::LayerGroupId{layerGroupId}, kv::BeamIndex{beamIdx}, validOnly);
            },
            nb::arg("layer_group_id"), nb::arg("beam_id") = 0, nb::arg("valid_only") = false,
            // Takes the shared API lock, so it can block on a writer.
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "set_base_page_index_buf",
            [](kv::KvCache& self, int beamIdx, int layerGroupId, nb::object bufObj)
            {
                kv::BeamIndex const typedBeamIdx{beamIdx};
                kv::LayerGroupId const typedLayerGroupId{layerGroupId};
                if (bufObj.is_none())
                {
                    nb::gil_scoped_release release;
                    self.setBasePageIndexBuf(typedBeamIdx, typedLayerGroupId, nullptr, 0);
                    return;
                }
                // Accept any object exporting a 1-D writable int32 ('i') buffer.
                // PyBUF_ND is required so that memoryview exports shape + format together;
                // without it, Python refuses to present a non-byte format as a flat buffer.
                Py_buffer view;
                if (PyObject_GetBuffer(bufObj.ptr(), &view, PyBUF_WRITABLE | PyBUF_FORMAT | PyBUF_ND) != 0)
                    throw nb::python_error();
                struct Cleanup
                {
                    Py_buffer* v;
                    ~Cleanup()
                    {
                        PyBuffer_Release(v);
                    }
                } cleanup{&view};
                if (std::string(view.format) != "i" || view.ndim != 1)
                    throw std::invalid_argument("set_base_page_index_buf: buffer must be 1-D int32 ('i')");
                nb::gil_scoped_release release;
                self.setBasePageIndexBuf(typedBeamIdx, typedLayerGroupId, static_cast<int32_t*>(view.buf),
                    static_cast<int>(view.len / sizeof(int32_t)));
            },
            nb::arg("beam_idx"), nb::arg("layer_group_id"), nb::arg("buf").none());

    // Make Status accessible as _KVCache.Status.
    m.attr("_KVCache").attr("Status") = kvCacheStatus;

    // Reports the first invariant violation KVCM2 recorded, if any. Once set, every manager in
    // this process refuses further work and raises CorruptedError. Never clears, so a server can
    // poll it to decide to drain and restart.
    m.def(
        "poison_reason", []() -> std::optional<std::string> { return kv::Poison::reason(); },
        "First recorded KVCM2 invariant violation, or None.");

    // Reports the recorded violation and clears it, but only once no manager is alive: a poisoned
    // manager skipped its own cleanup, so re-enabling it would resume work on structures known to
    // be inconsistent. The reason is still returned in that case, and the latch stays set.
    m.def(
        "take_poison", []() -> std::optional<std::string> { return kv::takePoison(); },
        "Report the recorded KVCM2 violation and clear it if no manager is alive.");

    m.def(
        "num_live_managers", []() { return kv::KvCacheManager::numLiveManagers(); },
        "Number of constructed, not-yet-destroyed KVCacheManagers in this process.");

    // ---- Introspection -------------------------------------------------------
    auto mIntrospection = m.def_submodule("_introspection", "KV cache manager v2 introspection helpers");
    mIntrospection.def(
        "create_test_padding_cold_page_codec",
        [](std::map<int, size_t> coldPageBytesByLayer) -> std::unique_ptr<kv::IKvCacheColdPageCodec>
        { return std::make_unique<TestPaddingColdPageCodec>(std::move(coldPageBytesByLayer)); },
        nb::arg("cold_page_bytes_by_layer"));

    mIntrospection.def(
        "poison_for_testing", [](std::string const& reason) { kv::Poison::set("poison_for_testing", reason.c_str()); },
        nb::arg("reason"), "Set the KVCM2 poison latch directly, to exercise the refusal paths.");

    nb::class_<EventManagerTestBlock>(mIntrospection, "TestBlock").def("close", &EventManagerTestBlock::close);

    // CachedCudaEvent is internal: the retirement rules in kv_cache_manager_v2/AGENTS.md are not
    // something a Python caller can honour, and handing one out would let a copy outlive the
    // KvCache that recorded it. Exposed here for tests only.
    auto cachedCudaEvent
        = nb::class_<kv::CachedCudaEvent>(mIntrospection, "CachedCudaEvent")
              .def(nb::init<kv::CudaStream>(), nb::arg("stream"))
              .def("query_complete", &kv::CachedCudaEvent::queryComplete, nb::call_guard<nb::gil_scoped_release>())
              .def("synchronize", &kv::CachedCudaEvent::synchronize, nb::call_guard<nb::gil_scoped_release>())
              .def(
                  "wait_in_stream",
                  [](kv::CachedCudaEvent const& self, kv::CudaStream stream) { self.waitInStream(stream); },
                  nb::arg("stream"), nb::call_guard<nb::gil_scoped_release>())
              .def("close", &kv::CachedCudaEvent::close)
              .def("is_closed", &kv::CachedCudaEvent::isClosed);
    cachedCudaEvent.attr("NULL") = kv::CachedCudaEvent::makeNull();
    mIntrospection.def("stream_ordered_events_enabled", &kv::streamOrderedEventsEnabled,
        "Whether TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS=1 was set when the process first used it.");
    mIntrospection.def(
        "stream_ordered_event_counters",
        []()
        {
            auto const c = kv::streamOrderedEventCounters();
            nb::dict d;
            d["waits_issued"] = nb::cast(c.waitsIssued);
            d["waits_elided"] = nb::cast(c.waitsElided);
            d["merges_without_stream"] = nb::cast(c.mergesWithoutStream);
            d["merges_with_stream"] = nb::cast(c.mergesWithStream);
            return d;
        },
        "Process-wide counters of the stream-ordered event paths (counted only while enabled).");
    mIntrospection.def(
        "stream_wait_events",
        [](kv::CudaStream stream, std::vector<kv::CachedCudaEvent> const& events)
        {
            std::vector<CUevent> handles;
            handles.reserve(events.size());
            for (auto const& ev : events)
            {
                handles.push_back(ev.handle());
            }
            kv::streamWaitEvents(stream, std::move(handles));
        },
        nb::arg("stream"), nb::arg("events"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "merge_events", [](std::vector<kv::CachedCudaEvent> events) { return kv::mergeEvents(events); },
        nb::arg("events"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "make_test_block",
        [](kv::KvCacheManager& manager, nb::object tokenObject, std::vector<int> coveragePerLc, nb::object parentObject,
            nb::object reuseScopeObject)
        {
            auto [tokens, knownNoDigest] = castTokenIterable(tokenObject);
            if (tokens.empty())
            {
                throw std::invalid_argument("make_test_block requires at least one token");
            }
            if (coveragePerLc.size() != static_cast<size_t>(manager.lifeCycles().size().value()))
            {
                throw std::invalid_argument("coverage_per_lc length must match the manager lifecycle count");
            }
            for (int coverage : coveragePerLc)
            {
                if (coverage < 0 || coverage > static_cast<int>(tokens.size()))
                {
                    throw std::invalid_argument("lifecycle coverage must be between zero and the block token count");
                }
            }

            kv::NodeBase* parent = nullptr;
            if (parentObject.is_none())
            {
                parent = &manager.radixTree().addOrGetExisting(castReuseScope(std::move(reuseScopeObject)));
            }
            else
            {
                parent = nb::cast<EventManagerTestBlock&>(parentObject).block.get();
            }
            // addOrGetExistingBlock() may hand back a pre-existing block -- an exact-key
            // match, or a longer sibling covering these tokens. This helper then installs
            // pages into `storage` directly (bypassing replacePage()), which would clobber
            // that block's existing back-pointers, so reject the case outright: a test
            // asking for a block that already exists is a test bug.
            bool blockIsNew = false;
            auto block = kv::addOrGetExistingBlock(parent, std::move(tokens), knownNoDigest, &blockIsNew);
            if (!blockIsNew)
            {
                throw std::invalid_argument("make_test_block: an equivalent block is already in the tree");
            }

            kv::TypedVec<kv::LifeCycleId, kv::SlotCount> counts(manager.lifeCycles().size(), 0);
            for (kv::LifeCycleId lifeCycle{0}; lifeCycle < manager.lifeCycles().size(); ++lifeCycle)
            {
                counts[lifeCycle] = coveragePerLc.at(lifeCycle.value()) > 0 ? 1 : 0;
            }
            auto slots = manager.storage().newGpuSlots(counts);
            std::vector<kv::SharedPtr<kv::CommittedPage>> pages;
            pages.reserve(coveragePerLc.size());
            for (kv::LifeCycleId lifeCycle{0}; lifeCycle < manager.lifeCycles().size(); ++lifeCycle)
            {
                int const coverage = coveragePerLc.at(lifeCycle.value());
                if (coverage == 0)
                {
                    continue;
                }
                auto page = kv::makeShared<kv::CommittedPage>(
                    &manager.storage(), block, lifeCycle, kv::kHotLevel, coverage, kv::kPriorityDefault);
                page->setSlot(slots[lifeCycle].front());
                block->storage[lifeCycle] = page.get();
                pages.push_back(std::move(page));
            }
            return std::make_unique<EventManagerTestBlock>(std::move(block), std::move(pages));
        },
        nb::arg("manager"), nb::arg("tokens"), nb::arg("coverage_per_lc"), nb::arg("parent").none() = nb::none(),
        nb::arg("reuse_scope").none() = nb::none(), nb::keep_alive<0, 1>(), nb::keep_alive<0, 4>());
    mIntrospection.def(
        "set_test_block_page_cache_level",
        [](EventManagerTestBlock& block, int lifeCycleId, int cacheLevel)
        {
            auto const page = std::find_if(block.pages.begin(), block.pages.end(),
                [lifeCycleId](auto const& candidate) { return candidate->lifeCycle == kv::LifeCycleId{lifeCycleId}; });
            if (page == block.pages.end())
            {
                throw std::invalid_argument("test block has no page for the requested life cycle");
            }
            if ((*page)->scheduledForEviction())
            {
                (*page)->manager->excludeFromEviction(**page);
            }
            (*page)->cacheLevel = kv::CacheLevel{cacheLevel};
        },
        nb::arg("block"), nb::arg("life_cycle_id"), nb::arg("cache_level"));
    mIntrospection.def(
        "test_block_key", [](EventManagerTestBlock const& block) { return digestBytes(block.block->key); },
        nb::arg("block"));
    mIntrospection.def(
        "event_manager_add_stored_block",
        [](kv::EventManager& eventManager, EventManagerTestBlock const& block)
        { eventManager.addStoredBlock(*block.block); },
        nb::arg("event_manager"), nb::arg("block"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "event_manager_add_stored_life_cycle",
        [](kv::EventManager& eventManager, EventManagerTestBlock const& block, int lifeCycleId)
        { eventManager.addStoredLifeCycle(*block.block, kv::LifeCycleId{lifeCycleId}); },
        nb::arg("event_manager"), nb::arg("block"), nb::arg("life_cycle_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "streaming_event_sink_add_stored_block",
        [](kv::StreamingEventSink& eventSink, EventManagerTestBlock const& block)
        { eventSink.addStoredBlock(*block.block); },
        nb::arg("event_sink"), nb::arg("block"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "streaming_event_sink_add_stored_life_cycle",
        [](kv::StreamingEventSink& eventSink, EventManagerTestBlock const& block, int lifeCycleId)
        { eventSink.addStoredLifeCycle(*block.block, kv::LifeCycleId{lifeCycleId}); },
        nb::arg("event_sink"), nb::arg("block"), nb::arg("life_cycle_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "streaming_event_sink_add_removed_block",
        [](kv::StreamingEventSink& eventSink, EventManagerTestBlock const& block)
        { eventSink.addRemovedBlock(block.block->key); },
        nb::arg("event_sink"), nb::arg("block"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "streaming_event_sink_add_removed_life_cycle",
        [](kv::StreamingEventSink& eventSink, EventManagerTestBlock const& block, int lifeCycleId)
        { eventSink.addRemovedLifeCycle(block.block->key, kv::LifeCycleId{lifeCycleId}); },
        nb::arg("event_sink"), nb::arg("block"), nb::arg("life_cycle_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "active_page_stats",
        [](kv::KvCache const& kvCache)
        {
            auto [counts, unscheduledEvictable] = kv::KvCacheIntrospection::activePageStats(kvCache);
            return std::make_tuple(std::move(counts.raw()), std::move(unscheduledEvictable.raw()));
        },
        nb::arg("kv_cache"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("committed_page_is_linked", &kv::KvCacheIntrospection::committedPageIsLinked,
        nb::arg("kv_cache"), nb::arg("ordinal"), nb::arg("lc_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("all_tree_pages_droppable", &kv::KvCacheIntrospection::allTreePagesDroppable, nb::arg("manager"),
        nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "is_commit_allowed",
        [](kv::KvCache const& kvCache) { return kvCache.commitState() == kv::KvCache::CommitState::ALLOWED; },
        nb::arg("kv_cache"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "current_gpu_ratio",
        [](kv::KvCacheManager& manager)
        {
            auto ratio = manager.storage().getRatioList(kv::kHotLevel);
            return std::move(ratio.raw());
        },
        nb::arg("manager"), nb::call_guard<nb::gil_scoped_release>());
    // White-box test hooks: mutate auto-tuner state so accuracy tests can force
    // a pool rebalance. Mirror the Python manager's internal attributes.
    mIntrospection.def(
        "set_num_sampled_kv_caches",
        [](kv::KvCacheManager& manager, int value) { kv::KvCacheIntrospection::setNumSampledKvCaches(manager, value); },
        nb::arg("manager"), nb::arg("value"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "set_last_adjustment_time",
        [](kv::KvCacheManager& manager, double value)
        { kv::KvCacheIntrospection::setLastAdjustmentTime(manager, value); },
        nb::arg("manager"), nb::arg("value"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "set_target_ratio_list_gpu",
        [](kv::KvCacheManager& manager, std::vector<float> ratios)
        {
            kv::KvCacheIntrospection::setTargetRatioListGpu(
                manager, kv::TypedVec<kv::PoolGroupIndex, float>{std::move(ratios)});
        },
        nb::arg("manager"), nb::arg("ratios"), nb::call_guard<nb::gil_scoped_release>());
    // White-box reuse-tree introspection: mirror the Python manager's _life_cycles
    // and _radix_tree attributes so shared tests can inspect reuse state.
    mIntrospection.def(
        "attention_life_cycle_ids",
        [](kv::KvCacheManager& manager)
        {
            std::vector<int> result;
            for (auto const& [lcId, attn] : manager.lifeCycles().attentionLifeCycles())
                result.push_back(lcId.value());
            return result;
        },
        nb::arg("manager"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "swa_life_cycle_ids",
        [](kv::KvCacheManager& manager)
        {
            std::vector<int> result;
            for (auto const& [lcId, attn] : manager.lifeCycles().attentionLifeCycles())
                if (attn->windowSize.has_value())
                    result.push_back(lcId.value());
            return result;
        },
        nb::arg("manager"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "ssm_life_cycle_id",
        [](kv::KvCacheManager& manager) -> std::optional<int>
        {
            auto id = manager.lifeCycles().ssmLifeCycleId();
            if (id.has_value())
                return id->value();
            return std::nullopt;
        },
        nb::arg("manager"), nb::call_guard<nb::gil_scoped_release>());
    // Returns (num_tokens, pages) where pages[i] is None for a block with no page in
    // this lifecycle, else (slot_id, num_tokens_in_block).
    mIntrospection.def(
        "reuse_match_pages",
        [](kv::KvCacheManager& manager, nb::object reuseScope, nb::object tokens, int lcId, bool enablePartial)
        {
            auto rs = castReuseScope(reuseScope);
            int numTokens = 0;
            std::vector<std::optional<std::pair<int, int>>> pages;
            withTokens(tokens,
                [&](kv::TokenSpan view, bool knownNoDigest)
                {
                    nb::gil_scoped_release release;
                    auto matchResult = manager.radixTree().match(rs, view, knownNoDigest, enablePartial);
                    numTokens = matchResult.numTokens;
                    kv::LifeCycleId lc{lcId};
                    pages.reserve(matchResult.blocks.stdSize());
                    for (auto* block : matchResult.blocks)
                    {
                        auto* page = block->storage.at(lc);
                        if (page == nullptr)
                        {
                            pages.emplace_back(std::nullopt);
                            continue;
                        }
                        int const slotId = page->slotId().value();
                        pages.emplace_back(std::make_pair(slotId, page->numTokensInBlock));
                    }
                });
            return std::make_tuple(numTokens, std::move(pages));
        },
        nb::arg("manager"), nb::arg("reuse_scope"), nb::arg("tokens"), nb::arg("lc_id"),
        nb::arg("enable_partial") = false);
    // Returns (num_tokens, prios) where prios[i] is None for a block with no page in
    // this lifecycle, else (eviction priority, cache level, scheduled for eviction).
    mIntrospection.def(
        "reuse_match_page_priorities",
        [](kv::KvCacheManager& manager, nb::object reuseScope, nb::object tokens, int lcId)
        {
            auto rs = castReuseScope(reuseScope);
            int numTokens = 0;
            std::vector<std::optional<std::tuple<int, int, bool>>> prios;
            withTokens(tokens,
                [&](kv::TokenSpan view, bool knownNoDigest)
                {
                    nb::gil_scoped_release release;
                    auto const apiLock = manager.lockExclusive();
                    auto matchResult = manager.radixTree().match(rs, view, knownNoDigest, false);
                    numTokens = matchResult.numTokens;
                    kv::LifeCycleId lc{lcId};
                    prios.reserve(matchResult.blocks.stdSize());
                    for (auto* block : matchResult.blocks)
                    {
                        auto* page = block->storage.at(lc);
                        if (page == nullptr)
                        {
                            prios.emplace_back(std::nullopt);
                            continue;
                        }
                        prios.emplace_back(
                            std::make_tuple(page->priority, page->cacheLevel.value(), page->scheduledForEviction()));
                    }
                });
            return std::make_tuple(numTokens, std::move(prios));
        },
        nb::arg("manager"), nb::arg("reuse_scope"), nb::arg("tokens"), nb::arg("lc_id"));
    // Returns (num_tokens, counts) where counts[i] is None for a block with no page in
    // this lifecycle, else the matched page's planned_drop_count.
    mIntrospection.def(
        "reuse_match_planned_drop_counts",
        [](kv::KvCacheManager& manager, nb::object reuseScope, nb::object tokens, int lcId, bool enablePartial)
        {
            auto rs = castReuseScope(reuseScope);
            int numTokens = 0;
            std::vector<std::optional<int>> counts;
            withTokens(tokens,
                [&](kv::TokenSpan view, bool knownNoDigest)
                {
                    nb::gil_scoped_release release;
                    auto matchResult = manager.radixTree().match(rs, view, knownNoDigest, enablePartial);
                    numTokens = matchResult.numTokens;
                    kv::LifeCycleId lc{lcId};
                    counts.reserve(matchResult.blocks.stdSize());
                    for (auto* block : matchResult.blocks)
                    {
                        auto* page = block->storage.at(lc);
                        if (page == nullptr)
                            counts.emplace_back(std::nullopt);
                        else
                            counts.emplace_back(page->plannedDropCount);
                    }
                });
            return std::make_tuple(numTokens, std::move(counts));
        },
        nb::arg("manager"), nb::arg("reuse_scope"), nb::arg("tokens"), nb::arg("lc_id"),
        nb::arg("enable_partial") = false);
    mIntrospection.def(
        "compute_slots_for_batch",
        [](kv::KvCacheManager& manager, kv::BatchDesc const& batch, int tokensPerBlock,
            std::optional<kv::SwaScratchReuseConfig> const& swaScratchReuse) {
            return kv::KvCacheIntrospection::computeSlotsForBatch(manager, batch, tokensPerBlock, swaScratchReuse)
                .raw();
        },
        nb::arg("manager"), nb::arg("batch"), nb::arg("tokens_per_block"), nb::arg("swa_scratch_reuse") = std::nullopt);
    mIntrospection.def(
        "storage_utilization",
        [](kv::KvCacheManager& manager, int cacheLevel)
        {
            auto utilization = manager.storage().getUtilization(kv::CacheLevel{cacheLevel});
            return std::move(utilization.raw());
        },
        nb::arg("manager"), nb::arg("cache_level") = kv::kHotLevel.value(), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "grains_for_slots",
        [](kv::SlotCount numSlots, std::vector<size_t> const& slotSizeList, size_t granularity)
        {
            if (numSlots < 0)
            {
                throw std::invalid_argument("num_slots must be non-negative");
            }
            return kv::CacheLevelStorage::grainsForSlots(numSlots, typedPoolSizeList(slotSizeList), granularity);
        },
        nb::arg("num_slots"), nb::arg("slot_size_list"), nb::arg("granularity"),
        nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "grains_to_slots",
        [](size_t pgGrains, std::vector<size_t> const& slotSizeList, size_t granularity)
        {
            auto [slots, used]
                = kv::CacheLevelStorage::grainsToSlots(pgGrains, typedPoolSizeList(slotSizeList), granularity);
            return std::make_tuple(slots, used);
        },
        nb::arg("pg_grains"), nb::arg("slot_size_list"), nb::arg("granularity"),
        nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "ratio_to_slot_count_list",
        [](size_t quota, std::vector<std::vector<size_t>> const& slotSizeLists, std::vector<float> const& ratioList,
            size_t granularity, std::vector<kv::SlotCount> const& minSlots)
        {
            auto slotCountList = kv::CacheLevelStorage::ratioToSlotCountList(quota, typedSlotSizeLists(slotSizeLists),
                kv::TypedVec<kv::PoolGroupIndex, float>{ratioList}, granularity, typedSlotCounts(minSlots));
            std::vector<kv::SlotCount> result;
            result.reserve(slotCountList.stdSize());
            for (kv::SlotCount slotCount : slotCountList)
            {
                result.push_back(slotCount);
            }
            return result;
        },
        nb::arg("quota"), nb::arg("slot_size_lists"), nb::arg("ratio_list"), nb::arg("granularity"),
        nb::arg("min_slots"), nb::call_guard<nb::gil_scoped_release>());

    // CUDA virtual-memory primitives, reached through _introspection because they carry no
    // stability promise: the native disaggregated bounce buffer reserves one contiguous fabric
    // region with them and maps physical chunks into it up front.
    nb::class_<kv::PooledPhysMemAllocator>(mIntrospection, "PooledPhysMemAllocator")
        .def(nb::init<size_t>(), nb::arg("phys_mem_size"))
        .def_prop_ro("device_id", &kv::PooledPhysMemAllocator::deviceId);
    nb::class_<kv::VirtMem>(mIntrospection, "VirtMem")
        // keep_alive<1, 3>: VirtMem holds PooledPhysMemAllocator by reference, so the allocator
        // must outlive it. Argument 3 is the allocator (1 is self, 2 is vm_size).
        .def(nb::init<size_t, kv::PooledPhysMemAllocator&, size_t>(), nb::arg("vm_size"), nb::arg("phys_mem_allocator"),
            nb::arg("init_num_phys_mem") = 0, nb::keep_alive<1, 3>())
        .def("destroy", &kv::VirtMem::destroy)
        .def_prop_ro("address", &kv::VirtMem::address);

    // ---- Cold-page codec --------------------------------------------------
    nb::class_<kv::IKvCacheColdPageCodec>(m, "IKvCacheColdPageCodec");
    m.def("create_default_kv_cache_cold_page_codec", &kv::createDefaultKvCacheColdPageCodec,
        "Create the default lossless cold-page codec. Passing cold_page_codec=None to KVCacheManager already selects "
        "this codec, so normal users do not need to call this factory. It is primarily provided to demonstrate how a "
        "native codec factory exposes an owning IKvCacheColdPageCodec object for transfer into KVCacheManager. Any "
        "KVCacheManager construction attempt consumes an explicitly supplied codec, including an attempt that fails.");

    // ---- KvCacheManager ----------------------------------------------------
    nb::class_<kv::KvCacheManager>(m, "KVCacheManager")
        .def(
            "__init__",
            [](kv::KvCacheManager* self, kv::KVCacheManagerConfig const& config, nb::object eventManager,
                nb::object codecObject)
            {
                std::shared_ptr<kv::EventSink> eventSink;
                if (!eventManager.is_none())
                {
                    eventSink = nb::cast<std::shared_ptr<kv::EventSink>>(eventManager);
                }

                std::unique_ptr<kv::IKvCacheColdPageCodec> codec;
                if (!codecObject.is_none())
                {
                    if (!nb::isinstance<kv::IKvCacheColdPageCodec>(codecObject))
                    {
                        throw nb::type_error("cold_page_codec must be an IKvCacheColdPageCodec instance or None");
                    }
                    try
                    {
                        codec = nb::cast<std::unique_ptr<kv::IKvCacheColdPageCodec>>(codecObject);
                    }
                    catch (nb::cast_error const&)
                    {
                        // A codec is consumed by the construction it is passed to, whether that construction
                        // succeeds or fails, so reusing the wrapper finds a relinquished nanobind instance.
                        // Report the Python-conventional TypeError instead of letting nb::cast_error (an alias
                        // of std::bad_cast) surface as an opaque RuntimeError.
                        throw nb::type_error(
                            "cold_page_codec has already been consumed by a KVCacheManager construction attempt and "
                            "cannot be supplied again");
                    }
                    if (!codec)
                    {
                        throw std::invalid_argument(
                            "cold_page_codec must own a non-null IKvCacheColdPageCodec pointer");
                    }
                }

                nb::gil_scoped_release release;
                new (self) kv::KvCacheManager(config, std::move(eventSink), std::move(codec));
            },
            nb::arg("config"), nb::arg("event_manager").none() = nb::none(),
            nb::arg("cold_page_codec").none() = nb::none())
        .def("shutdown", &kv::KvCacheManager::shutdown, nb::call_guard<nb::gil_scoped_release>())
        .def("is_sparse", &kv::KvCacheManager::isSparse, nb::arg("layer_id"), nb::arg("data_role"))
        .def(
            "clear_reusable_blocks", &kv::KvCacheManager::clearReusableBlocks, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "drop_committed_blocks",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens,
                std::vector<int> blockRanges)
            {
                kv::ReuseScope const reuseScope = castReuseScope(std::move(reuseScopeObj));
                auto const counts = withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        nb::gil_scoped_release release;
                        return self->dropCommittedBlocks(reuseScope, view, knownNoDigest, blockRanges);
                    });
                nb::dict out;
                out["matched_blocks"] = nb::cast(counts.matchedBlocks);
                out["dropped"] = nb::cast(counts.dropped);
                out["held"] = nb::cast(counts.held);
                out["unqueued"] = nb::cast(counts.unqueued);
                return out;
            },
            nb::arg("reuse_scope").none(), nb::arg("input_tokens"), nb::arg("block_ranges"),
            "Drop the committed pages of blocks [beg, end) (block_ranges = beg0, end0, beg1, end1, ...) along the "
            "full-block token path of input_tokens from the reuse tree, unless a request holds them. Returns counts "
            "(matched_blocks, dropped, held, unqueued).")
        .def(
            "reprioritize_committed_blocks",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens,
                std::vector<int> blockRanges, int priority)
            {
                kv::ReuseScope const reuseScope = castReuseScope(std::move(reuseScopeObj));
                auto const counts = withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        nb::gil_scoped_release release;
                        return self->reprioritizeCommittedBlocks(
                            reuseScope, view, knownNoDigest, blockRanges, priority);
                    });
                nb::dict out;
                out["matched_blocks"] = nb::cast(counts.matchedBlocks);
                out["requeued"] = nb::cast(counts.requeued);
                out["held"] = nb::cast(counts.held);
                out["unqueued"] = nb::cast(counts.unqueued);
                out["unchanged"] = nb::cast(counts.unchanged);
                return out;
            },
            nb::arg("reuse_scope").none(), nb::arg("input_tokens"), nb::arg("block_ranges"), nb::arg("priority"),
            "Give the committed pages of blocks [beg, end) (block_ranges pairs) along the full-block token path of "
            "input_tokens priority `priority`: a queued page is requeued under it, a page a request holds keeps it "
            "for its release. Returns counts (matched_blocks, requeued, held, unqueued, unchanged).")
        .def(
            "borrow_external_pages",
            [](kv::KvCacheManager& self, int lifeCycle, int count, int priority, int floor, uintptr_t stream)
            { return self.borrowExternalPages(kv::LifeCycleId{lifeCycle}, count, priority, floor, stream); },
            nb::arg("life_cycle"), nb::arg("count"), nb::arg("priority"), nb::arg("floor"), nb::arg("stream"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Lend `count` GPU slots of the pool group of life cycle (layer group) `life_cycle`, HELD, as tags; "
            "empty unless all fit in free slots plus pages queued below `floor`. `stream` waits for the slots' "
            "previous users.")
        .def("hold_external_pages", &kv::KvCacheManager::holdExternalPages, nb::arg("tags"),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "unhold_external_pages",
            [](kv::KvCacheManager& self, std::vector<uint64_t> const& tags, int priority, uintptr_t stream)
            { return self.unholdExternalPages(tags, priority, stream); },
            nb::arg("tags"), nb::arg("priority"), nb::arg("stream") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "release_external_pages",
            [](kv::KvCacheManager& self, std::vector<uint64_t> const& tags, uintptr_t stream)
            { return self.releaseExternalPages(tags, stream); },
            nb::arg("tags"), nb::arg("stream") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("take_revoked_external_pages", &kv::KvCacheManager::takeRevokedExternalPages,
            nb::call_guard<nb::gil_scoped_release>())
        .def("external_page_slot_ids", &kv::KvCacheManager::externalPageSlotIds, nb::arg("tags"),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("num_external_pages", &kv::KvCacheManager::numExternalPages)
        .def(
            "num_evictable_pages_below",
            [](kv::KvCacheManager const& self, int lifeCycle, int bound)
            { return self.numEvictablePagesBelow(kv::LifeCycleId{lifeCycle}, bound); },
            nb::arg("life_cycle"), nb::arg("bound"), nb::call_guard<nb::gil_scoped_release>(),
            "Pages of the pool group of life cycle `life_cycle` queued for eviction below priority `bound`: with the "
            "free slots, what borrow_external_pages with floor `bound` may take.")
        .def(
            "external_page_generations",
            [](kv::KvCacheManager& self, int lifeCycle)
            { return self.externalPageGenerations(kv::LifeCycleId{lifeCycle}); },
            nb::arg("life_cycle"), nb::call_guard<nb::gil_scoped_release>(),
            "(host address, number of slots) of the generation words of the pool group of `life_cycle`: one "
            "uint64 per slot, +1 whenever a lent slot is revoked or given back, before the slot is reused.")
        .def(
            "create_kv_cache",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens,
                std::optional<kv::RequestIdType> id, nb::object customPriorityCallback,
                std::optional<int> expectedPromptLength, std::optional<bool> textOnly, bool enableRequestStats)
            {
                kv::ReuseScope reuseScope = castReuseScope(std::move(reuseScopeObj));
                kv::KvCache::PriorityCb priorityCb = castPriorityCallback(*self, std::move(customPriorityCallback));
                if (inputTokens.is_none())
                {
                    nb::gil_scoped_release release;
                    return self->createKvCache(std::move(reuseScope), kv::TokenSpan{}, id, std::move(priorityCb),
                        expectedPromptLength, textOnly, enableRequestStats);
                }
                return withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        // Guard the text_only claim against the actual input tokens (see commit()).
                        bool const resolvedTextOnly = textOnly.value_or(self->textOnly());
                        TLLM_CHECK_WITH_INFO(!(resolvedTextOnly && !knownNoDigest),
                            "create_kv_cache received digest input_tokens on a text_only sequence — hashing would be "
                            "corrupted");
                        std::optional<int> promptLen = expectedPromptLength;
                        if (!promptLen.has_value() && view.size() != 0)
                        {
                            promptLen = static_cast<int>(view.size());
                        }
                        nb::gil_scoped_release release;
                        return self->createKvCache(std::move(reuseScope), view, id, std::move(priorityCb), promptLen,
                            textOnly, enableRequestStats);
                    });
            },
            nb::arg("reuse_scope") = nb::none(), nb::arg("input_tokens") = nb::none(), nb::arg("id") = std::nullopt,
            nb::arg("custom_priority_callback") = nb::none(), nb::arg("expected_prompt_length") = std::nullopt,
            nb::arg("text_only") = std::nullopt, nb::arg("enable_request_stats") = false)
        .def(
            "probe_reuse",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens)
            {
                kv::ReuseScope reuseScope = castReuseScope(std::move(reuseScopeObj));
                if (inputTokens.is_none())
                {
                    nb::gil_scoped_release release;
                    return self->probeReuse(std::move(reuseScope), kv::TokenSpan{}, /*knownNoDigest=*/true);
                }
                return withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        nb::gil_scoped_release release;
                        return self->probeReuse(std::move(reuseScope), view, knownNoDigest);
                    });
            },
            nb::arg("reuse_scope") = nb::none(), nb::arg("input_tokens") = nb::none())
        .def(
            "probe_first_new_block_key",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens) -> nb::object
            {
                kv::ReuseScope const reuseScope = castReuseScope(std::move(reuseScopeObj));
                if (inputTokens.is_none())
                {
                    return nb::none();
                }
                return withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest) -> nb::object
                    {
                        std::optional<kv::BlockKey> key;
                        {
                            nb::gil_scoped_release release;
                            key = self->probeFirstNewBlockKey(reuseScope, view, knownNoDigest);
                        }
                        if (!key)
                        {
                            return nb::none();
                        }
                        return nb::bytes(reinterpret_cast<char const*>(key->data()), key->size());
                    });
            },
            nb::arg("reuse_scope") = nb::none(), nb::arg("input_tokens") = nb::none())
        .def(
            "probe_away",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens)
            {
                kv::ReuseScope const reuseScope = castReuseScope(std::move(reuseScopeObj));
                kv::BlockRadixTree::AwayMatch r;
                if (!inputTokens.is_none())
                {
                    r = withTokens(inputTokens,
                        [&](kv::TokenSpan view, bool knownNoDigest)
                        {
                            nb::gil_scoped_release release;
                            return self->probeAway(reuseScope, view, knownNoDigest);
                        });
                }
                return nb::make_tuple(r.realTokens, r.virtualTokens, r.firstAwayOrdinal, r.awayTag);
            },
            nb::arg("reuse_scope") = nb::none(), nb::arg("input_tokens") = nb::none(),
            "(real_tokens, virtual_tokens, first_away_ordinal, away_tag): the reusable depth, the depth with away "
            "blocks read as present, and the first away block on the token path.")
        .def(
            "create_return_slot_reserve",
            // Taking the manager as a shared_ptr gives the Python-owned instance a live owner for the reserve's
            // shared_from_this(), as create_kv_cache does; the reserve keeps the Python object alive.
            [](std::shared_ptr<kv::KvCacheManager> self, kv::SlotCount targetSlots)
            {
                nb::gil_scoped_release release;
                return self->createReturnSlotReserve(targetSlots);
            },
            nb::arg("target_slots"))
        .def("get_mem_pool_base_address", &kv::KvCacheManager::getMemPoolBaseAddress, nb::arg("layer_id"),
            nb::arg("data_role"), nb::arg("index_mode") = std::nullopt, nb::call_guard<nb::gil_scoped_release>())
        .def("get_page_stride", &kv::KvCacheManager::getPageStride, nb::arg("layer_id"), nb::arg("data_role"))
        .def("get_page_index_scale", &kv::KvCacheManager::getPageIndexScale, nb::arg("layer_id"), nb::arg("data_role"))
        .def("get_page_index_upper_bound", &kv::KvCacheManager::getPageIndexUpperBound, nb::arg("layer_id"),
            nb::arg("data_role"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "resize",
            [](kv::KvCacheManager& self, int cacheLevel, size_t quota, bool bestEfforts)
            { return self.resize(kv::CacheLevel{cacheLevel}, quota, bestEfforts); },
            nb::arg("cache_level"), nb::arg("quota"), nb::arg("best_efforts") = false,
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_quota",
            [](kv::KvCacheManager const& self, int cacheLevel) { return self.getQuota(kv::CacheLevel{cacheLevel}); },
            nb::arg("cache_level"), nb::call_guard<nb::gil_scoped_release>())
        .def("get_committed_stats", &kv::KvCacheManager::getCommittedStats, nb::call_guard<nb::gil_scoped_release>())
        .def("get_and_reset_iteration_stats",
            [](kv::KvCacheManager& self)
            {
                auto stats = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getAndResetIterationStats();
                }();
                return castIterationStatsByLifeCycle(stats);
            })
        .def("get_and_reset_ssm_snapshot_iteration_stats",
            [](kv::KvCacheManager& self)
            {
                auto stats = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getAndResetSsmSnapshotIterationStats();
                }();
                return castSsmSnapshotIterationStatsByLifeCycle(stats);
            })
        .def("record_request_suspended", &kv::KvCacheManager::recordRequestSuspended,
            nb::call_guard<nb::gil_scoped_release>())
        .def("record_request_resumed", &kv::KvCacheManager::recordRequestResumed,
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_and_reset_iteration_suspend_resume_stats",
            &kv::KvCacheManager::getAndResetIterationSuspendResumeStats, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "chain_demote_stats",
            [](kv::KvCacheManager const& self)
            {
                auto const stats = self.demotionStats();
                return std::make_pair(stats.destroyedDemotedPages, stats.undemotedPages);
            },
            // Takes the shared API lock, so it can block on a writer.
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_remote_host_tier_stats",
            [](kv::KvCacheManager const& self)
            {
                auto const stats = self.remoteHostTierStats();
                nb::dict result;
                result["level"] = stats.storage.level;
                result["lent_bytes"] = stats.storage.lentBytes;
                result["num_chunks"] = stats.storage.numChunks;
                result["demoted_pages"] = stats.storage.demotedPages;
                result["demoted_bytes"] = stats.storage.demotedBytes;
                result["promoted_pages"] = stats.storage.promotedPages;
                result["promoted_bytes"] = stats.storage.promotedBytes;
                result["gpu_kernel_host_copies"] = stats.storage.gpuKernelHostCopies;
                result["host_function_host_copies"] = stats.storage.hostFunctionHostCopies;
                result["hit_tokens"] = stats.hitTokens;
                return result;
            })
        .def("get_remote_host_address_ranges", &kv::KvCacheManager::remoteHostAddressRanges,
            nb::call_guard<nb::gil_scoped_release>())
        // keep_alive<1, 3>: the manager calls the table, which `owner` (the Python object that holds it) keeps
        // valid, until the manager itself is gone, whatever order the two are collected in.
        .def(
            "attach_store_level_io",
            [](kv::KvCacheManager& self, uintptr_t table, nb::handle /*owner*/)
            {
                nb::gil_scoped_release release;
                self.attachStoreLevelIo(table);
            },
            nb::arg("table"), nb::arg("owner"), nb::keep_alive<1, 3>())
        .def("detach_store_level_io", &kv::KvCacheManager::detachStoreLevelIo, nb::arg("timeout_s") = 120.0,
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "keep_free_bytes",
            [](kv::KvCacheManager& self, int level, size_t bytes)
            { return static_cast<int64_t>(self.keepFreeBytes(kv::CacheLevel{level}, bytes)); },
            nb::arg("level"), nb::arg("bytes"), nb::call_guard<nb::gil_scoped_release>())
        .def("get_store_level_stats",
            [](kv::KvCacheManager const& self)
            {
                kv::StoreLevelStatsAll stats;
                {
                    // The IO table's stats may wait on its own lock; never with the GIL held.
                    nb::gil_scoped_release release;
                    stats = self.storeLevelStats();
                }
                nb::dict result;
                result["level"] = stats.storage.level;
                result["quota_bytes"] = stats.storage.quotaBytes;
                result["num_slots"] = stats.storage.numSlots;
                result["demoted_pages"] = stats.storage.demotedPages;
                result["demoted_bytes"] = stats.storage.demotedBytes;
                result["promoted_pages"] = stats.storage.promotedPages;
                result["promoted_bytes"] = stats.storage.promotedBytes;
                result["promoted_to_gpu_pages"] = stats.storage.promotedToGpuPages;
                result["prefetched_pages"] = stats.storage.prefetchedPages;
                result["ops_enqueued"] = stats.storage.opsEnqueued;
                result["ops_submitted"] = stats.storage.opsSubmitted;
                result["reserve_calls"] = stats.storage.reserveCalls;
                result["reserve_evicted_slots"] = stats.storage.reserveEvictedSlots;
                result["parked_streams"] = stats.storage.parkedStreams;
                result["staging_fallbacks"] = stats.storage.stagingFallbacks;
                result["reserve_failures"] = stats.storage.reserveFailures;
                result["failed_put_ops"] = stats.storage.failedPutOps;
                result["failed_get_ops"] = stats.storage.failedGetOps;
                result["lost_slots"] = stats.storage.lostSlots;
                result["unreadable_matches"] = stats.storage.unreadableMatches;
                result["fault_degrade"] = static_cast<int>(stats.storage.faultDegrade);
                result["io_attached"] = static_cast<int>(stats.ioAttached);
                result["put_ops"] = stats.io.putOps;
                result["put_rows"] = stats.io.putRows;
                result["put_bytes"] = stats.io.putBytes;
                result["get_ops"] = stats.io.getOps;
                result["get_rows"] = stats.io.getRows;
                result["get_bytes"] = stats.io.getBytes;
                result["retries"] = stats.io.retries;
                result["queued_ops"] = stats.io.queuedOps;
                result["max_queued_ops"] = stats.io.maxQueuedOps;
                result["put_p50_us"] = stats.io.putP50Us;
                result["put_p99_us"] = stats.io.putP99Us;
                result["get_p50_us"] = stats.io.getP50Us;
                result["get_p99_us"] = stats.io.getP99Us;
                return result;
            })
        .def(
            "get_storage_statistics",
            [](kv::KvCacheManager const& self, int cacheLevel)
            { return self.getStorageStatistics(kv::CacheLevel{cacheLevel}).raw(); },
            nb::arg("cache_level") = kv::kHotLevel.value(), nb::call_guard<nb::gil_scoped_release>())
        .def("get_and_reset_iteration_disk_prefetch_blocks",
            &kv::KvCacheManager::getAndResetIterationDiskPrefetchBlocks, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_life_cycle_pool_group_indices",
            [](kv::KvCacheManager const& self, int cacheLevel)
            {
                auto const mapping = self.getLifeCyclePoolGroupIndices(kv::CacheLevel{cacheLevel});
                std::vector<int> result;
                result.reserve(mapping.stdSize());
                for (auto const poolGroup : mapping)
                {
                    result.push_back(poolGroup.value());
                }
                return result;
            },
            nb::arg("cache_level") = kv::kHotLevel.value(), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_and_reset_iteration_cached_tokens_by_level",
            [](kv::KvCacheManager& self) { return self.getAndResetIterationCachedTokensByLevel().raw(); },
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_and_reset_iteration_reused_blocks_by_level",
            [](kv::KvCacheManager& self)
            {
                auto stats = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getAndResetIterationReusedBlocksByLevel();
                }();
                nb::dict result;
                for (auto const& [lifeCycle, byLevel] : stats)
                {
                    result[nb::cast(lifeCycle.value())] = nb::cast(byLevel);
                }
                return result;
            })
        .def(
            "get_and_reset_iteration_peak_block_stats",
            [](kv::KvCacheManager& self, int cacheLevel)
            {
                auto stats = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getAndResetIterationPeakBlockStats(kv::CacheLevel{cacheLevel});
                }();
                return castPeakBlockStats(stats);
            },
            nb::arg("cache_level"))
        .def("get_and_reset_iteration_peak_block_stats_by_level",
            [](kv::KvCacheManager& self)
            {
                auto stats = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getAndResetIterationPeakBlockStatsByLevel();
                }();
                nb::list result;
                for (auto const& statsByPoolGroup : stats)
                {
                    result.append(castPeakBlockStats(statsByPoolGroup));
                }
                return result;
            })
        .def("mark_stats_dirty", &kv::KvCacheManager::markStatsDirty, nb::arg("kv_cache_id").none(),
            nb::call_guard<nb::gil_scoped_release>())
        .def("clear_stats_dirty", &kv::KvCacheManager::clearStatsDirty, nb::arg("kv_cache_id").none(),
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_dirty_stats_kv_cache_ids",
            [](kv::KvCacheManager const& self)
            {
                auto ids = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getDirtyStatsKvCacheIds();
                }();
                return castRequestIds(ids);
            })
        .def("mark_stats_excluded", &kv::KvCacheManager::markStatsExcluded, nb::arg("kv_cache_id").none(),
            nb::call_guard<nb::gil_scoped_release>())
        .def("clear_stats_excluded", &kv::KvCacheManager::clearStatsExcluded, nb::arg("kv_cache_id").none(),
            nb::call_guard<nb::gil_scoped_release>())
        .def("is_stats_excluded", &kv::KvCacheManager::isStatsExcluded, nb::arg("kv_cache_id").none(),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("tokens_per_block", &kv::KvCacheManager::tokensPerBlock)
        .def_prop_ro("event_manager",
            [](kv::KvCacheManager const& self)
            { return std::dynamic_pointer_cast<kv::EventManager>(self.eventSink()); })
        .def_prop_ro("init_config", [](kv::KvCacheManager const& self) { return self.config(); })
        .def_prop_ro("cache_tier_list", [](kv::KvCacheManager const& self) { return self.cacheTierList().raw(); })
        .def_prop_ro("all_buffer_ids", &kv::KvCacheManager::allBufferIds)
        .def_prop_ro("pool_group_descs",
            [](kv::KvCacheManager const& self)
            {
                nb::gil_scoped_release release;
                return self.poolGroupDescs().raw();
            })
        .def("clamp_max_seq_len_for_mem", &kv::KvCacheManager::clampMaxSeqLenForMem, nb::arg("batch_size"),
            nb::arg("token_num_upper_bound"), nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("allow_seq_rebasing", &kv::KvCacheManager::allowSeqRebasing)
        .def_prop_ro("enable_partial_match", &kv::KvCacheManager::enablePartialMatch)
        .def_prop_ro("enable_partial_commit", &kv::KvCacheManager::enablePartialCommit)
        .def_prop_ro("enable_swa_scratch_reuse", &kv::KvCacheManager::isSwaScratchReuseEnabled)
        .def(
            "supports_index_mode",
            [](kv::KvCacheManager const& self, kv::PageIndexMode mode) -> nb::object
            {
                auto result = self.supportsIndexMode(mode);
                if (!result.has_value())
                    return nb::none();
                return nb::cast(*result);
            },
            nb::arg("mode"))
        .def_prop_ro("commit_min_snapshot", &kv::KvCacheManager::commitMinSnapshot)
        .def_prop_ro("num_layers", &kv::KvCacheManager::numLayers)
        .def_prop_ro("layer_ids", &kv::KvCacheManager::layerIds)
        .def_prop_ro(
            "layer_grouping", [](kv::KvCacheManager const& self) { return self.layerGrouping().raw(); },
            "Layers grouped by shared lifecycle/pool allocation. The iteration order of the "
            "layer lists (and of the groups) is NOT an API contract and may differ across "
            "backends/runs; do not rely on it for buffer/pool memory order -- use "
            "pool_group_descs (PoolGroupDesc.pools[i].base_address + coalesced_buffers) instead.")
        .def(
            "get_layer_group_id",
            [](kv::KvCacheManager const& self, kv::LayerId layerId) { return self.getLayerGroupId(layerId).value(); },
            nb::arg("layer_id"))
        .def("get_page_index_converter", &kv::KvCacheManager::getPageIndexConverter, nb::arg("layer_id"),
            nb::arg("data_role"))
        .def(
            "get_aggregated_pages",
            [](kv::KvCacheManager const& self, nb::object buffers)
            {
                std::vector<kv::BufferId> ids;
                for (auto item : nb::cast<nb::iterable>(buffers))
                    ids.push_back(nb::cast<kv::BufferId>(item));
                nb::gil_scoped_release release;
                return self.getAggregatedPages(ids);
            },
            nb::arg("buffers"))
        .def("adjust", &kv::KvCacheManager::adjust, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("need_adjustment",
            [](kv::KvCacheManager const& self)
            {
                nb::gil_scoped_release release;
                return self.needAdjustment();
            });

    // ---- PageIndexConverter ------------------------------------------------
    nb::class_<kv::PageIndexConverter>(m, "PageIndexConverter")
        .def_ro("scale", &kv::PageIndexConverter::scale)
        .def_ro("expansion", &kv::PageIndexConverter::expansion)
        .def_ro("layer_offset", &kv::PageIndexConverter::layerOffset)
        .def_ro("scratch_pages_per_block", &kv::PageIndexConverter::scratchPagesPerBlock)
        .def(
            "__call__",
            [](kv::PageIndexConverter const& self, std::vector<int> const& baseIndices,
                std::optional<kv::PageIndexMode> indexMode, nb::object scratchObj) -> std::vector<int>
            {
                kv::ScratchDesc const* scratch = nullptr;
                std::optional<kv::ScratchDesc> scratchHolder;
                if (!scratchObj.is_none())
                {
                    scratchHolder = nb::cast<kv::ScratchDesc>(scratchObj);
                    scratch = &*scratchHolder;
                }
                return self(baseIndices, indexMode, scratch);
            },
            nb::arg("base_indices"), nb::arg("index_mode") = nb::none(), nb::arg("scratch") = nb::none());

    m.def(
        "gen_multimodal_cache_key_tokens",
        [](int idOffset, nb::bytes multiModalDataDigest, int numTokens, int tokenOffset)
        {
            auto const digestSize = nb::len(multiModalDataDigest);
            if (digestSize != kv::kDIGEST_LEN)
            {
                throw std::invalid_argument("multi_modal_data_digest must have length kDIGEST_LEN");
            }
            auto const* first = reinterpret_cast<uint8_t const*>(multiModalDataDigest.c_str());
            std::vector<uint8_t> digest(first, first + digestSize);
            return tokenList(kv::genMultimodalCacheKeyTokens(idOffset, digest, numTokens, tokenOffset));
        },
        nb::arg("id_offset"), nb::arg("multi_modal_data_digest"), nb::arg("num_tokens"), nb::arg("token_offset") = 0);
    // Lazy iterator yielding (token_block, key) pairs; hashes one block per __next__.
    nb::class_<BlockchainKeyIterator>(m, "_BlockchainKeyIterator")
        .def("__iter__", [](nb::handle self) { return self; })
        .def("__next__", &BlockchainKeyIterator::next);
    m.def(
        "sequence_to_blockchain_keys",
        [](int tokensPerBlock, nb::object reuseScopeObj, nb::object tokensObj)
        {
            auto const rs = castReuseScope(std::move(reuseScopeObj));
            auto [vec, knownNoDigest] = castTokenIterable(tokensObj);
            return BlockchainKeyIterator(tokensPerBlock, rs, std::move(vec), knownNoDigest);
        },
        nb::arg("tokens_per_block"), nb::arg("reuse_scope"), nb::arg("tokens"));
}

} // namespace tensorrt_llm::nanobind::batch_manager
