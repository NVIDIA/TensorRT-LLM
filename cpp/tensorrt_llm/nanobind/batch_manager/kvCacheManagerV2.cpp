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
#include "kv_cache_manager_v2/sparseCacheKernels.h"
#include "kv_cache_manager_v2/stats.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/streamingEventSink.h"
#include "kv_cache_manager_v2/utils/copyUtils.h"
#include "kv_cache_manager_v2/utils/cudaContextScope.h"
#include "tensorrt_llm/common/envUtils.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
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
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace nb = nanobind;
namespace kv = tensorrt_llm::batch_manager::kv_cache_manager_v2;

namespace tensorrt_llm::nanobind::batch_manager
{
namespace
{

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
        if (nb::isinstance<kv::MmItemContext>(item))
        {
            vec.emplace_back(nb::cast<kv::MmItemContext>(item));
            knownNoDigest = false;
        }
        else if (nb::isinstance<nb::bytes>(item))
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

// GIL fast path for short, frequent calls (probe_reuse, KvCache.resize, get_storage_statistics), on a
// manager a model opted in (KvCacheManager::setGilFastPath; off by default). Releasing the GIL around
// such a call costs a GIL handoff whenever another Python thread is runnable: the caller then
// waits up to the interpreter switch interval to run again, far longer than the call itself. So
// when the manager's API lock is free right now, take it without waiting and run the call with
// the GIL held; the core's own lock acquisitions nest inside. When the lock is busy, release the
// GIL and block as usual. The GIL is never held while waiting for the API lock, so the deadlock
// rule in kv_cache_manager_v2/AGENTS.md (a lock holder may need the GIL) still holds.
// TRTLLM_KVCM2_DISABLE_GIL_FASTPATH=1 always releases first.
//
// A probe hashes and walks its prompt block by block, so its cost grows with the prompt. Up to
// kGilFastPathMaxProbeTokens it stays well under one switch interval (a few hundred microseconds);
// a longer probe releases the GIL and takes the shared lock, so other threads keep running and may
// probe concurrently.
constexpr size_t kGilFastPathMaxProbeTokens = size_t{1} << 18;

static bool gilFastPathEnabled()
{
    static bool const enabled = !tensorrt_llm::common::getBoolEnv("TRTLLM_KVCM2_DISABLE_GIL_FASTPATH");
    return enabled;
}

// canRunFast is checked while the lock is held, so it may read state that other API calls write
// with the GIL released; when it says no, the lock is dropped before the GIL is released.
template <class Fn, class CanRunFast>
static auto callWithGilFastPath(kv::KvCacheManager const& manager, Fn&& fn, CanRunFast&& canRunFast)
{
    if (manager.gilFastPath() && gilFastPathEnabled())
    {
        auto const fast = manager.tryLockExclusive();
        if (fast.acquired() && canRunFast())
        {
            return fn();
        }
    }
    nb::gil_scoped_release release;
    return fn();
}

template <class Fn>
static auto callWithGilFastPath(kv::KvCacheManager const& manager, Fn&& fn)
{
    return callWithGilFastPath(manager, std::forward<Fn>(fn), [] { return true; });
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

//! Pool selectors, defaulting to every pool of each group when not given -- which is what
//! a single-budget caller means, and keeps the simple form of these helpers simple.
static kv::TypedVec<kv::PoolGroupIndex, std::vector<kv::PoolIndex>> typedPoolSelectors(
    std::optional<std::vector<std::vector<int32_t>>> const& pools,
    kv::TypedVec<kv::PoolGroupIndex, kv::TypedVec<kv::PoolIndex, size_t>> const& sizes)
{
    kv::TypedVec<kv::PoolGroupIndex, std::vector<kv::PoolIndex>> result;
    if (!pools.has_value())
    {
        for (auto const& group : sizes)
        {
            std::vector<kv::PoolIndex> all;
            for (kv::PoolIndex p{0}; p < group.size(); ++p)
            {
                all.push_back(p);
            }
            result.push_back(std::move(all));
        }
        return result;
    }
    for (auto const& group : *pools)
    {
        std::vector<kv::PoolIndex> picked;
        picked.reserve(group.size());
        for (int32_t p : group)
        {
            if (p < 0)
            {
                throw std::invalid_argument("pool indices must be non-negative");
            }
            picked.push_back(kv::PoolIndex{p});
        }
        result.push_back(std::move(picked));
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

static kv::KvCache::PriorityCb castPriorityCallback(kv::KvCacheManager const& manager, nb::object callback)
{
    if (callback.is_none())
    {
        return {};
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

//! Wrap device memory the caller does not own as a DLPack array, so torch.from_dlpack and
//! friends can consume it. `owner` is kept alive for the array's lifetime, which is what
//! stops the underlying allocation vanishing beneath it.
using DeviceArray1D = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cuda>;
using DeviceArray2D = nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig, nb::device::cuda>;
using DeviceArray3D = nb::ndarray<int32_t, nb::ndim<3>, nb::c_contig, nb::device::cuda>;

static int currentCudaDevice()
{
    CUdevice device = 0;
    kv::cuCheck(cuCtxGetDevice(&device));
    return static_cast<int>(device);
}

static DeviceArray1D makeDeviceArray1D(CUdeviceptr data, int32_t count, nb::handle owner)
{
    return DeviceArray1D{reinterpret_cast<void*>(data), {static_cast<size_t>(count)}, owner, {}, nb::dtype<int32_t>(),
        nb::device::cuda::value, currentCudaDevice()};
}

static DeviceArray2D makeDeviceArray2D(CUdeviceptr data, int32_t rows, int32_t cols, nb::handle owner)
{
    return DeviceArray2D{reinterpret_cast<void*>(data), {static_cast<size_t>(rows), static_cast<size_t>(cols)}, owner,
        {}, nb::dtype<int32_t>(), nb::device::cuda::value, currentCudaDevice()};
}

static DeviceArray3D makeDeviceArray3D(CUdeviceptr data, int32_t d0, int32_t d1, int32_t d2, nb::handle owner)
{
    return DeviceArray3D{reinterpret_cast<void*>(data),
        {static_cast<size_t>(d0), static_cast<size_t>(d1), static_cast<size_t>(d2)}, owner, {}, nb::dtype<int32_t>(),
        nb::device::cuda::value, currentCudaDevice()};
}

//! The host counterpart, for staging a consumer reads rather than copies.
//! Read-only: the staging block behind it is the members' to write, through their page
//! locks, and a publish may be reading it.
using HostArray2D = nb::ndarray<int32_t const, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

static HostArray2D makeHostArray2D(int32_t const* data, int32_t rows, int32_t cols, nb::handle owner)
{
    return HostArray2D{data, {static_cast<size_t>(rows), static_cast<size_t>(cols)}, owner, {}, nb::dtype<int32_t>(),
        nb::device::cpu::value, 0};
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
    return nb::make_tuple(optionalIntToObject(self.loraId), self.salt);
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
            auto const& context = tok.mmItemContext();
            if (context.uuid.has_value() || context.promptEmbed)
            {
                result.append(nb::cast(context));
            }
            else
            {
                result.append(nb::bytes(reinterpret_cast<char const*>(context.digest.data()), context.digest.size()));
            }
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

static nb::object prefixKeyBytes(std::optional<kv::BlockKey> const& key)
{
    return key ? digestBytes(*key) : nb::none();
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
        if (tuple.size() != 2 && tuple.size() != 3 && tuple.size() != 4)
        {
            throw std::invalid_argument("mm_key must have two, three, or four entries");
        }
        std::optional<std::string> uuid;
        if (tuple.size() >= 3 && !tuple[2].is_none())
        {
            uuid = nb::cast<std::string>(tuple[2]);
        }
        if (!nb::isinstance<nb::bytes>(tuple[0]))
        {
            throw std::invalid_argument("mm_key hash must be bytes");
        }
        auto hash = nb::cast<nb::bytes>(tuple[0]);
        kv::MmKeyUuidMode uuidMode = kv::MmKeyUuidMode::kNone;
        if (tuple.size() >= 3)
        {
            uuidMode = tuple.size() == 4 && nb::cast<bool>(tuple[3]) ? kv::MmKeyUuidMode::kAdditive
                                                                     : kv::MmKeyUuidMode::kReplacesHash;
        }
        result.push_back(kv::MmKey{std::string(hash.c_str(), static_cast<size_t>(nb::len(hash))),
            nb::cast<int>(tuple[1]), std::move(uuid), uuidMode});
    }
    return result;
}

static nb::list castMmKeys(std::vector<kv::MmKey> const& mmKeys)
{
    nb::list result;
    for (auto const& mmKey : mmKeys)
    {
        auto hash = nb::bytes(mmKey.hash.data(), mmKey.hash.size());
        switch (mmKey.uuidMode)
        {
        case kv::MmKeyUuidMode::kAdditive:
            result.append(nb::make_tuple(std::move(hash), mmKey.startOffset, mmKey.uuid, true));
            break;
        case kv::MmKeyUuidMode::kReplacesHash:
            result.append(nb::make_tuple(std::move(hash), mmKey.startOffset, mmKey.uuid));
            break;
        case kv::MmKeyUuidMode::kNone: result.append(nb::make_tuple(std::move(hash), mmKey.startOffset)); break;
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

static size_t castPositiveRegistrationUint(nb::handle obj, char const* fieldName)
{
    if (PyBool_Check(obj.ptr()))
    {
        throw std::invalid_argument(
            std::string("wait_for_sparse_registration: ") + fieldName + " must be a positive integer, not bool");
    }
    nb::object idx = nb::steal(PyNumber_Index(obj.ptr()));
    if (!idx)
    {
        PyErr_Clear();
        throw std::invalid_argument(
            std::string("wait_for_sparse_registration: ") + fieldName + " must be a positive integer");
    }
    int overflow = 0;
    long long const signedVal = PyLong_AsLongLongAndOverflow(idx.ptr(), &overflow);
    if (overflow == -1 || (overflow == 0 && !PyErr_Occurred() && signedVal <= 0))
    {
        throw std::invalid_argument(std::string("wait_for_sparse_registration: ") + fieldName + " must be positive");
    }
    if (PyErr_Occurred())
    {
        PyErr_Clear();
    }
    unsigned long long const value = PyLong_AsUnsignedLongLong(idx.ptr());
    if (PyErr_Occurred())
    {
        PyErr_Clear();
        throw std::invalid_argument(
            std::string("wait_for_sparse_registration: ") + fieldName + " exceeds uint64_t range");
    }
    if (value == 0 || value > std::numeric_limits<size_t>::max())
    {
        throw std::invalid_argument(std::string("wait_for_sparse_registration: ") + fieldName + " out of range");
    }
    return static_cast<size_t>(value);
}

static std::vector<std::pair<kv::MemAddress, size_t>> castSparseRegistrationRanges(nb::handle rangesObj)
{
    if (PyBytes_Check(rangesObj.ptr()) || PyByteArray_Check(rangesObj.ptr()) || PyMemoryView_Check(rangesObj.ptr())
        || PyUnicode_Check(rangesObj.ptr()))
    {
        throw std::invalid_argument("wait_for_sparse_registration: ranges must be an iterable of (base, size) pairs");
    }
    nb::object iter = nb::steal(PyObject_GetIter(rangesObj.ptr()));
    if (!iter)
    {
        if (PyErr_ExceptionMatches(PyExc_TypeError))
        {
            PyErr_Clear();
            throw std::invalid_argument(
                "wait_for_sparse_registration: ranges must be an iterable of (base, size) pairs");
        }
        throw nb::python_error();
    }
    std::vector<std::pair<kv::MemAddress, size_t>> ranges;
    while (nb::object item = nb::steal(PyIter_Next(iter.ptr())))
    {
        PyObject* const itemPtr = item.ptr();
        if (PyBytes_Check(itemPtr) || PyByteArray_Check(itemPtr) || PyMemoryView_Check(itemPtr)
            || PyUnicode_Check(itemPtr) || !(PyTuple_Check(itemPtr) || PyList_Check(itemPtr)))
        {
            throw std::invalid_argument("wait_for_sparse_registration: each range must be a (base, size) pair");
        }
        Py_ssize_t const itemLen = PyTuple_Check(itemPtr) ? PyTuple_GET_SIZE(itemPtr) : PyList_GET_SIZE(itemPtr);
        if (itemLen != 2)
        {
            throw std::invalid_argument("wait_for_sparse_registration: each range must contain exactly 2 elements");
        }
        nb::object const baseObj = nb::borrow<nb::object>(
            PyTuple_Check(itemPtr) ? PyTuple_GET_ITEM(itemPtr, 0) : PyList_GET_ITEM(itemPtr, 0));
        nb::object const sizeObj = nb::borrow<nb::object>(
            PyTuple_Check(itemPtr) ? PyTuple_GET_ITEM(itemPtr, 1) : PyList_GET_ITEM(itemPtr, 1));
        auto const base = static_cast<kv::MemAddress>(castPositiveRegistrationUint(baseObj, "base_address"));
        size_t const size = castPositiveRegistrationUint(sizeObj, "size_bytes");
        if (size > std::numeric_limits<kv::MemAddress>::max() - base)
        {
            throw std::invalid_argument("wait_for_sparse_registration: base_address + size_bytes overflows address");
        }
        ranges.emplace_back(base, size);
    }
    if (PyErr_Occurred())
    {
        throw nb::python_error();
    }
    return ranges;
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
        return {castOptionalIntAttr(reuseScope, "lora_id"),
            nb::cast<std::optional<std::string>>(nb::getattr(reuseScope, "salt"))};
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

void KvCacheManagerV2Bindings::initBindings(nb::module_& m)
{
    // Export the C++ debug mode as an immutable Python bool snapshot.
    m.attr("NDEBUG") = nb::bool_(!kv::gDebug);
    m.attr("DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY")
        = nb::int_(tensorrt_llm::batch_manager::kDefaultColdTierOffloadMinPriority);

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
    static nb::object sRemoteMemError = nb::exception<kv::RemoteMemError>(m, "RemoteMemError");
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
        .value("REMOTE", kv::CacheTier::REMOTE)
        .export_values();

    nb::enum_<kv::RemoteTransport>(m, "RemoteTransport")
        .value("NIXL", kv::RemoteTransport::kNixl)
        .value("FABRIC", kv::RemoteTransport::kFabric);

    // ---- KvCache::Status enum (also accessible as _KVCache.Status) ---------
    auto kvCacheStatus = nb::enum_<kv::KvCache::Status>(m, "KvCacheStatus")
                             .value("ACTIVE", kv::KvCache::Status::ACTIVE)
                             .value("SUSPENDED", kv::KvCache::Status::SUSPENDED)
                             .value("CLOSED", kv::KvCache::Status::CLOSED)
                             .value("UNMATERIALIZED", kv::KvCache::Status::UNMATERIALIZED);

    nb::class_<kv::MmItemContext>(m, "MmItemContext")
        .def(
            "__init__",
            [](kv::MmItemContext* self, nb::bytes digestBytes, std::optional<std::string> uuid, bool promptEmbed)
            {
                if (nb::len(digestBytes) != kv::kDIGEST_LEN)
                {
                    throw std::invalid_argument("digest must have length kDIGEST_LEN");
                }
                kv::Digest digest;
                std::memcpy(digest.data(), digestBytes.c_str(), kv::kDIGEST_LEN);
                new (self) kv::MmItemContext{digest, std::move(uuid), promptEmbed};
            },
            nb::arg("digest"), nb::arg("uuid") = std::nullopt, nb::arg("prompt_embed") = false)
        .def_prop_ro("digest",
            [](kv::MmItemContext const& self)
            { return nb::bytes(reinterpret_cast<char const*>(self.digest.data()), self.digest.size()); })
        .def_ro("uuid", &kv::MmItemContext::uuid)
        .def_ro("prompt_embed", &kv::MmItemContext::promptEmbed)
        .def(
            "__eq__",
            [](kv::MmItemContext const& self, nb::handle other)
            {
                if (nb::isinstance<kv::MmItemContext>(other))
                {
                    return self == nb::cast<kv::MmItemContext>(other);
                }
                if (nb::isinstance<nb::bytes>(other) && nb::len(other) == kv::kDIGEST_LEN)
                {
                    auto const bytes = nb::cast<nb::bytes>(other);
                    return std::memcmp(self.digest.data(), bytes.c_str(), kv::kDIGEST_LEN) == 0;
                }
                return false;
            },
            nb::arg("other"))
        .def("__hash__",
            [](kv::MmItemContext const& self)
            {
                auto digest = nb::bytes(reinterpret_cast<char const*>(self.digest.data()), self.digest.size());
                return PyObject_Hash(digest.ptr());
            })
        .def("__reduce__",
            [](kv::MmItemContext const& self)
            {
                auto digest = nb::bytes(reinterpret_cast<char const*>(self.digest.data()), self.digest.size());
                return nb::make_tuple(
                    nb::type<kv::MmItemContext>(), nb::make_tuple(std::move(digest), self.uuid, self.promptEmbed));
            });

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

    nb::class_<kv::StreamingAllBlocksClearedData>(m, "StreamingAllBlocksClearedData");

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
        .def_static("_hash_cache_salt", &kv::EventManager::hashV1CacheSalt, nb::arg("salt"))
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
        .def_prop_ro("restored_blocks", [](kv::StorageStatistics const& self) { return self.movement.restoredBlocks; })
        .def_prop_ro("evicted_blocks", [](kv::StorageStatistics const& self) { return self.movement.evictedBlocks; })
        .def_prop_ro("capacity_dropped_blocks",
            [](kv::StorageStatistics const& self) { return self.movement.capacityDroppedBlocks; })
        .def_prop_ro("priority_dropped_blocks",
            [](kv::StorageStatistics const& self) { return self.movement.priorityDroppedBlocks; })
        .def_ro("retained_copies", &kv::StorageStatistics::retainedCopies)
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

    nb::enum_<kv::ReusePolicy>(m, "ReusePolicy")
        .value("REQUIRED", kv::ReusePolicy::REQUIRED)
        .value("PRIVATE", kv::ReusePolicy::PRIVATE)
        .value("OPTIONAL", kv::ReusePolicy::OPTIONAL)
        .value("SINK_REQUIRED_ONLY", kv::ReusePolicy::SINK_REQUIRED_ONLY);

    nb::class_<kv::AttnLifeCycle>(m, "AttnLifeCycle")
        .def(nb::init<std::optional<int>, int, kv::ReusePolicy>(), nb::arg("window_size").none(),
            nb::arg("num_sink_blocks"), nb::arg("reuse_policy") = kv::ReusePolicy::REQUIRED)
        // Sink tokens round up to whole blocks. Bound rather than repeated in Python so the
        // connector's view of a life cycle is built by the same code as the allocator's.
        .def_static("make", &kv::AttnLifeCycle::make, nb::arg("window_size").none(), nb::arg("num_sink_tokens").none(),
            nb::arg("tokens_per_block"), nb::arg("reuse_policy") = kv::ReusePolicy::REQUIRED)
        .def_prop_ro("window_size", [](kv::AttnLifeCycle const& self) { return self.windowSize; })
        .def_ro("num_sink_blocks", &kv::AttnLifeCycle::numSinkBlocks)
        .def_ro("reuse_policy", &kv::AttnLifeCycle::reusePolicy)
        .def("get_stale_range", &kv::AttnLifeCycle::getStaleRange, nb::arg("history_length"),
            nb::arg("tokens_per_block"))
        .def("__eq__", &kv::AttnLifeCycle::operator==);

    nb::class_<kv::SsmLifeCycle>(m, "SsmLifeCycle")
        .def(nb::init<kv::ReusePolicy>(), nb::arg("reuse_policy") = kv::ReusePolicy::REQUIRED)
        .def_ro("reuse_policy", &kv::SsmLifeCycle::reusePolicy)
        .def_prop_ro(
            "region_index", [](kv::SsmLifeCycle const& self) { return self.regionIndex; },
            "Index into KVCacheManagerConfig.regions of the region this life cycle belongs to; None for SSM layer "
            "buffers.")
        .def(
            "get_stale_range", &kv::SsmLifeCycle::getStaleRange, nb::arg("history_length"), nb::arg("tokens_per_block"))
        .def("__eq__", &kv::SsmLifeCycle::operator==);

    // ---- ReuseScope --------------------------------------------------------
    nb::class_<kv::ReuseScope>(m, "ReuseScope")
        .def(
            "__init__",
            [](kv::ReuseScope* self, std::optional<kv::LoraTaskIdType> loraId, std::optional<std::string> salt) {
                new (self) kv::ReuseScope{loraId, std::move(salt)};
            },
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
                    return nb::cast(self.salt);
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
                repr += pythonRepr(self.salt);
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
        .def_ro("slot_bytes", &kv::PoolDesc::slotBytes)
        .def_ro("storage_medium", &kv::PoolDesc::storageMedium,
            "What this pool's pages actually are. The same as the group's tier except for a sparse "
            "pool of the GPU tier, which is host-backed while the group still reports GPU_MEM. Ask "
            "per pool, not per group, when the medium of an address matters -- registering it for "
            "transfer, or picking a copy implementation.")
        .def_prop_ro("mapped_ranges",
            [](kv::PoolDesc const& self)
            {
                std::vector<std::pair<size_t, size_t>> ranges;
                ranges.reserve(self.mappedRanges.size());
                for (auto const& range : self.mappedRanges)
                {
                    ranges.emplace_back(range.beg, range.end);
                }
                return ranges;
            });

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
        .def(
            "__init__",
            [](kv::GpuCacheTierConfig* self, size_t quota, bool enableLocalityDomains) {
                new (self) kv::GpuCacheTierConfig{quota, enableLocalityDomains};
            },
            nb::arg("quota"), nb::arg("enable_locality_domains") = false)
        .def_rw("quota", &kv::GpuCacheTierConfig::quota)
        .def_rw("enable_locality_domains", &kv::GpuCacheTierConfig::enableLocalityDomains)
        .def_prop_ro("tier", &kv::GpuCacheTierConfig::tier)
        .def("validate", &kv::GpuCacheTierConfig::validate) DEF_COPY(kv::GpuCacheTierConfig);

    nb::class_<kv::HostCacheTierConfig>(m, "HostCacheTierConfig")
        .def(nb::init<size_t, std::optional<size_t>, bool>(), nb::arg("quota"), nb::arg("max_quota") = nb::none(),
            nb::arg("allow_remote_numa_fallback") = true)
        .def_rw("quota", &kv::HostCacheTierConfig::quota)
        .def_rw("max_quota", &kv::HostCacheTierConfig::maxQuota)
        .def_rw("allow_remote_numa_fallback", &kv::HostCacheTierConfig::allowRemoteNumaFallback)
        .def_prop_ro("tier", &kv::HostCacheTierConfig::tier)
        .def("validate", &kv::HostCacheTierConfig::validate) DEF_COPY(kv::HostCacheTierConfig);

    m.def("live_slab_bytes", &kv::liveSlabBytes, "Host bytes held by live page slabs in this process.");

    nb::class_<kv::HostMemBackingConfig>(m, "HostMemBackingConfig")
        .def(nb::init<std::optional<int>, bool>(), nb::arg("numa_node") = nb::none(),
            nb::arg("allow_remote_numa_fallback") = true)
        .def_rw("numa_node", &kv::HostMemBackingConfig::numaNode)
        .def_rw("allow_remote_numa_fallback", &kv::HostMemBackingConfig::allowRemoteNumaFallback)
        .def("validate", &kv::HostMemBackingConfig::validate) DEF_COPY(kv::HostMemBackingConfig);

    nb::class_<kv::DiskCacheTierConfig>(m, "DiskCacheTierConfig")
        .def(nb::init<size_t, std::string, int, bool, bool, float>(), nb::arg("quota"), nb::arg("path"),
            nb::arg("num_io_threads") = 0, nb::arg("keep_copy_after_restore") = false, nb::arg("write_through") = false,
            nb::arg("protected_copy_fraction") = 1.0F)
        .def_rw("quota", &kv::DiskCacheTierConfig::quota)
        .def_rw("path", &kv::DiskCacheTierConfig::path)
        .def_rw("num_io_threads", &kv::DiskCacheTierConfig::numIoThreads)
        .def_rw("keep_copy_after_restore", &kv::DiskCacheTierConfig::keepCopyAfterRestore)
        .def_rw("write_through", &kv::DiskCacheTierConfig::writeThrough)
        .def_rw("protected_copy_fraction", &kv::DiskCacheTierConfig::protectedCopyFraction)
        .def_prop_ro("tier", &kv::DiskCacheTierConfig::tier)
        .def("validate", &kv::DiskCacheTierConfig::validate) DEF_COPY(kv::DiskCacheTierConfig);

    nb::class_<kv::RemoteTransferConfig>(m, "RemoteTransferConfig")
        .def(nb::init<kv::RemoteTransport, int64_t, std::map<std::string, std::string>>(),
            nb::arg("transport") = kv::RemoteTransport::kNixl,
            nb::arg("timeout_ms") = kv::RemoteTransferConfig{}.timeoutMs,
            nb::arg("backend_params") = std::map<std::string, std::string>{})
        .def_rw("transport", &kv::RemoteTransferConfig::transport)
        .def_rw("timeout_ms", &kv::RemoteTransferConfig::timeoutMs)
        .def_rw("backend_params", &kv::RemoteTransferConfig::backendParams) DEF_COPY(kv::RemoteTransferConfig);

    nb::class_<kv::RemoteCacheTierConfig>(m, "RemoteCacheTierConfig")
        .def(nb::init<size_t, std::string, int64_t, uint32_t, std::vector<double>, kv::RemoteTransferConfig, int, bool,
                 bool, float, size_t>(),
            nb::arg("quota"), nb::arg("path"), nb::arg("wait_timeout_ms") = kv::RemoteCacheTierConfig{}.waitTimeoutMs,
            nb::arg("expected_donors") = 0, nb::arg("pool_ratio") = std::vector<double>{},
            nb::arg("transfer") = kv::RemoteTransferConfig{}, nb::arg("num_io_threads") = 0,
            nb::arg("keep_copy_after_restore") = false, nb::arg("write_through") = false,
            nb::arg("protected_copy_fraction") = 1.0F, nb::arg("staging_buffer_bytes") = size_t{0})
        .def_rw("quota", &kv::RemoteCacheTierConfig::quota)
        .def_rw("path", &kv::RemoteCacheTierConfig::path)
        .def_rw("wait_timeout_ms", &kv::RemoteCacheTierConfig::waitTimeoutMs)
        .def_rw("expected_donors", &kv::RemoteCacheTierConfig::expectedDonors)
        .def_rw("pool_ratio", &kv::RemoteCacheTierConfig::poolRatio)
        .def_rw("transfer", &kv::RemoteCacheTierConfig::transfer)
        .def_rw("num_io_threads", &kv::RemoteCacheTierConfig::numIoThreads)
        .def_rw("keep_copy_after_restore", &kv::RemoteCacheTierConfig::keepCopyAfterRestore)
        .def_rw("write_through", &kv::RemoteCacheTierConfig::writeThrough)
        .def_rw("protected_copy_fraction", &kv::RemoteCacheTierConfig::protectedCopyFraction)
        .def_rw("staging_buffer_bytes", &kv::RemoteCacheTierConfig::stagingBufferBytes)
        .def_prop_ro("tier", &kv::RemoteCacheTierConfig::tier)
        .def("validate", &kv::RemoteCacheTierConfig::validate) DEF_COPY(kv::RemoteCacheTierConfig);

    nb::class_<kv::SparseCacheConfig>(m, "SparseCacheConfig")
        .def(nb::init<int, int, int, std::optional<int>, bool, bool>(), nb::arg("num_selected_blocks"),
            nb::arg("max_cached_units"), nb::arg("unit_tokens"), nb::arg("selection_id").none() = nb::none(),
            nb::arg("include_partial_units") = false, nb::arg("wide_probe") = false)
        .def_rw("num_selected_blocks", &kv::SparseCacheConfig::numSelectedBlocks)
        .def_rw("max_cached_units", &kv::SparseCacheConfig::maxCachedUnits)
        .def_rw("unit_tokens", &kv::SparseCacheConfig::unitTokens)
        .def_rw("include_partial_units", &kv::SparseCacheConfig::includePartialUnits)
        .def_rw("wide_probe", &kv::SparseCacheConfig::wideProbe)
        .def_prop_ro("max_unit_ordinal", &kv::SparseCacheConfig::maxUnitOrdinal,
            "Largest zero-based unit ordinal supported by the sparse probe index.")
        .def_rw("selection_id", &kv::SparseCacheConfig::selectionId,
            "Layers whose selection is one selection share this id, and with it one resident "
            "set and one resolve. None means the layer selects for itself: it is read as the "
            "layer's own id, so a layer that names nothing never shares, and no explicit id "
            "may name a layer that named nothing.") DEF_COPY(kv::SparseCacheConfig);
    m.attr("SPARSE_MAX_CACHE_ENTRIES") = kv::SparseCacheConfig::kMaxCacheEntries;
    m.attr("SPARSE_FLUSH_RANGE_FIELDS") = kv::kFlushRangeFields;
    m.def(
        "sparse_max_in_flight_units",
        [](int tokens, int unitTokens)
        {
            TLLM_CHECK_WITH_INFO(tokens >= 0 && unitTokens > 0, "Invalid sparse in-flight token bound or unit size");
            return kv::SparseCacheConfig::maxInFlightUnits(tokens, unitTokens);
        },
        nb::arg("max_in_flight_tokens"), nb::arg("unit_tokens"));
    m.def("sparse_resolve_max_cache_entries", &kv::sparseResolveMaxCacheEntries, nb::arg("selection_width"),
        nb::arg("max_in_flight_units"), nb::arg("wide_probe"),
        "The most entries one selection's cache may hold for its resolve to fit the current device's "
        "shared memory with the given probe width, and at most the entries the probe can name; 0 when no "
        "cache fits beside the row. Asks the device, so a CUDA context must be current.");
    m.def("merge_verify_selections_smem_bytes", &kv::mergeVerifySelectionsSmemBytes, nb::arg("width"),
        "Return dynamic shared memory bytes per CTA for mergeVerifySelectionsKernel.");
    m.def("merge_verify_selections_smem_limit_bytes", &kv::mergeVerifySelectionsSmemLimitBytes,
        nb::call_guard<nb::gil_scoped_release>(),
        "Return the current CUDA context's dynamic shared memory limit for mergeVerifySelectionsKernel.");
    m.def(
        "merge_verify_selections_cuda",
        [](uintptr_t topkPtr, uintptr_t lengthsPtr, uintptr_t selectedPtr, uintptr_t unitsPtr, uintptr_t remapPtr,
            int32_t batch, int32_t qLen, int32_t topkWidth, int32_t unitTokens, int64_t strideB, int64_t strideQ,
            int64_t strideK, int64_t strideL, int64_t strideSB, int64_t strideSK, int64_t strideU, int64_t strideRB,
            int64_t strideRQ, int64_t strideRK, uintptr_t streamPtr)
        {
            kv::MergeVerifySelectionsArgs args;
            args.topk = reinterpret_cast<int32_t const*>(topkPtr);
            args.lengths = reinterpret_cast<int32_t const*>(lengthsPtr);
            args.selected = reinterpret_cast<int32_t*>(selectedPtr);
            args.units = reinterpret_cast<int32_t*>(unitsPtr);
            args.remap = reinterpret_cast<int32_t*>(remapPtr);
            args.batch = batch;
            args.qLen = qLen;
            args.topkWidth = topkWidth;
            args.unitTokens = unitTokens;
            args.strideB = strideB;
            args.strideQ = strideQ;
            args.strideK = strideK;
            args.strideL = strideL;
            args.strideSB = strideSB;
            args.strideSK = strideSK;
            args.strideU = strideU;
            args.strideRB = strideRB;
            args.strideRQ = strideRQ;
            args.strideRK = strideRK;
            nb::gil_scoped_release release;
            kv::launchMergeVerifySelections(args, reinterpret_cast<CUstream>(streamPtr));
        },
        nb::arg("topk_ptr"), nb::arg("lengths_ptr"), nb::arg("selected_ptr"), nb::arg("units_ptr"),
        nb::arg("remap_ptr"), nb::arg("batch"), nb::arg("q_len"), nb::arg("topk_width"), nb::arg("unit_tokens"),
        nb::arg("stride_b"), nb::arg("stride_q"), nb::arg("stride_k"), nb::arg("stride_l"), nb::arg("stride_sb"),
        nb::arg("stride_sk"), nb::arg("stride_u"), nb::arg("stride_rb"), nb::arg("stride_rq"), nb::arg("stride_rk"),
        nb::arg("stream") = 0, "Deduplicate speculative verify selections with shared-memory open addressing.");
    m.def("merge_and_select_verify_history_smem_limit_bytes", &kv::mergeAndSelectVerifyHistorySmemLimitBytes,
        nb::call_guard<nb::gil_scoped_release>(),
        "Return the current CUDA context's dynamic shared memory limit for mergeAndSelectVerifyHistoryKernel.");
    m.def(
        "merge_and_select_verify_history_cuda",
        [](uintptr_t topkPtr, uintptr_t lengthsPtr, uintptr_t batchRowsPtr, uintptr_t activeCountPtr,
            uintptr_t historyLengthsPtr, uintptr_t selectedHistoryPtr, uintptr_t unitsPtr, uintptr_t remapPtr,
            int32_t batch, int32_t numRows, int32_t qLen, int32_t topkWidth, int32_t selectedWidth, int32_t unitTokens,
            int64_t strideB, int64_t strideQ, int64_t strideK, int64_t strideL, int64_t strideBR, int64_t strideH,
            int64_t strideSB, int64_t strideSK, int64_t strideU, int64_t strideRB, int64_t strideRQ, int64_t strideRK,
            uintptr_t streamPtr)
        {
            kv::MergeAndSelectVerifyHistoryArgs args;
            args.topk = reinterpret_cast<int32_t const*>(topkPtr);
            args.lengths = reinterpret_cast<int32_t const*>(lengthsPtr);
            args.batchRows = reinterpret_cast<int32_t const*>(batchRowsPtr);
            args.activeCount = reinterpret_cast<int32_t const*>(activeCountPtr);
            args.historyLengths = reinterpret_cast<int32_t const*>(historyLengthsPtr);
            args.selectedHistory = reinterpret_cast<int32_t*>(selectedHistoryPtr);
            args.units = reinterpret_cast<int32_t*>(unitsPtr);
            args.remap = reinterpret_cast<int32_t*>(remapPtr);
            args.batch = batch;
            args.numRows = numRows;
            args.qLen = qLen;
            args.topkWidth = topkWidth;
            args.selectedWidth = selectedWidth;
            args.unitTokens = unitTokens;
            args.strideB = strideB;
            args.strideQ = strideQ;
            args.strideK = strideK;
            args.strideL = strideL;
            args.strideBR = strideBR;
            args.strideH = strideH;
            args.strideSB = strideSB;
            args.strideSK = strideSK;
            args.strideU = strideU;
            args.strideRB = strideRB;
            args.strideRQ = strideRQ;
            args.strideRK = strideRK;
            nb::gil_scoped_release release;
            kv::launchMergeAndSelectVerifyHistory(args, reinterpret_cast<CUstream>(streamPtr));
        },
        nb::arg("topk_ptr"), nb::arg("lengths_ptr"), nb::arg("batch_rows_ptr"), nb::arg("active_count_ptr"),
        nb::arg("history_lengths_ptr"), nb::arg("selected_history_ptr"), nb::arg("units_ptr"), nb::arg("remap_ptr"),
        nb::arg("batch"), nb::arg("num_rows"), nb::arg("q_len"), nb::arg("topk_width"), nb::arg("selected_width"),
        nb::arg("unit_tokens"), nb::arg("stride_b"), nb::arg("stride_q"), nb::arg("stride_k"), nb::arg("stride_l"),
        nb::arg("stride_br"), nb::arg("stride_h"), nb::arg("stride_sb"), nb::arg("stride_sk"), nb::arg("stride_u"),
        nb::arg("stride_rb"), nb::arg("stride_rq"), nb::arg("stride_rk"), nb::arg("stream") = 0,
        "Deduplicate verify selections and scatter history-masked unions into Batch rows.");

    nb::class_<kv::BufferConfig>(m, "BufferConfig")
        .def(nb::init<kv::DataRole, size_t, std::optional<int>, bool, int, int, std::optional<kv::ReusePolicy>, int>(),
            nb::arg("role"), nb::arg("size"), nb::arg("tokens_per_block_override") = std::nullopt,
            nb::arg("is_sparse") = false, nb::arg("coalescing_group") = 0, nb::arg("sparse_unit_chunks") = 1,
            nb::arg("reuse_policy") = std::nullopt, nb::arg("sparse_write_back_granularity") = 0)
        .def_rw("role", &kv::BufferConfig::role)
        .def_rw("size", &kv::BufferConfig::size)
        .def_rw("tokens_per_block_override", &kv::BufferConfig::tokensPerBlockOverride)
        .def_rw("is_sparse", &kv::BufferConfig::isSparse)
        .def_rw("coalescing_group", &kv::BufferConfig::coalescingGroup)
        .def_rw("sparse_unit_chunks", &kv::BufferConfig::sparseUnitChunks)
        .def_rw("sparse_write_back_granularity", &kv::BufferConfig::sparseWriteBackGranularity)
        .def_rw("reuse_policy", &kv::BufferConfig::reusePolicy) DEF_COPY(kv::BufferConfig);

    nb::class_<kv::AttentionLayerConfig>(m, "AttentionLayerConfig")
        .def(nb::init<kv::LayerId, std::vector<kv::BufferConfig>, std::optional<int>, std::optional<int>,
                 kv::ReusePolicy, std::optional<kv::SparseCacheConfig>>(),
            nb::arg("layer_id"), nb::arg("buffers"), nb::arg("sliding_window_size") = std::nullopt,
            nb::arg("num_sink_tokens") = std::nullopt, nb::arg("reuse_policy") = kv::ReusePolicy::REQUIRED,
            nb::arg("sparse_cache") = std::nullopt)
        .def_rw("sparse_cache", &kv::AttentionLayerConfig::sparseCache)
        .def_rw("layer_id", &kv::AttentionLayerConfig::layerId)
        .def_rw("buffers", &kv::AttentionLayerConfig::buffers)
        .def_rw("sliding_window_size", &kv::AttentionLayerConfig::slidingWindowSize)
        .def_rw("num_sink_tokens", &kv::AttentionLayerConfig::numSinkTokens)
        .def_rw("reuse_policy", &kv::AttentionLayerConfig::reusePolicy)
        .def_prop_ro("window_size", &kv::AttentionLayerConfig::windowSize) DEF_COPY(kv::AttentionLayerConfig);

    nb::enum_<kv::LayerType>(m, "LayerType")
        .value("ATTENTION", kv::LayerType::ATTENTION)
        .value("SSM", kv::LayerType::SSM);

    nb::class_<kv::SsmLayerConfig>(m, "SsmLayerConfig")
        .def(nb::init<kv::LayerId, std::vector<kv::BufferConfig>, kv::ReusePolicy>(), nb::arg("layer_id"),
            nb::arg("buffers"), nb::arg("reuse_policy") = kv::ReusePolicy::REQUIRED)
        .def_rw("reuse_policy", &kv::SsmLayerConfig::reusePolicy)
        .def_rw("layer_id", &kv::SsmLayerConfig::layerId)
        .def_rw("buffers", &kv::SsmLayerConfig::buffers) DEF_COPY(kv::SsmLayerConfig);

    nb::enum_<kv::RegionAllocationUnit>(m, "RegionAllocationUnit")
        .value("REQUEST", kv::RegionAllocationUnit::kRequest)
        .value("TOKEN_BLOCK", kv::RegionAllocationUnit::kTokenBlock);

    nb::class_<kv::RegionBuffer>(m, "RegionBuffer")
        .def(nb::init<kv::LayerId, kv::BufferConfig>(), nb::arg("layer_id"), nb::arg("buffer"))
        .def_rw("layer_id", &kv::RegionBuffer::layerId)
        .def_rw("buffer", &kv::RegionBuffer::buffer) DEF_COPY(kv::RegionBuffer);

    nb::class_<kv::RegionConfig>(m, "RegionConfig",
        "Buffers that share a life cycle of the region's own, never merged with another life cycle. Only "
        "REQUEST regions with the PRIVATE reuse policy are supported, on layers that have an SsmLayerConfig.")
        .def(
            "__init__",
            [](kv::RegionConfig* cfg, std::string name, std::vector<kv::RegionBuffer> buffers,
                kv::RegionAllocationUnit allocationUnit, kv::ReusePolicy reusePolicy,
                std::optional<std::int64_t> fixedSlotCount)
            {
                new (cfg) kv::RegionConfig();
                cfg->name = std::move(name);
                cfg->buffers = std::move(buffers);
                cfg->allocationUnit = allocationUnit;
                cfg->reusePolicy = reusePolicy;
                cfg->fixedSlotCount = fixedSlotCount;
            },
            nb::arg("name"), nb::arg("buffers"), nb::arg("allocation_unit") = kv::RegionAllocationUnit::kRequest,
            nb::arg("reuse_policy") = kv::ReusePolicy::PRIVATE, nb::arg("fixed_slot_count").none() = std::nullopt)
        .def_rw("name", &kv::RegionConfig::name)
        .def_rw("buffers", &kv::RegionConfig::buffers)
        .def_rw("allocation_unit", &kv::RegionConfig::allocationUnit)
        .def_rw("reuse_policy", &kv::RegionConfig::reusePolicy)
        .def_rw("fixed_slot_count", &kv::RegionConfig::fixedSlotCount, nb::for_setter(nb::arg("value").none()),
            "GPU slot count of the region's pool group. When set, the region gets a pool group of its own with "
            "exactly this many hot-tier slots, which ratio-based sizing (construction, resize(), adjust() and the "
            "tuner) leaves alone; a GPU quota too small to hold it is raised. None sizes the region by ratio.")
        .def("validate", &kv::RegionConfig::validate) DEF_COPY(kv::RegionConfig);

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

    nb::class_<kv::PoolRebalanceConfig>(m, "PoolRebalanceConfig")
        .def(
            "__init__",
            [](kv::PoolRebalanceConfig* cfg, int minSampledKvCaches, double cooldownSecs, int targetRatioUpdateInterval,
                float ratioTolerance, double movingAverageDecay)
            {
                new (cfg) kv::PoolRebalanceConfig();
                cfg->minSampledKvCaches = minSampledKvCaches;
                cfg->cooldownSecs = cooldownSecs;
                cfg->targetRatioUpdateInterval = targetRatioUpdateInterval;
                cfg->ratioTolerance = ratioTolerance;
                cfg->movingAverageDecay = movingAverageDecay;
                cfg->validate();
            },
            nb::arg("min_sampled_kv_caches") = 2000, nb::arg("cooldown_secs") = 120.0,
            nb::arg("target_ratio_update_interval") = 100, nb::arg("ratio_tolerance") = 0.25f,
            nb::arg("moving_average_decay") = 0.9999)
        .def_rw("min_sampled_kv_caches", &kv::PoolRebalanceConfig::minSampledKvCaches)
        .def_rw("cooldown_secs", &kv::PoolRebalanceConfig::cooldownSecs)
        .def_rw("target_ratio_update_interval", &kv::PoolRebalanceConfig::targetRatioUpdateInterval)
        .def_rw("ratio_tolerance", &kv::PoolRebalanceConfig::ratioTolerance)
        .def_rw("moving_average_decay", &kv::PoolRebalanceConfig::movingAverageDecay)
        .def("validate", &kv::PoolRebalanceConfig::validate) DEF_COPY(kv::PoolRebalanceConfig);

    nb::class_<kv::KVCacheManagerConfig>(m, "KVCacheManagerConfig")
        .def(
            "__init__",
            [](kv::KVCacheManagerConfig* cfg, int tokensPerBlock, std::vector<kv::CacheTierConfig> cacheTiers,
                nb::list layers, float maxUtilForResume, bool enablePartialReuse, int reuseMatchBackoff,
                std::vector<kv::BatchDesc> constraints, std::optional<kv::BatchDesc> typicalStep,
                std::optional<std::vector<float>> initialPoolRatio,
                std::optional<kv::SwaScratchReuseConfig> swaScratchReuse, bool commitMinSnapshot, bool enableStats,
                bool textOnly, bool enablePartialCommit, kv::PoolRebalanceConfig poolRebalance,
                kv::Priority coldTierOffloadMinPriority, std::optional<size_t> hostSparsePoolQuota,
                std::vector<kv::RegionConfig> regions, kv::HostMemBackingConfig hostMemBacking,
                std::optional<kv::BatchDesc> coldTypicalStep, int reuseMatchAlignment, bool batchHostRestores,
                int sparseMaxInFlightTokens, int sparseQueriesPerRequest)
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
                cfg->reuseMatchAlignment = reuseMatchAlignment;
                cfg->batchHostRestores = batchHostRestores;
                cfg->typicalStep = std::move(typicalStep);
                cfg->constraints = std::move(constraints);
                cfg->initialPoolRatio = std::move(initialPoolRatio);
                cfg->swaScratchReuse = std::move(swaScratchReuse);
                cfg->commitMinSnapshot = commitMinSnapshot;
                cfg->enableStats = enableStats;
                cfg->textOnly = textOnly;
                cfg->enablePartialCommit = enablePartialCommit;
                cfg->poolRebalance = std::move(poolRebalance);
                cfg->coldTierOffloadMinPriority = coldTierOffloadMinPriority;
                cfg->hostSparsePoolQuota = hostSparsePoolQuota;
                cfg->regions = std::move(regions);
                cfg->hostMemBacking = std::move(hostMemBacking);
                cfg->coldTypicalStep = std::move(coldTypicalStep);
                cfg->sparseMaxInFlightTokens = sparseMaxInFlightTokens;
                cfg->sparseQueriesPerRequest = sparseQueriesPerRequest;
                // Mirror Python's __post_init__: validate at construction. Config-integrity
                // failures raise AssertionError (translated below).
                cfg->validate();
            },
            nb::arg("tokens_per_block"), nb::arg("cache_tiers"), nb::arg("layers"),
            nb::arg("max_util_for_resume") = 0.97f, nb::arg("enable_partial_reuse") = true,
            nb::arg("reuse_match_backoff") = 0, nb::arg("constraints") = std::vector<kv::BatchDesc>{},
            nb::arg("typical_step") = std::nullopt, nb::arg("initial_pool_ratio").none() = std::nullopt,
            nb::arg("swa_scratch_reuse").none() = std::nullopt, nb::arg("commit_min_snapshot") = false,
            nb::arg("enable_stats") = true, nb::arg("text_only") = false, nb::arg("enable_partial_commit") = true,
            nb::arg("pool_rebalance") = kv::PoolRebalanceConfig{},
            nb::arg("cold_tier_offload_min_priority") = tensorrt_llm::batch_manager::kDefaultColdTierOffloadMinPriority,
            nb::arg("host_sparse_pool_quota").none() = std::nullopt,
            nb::arg("regions") = std::vector<kv::RegionConfig>{},
            nb::arg("host_mem_backing") = kv::HostMemBackingConfig{},
            nb::arg("cold_typical_step").none() = std::nullopt, nb::arg("reuse_match_alignment") = 1,
            nb::arg("_batch_host_restores") = false,
            nb::arg("sparse_max_in_flight_tokens") = kv::KVCacheManagerConfig{}.sparseMaxInFlightTokens,
            nb::arg("sparse_queries_per_request") = kv::KVCacheManagerConfig{}.sparseQueriesPerRequest)
        .def_rw("tokens_per_block", &kv::KVCacheManagerConfig::tokensPerBlock)
        .def_rw("cache_tiers", &kv::KVCacheManagerConfig::cacheTiers)
        .def_rw("layers", &kv::KVCacheManagerConfig::layers)
        .def_rw("regions", &kv::KVCacheManagerConfig::regions,
            "Regions, each with a life cycle of its own, numbered after every layer life cycle in declaration "
            "order. A (layer, role) pair belongs to one layer config or one region.")
        .def_rw("max_util_for_resume", &kv::KVCacheManagerConfig::maxUtilForResume)
        .def_rw("enable_partial_reuse", &kv::KVCacheManagerConfig::enablePartialReuse)
        .def_rw("reuse_match_backoff", &kv::KVCacheManagerConfig::reuseMatchBackoff)
        .def_rw("reuse_match_alignment", &kv::KVCacheManagerConfig::reuseMatchAlignment)
        .def_rw("enable_partial_commit", &kv::KVCacheManagerConfig::enablePartialCommit)
        .def_rw("cold_tier_offload_min_priority", &kv::KVCacheManagerConfig::coldTierOffloadMinPriority)
        .def_rw("typical_step", &kv::KVCacheManagerConfig::typicalStep)
        .def_rw("cold_typical_step", &kv::KVCacheManagerConfig::coldTypicalStep,
            nb::for_setter(nb::arg("value").none()),
            "Typical step that sizes the cold (host / disk) tiers' pool groups. None keeps the hot tier's "
            "per-layer-group slot-count proportions at cold page sizes.")
        .def_rw("constraints", &kv::KVCacheManagerConfig::constraints)
        .def_rw("sparse_max_in_flight_tokens", &kv::KVCacheManagerConfig::sparseMaxInFlightTokens,
            "Tokens a request with a sparse fetch path may hold between history_length and capacity.\n\n"
            "Those tokens are in flight: a unit they complete has no host copy until history passes "
            "it, so its GPU cache cell is pinned until then, and every layer's sparse cache must hold "
            "the units this many tokens span beside a full selection.\n\n"
            "One is a step that writes a single token per request and keeps it. A step that writes "
            "several tokens and keeps a prefix of them needs the widest gap a request reaches between "
            "one history advance and the next.")
        .def_rw("sparse_queries_per_request", &kv::KVCacheManagerConfig::sparseQueriesPerRequest,
            "Query tokens a request with a sparse fetch path may feed one step.\n\n"
            "A fetch takes one selection row per request, this many selections of num_selected_blocks "
            "back to back, and resolves the row as one list, so every unit the request's queries name "
            "is resident together.\n\n"
            "A cache must hold one query's selection beside the in-flight units, not the whole row: "
            "the queries of a request select overlapping history, and a unit they share takes one "
            "cell. A row whose distinct units outnumber the cells the cache can give them cannot be "
            "resolved, and the step that fetches it is fatal to the process. A cache of this many "
            "selections beside the in-flight units holds every row.")
        .def_rw("host_sparse_pool_quota", &kv::KVCacheManagerConfig::hostSparsePoolQuota,
            "Host bytes the GPU tier's host-backed pools may take. None has the storage manager set it "
            "at construction to 80% of the host memory the host tiers' quotas leave, and keep that value.\n\n"
            "A sparse buffer's pages are host memory, so the device quota does not pay for them and "
            "nothing else bounds them: a slot spans every pool of its group, so their row count "
            "follows from the device-backed pools the quota does size. This is the bound they "
            "otherwise lack. It only lowers a slot count, and pool groups holding such pools share "
            "it by the same ratio that divides the device quota.\n\n"
            "Kept exactly, as is the feasibility floor `constraints` implies; the ratio is what gives "
            "way between them. The two can only conflict if the floors alone exceed this budget, "
            "which construction rejects.")
        .def_rw("initial_pool_ratio", &kv::KVCacheManagerConfig::initialPoolRatio,
            "One positive, normalized cache-tier quota weight per layer group.")
        .def_rw("swa_scratch_reuse", &kv::KVCacheManagerConfig::swaScratchReuse)
        .def_rw("commit_min_snapshot", &kv::KVCacheManagerConfig::commitMinSnapshot)
        .def_rw("host_mem_backing", &kv::KVCacheManagerConfig::hostMemBacking)
        .def_rw("enable_stats", &kv::KVCacheManagerConfig::enableStats)
        .def_rw("text_only", &kv::KVCacheManagerConfig::textOnly)
        .def_rw("_batch_host_restores", &kv::KVCacheManagerConfig::batchHostRestores)
        .def_rw("pool_rebalance", &kv::KVCacheManagerConfig::poolRebalance)
        .def_prop_ro("enable_swa_scratch_reuse", &kv::KVCacheManagerConfig::enableSwaScratchReuse)
        .def("validate", &kv::KVCacheManagerConfig::validate) DEF_COPY(kv::KVCacheManagerConfig);

#undef DEF_COPY

    // ---- PlannedDropHandle -------------------------------------------------
    nb::class_<kv::PlannedDropHandle>(m, "PlannedDropHandle")
        .def("drop", &kv::PlannedDropHandle::drop, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<kv::ReuseGroupStatus>(m, "ReuseGroupStatus")
        .def_prop_ro("group_id", [](kv::ReuseGroupStatus const& s) { return s.groupId.value(); })
        .def_ro("policy", &kv::ReuseGroupStatus::policy)
        .def_ro("endpoint", &kv::ReuseGroupStatus::endpoint)
        .def_ro("complete", &kv::ReuseGroupStatus::complete)
        .def_ro("coverage", &kv::ReuseGroupStatus::coverage)
        .def_prop_ro("endpoint_ranges",
            [](kv::ReuseGroupStatus const& s)
            {
                std::vector<std::pair<int, int>> ranges;
                ranges.reserve(s.endpointRanges.size());
                for (auto const& range : s.endpointRanges)
                    ranges.emplace_back(range.beg, range.end);
                return ranges;
            });

    // ---- KvCache -----------------------------------------------------------
    nb::class_<kv::KvCache>(m, "_KVCache")
        .def(
            "resume",
            [](kv::KvCache& self, nb::object stream, std::optional<std::vector<int>> groups,
                std::optional<std::map<int, int>> endpoints)
            {
                std::optional<CUstream> optStream;
                if (!stream.is_none())
                    optStream = reinterpret_cast<CUstream>(nb::cast<intptr_t>(stream));
                std::optional<std::vector<kv::LifeCycleId>> selected;
                if (groups)
                {
                    selected.emplace();
                    for (int group : *groups)
                    {
                        selected->push_back(kv::LifeCycleId{group});
                    }
                }
                std::optional<std::map<kv::LifeCycleId, int>> selectedEndpoints;
                if (endpoints)
                {
                    selectedEndpoints.emplace();
                    for (auto const& [group, endpoint] : *endpoints)
                        selectedEndpoints->emplace(kv::LifeCycleId{group}, endpoint);
                }
                nb::gil_scoped_release rel;
                return self.resume(optStream, std::move(selected), std::move(selectedEndpoints));
            },
            nb::arg("cuda_stream") = nb::none(), nb::arg("optional_reuse_groups") = nb::none(),
            nb::arg("optional_reuse_endpoints") = nb::none())
        .def(
            "get_page_priorities",
            [](kv::KvCache const& self, int layerGroupId, int beamIndex)
            { return self.getPagePriorities(kv::LayerGroupId{layerGroupId}, kv::BeamIndex{beamIndex}); },
            nb::arg("layer_group_id"), nb::arg("beam_index") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("suspend", &kv::KvCache::suspend, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "prefetch", [](kv::KvCache& self, int target) { return self.prefetch(kv::CacheLevel{target}); },
            nb::arg("target"), nb::call_guard<nb::gil_scoped_release>())
        .def("close", &kv::KvCache::close, nb::call_guard<nb::gil_scoped_release>())
        .def("commit_pending_stats", &kv::KvCache::commitPendingStats, nb::call_guard<nb::gil_scoped_release>())
        .def("discard_pending_stats", &kv::KvCache::discardPendingStats, nb::call_guard<nb::gil_scoped_release>())
        .def("record_connector_reuse", &kv::KvCache::recordConnectorReuse, nb::arg("token_begin"), nb::arg("token_end"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("drop_cached_token_attribution", &kv::KvCache::dropCachedTokenAttribution,
            nb::call_guard<nb::gil_scoped_release>())
        .def("drop_partial_block_cached_token_attribution", &kv::KvCache::dropPartialBlockCachedTokenAttribution,
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro(
            "max_input_length", [](kv::KvCache const& self) { return self.maxInputLength(); },
            nb::call_guard<nb::gil_scoped_release>(),
            "Bound on capacity - history_length, or None without a sparse fetch path.\n\n"
            "The manager's sparse_max_in_flight_tokens, and read-only: every sparse cache is "
            "checked at configuration to hold a full selection beside the units that many tokens "
            "span, so a gap within it always finds a cell for each unit in flight.")
        .def(
            "resize",
            [](kv::KvCache& self, std::optional<int> capacity, std::optional<int> historyLength,
                bool completeOptionalRecovery) -> bool
            {
                // Only a resize that needs no new block stays on the GIL fast path: a new block may evict
                // pages to a lower (or remote) tier, and a history change (or an optional recovery) may
                // allocate, which must not run with the GIL held. The block check reads the current
                // capacity, so it runs under the API lock that every resize takes.
                auto const doResize = [&] { return self.resize(capacity, historyLength, completeOptionalRecovery); };
                if (historyLength.has_value() || completeOptionalRecovery)
                {
                    nb::gil_scoped_release release;
                    return doResize();
                }
                return callWithGilFastPath(self.manager(), doResize,
                    [&]
                    {
                        std::int64_t const tpb = self.tokensPerBlock();
                        return !capacity.has_value()
                            || (*capacity + tpb - 1) / tpb <= (self.capacity() + tpb - 1) / tpb;
                    });
            },
            nb::arg("capacity") = std::nullopt, nb::arg("history_length") = std::nullopt, nb::kw_only(),
            nb::arg("complete_optional_recovery") = false)
        .def(
            "commit",
            [](kv::KvCache& self, nb::object acceptedInputTokens, nb::object beamSearchIndices, bool isEnd,
                bool ssmFromPending)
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
                        self.commit(view, isEnd, ssmFromPending);
                    });
            },
            nb::arg("accepted_input_tokens"), nb::arg("beam_search_indices").none() = nb::none(),
            nb::arg("is_end") = false, nb::arg("ssm_from_pending") = false)
        .def("stop_committing", &kv::KvCache::stopCommitting, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "acquire_ssm_snapshot_slot", &kv::KvCache::acquireSsmSnapshotSlot, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("pending_ssm_snapshot_slot", &kv::KvCache::pendingSsmSnapshotSlot)
        .def(
            "release_ssm_snapshot_slot", &kv::KvCache::releaseSsmSnapshotSlot, nb::call_guard<nb::gil_scoped_release>())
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
            "get_swa_scratch_range",
            [](kv::KvCache const& self, int layerGroupId)
            { return self.getSwaScratchRange(kv::LayerGroupId{layerGroupId}); },
            nb::arg("layer_group_id"), nb::call_guard<nb::gil_scoped_release>(),
            "Block ordinal range this life cycle serves from scratch slots; empty when none of it does.")
        .def(
            "get_scratch_slots",
            [](kv::KvCache const& self, int layerGroupId)
            {
                auto const slots = self.getScratchSlots(kv::LayerGroupId{layerGroupId});
                return std::vector<int>(slots.begin(), slots.end());
            },
            nb::arg("layer_group_id"), nb::call_guard<nb::gil_scoped_release>(),
            "Page indices of this life cycle's scratch slots, in slot order.")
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
        .def(
            "supports_index_mode",
            [](kv::KvCache const& self, kv::PageIndexMode mode, int layerGroupId)
            { return self.supportsIndexMode(mode, kv::LayerGroupId{layerGroupId}); },
            nb::arg("mode"), nb::arg("layer_group_id"), "Per life cycle, which is where the scratch slots live.")
        .def_prop_ro("status", [](kv::KvCache const& kvc) { return kvc.status(); })
        .def_prop_ro("is_active", &kv::KvCache::isActive)
        .def_prop_ro("num_blocks", [](kv::KvCache const& self) { return self.numBlocks().value(); })
        .def_prop_ro("page_storage_version", &kv::KvCache::pageStorageVersion)
        .def_prop_ro(
            "batch_row",
            [](kv::KvCache const& self) -> std::optional<int>
            {
                auto const row = self.batchRow();
                return row.has_value() ? std::optional<int>{row->value()} : std::nullopt;
            },
            "Row this cache occupies in its Batch; None when it belongs to none.\n\n"
            "Also the answer to who owns its page index buffers: a member's are the Batch's "
            "rows, so set_base_page_index_buf refuses and suspend() leaves them bound.")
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
        .def_prop_ro("reuse_status", &kv::KvCache::reuseStatus, nb::rv_policy::copy)
        .def("_get_num_reusable_tokens_before_hybrid_pruning", &kv::KvCache::numReusableTokensBeforeHybridPruning)
        .def("_get_num_reusable_tokens_before_pruning", &kv::KvCache::numReusableTokensBeforePruning)
        .def("_get_num_reusable_tokens_before_alignment", &kv::KvCache::numReusableTokensBeforeAlignment)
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
        .def("_get_committed_prefix_key",
            [](kv::KvCache const& self, int numTokens) -> nb::object
            {
                std::optional<kv::BlockKey> key;
                {
                    nb::gil_scoped_release release;
                    key = self.committedPrefixKey(numTokens);
                }
                return prefixKeyBytes(key);
            })
        .def("_get_committed_prefix_keys",
            [](kv::KvCache const& self, std::vector<int> const& tokenCounts)
            {
                std::vector<std::optional<kv::BlockKey>> keys;
                {
                    nb::gil_scoped_release release;
                    keys = self.committedPrefixKeys(tokenCounts);
                }
                nb::list result;
                for (auto const& key : keys)
                {
                    result.append(prefixKeyBytes(key));
                }
                return result;
            })
        .def_prop_ro("reuse_scope", &kv::KvCache::reuseScope)
        .def_prop_ro("locality_domain_id",
            [](kv::KvCache const& self)
            {
                auto const localityDomainId = self.localityDomainId();
                return localityDomainId ? std::optional<int>{localityDomainId->value()} : std::nullopt;
            })
        .def(
            "plan_committed_block_drop", [](kv::KvCache& self) { return self.planCommittedBlockDrop(); },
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
    mIntrospection.def(
        "async_disk_io_enabled", []() { return kv::asyncDiskIoEnabled(); },
        "Whether the process-wide disk I/O pool is running, so disk transfers are asynchronous.");
    mIntrospection.def(
        "inject_disk_write_failures_for_testing", [](uint64_t count) { kv::injectDiskWriteFailuresForTesting(count); },
        nb::arg("count"), "Make the next `count` disk write pieces fail without writing.");
    mIntrospection.def(
        "delay_background_disk_writes_for_testing",
        [](double seconds) { kv::delayBackgroundDiskWritesForTesting(seconds); }, nb::arg("seconds"),
        "The async disk I/O pool starts a background write piece only once it has been queued for `seconds`.");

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
        "reattach_test_block",
        [](kv::KvCacheManager& manager, EventManagerTestBlock& block, nb::object parentObject,
            nb::object reuseScopeObject)
        {
            if (!block.block->isOrphan())
            {
                throw std::invalid_argument("reattach_test_block requires an orphan block");
            }
            kv::NodeBase* parent = parentObject.is_none()
                ? static_cast<kv::NodeBase*>(&manager.radixTree().addOrGetExisting(castReuseScope(reuseScopeObject)))
                : nb::cast<EventManagerTestBlock&>(parentObject).block.get();
            if (kv::Block::makeKey(parent->key, block.block->tokens.data(), block.block->tokens.size())
                != block.block->key)
            {
                throw std::invalid_argument("reattach_test_block requires the original scope and prefix");
            }
            block.block = kv::attachOrGetExistingBlock(parent, block.block);
        },
        nb::arg("manager"), nb::arg("block"), nb::arg("parent").none() = nb::none(),
        nb::arg("reuse_scope").none() = nb::none());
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
    mIntrospection.def(
        "drop_optional_pages",
        [](kv::KvCache& cache, int end, std::optional<std::vector<int>> groups)
        {
            if (end <= 0 || end > cache.numCommittedTokens())
            {
                throw nb::value_error("Expected a committed checkpoint endpoint");
            }
            nb::gil_scoped_release rel;
            auto const apiLock = cache.manager().lockExclusive();
            auto const match = cache.manager().radixTree().match(
                cache.reuseScope(), kv::TokenSpan{cache.committedTokens().data(), end}, false, true);
            auto* block = match.numTokens == end ? match.blocks.back() : nullptr;
            if (block)
            {
                for (auto const& [lc, attention] : cache.manager().lifeCycles().attentionLifeCycles())
                {
                    if (!kv::allowsCheckpoint(*attention)
                        || (groups && std::find(groups->begin(), groups->end(), lc.value()) == groups->end()))
                    {
                        continue;
                    }
                    auto* page = block->unlinkPage(lc);
                    if (!page)
                    {
                        continue;
                    }
                    if (block->eventSink)
                    {
                        block->eventSink->addRemovedLifeCycle(block->key, lc);
                    }
                    if (page->status() == kv::PageStatus::DROPPABLE && page->scheduledForEviction())
                    {
                        page->manager->excludeFromEviction(*page);
                    }
                }
            }
        },
        nb::arg("kv_cache"), nb::arg("end"), nb::arg("groups") = nb::none());
    mIntrospection.def("all_tree_pages_droppable", &kv::KvCacheIntrospection::allTreePagesDroppable, nb::arg("manager"),
        nb::call_guard<nb::gil_scoped_release>());
    nb::class_<kv::HostMemPlacement>(mIntrospection, "HostMemPlacement")
        .def_ro("gpu_numa_node", &kv::HostMemPlacement::gpuNumaNode)
        .def_ro("strict_binding", &kv::HostMemPlacement::strictBinding)
        .def_ro("node_page_counts", &kv::HostMemPlacement::nodePageCounts);
    mIntrospection.def("probe_host_mem_placement", &kv::KvCacheIntrospection::probeHostMemPlacement, nb::arg("size"),
        nb::arg("allow_remote_numa_fallback"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("sparse_cache_resident_ordinals", &kv::KvCacheIntrospection::sparseCacheResidentOrdinals,
        nb::arg("kv_cache"), nb::arg("lc_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("sparse_cache_valid_chunks", &kv::KvCacheIntrospection::sparseCacheValidChunks,
        nb::arg("kv_cache"), nb::arg("lc_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("sparse_cache_base_cell", &kv::KvCacheIntrospection::sparseCacheBaseCell, nb::arg("kv_cache"),
        nb::arg("lc_id"), nb::arg("pool") = 0, nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("sparse_flush_counts", &kv::KvCacheIntrospection::sparseFlushCounts, nb::arg("kv_cache"),
        nb::arg("lc_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def("batch_page_table", &kv::KvCacheIntrospection::batchPageTable, nb::arg("batch"),
        nb::arg("layer_group_id"), nb::call_guard<nb::gil_scoped_release>());

    mIntrospection.def(
        "batch_index_table_slot",
        [](kv::Batch const& batch, int layerId, kv::DataRole const& role)
        {
            auto const [table, entry] = kv::KvCacheIntrospection::batchIndexTableSlot(batch, layerId, role);
            return nb::make_tuple(table, entry);
        },
        nb::arg("batch"), nb::arg("layer_id"), nb::arg("role"),
        "(table, entry) serving this buffer. A consumer names a table by the spec it asked "
        "for -- index_table_id -- and slices it at the buffer's position in that spec; this "
        "is the same answer reached from the buffer.");
    mIntrospection.def("batch_index_table_base", &kv::KvCacheIntrospection::batchIndexTableBase, nb::arg("batch"),
        nb::arg("layer_id"), nb::arg("role"),
        "What a converted index for this buffer is added to. Buffers sharing a pool share it, "
        "their own offsets being already in the entries.");
    mIntrospection.def("batch_index_table", &kv::KvCacheIntrospection::batchIndexTable, nb::arg("batch"),
        nb::arg("table_id"),
        "One converted index table, row-major [max_batch][entries][blocks_per_seq]. Reads the "
        "device copy, so it shows what the last publish() converted. Synchronises.");
    mIntrospection.def(
        "batch_gpu_coalesced_page_table",
        [](nb::object batchObj, int layerGroupId)
        {
            auto const& batch = nb::cast<kv::Batch const&>(batchObj);
            auto const view = kv::KvCacheIntrospection::batchGpuCoalescedPageTable(batch, layerGroupId);
            // The Batch owns the memory; batchObj keeps it alive for the array's lifetime.
            return makeDeviceArray2D(view.data, view.numRows, view.blocksPerRow, batchObj);
        },
        nb::arg("batch"), nb::arg("layer_group_id"),
        "int32[max_batch, max_blocks_per_seq] coalesced page indices for one layer group, as a "
        "DLPack array on the device.\n\n"
        "A view, not a copy, and so unlike its neighbours it neither synchronises nor returns a "
        "plain list. The device copy exists for the index conversion to read, and the kernels a "
        "consumer writes read the converted table instead: Batch.coalesced_page_table() is where "
        "the indices themselves are read.\n\n"
        "It shows the staged step rather than the published one, and it is live. Read it "
        "between wait_published() and the next publish(): before the first the upload filling "
        "it may not have landed, and once the second is enqueued the upload stream is free to "
        "overwrite it.");
    mIntrospection.def("batch_sparse_entries_per_row", &kv::KvCacheIntrospection::batchSparseEntriesPerRow,
        nb::arg("batch"), nb::arg("layer_group_id"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "batch_watermarks",
        [](kv::Batch const& batch)
        {
            auto r = kv::KvCacheIntrospection::batchWatermarks(batch);
            return std::make_tuple(std::move(r.first), std::move(r.second));
        },
        nb::arg("batch"));
    mIntrospection.def("batch_sparse_clock", &kv::KvCacheIntrospection::batchSparseClock, nb::arg("batch"),
        "The sparse eviction clock as (host counter, staged copy). Both are host reads, so this "
        "neither synchronises nor waits on a publish in flight.");
    mIntrospection.def(
        "sparse_resolve",
        [](std::vector<int32_t> const& residentOrdinal, std::vector<int32_t> const& entryAge, int numLayers,
            int entriesPerLayer, std::vector<int32_t> const& selected, int selectionWidth,
            std::vector<int32_t> const& historyUnits, std::vector<int32_t> const& capacityUnits, int maxInFlightUnits,
            std::vector<int32_t> const& inactiveRows, bool wideProbe)
        {
            auto r = kv::KvCacheIntrospection::sparseResolve(residentOrdinal, entryAge, numLayers, entriesPerLayer,
                selected, selectionWidth, historyUnits, capacityUnits, maxInFlightUnits, inactiveRows, /*unitChunks=*/1,
                /*residentValid=*/{}, /*unitMask=*/{}, /*wideProbe=*/wideProbe);
            // No gil_scoped_release call guard: the tuple below is built from the lambda body,
            // which the guard would have left running without the GIL.
            return std::make_tuple(std::move(r.residentOrdinal), std::move(r.entryAge), std::move(r.entryHit),
                std::move(r.outSlot), std::move(r.missRow), std::move(r.missOrdinal), std::move(r.missSlot),
                std::move(r.missTotal), std::move(r.missCount), std::move(r.inFlightSlot));
        },
        nb::arg("resident_ordinal"), nb::arg("entry_age"), nb::arg("num_layers"), nb::arg("entries_per_layer"),
        nb::arg("selected"), nb::arg("selection_width"), nb::arg("history_units"), nb::arg("capacity_units"),
        nb::arg("max_in_flight_units"), nb::arg("inactive_rows"), nb::arg("wide_probe") = false);
    mIntrospection.def(
        "sparse_resolve_chunks",
        [](std::vector<int32_t> const& residentOrdinal, std::vector<int32_t> const& entryAge, int numLayers,
            int entriesPerLayer, std::vector<int32_t> const& selected, int selectionWidth,
            std::vector<int32_t> const& historyUnits, std::vector<int32_t> const& capacityUnits, int maxInFlightUnits,
            std::vector<int32_t> const& inactiveRows, int unitChunks, std::vector<int32_t> const& residentValid,
            std::vector<int32_t> const& unitMask)
        {
            auto r = kv::KvCacheIntrospection::sparseResolve(residentOrdinal, entryAge, numLayers, entriesPerLayer,
                selected, selectionWidth, historyUnits, capacityUnits, maxInFlightUnits, inactiveRows, unitChunks,
                residentValid, unitMask);
            return std::make_tuple(std::move(r.residentOrdinal), std::move(r.validChunks), std::move(r.outSlot),
                std::move(r.missRow), std::move(r.missOrdinal), std::move(r.missSlot), std::move(r.missMask),
                std::move(r.missTotal), r.copiedSlices);
        },
        nb::arg("resident_ordinal"), nb::arg("entry_age"), nb::arg("num_layers"), nb::arg("entries_per_layer"),
        nb::arg("selected"), nb::arg("selection_width"), nb::arg("history_units"), nb::arg("capacity_units"),
        nb::arg("max_in_flight_units"), nb::arg("inactive_rows"), nb::arg("unit_chunks"), nb::arg("resident_valid"),
        nb::arg("unit_mask"),
        "The sparse resolve with per-chunk residency: returns (resident ordinals, valid chunks per entry, "
        "out slots, miss rows, miss ordinals, miss slots, miss chunk masks, miss totals, chunk copies). "
        "resident_valid is one chunk mask per entry (empty: every chunk) and unit_mask one per selected unit "
        "(empty: every chunk).");
    mIntrospection.def("sparse_unit_copy", &kv::KvCacheIntrospection::sparseUnitCopy, nb::arg("host_pool"),
        nb::arg("host_page_stride"), nb::arg("page_table"), nb::arg("device_arena"), nb::arg("base_cell"),
        nb::arg("num_blocks"), nb::arg("cells_per_buffer"), nb::arg("buffer_bytes"), nb::arg("num_chunks"),
        nb::arg("chunk_bytes"), nb::arg("chunk_stride"), nb::arg("unit_stride"), nb::arg("expansion"),
        nb::arg("miss_ordinal"), nb::arg("miss_slot"), nb::arg("miss_count"), nb::arg("selection_width"),
        nb::arg("buffer_layer"), nb::arg("write_back") = false, nb::arg("grid_ctas") = 1,
        nb::arg("miss_mask") = std::vector<int32_t>{}, nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "sparse_flush_list",
        [](std::vector<int32_t> const& residentOrdinal, int numLayers, int entriesPerLayer, int fromUnits, int toUnits,
            int maxFlushUnits)
        {
            auto r = kv::KvCacheIntrospection::sparseFlushList(
                residentOrdinal, numLayers, entriesPerLayer, fromUnits, toUnits, maxFlushUnits);
            return std::make_tuple(
                std::move(r.row), std::move(r.ordinal), std::move(r.slot), std::move(r.total), std::move(r.count));
        },
        nb::arg("resident_ordinal"), nb::arg("num_layers"), nb::arg("entries_per_layer"), nb::arg("from_units"),
        nb::arg("to_units"), nb::arg("max_flush_units"));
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
            auto const& ids = manager.lifeCycles().ssmLifeCycleIds();
            if (ids.size() > 1)
                throw std::invalid_argument("Multiple SSM lifecycles; look up the layer group by layer ID");
            return ids.empty() ? std::nullopt : std::optional<int>{ids.front().value()};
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
        "remote_unquiesced_transfers",
        // Remote transfers past their deadline whose staging is still out of use, after releasing the quiesced ones.
        [](kv::KvCacheManager& manager) { return manager.storage().reapQuiescedRemoteTransfers(); }, nb::arg("manager"),
        nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "async_remote_io_enabled", [](kv::KvCacheManager& manager) { return manager.storage().asyncRemoteIoEnabled(); },
        nb::arg("manager"), "Whether this manager has an asynchronous remote NIXL I/O pool running.");
    mIntrospection.def(
        "page_staging_bytes", [](kv::KvCacheManager& manager) { return manager.storage().pageStagingBytes(); },
        nb::arg("manager"), "Total size in bytes of the manager's pinned page staging buffer (0 if none).");
    mIntrospection.def(
        "delay_background_remote_writes_for_testing",
        [](kv::KvCacheManager& manager, double seconds)
        {
            auto const clamped = seconds > 0.0 ? seconds : 0.0;
            auto const delay
                = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(clamped));
            manager.storage().setBackgroundRemoteWriteDelayForTesting(delay);
        },
        nb::arg("manager"), nb::arg("seconds"),
        "Delay background remote write-through tasks on this manager by `seconds` (woken immediately by promote).");
    mIntrospection.def(
        "inject_remote_write_failures_for_testing",
        [](kv::KvCacheManager& manager, size_t count) { manager.storage().injectRemoteWriteFailuresForTesting(count); },
        nb::arg("manager"), nb::arg("count"),
        "Make the next `count` asynchronous remote write tasks on this manager fail without touching the transport.");
    mIntrospection.def(
        "wait_remote_io_idle", [](kv::KvCacheManager& manager) { manager.storage().waitRemoteIoIdle(); },
        nb::arg("manager"), nb::call_guard<nb::gil_scoped_release>(),
        "Wait until all asynchronous remote I/O tasks launched by this manager have completed.");
    mIntrospection.def(
        "level_pool_groups",
        [](kv::KvCacheManager& manager, int cacheLevel)
        {
            // Per pool group of one cache level: slot count, bytes per slot, and the layer groups it holds.
            auto const& storage = manager.storage();
            kv::CacheLevel const level{cacheLevel};
            TLLM_CHECK_WITH_INFO(
                cacheLevel >= 0 && level < storage.numCacheLevels(), "cache_level %d is out of range", cacheLevel);
            std::vector<std::tuple<int64_t, size_t, std::vector<int>>> groups(
                static_cast<size_t>(storage.numPoolGroups(level).value()));
            for (kv::PoolGroupIndex pg{0}; pg < storage.numPoolGroups(level); ++pg)
            {
                auto const& sizes = storage.slotSize(level, pg);
                auto& group = groups[static_cast<size_t>(pg.value())];
                std::get<0>(group) = static_cast<int64_t>(storage.numSlots(pg, level));
                std::get<1>(group) = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
            }
            for (kv::LifeCycleId lc{0}; lc < storage.numLifeCycles(); ++lc)
            {
                std::get<2>(groups[static_cast<size_t>(storage.getPoolGroupIndex(level, lc).value())])
                    .push_back(lc.value());
            }
            return groups;
        },
        nb::arg("manager"), nb::arg("cache_level"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "disk_copy_counters",
        [](kv::KvCacheManager& manager)
        {
            auto const c = manager.storage().diskCopyCounters();
            nb::dict counters;
            counters["retained"] = c.retained;
            counters["created"] = c.created;
            counters["reused"] = c.reused;
            counters["reused_pending"] = c.reusedPending;
            counters["reclaimed"] = c.reclaimed;
            counters["dropped"] = c.dropped;
            counters["write_through_pages"] = c.writeThroughPages;
            counters["write_through_skipped"] = c.writeThroughSkipped;
            return counters;
        },
        nb::arg("manager"));
    mIntrospection.def(
        "locality_domain_free_slots",
        [](kv::KvCacheManager& manager)
        {
            auto const& storage = manager.storage();
            std::vector<kv::SlotCount> freeSlots;
            for (kv::LocalityDomainId localityDomainId{0}; localityDomainId < storage.numLocalityDomains();
                 ++localityDomainId)
            {
                kv::SlotCount free = 0;
                for (kv::PoolGroupIndex pgIdx{0}; pgIdx < storage.numPoolGroups(kv::kHotLevel); ++pgIdx)
                {
                    free += storage.getStatistics(kv::kHotLevel, pgIdx, localityDomainId).free;
                }
                freeSlots.push_back(free);
            }
            return freeSlots;
        },
        nb::arg("manager"), nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "grains_for_slots",
        [](kv::SlotCount numSlots, std::vector<size_t> const& slotSizeList, size_t granularity,
            std::optional<std::vector<int32_t>> const& pools)
        {
            if (numSlots < 0)
            {
                throw std::invalid_argument("num_slots must be non-negative");
            }
            auto const sizes = typedPoolSizeList(slotSizeList);
            auto const which = typedPoolSelectors(
                pools.has_value() ? std::optional{std::vector<std::vector<int32_t>>{*pools}} : std::nullopt,
                kv::TypedVec<kv::PoolGroupIndex, kv::TypedVec<kv::PoolIndex, size_t>>{{sizes}});
            return kv::CacheLevelStorage::grainsForSlots(numSlots, sizes, which[kv::PoolGroupIndex{0}], granularity);
        },
        nb::arg("num_slots"), nb::arg("slot_size_list"), nb::arg("granularity"), nb::arg("pools").none() = std::nullopt,
        nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "grains_to_slots",
        [](size_t pgGrains, std::vector<size_t> const& slotSizeList, size_t granularity,
            std::optional<std::vector<int32_t>> const& pools)
        {
            auto const sizes = typedPoolSizeList(slotSizeList);
            auto const which = typedPoolSelectors(
                pools.has_value() ? std::optional{std::vector<std::vector<int32_t>>{*pools}} : std::nullopt,
                kv::TypedVec<kv::PoolGroupIndex, kv::TypedVec<kv::PoolIndex, size_t>>{{sizes}});
            auto [slots, used]
                = kv::CacheLevelStorage::grainsToSlots(pgGrains, sizes, which[kv::PoolGroupIndex{0}], granularity);
            return std::make_tuple(slots, used);
        },
        nb::arg("pg_grains"), nb::arg("slot_size_list"), nb::arg("granularity"), nb::arg("pools").none() = std::nullopt,
        nb::call_guard<nb::gil_scoped_release>());
    mIntrospection.def(
        "ratio_to_slot_count_list",
        [](size_t quota, std::vector<std::vector<size_t>> const& slotSizeLists, std::vector<float> const& ratioList,
            size_t granularity, std::vector<kv::SlotCount> const& minSlots, std::optional<size_t> secondQuota,
            std::optional<size_t> secondGranularity,
            std::optional<std::vector<std::vector<int32_t>>> const& secondPools)
        {
            auto const sizes = typedSlotSizeLists(slotSizeLists);
            std::optional<kv::SecondaryPoolBudget> second;
            if (secondQuota.has_value() || secondPools.has_value())
            {
                // Omitting the pools means every pool, which would charge the whole layout to
                // the second budget and leave `quota` paying for nothing. That is never what a
                // caller naming a second quota wants, so it has to say which pools it covers.
                TLLM_CHECK_WITH_INFO(secondPools.has_value(),
                    "second_quota needs second_pools: without it every pool is charged to the "
                    "second budget and the primary quota pays for nothing");
                kv::SecondaryPoolBudget budget;
                budget.quota = secondQuota;
                budget.granularity = secondGranularity.value_or(granularity);
                budget.pools = typedPoolSelectors(secondPools, sizes);
                second = std::move(budget);
            }
            auto slotCountList = kv::CacheLevelStorage::ratioToSlotCountList(quota, sizes,
                kv::TypedVec<kv::PoolGroupIndex, float>{ratioList}, granularity, typedSlotCounts(minSlots), second);
            std::vector<kv::SlotCount> result;
            result.reserve(slotCountList.stdSize());
            for (kv::SlotCount slotCount : slotCountList)
            {
                result.push_back(slotCount);
            }
            return result;
        },
        nb::arg("quota"), nb::arg("slot_size_lists"), nb::arg("ratio_list"), nb::arg("granularity"),
        nb::arg("min_slots"), nb::arg("second_quota").none() = std::nullopt,
        nb::arg("second_granularity").none() = std::nullopt, nb::arg("second_pools").none() = std::nullopt,
        nb::call_guard<nb::gil_scoped_release>());

    mIntrospection.def("tier_allocation_granularity", &kv::tierAllocationGranularity, nb::arg("tier"), nb::arg("quota"),
        "The unit a tier of this quota allocates its pools in. Reached through _introspection "
        "because it carries no stability promise: it exists so a test can size against the rule "
        "the native tier actually applies rather than restating it.");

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

    // ---- Batch -------------------------------------------------------------
    nb::class_<kv::IndexTableSpec>(m, "IndexTableSpec")
        .def(nb::init<>())
        .def(
            "__init__",
            [](kv::IndexTableSpec* self, std::vector<kv::BufferId> buffers)
            { new (self) kv::IndexTableSpec{std::move(buffers)}; },
            nb::arg("buffers"),
            "Buffers a consumer must address from one table, under one base pointer.\n\n"
            "States a kernel's requirement, not a preference: some attention ops take a single "
            "block table covering K and V rather than one each. Order defines the buffer "
            "dimension, so a kernel reads buffer i of this request at entry i. Every buffer must "
            "share a life cycle and a page index scale, or the request is refused.")
        .def_rw("buffers", &kv::IndexTableSpec::buffers);

    nb::class_<kv::Batch>(m, "Batch")
        .def(
            "__init__",
            [](kv::Batch* self, kv::KvCacheManager& manager, intptr_t stream,
                std::vector<kv::IndexTableSpec> indexTables, std::optional<int> maxBatchSize,
                std::optional<int> maxBlocksPerSeq, std::optional<kv::PageIndexMode> mode,
                std::optional<int> maxTotalInputTokens)
            {
                new (self) kv::Batch(manager, reinterpret_cast<CUstream>(stream), std::move(indexTables), maxBatchSize,
                    maxBlocksPerSeq, mode, maxTotalInputTokens);
            },
            nb::arg("manager"), nb::arg("stream"), nb::arg("index_tables"), nb::arg("max_batch_size") = nb::none(),
            nb::arg("max_blocks_per_seq") = nb::none(), nb::arg("mode") = nb::none(),
            nb::arg("max_total_input_tokens") = nb::none(), nb::keep_alive<1, 2>(),
            nb::call_guard<nb::gil_scoped_release>(),
            "The KV caches stepped together, and their device-side page tables.\n\n"
            "index_tables names what a consumer needs addressable together, and is required: pass [] "
            "to convert no indices, which is a choice about what the consumer reads rather than an "
            "absence the Batch could fill in.\n\n"
            "max_batch_size and max_blocks_per_seq bound device arrays whose shape must not change "
            "between steps, so neither can be grown later. Left unset they are derived from the "
            "manager's constraints, which fails when none were declared.\n\n"
            "max_total_input_tokens is the tokens one step may ingest across every row. It sizes the "
            "write-back's work list; left unset it assumes a decode step, where a row's history "
            "crosses only units that were in flight.\n\n"
            "mode applies to every life cycle. Left unset, each takes the smaller table: SHARED where "
            "KVCacheManager.supports_index_mode says it is always available, PER_LAYER otherwise. Set, "
            "it overrides that answer rather than being checked against it, so SHARED may be named "
            "where the manager returns None. The manager answers for every request a life cycle could "
            "carry, so a sliding window leaves it undecided; naming SHARED claims that no member of "
            "this batch will hold scratch slots there, which a decode-only batch can know because "
            "scratch covers the blocks a prefill chunk adds. That is what lets prefill and decode run "
            "as two batches over one manager with SWA scratch enabled, the decode one still taking "
            "SHARED for the sliding life cycles. Every publish() validates the claim against each "
            "member's own KvCache.supports_index_mode and raises if one holds scratch.\n\n"
            "The Batch stages the host page indices itself; host_page_table() exposes them for a "
            "consumer that needs the same numbers, which leaves one buffer with one writer and a "
            "member's binding alive for the whole decode.")
        .def(
            "add_kv_cache",
            [](kv::Batch& self, kv::KvCache& kvCache, std::optional<int> row)
            {
                std::optional<kv::BatchRow> seat;
                if (row.has_value())
                {
                    seat = kv::BatchRow{*row};
                }
                return self.addKvCache(kvCache, seat).value();
            },
            nb::arg("kv_cache"), nb::arg("row") = nb::none(), nb::call_guard<nb::gil_scoped_release>(),
            "Seat a cache in `row`, or in the lowest free row when none is given, returning the "
            "row. Raises when the row is taken or out of range, the batch is full, or the cache "
            "already belongs to a batch.\n\n"
            "The batch holds a reference while the cache is seated, so a caller may keep only the "
            "batch; remove_kv_cache hands it back.\n\n"
            "Seat a request only once it is ready to be stepped. Seating takes the sparse arena "
            "lease, so a request that holds pages without being stepped -- a disaggregated one "
            "still receiving its KV, or one sitting out a step -- costs the arena nothing while it "
            "stays out, and the arena is sized for the rows rather than for every request the "
            "scheduler admits because of that. Nothing checks it: an early seat shows up as arena "
            "pressure, not as an error.")
        .def(
            "remove_kv_cache", [](kv::Batch& self, kv::KvCache& kvCache) { return self.removeKvCache(kvCache); },
            nb::arg("kv_cache"), nb::call_guard<nb::gil_scoped_release>(),
            "Free the cache's row, leaving a hole for reuse, and return the cache. Raises when it "
            "is not a member.\n\n"
            "Returns the arena lease, which discards whatever the GPU cache held: a lease comes "
            "back with every entry free. Call flush_sparse_units() first for anything worth "
            "keeping.")
        .def(
            "remove_row", [](kv::Batch& self, int row) { return self.removeKvCache(kv::BatchRow{row}); },
            nb::arg("row"), nb::call_guard<nb::gil_scoped_release>(),
            "The same, by the row add_kv_cache returned. None when nothing is seated there, so a "
            "caller sweeping rows need not ask twice about each one.")
        .def(
            "move",
            [](kv::Batch& self, int dstRow, int srcRow) { self.move(kv::BatchRow{dstRow}, kv::BatchRow{srcRow}); },
            nb::arg("dst_row"), nb::arg("src_row"), nb::call_guard<nb::gil_scoped_release>(),
            "Move the member at src_row to the empty dst_row, leaving src_row free.\n\n"
            "Membership does not lapse: the sparse cache lease, its contents and the stream "
            "binding all survive, which is what separates this from remove_row() followed by "
            "add_kv_cache() - that pair hands the lease back with every entry free. It also "
            "writes each life cycle's index-table row once instead of twice.\n\n"
            "Raises when either row is out of range, src_row holds nothing, or dst_row is "
            "occupied. Moving a row whose history the device advances is not supported yet and raises too. "
            "Waits for the previous staging upload. Device tables reach the new row on "
            "the next publish(), so a step may resize, move and publish once rather than "
            "publishing per operation.")
        .def(
            "index_mode",
            [](kv::Batch const& self, int layerGroupId) { return self.indexMode(kv::LayerGroupId{layerGroupId}); },
            nb::arg("layer_group_id"),
            "Page index mode of one life cycle, as chosen at construction.\n\n"
            "Unset at construction, each life cycle takes the smaller table: SHARED where the "
            "manager reports it always available, PER_LAYER otherwise.")
        .def_prop_ro("num_index_tables", [](kv::Batch const& self) { return self.numIndexTables().value(); })
        .def(
            "index_table",
            [](kv::Batch const& self, int tableId) { return self.indexTable(kv::IndexTableId{tableId}); },
            nb::arg("table_id"),
            "Every request this table satisfies. A request's buffer order is its own mapping "
            "into the buffer dimension, so the first buffer of each sits at entry zero.")
        .def(
            "index_table_id",
            [](kv::Batch const& self, kv::IndexTableSpec const& spec) { return self.indexTableOf(spec).value(); },
            nb::arg("spec"),
            "Which table serves this spec, which must be one the Batch was built with.\n\n"
            "The query to prefer: a caller that asked for a table by naming its buffers gets it "
            "back without going through a buffer, and equivalent specs resolve to the same id -- "
            "a layer's data and its block scales name one table between them. The spec's buffers "
            "occupy entries [0, len(spec.buffers)) in its own order, so an entry needs no "
            "separate lookup, and converted_index_table(id)[:, entry, :] is a buffer's plane.")
        .def(
            "pool_spec_for",
            [](kv::Batch const& self, kv::IndexTableSpec const& spec)
            {
                auto const pool = self.poolSpecFor(spec);
                return nb::make_tuple(pool.base, pool.pageStride);
            },
            nb::arg("spec"),
            "(base, page_stride) for this spec's converted indices: a page index p of this "
            "spec addresses base + p * page_stride.\n\n"
            "Keyed by the spec because the base is. Specs whose entries coincide are merged "
            "onto one table, and reading that one set of entries through different bases is "
            "what keeps a quantised layer's data and its block scales apart -- so a table has "
            "as many bases as it serves specs, and only the spec picks one.")
        .def(
            "converted_index_table",
            [](nb::object self, int tableId)
            {
                auto const& batch = nb::cast<kv::Batch const&>(self);
                auto const view = batch.convertedIndexTable(kv::IndexTableId{tableId});
                // The Batch owns the memory; self keeps it alive for the array's lifetime.
                return makeDeviceArray3D(view.data, view.numRows, view.numBuffers, view.blocksPerRow, self);
            },
            nb::arg("table_id"),
            "int32[max_batch, num_buffers, max_blocks_per_seq] converted page indices for one "
            "table, as a DLPack array on the device. A buffer reads the entry index_table_slot "
            "gives it; a row's entries are adjacent, which is the shape an attention kernel "
            "takes a key and value page list in.\n\n"
            "The address is stable for the Batch's lifetime, so a captured graph may bake it; "
            "the array keeps the Batch alive meanwhile.")
        .def(
            "resize",
            [](kv::Batch& self, std::vector<std::optional<int>> const& capacities,
                std::vector<std::optional<int>> const& historyLengths)
            {
                nb::gil_scoped_release rel;
                return self.resize(capacities, historyLengths);
            },
            nb::arg("capacities"), nb::arg("history_lengths"),
            "Resize every member, then publish once.\n\n"
            "The sanctioned way to advance a batched step: it waits on the previous publish "
            "before touching anyone, so the staging hazard is closed without the caller "
            "remembering wait_published(). One result per row, in row order, 0 for a free "
            "row; a member that fails rolls itself back, so a batch can partially fail and the "
            "table published afterwards describes the post-rollback state.\n\n"
            "Rejects, before touching any member, a history length that falls or that outruns the "
            "capacity its row already had - capacity this call grants makes room for tokens written "
            "after it. A row whose growth fails still takes its history advance, which needs no "
            "slots and lets the units below it be written back; its result is still 0, since the "
            "row is not at the state that was asked for.\n\n"
            "For a row whose history the device advances, the member's count -- all a lower capacity "
            "is checked against -- may be behind the device's. Keep such a row's capacity at or above "
            "the history its queued advances can reach: below it, the next resolve stops the device. "
            "Handing back only the capacity a step did not use, once its count is taken up, stays "
            "above it.")
        .def(
            "flush_sparse_units",
            [](kv::Batch& self, std::vector<int> const& newHistoryLengths)
            {
                nb::gil_scoped_release rel;
                self.flushSparseUnits(newHistoryLengths);
            },
            nb::arg("new_history_lengths"),
            "Write back the units each row's watermark is about to pass, given the history you are about "
            "to set. One per row; a row may repeat its current history, which asks for nothing.\n\n"
            "Call this before advancing history, not after: a block must be in its host page before it can "
            "be selected, and resize() refuses a history this has not covered. Bounded by the capacity each "
            "row started from, so a resumed request moving history across a whole prompt writes back "
            "nothing. Reads the index table as of the last publish. A row whose history the device advances "
            "may only repeat its current history here.")
        .def(
            "advance_sparse_history",
            [](kv::Batch& self, DeviceArray1D const& advances, std::optional<DeviceArray1D> const& batchRows)
            {
                std::span<int32_t const> rows;
                if (batchRows)
                {
                    TLLM_CHECK_WITH_INFO(batchRows->shape(0) > 0 && batchRows->shape(0) == advances.shape(0)
                            && batchRows->device_id() == advances.device_id(),
                        "advance_sparse_history: counts and batch rows must have the same positive length and device");
                    rows = {batchRows->data(), batchRows->shape(0)};
                }
                else
                {
                    TLLM_CHECK_WITH_INFO(advances.shape(0) == static_cast<size_t>(self.maxBatchSize()),
                        "advance_sparse_history: advances must carry one entry per batch row");
                }
                auto const* advancesPtr = advances.data();
                nb::gil_scoped_release rel;
                self.advanceSparseHistory(advancesPtr, rows);
            },
            nb::arg("advances").noconvert(), nb::arg("batch_rows").noconvert().none() = nb::none(),
            "Advance each row's history by a token count held on the device, writing back the units it "
            "passes.\n\n"
            "For a step that writes several tokens per request and keeps a prefix of them, where the step "
            "itself produces the count kept. It is flush_sparse_units() and the history advance in one, "
            "both taken from the device, enqueued on the Batch's stream behind the step.\n\n"
            "advances is int32[max_batch] on the device, in row order: the tokens each row keeps, zero for "
            "a row that keeps none or holds no member. Order the Batch's stream after whatever produces it. "
            "With batch_rows, advances are in forward order. batch_rows is a device int32 vector naming every "
            "published member exactly once, excluding padding. Both vectors have the same length. "
            "An advance that is negative or passes the row's published capacity stops the device, as does "
            "a row batch_rows names twice or one the last publish() left free.\n\n"
            "From this call on the device holds the row's history and the member's own count follows it. "
            "publish() leaves the row's history alone, so every member must have been published before the "
            "call, and none the last publish() carried may have left since: the device takes such a row for a "
            "member until the next publish(). The member's resize() may then raise its history with no "
            "flush_sparse_units() for it, which is how the host takes up the count once it has read it; give it "
            "the number the device was given. remove_kv_cache() keeps no write-back record to hold the member's "
            "history to, so the member may leave before or after taking the count up; it takes the count up "
            "before it is seated again, since a row is seeded from its member's own history. move() refuses the "
            "row.\n\n"
            "Raises when the manager has no sparse cache, and when a life cycle with a fetch path sets "
            "include_partial_units, even for a one-token advance: only flush_sparse_units() writes back a "
            "growing unit, so such a cache advances with flush_sparse_units() and resize(). A write-back that "
            "fails to launch after the advance is queued poisons the manager, since the device has taken the "
            "count by then.")
        .def(
            "history_on_device", [](kv::Batch const& self, int row) { return self.historyOnDevice(kv::BatchRow{row}); },
            nb::arg("row"),
            "Whether the device has advanced this row's history since its member was seated, so the "
            "member's own count may be behind it.")
        .def(
            "prepare_sparse_write_indices",
            [](kv::Batch& self, std::vector<kv::BufferId> const& buffers, DeviceArray3D const& out, nb::object stream)
            {
                if (static_cast<int>(out.shape(0)) != self.maxBatchSize())
                {
                    throw std::invalid_argument(
                        "prepare_sparse_write_indices: out must carry one row per batch row, not one per "
                        "query token");
                }
                if (out.shape(1) != buffers.size())
                {
                    throw std::invalid_argument(
                        "prepare_sparse_write_indices: out's middle extent must be len(buffers)");
                }
                auto const handle = stream.is_none()
                    ? std::optional<CUstream>{}
                    : std::optional<CUstream>{reinterpret_cast<CUstream>(nb::cast<intptr_t>(stream))};
                auto* outPtr = out.data();
                auto const maxInFlightUnits = static_cast<int>(out.shape(2));
                nb::gil_scoped_release rel;
                self.prepareSparseWriteIndices(buffers, maxInFlightUnits, outPtr, handle);
            },
            nb::arg("buffers"), nb::arg("out").noconvert(), nb::arg("stream") = nb::none(),
            "Give every in-flight unit of each request a cell, and report where to write it.\n\n"
            "The units between the two watermarks are the ones the model is producing. They have no "
            "host copy yet -- a unit reaches its page only when resize() carries the watermark past "
            "it -- so the call assigns cells and leaves their bytes to the model. With "
            "include_partial_units, a newly reserved cell for the growing unit restores its host "
            "prefix before the write index is exposed; resident cells remain intact.\n\n"
            "Separate from fetch_sparse_pages because the orders differ. A fetch needs the selection, "
            "which the indexer produces from the previous layer; a write needs only the watermarks, so "
            "it can run first, which is the order the model requires.\n\n"
            "Idempotent while the reservation holds: a later call, including the fetch's own resolve, "
            "finds a unit's entry and reuses it. An entry is pinned from the call that assigns it until "
            "history passes its unit, whether or not capacity still covers the unit in between, so no "
            "fetch can evict it and a unit that capacity drops and later covers again is reported at "
            "the same cell.\n\n"
            "buffers is one layer's sparse buffers, exactly as for fetch_sparse_pages. out is "
            "int32[batch, len(buffers), units], in the same expanded index space fetch_sparse_pages "
            "produces and relative to the same get_sparse_cache_base_address region, where units is "
            "get_sparse_cache_max_in_flight_units for the layer. A buffer's indices land in the slice "
            "sparse_out_slots gives it, the assignment a fetch uses: buffers that share a slice are "
            "written once, and slices no buffer uses are left untouched, so read only the slices "
            "sparse_out_slots returns. Entry i of a row is the cell of unit history_units + i, and "
            "BAD_PAGE_INDEX where the row holds no reservation or that unit is not below "
            "capacity_units.\n\n"
            "Device-driven and stream-ordered: enqueues and returns, and every shape is static, so a "
            "CUDA graph can capture it.")
        .def(
            "fetch_sparse_pages",
            [](kv::Batch& self, std::vector<kv::BufferId> const& buffers, DeviceArray2D const& selected,
                DeviceArray3D const& out, nb::object stream, std::optional<DeviceArray2D> const& unitMasks)
            {
                if (selected.shape(0) != out.shape(0))
                {
                    throw std::invalid_argument("fetch_sparse_pages: selected and out must agree on the batch size");
                }
                if (unitMasks.has_value()
                    && (unitMasks->shape(0) != selected.shape(0) || unitMasks->shape(1) != selected.shape(1)))
                {
                    throw std::invalid_argument("fetch_sparse_pages: unit_masks must have the shape of selected");
                }
                if (static_cast<int>(selected.shape(0)) != self.maxBatchSize())
                {
                    throw std::invalid_argument(
                        "fetch_sparse_pages: selected must carry one row per batch row, not one per query "
                        "token. The queries a request feeds a step share its row, their selections back to "
                        "back; prefill gives a request more of them than a row holds and is out of scope");
                }
                if (out.shape(1) != buffers.size())
                {
                    throw std::invalid_argument("fetch_sparse_pages: out's middle extent must be len(buffers)");
                }
                if (out.shape(2) != selected.shape(1))
                {
                    throw std::invalid_argument(
                        "fetch_sparse_pages: out's last extent must be the selection width; the result is compact, "
                        "one index per selection slot, not a table indexed by ordinal");
                }
                auto const handle = stream.is_none()
                    ? std::optional<CUstream>{}
                    : std::optional<CUstream>{reinterpret_cast<CUstream>(nb::cast<intptr_t>(stream))};
                auto* selectedPtr = selected.data();
                auto* outPtr = out.data();
                auto const* maskPtr = unitMasks.has_value() ? unitMasks->data() : nullptr;
                auto const width = static_cast<int>(selected.shape(1));
                nb::gil_scoped_release rel;
                self.fetchSparsePages(buffers, selectedPtr, width, outPtr, handle, maskPtr);
            },
            nb::arg("buffers"), nb::arg("selected"), nb::arg("out").noconvert(), nb::arg("stream") = nb::none(),
            nb::arg("unit_masks") = nb::none(),
            "Resolve a batch's selections against each buffer's per-request history cache.\n\n"
            "buffers must be exactly one layer's sparse buffers, in the cache's order. One layer, "
            "not one layer group, because a layer's selection is normally computed from the "
            "previous layer's output. The whole layer, not a subset, because the resolve marks "
            "entries resident on behalf of every buffer at once.\n\n"
            "Only for a layer whose selection is its own. Layers sharing a selection_id know their "
            "selection together and resolve it once between them: call resolve_sparse_selection "
            "once and fetch_resolved_pages per layer. This rejects them rather than letting the "
            "second resolve count the first's admissions as hits and leave its cells unfilled.\n\n"
            "selected is int32[batch, width] unit ordinals, one row per request rather than per "
            "query token, negative where padded, and must name only units below the history "
            "watermark. width is num_selected_blocks times the config's sparse_queries_per_request: "
            "a request feeding several query tokens lays their selections back to back, and a unit "
            "they share is made resident once. out is int32[batch, len(buffers), width], "
            "written in full in the expanded index space: entry k is the index holding "
            "selected[b][k], or BAD_PAGE_INDEX where that slot carries no selection. Compact, in "
            "the selection's own order, because that is the shape sparse attention kernels take.\n\n"
            "Indices are relative to get_sparse_cache_base_address for the buffer, not to "
            "get_mem_pool_base_address and not to a cache level: the pool names the buffer's "
            "pages, which are host memory for a sparse life cycle, while the cells a kernel "
            "reads live in the arena.\n\n"
            "Device-driven and stream-ordered: enqueues and returns, and every shape is static, "
            "so a CUDA graph can capture it.\n\n"
            "stream defaults to the batch's own, which is the only correct choice while layers are "
            "fetched in order, since a layer's selection comes from the one before it. Name a stream "
            "only to run ahead of that, and then order it against the batch's stream yourself: the "
            "resolve's scratch and counters are batch state the step clears on that stream.\n\n"
            "Each captured resolve clears its fetch count on replay, including after an eager resolve "
            "of the same selection. Order both operations on the batch stream or with stream events.\n\n"
            "unit_masks is int32[batch, topk], the chunks (for M3, the KV heads) that read each selected "
            "unit, one bit per chunk; None reads every chunk. A resident cell lacking a chunk named here is "
            "filled for that chunk alone, and a miss copies only the chunks named, so every reader of a "
            "unit must be named or its attention reads a cell the cache never filled. A row carrying masks "
            "names each unit at most once: a missed unit is copied once, through the chunks of the position "
            "that took the miss, so a second position naming it stops the device. Only an unmasked row may "
            "repeat a unit.")
        .def(
            "resolve_sparse_selection",
            [](kv::Batch& self, std::vector<kv::BufferId> const& buffers, DeviceArray2D const& selected,
                nb::object stream, std::optional<DeviceArray2D> const& unitMasks)
            {
                if (unitMasks.has_value()
                    && (unitMasks->shape(0) != selected.shape(0) || unitMasks->shape(1) != selected.shape(1)))
                {
                    throw std::invalid_argument("resolve_sparse_selection: unit_masks must have the shape of selected");
                }
                if (static_cast<int>(selected.shape(0)) != self.maxBatchSize())
                {
                    throw std::invalid_argument(
                        "resolve_sparse_selection: selected must carry one row per batch row, not one per "
                        "query token");
                }
                auto const handle = stream.is_none()
                    ? std::optional<CUstream>{}
                    : std::optional<CUstream>{reinterpret_cast<CUstream>(nb::cast<intptr_t>(stream))};
                auto* selectedPtr = selected.data();
                auto const* maskPtr = unitMasks.has_value() ? unitMasks->data() : nullptr;
                auto const width = static_cast<int>(selected.shape(1));
                nb::gil_scoped_release rel;
                self.resolveSparseSelection(buffers, selectedPtr, width, handle, maskPtr);
            },
            nb::arg("buffers"), nb::arg("selected"), nb::arg("stream") = nb::none(), nb::arg("unit_masks") = nb::none(),
            "Resolve one selection, admitting what it names and listing what has to be copied.\n\n"
            "The first half of fetch_sparse_pages, split out for the layers that share a "
            "selection_id: they resolve once between them and then fetch a layer at a time. "
            "buffers names any one member layer -- the residency and the miss list belong to the "
            "selection, not to the layer that happened to name it.\n\n"
            "The miss list and per-slot cell mapping it leaves behind are read by every "
            "fetch_resolved_pages that follows, and they belong to the life cycle rather than to the "
            "selection: the next resolve of any selection in the same life cycle overwrites them. "
            "Fetch every member layer before resolving another selection there, or those fetches "
            "copy the later selection's units.\n\n"
            "unit_masks is as fetch_sparse_pages describes it, and a row carrying masks names each unit "
            "at most once.")
        .def(
            "fetch_resolved_pages",
            [](kv::Batch& self, std::vector<kv::BufferId> const& buffers, DeviceArray2D const& selected,
                DeviceArray3D const& out, nb::object stream, bool writeOutIndices)
            {
                if (selected.shape(0) != out.shape(0))
                {
                    throw std::invalid_argument("fetch_resolved_pages: selected and out must agree on the batch size");
                }
                if (selected.shape(0) != static_cast<size_t>(self.maxBatchSize()) || selected.shape(1) > INT32_MAX)
                {
                    throw std::invalid_argument(
                        "fetch_resolved_pages: selected must carry one row per batch row, not one per "
                        "query token");
                }
                if (out.shape(1) != buffers.size())
                {
                    throw std::invalid_argument("fetch_resolved_pages: out's middle extent must be len(buffers)");
                }
                if (out.shape(2) != selected.shape(1))
                {
                    throw std::invalid_argument("fetch_resolved_pages: out's last extent must be the selection width");
                }
                auto const handle = stream.is_none()
                    ? std::optional<CUstream>{}
                    : std::optional<CUstream>{reinterpret_cast<CUstream>(nb::cast<intptr_t>(stream))};
                auto* selectedPtr = selected.data();
                auto* outPtr = out.data();
                auto const width = static_cast<int>(selected.shape(1));
                nb::gil_scoped_release rel;
                self.fetchResolvedPages(buffers, selectedPtr, width, outPtr, handle, writeOutIndices);
            },
            nb::arg("buffers"), nb::arg("selected"), nb::arg("out").noconvert(), nb::arg("stream") = nb::none(),
            nb::arg("write_out_indices") = true,
            "Copy one layer's share of a resolved selection into its cells, and optionally write its indices.\n\n"
            "The second half of fetch_sparse_pages. selected must be the array the matching "
            "resolve_sparse_selection read, since the indices written are those units'; out is as "
            "fetch_sparse_pages describes it, for this layer's buffers alone. Pass "
            "write_out_indices=False to copy cells without launching sparseOutIndexKernel.")
        .def(
            "flushed_history", [](kv::Batch const& self, int row) { return self.flushedHistory(kv::BatchRow{row}); },
            nb::arg("row"),
            "The history a row has been written back to. A row that has never needed a flush reads its own "
            "history, so a caller may always compare against it.")
        .def(
            "publish",
            [](kv::Batch& self)
            {
                nb::gil_scoped_release rel;
                self.publish();
            },
            "Copy the staged page indices to the device, enqueuing on the Batch's stream. What this adds "
            "over the staging rows, which members keep current themselves, is a stream-ordered "
            "snapshot: without it the host would be mutating a table a previously enqueued fetch "
            "is still reading.\n\n"
            "The copy is asynchronous and reads pinned memory, so it is still in flight on return. "
            "Call wait_published() before any later host write to a member's page indices - a "
            "resize, a commit, a beam fork, an SWA recycle - or that write races the copy.")
        .def(
            "wait_published",
            [](kv::Batch& self)
            {
                nb::gil_scoped_release rel;
                self.waitPublished();
            },
            "Block until the last publish() has finished reading the staging rows. Cheap once "
            "complete and a no-op when nothing is in flight, so it is safe at the top of a step.")
        .def(
            "coalesced_page_table",
            [](nb::object self, int layerGroupId)
            {
                auto const& batch = nb::cast<kv::Batch const&>(self);
                auto const view = batch.coalescedPageTable(kv::LayerGroupId{layerGroupId});
                // The Batch owns the memory; self keeps it alive for the array's lifetime.
                return makeHostArray2D(view.data, view.numRows, view.blocksPerRow, self);
            },
            nb::arg("layer_group_id"),
            "int32[max_batch, max_blocks_per_seq] coalesced page indices for one layer group, "
            "as a read-only DLPack array on the host. Pinned, and written by the members "
            "themselves, so a consumer needing these numbers reads them here rather than keeping "
            "a buffer of its own. Writing here would race a publish already reading the same "
            "memory, and would be lost in any case: a resize() rewrites only what it changes. "
            "An entry names a coalesced slot; the converted tables name one buffer inside "
            "one.")
        .def(
            "history_lengths",
            [](nb::object self)
            {
                auto const& batch = nb::cast<kv::Batch const&>(self);
                auto const view = batch.watermarks();
                return makeDeviceArray1D(view.historyLength, view.numRows, self);
            },
            "int32[max_batch] per-row history length, in tokens.\n\n"
            "Published by the same transfer as the page tables, because it bounds which entries of "
            "a row are valid: pairing one step's table with another step's lengths would read past "
            "the end of a reused row. num_blocks is history_length // tokens_per_block; the resolve "
            "works in units and divides by unit_tokens instead. Publishing the source rather than "
            "the derived counts keeps one truth.")
        .def(
            "capacities",
            [](nb::object self)
            {
                auto const& batch = nb::cast<kv::Batch const&>(self);
                auto const view = batch.watermarks();
                return makeDeviceArray1D(view.capacity, view.numRows, self);
            },
            "int32[max_batch] per-row capacity, in tokens. Published with history_lengths().")

        .def(
            "row_of",
            [](kv::Batch const& self, kv::KvCache const& kvCache) -> std::optional<int>
            {
                auto const row = self.rowOf(kvCache);
                return row.has_value() ? std::optional<int>{row->value()} : std::nullopt;
            },
            nb::arg("kv_cache"), "Row of a member; None when this cache is not one.")
        .def(
            "__getitem__", [](kv::Batch const& self, int row) { return self[kv::BatchRow{row}]; }, nb::arg("row"),
            "The member seated in `row`, or None when that row is free. The inverse of "
            "row_of(). Raises IndexError when the row is beyond max_batch_size, so None "
            "always means an empty row rather than a bad index.")
        .def(
            "peek_hit_miss_counter",
            [](kv::Batch const& self)
            {
                kv::SparseHitMiss stats;
                {
                    // Copies device counters and synchronises, which is not work to hold the
                    // GIL across; make_tuple below needs it again.
                    nb::gil_scoped_release rel;
                    stats = self.peekHitMissCounter();
                }
                return nb::make_tuple(stats.hits(), stats.misses);
            },
            "Cumulative (hits, misses) in selection units since the Batch was built or the "
            "counters were reset.\n\n"
            "A hit is a selected unit the GPU cache already held; a miss is one the fetch copied "
            "from its host page. Both count selection entries, so a unit several entries name, as the "
            "query tokens of one request may, is a hit or a miss for each of them though it is copied "
            "once. Padded selection entries and in-flight units are neither, so they are in neither "
            "figure.\n\n"
            "Reads on a temporary stream and syncs only that, so the pair may be a few launches "
            "stale -- which does not move a ratio. Synchronise the device first for an exact one.")
        .def(
            "peek_copied_slices",
            [](kv::Batch const& self)
            {
                nb::gil_scoped_release rel;
                return self.peekHitMissCounter().slices;
            },
            "Cumulative chunk copies the fetches asked for since the counters were reset: per unit copied, "
            "one for each chunk (KV head) it needed. Equals the miss count for a layout with one chunk per "
            "unit when no unit is named twice. Read the way peek_hit_miss_counter is.")
        .def("reset_hit_miss_counter", &kv::Batch::resetHitMissCounter,
            "Zero the cumulative pair, on the Batch's stream.")
        .def(
            "peek_sparse_cache_peak_use",
            [](kv::Batch const& self, kv::LayerId layerId)
            {
                kv::SparseCachePeakUse use{};
                {
                    // Copies a device counter and synchronises, which is not work to hold the
                    // GIL across; make_tuple below needs it again.
                    nb::gil_scoped_release rel;
                    use = self.peekSparseCachePeakUse(layerId);
                }
                return nb::make_tuple(use.peak, use.cells);
            },
            nb::arg("layer_id"),
            "(peak, cells) for the layer's sparse cache since the Batch was built or the peaks "
            "were reset.\n\n"
            "peak is the most cells one request had in use after a fetch: the cells holding units "
            "its row named, the cells pinned in flight and the cells its misses took. cells is what "
            "the cache has. A row needing more than cells cannot be resolved and is fatal to the "
            "process, so the gap between the two is the room the fetches so far have left. A cache "
            "narrower than sparse_queries_per_request selections is judged by it, since whether a "
            "row fits there depends on how far the request's queries overlap.\n\n"
            "Shared by the layers of one layer group, whose caches are one size. (0, 0) when the "
            "layer has no sparse fetch path. Reads on a temporary stream and syncs only that, so "
            "the peak may be a few launches stale.")
        .def("reset_sparse_cache_peak_use", &kv::Batch::resetSparseCachePeakUse,
            "Zero every layer group's peak, on the Batch's stream.")
        .def_prop_ro("sparse_arena_bytes", &kv::Batch::sparseArenaBytes,
            "Device bytes every life cycle's sparse arena holds, 0 without sparse offload.\n\n"
            "The arenas sit outside the cache tiers' quota, so a caller budgeting device memory "
            "accounts for them separately and otherwise has to predict the layout to do it. This "
            "is what was allocated, which makes that prediction checkable.")
        .def_prop_ro("num_kv_caches", &kv::Batch::numKvCaches, "Members seated, which is the rows occupied.")
        .def_prop_ro("is_contiguous", &kv::Batch::isContiguous,
            "Whether the occupied rows are exactly [0, num_kv_caches).\n\n"
            "A Batch does not require it: removing a member leaves its row free and the next join "
            "takes the lowest free one, so a hole is legal and transient. An engine that maps rows "
            "onto its own request slots usually does require it, and asking here beats keeping a "
            "mirror of the membership to check against.")
        .def(
            "sparse_out_slots",
            [](kv::Batch const& self, std::vector<kv::BufferId> const& buffers)
            { return self.sparseOutSlots(buffers); },
            nb::arg("buffers"),
            "Where each buffer reads its indices in fetch_sparse_pages' output.\n\n"
            "Buffers whose converted indices coincide share a slice: a layer's data and scale pools "
            "mirror, so one slice serves both and the caller applies the base of whichever pool it "
            "reads. A scale shared by key and value is its own index table and keeps a slice of its "
            "own. One entry per buffer, in the order given; out's middle extent is one more than the "
            "largest.")
        .def_prop_rw(
            "cuda_stream", [](kv::Batch const& self) { return reinterpret_cast<intptr_t>(self.cudaStream()); },
            [](kv::Batch& self, intptr_t stream) { self.setCudaStream(reinterpret_cast<CUstream>(stream)); },
            "The stream the Batch and every member run on. Assigning moves the Batch and every "
            "member onto the new stream, which first waits on what the old one has queued.")
        .def_prop_ro("max_batch_size", &kv::Batch::maxBatchSize)
        .def("get_sparse_cache_base_address", &kv::Batch::getSparseCacheBaseAddress, nb::arg("layer_id"),
            nb::arg("data_role"), nb::call_guard<nb::gil_scoped_release>(),
            "Base of the sparse cache arena backing this buffer, for a consumer reading units the "
            "fetch resolved.\n\n"
            "The arena is the Batch's: it is sized by max_batch_size, one lease per row, so the "
            "address is only meaningful for caches seated in this Batch.\n\n"
            "Distinct from KVCacheManager.get_mem_pool_base_address, which names the buffer's pages "
            "for every buffer alike - what the transceiver and the KV transfer path address. The "
            "arena is a second allocation holding the only GPU-resident copy a kernel can read.")
        .def_prop_ro("max_blocks_per_seq", &kv::Batch::maxBlocksPerSeq);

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
        .def("refresh_retention", &kv::KvCacheManager::refreshRetention, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "prefetch_reuse",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens, int target)
            {
                auto reuseScope = castReuseScope(std::move(reuseScopeObj));
                return withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        nb::gil_scoped_release release;
                        return self->prefetchReuse(std::move(reuseScope), view, kv::CacheLevel{target}, knownNoDigest);
                    });
            },
            nb::arg("reuse_scope"), nb::arg("input_tokens"), nb::arg("target"))
        .def("release_gpu_memory", &kv::KvCacheManager::releaseGpuMemory, nb::arg("discard") = false,
            nb::call_guard<nb::gil_scoped_release>())
        .def("validate_memory_release", &kv::KvCacheManager::validateMemoryRelease, nb::arg("discard") = false,
            nb::arg("retiring") = nb::make_tuple(), nb::call_guard<nb::gil_scoped_release>())
        .def("is_memory_ready", &kv::KvCacheManager::isMemoryReady, nb::call_guard<nb::gil_scoped_release>())
        .def("get_reuse_state_version", &kv::KvCacheManager::getReuseStateVersion,
            nb::call_guard<nb::gil_scoped_release>())
        .def("materialize_gpu_memory", &kv::KvCacheManager::materializeGpuMemory, nb::arg("zero") = false,
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "clear_reusable_blocks", &kv::KvCacheManager::clearReusableBlocks, nb::call_guard<nb::gil_scoped_release>())
        // Batched per-iteration entry points. Both take owning shared_ptr<KvCache> references so
        // caches stay alive across temporary Sequence conversions and (for resize_many) GIL release;
        // get_ssm_block_base_indices is a lock-free read and runs with the GIL held (matching
        // get_base_page_indices / has_scratch_slots).
        .def("resize_many", &kv::KvCacheManager::resizeMany, nb::arg("caches"), nb::arg("capacities"),
            nb::arg("history_lengths"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "get_ssm_block_base_indices",
            [](kv::KvCacheManager const& self, std::vector<std::shared_ptr<kv::KvCache>> const& caches,
                int layerGroupId, nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> out)
            {
                TLLM_CHECK_WITH_INFO(out.shape(0) >= caches.size(),
                    "get_ssm_block_base_indices(): out has %zu slots for %zu caches", out.shape(0), caches.size());
                self.getSsmBlockBaseIndices(caches, kv::LayerGroupId{layerGroupId}, kv::BeamIndex{0}, out.data());
            },
            nb::arg("caches"), nb::arg("layer_group_id"), nb::arg("out").noconvert())
        .def(
            "create_kv_cache",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens,
                std::optional<kv::RequestIdType> id, nb::object customPriorityCallback,
                std::optional<int> expectedPromptLength, std::optional<bool> textOnly, bool enableRequestStats,
                std::optional<executor::KvCacheRetentionConfig> retentionConfig, std::optional<int> localityDomainId,
                int optionalReuseMaxBacktrack)
            {
                kv::ReuseScope reuseScope = castReuseScope(std::move(reuseScopeObj));
                kv::KvCache::PriorityCb priorityCb = castPriorityCallback(*self, std::move(customPriorityCallback));
                std::optional<kv::LocalityDomainId> const domain(localityDomainId);
                if (inputTokens.is_none())
                {
                    nb::gil_scoped_release release;
                    return self->createKvCache(std::move(reuseScope), kv::TokenSpan{}, id, std::move(priorityCb),
                        expectedPromptLength, textOnly, enableRequestStats, std::move(retentionConfig),
                        /*inputKnownNoDigest=*/false, domain, optionalReuseMaxBacktrack);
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
                            textOnly, enableRequestStats, std::move(retentionConfig), knownNoDigest, domain,
                            optionalReuseMaxBacktrack);
                    });
            },
            nb::arg("reuse_scope") = nb::none(), nb::arg("input_tokens") = nb::none(), nb::arg("id") = std::nullopt,
            nb::arg("custom_priority_callback") = nb::none(), nb::arg("expected_prompt_length") = std::nullopt,
            nb::arg("text_only") = std::nullopt, nb::arg("enable_request_stats") = false,
            nb::arg("kv_cache_retention_config") = std::nullopt, nb::arg("locality_domain_id").none() = std::nullopt,
            nb::arg("optional_reuse_max_backtrack") = 0)
        .def(
            "probe_reuse",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens)
            {
                kv::ReuseScope reuseScope = castReuseScope(std::move(reuseScopeObj));
                if (inputTokens.is_none())
                {
                    return callWithGilFastPath(*self,
                        [&]
                        { return self->probeReuse(std::move(reuseScope), kv::TokenSpan{}, /*knownNoDigest=*/true); });
                }
                return withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        if (static_cast<size_t>(view.size()) > kGilFastPathMaxProbeTokens)
                        {
                            nb::gil_scoped_release release;
                            return self->probeReuse(std::move(reuseScope), view, knownNoDigest);
                        }
                        return callWithGilFastPath(
                            *self, [&] { return self->probeReuse(std::move(reuseScope), view, knownNoDigest); });
                    });
            },
            nb::arg("reuse_scope") = nb::none(), nb::arg("input_tokens") = nb::none())
        .def(
            "probe_reuse_domains",
            [](std::shared_ptr<kv::KvCacheManager> self, nb::object reuseScopeObj, nb::object inputTokens)
            {
                kv::ReuseScope reuseScope = castReuseScope(std::move(reuseScopeObj));
                return withTokens(inputTokens,
                    [&](kv::TokenSpan view, bool knownNoDigest)
                    {
                        nb::gil_scoped_release release;
                        return self->probeReuseDomains(std::move(reuseScope), view, knownNoDigest);
                    });
            },
            nb::arg("reuse_scope"), nb::arg("input_tokens"),
            "GPU-resident pages of the reuse match for input_tokens, counted per locality domain.")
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
        .def("get_mem_pool_base_address", &kv::KvCacheManager::getMemPoolBaseAddress, nb::arg("layer_id"),
            nb::arg("data_role"), nb::arg("index_mode") = std::nullopt, nb::call_guard<nb::gil_scoped_release>())
        .def("get_page_stride", &kv::KvCacheManager::getPageStride, nb::arg("layer_id"), nb::arg("data_role"))
        .def("sparse_index_table_specs", &kv::KvCacheManager::sparseIndexTableSpecs,
            "The index table specs every sparse life cycle needs, one per (layer, pool) run.\n\n"
            "A Batch still has to be given these: it refuses a sparse buffer it was told nothing about, "
            "because a fetch with no converted indices would read the wrong pages rather than fail. Their "
            "shape is not a choice, so this saves a caller re-deriving the pool layout to restate it.")
        .def("get_page_index_scale", &kv::KvCacheManager::getPageIndexScale, nb::arg("layer_id"), nb::arg("data_role"))
        .def("get_page_index_upper_bound", &kv::KvCacheManager::getPageIndexUpperBound, nb::arg("layer_id"),
            nb::arg("data_role"), nb::call_guard<nb::gil_scoped_release>())
        .def("is_sparse", &kv::KvCacheManager::isSparse, nb::arg("layer_id"), nb::arg("data_role"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Whether this buffer was declared BufferConfig.is_sparse.\n\n"
            "Every buffer locks its pages at the hot level, sparse or not. What a sparse buffer "
            "changes is the medium: its pages are host memory, device-mapped, and are read through "
            "the per-request GPU cache rather than directly.")
        .def(
            "get_num_bytes",
            [](kv::KvCacheManager const& self, int cacheLevel, kv::CacheTier medium)
            { return self.getNumBytes(kv::CacheLevel{cacheLevel}, medium); },
            nb::arg("level"), nb::arg("medium"), nb::call_guard<nb::gil_scoped_release>(),
            "Bytes this level holds in pools whose pages are `medium`.\n\n"
            "A level's quota pays only for its own tier, so bytes of a second medium appear in no "
            "other total a caller can read and get_quota(level) excludes them. Pair this with "
            "sparse_backing_medium() to count what sparse buffers are pinning.")
        .def("sparse_backing_medium", &kv::KvCacheManager::sparseBackingMedium,
            nb::call_guard<nb::gil_scoped_release>(),
            "The medium a sparse buffer's pages are, or None when no life cycle is sparse.\n\n"
            "The hot level's second medium: host memory the GPU reads through a device mapping, "
            "which is what sparse loading pulls into the per-request GPU cache.")
        .def(
            "resize",
            [](kv::KvCacheManager& self, int cacheLevel, size_t quota, bool bestEfforts,
                std::vector<kv::BatchDesc> const& minBatchConstraints)
            { return self.resize(kv::CacheLevel{cacheLevel}, quota, bestEfforts, minBatchConstraints); },
            nb::arg("cache_level"), nb::arg("quota"), nb::arg("best_efforts") = false,
            nb::arg("min_batch_constraints") = std::vector<kv::BatchDesc>{}, nb::call_guard<nb::gil_scoped_release>(),
            "Resize ``cache_level`` toward ``quota`` bytes.\n\n"
            "When ``best_efforts`` is False, all living KvCaches must be SUSPENDED because shrinking may "
            "defragment and relocate pages (quota is rounded up for one domain or down per domain).\n\n"
            "When ``best_efforts`` is True, ACTIVE KvCaches are allowed: no HELD or LOCKED page is "
            "relocated. ``quota`` is rounded down to the level's allocation granularity (keeping the "
            "target at or below the request and giving repeated unaligned calls the same target, "
            "without guaranteeing the shrink reaches that target or making a repeat a no-op). Per "
            "locality domain, each call splits that domain's equal share of the request by the "
            "domain's current pool-group ratio, with floors (min-slot constraints and any optional "
            "hot-level ``min_batch_constraints``, computed like ``KVCacheManagerConfig.constraints`` "
            "divided by ``max_util_for_resume``) taken off the top. Shrinking reclaims only tail free "
            "slots and DROPPABLE pages above the highest immovable slot, discarding those tail pages "
            "by slot position regardless of retention priority, without offloading them to colder "
            "tiers, and erasing any retained disk copies. A group that cannot shrink to its share (a "
            "HELD or LOCKED tail slot, a live host registration, or a committed chain spanning "
            "another level, pool group, or domain or having descendants below the cut) keeps the "
            "excess for that call without another group or domain taking it over; a repeated call "
            "re-splits by the new ratio and cuts again down to floors. Host-backed pools shrink only "
            "at existing CUDA registration chunk boundaries. Expanding steps down on allocation "
            "failure while zeroing newly exposed GPU "
            "slots; partial restores scale saved pre-shrink targets proportionally to the requested "
            "budget, falling back to pool-group order on OOM or pinned-tail overshoot. Must not run "
            "while pool memory is exported/registered for external transfers; lockstep TP ranks must "
            "reconcile rank-local outcomes. Returns True if the level reached ``quota`` or made "
            "progress toward it; call ``get_quota(cache_level)`` for the resulting quota.")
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
            "get_storage_statistics",
            [](kv::KvCacheManager const& self, int cacheLevel) {
                return callWithGilFastPath(
                    self, [&] { return self.getStorageStatistics(kv::CacheLevel{cacheLevel}).raw(); });
            },
            nb::arg("cache_level") = kv::kHotLevel.value())
        .def("set_gil_fast_path", &kv::KvCacheManager::setGilFastPath, nb::arg("enabled"),
            "Run short calls with the GIL held when the API lock is free (off by default).")
        .def_prop_ro("gil_fast_path", &kv::KvCacheManager::gilFastPath)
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
        .def("get_and_reset_iteration_connector_cached_tokens",
            &kv::KvCacheManager::getAndResetIterationConnectorCachedTokens, nb::call_guard<nb::gil_scoped_release>())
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
        .def("get_and_reset_iteration_connector_reused_blocks",
            [](kv::KvCacheManager& self)
            {
                auto stats = [&]
                {
                    nb::gil_scoped_release release;
                    return self.getAndResetIterationConnectorReusedBlocks();
                }();
                nb::dict result;
                for (auto const& [lifeCycle, numBlocks] : stats)
                {
                    result[nb::cast(lifeCycle.value())] = nb::cast(numBlocks);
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
        .def_prop_ro("num_locality_domains", &kv::KvCacheManager::numLocalityDomains)
        .def("get_mapped_buffer_views", &kv::KvCacheManager::getMappedBufferViews, nb::arg("layer_id"), nb::arg("role"),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("event_manager",
            [](kv::KvCacheManager const& self)
            { return std::dynamic_pointer_cast<kv::EventManager>(self.eventSink()); })
        .def_prop_ro("init_config", [](kv::KvCacheManager const& self) { return self.config(); })
        .def_prop_ro("cache_tier_list", [](kv::KvCacheManager const& self) { return self.cacheTierList().raw(); })
        .def_prop_ro("any_remote_level_failed",
            // A lock-step scheduler stops once any remote level failed on this rank. Lock-free (atomic flags).
            [](kv::KvCacheManager& self) { return self.storage().anyRemoteLevelFailed(); })
        .def_prop_ro("all_buffer_ids", &kv::KvCacheManager::allBufferIds)
        .def_prop_ro("pool_group_descs",
            [](kv::KvCacheManager const& self)
            {
                nb::gil_scoped_release release;
                return self.poolGroupDescs().raw();
            })
        .def(
            "wait_for_sparse_registration",
            [](kv::KvCacheManager const& self, nb::object rangesObj)
            {
                auto const ranges = castSparseRegistrationRanges(rangesObj);
                nb::gil_scoped_release release;
                self.waitForSparseRegistration(ranges);
            },
            nb::arg("ranges"),
            "Wait until each hot-level sparse host (base_address, size_bytes) extent is committed and usable.\n\n"
            "Releases the GIL, acquires the shared API lock, validates active single-domain state and "
            "overflow-safe ownership in current hot-level sparse HostSlotPools, waits through the "
            "commit-unit-rounded tail, and propagates fill exceptions verbatim.")
        .def(
            "host_drop_ring",
            [](kv::KvCacheManager& self, size_t ringBytes)
            {
                kv::HostDropRingInfo info{};
                {
                    // Setup shares the storage with eviction and shutdown, so it takes the exclusive API lock (after
                    // the GIL is released) and runs in the manager's CUDA context.
                    KVCM2_REJECT_IF_POISONED();
                    nb::gil_scoped_release release;
                    kv::CudaContextScope const context(self.cudaContext());
                    TLLM_CHECK_WITH_INFO(context.usable(), "host_drop_ring: the manager's CUDA context is unusable");
                    auto const apiLock = self.lockExclusive();
                    TLLM_CHECK_WITH_INFO(
                        apiLock.owns(), "host_drop_ring cannot be called from inside a KVCacheManager callback");
                    info = self.storage().setUpHostDropRing(ringBytes);
                }
                return nb::make_tuple(info.address, info.slotBytes, info.numSlots, info.kernelCopy);
            },
            nb::arg("ring_bytes"))
        .def(
            "drain_host_drops",
            [](kv::KvCacheManager& self, size_t maxRecords)
            {
                std::vector<kv::HostDropRingRecord> records;
                {
                    nb::gil_scoped_release release;
                    records = self.storage().drainHostDrops(maxRecords);
                }
                // The slots are drained, so only these records can release them: if converting one fails, the
                // slots go back to the ring rather than leave it for good.
                try
                {
                    nb::list items;
                    for (auto const& r : records)
                    {
                        items.append(nb::make_tuple(
                            nb::bytes(r.key.data(), r.key.size()), r.lifeCycle, r.numTokens, r.slot, r.bytes));
                    }
                    return items;
                }
                catch (...)
                {
                    self.storage().returnUndeliveredHostDrops(records);
                    throw;
                }
            },
            nb::arg("max_records") = 4096)
        .def(
            "release_host_drop_slots",
            [](kv::KvCacheManager& self, std::vector<int32_t> const& slots)
            {
                nb::gil_scoped_release release;
                self.storage().releaseHostDropSlots(slots);
            },
            nb::arg("slots"))
        .def("host_drop_stats",
            [](kv::KvCacheManager& self)
            {
                auto& c = self.storage().hostDropStats();
                nb::dict out;
                out["handed"] = c.handed.load();
                out["ring_full"] = c.ringFull.load();
                out["errors"] = c.errors.load();
                return out;
            })
        // The cold-page codec, run against caller-owned memory for a KV connector's store; see
        // KvCacheManager::coldPageCodec() for when it may be called.
        .def(
            "cold_page_bytes",
            [](kv::KvCacheManager& self, int layerGroupId)
            { return self.coldPageCodec().queryColdPageBytes(kv::LayerGroupId{layerGroupId}); },
            nb::arg("layer_group_id"),
            "Bytes of one page of the layer group as the cold-page codec encodes it; 0 for an unknown layer group.")
        .def(
            "cold_page_index_location",
            [](kv::KvCacheManager& self, int layerGroupId)
            { return static_cast<int>(self.coldPageCodec().queryPageIndexLocation(kv::LayerGroupId{layerGroupId})); },
            nb::arg("layer_group_id"),
            "Where encode_cold_pages and decode_cold_pages read the page-index pairs of the layer group: 0 host "
            "memory, 1 device memory, -1 an unknown layer group.")
        .def(
            "encode_cold_pages",
            [](kv::KvCacheManager& self, int layerGroupId, std::uintptr_t dstBase, std::uintptr_t pageIndices,
                std::size_t numPages, std::uintptr_t stream)
            {
                return self.coldPageCodec().encode(kv::LayerGroupId{layerGroupId}, reinterpret_cast<void*>(dstBase),
                    reinterpret_cast<kv::PageIndexPair const*>(pageIndices), numPages,
                    reinterpret_cast<cudaStream_t>(stream));
            },
            nb::arg("layer_group_id"), nb::arg("dst_base"), nb::arg("page_indices"), nb::arg("num_pages"),
            nb::arg("cuda_stream"), nb::call_guard<nb::gil_scoped_release>(),
            "Encode hot pages of the layer group with this manager's cold-page codec into caller-owned memory.\n\n"
            "page_indices addresses num_pages (dst, src) int32 pairs in the memory cold_page_index_location names: src "
            "is a hot page slot, dst a page slot at dst_base, which is GPU-accessible and cold_page_bytes wide per "
            "slot. Work is enqueued on cuda_stream. Returns False for an unknown layer group or a rejected batch. "
            "Touches no cache level of the manager, so it serves storage outside it, such as a KV connector's store.")
        .def(
            "decode_cold_pages",
            [](kv::KvCacheManager& self, int layerGroupId, std::uintptr_t srcBase, std::uintptr_t pageIndices,
                std::size_t numPages, std::uintptr_t stream)
            {
                return self.coldPageCodec().decode(kv::LayerGroupId{layerGroupId},
                    reinterpret_cast<void const*>(srcBase), reinterpret_cast<kv::PageIndexPair const*>(pageIndices),
                    numPages, reinterpret_cast<cudaStream_t>(stream));
            },
            nb::arg("layer_group_id"), nb::arg("src_base"), nb::arg("page_indices"), nb::arg("num_pages"),
            nb::arg("cuda_stream"), nb::call_guard<nb::gil_scoped_release>(),
            "The reverse of encode_cold_pages: decode pages at src_base (src slots) into hot page slots (dst).")
        .def("clamp_max_seq_len_for_mem", &kv::KvCacheManager::clampMaxSeqLenForMem, nb::arg("batch_size"),
            nb::arg("token_num_upper_bound"), nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("allow_seq_rebasing", &kv::KvCacheManager::allowSeqRebasing)
        .def_prop_ro("enable_partial_match", &kv::KvCacheManager::enablePartialMatch)
        .def_prop_ro("enable_partial_commit", &kv::KvCacheManager::enablePartialCommit)
        .def_prop_ro("enable_swa_scratch_reuse", &kv::KvCacheManager::isSwaScratchReuseEnabled)
        .def("max_scratch_slots", &kv::KvCacheManager::maxScratchSlots, nb::arg("max_blocks_per_seq"),
            "The most scratch slots one request can need, over every life cycle and buffer, given the "
            "widest page table a row will get. Zero where nothing can hold scratch.\n\n"
            "Sizes scratch staging. A caller that stages scratch slots itself asks this rather than "
            "deriving it: which blocks can be stale turns on the window, the sinks and the rewind "
            "margin, and a second copy of that reasoning is a second thing to keep right.")
        .def(
            "supports_index_mode",
            [](kv::KvCacheManager const& self, kv::PageIndexMode mode, int layerGroupId) -> nb::object
            {
                auto result = self.supportsIndexMode(mode, kv::LayerGroupId{layerGroupId});
                if (!result.has_value())
                    return nb::none();
                return nb::cast(*result);
            },
            nb::arg("mode"), nb::arg("layer_group_id"),
            "None means it depends on the request. The answer is definitive for every life cycle "
            "that cannot hold scratch slots.")
        .def_prop_ro("commit_min_snapshot", &kv::KvCacheManager::commitMinSnapshot)
        .def_prop_ro("num_layers", &kv::KvCacheManager::numLayers)
        .def_prop_ro("layer_ids", &kv::KvCacheManager::layerIds)
        .def_prop_ro(
            "layer_grouping", [](kv::KvCacheManager const& self) { return self.layerGrouping().raw(); },
            "Deprecated: use buffer_grouping. Partitions uniform layers by lifecycle; raises RuntimeError "
            "if any layer spans several groups. Member order does not describe physical memory order.")
        .def_prop_ro(
            "buffer_grouping", [](kv::KvCacheManager const& self) { return self.bufferGrouping().raw(); },
            "Buffer membership indexed by CacheGroupId. Each buffer appears once; member order is unspecified.")
        .def(
            "get_layer_group_id",
            [](kv::KvCacheManager const& self, kv::LayerId layerId) { return self.getLayerGroupId(layerId).value(); },
            nb::arg("layer_id"),
            "Deprecated: use get_buffer_group_id. Returns a uniform layer's group; raises RuntimeError for a split "
            "layer.")
        .def(
            "get_buffer_group_id",
            [](kv::KvCacheManager const& self, kv::LayerId layerId, kv::DataRole const& role)
            { return self.getBufferGroupId(layerId, role).value(); },
            nb::arg("layer_id"), nb::arg("role"), "CacheGroupId of one buffer of the layer.")
        .def(
            "get_region_group_id",
            [](kv::KvCacheManager const& self, std::string const& name) { return self.getRegionGroupId(name).value(); },
            nb::arg("name"), "CacheGroupId of the region named `name`; raises IndexError for an unknown name.")
        .def(
            "get_sparse_cache_max_units",
            [](kv::KvCacheManager const& self, kv::LayerId layerId)
            { return self.sparseCacheMaxUnits(self.getLayerGroupId(layerId)); },
            nb::arg("layer_id"),
            "Cells a request's sparse cache holds per buffer of this layer, in selection units, "
            "counting both the cached history and everything in flight. The lease follows from "
            "this alone. What it holds above the selection width and "
            "get_sparse_cache_max_in_flight_units is retention.")
        .def(
            "get_sparse_cache_max_in_flight_units",
            [](kv::KvCacheManager const& self, kv::LayerId layerId)
            { return self.sparseCacheMaxInFlightUnits(self.getLayerGroupId(layerId)); },
            nb::arg("layer_id"),
            "Units of this layer a request can have in flight: what sparse_max_in_flight_tokens can "
            "span, since both watermarks round down to units. A layer with include_partial_units "
            "rounds capacity up instead and is accepted only with sparse_max_in_flight_tokens=1, "
            "which spans one unit. Zero when the layer has no sparse fetch path. It is the last "
            "extent of prepare_sparse_write_indices' output.")
        .def(
            "get_sparse_cache_units_per_page",
            [](kv::KvCacheManager const& self, kv::LayerId layerId)
            { return self.sparseCacheUnitsPerPage(self.getLayerGroupId(layerId)); },
            nb::arg("layer_id"),
            "Selection units one page of this layer's buffers holds; one when a unit is a whole page.\n\n"
            "Distinct from PageIndexConverter.expansion, which is how much a buffer's page index space "
            "is stretched by tokens_per_block_override. A sparse buffer does not stretch its index "
            "space, so that stays 1 while this counts the cache's own granularity.")
        .def(
            "get_sparse_cache_buffer_count",
            [](kv::KvCacheManager const& self, kv::LayerId layerId)
            { return self.sparseCacheBufferCount(self.getLayerGroupId(layerId)); },
            nb::arg("layer_id"),
            "Sparse buffers of this layer's life cycle, one per (layer, role), each with its "
            "own cells. A lease is this many runs of get_sparse_cache_max_units cells.")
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
                std::optional<kv::PageIndexMode> indexMode,
                std::optional<kv::HalfOpenRange<kv::BlockOrdinal>> scratchRange,
                std::vector<int> const& scratchSlots) -> std::vector<int>
            {
                return self(baseIndices, indexMode, scratchRange.value_or(kv::HalfOpenRange<kv::BlockOrdinal>{}),
                    kv::Span<int const>{scratchSlots.data(), static_cast<int>(scratchSlots.size())});
            },
            nb::arg("base_indices"), nb::arg("index_mode") = nb::none(), nb::arg("scratch_range") = nb::none(),
            nb::arg("scratch_slots") = std::vector<int>{});

    m.def(
        "gen_multimodal_cache_key_tokens",
        [](int idOffset, nb::bytes multiModalDataDigest, int numTokens, int tokenOffset,
            std::optional<std::string> uuid)
        {
            auto const digestSize = nb::len(multiModalDataDigest);
            if (digestSize != kv::kDIGEST_LEN)
            {
                throw std::invalid_argument("multi_modal_data_digest must have length kDIGEST_LEN");
            }
            auto const* first = reinterpret_cast<uint8_t const*>(multiModalDataDigest.c_str());
            std::vector<uint8_t> digest(first, first + digestSize);
            return tokenList(
                kv::genMultimodalCacheKeyTokens(idOffset, digest, numTokens, tokenOffset, std::move(uuid)));
        },
        nb::arg("id_offset"), nb::arg("multi_modal_data_digest"), nb::arg("num_tokens"), nb::arg("token_offset") = 0,
        nb::arg("uuid") = std::nullopt);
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
