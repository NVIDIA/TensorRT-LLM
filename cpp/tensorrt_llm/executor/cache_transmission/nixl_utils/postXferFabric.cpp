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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/postXferFabric.h"
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace tensorrt_llm::executor::kv_cache
{
namespace
{

constexpr char kMagic[4] = {'P', 'X', 'F', '2'};
constexpr std::uint32_t kVersion = 1U;
constexpr std::uint32_t kMaxChunks = 65536U;
constexpr std::size_t kHandleBytes = sizeof(CUmemFabricHandle);
constexpr std::size_t kMinGran = 2ULL << 20;
constexpr std::uint64_t kMaxCoalesce = 16ULL << 20;
constexpr std::size_t kMaxPoolEvents = 512U;
constexpr int64_t kSpinPolls = 64;
constexpr int64_t kPollUs = 50;
static_assert(kHandleBytes == 64U, "CUmemFabricHandle must be 64 bytes");

struct SerialHeader
{
    char magic[4];
    std::uint32_t version;
    std::int32_t deviceId;
    std::uint32_t numChunks;
};

struct SerialChunk
{
    std::uint64_t remoteBase;
    std::uint64_t size;
    std::uint8_t handle[kHandleBytes];
};

static_assert(sizeof(SerialHeader) == 16U && std::is_trivially_copyable_v<SerialHeader>);
static_assert(sizeof(SerialChunk) == 80U && std::is_trivially_copyable_v<SerialChunk>);

struct MappedChunk
{
    CUdeviceptr addr;
    std::size_t size;
    CUmemGenericAllocationHandle handle;
};

struct MappedRegion
{
    std::uint64_t remoteBase;
    std::uint64_t remoteEnd;
    CUdeviceptr mappedBase;
    std::size_t reservedLen;
    std::vector<MappedChunk> chunks;
};

struct PeerMapping
{
    std::uint32_t deviceId{0};
    std::string rawBlob;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
    std::vector<MappedRegion> regions;
};

std::string cuErrName(CUresult st)
{
    char const* name = nullptr;
    return (cuGetErrorName(st, &name) == CUDA_SUCCESS && name != nullptr) ? name
                                                                          : "CUresult(" + std::to_string(st) + ")";
}

CUmemAllocationProp makeFabricProp(int dev) noexcept
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    return prop;
}

class ScopedCudaContext final
{
public:
    explicit ScopedCudaContext(CUcontext target) noexcept
    {
        if (target == nullptr)
        {
            return;
        }
        if (cuCtxGetCurrent(&mPrev) == CUDA_SUCCESS && mPrev == target)
        {
            mOk = true;
            return;
        }
        mSwitched = (cuCtxSetCurrent(target) == CUDA_SUCCESS);
        mOk = mSwitched;
    }

    ~ScopedCudaContext() noexcept
    {
        if (mSwitched)
        {
            (void) cuCtxSetCurrent(mPrev);
        }
    }

    [[nodiscard]] bool ok() const noexcept
    {
        return mOk;
    }

    ScopedCudaContext(ScopedCudaContext const&) = delete;
    ScopedCudaContext& operator=(ScopedCudaContext const&) = delete;

private:
    CUcontext mPrev{nullptr};
    bool mSwitched{false};
    bool mOk{false};
};

void unmapPeer(PeerMapping& pm) noexcept
{
    for (auto& reg : pm.regions)
    {
        for (auto const& c : reg.chunks)
        {
            cuMemUnmap(c.addr, c.size);
            cuMemRelease(c.handle);
        }
        cuMemAddressFree(reg.mappedBase, reg.reservedLen);
    }
    pm.regions.clear();
    pm.registered.clear();
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> buildMergedRanges(std::vector<VramRegionMeta> const& regs)
{
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    out.reserve(regs.size());
    for (auto const& r : regs)
    {
        if (r.totalLen > 0 && r.totalLen <= std::numeric_limits<std::uint64_t>::max() - r.baseAddr)
        {
            out.emplace_back(r.baseAddr, r.baseAddr + r.totalLen);
        }
    }
    std::sort(out.begin(), out.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
    merged.reserve(out.size());
    for (auto const& iv : out)
    {
        if (!merged.empty() && iv.first <= merged.back().second)
        {
            merged.back().second = std::max(merged.back().second, iv.second);
        }
        else
        {
            merged.push_back(iv);
        }
    }
    return merged;
}

bool mapAddress(PeerMapping const& peer, std::uint64_t dst, std::uint64_t len, std::uint64_t& outMapped,
    std::size_t& outRegionIdx, std::size_t& hintReg, std::size_t& hintMap) noexcept
{
    auto const inIv = [dst, len](auto const& r) { return dst >= r.first && dst < r.second && len <= r.second - dst; };
    bool regOk = hintReg < peer.registered.size() && inIv(peer.registered[hintReg]);
    if (!regOk)
    {
        auto it = std::upper_bound(peer.registered.begin(), peer.registered.end(), dst,
            [](std::uint64_t a, auto const& r) { return a < r.first; });
        if (it == peer.registered.begin())
        {
            return false;
        }
        --it;
        if (!inIv(*it))
        {
            return false;
        }
        hintReg = static_cast<std::size_t>(it - peer.registered.begin());
    }

    auto const inMap = [dst, len](MappedRegion const& r)
    { return dst >= r.remoteBase && dst < r.remoteEnd && len <= r.remoteEnd - dst; };
    std::size_t idx = hintMap;
    if (!(idx < peer.regions.size() && inMap(peer.regions[idx])))
    {
        auto it = std::upper_bound(peer.regions.begin(), peer.regions.end(), dst,
            [](std::uint64_t a, MappedRegion const& r) { return a < r.remoteBase; });
        if (it == peer.regions.begin())
        {
            return false;
        }
        --it;
        if (!inMap(*it))
        {
            return false;
        }
        idx = static_cast<std::size_t>(it - peer.regions.begin());
        hintMap = idx;
    }
    auto const& mr = peer.regions[idx];
    outMapped = static_cast<std::uint64_t>(mr.mappedBase) + (dst - mr.remoteBase);
    outRegionIdx = idx;
    return true;
}

std::uint64_t findLocalRegionKey(VramRegionMap const& localRegions, std::uint64_t addr, std::uint64_t len,
    std::uint64_t& hintBase, std::uint64_t& hintEnd) noexcept
{
    if (hintBase != 0 && addr >= hintBase && addr < hintEnd && len <= hintEnd - addr)
    {
        return hintBase;
    }
    auto it = localRegions.upper_bound(addr);
    if (it == localRegions.begin())
    {
        return 0;
    }
    --it;
    std::uint64_t const base = it->first;
    std::uint64_t const regLen = it->second.totalLen;
    if (regLen == 0 || regLen > std::numeric_limits<std::uint64_t>::max() - base)
    {
        return 0;
    }
    std::uint64_t const end = base + regLen;
    if (addr >= base && addr < end && len <= end - addr)
    {
        hintBase = base;
        hintEnd = end;
        return base;
    }
    return 0;
}

CUresult launchBatchCopy(CUdeviceptr* dsts, CUdeviceptr* srcs, std::size_t* sizes, std::size_t count, CUstream stream)
{
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12080)
    CUmemcpyAttributes attr{};
    attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    attr.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    std::size_t attrIdx = 0;
#if CUDA_VERSION >= 13000
    return cuMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &attrIdx, 1U, stream);
#else
    std::size_t failIdx = 0;
    return cuMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &attrIdx, 1U, &failIdx, stream);
#endif
#else
    (void) dsts;
    (void) srcs;
    (void) sizes;
    (void) count;
    (void) stream;
    return CUDA_ERROR_NOT_SUPPORTED;
#endif
}

class SettledFabricStatus final : public TransferStatus
{
public:
    SettledFabricStatus(TransferState state, std::string err = {},
        std::weak_ptr<PostXferFabricTransport> transport = {}, bool provenQuiescent = true)
        : mState(state)
        , mErr(std::move(err))
        , mTransport(std::move(transport))
        , mProvenQuiescent(provenQuiescent)
    {
    }

    [[nodiscard]] bool isCompleted() const override
    {
        return mState == TransferState::kSUCCESS;
    }

    [[nodiscard]] TransferState wait(int64_t = -1) const override
    {
        return mState;
    }

    [[nodiscard]] bool release() override
    {
        if (mProvenQuiescent)
        {
            return true;
        }
        auto t = mTransport.lock();
        if (!t || t->isShutdown() || t->tryDrainCopyStream())
        {
            mProvenQuiescent = true;
            return true;
        }
        return false;
    }

    [[nodiscard]] std::string getLastStatusStr() const override
    {
        return mErr;
    }

private:
    TransferState mState;
    std::string mErr;
    std::weak_ptr<PostXferFabricTransport> mTransport;
    bool mProvenQuiescent{true};
};

class PostXferFabricStatus final : public TransferStatus
{
public:
    explicit PostXferFabricStatus(std::weak_ptr<PostXferFabricTransport> transport)
        : mTransport(std::move(transport))
    {
    }

    void arm(CUevent event) noexcept
    {
        mEvent = event;
    }

    ~PostXferFabricStatus() noexcept override
    {
        try
        {
            if (auto t = mEvent != nullptr ? mTransport.lock() : nullptr)
            {
                if (mEventCompleted || t->isShutdown() || t->queryEvent(mEvent) == CUDA_SUCCESS)
                {
                    t->returnEvent(mEvent);
                }
                else
                {
                    TLLM_LOG_WARNING(
                        "PostXferFabricStatus destroyed before copy completion was confirmed; retiring event");
                    t->retireInFlightEvent(mEvent);
                }
            }
        }
        catch (...)
        {
        }
        mEvent = nullptr;
    }

    [[nodiscard]] bool isCompleted() const override
    {
        return wait(0) == TransferState::kSUCCESS;
    }

    [[nodiscard]] TransferState wait(int64_t timeoutMs = -1) const override
    {
        auto poll = [this]()
        {
            std::lock_guard<std::mutex> lock(mMutex);
            return pollLocked();
        };
        TransferState state = poll();
        if (state != TransferState::kIN_PROGRESS || timeoutMs == 0)
        {
            return state;
        }
        auto const start = std::chrono::steady_clock::now();
        bool const bounded = timeoutMs > 0;
        for (int64_t polls = 0; state == TransferState::kIN_PROGRESS; ++polls, state = poll())
        {
            auto const elapsedUs
                = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
                      .count();
            if (bounded && elapsedUs / 1000 >= timeoutMs)
            {
                return TransferState::kIN_PROGRESS;
            }
            if (polls < kSpinPolls)
            {
                std::this_thread::yield();
            }
            else
            {
                int64_t sleepUs = kPollUs;
                if (bounded)
                {
                    int64_t const remMs = timeoutMs - elapsedUs / 1000;
                    if (remMs <= 1)
                    {
                        sleepUs = std::max<int64_t>(1, remMs * 1000 - (elapsedUs % 1000));
                    }
                    sleepUs = std::min(sleepUs, kPollUs);
                }
                std::this_thread::sleep_for(std::chrono::microseconds(sleepUs));
            }
        }
        return state;
    }

    [[nodiscard]] bool release() override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mEvent == nullptr)
        {
            return mEventCompleted || mState == TransferState::kSUCCESS;
        }
        if (pollLocked() == TransferState::kIN_PROGRESS)
        {
            return false;
        }
        auto t = mTransport.lock();
        if (!mEventCompleted && t && !t->isShutdown())
        {
            // CUDA query failed without proving DMA completion: retire event without recycling
            // and return false so callers do not prematurely reuse in-flight buffers.
            t->retireInFlightEvent(mEvent);
            mEvent = nullptr;
            return false;
        }
        if (t)
        {
            t->returnEvent(mEvent);
        }
        mEvent = nullptr;
        return true;
    }

    [[nodiscard]] std::string getLastStatusStr() const override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return mErrorStr;
    }

private:
    [[nodiscard]] TransferState pollLocked() const
    {
        if (mState != TransferState::kIN_PROGRESS)
        {
            return mState;
        }
        auto t = mTransport.lock();
        if (mEvent == nullptr || !t || t->isShutdown())
        {
            mErrorStr = "postxfer fabric transport unavailable";
            mState = TransferState::kFAILURE;
            return mState;
        }
        CUresult const st = t->queryEvent(mEvent);
        if (st == CUDA_SUCCESS)
        {
            mEventCompleted = true;
            mState = TransferState::kSUCCESS;
        }
        else if (st != CUDA_ERROR_NOT_READY)
        {
            mErrorStr = "cuEventQuery failed: " + cuErrName(st);
            mState = TransferState::kFAILURE;
        }
        return mState;
    }

    std::weak_ptr<PostXferFabricTransport> mTransport;
    CUevent mEvent{nullptr};
    mutable std::mutex mMutex;
    mutable std::string mErrorStr;
    mutable TransferState mState{TransferState::kIN_PROGRESS};
    mutable bool mEventCompleted{false};
};

} // namespace

struct PostXferFabricTransport::PeerTable
{
    std::unordered_map<std::string, PeerMapping> map;
};

bool PostXferFabricTransport::probeFabricSupport(int deviceId, std::string& failureReason)
{
#if !(defined(CUDA_VERSION) && (CUDA_VERSION >= 12080))
    failureReason = "CUDA toolkit < 12.8 lacks cuMemcpyBatchAsync";
    return false;
#else
    auto fail = [&](char const* op, CUresult st)
    {
        failureReason = std::string(op) + " failed: " + cuErrName(st);
        return false;
    };
    CUresult st = cuInit(0);
    if (st != CUDA_SUCCESS)
    {
        return fail("cuInit", st);
    }
    int drvVer = 0;
    st = cuDriverGetVersion(&drvVer);
    if (st != CUDA_SUCCESS || drvVer < 12080)
    {
        failureReason = "CUDA driver < 12.8 (" + std::to_string(drvVer) + ") lacks cuMemcpyBatchAsync";
        return false;
    }
    CUdevice cuDev = 0;
    st = cuDeviceGet(&cuDev, deviceId);
    if (st != CUDA_SUCCESS)
    {
        return fail("cuDeviceGet", st);
    }
    int supported = 0;
    st = cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cuDev);
    if (st != CUDA_SUCCESS || supported == 0)
    {
        return fail(
            "CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED", st == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : st);
    }
    auto const prop = makeFabricProp(deviceId);
    std::size_t gran = 0;
    st = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (st != CUDA_SUCCESS || gran == 0)
    {
        return fail("cuMemGetAllocationGranularity(FABRIC)", st == CUDA_SUCCESS ? CUDA_ERROR_INVALID_VALUE : st);
    }
    CUmemGenericAllocationHandle handle = 0;
    st = cuMemCreate(&handle, gran, &prop, 0);
    if (st != CUDA_SUCCESS)
    {
        return fail("cuMemCreate(FABRIC)", st);
    }
    CUmemFabricHandle fh{};
    CUmemGenericAllocationHandle imported = 0;
    st = cuMemExportToShareableHandle(&fh, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    char const* op = "cuMemExportToShareableHandle(FABRIC)";
    if (st == CUDA_SUCCESS)
    {
        op = "cuMemImportFromShareableHandle(FABRIC)";
        st = cuMemImportFromShareableHandle(&imported, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
        if (st == CUDA_SUCCESS)
        {
            cuMemRelease(imported);
        }
    }
    cuMemRelease(handle);
    return st == CUDA_SUCCESS ? true : fail(op, st);
#endif
}

std::shared_ptr<PostXferFabricTransport> PostXferFabricTransport::tryCreate(std::string agentName, int deviceId)
{
    std::string reason;
    if (!probeFabricSupport(deviceId, reason))
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric D2D unavailable on device %d (%s); NIXL fallback",
            agentName.c_str(), deviceId, reason.c_str());
        return nullptr;
    }
    CUdevice cuDev = 0;
    CUcontext primaryCtx = nullptr;
    CUstream stream = nullptr;
    CUresult st = cuDeviceGet(&cuDev, deviceId);
    if (st == CUDA_SUCCESS)
    {
        st = cuDevicePrimaryCtxRetain(&primaryCtx, cuDev);
    }
    if (st != CUDA_SUCCESS || primaryCtx == nullptr)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric D2D primary ctx retain failed (%s); NIXL fallback",
            agentName.c_str(), cuErrName(st).c_str());
        return nullptr;
    }
    {
        ScopedCudaContext ctxScope(primaryCtx);
        st = ctxScope.ok() ? cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) : CUDA_ERROR_INVALID_CONTEXT;
    }
    if (st != CUDA_SUCCESS || stream == nullptr)
    {
        cuDevicePrimaryCtxRelease(cuDev);
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric D2D stream create failed (%s); NIXL fallback",
            agentName.c_str(), cuErrName(st).c_str());
        return nullptr;
    }
    TLLM_LOG_INFO("NixlTransferAgent(%s): 0-SM PostXfer Fabric D2D enabled on device %d (cuMemcpyBatchAsync)",
        agentName.c_str(), deviceId);
    return std::shared_ptr<PostXferFabricTransport>(
        new PostXferFabricTransport(std::move(agentName), deviceId, cuDev, primaryCtx, stream));
}

PostXferFabricTransport::PostXferFabricTransport(
    std::string agentName, int deviceId, CUdevice cuDevice, CUcontext cuContext, CUstream copyStream)
    : mAgentName(std::move(agentName))
    , mDeviceId(deviceId)
    , mCuDevice(cuDevice)
    , mCuContext(cuContext)
    , mCopyStream(copyStream)
    , mPeers(std::make_unique<PeerTable>())
{
    mFreeEvents.reserve(kMaxPoolEvents);
    mPendingReapEvents.reserve(kMaxPoolEvents);
}

PostXferFabricTransport::~PostXferFabricTransport() noexcept
{
    shutdown();
}

void PostXferFabricTransport::erasePeerLocked(std::string const& peerName) noexcept
{
    auto it = mPeers->map.find(peerName);
    if (it == mPeers->map.end())
    {
        return;
    }
    ScopedCudaContext ctxScope(mCuContext);
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        if (mCopyStream != nullptr)
        {
            (void) cuStreamSynchronize(mCopyStream);
        }
        reapRetiredEventsLocked();
    }
    unmapPeer(it->second);
    mPeers->map.erase(it);
}

void PostXferFabricTransport::recycleEventLocked(CUevent event) noexcept
{
    if (mFreeEvents.size() < kMaxPoolEvents)
    {
        mFreeEvents.push_back(event);
        return;
    }
    if (auto it = std::find(mAllEvents.begin(), mAllEvents.end(), event); it != mAllEvents.end())
    {
        mAllEvents.erase(it);
    }
    (void) cuEventDestroy(event);
}

void PostXferFabricTransport::reapRetiredEventsLocked() noexcept
{
    std::size_t writeIdx = 0;
    for (std::size_t i = 0; i < mPendingReapEvents.size(); ++i)
    {
        CUevent const ev = mPendingReapEvents[i];
        if (cuEventQuery(ev) == CUDA_ERROR_NOT_READY)
        {
            mPendingReapEvents[writeIdx++] = ev;
        }
        else
        {
            recycleEventLocked(ev);
        }
    }
    mPendingReapEvents.resize(writeIdx);
}

void PostXferFabricTransport::shutdown() noexcept
{
    std::unique_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.exchange(true, std::memory_order_acq_rel))
    {
        return;
    }
    {
        ScopedCudaContext ctxScope(mCuContext);
        {
            std::lock_guard<std::mutex> streamLock(mStreamMutex);
            if (mCopyStream != nullptr)
            {
                (void) cuStreamSynchronize(mCopyStream);
            }
            for (CUevent ev : mAllEvents)
            {
                (void) cuEventDestroy(ev);
            }
            mAllEvents.clear();
            mFreeEvents.clear();
            mPendingReapEvents.clear();
        }
        for (auto& [_, pm] : mPeers->map)
        {
            unmapPeer(pm);
        }
        mPeers->map.clear();
        if (mCopyStream != nullptr)
        {
            (void) cuStreamDestroy(mCopyStream);
            mCopyStream = nullptr;
        }
    }
    if (mCuContext != nullptr)
    {
        (void) cuDevicePrimaryCtxRelease(mCuDevice);
        mCuContext = nullptr;
    }
}

std::string PostXferFabricTransport::exportLocalRegions(VramRegionMap const& localRegions)
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire) || localRegions.empty())
    {
        return {};
    }
    ScopedCudaContext ctxScope(mCuContext);
    std::map<std::uint64_t, SerialChunk> chunks;
    for (auto const& [basePtr, info] : localRegions)
    {
        if (basePtr == 0 || info.totalLen == 0 || info.totalLen > std::numeric_limits<std::uint64_t>::max() - basePtr)
        {
            continue;
        }
        int ptrDev = -1;
        if (cuPointerGetAttribute(&ptrDev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, static_cast<CUdeviceptr>(basePtr))
                != CUDA_SUCCESS
            || ptrDev != mDeviceId)
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): skipping non-local VRAM region (ptrDev=%d != %d) from PostXfer Fabric export",
                mAgentName.c_str(), ptrDev, mDeviceId);
            continue;
        }
        std::vector<SerialChunk> regionChunks;
        bool regionOk = true;
        for (std::uint64_t cur = basePtr, end = basePtr + info.totalLen; cur < end;)
        {
            CUdeviceptr cbase = 0;
            std::size_t csize = 0;
            CUresult st = cuMemGetAddressRange(&cbase, &csize, static_cast<CUdeviceptr>(cur));
            if (st != CUDA_SUCCESS || csize == 0 || cbase > cur || (cur - cbase) >= csize
                || csize > std::numeric_limits<std::uint64_t>::max() - cbase)
            {
                TLLM_LOG_WARNING("NixlTransferAgent(%s): skipping VRAM region (cuMemGetAddressRange failed: %s)",
                    mAgentName.c_str(), cuErrName(st).c_str());
                regionOk = false;
                break;
            }
            if (chunks.find(cbase) == chunks.end())
            {
                CUmemGenericAllocationHandle h = 0;
                CUmemFabricHandle fh{};
                st = cuMemRetainAllocationHandle(&h, reinterpret_cast<void*>(cbase));
                if (st == CUDA_SUCCESS)
                {
                    st = cuMemExportToShareableHandle(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0);
                    cuMemRelease(h);
                }
                if (st != CUDA_SUCCESS)
                {
                    TLLM_LOG_WARNING(
                        "NixlTransferAgent(%s): skipping non-fabric VRAM region (%s); NIXL fallback for that region",
                        mAgentName.c_str(), cuErrName(st).c_str());
                    regionOk = false;
                    break;
                }
                SerialChunk sc{cbase, csize, {}};
                std::memcpy(sc.handle, &fh, kHandleBytes);
                regionChunks.push_back(sc);
            }
            cur = static_cast<std::uint64_t>(cbase) + csize;
        }
        if (regionOk)
        {
            for (auto const& sc : regionChunks)
            {
                chunks.emplace(sc.remoteBase, sc);
            }
        }
    }
    if (chunks.empty())
    {
        return {};
    }
    if (chunks.size() > kMaxChunks)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric export skipped (%zu chunks > max %u); NIXL fallback",
            mAgentName.c_str(), chunks.size(), kMaxChunks);
        return {};
    }
    std::string out(sizeof(SerialHeader) + chunks.size() * sizeof(SerialChunk), '\0');
    SerialHeader hdr{
        {kMagic[0], kMagic[1], kMagic[2], kMagic[3]}, kVersion, mDeviceId, static_cast<std::uint32_t>(chunks.size())};
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    char* p = out.data() + sizeof(hdr);
    for (auto const& [_, sc] : chunks)
    {
        std::memcpy(p, &sc, sizeof(sc));
        p += sizeof(sc);
    }
    return out;
}

bool PostXferFabricTransport::importRemoteRegions(
    std::string const& peerName, std::string const& blob, std::vector<VramRegionMeta> const& registeredRegions)
{
    std::unique_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire))
    {
        return false;
    }
    auto mergedReg = buildMergedRanges(registeredRegions);
    SerialHeader hdr{};
    bool valid = blob.size() >= sizeof(hdr) && !mergedReg.empty();
    if (valid)
    {
        std::memcpy(&hdr, blob.data(), sizeof(hdr));
        valid = std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) == 0 && hdr.version == kVersion && hdr.deviceId >= 0
            && hdr.numChunks > 0 && hdr.numChunks <= kMaxChunks
            && blob.size() == sizeof(hdr) + static_cast<std::size_t>(hdr.numChunks) * sizeof(SerialChunk);
    }
    std::vector<SerialChunk> chunks;
    if (valid)
    {
        chunks.resize(hdr.numChunks);
        std::memcpy(chunks.data(), blob.data() + sizeof(hdr), chunks.size() * sizeof(SerialChunk));
        for (std::size_t i = 0; i < chunks.size(); ++i)
        {
            valid = valid && chunks[i].size > 0
                && chunks[i].size <= std::numeric_limits<std::uint64_t>::max() - chunks[i].remoteBase
                && (i == 0 || chunks[i].remoteBase >= chunks[i - 1].remoteBase + chunks[i - 1].size);
        }
    }
    if (!valid)
    {
        if (!blob.empty())
        {
            TLLM_LOG_WARNING("NixlTransferAgent(%s): ignoring malformed PostXfer Fabric metadata from peer %s",
                mAgentName.c_str(), peerName.c_str());
        }
        erasePeerLocked(peerName);
        return false;
    }
    if (auto it = mPeers->map.find(peerName);
        it != mPeers->map.end() && it->second.rawBlob == blob && it->second.registered == mergedReg)
    {
        return true;
    }

    erasePeerLocked(peerName);
    ScopedCudaContext ctxScope(mCuContext);
    if (!ctxScope.ok())
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric context bind failed while importing peer %s",
            mAgentName.c_str(), peerName.c_str());
        return false;
    }
    auto const gprop = makeFabricProp(mDeviceId);
    std::size_t gran = kMinGran;
    std::size_t qGran = 0;
    if (cuMemGetAllocationGranularity(&qGran, &gprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && qGran > 0)
    {
        gran = std::max(gran, qGran);
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = mDeviceId;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    PeerMapping pm;
    pm.deviceId = static_cast<std::uint32_t>(hdr.deviceId);
    pm.rawBlob = blob;
    pm.registered = std::move(mergedReg);
    bool ok = true;
    for (std::size_t i = 0; ok && i < chunks.size();)
    {
        std::size_t j = i + 1;
        std::uint64_t spanEnd = chunks[i].remoteBase + chunks[i].size;
        if (chunks[i].size % gran != 0)
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): PostXfer Fabric chunk from peer %s unaligned (size=%llu, gran=%zu); NIXL "
                "fallback",
                mAgentName.c_str(), peerName.c_str(), static_cast<unsigned long long>(chunks[i].size), gran);
            ok = false;
            break;
        }
        while (j < chunks.size() && chunks[j].remoteBase == spanEnd)
        {
            if (chunks[j].size % gran != 0)
            {
                TLLM_LOG_WARNING(
                    "NixlTransferAgent(%s): PostXfer Fabric chunk from peer %s unaligned (size=%llu, gran=%zu); NIXL "
                    "fallback",
                    mAgentName.c_str(), peerName.c_str(), static_cast<unsigned long long>(chunks[j].size), gran);
                ok = false;
                break;
            }
            spanEnd += chunks[j++].size;
        }
        if (!ok)
        {
            break;
        }
        std::size_t const totalLen = static_cast<std::size_t>(spanEnd - chunks[i].remoteBase);
        CUdeviceptr va = 0;
        CUresult const resSt = cuMemAddressReserve(&va, totalLen, gran, 0, 0);
        if (resSt != CUDA_SUCCESS)
        {
            TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric cuMemAddressReserve for peer %s failed (%s)",
                mAgentName.c_str(), peerName.c_str(), cuErrName(resSt).c_str());
            ok = false;
            break;
        }
        pm.regions.push_back(MappedRegion{chunks[i].remoteBase, spanEnd, va, totalLen, {}});
        auto& mr = pm.regions.back();
        mr.chunks.reserve(j - i);
        for (std::size_t k = i; k < j; ++k)
        {
            CUmemFabricHandle fh{};
            std::memcpy(&fh, chunks[k].handle, kHandleBytes);
            CUmemGenericAllocationHandle h = 0;
            CUresult const impSt = cuMemImportFromShareableHandle(&h, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
            if (impSt != CUDA_SUCCESS)
            {
                TLLM_LOG_WARNING(
                    "NixlTransferAgent(%s): PostXfer Fabric import from peer %s failed (%s); NIXL fallback",
                    mAgentName.c_str(), peerName.c_str(), cuErrName(impSt).c_str());
                ok = false;
                break;
            }
            CUdeviceptr const chunkVa = va + static_cast<std::size_t>(chunks[k].remoteBase - mr.remoteBase);
            std::size_t const chunkLen = static_cast<std::size_t>(chunks[k].size);
            CUresult const mapSt = cuMemMap(chunkVa, chunkLen, 0, h, 0);
            if (mapSt != CUDA_SUCCESS)
            {
                cuMemRelease(h);
                TLLM_LOG_WARNING(
                    "NixlTransferAgent(%s): PostXfer Fabric cuMemMap for peer %s failed (%s); NIXL fallback",
                    mAgentName.c_str(), peerName.c_str(), cuErrName(mapSt).c_str());
                ok = false;
                break;
            }
            mr.chunks.push_back(MappedChunk{chunkVa, chunkLen, h});
        }
        if (ok)
        {
            CUresult const accSt = cuMemSetAccess(va, totalLen, &access, 1);
            if (accSt != CUDA_SUCCESS)
            {
                TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric cuMemSetAccess for peer %s failed (%s)",
                    mAgentName.c_str(), peerName.c_str(), cuErrName(accSt).c_str());
                ok = false;
            }
        }
        i = j;
    }
    if (!ok)
    {
        unmapPeer(pm);
        return false;
    }
    mPeers->map[peerName] = std::move(pm);
    TLLM_LOG_INFO("NixlTransferAgent(%s): imported PostXfer Fabric regions for peer %s (%zu chunks, remote dev %d)",
        mAgentName.c_str(), peerName.c_str(), chunks.size(), hdr.deviceId);
    return true;
}

void PostXferFabricTransport::forgetPeer(std::string const& peerName)
{
    std::unique_lock<std::shared_mutex> lock(mStateMutex);
    if (!mShutdown.load(std::memory_order_acquire))
    {
        erasePeerLocked(peerName);
    }
}

bool PostXferFabricTransport::hasPeer(std::string const& peerName) const
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    return !mShutdown.load(std::memory_order_acquire) && mPeers->map.find(peerName) != mPeers->map.end();
}

std::unique_ptr<TransferStatus> PostXferFabricTransport::trySubmitWrite(std::string const& peerName,
    TransferDescs const& srcDescs, TransferDescs const& dstDescs, VramRegionMap const& localRegions)
{
    auto fallback = [&]() -> std::unique_ptr<TransferStatus>
    {
        mFallbackCount.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    };
    auto const& srcVec = srcDescs.getDescs();
    auto const& dstVec = dstDescs.getDescs();
    std::size_t const n = srcVec.size();
    if (srcDescs.getType() != MemoryType::kVRAM || dstDescs.getType() != MemoryType::kVRAM || n == 0
        || dstVec.size() != n)
    {
        return fallback();
    }
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire))
    {
        return nullptr;
    }
    auto const peerIt = mPeers->map.find(peerName);
    if (peerIt == mPeers->map.end())
    {
        return fallback();
    }
    auto const& peer = peerIt->second;

    thread_local std::vector<CUdeviceptr> tSrcs;
    thread_local std::vector<CUdeviceptr> tDsts;
    thread_local std::vector<std::size_t> tSizes;
    tSrcs.clear();
    tDsts.clear();
    tSizes.clear();
    tSrcs.reserve(n);
    tDsts.reserve(n);
    tSizes.reserve(n);

    std::uint64_t totalBytes = 0;
    std::size_t hintReg = 0;
    std::size_t hintMap = 0;
    std::uint64_t srcHintBase = 0;
    std::uint64_t srcHintEnd = 0;
    std::size_t prevDstRegIdx = std::numeric_limits<std::size_t>::max();
    std::uint64_t prevSrcRegKey = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        std::uint64_t const sAddr = srcVec[i].getAddr();
        std::uint64_t const dAddr = dstVec[i].getAddr();
        std::uint64_t const sz = srcVec[i].getLen();
        if (sz != dstVec[i].getLen() || srcVec[i].getDeviceId() != static_cast<std::uint32_t>(mDeviceId)
            || dstVec[i].getDeviceId() != peer.deviceId)
        {
            return fallback();
        }
        std::uint64_t const srcRegKey = findLocalRegionKey(localRegions, sAddr, sz, srcHintBase, srcHintEnd);
        std::uint64_t mappedDst = 0;
        std::size_t dstRegIdx = 0;
        if (srcRegKey == 0 || !mapAddress(peer, dAddr, sz, mappedDst, dstRegIdx, hintReg, hintMap))
        {
            return fallback();
        }
        if (sz == 0)
        {
            continue;
        }
        totalBytes += sz;
        if (!tSizes.empty() && srcRegKey == prevSrcRegKey && dstRegIdx == prevDstRegIdx
            && static_cast<std::uint64_t>(tSrcs.back()) + tSizes.back() == sAddr
            && static_cast<std::uint64_t>(tDsts.back()) + tSizes.back() == mappedDst && sz <= kMaxCoalesce
            && tSizes.back() <= kMaxCoalesce - sz)
        {
            tSizes.back() += static_cast<std::size_t>(sz);
            continue;
        }
        tSrcs.push_back(static_cast<CUdeviceptr>(sAddr));
        tDsts.push_back(static_cast<CUdeviceptr>(mappedDst));
        tSizes.push_back(static_cast<std::size_t>(sz));
        prevSrcRegKey = srcRegKey;
        prevDstRegIdx = dstRegIdx;
    }

    // Allocate status before enqueue so an allocation failure cannot orphan an enqueued DMA.
    auto status = std::make_unique<PostXferFabricStatus>(weak_from_this());
    CUevent ev = nullptr;
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        ScopedCudaContext ctxScope(mCuContext);
        if (!ctxScope.ok())
        {
            return fallback();
        }
        if (!mPendingReapEvents.empty())
        {
            reapRetiredEventsLocked();
        }
        if (!mFreeEvents.empty())
        {
            ev = mFreeEvents.back();
            mFreeEvents.pop_back();
        }
        else if (cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS || ev == nullptr)
        {
            return fallback();
        }
        else
        {
            mAllEvents.push_back(ev);
        }
        CUresult const copySt = tSizes.empty()
            ? CUDA_SUCCESS
            : launchBatchCopy(tDsts.data(), tSrcs.data(), tSizes.data(), tSizes.size(), mCopyStream);
        if (copySt != CUDA_SUCCESS)
        {
            recycleEventLocked(ev);
            TLLM_LOG_WARNING("NixlTransferAgent(%s): cuMemcpyBatchAsync to peer %s failed (%s); NIXL fallback",
                mAgentName.c_str(), peerName.c_str(), cuErrName(copySt).c_str());
            return fallback();
        }
        CUresult const recSt = cuEventRecord(ev, mCopyStream);
        if (recSt != CUDA_SUCCESS)
        {
            // Batch copy is already enqueued on mCopyStream; never fall back to a second concurrent NIXL write.
            recycleEventLocked(ev);
            TLLM_LOG_WARNING("NixlTransferAgent(%s): cuEventRecord failed (%s); synchronizing copy stream",
                mAgentName.c_str(), cuErrName(recSt).c_str());
            CUresult const syncSt = cuStreamSynchronize(mCopyStream);
            mSubmitCount.fetch_add(1, std::memory_order_relaxed);
            mTotalBytes.fetch_add(totalBytes, std::memory_order_relaxed);
            if (syncSt == CUDA_SUCCESS)
            {
                return std::make_unique<SettledFabricStatus>(TransferState::kSUCCESS);
            }
            return std::make_unique<SettledFabricStatus>(TransferState::kFAILURE,
                "cuStreamSynchronize after cuEventRecord failure: " + cuErrName(syncSt), weak_from_this(), false);
        }
    }
    status->arm(ev);
    mSubmitCount.fetch_add(1, std::memory_order_relaxed);
    mTotalBytes.fetch_add(totalBytes, std::memory_order_relaxed);
    return status;
}

std::uint64_t PostXferFabricTransport::getSubmitCount() const noexcept
{
    return mSubmitCount.load(std::memory_order_relaxed);
}

std::uint64_t PostXferFabricTransport::getFallbackCount() const noexcept
{
    return mFallbackCount.load(std::memory_order_relaxed);
}

std::uint64_t PostXferFabricTransport::getTotalBytes() const noexcept
{
    return mTotalBytes.load(std::memory_order_relaxed);
}

void PostXferFabricTransport::recordFallback() noexcept
{
    mFallbackCount.fetch_add(1, std::memory_order_relaxed);
}

bool PostXferFabricTransport::isShutdown() const noexcept
{
    return mShutdown.load(std::memory_order_acquire);
}

CUresult PostXferFabricTransport::queryEvent(CUevent event) const noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire) || event == nullptr)
    {
        return CUDA_ERROR_DEINITIALIZED;
    }
    ScopedCudaContext ctxScope(mCuContext);
    if (!ctxScope.ok())
    {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    return cuEventQuery(event);
}

void PostXferFabricTransport::returnEvent(CUevent event) noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire) || event == nullptr)
    {
        return;
    }
    std::lock_guard<std::mutex> streamLock(mStreamMutex);
    ScopedCudaContext ctxScope(mCuContext);
    recycleEventLocked(event);
    if (ctxScope.ok() && !mPendingReapEvents.empty())
    {
        reapRetiredEventsLocked();
    }
}

void PostXferFabricTransport::retireInFlightEvent(CUevent event) noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire) || event == nullptr)
    {
        return;
    }
    std::lock_guard<std::mutex> streamLock(mStreamMutex);
    if (mPendingReapEvents.size() >= kMaxPoolEvents)
    {
        ScopedCudaContext ctxScope(mCuContext);
        if (ctxScope.ok())
        {
            reapRetiredEventsLocked();
        }
    }
    try
    {
        mPendingReapEvents.push_back(event);
    }
    catch (...)
    {
        // Still tracked in mAllEvents so shutdown() drains mCopyStream and destroys it.
    }
}

bool PostXferFabricTransport::tryDrainCopyStream() noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire))
    {
        return true;
    }
    std::lock_guard<std::mutex> streamLock(mStreamMutex);
    ScopedCudaContext ctxScope(mCuContext);
    if (!ctxScope.ok() || mCopyStream == nullptr)
    {
        return false;
    }
    if (cuStreamSynchronize(mCopyStream) != CUDA_SUCCESS)
    {
        return false;
    }
    reapRetiredEventsLocked();
    return true;
}

} // namespace tensorrt_llm::executor::kv_cache
