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
#include <deque>
#include <limits>
#include <map>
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
constexpr int kMinDriverVersion = 13000;
constexpr int64_t kSpinPolls = 64;
constexpr int64_t kPollUs = 50;
constexpr int64_t kDetachedReapIntervalMs = 10;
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

enum class StatusFailureKind : std::uint8_t
{
    kNone,
    kTransportUnavailable,
    kEventQueryFailed,
    kBatchSyncFailed,
    kRecordSyncFailed,
};

CudaDriverOps const* resolveOps(CudaDriverOps const* ops) noexcept
{
    return ops != nullptr ? ops : &CudaDriverOps::realOps();
}

std::string cuErrName(CudaDriverOps const* ops, CUresult st)
{
    char const* name = nullptr;
    if (ops != nullptr && ops->getErrorName != nullptr && ops->getErrorName(st, &name) == CUDA_SUCCESS
        && name != nullptr)
    {
        return name;
    }
    return "CUresult(" + std::to_string(st) + ")";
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

CUresult realLaunchBatchCopy(
    CUdeviceptr* dsts, CUdeviceptr* srcs, std::size_t* sizes, std::size_t count, CUstream stream)
{
    CUmemcpyAttributes attr{};
    attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    attr.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    std::size_t attrIdx = 0;
    return cuMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &attrIdx, 1U, stream);
}

class ScopedCudaContext final
{
public:
    ScopedCudaContext(CudaDriverOps const* ops, CUcontext target) noexcept
        : mOps(ops)
    {
        if (mOps == nullptr || target == nullptr)
        {
            return;
        }
        if (mOps->ctxGetCurrent(&mPrev) == CUDA_SUCCESS && mPrev == target)
        {
            mOk = true;
            return;
        }
        mSwitched = (mOps->ctxSetCurrent(target) == CUDA_SUCCESS);
        mOk = mSwitched;
    }

    ~ScopedCudaContext() noexcept
    {
        if (mSwitched && mOps != nullptr)
        {
            (void) mOps->ctxSetCurrent(mPrev);
        }
    }

    [[nodiscard]] bool ok() const noexcept
    {
        return mOk;
    }

    ScopedCudaContext(ScopedCudaContext const&) = delete;
    ScopedCudaContext& operator=(ScopedCudaContext const&) = delete;

private:
    CudaDriverOps const* mOps{nullptr};
    CUcontext mPrev{nullptr};
    bool mSwitched{false};
    bool mOk{false};
};

void unmapPeer(CudaDriverOps const* ops, PeerMapping& pm) noexcept
{
    for (auto& reg : pm.regions)
    {
        for (auto const& c : reg.chunks)
        {
            (void) ops->memUnmap(c.addr, c.size);
            (void) ops->memRelease(c.handle);
        }
        if (reg.mappedBase != 0 && reg.reservedLen > 0)
        {
            (void) ops->memAddressFree(reg.mappedBase, reg.reservedLen);
        }
    }
    pm.regions.clear();
    pm.registered.clear();
}

//! RAII owner for a PeerMapping being constructed outside transport locks.
//! Frees any reserved VA ranges and imported/mapped handles on error, cancellation, or exception.
class ScopedPeerMapping final
{
public:
    ScopedPeerMapping(CudaDriverOps const* ops, CUcontext ctx) noexcept
        : mOps(ops)
        , mCtx(ctx)
    {
    }

    ~ScopedPeerMapping() noexcept
    {
        reset();
    }

    ScopedPeerMapping(ScopedPeerMapping const&) = delete;
    ScopedPeerMapping& operator=(ScopedPeerMapping const&) = delete;

    [[nodiscard]] PeerMapping& get() noexcept
    {
        return mMapping;
    }

    //! Transfer ownership of a completed PeerMapping to the caller.
    [[nodiscard]] PeerMapping release() noexcept
    {
        PeerMapping out = std::move(mMapping);
        mMapping.regions.clear();
        mMapping.registered.clear();
        return out;
    }

    void reset() noexcept
    {
        if (mMapping.regions.empty() && mPendingVa == 0 && mPendingHandle == 0)
        {
            return;
        }
        ScopedCudaContext ctxScope(mOps, mCtx);
        if (mPendingHandle != 0)
        {
            (void) mOps->memRelease(mPendingHandle);
            mPendingHandle = 0;
        }
        if (mPendingVa != 0 && mPendingVaLen > 0)
        {
            (void) mOps->memAddressFree(mPendingVa, mPendingVaLen);
            mPendingVa = 0;
            mPendingVaLen = 0;
        }
        unmapPeer(mOps, mMapping);
    }

    //! Guard a freshly reserved VA range before vector bookkeeping allocates.
    void holdReservedVa(CUdeviceptr va, std::size_t len) noexcept
    {
        mPendingVa = va;
        mPendingVaLen = len;
    }

    void commitReservedVaToBack() noexcept
    {
        mPendingVa = 0;
        mPendingVaLen = 0;
    }

    void holdImportedHandle(CUmemGenericAllocationHandle handle) noexcept
    {
        mPendingHandle = handle;
    }

    void commitImportedHandle() noexcept
    {
        mPendingHandle = 0;
    }

private:
    CudaDriverOps const* mOps{nullptr};
    CUcontext mCtx{nullptr};
    PeerMapping mMapping;
    CUdeviceptr mPendingVa{0};
    std::size_t mPendingVaLen{0};
    CUmemGenericAllocationHandle mPendingHandle{0};
};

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
    bool const regOk = hintReg < peer.registered.size() && inIv(peer.registered[hintReg]);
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

class PostXferFabricStatus final : public TransferStatus
{
public:
    PostXferFabricStatus(std::weak_ptr<PostXferFabricTransport> transport, CudaDriverOps const* ops) noexcept
        : mTransport(std::move(transport))
        , mOps(ops)
    {
    }

    void armEvent(CUevent event) noexcept
    {
        mEvent = event;
    }

    void armCompletedSuccess() noexcept
    {
        mEvent = nullptr;
        mState = TransferState::kSUCCESS;
        mQuiescent = true;
    }

    void armUnresolvedFailure(StatusFailureKind kind, CUresult st) noexcept
    {
        mEvent = nullptr;
        mState = TransferState::kFAILURE;
        mQuiescent = false;
        mFailureKind = kind;
        mFailureResult = st;
    }

    ~PostXferFabricStatus() noexcept override
    {
        try
        {
            if (auto t = mEvent != nullptr ? mTransport.lock() : nullptr)
            {
                if (mQuiescent || t->isStreamDrained() || t->queryEvent(mEvent) == CUDA_SUCCESS)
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
        auto const start = std::chrono::steady_clock::now();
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
        bool const bounded = timeoutMs > 0;
        for (int64_t polls = 0; state == TransferState::kIN_PROGRESS; ++polls)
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
            state = poll();
        }
        return state;
    }

    [[nodiscard]] bool release() override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mState == TransferState::kIN_PROGRESS && pollLocked() == TransferState::kIN_PROGRESS)
        {
            return false;
        }
        if (mQuiescent)
        {
            if (mEvent != nullptr)
            {
                if (auto t = mTransport.lock())
                {
                    t->returnEvent(mEvent);
                }
                mEvent = nullptr;
            }
            return true;
        }
        auto t = mTransport.lock();
        if (!t)
        {
            return false;
        }
        if (t->isStreamDrained())
        {
            mQuiescent = true;
            if (mEvent != nullptr)
            {
                t->returnEvent(mEvent);
                mEvent = nullptr;
            }
            return true;
        }
        if (mEvent != nullptr)
        {
            // Keep the completion event across retries until CUDA_SUCCESS proves DMA quiescence.
            // Preserve the original kFAILURE state and diagnostic string even after retirement.
            if (t->queryEvent(mEvent) == CUDA_SUCCESS)
            {
                mQuiescent = true;
                t->returnEvent(mEvent);
                mEvent = nullptr;
                return true;
            }
            return false;
        }
        if (t->tryDrainCopyStream())
        {
            mQuiescent = true;
            return true;
        }
        return false;
    }

    [[nodiscard]] std::string getLastStatusStr() const override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        switch (mFailureKind)
        {
        case StatusFailureKind::kNone: return {};
        case StatusFailureKind::kTransportUnavailable: return "postxfer fabric transport unavailable";
        case StatusFailureKind::kEventQueryFailed: return "cuEventQuery failed: " + cuErrName(mOps, mFailureResult);
        case StatusFailureKind::kBatchSyncFailed:
            return "cuStreamSynchronize after cuMemcpyBatchAsync failure: " + cuErrName(mOps, mFailureResult);
        case StatusFailureKind::kRecordSyncFailed:
            return "cuStreamSynchronize after cuEventRecord failure: " + cuErrName(mOps, mFailureResult);
        }
        return {};
    }

private:
    [[nodiscard]] TransferState pollLocked() const noexcept
    {
        if (mState != TransferState::kIN_PROGRESS)
        {
            return mState;
        }
        auto t = mTransport.lock();
        if (mEvent == nullptr || !t)
        {
            mFailureKind = StatusFailureKind::kTransportUnavailable;
            mState = TransferState::kFAILURE;
            return mState;
        }
        if (t->isShutdown())
        {
            mFailureKind = StatusFailureKind::kTransportUnavailable;
            mState = TransferState::kFAILURE;
            if (t->isStreamDrained())
            {
                mQuiescent = true;
            }
            return mState;
        }
        CUresult const st = t->queryEvent(mEvent);
        if (st == CUDA_SUCCESS)
        {
            mQuiescent = true;
            mState = TransferState::kSUCCESS;
        }
        else if (st != CUDA_ERROR_NOT_READY)
        {
            mFailureKind = StatusFailureKind::kEventQueryFailed;
            mFailureResult = st;
            mState = TransferState::kFAILURE;
        }
        return mState;
    }

    std::weak_ptr<PostXferFabricTransport> mTransport;
    CudaDriverOps const* mOps{nullptr};
    CUevent mEvent{nullptr};
    mutable std::mutex mMutex;
    mutable TransferState mState{TransferState::kIN_PROGRESS};
    mutable bool mQuiescent{false};
    mutable StatusFailureKind mFailureKind{StatusFailureKind::kNone};
    mutable CUresult mFailureResult{CUDA_SUCCESS};
};

} // namespace

CudaDriverOps const& CudaDriverOps::realOps() noexcept
{
    static CudaDriverOps const kReal{
        /*init=*/&cuInit,
        /*driverGetVersion=*/&cuDriverGetVersion,
        /*getErrorName=*/&cuGetErrorName,
        /*deviceGet=*/&cuDeviceGet,
        /*deviceGetAttribute=*/&cuDeviceGetAttribute,
        /*devicePrimaryCtxRetain=*/&cuDevicePrimaryCtxRetain,
        /*devicePrimaryCtxRelease=*/&cuDevicePrimaryCtxRelease,
        /*ctxGetCurrent=*/&cuCtxGetCurrent,
        /*ctxSetCurrent=*/&cuCtxSetCurrent,
        /*streamCreate=*/&cuStreamCreate,
        /*streamDestroy=*/&cuStreamDestroy,
        /*streamSynchronize=*/&cuStreamSynchronize,
        /*eventCreate=*/&cuEventCreate,
        /*eventDestroy=*/&cuEventDestroy,
        /*eventRecord=*/&cuEventRecord,
        /*eventQuery=*/&cuEventQuery,
        /*pointerGetAttribute=*/&cuPointerGetAttribute,
        /*memGetAddressRange=*/&cuMemGetAddressRange,
        /*memRetainAllocationHandle=*/&cuMemRetainAllocationHandle,
        /*memGetAllocationGranularity=*/&cuMemGetAllocationGranularity,
        /*memCreate=*/&cuMemCreate,
        /*memExportToShareableHandle=*/&cuMemExportToShareableHandle,
        /*memImportFromShareableHandle=*/&cuMemImportFromShareableHandle,
        /*memAddressReserve=*/&cuMemAddressReserve,
        /*memAddressFree=*/&cuMemAddressFree,
        /*memMap=*/&cuMemMap,
        /*memUnmap=*/&cuMemUnmap,
        /*memSetAccess=*/&cuMemSetAccess,
        /*memRelease=*/&cuMemRelease,
        /*launchBatchCopy=*/&realLaunchBatchCopy,
    };
    return kReal;
}

bool parseFabricBlob(std::string const& blob, ParsedFabricBlob& out, std::size_t granularity) noexcept
{
    out.deviceId = 0;
    out.chunks.clear();
    if (blob.size() < sizeof(SerialHeader))
    {
        return false;
    }
    SerialHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0 || hdr.version != kVersion || hdr.deviceId < 0
        || hdr.numChunks == 0 || hdr.numChunks > kMaxChunks)
    {
        return false;
    }
    if (blob.size() != sizeof(SerialHeader) + static_cast<std::size_t>(hdr.numChunks) * sizeof(SerialChunk))
    {
        return false;
    }
    try
    {
        out.chunks.resize(hdr.numChunks);
    }
    catch (...)
    {
        return false;
    }
    char const* p = blob.data() + sizeof(SerialHeader);
    for (std::size_t i = 0; i < out.chunks.size(); ++i)
    {
        SerialChunk sc{};
        std::memcpy(&sc, p, sizeof(sc));
        p += sizeof(sc);
        if (sc.size == 0 || sc.size > std::numeric_limits<std::uint64_t>::max() - sc.remoteBase)
        {
            out.chunks.clear();
            return false;
        }
        if (i > 0 && sc.remoteBase < out.chunks[i - 1].remoteBase + out.chunks[i - 1].size)
        {
            out.chunks.clear();
            return false;
        }
        if (granularity > 0 && (sc.size % granularity) != 0)
        {
            out.chunks.clear();
            return false;
        }
        out.chunks[i].remoteBase = sc.remoteBase;
        out.chunks[i].size = sc.size;
        std::memcpy(out.chunks[i].handle, sc.handle, kHandleBytes);
    }
    out.deviceId = hdr.deviceId;
    return true;
}

struct PostXferFabricTransport::PeerTable
{
    std::unordered_map<std::string, PeerMapping> map;
};

struct PostXferFabricTransport::WorkerState
{
    struct PeerMeta
    {
        std::uint64_t gen{0};
        PeerFabricState state{PeerFabricState::kNone};
        std::string rawBlob;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
        std::shared_ptr<std::atomic<bool>> cancelToken;
    };

    struct ImportJob
    {
        std::string peerName;
        std::uint64_t gen{0};
        std::string rawBlob;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
        std::shared_ptr<std::atomic<bool>> cancelToken;
    };

    struct DetachedPeer
    {
        std::uint64_t id{0};
        PeerMapping mapping;
        CUevent fenceEvent{nullptr};
        bool needsDrain{false};
    };

    bool stop{false};
    std::uint64_t nextGen{1};
    std::uint64_t nextDetachedId{1};
    std::unordered_map<std::string, PeerMeta> peerMeta;
    std::deque<ImportJob> importQueue;
    std::vector<DetachedPeer> detached;
};

bool PostXferFabricTransport::probeFabricSupport(int deviceId, std::string& failureReason, CudaDriverOps const* ops)
{
    ops = resolveOps(ops);
    auto fail = [&](char const* op, CUresult st)
    {
        failureReason = std::string(op) + " failed: " + cuErrName(ops, st);
        return false;
    };
    CUresult st = ops->init(0);
    if (st != CUDA_SUCCESS)
    {
        return fail("cuInit", st);
    }
    int drvVer = 0;
    st = ops->driverGetVersion(&drvVer);
    if (st != CUDA_SUCCESS || drvVer < kMinDriverVersion)
    {
        failureReason = "CUDA driver < 13.0 (" + std::to_string(drvVer) + ") lacks CUDA 13 cuMemcpyBatchAsync";
        return false;
    }
    CUdevice cuDev = 0;
    st = ops->deviceGet(&cuDev, deviceId);
    if (st != CUDA_SUCCESS)
    {
        return fail("cuDeviceGet", st);
    }
    int supported = 0;
    st = ops->deviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cuDev);
    if (st != CUDA_SUCCESS || supported == 0)
    {
        return fail(
            "CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED", st == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : st);
    }
    auto const prop = makeFabricProp(deviceId);
    std::size_t gran = 0;
    st = ops->memGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (st != CUDA_SUCCESS || gran == 0)
    {
        return fail("cuMemGetAllocationGranularity(FABRIC)", st == CUDA_SUCCESS ? CUDA_ERROR_INVALID_VALUE : st);
    }
    CUmemGenericAllocationHandle handle = 0;
    st = ops->memCreate(&handle, gran, &prop, 0);
    if (st != CUDA_SUCCESS)
    {
        return fail("cuMemCreate(FABRIC)", st);
    }
    CUmemFabricHandle fh{};
    CUmemGenericAllocationHandle imported = 0;
    st = ops->memExportToShareableHandle(&fh, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    char const* op = "cuMemExportToShareableHandle(FABRIC)";
    if (st == CUDA_SUCCESS)
    {
        op = "cuMemImportFromShareableHandle(FABRIC)";
        st = ops->memImportFromShareableHandle(&imported, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
        if (st == CUDA_SUCCESS)
        {
            (void) ops->memRelease(imported);
        }
    }
    (void) ops->memRelease(handle);
    return st == CUDA_SUCCESS ? true : fail(op, st);
}

std::shared_ptr<PostXferFabricTransport> PostXferFabricTransport::tryCreate(
    std::string agentName, int deviceId, CudaDriverOps const* ops)
{
    ops = resolveOps(ops);
    std::string reason;
    if (!probeFabricSupport(deviceId, reason, ops))
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric D2D unavailable on device %d (%s); NIXL fallback",
            agentName.c_str(), deviceId, reason.c_str());
        return nullptr;
    }
    CUdevice cuDev = 0;
    CUcontext primaryCtx = nullptr;
    CUstream stream = nullptr;
    CUresult st = ops->deviceGet(&cuDev, deviceId);
    if (st == CUDA_SUCCESS)
    {
        st = ops->devicePrimaryCtxRetain(&primaryCtx, cuDev);
    }
    if (st != CUDA_SUCCESS || primaryCtx == nullptr)
    {
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric D2D primary ctx retain failed (%s); NIXL fallback",
            agentName.c_str(), cuErrName(ops, st).c_str());
        return nullptr;
    }
    {
        ScopedCudaContext ctxScope(ops, primaryCtx);
        st = ctxScope.ok() ? ops->streamCreate(&stream, CU_STREAM_NON_BLOCKING) : CUDA_ERROR_INVALID_CONTEXT;
    }
    if (st != CUDA_SUCCESS || stream == nullptr)
    {
        (void) ops->devicePrimaryCtxRelease(cuDev);
        TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric D2D stream create failed (%s); NIXL fallback",
            agentName.c_str(), cuErrName(ops, st).c_str());
        return nullptr;
    }
    TLLM_LOG_INFO("NixlTransferAgent(%s): 0-SM PostXfer Fabric D2D enabled on device %d (cuMemcpyBatchAsync)",
        agentName.c_str(), deviceId);
    auto transport = std::shared_ptr<PostXferFabricTransport>(
        new PostXferFabricTransport(std::move(agentName), deviceId, cuDev, primaryCtx, stream, ops));
    transport->startWorker();
    return transport;
}

PostXferFabricTransport::PostXferFabricTransport(std::string agentName, int deviceId, CUdevice cuDevice,
    CUcontext cuContext, CUstream copyStream, CudaDriverOps const* ops)
    : mAgentName(std::move(agentName))
    , mDeviceId(deviceId)
    , mCuDevice(cuDevice)
    , mCuContext(cuContext)
    , mCopyStream(copyStream)
    , mOps(ops)
    , mPeers(std::make_unique<PeerTable>())
    , mWorker(std::make_unique<WorkerState>())
{
    mFreeEvents.reserve(kMaxPoolEvents);
    mPendingReapEvents.reserve(kMaxPoolEvents);
}

void PostXferFabricTransport::startWorker()
{
    mWorkerThread = std::thread(&PostXferFabricTransport::workerLoop, this);
}

PostXferFabricTransport::~PostXferFabricTransport() noexcept
{
    shutdown();
    if (!mStreamDrained.load(std::memory_order_acquire))
    {
        (void) tryDrainCopyStream();
    }
    if (mStreamDrained.load(std::memory_order_acquire))
    {
        std::unique_lock<std::shared_mutex> lock(mStateMutex);
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        if (!mResourcesReleased)
        {
            releaseAllResourcesLocked();
        }
    }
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
    (void) mOps->eventDestroy(event);
}

void PostXferFabricTransport::reapRetiredEventsLocked() noexcept
{
    std::size_t writeIdx = 0;
    for (std::size_t i = 0; i < mPendingReapEvents.size(); ++i)
    {
        CUevent const ev = mPendingReapEvents[i];
        if (mOps->eventQuery(ev) == CUDA_ERROR_NOT_READY)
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

void PostXferFabricTransport::releaseAllResourcesLocked() noexcept
{
    if (mResourcesReleased)
    {
        return;
    }
    mResourcesReleased = true;
    {
        ScopedCudaContext ctxScope(mOps, mCuContext);
        for (CUevent ev : mAllEvents)
        {
            (void) mOps->eventDestroy(ev);
        }
        mAllEvents.clear();
        mFreeEvents.clear();
        mPendingReapEvents.clear();

        for (auto& [_, pm] : mPeers->map)
        {
            unmapPeer(mOps, pm);
        }
        mPeers->map.clear();
        for (auto& dp : mWorker->detached)
        {
            unmapPeer(mOps, dp.mapping);
        }
        mWorker->detached.clear();

        if (mCopyStream != nullptr)
        {
            (void) mOps->streamDestroy(mCopyStream);
            mCopyStream = nullptr;
        }
    }
    if (mCuContext != nullptr)
    {
        (void) mOps->devicePrimaryCtxRelease(mCuDevice);
        mCuContext = nullptr;
    }
}

void PostXferFabricTransport::detachPeerLocked(std::string const& peerName) noexcept
{
    // Caller holds mJobMutex. Lock order: mJobMutex -> mStateMutex -> mStreamMutex.
    PeerMapping detachedMapping;
    bool hadPublished = false;
    {
        std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
        auto it = mPeers->map.find(peerName);
        if (it != mPeers->map.end())
        {
            detachedMapping = std::move(it->second);
            mPeers->map.erase(it);
            hadPublished = true;
        }
    }
    if (!hadPublished)
    {
        return;
    }
    bool const needsDrain = mHasSubmittedCopies.load(std::memory_order_acquire);
    CUevent fenceEv = nullptr;
    if (needsDrain)
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        ScopedCudaContext ctxScope(mOps, mCuContext);
        if (ctxScope.ok() && mCopyStream != nullptr)
        {
            CUevent ev = nullptr;
            if (!mFreeEvents.empty())
            {
                ev = mFreeEvents.back();
                mFreeEvents.pop_back();
            }
            else if (mOps->eventCreate(&ev, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS && ev != nullptr)
            {
                try
                {
                    mAllEvents.push_back(ev);
                }
                catch (...)
                {
                    (void) mOps->eventDestroy(ev);
                    ev = nullptr;
                }
            }
            if (ev != nullptr)
            {
                if (mOps->eventRecord(ev, mCopyStream) == CUDA_SUCCESS)
                {
                    fenceEv = ev;
                }
                else
                {
                    recycleEventLocked(ev);
                }
            }
        }
    }
    try
    {
        mWorker->detached.push_back(
            WorkerState::DetachedPeer{mWorker->nextDetachedId++, std::move(detachedMapping), fenceEv, needsDrain});
    }
    catch (...)
    {
        // On OOM pushing into detached queue, put back in mPeers? Better: never unmap unproven DMA;
        // if !needsDrain we can unmap safely immediately, else keep event retired.
        if (!needsDrain)
        {
            ScopedCudaContext ctxScope(mOps, mCuContext);
            if (ctxScope.ok())
            {
                unmapPeer(mOps, detachedMapping);
            }
        }
        if (fenceEv != nullptr)
        {
            std::lock_guard<std::mutex> streamLock(mStreamMutex);
            recycleEventLocked(fenceEv);
        }
    }
}

void PostXferFabricTransport::reapDetachedPeers() noexcept
{
    struct Candidate
    {
        std::uint64_t id;
        CUevent fenceEvent;
        bool needsDrain;
    };

    std::vector<Candidate> candidates;
    {
        std::lock_guard<std::mutex> jobLock(mJobMutex);
        if (mWorker->detached.empty())
        {
            return;
        }
        candidates.reserve(mWorker->detached.size());
        for (auto const& dp : mWorker->detached)
        {
            candidates.push_back({dp.id, dp.fenceEvent, dp.needsDrain});
        }
    }

    std::vector<std::uint64_t> readyIds;
    bool streamDrainedThisPass = false;
    for (auto const& c : candidates)
    {
        if (!c.needsDrain)
        {
            readyIds.push_back(c.id);
        }
        else if (c.fenceEvent != nullptr)
        {
            if (queryEvent(c.fenceEvent) == CUDA_SUCCESS)
            {
                readyIds.push_back(c.id);
            }
        }
        else
        {
            // Fence event could not be recorded (e.g. context bind or eventRecord failure);
            // retain the mapping until cuStreamSynchronize proves the copy stream idle.
            if (!streamDrainedThisPass)
            {
                streamDrainedThisPass = tryDrainCopyStream();
            }
            if (streamDrainedThisPass)
            {
                readyIds.push_back(c.id);
            }
        }
    }
    if (readyIds.empty())
    {
        return;
    }

    std::vector<WorkerState::DetachedPeer> toUnmap;
    {
        std::lock_guard<std::mutex> jobLock(mJobMutex);
        auto& vec = mWorker->detached;
        for (std::size_t i = 0; i < vec.size();)
        {
            if (std::find(readyIds.begin(), readyIds.end(), vec[i].id) != readyIds.end())
            {
                toUnmap.push_back(std::move(vec[i]));
                vec[i] = std::move(vec.back());
                vec.pop_back();
            }
            else
            {
                ++i;
            }
        }
    }

    std::vector<WorkerState::DetachedPeer> deferredRetry;
    {
        ScopedCudaContext ctxScope(mOps, mCuContext);
        for (auto& dp : toUnmap)
        {
            if (dp.fenceEvent != nullptr)
            {
                returnEvent(dp.fenceEvent);
                dp.fenceEvent = nullptr;
            }
            if (ctxScope.ok())
            {
                unmapPeer(mOps, dp.mapping);
            }
            else
            {
                // Retain unmapped record if context bind failed so a later pass can release it cleanly.
                dp.needsDrain = false;
                deferredRetry.push_back(std::move(dp));
            }
        }
    }
    if (!deferredRetry.empty())
    {
        std::lock_guard<std::mutex> jobLock(mJobMutex);
        for (auto& dp : deferredRetry)
        {
            mWorker->detached.push_back(std::move(dp));
        }
    }
}

void PostXferFabricTransport::workerLoop() noexcept
{
    try
    {
        while (true)
        {
            WorkerState::ImportJob job;
            bool hasJob = false;
            {
                std::unique_lock<std::mutex> jobLock(mJobMutex);
                if (mWorker->detached.empty())
                {
                    mWorkerCv.wait(jobLock,
                        [&]() { return mWorker->stop || !mWorker->importQueue.empty() || !mWorker->detached.empty(); });
                }
                else
                {
                    mWorkerCv.wait_for(jobLock, std::chrono::milliseconds(kDetachedReapIntervalMs),
                        [&]() { return mWorker->stop || !mWorker->importQueue.empty(); });
                }
                if (mWorker->stop)
                {
                    break;
                }
                if (!mWorker->importQueue.empty())
                {
                    job = std::move(mWorker->importQueue.front());
                    mWorker->importQueue.pop_front();
                    hasJob = true;
                }
            }

            reapDetachedPeers();

            if (!hasJob || job.cancelToken->load(std::memory_order_acquire))
            {
                continue;
            }

            ScopedPeerMapping owner(mOps, mCuContext);
            bool ok = true;
            bool cancelled = false;
            ParsedFabricBlob parsed;
            try
            {
                ScopedCudaContext ctxScope(mOps, mCuContext);
                if (!ctxScope.ok())
                {
                    TLLM_LOG_WARNING(
                        "NixlTransferAgent(%s): PostXfer Fabric context bind failed while importing peer %s",
                        mAgentName.c_str(), job.peerName.c_str());
                    ok = false;
                }
                std::size_t gran = kMinGran;
                if (ok)
                {
                    auto const gprop = makeFabricProp(mDeviceId);
                    std::size_t qGran = 0;
                    if (mOps->memGetAllocationGranularity(&qGran, &gprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
                            == CUDA_SUCCESS
                        && qGran > 0)
                    {
                        gran = std::max(gran, qGran);
                    }
                    if (!parseFabricBlob(job.rawBlob, parsed, gran))
                    {
                        TLLM_LOG_WARNING(
                            "NixlTransferAgent(%s): PostXfer Fabric blob from peer %s failed validation or alignment "
                            "(gran=%zu); NIXL fallback",
                            mAgentName.c_str(), job.peerName.c_str(), gran);
                        ok = false;
                    }
                }
                CUmemAccessDesc access{};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = mDeviceId;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

                auto& pm = owner.get();
                if (ok)
                {
                    pm.deviceId = static_cast<std::uint32_t>(parsed.deviceId);
                    pm.rawBlob = job.rawBlob;
                    pm.registered = std::move(job.registered);
                }
                auto const& chunks = parsed.chunks;
                for (std::size_t i = 0; ok && i < chunks.size();)
                {
                    if (job.cancelToken->load(std::memory_order_acquire))
                    {
                        cancelled = true;
                        ok = false;
                        break;
                    }
                    std::size_t j = i + 1;
                    std::uint64_t spanEnd = chunks[i].remoteBase + chunks[i].size;
                    while (j < chunks.size() && chunks[j].remoteBase == spanEnd)
                    {
                        spanEnd += chunks[j++].size;
                    }
                    std::size_t const totalLen = static_cast<std::size_t>(spanEnd - chunks[i].remoteBase);
                    CUdeviceptr va = 0;
                    CUresult const resSt = mOps->memAddressReserve(&va, totalLen, gran, 0, 0);
                    if (resSt != CUDA_SUCCESS)
                    {
                        TLLM_LOG_WARNING(
                            "NixlTransferAgent(%s): PostXfer Fabric cuMemAddressReserve for peer %s failed (%s)",
                            mAgentName.c_str(), job.peerName.c_str(), cuErrName(mOps, resSt).c_str());
                        ok = false;
                        break;
                    }
                    owner.holdReservedVa(va, totalLen);
                    pm.regions.push_back(MappedRegion{chunks[i].remoteBase, spanEnd, va, totalLen, {}});
                    owner.commitReservedVaToBack();
                    auto& mr = pm.regions.back();
                    mr.chunks.reserve(j - i);
                    for (std::size_t k = i; k < j; ++k)
                    {
                        if (job.cancelToken->load(std::memory_order_acquire))
                        {
                            cancelled = true;
                            ok = false;
                            break;
                        }
                        CUmemFabricHandle fh{};
                        std::memcpy(&fh, chunks[k].handle, kHandleBytes);
                        CUmemGenericAllocationHandle h = 0;
                        CUresult const impSt = mOps->memImportFromShareableHandle(&h, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
                        if (impSt != CUDA_SUCCESS)
                        {
                            TLLM_LOG_WARNING(
                                "NixlTransferAgent(%s): PostXfer Fabric import from peer %s failed (%s); NIXL fallback",
                                mAgentName.c_str(), job.peerName.c_str(), cuErrName(mOps, impSt).c_str());
                            ok = false;
                            break;
                        }
                        owner.holdImportedHandle(h);
                        CUdeviceptr const chunkVa = va + static_cast<std::size_t>(chunks[k].remoteBase - mr.remoteBase);
                        std::size_t const chunkLen = static_cast<std::size_t>(chunks[k].size);
                        CUresult const mapSt = mOps->memMap(chunkVa, chunkLen, 0, h, 0);
                        if (mapSt != CUDA_SUCCESS)
                        {
                            TLLM_LOG_WARNING(
                                "NixlTransferAgent(%s): PostXfer Fabric cuMemMap for peer %s failed (%s); NIXL "
                                "fallback",
                                mAgentName.c_str(), job.peerName.c_str(), cuErrName(mOps, mapSt).c_str());
                            ok = false;
                            break;
                        }
                        mr.chunks.push_back(MappedChunk{chunkVa, chunkLen, h});
                        owner.commitImportedHandle();
                    }
                    if (ok)
                    {
                        CUresult const accSt = mOps->memSetAccess(va, totalLen, &access, 1);
                        if (accSt != CUDA_SUCCESS)
                        {
                            TLLM_LOG_WARNING(
                                "NixlTransferAgent(%s): PostXfer Fabric cuMemSetAccess for peer %s failed (%s)",
                                mAgentName.c_str(), job.peerName.c_str(), cuErrName(mOps, accSt).c_str());
                            ok = false;
                        }
                    }
                    i = j;
                }
            }
            catch (std::exception const& e)
            {
                TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric import for peer %s threw: %s",
                    mAgentName.c_str(), job.peerName.c_str(), e.what());
                ok = false;
            }
            catch (...)
            {
                TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric import for peer %s threw unknown exception",
                    mAgentName.c_str(), job.peerName.c_str());
                ok = false;
            }

            bool published = false;
            if (!cancelled)
            {
                std::lock_guard<std::mutex> jobLock(mJobMutex);
                auto metaIt = mWorker->peerMeta.find(job.peerName);
                if (!mWorker->stop && metaIt != mWorker->peerMeta.end() && metaIt->second.gen == job.gen)
                {
                    if (ok)
                    {
                        std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
                        if (!mShutdown.load(std::memory_order_acquire))
                        {
                            mPeers->map[job.peerName] = owner.release();
                            metaIt->second.state = PeerFabricState::kPublished;
                            published = true;
                        }
                    }
                    else
                    {
                        metaIt->second.state = PeerFabricState::kFailed;
                    }
                }
            }
            // If not published (failed, cancelled, or superseded), ScopedPeerMapping::~ScopedPeerMapping()
            // frees all partial VA reservations and imported handles here with no locks held.
            if (published)
            {
                TLLM_LOG_INFO(
                    "NixlTransferAgent(%s): imported PostXfer Fabric regions for peer %s (%zu chunks, remote dev %d)",
                    mAgentName.c_str(), job.peerName.c_str(), parsed.chunks.size(), parsed.deviceId);
            }
        }
    }
    catch (...)
    {
        // Never allow an exception to escape the worker thread and invoke std::terminate.
    }
}

void PostXferFabricTransport::shutdown() noexcept
{
    {
        std::lock_guard<std::mutex> jobLock(mJobMutex);
        if (!mWorker->stop)
        {
            mWorker->stop = true;
            for (auto& [_, meta] : mWorker->peerMeta)
            {
                if (meta.cancelToken)
                {
                    meta.cancelToken->store(true, std::memory_order_release);
                }
            }
            for (auto& job : mWorker->importQueue)
            {
                if (job.cancelToken)
                {
                    job.cancelToken->store(true, std::memory_order_release);
                }
            }
            mWorker->importQueue.clear();
            mWorker->peerMeta.clear();
            mWorkerCv.notify_all();
        }
    }
    if (mWorkerThread.joinable())
    {
        mWorkerThread.join();
    }

    {
        // Exclusive lock fences all active trySubmitWrite / queryEvent / returnEvent calls.
        std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
        if (mShutdown.exchange(true, std::memory_order_acq_rel))
        {
            return;
        }
    }

    // Drain mCopyStream outside mStateMutex while holding mStreamMutex so concurrent release()
    // calls never falsely treat mShutdown alone as proof of DMA quiescence before drain completes.
    bool drained = !mHasSubmittedCopies.load(std::memory_order_acquire);
    if (!drained)
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        ScopedCudaContext ctxScope(mOps, mCuContext);
        if (ctxScope.ok() && mCopyStream != nullptr)
        {
            CUresult const syncSt = mOps->streamSynchronize(mCopyStream);
            drained = (syncSt == CUDA_SUCCESS);
            if (!drained)
            {
                TLLM_LOG_WARNING(
                    "NixlTransferAgent(%s): PostXfer Fabric shutdown cuStreamSynchronize failed (%s); retaining "
                    "mappings and quiescence fence",
                    mAgentName.c_str(), cuErrName(mOps, syncSt).c_str());
            }
        }
        else
        {
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): PostXfer Fabric shutdown context bind failed; retaining mappings and "
                "quiescence fence",
                mAgentName.c_str());
        }
    }

    if (drained)
    {
        std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        mStreamDrained.store(true, std::memory_order_release);
        releaseAllResourcesLocked();
    }
}

void PostXferFabricTransport::registerLocalRegions(VramRegionMap const& regions)
{
    if (mShutdown.load(std::memory_order_acquire) || regions.empty())
    {
        return;
    }
    VramRegionMap verifiedVmm;
    {
        ScopedCudaContext ctxScope(mOps, mCuContext);
        if (!ctxScope.ok())
        {
            return;
        }
        for (auto const& [basePtr, info] : regions)
        {
            if (basePtr == 0 || info.totalLen == 0
                || info.totalLen > std::numeric_limits<std::uint64_t>::max() - basePtr)
            {
                continue;
            }
            int ptrDev = -1;
            if (mOps->pointerGetAttribute(
                    &ptrDev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, static_cast<CUdeviceptr>(basePtr))
                    != CUDA_SUCCESS
                || ptrDev != mDeviceId)
            {
                continue;
            }
            bool allVmm = true;
            for (std::uint64_t cur = basePtr, end = basePtr + info.totalLen; cur < end;)
            {
                CUdeviceptr cbase = 0;
                std::size_t csize = 0;
                CUresult st = mOps->memGetAddressRange(&cbase, &csize, static_cast<CUdeviceptr>(cur));
                if (st != CUDA_SUCCESS || csize == 0 || cbase > cur || (cur - cbase) >= csize
                    || csize > std::numeric_limits<std::uint64_t>::max() - cbase)
                {
                    allVmm = false;
                    break;
                }
                CUmemGenericAllocationHandle h = 0;
                st = mOps->memRetainAllocationHandle(&h, reinterpret_cast<void*>(cbase));
                if (st != CUDA_SUCCESS)
                {
                    allVmm = false;
                    break;
                }
                (void) mOps->memRelease(h);
                cur = static_cast<std::uint64_t>(cbase) + csize;
            }
            if (allVmm)
            {
                verifiedVmm.emplace(basePtr, info);
            }
        }
    }
    if (verifiedVmm.empty())
    {
        return;
    }
    std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
    if (!mShutdown.load(std::memory_order_acquire))
    {
        for (auto const& [basePtr, info] : verifiedVmm)
        {
            mLocalVmmRegions[basePtr] = info;
        }
    }
}

void PostXferFabricTransport::deregisterLocalRegions(std::vector<std::uint64_t> const& bases)
{
    if (bases.empty())
    {
        return;
    }
    std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
    for (std::uint64_t const base : bases)
    {
        mLocalVmmRegions.erase(base);
    }
}

std::string PostXferFabricTransport::exportLocalRegions(VramRegionMap const& localRegions)
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.load(std::memory_order_acquire) || localRegions.empty())
    {
        return {};
    }
    ScopedCudaContext ctxScope(mOps, mCuContext);
    if (!ctxScope.ok())
    {
        TLLM_LOG_WARNING(
            "NixlTransferAgent(%s): PostXfer Fabric context bind failed during local export", mAgentName.c_str());
        return {};
    }
    std::map<std::uint64_t, SerialChunk> chunks;
    for (auto const& [basePtr, info] : localRegions)
    {
        if (basePtr == 0 || info.totalLen == 0 || info.totalLen > std::numeric_limits<std::uint64_t>::max() - basePtr)
        {
            continue;
        }
        int ptrDev = -1;
        if (mOps->pointerGetAttribute(&ptrDev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, static_cast<CUdeviceptr>(basePtr))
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
            CUresult st = mOps->memGetAddressRange(&cbase, &csize, static_cast<CUdeviceptr>(cur));
            if (st != CUDA_SUCCESS || csize == 0 || cbase > cur || (cur - cbase) >= csize
                || csize > std::numeric_limits<std::uint64_t>::max() - cbase)
            {
                TLLM_LOG_WARNING("NixlTransferAgent(%s): skipping VRAM region (cuMemGetAddressRange failed: %s)",
                    mAgentName.c_str(), cuErrName(mOps, st).c_str());
                regionOk = false;
                break;
            }
            if (chunks.find(cbase) == chunks.end())
            {
                CUmemGenericAllocationHandle h = 0;
                CUmemFabricHandle fh{};
                st = mOps->memRetainAllocationHandle(&h, reinterpret_cast<void*>(cbase));
                if (st == CUDA_SUCCESS)
                {
                    st = mOps->memExportToShareableHandle(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0);
                    (void) mOps->memRelease(h);
                }
                if (st != CUDA_SUCCESS)
                {
                    TLLM_LOG_WARNING(
                        "NixlTransferAgent(%s): skipping non-fabric VRAM region (%s); NIXL fallback for that region",
                        mAgentName.c_str(), cuErrName(mOps, st).c_str());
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
    SerialHeader const hdr{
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

void PostXferFabricTransport::enqueueImportPeer(
    std::string const& peerName, std::string const& blob, std::vector<VramRegionMeta> const& registeredRegions)
{
    auto mergedReg = buildMergedRanges(registeredRegions);
    ParsedFabricBlob parsed;
    bool const valid = !mergedReg.empty() && parseFabricBlob(blob, parsed);

    std::lock_guard<std::mutex> jobLock(mJobMutex);
    if (mWorker->stop || mShutdown.load(std::memory_order_acquire))
    {
        return;
    }

    auto& meta = mWorker->peerMeta[peerName];
    if (!valid)
    {
        if (meta.cancelToken)
        {
            meta.cancelToken->store(true, std::memory_order_release);
            meta.cancelToken.reset();
        }
        meta.gen = mWorker->nextGen++;
        meta.rawBlob.clear();
        meta.registered.clear();
        detachPeerLocked(peerName);
        if (!blob.empty())
        {
            TLLM_LOG_WARNING("NixlTransferAgent(%s): ignoring malformed PostXfer Fabric metadata from peer %s",
                mAgentName.c_str(), peerName.c_str());
            meta.state = PeerFabricState::kFailed;
        }
        else
        {
            meta.state = PeerFabricState::kNone;
        }
        mWorkerCv.notify_one();
        return;
    }

    // If the peer's Fabric blob is already published and unchanged, update registered bounds in-place
    // without draining or re-importing CUDA fabric handles.
    if (meta.state == PeerFabricState::kPublished && meta.rawBlob == blob)
    {
        if (meta.registered != mergedReg)
        {
            std::unique_lock<std::shared_mutex> stateLock(mStateMutex);
            if (auto it = mPeers->map.find(peerName); it != mPeers->map.end())
            {
                it->second.registered = mergedReg;
            }
            meta.registered = std::move(mergedReg);
        }
        return;
    }

    // If the exact same blob+registrations are already importing or already failed, avoid redundant work.
    if ((meta.state == PeerFabricState::kImporting || meta.state == PeerFabricState::kFailed) && meta.rawBlob == blob
        && meta.registered == mergedReg)
    {
        return;
    }

    if (meta.cancelToken)
    {
        meta.cancelToken->store(true, std::memory_order_release);
    }
    detachPeerLocked(peerName);

    std::uint64_t const gen = mWorker->nextGen++;
    auto cancelToken = std::make_shared<std::atomic<bool>>(false);
    meta.gen = gen;
    meta.state = PeerFabricState::kImporting;
    meta.rawBlob = blob;
    meta.registered = mergedReg;
    meta.cancelToken = cancelToken;

    mWorker->importQueue.push_back(
        WorkerState::ImportJob{peerName, gen, blob, std::move(mergedReg), std::move(cancelToken)});
    mWorkerCv.notify_one();
}

void PostXferFabricTransport::forgetPeer(std::string const& peerName)
{
    std::lock_guard<std::mutex> jobLock(mJobMutex);
    if (mWorker->stop || mShutdown.load(std::memory_order_acquire))
    {
        return;
    }
    if (auto it = mWorker->peerMeta.find(peerName); it != mWorker->peerMeta.end())
    {
        if (it->second.cancelToken)
        {
            it->second.cancelToken->store(true, std::memory_order_release);
        }
        mWorker->peerMeta.erase(it);
    }
    detachPeerLocked(peerName);
    mWorkerCv.notify_one();
}

bool PostXferFabricTransport::hasPeer(std::string const& peerName) const
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    return !mShutdown.load(std::memory_order_acquire) && mPeers->map.find(peerName) != mPeers->map.end();
}

PeerFabricState PostXferFabricTransport::getPeerState(std::string const& peerName) const
{
    std::lock_guard<std::mutex> jobLock(mJobMutex);
    if (mWorker->stop || mShutdown.load(std::memory_order_acquire))
    {
        return PeerFabricState::kNone;
    }
    auto const it = mWorker->peerMeta.find(peerName);
    return it != mWorker->peerMeta.end() ? it->second.state : PeerFabricState::kNone;
}

std::size_t PostXferFabricTransport::pendingDetachedPeerCount() const noexcept
{
    std::lock_guard<std::mutex> jobLock(mJobMutex);
    return mWorker->detached.size();
}

std::unique_ptr<TransferStatus> PostXferFabricTransport::trySubmitWrite(
    std::string const& peerName, TransferDescs const& srcDescs, TransferDescs const& dstDescs)
{
    // Non-VRAM (e.g. DRAM aux) or empty transfers are outside Fabric D2D scope and are not counted as fallbacks.
    auto const& srcVec = srcDescs.getDescs();
    auto const& dstVec = dstDescs.getDescs();
    std::size_t const n = srcVec.size();
    if (srcDescs.getType() != MemoryType::kVRAM || dstDescs.getType() != MemoryType::kVRAM || n == 0
        || dstVec.size() != n)
    {
        return nullptr;
    }

    auto fallback = [&]() -> std::unique_ptr<TransferStatus>
    {
        mFallbackCount.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    };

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
        std::uint64_t const srcRegKey = findLocalRegionKey(mLocalVmmRegions, sAddr, sz, srcHintBase, srcHintEnd);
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

    // Pre-allocate status before any CUDA enqueue so post-enqueue failure transitions are noexcept
    // and can never throw and orphan an in-flight DMA.
    auto status = std::make_unique<PostXferFabricStatus>(weak_from_this(), mOps);
    CUevent ev = nullptr;
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        ScopedCudaContext ctxScope(mOps, mCuContext);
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
        else if (mOps->eventCreate(&ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS || ev == nullptr)
        {
            return fallback();
        }
        else
        {
            mAllEvents.push_back(ev);
        }
        CUresult const copySt = tSizes.empty()
            ? CUDA_SUCCESS
            : mOps->launchBatchCopy(tDsts.data(), tSrcs.data(), tSizes.data(), tSizes.size(), mCopyStream);
        if (copySt != CUDA_SUCCESS)
        {
            // cuMemcpyBatchAsync does not guarantee zero copies were enqueued on error.
            // Drain mCopyStream before falling back to NIXL; if the drain itself fails, keep the
            // caller fenced via an unresolved failure status instead of risking concurrent NIXL writes.
            recycleEventLocked(ev);
            CUresult const syncSt = mOps->streamSynchronize(mCopyStream);
            if (syncSt == CUDA_SUCCESS)
            {
                reapRetiredEventsLocked();
                TLLM_LOG_WARNING(
                    "NixlTransferAgent(%s): cuMemcpyBatchAsync to peer %s failed (%s); copy stream "
                    "drained, NIXL fallback",
                    mAgentName.c_str(), peerName.c_str(), cuErrName(mOps, copySt).c_str());
                return fallback();
            }
            mHasSubmittedCopies.store(true, std::memory_order_release);
            TLLM_LOG_WARNING(
                "NixlTransferAgent(%s): cuMemcpyBatchAsync to peer %s failed (%s) and drain failed (%s); "
                "returning unresolved failure status",
                mAgentName.c_str(), peerName.c_str(), cuErrName(mOps, copySt).c_str(), cuErrName(mOps, syncSt).c_str());
            status->armUnresolvedFailure(StatusFailureKind::kBatchSyncFailed, syncSt);
            return status;
        }
        mHasSubmittedCopies.store(true, std::memory_order_release);
        CUresult const recSt = mOps->eventRecord(ev, mCopyStream);
        if (recSt != CUDA_SUCCESS)
        {
            // Batch copy is already enqueued on mCopyStream; never fall back to a second concurrent NIXL write.
            recycleEventLocked(ev);
            TLLM_LOG_WARNING("NixlTransferAgent(%s): cuEventRecord failed (%s); synchronizing copy stream",
                mAgentName.c_str(), cuErrName(mOps, recSt).c_str());
            CUresult const syncSt = mOps->streamSynchronize(mCopyStream);
            if (syncSt == CUDA_SUCCESS)
            {
                reapRetiredEventsLocked();
                status->armCompletedSuccess();
                mSubmitCount.fetch_add(1, std::memory_order_relaxed);
                mTotalBytes.fetch_add(totalBytes, std::memory_order_relaxed);
                return status;
            }
            status->armUnresolvedFailure(StatusFailureKind::kRecordSyncFailed, syncSt);
            return status;
        }
    }
    status->armEvent(ev);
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

bool PostXferFabricTransport::isShutdown() const noexcept
{
    return mShutdown.load(std::memory_order_acquire);
}

bool PostXferFabricTransport::isStreamDrained() const noexcept
{
    return mStreamDrained.load(std::memory_order_acquire);
}

CUresult PostXferFabricTransport::queryEvent(CUevent event) const noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mStreamDrained.load(std::memory_order_acquire))
    {
        return CUDA_SUCCESS;
    }
    if (event == nullptr)
    {
        return CUDA_ERROR_DEINITIALIZED;
    }
    ScopedCudaContext ctxScope(mOps, mCuContext);
    if (!ctxScope.ok())
    {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    return mOps->eventQuery(event);
}

void PostXferFabricTransport::returnEvent(CUevent event) noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mStreamDrained.load(std::memory_order_acquire) || event == nullptr)
    {
        return;
    }
    std::lock_guard<std::mutex> streamLock(mStreamMutex);
    if (mStreamDrained.load(std::memory_order_acquire))
    {
        return;
    }
    ScopedCudaContext ctxScope(mOps, mCuContext);
    recycleEventLocked(event);
    if (ctxScope.ok() && !mPendingReapEvents.empty())
    {
        reapRetiredEventsLocked();
    }
}

void PostXferFabricTransport::retireInFlightEvent(CUevent event) noexcept
{
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mStreamDrained.load(std::memory_order_acquire) || event == nullptr)
    {
        return;
    }
    std::lock_guard<std::mutex> streamLock(mStreamMutex);
    if (mStreamDrained.load(std::memory_order_acquire))
    {
        return;
    }
    if (mPendingReapEvents.size() >= kMaxPoolEvents)
    {
        ScopedCudaContext ctxScope(mOps, mCuContext);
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
    if (mStreamDrained.load(std::memory_order_acquire))
    {
        return true;
    }
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    if (mStreamDrained.load(std::memory_order_acquire))
    {
        return true;
    }
    if (!mHasSubmittedCopies.load(std::memory_order_acquire))
    {
        return true;
    }
    // Use try_to_lock so a release() while shutdown() is mid-streamSynchronize returns false
    // immediately rather than deadlocking or claiming premature quiescence.
    std::unique_lock<std::mutex> streamLock(mStreamMutex, std::try_to_lock);
    if (!streamLock.owns_lock())
    {
        return false;
    }
    ScopedCudaContext ctxScope(mOps, mCuContext);
    if (!ctxScope.ok() || mCopyStream == nullptr)
    {
        return false;
    }
    if (mOps->streamSynchronize(mCopyStream) != CUDA_SUCCESS)
    {
        return false;
    }
    reapRetiredEventsLocked();
    if (mShutdown.load(std::memory_order_acquire))
    {
        mStreamDrained.store(true, std::memory_order_release);
    }
    return true;
}

} // namespace tensorrt_llm::executor::kv_cache
