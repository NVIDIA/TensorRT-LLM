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
constexpr int64_t kDrainMs = 5000;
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
    std::vector<std::pair<std::uint64_t, std::uint64_t>> registered;
    std::vector<MappedRegion> regions;
};

std::string cuErrName(CUresult st)
{
    char const* name = nullptr;
    return (cuGetErrorName(st, &name) == CUDA_SUCCESS && name != nullptr) ? name
                                                                          : "CUresult(" + std::to_string(st) + ")";
}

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

bool mapAddress(PeerMapping const& peer, std::uint64_t dst, std::uint64_t len, std::uint64_t& outMapped) noexcept
{
    auto const inReg = [dst, len](auto const& r) { return dst >= r.first && dst <= r.second && len <= r.second - dst; };
    if (!std::any_of(peer.registered.begin(), peer.registered.end(), inReg))
    {
        return false;
    }
    for (auto const& r : peer.regions)
    {
        if (dst >= r.remoteBase && dst <= r.remoteEnd && len <= r.remoteEnd - dst)
        {
            outMapped = static_cast<std::uint64_t>(r.mappedBase) + (dst - r.remoteBase);
            return true;
        }
    }
    return false;
}

CUresult launchBatchCopy(CUdeviceptr* dsts, CUdeviceptr* srcs, std::size_t* sizes, std::size_t count, CUstream stream)
{
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12080)
    CUmemcpyAttributes attr{};
    attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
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

class PostXferFabricStatus final : public TransferStatus
{
public:
    PostXferFabricStatus(std::weak_ptr<PostXferFabricTransport> transport, CUevent event)
        : mTransport(std::move(transport))
        , mEvent(event)
    {
    }

    ~PostXferFabricStatus() noexcept override
    {
        if (auto t = mEvent != nullptr ? mTransport.lock() : nullptr)
        {
            if (wait(0) == TransferState::kIN_PROGRESS && !t->isShutdown())
            {
                (void) wait(kDrainMs);
            }
            if (wait(0) != TransferState::kIN_PROGRESS || t->isShutdown())
            {
                t->returnEvent(mEvent);
            }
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
        auto const deadline
            = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs > 0 ? timeoutMs : 0);
        for (int64_t polls = 0; state == TransferState::kIN_PROGRESS && timeoutMs != 0; ++polls, state = poll())
        {
            auto const now = std::chrono::steady_clock::now();
            if (timeoutMs > 0 && now >= deadline)
            {
                return TransferState::kIN_PROGRESS;
            }
            if (polls < kSpinPolls)
            {
                std::this_thread::yield();
            }
            else
            {
                auto const cap = timeoutMs > 0 ? std::chrono::duration_cast<std::chrono::microseconds>(deadline - now)
                                               : std::chrono::microseconds(kPollUs);
                std::this_thread::sleep_for(
                    std::max(std::chrono::microseconds(0), std::min(std::chrono::microseconds(kPollUs), cap)));
            }
        }
        return state;
    }

    [[nodiscard]] bool release() override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mEvent != nullptr && pollLocked() == TransferState::kIN_PROGRESS)
        {
            return false;
        }
        if (auto t = mEvent != nullptr ? mTransport.lock() : nullptr)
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
    CUdevice cuDev = 0;
    int supported = 0;
    std::size_t gran = 0;
    CUmemGenericAllocationHandle handle = 0;
    CUmemGenericAllocationHandle imported = 0;
    CUmemFabricHandle fh{};
    CUmemAllocationProp prop{
        CU_MEM_ALLOCATION_TYPE_PINNED, CU_MEM_HANDLE_TYPE_FABRIC, {CU_MEM_LOCATION_TYPE_DEVICE, deviceId}, nullptr, {}};
    bool const created = cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&cuDev, deviceId) == CUDA_SUCCESS
        && cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cuDev) == CUDA_SUCCESS
        && supported != 0
        && cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0
        && cuMemCreate(&handle, gran, &prop, 0) == CUDA_SUCCESS;
    if (!created)
    {
        failureReason = "fabric VMM allocation unsupported on device";
        return false;
    }
    CUresult st = cuMemExportToShareableHandle(&fh, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    if (st == CUDA_SUCCESS)
    {
        st = cuMemImportFromShareableHandle(&imported, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
        if (st == CUDA_SUCCESS)
        {
            cuMemRelease(imported);
        }
    }
    cuMemRelease(handle);
    if (st != CUDA_SUCCESS)
    {
        failureReason = "fabric export/import failed: " + cuErrName(st);
        return false;
    }
    return true;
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
    CUcontext prevCtx = nullptr;
    CUstream stream = nullptr;
    if (cuDeviceGet(&cuDev, deviceId) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&primaryCtx, cuDev) != CUDA_SUCCESS
        || primaryCtx == nullptr)
    {
        return nullptr;
    }
    cuCtxGetCurrent(&prevCtx);
    bool const ok = cuCtxSetCurrent(primaryCtx) == CUDA_SUCCESS
        && cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS;
    if (prevCtx != nullptr && prevCtx != primaryCtx)
    {
        cuCtxSetCurrent(prevCtx);
    }
    if (!ok || stream == nullptr)
    {
        cuDevicePrimaryCtxRelease(cuDev);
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
}

PostXferFabricTransport::~PostXferFabricTransport() noexcept
{
    shutdown();
}

void PostXferFabricTransport::bindContext() const noexcept
{
    CUcontext cur = nullptr;
    if (mCuContext != nullptr && (cuCtxGetCurrent(&cur) != CUDA_SUCCESS || cur != mCuContext))
    {
        cuCtxSetCurrent(mCuContext);
    }
}

void PostXferFabricTransport::erasePeerLocked(std::string const& peerName) noexcept
{
    auto it = mPeers->map.find(peerName);
    if (it == mPeers->map.end())
    {
        return;
    }
    bindContext();
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        if (mCopyStream != nullptr)
        {
            (void) cuStreamSynchronize(mCopyStream);
        }
    }
    unmapPeer(it->second);
    mPeers->map.erase(it);
}

void PostXferFabricTransport::shutdown() noexcept
{
    std::unique_lock<std::shared_mutex> lock(mStateMutex);
    if (mShutdown.exchange(true, std::memory_order_acq_rel))
    {
        return;
    }
    bindContext();
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        if (mCopyStream != nullptr)
        {
            (void) cuStreamSynchronize(mCopyStream);
        }
        for (CUevent ev : mAllEvents)
        {
            cuEventDestroy(ev);
        }
        mAllEvents.clear();
        mFreeEvents.clear();
    }
    for (auto& [_, pm] : mPeers->map)
    {
        unmapPeer(pm);
    }
    mPeers->map.clear();
    if (mCopyStream != nullptr)
    {
        cuStreamDestroy(mCopyStream);
        mCopyStream = nullptr;
    }
    if (mCuContext != nullptr)
    {
        cuDevicePrimaryCtxRelease(mCuDevice);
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
    bindContext();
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
            return {};
        }
        for (std::uint64_t cur = basePtr, end = basePtr + info.totalLen; cur < end;)
        {
            CUdeviceptr cbase = 0;
            std::size_t csize = 0;
            if (cuMemGetAddressRange(&cbase, &csize, static_cast<CUdeviceptr>(cur)) != CUDA_SUCCESS || csize == 0
                || cbase > cur || csize > std::numeric_limits<std::uint64_t>::max() - cbase)
            {
                return {};
            }
            if (chunks.find(cbase) == chunks.end())
            {
                CUmemGenericAllocationHandle h = 0;
                CUmemFabricHandle fh{};
                CUresult st = cuMemRetainAllocationHandle(&h, reinterpret_cast<void*>(cbase));
                if (st == CUDA_SUCCESS)
                {
                    st = cuMemExportToShareableHandle(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0);
                    cuMemRelease(h);
                }
                if (st != CUDA_SUCCESS)
                {
                    TLLM_LOG_WARNING("NixlTransferAgent(%s): PostXfer Fabric export failed (%s); NIXL fallback",
                        mAgentName.c_str(), cuErrName(st).c_str());
                    return {};
                }
                SerialChunk sc{cbase, csize, {}};
                std::memcpy(sc.handle, &fh, kHandleBytes);
                chunks.emplace(cbase, sc);
            }
            cur = static_cast<std::uint64_t>(cbase) + csize;
        }
    }
    if (chunks.empty() || chunks.size() > kMaxChunks)
    {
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
    SerialHeader hdr{};
    bool valid = blob.size() >= sizeof(hdr) && !registeredRegions.empty();
    if (valid)
    {
        std::memcpy(&hdr, blob.data(), sizeof(hdr));
        valid = std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) == 0 && hdr.version == kVersion && hdr.numChunks > 0
            && hdr.numChunks <= kMaxChunks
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
        erasePeerLocked(peerName);
        return false;
    }

    bindContext();
    CUmemAllocationProp gprop{CU_MEM_ALLOCATION_TYPE_PINNED, CU_MEM_HANDLE_TYPE_FABRIC,
        {CU_MEM_LOCATION_TYPE_DEVICE, mDeviceId}, nullptr, {}};
    std::size_t gran = kMinGran;
    std::size_t qGran = 0;
    if (cuMemGetAllocationGranularity(&qGran, &gprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && qGran > 0)
    {
        gran = std::max(gran, qGran);
    }
    CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, mDeviceId}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    PeerMapping pm;
    for (auto const& r : registeredRegions)
    {
        if (r.totalLen > 0 && r.totalLen <= std::numeric_limits<std::uint64_t>::max() - r.baseAddr)
        {
            pm.registered.emplace_back(r.baseAddr, r.baseAddr + r.totalLen);
        }
    }
    bool ok = !pm.registered.empty();
    for (std::size_t i = 0; ok && i < chunks.size();)
    {
        std::size_t j = i + 1;
        std::uint64_t spanEnd = chunks[i].remoteBase + chunks[i].size;
        while (j < chunks.size() && chunks[j].remoteBase == spanEnd)
        {
            spanEnd += chunks[j++].size;
        }
        std::size_t const totalLen = static_cast<std::size_t>(spanEnd - chunks[i].remoteBase);
        std::size_t const pad = (totalLen % gran == 0) ? 0 : (gran - (totalLen % gran));
        CUdeviceptr va = 0;
        if (pad > std::numeric_limits<std::size_t>::max() - totalLen
            || cuMemAddressReserve(&va, totalLen + pad, gran, 0, 0) != CUDA_SUCCESS)
        {
            ok = false;
            break;
        }
        MappedRegion mr{chunks[i].remoteBase, spanEnd, va, totalLen + pad, {}};
        for (std::size_t k = i; k < j; ++k)
        {
            CUmemFabricHandle fh{};
            std::memcpy(&fh, chunks[k].handle, kHandleBytes);
            CUmemGenericAllocationHandle h = 0;
            CUresult const impSt = cuMemImportFromShareableHandle(&h, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
            CUdeviceptr const chunkVa = va + static_cast<std::size_t>(chunks[k].remoteBase - mr.remoteBase);
            std::size_t const chunkLen = static_cast<std::size_t>(chunks[k].size);
            if (impSt != CUDA_SUCCESS || cuMemMap(chunkVa, chunkLen, 0, h, 0) != CUDA_SUCCESS)
            {
                if (h != 0)
                {
                    cuMemRelease(h);
                }
                TLLM_LOG_WARNING(
                    "NixlTransferAgent(%s): PostXfer Fabric import from peer %s failed (%s); NIXL fallback",
                    mAgentName.c_str(), peerName.c_str(), cuErrName(impSt).c_str());
                ok = false;
                break;
            }
            mr.chunks.push_back(MappedChunk{chunkVa, chunkLen, h});
        }
        ok = ok && (cuMemSetAccess(va, totalLen, &access, 1) == CUDA_SUCCESS);
        pm.regions.push_back(std::move(mr));
        i = j;
    }
    if (!ok)
    {
        unmapPeer(pm);
        erasePeerLocked(peerName);
        return false;
    }
    std::sort(pm.registered.begin(), pm.registered.end());
    erasePeerLocked(peerName);
    mPeers->map[peerName] = std::move(pm);
    TLLM_LOG_INFO("NixlTransferAgent(%s): imported PostXfer Fabric regions for peer %s (%zu chunks)",
        mAgentName.c_str(), peerName.c_str(), chunks.size());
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

bool PostXferFabricTransport::canCoverRemoteDescs(std::string const& peerName, MemoryDescs const& memoryDescs) const
{
    if (memoryDescs.getType() != MemoryType::kVRAM)
    {
        return false;
    }
    std::shared_lock<std::shared_mutex> lock(mStateMutex);
    auto const it = mPeers->map.find(peerName);
    return !mShutdown.load(std::memory_order_acquire) && it != mPeers->map.end()
        && std::all_of(memoryDescs.getDescs().begin(), memoryDescs.getDescs().end(),
            [&](MemoryDesc const& d)
            {
                std::uint64_t mapped = 0;
                return mapAddress(it->second, d.getAddr(), d.getLen(), mapped);
            });
}

std::unique_ptr<TransferStatus> PostXferFabricTransport::trySubmitWrite(
    std::string const& peerName, TransferDescs const& srcDescs, TransferDescs const& dstDescs)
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
    for (std::size_t i = 0; i < n; ++i)
    {
        std::uint64_t const sAddr = srcVec[i].getAddr();
        std::uint64_t const dAddr = dstVec[i].getAddr();
        std::uint64_t const sz = srcVec[i].getLen();
        if (sz != dstVec[i].getLen() || srcVec[i].getDeviceId() != static_cast<std::uint32_t>(mDeviceId))
        {
            return fallback();
        }
        if (sz == 0)
        {
            continue;
        }
        std::uint64_t mappedDst = 0;
        if (!mapAddress(peerIt->second, dAddr, sz, mappedDst))
        {
            return fallback();
        }
        totalBytes += sz;
        if (!tSizes.empty() && static_cast<std::uint64_t>(tSrcs.back()) + tSizes.back() == sAddr
            && static_cast<std::uint64_t>(tDsts.back()) + tSizes.back() == mappedDst && sz <= kMaxCoalesce
            && tSizes.back() <= kMaxCoalesce - sz)
        {
            tSizes.back() += static_cast<std::size_t>(sz);
            continue;
        }
        tSrcs.push_back(static_cast<CUdeviceptr>(sAddr));
        tDsts.push_back(static_cast<CUdeviceptr>(mappedDst));
        tSizes.push_back(static_cast<std::size_t>(sz));
    }

    CUevent ev = nullptr;
    {
        std::lock_guard<std::mutex> streamLock(mStreamMutex);
        bindContext();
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
        if (copySt != CUDA_SUCCESS || cuEventRecord(ev, mCopyStream) != CUDA_SUCCESS)
        {
            mFreeEvents.push_back(ev);
            if (copySt != CUDA_SUCCESS)
            {
                TLLM_LOG_WARNING("NixlTransferAgent(%s): cuMemcpyBatchAsync to peer %s failed (%s); NIXL fallback",
                    mAgentName.c_str(), peerName.c_str(), cuErrName(copySt).c_str());
            }
            return fallback();
        }
    }
    mSubmitCount.fetch_add(1, std::memory_order_relaxed);
    mTotalBytes.fetch_add(totalBytes, std::memory_order_relaxed);
    return std::make_unique<PostXferFabricStatus>(weak_from_this(), ev);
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
    bindContext();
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
    if (mFreeEvents.size() < kMaxPoolEvents)
    {
        mFreeEvents.push_back(event);
        return;
    }
    if (auto it = std::find(mAllEvents.begin(), mAllEvents.end(), event); it != mAllEvents.end())
    {
        mAllEvents.erase(it);
    }
    bindContext();
    cuEventDestroy(event);
}

} // namespace tensorrt_llm::executor::kv_cache
