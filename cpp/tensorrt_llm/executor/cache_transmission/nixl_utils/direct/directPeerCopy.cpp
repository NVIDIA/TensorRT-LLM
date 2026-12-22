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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopy.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/nvmlWrapper.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fdExchange.h"

#include <nvml.h>
#include <sys/random.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <limits>
#include <system_error>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

using Clock = std::chrono::steady_clock;

//! The worker waits this long for work, and looks for idle peers this often.
constexpr std::chrono::milliseconds kWorkerPeriod{1000};
//! While the worker waits for the copies before an unmap, it polls them this often.
constexpr std::chrono::milliseconds kCopyPollPeriod{1};
//! An import checks every this many chunks that it is still current.
constexpr std::uint32_t kChunksPerCheck = 64;
//! A waiting status first yields this many times, then sleeps kWaitSleep between polls.
constexpr int kWaitSpins = 64;
constexpr std::chrono::microseconds kWaitSleep{50};
//! Copies per cuMemcpyBatchAsync call.
constexpr std::size_t kMaxCopyEngineBatch = 8192;
//! The fallback reason of a write to an idle peer. trySubmit compares the pointer to start a new import.
constexpr char kPeerIdle[] = "peer_idle";

std::string errorName(CUresult result)
{
    char const* name = nullptr;
    return cuGetErrorName(result, &name) == CUDA_SUCCESS && name != nullptr
        ? std::string(name)
        : "CUresult(" + std::to_string(static_cast<int>(result)) + ")";
}

std::int64_t nowNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

//! A value of random bytes from the random source of the kernel. Throws std::system_error when the source fails.
template <typename T>
T randomValue()
{
    // A request of at most 256 bytes gets all of them or fails.
    static_assert(sizeof(T) <= 256);
    T value{};
    if (::getrandom(&value, sizeof(T), 0) != static_cast<ssize_t>(sizeof(T)))
    {
        throw std::system_error(errno, std::generic_category(), "getrandom");
    }
    return value;
}

//! Whether [address, address + length) lies in [base, base + size). No sum in the check can overflow.
bool contains(std::uint64_t base, std::uint64_t size, std::uint64_t address, std::uint64_t length)
{
    return address >= base && address - base <= size && length <= size - (address - base);
}

//! Makes `context` current on this thread while the object lives. The threads of a caller can have another context
//! or none.
class ScopedContext
{
public:
    explicit ScopedContext(CUcontext context) noexcept
        : mPushed{cuCtxPushCurrent(context) == CUDA_SUCCESS}
    {
    }

    ~ScopedContext()
    {
        CUcontext popped = nullptr;
        if (mPushed)
        {
            (void) cuCtxPopCurrent(&popped);
        }
    }

    ScopedContext(ScopedContext const&) = delete;
    ScopedContext& operator=(ScopedContext const&) = delete;

private:
    bool mPushed;
};

//! While it lives, the calling thread can make calls that a CUDA graph capture in global mode on another thread
//! refuses. Such a refusal also invalidates that capture. The transport makes these calls only on its own streams,
//! events and memory, which no capture uses.
class RelaxedCaptureMode
{
public:
    RelaxedCaptureMode() noexcept
    {
        (void) cuThreadExchangeStreamCaptureMode(&mMode);
    }

    ~RelaxedCaptureMode()
    {
        (void) cuThreadExchangeStreamCaptureMode(&mMode);
    }

    RelaxedCaptureMode(RelaxedCaptureMode const&) = delete;
    RelaxedCaptureMode& operator=(RelaxedCaptureMode const&) = delete;

private:
    CUstreamCaptureMode mMode{CU_STREAM_CAPTURE_MODE_RELAXED};
};

//! Why NVML does not show an NVLink path between the GPUs with these PCI bus ids, or an empty string when it shows one.
std::string nvlinkPathError(std::string const& busIdA, std::string const& busIdB)
{
    std::optional<tensorrt_llm::common::NvmlManager> nvml;
    try
    {
        nvml.emplace();
    }
    catch (std::exception const& e)
    {
        return std::string("NVML is not available, so the NVLink path cannot be checked: ") + e.what();
    }
    auto const& wrapper = nvml->wrapper();
    nvmlDevice_t deviceA{};
    nvmlDevice_t deviceB{};
    nvmlGpuP2PStatus_t status = NVML_P2P_STATUS_UNKNOWN;
    nvmlReturn_t result = wrapper.nvmlDeviceGetHandleByPciBusId(busIdA.c_str(), &deviceA);
    result = result == NVML_SUCCESS ? wrapper.nvmlDeviceGetHandleByPciBusId(busIdB.c_str(), &deviceB) : result;
    result = result == NVML_SUCCESS
        ? wrapper.nvmlDeviceGetP2PStatus(deviceA, deviceB, NVML_P2P_CAPS_INDEX_NVLINK, &status)
        : result;
    std::string const path = "NVLink path from GPU " + busIdA + " to GPU " + busIdB;
    if (result != NVML_SUCCESS)
    {
        return "NVML cannot check the " + path + ": " + wrapper.nvmlErrorString(result);
    }
    return status == NVML_P2P_STATUS_OK ? std::string{} : "NVML reports no " + path;
}

//! The status of one direct write: an event behind the copy on its stream. It keeps no mapping alive. The worker
//! unmaps a retired mapping only after the copy streams finish the work queued before the retirement.
class DirectStatus final : public TransferStatus
{
public:
    //! `what` names the write in the WARNING about a failure.
    DirectStatus(std::shared_ptr<CUctx_st> context, std::shared_ptr<std::atomic<bool>> peerFailed, std::string what)
        : mContext{std::move(context)}
        , mPeerFailed{std::move(peerFailed)}
        , mWhat{std::move(what)}
    {
    }

    ~DirectStatus() override
    {
        // The driver releases a pending event when it completes.
        if (mEvent != nullptr)
        {
            ScopedContext scope(mContext.get());
            (void) cuEventDestroy(mEvent);
        }
    }

    DirectStatus(DirectStatus const&) = delete;
    DirectStatus& operator=(DirectStatus const&) = delete;

    //! Take the result of the stream operations of the write: `failedCall` names the one that failed, or is nullptr.
    //! Record `event` on `stream` behind them. Without the event, nothing proves that the write is over, so the status
    //! reports an unquiesced failure. The status does not drain the stream: the caller holds the submission locks, and
    //! a stalled copy would then block shutdown. Call it once, with the context current and in relaxed capture mode,
    //! before the status is shared. Returns true when the stream operations and the record succeeded.
    [[nodiscard]] bool arm(CUevent event, CUstream stream, char const* failedCall, CUresult failedResult) noexcept
    {
        CUresult const recorded = cuEventRecord(event, stream);
        mFailedCall = failedCall != nullptr || recorded == CUDA_SUCCESS ? failedCall : "cuEventRecord";
        mFailedResult = failedCall != nullptr ? failedResult : recorded;
        if (recorded == CUDA_SUCCESS)
        {
            mEvent = event;
        }
        else
        {
            (void) cuEventDestroy(event);
            mUnrecorded = recorded;
        }
        if (mFailedCall != nullptr)
        {
            mPeerFailed->store(true);
        }
        return mFailedCall == nullptr;
    }

    [[nodiscard]] bool isCompleted() const override
    {
        return poll() == TransferState::kSUCCESS;
    }

    TransferState wait(int64_t timeoutMs) const override
    {
        auto const start = Clock::now();
        for (int polls = 0;; ++polls)
        {
            auto const state = poll();
            if (state != TransferState::kIN_PROGRESS
                || (timeoutMs >= 0
                    && std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count()
                        >= timeoutMs))
            {
                return state;
            }
            if (polls < kWaitSpins)
            {
                std::this_thread::yield();
            }
            else
            {
                std::this_thread::sleep_for(kWaitSleep);
            }
        }
    }

    //! True once the copy is proven complete, also when the write failed. mProven does not change after poll()
    //! reported a final state.
    [[nodiscard]] bool release() override
    {
        return poll() != TransferState::kIN_PROGRESS && mProven;
    }

    //! True after the write failed and nothing proves that the copy stopped.
    [[nodiscard]] bool isUnquiesced() const override
    {
        return poll() == TransferState::kFAILURE && !mProven;
    }

    [[nodiscard]] std::string getLastStatusStr() const override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return mMessage;
    }

private:
    TransferState poll() const
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mState != TransferState::kIN_PROGRESS)
        {
            return mState;
        }
        CUresult result = mUnrecorded;
        if (mEvent != nullptr)
        {
            ScopedContext scope(mContext.get());
            RelaxedCaptureMode relaxed;
            result = cuEventQuery(mEvent);
            if (result == CUDA_ERROR_NOT_READY)
            {
                return TransferState::kIN_PROGRESS;
            }
        }
        mProven = result == CUDA_SUCCESS;
        mState = mProven && mFailedCall == nullptr ? TransferState::kSUCCESS : TransferState::kFAILURE;
        if (mState == TransferState::kFAILURE)
        {
            mMessage = "direct peer copy: "
                + (mFailedCall != nullptr ? std::string(mFailedCall) + " failed: " + errorName(mFailedResult) + "; "
                                          : "")
                + (mProven ? "the write is over" : "completion cannot be proven: " + errorName(result));
            mPeerFailed->store(true);
            TLLM_LOG_WARNING("%s failed (%s); later writes to the peer use bounce or NIXL until it loads a new export",
                mWhat.c_str(), mMessage.c_str());
        }
        return mState;
    }

    std::shared_ptr<CUctx_st> mContext;
    std::shared_ptr<std::atomic<bool>> mPeerFailed;
    std::string mWhat;
    CUevent mEvent{nullptr};
    //! The error of cuEventRecord when the event is not recorded.
    CUresult mUnrecorded{CUDA_SUCCESS};
    char const* mFailedCall{nullptr};
    CUresult mFailedResult{CUDA_SUCCESS};

    mutable std::mutex mMutex;
    mutable TransferState mState{TransferState::kIN_PROGRESS};
    mutable bool mProven{false};
    mutable std::string mMessage;
};

} // namespace

std::unique_ptr<DirectPeerCopy> DirectPeerCopy::create(
    DirectPeerCopyConfig const& config, std::string agentName, int deviceId)
{
    if (!config.enable)
    {
        return nullptr;
    }
    auto const unavailable = [&](std::string const& why)
    {
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): direct peer copy is not available on device %d (%s); writes use bounce or NIXL",
            agentName.c_str(), deviceId, why.c_str());
        return std::unique_ptr<DirectPeerCopy>{};
    };
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUresult result = cuInit(0);
    result = result == CUDA_SUCCESS ? cuDeviceGet(&device, deviceId) : result;
    result = result == CUDA_SUCCESS ? cuDevicePrimaryCtxRetain(&context, device) : result;
    if (result != CUDA_SUCCESS)
    {
        return unavailable(errorName(result));
    }
    std::shared_ptr<CUctx_st> retained(context, [device](CUcontext) { (void) cuDevicePrimaryCtxRelease(device); });
    ScopedContext scope(context);
    RelaxedCaptureMode relaxed;
    std::array<CUstream, kStreams> streams{};
    for (auto& stream : streams)
    {
        result = result == CUDA_SUCCESS ? cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) : result;
    }
    std::array<char, 32> busId{};
    result
        = result == CUDA_SUCCESS ? cuDeviceGetPCIBusId(busId.data(), static_cast<int>(busId.size()), device) : result;
    CUmemoryPool planPool = nullptr;
    result = result == CUDA_SUCCESS ? createPlanPool(device, &planPool) : result;
    CopyKernel kernel;
    // Here and not at the first launch: the lookup can load the module, which a graph capture refuses.
    std::string error = result == CUDA_SUCCESS ? getCopyKernel(device, &kernel) : errorName(result);
    std::unique_ptr<DirectPeerCopy> created;
    if (error.empty())
    {
        try
        {
            // The constructor gets a copy of `retained`. Thus the context stays retained for the cleanup below.
            created.reset(
                new DirectPeerCopy(config, agentName, deviceId, busId.data(), retained, streams, kernel, planPool));
        }
        catch (std::exception const& e)
        {
            error = e.what();
        }
    }
    if (created)
    {
        char const* const methods[] = {"auto", "copy_engine", "sm_kernel"};
        TLLM_LOG_INFO(
            "DirectPeerCopy(%s): enabled on device %d (copy_method=%s, copy_engine_min_bytes=%llu, "
            "sm_kernel_max_ctas=%u, idle_unmap_timeout_s=%g, sm_kernel=%s)",
            agentName.c_str(), deviceId, methods[static_cast<int>(config.copyMethod)],
            static_cast<unsigned long long>(config.copyEngineMinBytes), config.smKernelMaxCtas,
            config.idleUnmapTimeoutS, kernel.kind == CopyKernelKind::kTmaRing ? "tma_ring" : "register");
        return created;
    }
    if (planPool != nullptr)
    {
        (void) cuMemPoolDestroy(planPool);
    }
    for (CUstream stream : streams)
    {
        if (stream != nullptr)
        {
            (void) cuStreamDestroy(stream);
        }
    }
    return unavailable(error);
}

DirectPeerCopy::DirectPeerCopy(DirectPeerCopyConfig const& config, std::string agentName, int deviceId,
    std::string pciBusId, std::shared_ptr<CUctx_st> context, std::array<CUstream, kStreams> streams,
    CopyKernel copyKernel, CUmemoryPool planPool)
    : mConfig{config}
    , mAgentName{std::move(agentName)}
    , mDeviceId{deviceId}
    , mPciBusId{std::move(pciBusId)}
    , mExporterId{randomValue<std::uint64_t>()}
    , mSecret{randomValue<ExportSecret>()}
    , mContext{std::move(context)}
    , mStreams{streams}
    , mCopyKernel{copyKernel}
    , mPlanPool{planPool}
{
    mWorker = std::thread([this] { runWorker(); });
}

DirectPeerCopy::~DirectPeerCopy()
{
    if (stop())
    {
        ScopedContext scope(mContext.get());
        RelaxedCaptureMode relaxed;
        for (CUstream stream : mStreams)
        {
            (void) cuStreamDestroy(stream);
        }
        (void) cuMemPoolDestroy(mPlanPool);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mWorkerMutex);
        mWorkerExit = WorkerExit::kKeepMappings;
    }
    mWorkerCv.notify_one();
    mWorker.join();
    // A copy may still use the streams and the plan pool, so the context stays retained.
    static_cast<void>(new std::shared_ptr<CUctx_st>(mContext));
}

void DirectPeerCopy::onRegisterMemory(RegisterDescs const& descs)
{
    if (descs.getType() != MemoryType::kVRAM)
    {
        return;
    }
    for (auto const& desc : descs.getDescs())
    {
        std::uint64_t const base = desc.getAddr();
        std::uint64_t const size = desc.getLen();
        if (desc.getDeviceId() != static_cast<std::uint32_t>(mDeviceId) || size == 0
            || size > std::numeric_limits<std::uint64_t>::max() - base)
        {
            continue;
        }
        std::string reason;
        LocalRegion region{base, size, probeExport(base, size, reason)};
        std::unique_lock<std::shared_mutex> lock(mMutex);
        if (mStopped)
        {
            return;
        }
        if (region.exported && region.exported->kind == HandleKind::kPosixFd && !mHandleServer)
        {
            mHandleServer = HandleServer::start(
                mExporterId, mSecret, [this](FdRequest const& request) { return exportFds(request); }, reason);
            if (!mHandleServer)
            {
                region.exported.reset();
                reason = "the POSIX_FD handle server did not start: " + reason;
            }
        }
        if (region.exported)
        {
            region.exported->epoch = ++mNextEpoch;
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): exporting VRAM region 0x%llx (%llu B, %u chunks) via %s",
                mAgentName.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                region.exported->chunkCount, handleKindName(region.exported->kind));
        }
        else
        {
            TLLM_LOG_WARNING_ONCE("direct_peer_copy_region_not_exported",
                "DirectPeerCopy(%s): VRAM region 0x%llx (%llu B) is not exported (%s); peers write it through bounce "
                "or NIXL. Other regions that are not exported log at DEBUG level.",
                mAgentName.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                reason.c_str());
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): VRAM region 0x%llx is not exported (%s)", mAgentName.c_str(),
                static_cast<unsigned long long>(base), reason.c_str());
        }
        std::erase_if(mLocal, [&](LocalRegion const& local) { return local.base == base && local.size == size; });
        mLocal.push_back(std::move(region));
    }
}

void DirectPeerCopy::onDeregisterMemory(RegisterDescs const& descs)
{
    if (descs.getType() != MemoryType::kVRAM)
    {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(mMutex);
    for (auto const& desc : descs.getDescs())
    {
        std::uint64_t const base = desc.getAddr();
        std::uint64_t const end = base + desc.getLen();
        if (desc.getDeviceId() == static_cast<std::uint32_t>(mDeviceId) && base < end)
        {
            std::erase_if(
                mLocal, [&](LocalRegion const& local) { return local.base < end && base < local.base + local.size; });
        }
    }
}

std::string DirectPeerCopy::localExport() const
{
    PeerExport exported{mExporterId, mPciBusId, mSecret, {}};
    std::shared_lock<std::shared_mutex> lock(mMutex);
    for (auto const& region : mLocal)
    {
        if (region.exported)
        {
            exported.regions.push_back(*region.exported);
        }
    }
    return exported.regions.empty() ? std::string{} : encodeExport(exported);
}

std::optional<ExportedRegion> DirectPeerCopy::probeExport(
    std::uint64_t base, std::uint64_t size, std::string& reason) const
{
    ScopedContext scope(mContext.get());
    RelaxedCaptureMode relaxed;
    ExportedRegion region{base, size};
    // Precondition: each chunk maps its allocation from offset 0. The importer maps bytes [0, chunkSize) of the
    // allocation, so it then sees the bytes that the chunk shows here. cuMemMap accepts only offset 0, and no driver
    // call reports the offset of a mapping.
    for (std::uint64_t address = base; address < base + size; ++region.chunkCount)
    {
        CUdeviceptr chunkBase = 0;
        std::size_t chunkSize = 0;
        CUmemGenericAllocationHandle handle = 0;
        CUresult result = cuMemGetAddressRange(&chunkBase, &chunkSize, static_cast<CUdeviceptr>(address));
        result = result == CUDA_SUCCESS ? cuMemRetainAllocationHandle(&handle, reinterpret_cast<void*>(chunkBase))
                                        : result;
        if (result != CUDA_SUCCESS)
        {
            reason = "not a VMM allocation: " + errorName(result);
            return std::nullopt;
        }
        CUmemAllocationProp prop{};
        result = cuMemGetAllocationPropertiesFromHandle(&prop, handle);
        FabricHandle fabric{};
        static_assert(sizeof(CUmemFabricHandle) == sizeof(FabricHandle));
        CUresult fabricResult = CUDA_ERROR_NOT_SUPPORTED;
        if ((prop.requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC) != 0
            && (region.chunkCount == 0 || region.kind == HandleKind::kFabric))
        {
            fabricResult = cuMemExportToShareableHandle(fabric.data(), handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
        }
        (void) cuMemRelease(handle);
        if (region.chunkCount == 0)
        {
            // The first chunk decides the handle kind: FABRIC when it can export a FABRIC handle, else POSIX_FD.
            region.kind = fabricResult == CUDA_SUCCESS ? HandleKind::kFabric : HandleKind::kPosixFd;
            region.chunkBase = chunkBase;
            region.chunkSize = chunkSize;
        }
        bool const exportable = region.kind == HandleKind::kFabric
            ? fabricResult == CUDA_SUCCESS
            : (prop.requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) != 0;
        if (result != CUDA_SUCCESS || prop.location.id != mDeviceId || chunkSize != region.chunkSize
            || chunkBase != region.chunkBase + region.chunkCount * region.chunkSize || !exportable)
        {
            reason = "chunk " + std::to_string(region.chunkCount)
                + " is on another device, differs in size from chunk 0, or cannot export the handle (FABRIC: "
                + errorName(fabricResult) + ")";
            return std::nullopt;
        }
        if (region.kind == HandleKind::kFabric)
        {
            region.fabricHandles.push_back(fabric);
        }
        address = chunkBase + chunkSize;
    }
    return region;
}

std::vector<int> DirectPeerCopy::exportFds(FdRequest const& request) const
{
    std::vector<int> fds;
    fds.reserve(request.count);
    std::shared_lock<std::shared_mutex> lock(mMutex);
    auto const local = std::find_if(mLocal.begin(), mLocal.end(),
        [&](LocalRegion const& region)
        {
            return region.base == request.regionBase && region.exported && region.exported->kind == HandleKind::kPosixFd
                && region.exported->epoch == request.epoch;
        });
    if (local == mLocal.end() || request.first >= local->exported->chunkCount
        || request.count > local->exported->chunkCount - request.first)
    {
        return fds;
    }
    ScopedContext scope(mContext.get());
    RelaxedCaptureMode relaxed;
    for (std::uint32_t i = request.first; i < request.first + request.count; ++i)
    {
        CUdeviceptr const chunk = local->exported->chunkBase + std::uint64_t{i} * local->exported->chunkSize;
        CUmemGenericAllocationHandle handle = 0;
        int fd = -1;
        CUresult result = cuMemRetainAllocationHandle(&handle, reinterpret_cast<void*>(chunk));
        if (result == CUDA_SUCCESS)
        {
            result = cuMemExportToShareableHandle(&fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
            (void) cuMemRelease(handle);
        }
        if (result != CUDA_SUCCESS)
        {
            std::for_each(fds.begin(), fds.end(), ::close);
            return {};
        }
        fds.push_back(fd);
    }
    return fds;
}

void DirectPeerCopy::onLoadRemoteAgent(std::string const& name, std::string const& peerExport)
{
    auto decoded = peerExport.empty() ? std::nullopt : decodeExport(peerExport);
    if (!peerExport.empty() && !decoded)
    {
        TLLM_LOG_WARNING_ONCE("direct_peer_copy_unreadable_export",
            "DirectPeerCopy(%s): this build cannot read the direct peer copy export of peer %s; its writes use bounce "
            "or NIXL. Run the same build on every worker.",
            mAgentName.c_str(), name.c_str());
    }
    std::unique_lock<std::shared_mutex> lock(mMutex);
    auto const it = mPeers.find(name);
    if (mStopped || (it != mPeers.end() && it->second.blob == peerExport))
    {
        return;
    }
    if (it != mPeers.end())
    {
        retireLocked(it->second);
        mPeers.erase(it);
    }
    if (decoded)
    {
        Peer& peer = mPeers.try_emplace(name).first->second;
        peer.blob = peerExport;
        peer.exported = std::make_shared<PeerExport const>(std::move(*decoded));
        queueImportLocked(name, peer);
    }
}

void DirectPeerCopy::onInvalidateRemoteAgent(std::string const& name)
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    if (auto const it = mPeers.find(name); it != mPeers.end())
    {
        retireLocked(it->second);
        mPeers.erase(it);
    }
}

void DirectPeerCopy::queueImportLocked(std::string const& name, Peer& peer)
{
    peer.generation = ++mNextGeneration;
    peer.state = PeerState::kImporting;
    {
        std::lock_guard<std::mutex> lock(mWorkerMutex);
        mJobs.push_back(ImportJob{name, peer.generation, peer.exported});
    }
    mWorkerCv.notify_one();
}

void DirectPeerCopy::retireLocked(Peer& peer)
{
    {
        std::lock_guard<std::mutex> lock(mWorkerMutex);
        mRetired.insert(mRetired.end(), peer.mapping.begin(), peer.mapping.end());
    }
    peer.mapping.clear();
    mWorkerCv.notify_one();
}

char const* DirectPeerCopy::peerRejectReasonLocked(Peer const* peer) const
{
    if (mStopped)
    {
        return "shutting_down";
    }
    if (peer == nullptr)
    {
        return "peer_unknown";
    }
    if (peer->writeFailed->load())
    {
        return "write_failed";
    }
    switch (peer->state)
    {
    case PeerState::kReady: return nullptr;
    case PeerState::kImporting: return "peer_importing";
    case PeerState::kIdle: return kPeerIdle;
    case PeerState::kFailed: return "import_failed";
    }
    return "peer_unknown";
}

std::unique_ptr<TransferStatus> DirectPeerCopy::trySubmit(TransferRequest const& request)
{
    std::string const& name = request.getRemoteName();
    char const* reason = nullptr;
    try
    {
        std::shared_lock<std::shared_mutex> lock(mMutex);
        auto const it = mPeers.find(name);
        reason = peerRejectReasonLocked(it == mPeers.end() ? nullptr : &it->second);
        if (reason == nullptr)
        {
            auto submission = submitLocked(request, it->second);
            if (submission.status)
            {
                return std::move(submission.status);
            }
            reason = submission.reason;
        }
    }
    catch (std::exception const& e)
    {
        // submitLocked throws only before its first stream operation, so nothing was enqueued.
        TLLM_LOG_DEBUG("DirectPeerCopy(%s): the write to %s threw before it was enqueued: %s", mAgentName.c_str(),
            name.c_str(), e.what());
        reason = "enqueue_failed";
    }
    if (reason == kPeerIdle)
    {
        remapIdlePeer(name);
    }
    logFallback(reason, name);
    return nullptr;
}

void DirectPeerCopy::remapIdlePeer(std::string const& name)
{
    std::unique_lock<std::shared_mutex> lock(mMutex);
    if (auto const it = mPeers.find(name); !mStopped && it != mPeers.end() && it->second.state == PeerState::kIdle)
    {
        TLLM_LOG_INFO(
            "DirectPeerCopy(%s): peer %s is written again; mapping it again", mAgentName.c_str(), name.c_str());
        queueImportLocked(name, it->second);
    }
}

DirectPeerCopy::Submission DirectPeerCopy::submitLocked(TransferRequest const& request, Peer& peer)
{
    auto const& srcs = request.getSrcDescs().getDescs();
    auto const& dsts = request.getDstDescs().getDescs();
    if (srcs.size() != dsts.size())
    {
        return {nullptr, "malformed_request"};
    }
    std::vector<CopyPiece> pieces;
    pieces.reserve(srcs.size());
    LocalRegion const* src = nullptr;
    MappedRegion const* dst = nullptr;
    std::uint64_t bytes = 0;
    for (std::size_t i = 0; i < srcs.size(); ++i)
    {
        std::uint64_t const from = srcs[i].getAddr();
        std::uint64_t const to = dsts[i].getAddr();
        std::uint64_t const size = srcs[i].getLen();
        if (size != dsts[i].getLen())
        {
            return {nullptr, "malformed_request"};
        }
        if (size == 0)
        {
            continue;
        }
        if (src == nullptr || !contains(src->base, src->size, from, size))
        {
            auto const found = std::find_if(mLocal.begin(), mLocal.end(),
                [&](LocalRegion const& region) { return contains(region.base, region.size, from, size); });
            src = found == mLocal.end() ? nullptr : &*found;
        }
        if (dst == nullptr || !contains(dst->base, dst->size, to, size))
        {
            auto const found = std::find_if(peer.mapping.begin(), peer.mapping.end(),
                [&](MappedRegion const& region) { return contains(region.base, region.size, to, size); });
            dst = found == peer.mapping.end() ? nullptr : &*found;
        }
        if (src == nullptr || dst == nullptr)
        {
            return {nullptr, src == nullptr ? "src_not_registered" : "dst_not_mapped"};
        }
        pieces.push_back(CopyPiece{from, dst->va + (to - dst->chunkBase), size, src, dst});
        bytes += size;
    }
    auto segments = coalesce(pieces);
    bool const kernel = chooseCopyPath(mConfig.copyMethod, mConfig.copyEngineMinBytes, segments) == CopyPath::kSmKernel;
    TLLM_LOG_DEBUG("DirectPeerCopy(%s): direct write to %s with the %s: %zu descs, %llu B", mAgentName.c_str(),
        request.getRemoteName().c_str(), kernel ? "SM kernel" : "copy engine", srcs.size(),
        static_cast<unsigned long long>(bytes));

    // Every step that allocates or can fail without an effect comes before the first stream operation.
    auto const plan = kernel ? buildKernelPlan(segments) : KernelPlan{};
    auto status = std::make_unique<DirectStatus>(
        mContext, peer.writeFailed, "DirectPeerCopy(" + mAgentName + "): a direct write to " + request.getRemoteName());
    ScopedContext scope(mContext.get());
    RelaxedCaptureMode relaxed;
    CUevent event = nullptr;
    if (cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
    {
        return {nullptr, "enqueue_failed"};
    }
    CUstream const stream = kernel
        ? mStreams[kKernelStream]
        : mStreams[kFirstCopyEngineStream + mNextCopyEngineStream++ % (kStreams - kFirstCopyEngineStream)];
    // The write falls back while nothing that writes the peer is enqueued. The plan upload writes only a buffer of this
    // process, so a write whose kernel is not launched falls back. A failed cuMemcpyBatchAsync can have enqueued part
    // of its batch. Thus from the first batch call on, the status reports a failure after the stream is proven done.
    // Nothing below throws.
    char const* failedCall = nullptr;
    CUresult result = CUDA_SUCCESS;
    if (kernel)
    {
        auto const launch = enqueueCopyKernel(
            mCopyKernel, mPlanPool, plan, mConfig.smKernelMaxCtas, mStreams[kPlanUploadStream], stream);
        if (launch.failedCall != nullptr)
        {
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): the copy kernel to %s was not launched: %s failed with %s",
                mAgentName.c_str(), request.getRemoteName().c_str(), launch.failedCall,
                errorName(launch.result).c_str());
            (void) cuEventDestroy(event);
            return {nullptr, "enqueue_failed"};
        }
    }
    CUmemcpyAttributes attributes{};
    attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    attributes.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    std::size_t attributeIndex = 0;
    for (std::size_t first = 0; !kernel && failedCall == nullptr && first < segments.sizes.size();
         first += kMaxCopyEngineBatch)
    {
        result = cuMemcpyBatchAsync(segments.dsts.data() + first, segments.srcs.data() + first,
            segments.sizes.data() + first, std::min(kMaxCopyEngineBatch, segments.sizes.size() - first), &attributes,
            &attributeIndex, 1, stream);
        failedCall = result == CUDA_SUCCESS ? nullptr : "cuMemcpyBatchAsync";
    }
    bool const enqueued = status->arm(event, stream, failedCall, result);
    // A write that fails after it enqueued something counts as well: its status reports the failure.
    (kernel ? mSmKernelSubmits : mCopyEngineSubmits).fetch_add(1, std::memory_order_relaxed);
    (kernel ? mSmKernelBytes : mCopyEngineBytes).fetch_add(bytes, std::memory_order_relaxed);
    peer.lastWriteNs.store(nowNanos(), std::memory_order_relaxed);
    if (enqueued && !peer.wroteDirectly.exchange(true, std::memory_order_relaxed))
    {
        // The write is on its stream, so an exception from the log must not reach trySubmit.
        try
        {
            TLLM_LOG_INFO("DirectPeerCopy(%s): first direct write to peer %s with the %s", mAgentName.c_str(),
                request.getRemoteName().c_str(), kernel ? "SM kernel" : "copy engine");
        }
        catch (std::exception const&)
        {
            // The log is for operators only.
        }
    }
    return {std::move(status), nullptr};
}

void DirectPeerCopy::logFallback(char const* reason, std::string const& peer)
{
    mFallbacks.fetch_add(1, std::memory_order_relaxed);
    // The reasons are a fixed set of literals, so the keys of the WARNINGs are bounded.
    TLLM_LOG_WARNING_ONCE(reason,
        "DirectPeerCopy(%s): a write to peer %s uses bounce or NIXL (%s). Later writes for this reason log at DEBUG "
        "level.",
        mAgentName.c_str(), peer.c_str(), reason);
    TLLM_LOG_DEBUG(
        "DirectPeerCopy(%s): a write to peer %s uses bounce or NIXL (%s)", mAgentName.c_str(), peer.c_str(), reason);
}

bool DirectPeerCopy::stop(std::chrono::milliseconds timeout)
{
    std::lock_guard<std::mutex> stopLock(mStopMutex);
    if (mProven)
    {
        return true;
    }
    std::unique_ptr<HandleServer> handleServer;
    {
        std::unique_lock<std::shared_mutex> lock(mMutex);
        mStopped = true;
        handleServer = std::move(mHandleServer);
    }
    // Peers can no longer fetch the POSIX_FD handles of this agent. The server thread takes mMutex, so it stops
    // without it.
    handleServer.reset();
    if (!waitStreamsEmpty(timeout))
    {
        TLLM_LOG_ERROR(
            "DirectPeerCopy(%s): the direct copies are not proven complete after %lld ms; every peer stays mapped",
            mAgentName.c_str(), static_cast<long long>(timeout.count()));
        return false;
    }
    {
        std::unique_lock<std::shared_mutex> lock(mMutex);
        for (auto& [name, peer] : mPeers)
        {
            retireLocked(peer);
        }
        mPeers.clear();
    }
    {
        std::lock_guard<std::mutex> lock(mWorkerMutex);
        mWorkerExit = WorkerExit::kUnmapAll;
    }
    mWorkerCv.notify_one();
    mWorker.join();
    mProven = true;
    return true;
}

bool DirectPeerCopy::waitStreamsEmpty(std::chrono::milliseconds timeout) const
{
    ScopedContext scope(mContext.get());
    RelaxedCaptureMode relaxed;
    auto const start = Clock::now();
    while (true)
    {
        bool empty = true;
        for (CUstream stream : mStreams)
        {
            CUresult const result = cuStreamQuery(stream);
            if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_READY)
            {
                return false;
            }
            empty = empty && result == CUDA_SUCCESS;
        }
        if (empty || std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start) >= timeout)
        {
            return empty;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void DirectPeerCopy::runWorker()
{
    (void) cuCtxSetCurrent(mContext.get());
    RelaxedCaptureMode relaxed;
    auto nextIdleScan = Clock::now() + kWorkerPeriod;
    //! The retired regions that the worker did not unmap yet. A pass without the proof keeps them for a later pass.
    std::vector<MappedRegion> retired;
    while (true)
    {
        // An exception, for example std::bad_alloc from a log, stops only this pass. Each pass checks the request to
        // exit before it allocates, so a request to exit stops the worker on the next pass.
        try
        {
            std::optional<ImportJob> job;
            {
                std::unique_lock<std::mutex> lock(mWorkerMutex);
                mWorkerCv.wait_for(lock, kWorkerPeriod,
                    [this] { return mWorkerExit != WorkerExit::kRun || !mJobs.empty() || !mRetired.empty(); });
                if (mWorkerExit == WorkerExit::kKeepMappings)
                {
                    return;
                }
                if (mWorkerExit == WorkerExit::kUnmapAll)
                {
                    // stop() proved the copy streams empty after the last write was enqueued.
                    std::for_each(retired.begin(), retired.end(), unmap);
                    std::for_each(mRetired.begin(), mRetired.end(), unmap);
                    mRetired.clear();
                    return;
                }
                retired.insert(retired.end(), mRetired.begin(), mRetired.end());
                mRetired.clear();
                if (!mJobs.empty())
                {
                    job = std::move(mJobs.front());
                    mJobs.pop_front();
                }
            }
            if (!retired.empty())
            {
                unmapAfterCopies(retired);
            }
            if (job)
            {
                importPeer(*job);
            }
            if (Clock::now() >= nextIdleScan)
            {
                unmapIdlePeers();
                nextIdleScan = Clock::now() + kWorkerPeriod;
            }
        }
        catch (std::exception const& e)
        {
            TLLM_LOG_ERROR("DirectPeerCopy(%s): a pass of the worker threw: %s", mAgentName.c_str(), e.what());
        }
    }
}

CUresult DirectPeerCopy::waitQueuedCopies()
{
    std::array<CUevent, kStreams> events{};
    CUresult result = CUDA_SUCCESS;
    for (std::size_t i = 0; i < kStreams && result == CUDA_SUCCESS; ++i)
    {
        result = cuEventCreate(&events[i], CU_EVENT_DISABLE_TIMING);
        result = result == CUDA_SUCCESS ? cuEventRecord(events[i], mStreams[i]) : result;
    }
    auto const toldToKeepMappings = [this]
    {
        std::unique_lock<std::mutex> lock(mWorkerMutex);
        return mWorkerCv.wait_for(lock, kCopyPollPeriod, [this] { return mWorkerExit == WorkerExit::kKeepMappings; });
    };
    for (std::size_t done = 0; result == CUDA_SUCCESS && done < kStreams;)
    {
        CUresult const queried = cuEventQuery(events[done]);
        if (queried == CUDA_SUCCESS)
        {
            ++done;
        }
        else if (queried != CUDA_ERROR_NOT_READY || toldToKeepMappings())
        {
            result = queried;
        }
    }
    for (CUevent event : events)
    {
        if (event != nullptr)
        {
            (void) cuEventDestroy(event);
        }
    }
    return result;
}

void DirectPeerCopy::unmapAfterCopies(std::vector<MappedRegion>& regions)
{
    // A copy that uses a retired region was enqueued before the retirement, so before this wait.
    CUresult const result = waitQueuedCopies();
    if (result != CUDA_SUCCESS)
    {
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): the copies before %zu retired peer regions are not proven complete (%s); the regions "
            "stay mapped until a later proof",
            mAgentName.c_str(), regions.size(), errorName(result).c_str());
        return;
    }
    std::for_each(regions.begin(), regions.end(), unmap);
    regions.clear();
}

bool DirectPeerCopy::isCurrent(ImportJob const& job) const
{
    std::shared_lock<std::shared_mutex> lock(mMutex);
    auto const it = mPeers.find(job.peer);
    return !mStopped && it != mPeers.end() && it->second.generation == job.generation;
}

void DirectPeerCopy::importPeer(ImportJob const& job)
{
    if (!isCurrent(job))
    {
        return;
    }
    auto const started = Clock::now();
    PeerExport const& exported = *job.exported;

    //! The regions that the import mapped. No copy used a mapping that is not published, so the regions that stay
    //! here are unmapped at once, also when the import fails or throws.
    struct Mapping
    {
        std::vector<MappedRegion> regions;

        ~Mapping()
        {
            std::for_each(regions.begin(), regions.end(), unmap);
        }
    } mapping;

    std::uint64_t chunks = 0;
    // Why the peer is not mapped, or empty.
    std::string error;
    try
    {
        bool const posixFd = std::any_of(exported.regions.begin(), exported.regions.end(),
            [](ExportedRegion const& region) { return region.kind == HandleKind::kPosixFd; });
        // A POSIX_FD peer runs on this host. Over PCIe, a direct copy gains nothing and risks IOMMU faults.
        if (posixFd && exported.pciBusId != mPciBusId)
        {
            error = nvlinkPathError(mPciBusId, exported.pciBusId);
        }
        for (auto region = exported.regions.begin(); error.empty() && region != exported.regions.end(); ++region)
        {
            error = mapRegion(job, *region, mapping.regions.emplace_back());
            chunks += region->chunkCount;
        }
    }
    catch (std::exception const& e)
    {
        error = std::string("the import threw: ") + e.what();
    }
    std::unique_lock<std::shared_mutex> lock(mMutex);
    auto const it = mPeers.find(job.peer);
    if (mStopped || it == mPeers.end() || it->second.generation != job.generation)
    {
        // stop() or a newer import replaced this import.
        return;
    }
    Peer& peer = it->second;
    if (!error.empty())
    {
        peer.state = PeerState::kFailed;
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): mapping peer %s failed (%s); its writes use bounce or NIXL until it loads a new "
            "export",
            mAgentName.c_str(), job.peer.c_str(), error.c_str());
        return;
    }
    peer.state = PeerState::kReady;
    // The peer had no mapping while it imported, so `mapping` becomes empty.
    peer.mapping.swap(mapping.regions);
    peer.lastWriteNs.store(nowNanos(), std::memory_order_relaxed);
    std::uint64_t bytes = 0;
    for (auto const& region : peer.mapping)
    {
        bytes += region.mappedBytes;
    }
    TLLM_LOG_INFO("DirectPeerCopy(%s): peer %s mapped via %s: %zu regions, %llu chunks, %.2f GiB in %.0f ms",
        mAgentName.c_str(), job.peer.c_str(), handleKindName(exported.regions.front().kind), peer.mapping.size(),
        static_cast<unsigned long long>(chunks), static_cast<double>(bytes) / static_cast<double>(1ULL << 30),
        std::chrono::duration<double, std::milli>(Clock::now() - started).count());
}

std::string DirectPeerCopy::mapRegion(ImportJob const& job, ExportedRegion const& region, MappedRegion& mapped) const
{
    mapped = MappedRegion{region.base, region.size, region.chunkBase};
    std::size_t const span = region.chunkCount * region.chunkSize;
    // The lowest set bit of the chunk size: the largest power-of-two alignment that every chunk start keeps.
    CUresult result = cuMemAddressReserve(&mapped.va, span, region.chunkSize & (~region.chunkSize + 1), 0, 0);
    if (result != CUDA_SUCCESS)
    {
        mapped.va = 0;
        return "cuMemAddressReserve failed: " + errorName(result);
    }
    mapped.reservedBytes = span;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = mDeviceId;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    //! POSIX_FD: the file descriptors fetched for the next chunks, the next one last.
    struct Fds
    {
        std::vector<int> open;

        ~Fds()
        {
            std::for_each(open.begin(), open.end(), ::close);
        }
    } fds;

    for (std::uint32_t i = 0; i < region.chunkCount; ++i)
    {
        if (i % kChunksPerCheck == 0 && !isCurrent(job))
        {
            return "stop() or a newer import replaced it";
        }
        CUmemGenericAllocationHandle handle = 0;
        if (region.kind == HandleKind::kFabric)
        {
            CUmemFabricHandle fabric{};
            std::memcpy(&fabric, region.fabricHandles[i].data(), sizeof(fabric));
            result = cuMemImportFromShareableHandle(&handle, &fabric, CU_MEM_HANDLE_TYPE_FABRIC);
        }
        else
        {
            if (fds.open.empty())
            {
                FdRequest const request{region.base, region.epoch, i, std::min(kMaxFdsPerFetch, region.chunkCount - i)};
                if (!fetchFds(job.exported->exporterId, job.exported->secret, request, fds.open))
                {
                    return "fetching POSIX_FD handles from the handle server of the peer failed";
                }
                std::reverse(fds.open.begin(), fds.open.end());
            }
            int const fd = fds.open.back();
            fds.open.pop_back();
            result = cuMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(static_cast<std::uintptr_t>(fd)),
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
            ::close(fd);
        }
        if (result != CUDA_SUCCESS)
        {
            return "cuMemImportFromShareableHandle failed: " + errorName(result);
        }
        CUdeviceptr const chunk = mapped.va + static_cast<CUdeviceptr>(i) * region.chunkSize;
        result = cuMemMap(chunk, region.chunkSize, 0, handle, 0);
        // The mapping keeps its own reference to the memory.
        (void) cuMemRelease(handle);
        if (result != CUDA_SUCCESS)
        {
            return "cuMemMap failed: " + errorName(result);
        }
        mapped.mappedBytes += region.chunkSize;
        result = cuMemSetAccess(chunk, region.chunkSize, &access, 1);
        if (result != CUDA_SUCCESS)
        {
            return "cuMemSetAccess failed: " + errorName(result);
        }
    }
    return {};
}

void DirectPeerCopy::unmap(MappedRegion const& region) noexcept
{
    if (region.mappedBytes > 0)
    {
        (void) cuMemUnmap(region.va, region.mappedBytes);
    }
    if (region.va != 0)
    {
        (void) cuMemAddressFree(region.va, region.reservedBytes);
    }
}

void DirectPeerCopy::unmapIdlePeers()
{
    // The negated test also skips NaN.
    if (!(mConfig.idleUnmapTimeoutS > 0.0))
    {
        return;
    }
    std::int64_t const now = nowNanos();
    std::unique_lock<std::shared_mutex> lock(mMutex);
    for (auto& [name, peer] : mPeers)
    {
        double const idleS = static_cast<double>(now - peer.lastWriteNs.load(std::memory_order_relaxed)) * 1e-9;
        if (!mStopped && peer.state == PeerState::kReady && idleS >= mConfig.idleUnmapTimeoutS)
        {
            retireLocked(peer);
            peer.state = PeerState::kIdle;
            TLLM_LOG_INFO("DirectPeerCopy(%s): peer %s was not written for %.0f s; unmapping it until its next write",
                mAgentName.c_str(), name.c_str(), mConfig.idleUnmapTimeoutS);
        }
    }
}

DirectPeerCopyStats DirectPeerCopy::stats() const
{
    DirectPeerCopyStats stats{mSmKernelSubmits.load(), mSmKernelBytes.load(), mCopyEngineSubmits.load(),
        mCopyEngineBytes.load(), mFallbacks.load(), 0};
    std::shared_lock<std::shared_mutex> lock(mMutex);
    stats.mappedPeers = static_cast<std::uint32_t>(std::count_if(
        mPeers.begin(), mPeers.end(), [](auto const& item) { return item.second.state == PeerState::kReady; }));
    return stats;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
