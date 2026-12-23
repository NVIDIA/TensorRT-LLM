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
#include <array>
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

//! Every SM kernel runs on this stream, so sm_kernel_max_ctas bounds the CTAs of the agent at any time.
constexpr std::size_t kKernelStream = 0;
//! Uploads the plans of the SM kernel (see enqueueCopyKernel).
constexpr std::size_t kPlanUploadStream = 1;
//! The copy engine uses the streams from this index on, in turn.
constexpr std::size_t kFirstCopyEngineStream = 2;
constexpr std::size_t kCopyEngineStreams = 2;
constexpr std::size_t kStreams = kFirstCopyEngineStream + kCopyEngineStreams;

//! The worker waits this long for work, and looks for idle peers this often.
constexpr std::chrono::milliseconds kWorkerPeriod{1000};
//! stop() polls the copy streams this often.
constexpr std::chrono::milliseconds kStopPollPeriod{1};
//! An import checks every this many chunks that it is still current.
constexpr std::uint32_t kChunksPerCheck = 64;
//! A waiting status first yields this many times, then sleeps kWaitSleep between polls.
constexpr int kWaitSpins = 64;
constexpr std::chrono::microseconds kWaitSleep{50};
//! Copies per cuMemcpyBatchAsync call.
constexpr std::size_t kMaxCopyEngineBatch = 8192;
constexpr double kBytesPerGiB = static_cast<double>(1ULL << 30);

char const* fallbackReasonName(FallbackReason reason) noexcept
{
    switch (reason)
    {
    case FallbackReason::kShuttingDown: return "shutting_down";
    case FallbackReason::kPeerUnknown: return "peer_unknown";
    case FallbackReason::kPeerImporting: return "peer_importing";
    case FallbackReason::kPeerIdle: return "peer_idle";
    case FallbackReason::kImportFailed: return "import_failed";
    case FallbackReason::kMalformedRequest: return "malformed_request";
    case FallbackReason::kSrcNotRegistered: return "src_not_registered";
    case FallbackReason::kDstNotMapped: return "dst_not_mapped";
    case FallbackReason::kEnqueueFailed: return "enqueue_failed";
    }
    return "unknown";
}

char const* copyMethodName(DirectPeerCopyMethod method) noexcept
{
    switch (method)
    {
    case DirectPeerCopyMethod::kAUTO: return "auto";
    case DirectPeerCopyMethod::kCOPY_ENGINE: return "copy_engine";
    case DirectPeerCopyMethod::kSM_KERNEL: return "sm_kernel";
    }
    return "unknown";
}

char const* copyPathName(bool useSmKernel) noexcept
{
    return useSmKernel ? "SM kernel" : "copy engine";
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

//! The region of `regions` that holds [address, address + length): `hint` when it does, else the first one that does,
//! or nullptr.
template <typename Region>
Region const* findRegion(
    std::vector<Region> const& regions, Region const* hint, std::uint64_t address, std::uint64_t length)
{
    if (hint != nullptr && contains(hint->base, hint->size, address, length))
    {
        return hint;
    }
    auto const found = std::find_if(regions.begin(), regions.end(),
        [&](Region const& region) { return contains(region.base, region.size, address, length); });
    return found == regions.end() ? nullptr : &*found;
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

//! Enqueue `segments` on `stream` in cuMemcpyBatchAsync calls of at most kMaxCopyEngineBatch copies. A failed call can
//! have enqueued part of its batch.
EnqueueResult enqueueCopyEngineBatches(CopySegments& segments, CUstream stream) noexcept
{
    CUmemcpyAttributes attributes{};
    attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    attributes.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    std::size_t attributeIndex = 0;
    for (std::size_t first = 0; first < segments.sizes.size(); first += kMaxCopyEngineBatch)
    {
        CUresult const result = cuMemcpyBatchAsync(segments.dsts.data() + first, segments.srcs.data() + first,
            segments.sizes.data() + first, std::min(kMaxCopyEngineBatch, segments.sizes.size() - first), &attributes,
            &attributeIndex, 1, stream);
        if (result != CUDA_SUCCESS)
        {
            return {"cuMemcpyBatchAsync", result};
        }
    }
    return {};
}

//! The status of one direct write: an event behind the copy on its stream. It keeps no mapping alive. The worker
//! unmaps a retired mapping only after the copy streams finish the work queued before the retirement.
class DirectStatus final : public TransferStatus
{
public:
    //! `description` names the write in the WARNING about a failure.
    DirectStatus(std::shared_ptr<CUctx_st> context, std::string description)
        : mContext{std::move(context)}
        , mDescription{std::move(description)}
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

    //! Take the result of the stream calls of the write, and record `event` on `stream` behind them. Without the event,
    //! nothing proves that the write is over, so the status reports an unquiesced failure. It does not wait for the
    //! stream, because the caller holds the submission locks. Call it once, with the context current and in relaxed
    //! capture mode, before the status is shared. Returns true when the calls and the record succeeded.
    [[nodiscard]] bool arm(CUevent event, CUstream stream, EnqueueResult enqueued) noexcept
    {
        CUresult const recorded = cuEventRecord(event, stream);
        if (recorded == CUDA_SUCCESS)
        {
            mEvent = event;
        }
        else
        {
            (void) cuEventDestroy(event);
        }
        mEnqueued = enqueued.failedCall == nullptr && recorded != CUDA_SUCCESS
            ? EnqueueResult{"cuEventRecord", recorded}
            : enqueued;
        return mEnqueued.failedCall == nullptr;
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

    //! True once the copy is proven complete, also when the write failed. mCompletionProven does not change after
    //! poll() reported a final state.
    [[nodiscard]] bool release() override
    {
        return poll() != TransferState::kIN_PROGRESS && mCompletionProven;
    }

    //! True after the write failed and nothing proves that the copy stopped.
    [[nodiscard]] bool isUnquiesced() const override
    {
        return poll() == TransferState::kFAILURE && !mCompletionProven;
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
        CUresult queried = CUDA_SUCCESS;
        if (mEvent != nullptr)
        {
            ScopedContext scope(mContext.get());
            RelaxedCaptureMode relaxed;
            queried = cuEventQuery(mEvent);
            if (queried == CUDA_ERROR_NOT_READY)
            {
                return TransferState::kIN_PROGRESS;
            }
            mCompletionProven = queried == CUDA_SUCCESS;
        }
        mState
            = mCompletionProven && mEnqueued.failedCall == nullptr ? TransferState::kSUCCESS : TransferState::kFAILURE;
        if (mState == TransferState::kFAILURE)
        {
            mMessage = failureMessage(queried);
            TLLM_LOG_WARNING("%s failed (%s)", mDescription.c_str(), mMessage.c_str());
        }
        return mState;
    }

    //! `queried` is the result of the event query, when the status has an event.
    std::string failureMessage(CUresult queried) const
    {
        std::string message = "direct peer copy: ";
        if (mEnqueued.failedCall != nullptr)
        {
            message += std::string(mEnqueued.failedCall) + " failed: " + cuResultName(mEnqueued.result) + "; ";
        }
        if (mCompletionProven)
        {
            return message + "the write is over";
        }
        message += "completion cannot be proven";
        return mEvent != nullptr ? message + ": " + cuResultName(queried) : message;
    }

    std::shared_ptr<CUctx_st> mContext;
    std::string mDescription;
    CUevent mEvent{nullptr};
    EnqueueResult mEnqueued;

    mutable std::mutex mMutex;
    mutable TransferState mState{TransferState::kIN_PROGRESS};
    mutable bool mCompletionProven{false};
    mutable std::string mMessage;
};

} // namespace

struct DirectPeerCopy::DeviceResources
{
    //! The primary context of the device, retained while this object or the status of a write lives.
    std::shared_ptr<CUctx_st> context;
    std::array<CUstream, kStreams> streams{};
    //! The plan buffers of the SM kernel. Stream order makes their reuse safe.
    CUmemoryPool planPool{nullptr};
    CopyKernel copyKernel;
    std::string pciBusId;

    DeviceResources() = default;
    DeviceResources(DeviceResources const&) = delete;
    DeviceResources& operator=(DeviceResources const&) = delete;

    //! The driver frees a stream or the pool that still has work when the work completes.
    ~DeviceResources()
    {
        if (!context)
        {
            return;
        }
        ScopedContext scope(context.get());
        RelaxedCaptureMode relaxed;
        for (CUstream stream : streams)
        {
            if (stream != nullptr)
            {
                (void) cuStreamDestroy(stream);
            }
        }
        if (planPool != nullptr)
        {
            (void) cuMemPoolDestroy(planPool);
        }
    }

    //! Set up device `deviceId`. Returns an empty string, or what failed.
    [[nodiscard]] std::string setUp(int deviceId)
    {
        CUdevice device = 0;
        CUcontext primary = nullptr;
        CUresult result = cuInit(0);
        result = result == CUDA_SUCCESS ? cuDeviceGet(&device, deviceId) : result;
        result = result == CUDA_SUCCESS ? cuDevicePrimaryCtxRetain(&primary, device) : result;
        if (result != CUDA_SUCCESS)
        {
            return cuResultName(result);
        }
        context.reset(primary, [device](CUcontext) { (void) cuDevicePrimaryCtxRelease(device); });
        ScopedContext scope(primary);
        RelaxedCaptureMode relaxed;
        for (auto& stream : streams)
        {
            result = result == CUDA_SUCCESS ? cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) : result;
        }
        std::array<char, kPciBusIdBytes> busId{};
        result = result == CUDA_SUCCESS ? cuDeviceGetPCIBusId(busId.data(), static_cast<int>(busId.size()), device)
                                        : result;
        result = result == CUDA_SUCCESS ? createPlanPool(device, &planPool) : result;
        if (result != CUDA_SUCCESS)
        {
            return cuResultName(result);
        }
        pciBusId = busId.data();
        // Here and not at the first launch: the lookup can load the module, which a graph capture refuses.
        return getCopyKernel(device, &copyKernel);
    }
};

std::unique_ptr<DirectPeerCopy> DirectPeerCopy::create(
    DirectPeerCopyConfig const& config, std::string agentName, int deviceId)
{
    if (!config.enable)
    {
        return nullptr;
    }
    auto device = std::make_unique<DeviceResources>();
    if (std::string const error = device->setUp(deviceId); !error.empty())
    {
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): direct peer copy is not available on device %d (%s); writes use bounce or NIXL",
            agentName.c_str(), deviceId, error.c_str());
        return nullptr;
    }
    std::unique_ptr<DirectPeerCopy> created(
        new DirectPeerCopy(config, std::move(agentName), deviceId, std::move(device)));
    TLLM_LOG_INFO(
        "DirectPeerCopy(%s): enabled on device %d (copy_method=%s, copy_engine_min_bytes=%llu, sm_kernel_max_ctas=%u, "
        "idle_unmap_timeout_s=%g, sm_kernel=%s)",
        created->mAgentName.c_str(), deviceId, copyMethodName(config.copyMethod),
        static_cast<unsigned long long>(config.copyEngineMinBytes), config.smKernelMaxCtas, config.idleUnmapTimeoutS,
        created->mDevice->copyKernel.kind == CopyKernelKind::kTmaRing ? "tma_ring" : "register");
    return created;
}

DirectPeerCopy::DirectPeerCopy(
    DirectPeerCopyConfig const& config, std::string agentName, int deviceId, std::unique_ptr<DeviceResources> device)
    : mConfig{config}
    , mAgentName{std::move(agentName)}
    , mDeviceId{deviceId}
    , mDevice{std::move(device)}
    , mExporterId{randomValue<std::uint64_t>()}
    , mSecret{randomValue<ExportSecret>()}
{
    mWorker = std::thread([this] { runWorker(); });
}

DirectPeerCopy::~DirectPeerCopy()
{
    (void) stop();
    // After a failed stop(), the peers stay mapped: a copy can still use them.
    stopWorker();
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
    PeerExport exported{mExporterId, mDevice->pciBusId, mSecret, {}};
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
    ScopedContext scope(mDevice->context.get());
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
            reason = "not a VMM allocation: " + cuResultName(result);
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
        std::string const chunk = "chunk " + std::to_string(region.chunkCount);
        if (result != CUDA_SUCCESS)
        {
            reason = "reading the properties of " + chunk + " failed: " + cuResultName(result);
            return std::nullopt;
        }
        if (prop.location.id != mDeviceId)
        {
            reason = chunk + " is on another device";
            return std::nullopt;
        }
        if (chunkSize != region.chunkSize)
        {
            reason = chunk + " differs in size from chunk 0";
            return std::nullopt;
        }
        if (!exportable)
        {
            reason = chunk + " cannot export a " + handleKindName(region.kind) + " handle"
                + (region.kind == HandleKind::kFabric ? ": " + cuResultName(fabricResult) : std::string{});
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
    ScopedContext scope(mDevice->context.get());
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
    if (mStopped || (it != mPeers.end() && it->second.encodedExport == peerExport))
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
        peer.encodedExport = peerExport;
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

std::optional<FallbackReason> DirectPeerCopy::peerRejectReasonLocked(Peer const* peer) const
{
    if (mStopped)
    {
        return FallbackReason::kShuttingDown;
    }
    if (peer == nullptr)
    {
        return FallbackReason::kPeerUnknown;
    }
    switch (peer->state)
    {
    case PeerState::kReady: return std::nullopt;
    case PeerState::kImporting: return FallbackReason::kPeerImporting;
    case PeerState::kIdle: return FallbackReason::kPeerIdle;
    case PeerState::kFailed: return FallbackReason::kImportFailed;
    }
    return FallbackReason::kPeerUnknown;
}

std::unique_ptr<TransferStatus> DirectPeerCopy::trySubmit(TransferRequest const& request)
{
    std::string const& name = request.getRemoteName();
    std::optional<FallbackReason> fallback;
    {
        std::shared_lock<std::shared_mutex> lock(mMutex);
        auto const it = mPeers.find(name);
        fallback = peerRejectReasonLocked(it == mPeers.end() ? nullptr : &it->second);
        if (!fallback)
        {
            auto submission = submitLocked(request, it->second);
            if (submission.status)
            {
                return std::move(submission.status);
            }
            fallback = submission.fallback;
        }
    }
    if (*fallback == FallbackReason::kPeerIdle)
    {
        remapIdlePeer(name);
    }
    logFallback(*fallback, name);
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

DirectPeerCopy::WritePlan DirectPeerCopy::planWriteLocked(TransferRequest const& request, Peer const& peer) const
{
    auto const& srcs = request.getSrcDescs().getDescs();
    auto const& dsts = request.getDstDescs().getDescs();
    if (srcs.size() != dsts.size())
    {
        return {.rejected = FallbackReason::kMalformedRequest};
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
            return {.rejected = FallbackReason::kMalformedRequest};
        }
        if (size == 0)
        {
            continue;
        }
        src = findRegion(mLocal, src, from, size);
        dst = findRegion(peer.mapping, dst, to, size);
        if (src == nullptr)
        {
            return {.rejected = FallbackReason::kSrcNotRegistered};
        }
        if (dst == nullptr)
        {
            return {.rejected = FallbackReason::kDstNotMapped};
        }
        pieces.push_back(CopyPiece{from, dst->va + (to - dst->chunkBase), size, src, dst});
        bytes += size;
    }
    return {coalesce(pieces), bytes};
}

DirectPeerCopy::Submission DirectPeerCopy::submitLocked(TransferRequest const& request, Peer& peer)
{
    auto plan = planWriteLocked(request, peer);
    if (plan.rejected)
    {
        return {nullptr, *plan.rejected};
    }
    std::string const& name = request.getRemoteName();
    bool const useSmKernel
        = chooseCopyPath(mConfig.copyMethod, mConfig.copyEngineMinBytes, plan.segments) == CopyPath::kSmKernel;
    TLLM_LOG_DEBUG("DirectPeerCopy(%s): direct write to %s with the %s: %zu descs, %llu B", mAgentName.c_str(),
        name.c_str(), copyPathName(useSmKernel), request.getSrcDescs().getDescs().size(),
        static_cast<unsigned long long>(plan.bytes));

    // Every step that allocates or can fail without an effect comes before the first stream operation.
    auto const kernelPlan = useSmKernel ? buildKernelPlan(plan.segments) : KernelPlan{};
    auto status = std::make_unique<DirectStatus>(
        mDevice->context, "DirectPeerCopy(" + mAgentName + "): a direct write to " + name);
    ScopedContext scope(mDevice->context.get());
    RelaxedCaptureMode relaxed;
    CUevent event = nullptr;
    if (cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
    {
        return {nullptr, FallbackReason::kEnqueueFailed};
    }
    EnqueueResult enqueued;
    CUstream stream = nullptr;
    if (useSmKernel)
    {
        stream = mDevice->streams[kKernelStream];
        auto const launch = enqueueCopyKernel(mDevice->copyKernel, mDevice->planPool, kernelPlan,
            mConfig.smKernelMaxCtas, mDevice->streams[kPlanUploadStream], stream);
        if (launch.failedCall != nullptr)
        {
            // The calls wrote only the plan buffer, so nothing writes the peer, and the write falls back.
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): the copy kernel to %s was not launched: %s failed with %s",
                mAgentName.c_str(), name.c_str(), launch.failedCall, cuResultName(launch.result).c_str());
            (void) cuEventDestroy(event);
            return {nullptr, FallbackReason::kEnqueueFailed};
        }
    }
    else
    {
        stream = mDevice->streams[kFirstCopyEngineStream + mNextCopyEngineStream++ % kCopyEngineStreams];
        // A failed batch call can have written part of the peer, so its failure goes to the status.
        enqueued = enqueueCopyEngineBatches(plan.segments, stream);
    }
    bool const armed = status->arm(event, stream, enqueued);
    countSubmit(peer, name, useSmKernel, plan.bytes, armed);
    return {std::move(status)};
}

void DirectPeerCopy::countSubmit(
    Peer& peer, std::string const& name, bool useSmKernel, std::uint64_t bytes, bool enqueued)
{
    // A write that fails after it enqueued something counts as well: its status reports the failure.
    (useSmKernel ? mSmKernelSubmits : mCopyEngineSubmits).fetch_add(1, std::memory_order_relaxed);
    (useSmKernel ? mSmKernelBytes : mCopyEngineBytes).fetch_add(bytes, std::memory_order_relaxed);
    peer.lastWriteNs.store(nowNanos(), std::memory_order_relaxed);
    if (enqueued && !peer.wroteDirectly.exchange(true, std::memory_order_relaxed))
    {
        TLLM_LOG_INFO("DirectPeerCopy(%s): first direct write to peer %s with the %s", mAgentName.c_str(), name.c_str(),
            copyPathName(useSmKernel));
    }
}

void DirectPeerCopy::logFallback(FallbackReason reason, std::string const& peer)
{
    mFallbacks.fetch_add(1, std::memory_order_relaxed);
    char const* const reasonName = fallbackReasonName(reason);
    TLLM_LOG_WARNING_ONCE(reasonName,
        "DirectPeerCopy(%s): a write to peer %s uses bounce or NIXL (%s). Later writes for this reason log at DEBUG "
        "level.",
        mAgentName.c_str(), peer.c_str(), reasonName);
    TLLM_LOG_DEBUG("DirectPeerCopy(%s): a write to peer %s uses bounce or NIXL (%s)", mAgentName.c_str(), peer.c_str(),
        reasonName);
}

bool DirectPeerCopy::stop(std::chrono::milliseconds timeout)
{
    std::lock_guard<std::mutex> stopLock(mStopMutex);
    if (mStopResult.has_value())
    {
        return *mStopResult;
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
    mStopResult = waitStreamsEmpty(timeout);
    if (!*mStopResult)
    {
        TLLM_LOG_ERROR(
            "DirectPeerCopy(%s): the direct copies are not proven complete after %lld ms; every peer stays mapped",
            mAgentName.c_str(), static_cast<long long>(timeout.count()));
        return false;
    }
    stopWorker();
    std::unique_lock<std::shared_mutex> lock(mMutex);
    for (auto& [name, peer] : mPeers)
    {
        retireLocked(peer);
    }
    mPeers.clear();
    // The copy streams are empty and the worker has exited, so no copy uses a retired region.
    std::lock_guard<std::mutex> workerLock(mWorkerMutex);
    std::for_each(mRetired.begin(), mRetired.end(), unmap);
    mRetired.clear();
    return true;
}

bool DirectPeerCopy::waitStreamsEmpty(std::chrono::milliseconds timeout) const
{
    ScopedContext scope(mDevice->context.get());
    RelaxedCaptureMode relaxed;
    auto const start = Clock::now();
    while (true)
    {
        bool empty = true;
        for (CUstream stream : mDevice->streams)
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
        std::this_thread::sleep_for(kStopPollPeriod);
    }
}

void DirectPeerCopy::runWorker()
{
    (void) cuCtxSetCurrent(mDevice->context.get());
    RelaxedCaptureMode relaxed;
    auto nextIdleScan = Clock::now() + kWorkerPeriod;
    while (true)
    {
        std::optional<ImportJob> job;
        std::vector<MappedRegion> retired;
        {
            std::unique_lock<std::mutex> lock(mWorkerMutex);
            mWorkerCv.wait_for(
                lock, kWorkerPeriod, [this] { return mExitWorker || !mJobs.empty() || !mRetired.empty(); });
            if (mExitWorker)
            {
                return;
            }
            retired.swap(mRetired);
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
}

void DirectPeerCopy::stopWorker()
{
    {
        std::lock_guard<std::mutex> lock(mWorkerMutex);
        mExitWorker = true;
    }
    mWorkerCv.notify_one();
    if (mWorker.joinable())
    {
        mWorker.join();
    }
}

CUresult DirectPeerCopy::waitQueuedCopies() const
{
    for (CUstream stream : mDevice->streams)
    {
        if (CUresult const result = cuStreamSynchronize(stream); result != CUDA_SUCCESS)
        {
            return result;
        }
    }
    return CUDA_SUCCESS;
}

void DirectPeerCopy::unmapAfterCopies(std::vector<MappedRegion> const& regions) const
{
    // A copy that uses a retired region was enqueued before the retirement, so before this wait.
    CUresult const result = waitQueuedCopies();
    if (result != CUDA_SUCCESS)
    {
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): the copies before %zu retired peer regions are not proven complete (%s); the regions "
            "stay mapped",
            mAgentName.c_str(), regions.size(), cuResultName(result).c_str());
        return;
    }
    std::for_each(regions.begin(), regions.end(), unmap);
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

    // The regions that the import mapped. No copy used a mapping that is not published, so the regions that stay
    // here are unmapped at once, also when the import fails.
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
    bool const posixFd = std::any_of(exported.regions.begin(), exported.regions.end(),
        [](ExportedRegion const& region) { return region.kind == HandleKind::kPosixFd; });
    // A POSIX_FD peer runs on this host. Over PCIe, a direct copy gains nothing and risks IOMMU faults.
    if (posixFd && exported.pciBusId != mDevice->pciBusId)
    {
        error = nvlinkPathError(mDevice->pciBusId, exported.pciBusId);
    }
    for (auto region = exported.regions.begin(); error.empty() && region != exported.regions.end(); ++region)
    {
        error = mapRegion(job, *region, mapping.regions.emplace_back());
        chunks += region->chunkCount;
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
        static_cast<unsigned long long>(chunks), static_cast<double>(bytes) / kBytesPerGiB,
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
        return "cuMemAddressReserve failed: " + cuResultName(result);
    }
    mapped.reservedBytes = span;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = mDeviceId;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    // POSIX_FD: the file descriptors fetched for the next chunks, the next one last.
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
            return "cuMemImportFromShareableHandle failed: " + cuResultName(result);
        }
        CUdeviceptr const chunk = mapped.va + static_cast<CUdeviceptr>(i) * region.chunkSize;
        result = cuMemMap(chunk, region.chunkSize, 0, handle, 0);
        // The mapping keeps its own reference to the memory.
        (void) cuMemRelease(handle);
        if (result != CUDA_SUCCESS)
        {
            return "cuMemMap failed: " + cuResultName(result);
        }
        mapped.mappedBytes += region.chunkSize;
        result = cuMemSetAccess(chunk, region.chunkSize, &access, 1);
        if (result != CUDA_SUCCESS)
        {
            return "cuMemSetAccess failed: " + cuResultName(result);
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
    std::chrono::duration<double> const idleTimeout{mConfig.idleUnmapTimeoutS};
    std::int64_t const now = nowNanos();
    std::unique_lock<std::shared_mutex> lock(mMutex);
    for (auto& [name, peer] : mPeers)
    {
        std::chrono::nanoseconds const idle{now - peer.lastWriteNs.load(std::memory_order_relaxed)};
        if (!mStopped && peer.state == PeerState::kReady && idle >= idleTimeout)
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
