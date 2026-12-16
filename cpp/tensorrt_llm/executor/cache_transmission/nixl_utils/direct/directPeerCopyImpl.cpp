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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopyImpl.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyExecutor.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyPlan.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fallbackReason.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/localMemory.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/peerTable.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/reaper.h"

#include <unistd.h>

#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <random>
#include <shared_mutex>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

//! Used by the destructor when shutdown() was never called.
constexpr std::chrono::milliseconds kDestructorShutdownTimeout{5000};

std::string readBootId()
{
    std::ifstream file("/proc/sys/kernel/random/boot_id");
    std::string id;
    std::getline(file, id);
    while (!id.empty() && std::isspace(static_cast<unsigned char>(id.back())))
    {
        id.pop_back();
    }
    return id;
}

std::uint64_t randomExporterId()
{
    std::random_device device;
    std::uint64_t id = 0;
    while (id == 0)
    {
        id = (static_cast<std::uint64_t>(device()) << 32) ^ device()
            ^ static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())
            ^ (static_cast<std::uint64_t>(::getpid()) << 16);
    }
    return id;
}

char const* methodName(DirectPeerCopyMethod method)
{
    switch (method)
    {
    case DirectPeerCopyMethod::kAUTO: return "auto";
    case DirectPeerCopyMethod::kCOPY_ENGINE: return "copy_engine";
    case DirectPeerCopyMethod::kSM_KERNEL: return "sm_kernel";
    }
    return "unknown";
}

//! "<major>.<minor>" of a CUDA driver version number.
std::string driverVersionText(int version)
{
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

//! Whether this device can create, export and import a FABRIC allocation. It needs IMEX at run time, which the device
//! attribute does not show.
bool fabricRoundTrip(DeviceContext const& device, std::string& reason)
{
    auto const& ops = device.ops();
    ScopedContext scope(device);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device.ordinal();
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    std::size_t granularity = 0;
    CUresult result = ops.memGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    char const* call = "cuMemGetAllocationGranularity(FABRIC)";
    CUmemGenericAllocationHandle handle = 0;
    if (result == CUDA_SUCCESS)
    {
        call = "cuMemCreate(FABRIC)";
        result = ops.memCreate(&handle, granularity, &prop, 0);
    }
    if (result == CUDA_SUCCESS)
    {
        CUmemFabricHandle fabric{};
        call = "cuMemExportToShareableHandle(FABRIC)";
        result = ops.memExportToShareableHandle(&fabric, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
        if (result == CUDA_SUCCESS)
        {
            CUmemGenericAllocationHandle imported = 0;
            call = "cuMemImportFromShareableHandle(FABRIC)";
            result = ops.memImportFromShareableHandle(&imported, &fabric, CU_MEM_HANDLE_TYPE_FABRIC);
            if (result == CUDA_SUCCESS)
            {
                (void) ops.memRelease(imported);
            }
        }
        (void) ops.memRelease(handle);
    }
    if (result != CUDA_SUCCESS)
    {
        reason = std::string(call) + " failed: " + cuErrorName(ops, result);
        return false;
    }
    return true;
}

//! Keeps the background import paused while a NIXL remote load of the agent is in progress.
class RemoteLoad final : public RemoteLoadScope
{
public:
    explicit RemoteLoad(std::shared_ptr<PeerTable> peers)
        : mPeers{std::move(peers)}
    {
        mPeers->remoteLoadStarted();
    }

    ~RemoteLoad() override
    {
        mPeers->remoteLoadFinished();
    }

    RemoteLoad(RemoteLoad const&) = delete;
    RemoteLoad& operator=(RemoteLoad const&) = delete;

private:
    std::shared_ptr<PeerTable> mPeers;
};

//! One request, ready to enqueue.
struct Submission
{
    CopyPath path{CopyPath::kCopyEngine};
    std::vector<CopySegment> segments;
    CopyPins pins;
    //! The peer entry the mappings came from.
    std::uint64_t generation{0};
    std::uint64_t bytes{0};
};

class DirectPeerCopyImpl final : public DirectPeerCopy
{
public:
    struct Capabilities
    {
        bool fabric{false};
        bool posixFd{false};
        int driverVersion{0};
    };

    DirectPeerCopyImpl(DirectPeerCopyConfig const& config, std::string agentName, std::shared_ptr<DeviceContext> device,
        Capabilities capabilities, DirectPeerCopyOptions const& options)
        : mConfig{config}
        , mAgentName{std::move(agentName)}
        , mDevice{std::move(device)}
        , mOptions{options}
    {
        auto const& ops = mDevice->ops();
        ExportHeader header;
        header.exporterId = randomExporterId();
        CUuuid uuid{};
        if (ops.deviceGetUuid(&uuid, mDevice->device()) == CUDA_SUCCESS)
        {
            std::memcpy(header.gpuUuid.data(), uuid.bytes, header.gpuUuid.size());
        }
        std::array<char, 32> busId{};
        if (ops.deviceGetPciBusId(busId.data(), static_cast<int>(busId.size()), mDevice->device()) == CUDA_SUCCESS)
        {
            header.pciBusId = busId.data();
        }
        header.bootId = options.bootId ? *options.bootId : readBootId();
        header.uid = static_cast<std::uint32_t>(::geteuid());
        char address[40];
        std::snprintf(
            address, sizeof(address), "@trtllm-dpc-%016llx", static_cast<unsigned long long>(header.exporterId));
        header.socketAddress = address;

        mReaper = Reaper::start(options.reaperPollInterval);
        mLocal = std::make_unique<LocalMemory>(mDevice, header, capabilities.fabric, capabilities.posixFd, mAgentName);
        PeerTable::Options tableOptions;
        tableOptions.agentName = mAgentName;
        tableOptions.localHeader = header;
        tableOptions.idleUnmapTimeoutS = config.idleUnmapTimeoutS;
        tableOptions.idleScanPeriod = options.idleScanPeriod;
        tableOptions.fdFetchTimeout = options.fdFetchTimeout;
        mPeers = std::make_shared<PeerTable>(std::move(tableOptions), mDevice, mReaper);
    }

    //! Second construction step: the part that can fail. Sets `error` on failure.
    [[nodiscard]] bool startExecutor(std::string& error)
    {
        mExecutor = CopyExecutor::create(mDevice, mReaper, mConfig.smKernelMaxCtas, error);
        return mExecutor != nullptr;
    }

    ~DirectPeerCopyImpl() override
    {
        auto const state = currentState();
        if (state != State::kShutDown && state != State::kShutDownUnproven)
        {
            (void) shutdown(kDestructorShutdownTimeout);
        }
        mPeers->stopImports();
        mReaper->stop();
    }

    void onRegisterMemory(RegisterDescs const& descs) override
    {
        try
        {
            mLocal->add(descs);
        }
        catch (std::exception const& e)
        {
            TLLM_LOG_WARNING("DirectPeerCopy(%s): registering memory failed (%s); it is not a copy source",
                mAgentName.c_str(), e.what());
        }
    }

    bool onDeregisterMemory(RegisterDescs const& descs) override
    {
        return mLocal->remove(descs, mOptions.deregisterTimeout);
    }

    [[nodiscard]] std::string localExport() const override
    {
        return mLocal->exportBlob();
    }

    void onLoadRemoteAgent(std::string const& peer, std::string const& peerExport) override
    {
        try
        {
            mPeers->load(peer, peerExport);
        }
        catch (std::exception const& e)
        {
            TLLM_LOG_WARNING("DirectPeerCopy(%s): loading peer %s failed (%s); its writes use bounce or NIXL",
                mAgentName.c_str(), peer.c_str(), e.what());
            mPeers->invalidate(peer);
        }
    }

    void onInvalidateRemoteAgent(std::string const& peer) override
    {
        mPeers->invalidate(peer);
    }

    [[nodiscard]] std::unique_ptr<RemoteLoadScope> remoteLoadScope() override
    {
        return std::make_unique<RemoteLoad>(mPeers);
    }

    [[nodiscard]] std::unique_ptr<TransferStatus> trySubmit(TransferRequest const& request) override
    {
        if (auto const reason = admit(request); reason != FallbackReason::kNone)
        {
            return fallback(reason);
        }
        std::shared_lock<std::shared_mutex> gate(mGateMutex);
        if (mState != State::kServing)
        {
            return fallback(FallbackReason::kShuttingDown);
        }
        std::string const& peer = request.getRemoteName();
        Submission submission;
        std::unique_ptr<TransferStatus> status;
        try
        {
            if (auto const reason = prepare(request, submission); reason != FallbackReason::kNone)
            {
                return fallback(reason);
            }
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): direct write to %s with the %s: %zu descs, %llu B", mAgentName.c_str(),
                peer.c_str(), submission.path == CopyPath::kSmKernel ? "SM kernel" : "copy engine",
                request.getSrcDescs().getDescs().size(), static_cast<unsigned long long>(submission.bytes));
            std::string error;
            status = mExecutor->enqueue(submission.path, submission.segments, std::move(submission.pins),
                disableOnFailure(peer, submission.generation), error);
            if (!status)
            {
                TLLM_LOG_DEBUG("DirectPeerCopy(%s): the write to %s was not enqueued: %s", mAgentName.c_str(),
                    peer.c_str(), error.c_str());
                return fallback(FallbackReason::kEnqueueFailed);
            }
        }
        catch (std::exception const& e)
        {
            // Nothing reached a stream: enqueue() does not throw from its first stream operation on.
            TLLM_LOG_DEBUG("DirectPeerCopy(%s): the write to %s threw before it was enqueued: %s", mAgentName.c_str(),
                peer.c_str(), e.what());
            return fallback(FallbackReason::kEnqueueFailed);
        }
        // Counted also when the copy fails after it was enqueued: the status reports that failure.
        record(submission.path, submission.bytes);
        return status;
    }

    bool quiesce(std::chrono::milliseconds timeout) override
    {
        bool const proven = fenceAndWait(timeout);
        std::unique_lock<std::shared_mutex> gate(mGateMutex);
        if (mState == State::kFenced || mState == State::kQuiesced)
        {
            mState = proven ? State::kQuiesced : State::kFenced;
        }
        return proven;
    }

    bool shutdown(std::chrono::milliseconds timeout) override
    {
        std::lock_guard<std::mutex> lock(mShutdownMutex);
        if (currentState() == State::kShutDown)
        {
            return true;
        }
        bool const proven = fenceAndWait(timeout);
        mPeers->stopImports();
        if (!proven)
        {
            setState(State::kShutDownUnproven);
            TLLM_LOG_ERROR(
                "DirectPeerCopy(%s): copies in flight are not proven complete after %lld ms; keeping every mapping "
                "and pinned resource",
                mAgentName.c_str(), static_cast<long long>(timeout.count()));
            return false;
        }
        mPeers->retireAll();
        mReaper->stop();
        setState(State::kShutDown);
        return true;
    }

    [[nodiscard]] bool isQuiesced() const override
    {
        auto const state = currentState();
        return state == State::kQuiesced || state == State::kShutDown;
    }

    [[nodiscard]] DirectPeerCopyStats stats() const override
    {
        DirectPeerCopyStats stats;
        stats.smKernelSubmits = mSmKernelSubmits.load(std::memory_order_relaxed);
        stats.smKernelBytes = mSmKernelBytes.load(std::memory_order_relaxed);
        stats.copyEngineSubmits = mCopyEngineSubmits.load(std::memory_order_relaxed);
        stats.copyEngineBytes = mCopyEngineBytes.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < kFallbackReasonCount; ++i)
        {
            if (auto const count = mFallbacks[i].load(std::memory_order_relaxed); count > 0)
            {
                stats.fallbacks[fallbackReasonName(static_cast<FallbackReason>(i))] = count;
            }
        }
        mPeers->addStats(stats);
        stats.pendingUnmaps = static_cast<std::uint32_t>(mReaper->pendingUnmaps());
        return stats;
    }

    [[nodiscard]] bool peerReady(std::string const& peer) const override
    {
        return mPeers->peerReady(peer);
    }

private:
    //! The life cycle. trySubmit reads it under a shared lock of mGateMutex; every change holds it exclusively.
    enum class State
    {
        //! Accepts submissions.
        kServing,
        //! Submissions are stopped; no proof yet (quiesce() failed, or shutdown() is waiting).
        kFenced,
        //! quiesce() stopped submissions and proved every copy complete.
        kQuiesced,
        //! shutdown() did not prove every copy complete: it keeps every mapping.
        kShutDownUnproven,
        //! shutdown() proved every copy complete and unmapped everything.
        kShutDown,
    };

    [[nodiscard]] State currentState() const
    {
        std::shared_lock<std::shared_mutex> gate(mGateMutex);
        return mState;
    }

    void setState(State state)
    {
        std::unique_lock<std::shared_mutex> gate(mGateMutex);
        mState = state;
    }

    //! Stop accepting submissions and serving POSIX_FD handles, then wait up to `timeout` for the copies in flight.
    [[nodiscard]] bool fenceAndWait(std::chrono::milliseconds timeout)
    {
        {
            std::unique_lock<std::shared_mutex> gate(mGateMutex);
            if (mState == State::kServing)
            {
                mState = State::kFenced;
            }
        }
        mLocal->stopServingHandles();
        return mReaper->waitAllProven(std::chrono::steady_clock::now() + timeout);
    }

    std::unique_ptr<TransferStatus> fallback(FallbackReason reason) noexcept
    {
        mFallbacks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    //! The checks that need no lookup. kNone admits the request.
    [[nodiscard]] static FallbackReason admit(TransferRequest const& request)
    {
        if (request.getOp() != TransferOp::kWRITE)
        {
            return FallbackReason::kNotWrite;
        }
        if (request.getSrcDescs().getType() != MemoryType::kVRAM
            || request.getDstDescs().getType() != MemoryType::kVRAM)
        {
            return FallbackReason::kNotVram;
        }
        if (request.getSyncMessage().has_value())
        {
            return FallbackReason::kSyncMessage;
        }
        return FallbackReason::kNone;
    }

    //! Check the descriptors, translate and pin the remote ones, pin the local ones, and plan the copy.
    [[nodiscard]] FallbackReason prepare(TransferRequest const& request, Submission& submission)
    {
        auto const& srcs = request.getSrcDescs().getDescs();
        auto const& dsts = request.getDstDescs().getDescs();
        if (srcs.size() != dsts.size())
        {
            return FallbackReason::kMalformedRequest;
        }
        for (std::size_t i = 0; i < srcs.size(); ++i)
        {
            if (srcs[i].getLen() != dsts[i].getLen())
            {
                return FallbackReason::kMalformedRequest;
            }
        }
        ResolvedRemote remote;
        if (auto const reason = mPeers->resolve(request.getRemoteName(), dsts, remote); reason != FallbackReason::kNone)
        {
            return reason;
        }
        std::vector<LocalRegion const*> regionOfDesc;
        if (!mLocal->pinLocal(srcs, submission.pins.local, regionOfDesc))
        {
            return FallbackReason::kLocalNotRegistered;
        }
        std::vector<CopyPiece> pieces(srcs.size());
        for (std::size_t i = 0; i < srcs.size(); ++i)
        {
            pieces[i] = CopyPiece{
                srcs[i].getAddr(), remote.local[i], srcs[i].getLen(), regionOfDesc[i], remote.mappingOfDesc[i]};
            submission.bytes += srcs[i].getLen();
        }
        submission.segments = coalesce(pieces);
        submission.path = chooseCopyPath(mConfig.copyMethod, mConfig.copyEngineMinBytes, submission.segments);
        submission.pins.mappings = std::move(remote.pins);
        submission.generation = remote.generation;
        return FallbackReason::kNone;
    }

    //! Disables the peer entry `generation` when a copy to it fails or cannot be proven complete.
    [[nodiscard]] CopyCompletion::OnFailure disableOnFailure(std::string const& peer, std::uint64_t generation) const
    {
        return [table = std::weak_ptr<PeerTable>(mPeers), peer, generation](std::string const& message)
        {
            if (auto peers = table.lock())
            {
                peers->disable(peer, generation, message);
            }
        };
    }

    void record(CopyPath path, std::uint64_t bytes) noexcept
    {
        bool const kernel = path == CopyPath::kSmKernel;
        (kernel ? mSmKernelSubmits : mCopyEngineSubmits).fetch_add(1, std::memory_order_relaxed);
        (kernel ? mSmKernelBytes : mCopyEngineBytes).fetch_add(bytes, std::memory_order_relaxed);
    }

    DirectPeerCopyConfig mConfig;
    std::string mAgentName;
    std::shared_ptr<DeviceContext> mDevice;
    DirectPeerCopyOptions mOptions;

    std::shared_ptr<Reaper> mReaper;
    std::unique_ptr<LocalMemory> mLocal;
    //! Shared so that a copy completion that outlives this object can still disable a peer safely.
    std::shared_ptr<PeerTable> mPeers;
    std::shared_ptr<CopyExecutor> mExecutor;

    //! trySubmit holds it shared for its whole duration; a change of mState holds it exclusively.
    mutable std::shared_mutex mGateMutex;
    State mState{State::kServing};
    //! Serializes shutdown() calls.
    std::mutex mShutdownMutex;

    std::atomic<std::uint64_t> mSmKernelSubmits{0};
    std::atomic<std::uint64_t> mSmKernelBytes{0};
    std::atomic<std::uint64_t> mCopyEngineSubmits{0};
    std::atomic<std::uint64_t> mCopyEngineBytes{0};
    std::array<std::atomic<std::uint64_t>, kFallbackReasonCount> mFallbacks{};
};

} // namespace

std::unique_ptr<DirectPeerCopy> createDirectPeerCopy(
    DirectPeerCopyConfig const& config, std::string agentName, int deviceId, DirectPeerCopyOptions const& options)
{
    if (!config.enable)
    {
        return nullptr;
    }
    auto const& ops = options.ops != nullptr ? *options.ops : CudaDriverOps::real();
    auto unavailable = [&](std::string const& reason) -> std::unique_ptr<DirectPeerCopy>
    {
        TLLM_LOG_WARNING(
            "DirectPeerCopy(%s): direct peer copy is not available on device %d (%s); writes use bounce or NIXL",
            agentName.c_str(), deviceId, reason.c_str());
        return nullptr;
    };
    try
    {
        CUresult result = ops.init(0);
        if (result != CUDA_SUCCESS)
        {
            return unavailable("cuInit failed: " + cuErrorName(ops, result));
        }
        DirectPeerCopyImpl::Capabilities capabilities;
        result = ops.driverGetVersion(&capabilities.driverVersion);
        if (result != CUDA_SUCCESS)
        {
            return unavailable("cuDriverGetVersion failed: " + cuErrorName(ops, result));
        }
        if (capabilities.driverVersion < kMinDriverVersion)
        {
            return unavailable("CUDA driver " + driverVersionText(capabilities.driverVersion) + " is older than "
                + driverVersionText(kMinDriverVersion) + ", which cuMemcpyBatchAsync of this build needs");
        }
        CUdevice cuDevice = 0;
        int vmm = 0;
        int fabric = 0;
        int posixFd = 0;
        result = ops.deviceGet(&cuDevice, deviceId);
        if (result == CUDA_SUCCESS)
        {
            result = ops.deviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cuDevice);
        }
        if (result != CUDA_SUCCESS || vmm == 0)
        {
            return unavailable("no virtual memory management (" + cuErrorName(ops, result) + ")");
        }
        (void) ops.deviceGetAttribute(&fabric, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cuDevice);
        (void) ops.deviceGetAttribute(
            &posixFd, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, cuDevice);
        auto device = DeviceContext::retain(ops, deviceId, result);
        if (!device)
        {
            return unavailable("retaining the primary context failed: " + cuErrorName(ops, result));
        }
        std::string fabricReason = "the device does not support FABRIC handles";
        capabilities.fabric = fabric != 0 && fabricRoundTrip(*device, fabricReason);
        capabilities.posixFd = posixFd != 0;
        if (!capabilities.fabric && !capabilities.posixFd)
        {
            return unavailable("it can export neither FABRIC (" + fabricReason + ") nor POSIX_FD handles");
        }
        auto impl = std::make_unique<DirectPeerCopyImpl>(config, agentName, device, capabilities, options);
        if (std::string error; !impl->startExecutor(error))
        {
            return unavailable(error);
        }
        TLLM_LOG_INFO(
            "DirectPeerCopy(%s): enabled on device %d (handles: %s%s%s; copy_method=%s, copy_engine_min_bytes=%llu, "
            "sm_kernel_max_ctas=%u, idle_unmap_timeout_s=%.0f; CUDA driver %s)",
            agentName.c_str(), deviceId, capabilities.fabric ? "FABRIC" : "",
            capabilities.fabric && capabilities.posixFd ? ", " : "", capabilities.posixFd ? "POSIX_FD" : "",
            methodName(config.copyMethod), static_cast<unsigned long long>(config.copyEngineMinBytes),
            config.smKernelMaxCtas == 0 ? kDefaultSmKernelMaxCtas : config.smKernelMaxCtas, config.idleUnmapTimeoutS,
            driverVersionText(capabilities.driverVersion).c_str());
        return impl;
    }
    catch (std::exception const& e)
    {
        return unavailable(std::string("setup threw: ") + e.what());
    }
}

std::unique_ptr<DirectPeerCopy> DirectPeerCopy::create(
    DirectPeerCopyConfig const& config, std::string agentName, int deviceId)
{
    return createDirectPeerCopy(config, std::move(agentName), deviceId, DirectPeerCopyOptions{});
}

} // namespace tensorrt_llm::executor::kv_cache::direct
