/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/common/ncclUtils.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/opUtils.h"
#include "tensorrt_llm/runtime/cudaStream.h"
#include "tensorrt_llm/runtime/utils/mpiTags.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"

#include <c10/cuda/CUDAGuard.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <future>
#include <gtest/gtest.h>
#include <mutex>
#include <nccl.h>
#include <nvml.h>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if ENABLE_MULTI_DEVICE && BUILD_PYT
#include "tensorrt_llm/common/ncclTorchUtils.h"
#include "tensorrt_llm/runtime/utils/pgUtils.h"
#include <torch/extension.h>
#endif

#if ENABLE_MULTI_DEVICE

namespace mpi = tensorrt_llm::mpi;
namespace tr = tensorrt_llm::runtime;
namespace nccl_util = tensorrt_llm::common::nccl_util;

using tensorrt_llm::getComm;

namespace tensorrt_llm::common::nccl_util
{
class NCCLWindowAllocatorTestAccess
{
public:
    static void recordSymmetricFailure(NCCLWindowAllocator& allocator, ncclComm_t comm, size_t size)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        allocator.recordSymmetricFailureLocked(comm, size);
    }

    static bool exchangeBufferRequested(NCCLWindowAllocator& allocator, bool requested)
    {
        return allocator.mBufferRequested.exchange(requested);
    }

    static cudaError_t clearCudaErrorIfSymmetricAllocationFailed(
        int localAllocOk, NCCLWindowAllocator::CudaGetLastErrorFunc getLastError = cudaGetLastError)
    {
        return NCCLWindowAllocator::clearCudaErrorIfSymmetricAllocationFailed(localAllocOk, getLastError);
    }

    static bool clearCudaErrorIfCaptureQueryFailed(
        cudaError_t captureError, NCCLWindowAllocator::CudaGetLastErrorFunc getLastError = cudaGetLastError)
    {
        return NCCLWindowAllocator::clearCudaErrorIfCaptureQueryFailed(captureError, getLastError);
    }

    static bool markCaptureStateUnknownWarning(NCCLWindowAllocator& allocator, ncclComm_t comm)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        return allocator.markFallbackWarningLoggedLocked(
            comm, NCCLWindowAllocator::FallbackWarning::kCaptureStateUnknown);
    }

    static bool markCaptureWithoutOwnerWarning(NCCLWindowAllocator& allocator, ncclComm_t comm)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        return allocator.markFallbackWarningLoggedLocked(
            comm, NCCLWindowAllocator::FallbackWarning::kCaptureWithoutOwner);
    }

    static bool markNoEligibleCaptureBufferWarning(NCCLWindowAllocator& allocator, ncclComm_t comm)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        return allocator.markFallbackWarningLoggedLocked(
            comm, NCCLWindowAllocator::FallbackWarning::kNoEligibleCaptureBuffer);
    }

    static bool markDestructorFallbackWarning(NCCLWindowAllocator& allocator, ncclComm_t comm)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        return allocator.markFallbackWarningLoggedLocked(
            comm, NCCLWindowAllocator::FallbackWarning::kDestructorFallback);
    }

    static void clearFallbackWarnings(NCCLWindowAllocator& allocator, ncclComm_t comm)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        allocator.mLoggedFallbackWarnings.erase(comm);
    }

    //! Holds the allocator's main lock, as a window allocation or registration in progress does.
    static std::unique_lock<std::mutex> holdAllocatorLock(NCCLWindowAllocator& allocator)
    {
        return std::unique_lock<std::mutex>(allocator.mMutex);
    }

    static void suppressLifecycleWarningAssertions(NCCLWindowAllocator& allocator, bool suppress)
    {
        allocator.mSuppressLifecycleWarningAssertionsForTest.store(suppress, std::memory_order_relaxed);
    }

    static void assertLifecycleWarning(NCCLWindowAllocator& allocator)
    {
        allocator.assertLifecycleWarning();
    }

    static bool isQuarantined(NCCLWindowAllocator& allocator, ncclComm_t comm, void* ptr)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        for (auto const& entry : allocator.mBufferPool[comm])
        {
            if (entry.buffer.ptr == ptr)
            {
                return !entry.inUse && !entry.reusableOnAnyStream && !entry.reusableStream.has_value();
            }
        }
        return false;
    }

    static bool isReusableOnStream(NCCLWindowAllocator& allocator, ncclComm_t comm, void* ptr, cudaStream_t stream)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        for (auto const& entry : allocator.mBufferPool[comm])
        {
            if (entry.buffer.ptr == ptr)
            {
                return !entry.inUse && !entry.reusableOnAnyStream && entry.reusableStream.has_value()
                    && *entry.reusableStream == stream;
            }
        }
        return false;
    }

    static bool isReusableOnAnyStream(NCCLWindowAllocator& allocator, ncclComm_t comm, void* ptr)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        for (auto const& entry : allocator.mBufferPool[comm])
        {
            if (entry.buffer.ptr == ptr)
            {
                return !entry.inUse && entry.reusableOnAnyStream;
            }
        }
        return false;
    }

    using CudaDeviceGetPciBusIdFunc = NCCLWindowAllocator::CudaDeviceGetPciBusIdFunc;
    using CudaDeviceGetByPciBusIdFunc = NCCLWindowAllocator::CudaDeviceGetByPciBusIdFunc;
    using CudaDeviceCanAccessPeerFunc = NCCLWindowAllocator::CudaDeviceCanAccessPeerFunc;
    using NvmlPeerAccessFunc = NCCLWindowAllocator::NvmlPeerAccessFunc;
    using WindowRegisterFunc = NCCLWindowAllocator::WindowRegisterFunc;
    using CommCountFunc = NcclCommResourceManager::CommCountFunc;
    using CommCuDeviceFunc = NcclCommResourceManager::CommCuDeviceFunc;

    static CommCountFunc exchangeCommCountFunc(CommCountFunc func)
    {
        auto& manager = NcclCommResourceManager::getInstance();
        std::lock_guard<std::mutex> lock(manager.mMutex);
        return std::exchange(manager.mCommCountFunc, func);
    }

    static CommCuDeviceFunc exchangeCommCuDeviceFunc(CommCuDeviceFunc func)
    {
        auto& manager = NcclCommResourceManager::getInstance();
        std::lock_guard<std::mutex> lock(manager.mMutex);
        return std::exchange(manager.mCommCuDeviceFunc, func);
    }

    static CudaDeviceGetPciBusIdFunc exchangeDevicePciBusIdFunc(
        NCCLWindowAllocator& allocator, CudaDeviceGetPciBusIdFunc func)
    {
        std::lock_guard<std::mutex> lock(allocator.mCapabilityHooksMutex);
        return std::exchange(allocator.mDevicePciBusIdFunc, func);
    }

    static CudaDeviceGetByPciBusIdFunc exchangeDeviceByPciBusIdFunc(
        NCCLWindowAllocator& allocator, CudaDeviceGetByPciBusIdFunc func)
    {
        std::lock_guard<std::mutex> lock(allocator.mCapabilityHooksMutex);
        return std::exchange(allocator.mDeviceByPciBusIdFunc, func);
    }

    static CudaDeviceCanAccessPeerFunc exchangeCanAccessPeerFunc(
        NCCLWindowAllocator& allocator, CudaDeviceCanAccessPeerFunc func)
    {
        std::lock_guard<std::mutex> lock(allocator.mCapabilityHooksMutex);
        return std::exchange(allocator.mCanAccessPeerFunc, func);
    }

    static NvmlPeerAccessFunc exchangeNvmlPeerAccessFunc(NCCLWindowAllocator& allocator, NvmlPeerAccessFunc func)
    {
        std::lock_guard<std::mutex> lock(allocator.mCapabilityHooksMutex);
        return std::exchange(allocator.mNvmlPeerAccessFunc, func);
    }

    static WindowRegisterFunc exchangeWindowRegisterFunc(NCCLWindowAllocator& allocator, WindowRegisterFunc func)
    {
        std::lock_guard<std::mutex> lock(allocator.mMutex);
        return std::exchange(allocator.mWindowRegisterFunc, func);
    }

    static std::optional<bool> storedCommWindowSupported(ncclComm_t comm)
    {
        auto& manager = NcclCommResourceManager::getInstance();
        std::lock_guard<std::mutex> lock(manager.mMutex);
        auto const it = manager.mHostCommunicators.find(comm);
        if (it == manager.mHostCommunicators.end())
        {
            return std::nullopt;
        }
        return it->second.windowSupported;
    }

    static bool isCommWindowSupported(ncclComm_t comm)
    {
        return NcclCommResourceManager::getInstance().isCommWindowSupported(comm);
    }
};
} // namespace tensorrt_llm::common::nccl_util

namespace
{
int gCudaGetLastErrorCallCount = 0;
int gHookRank = -1;
int gDisableP2pOnRank = -1;
int gFailPciBusIdOnRank = -1;
int gFailCommCountOnRank = -1;
int gFailCommCuDeviceOnRank = -1;

ncclResult_t fakeCommCount(ncclComm_t const comm, int* count)
{
    if (gHookRank == gFailCommCountOnRank)
    {
        return ncclUnhandledCudaError;
    }
    return ncclCommCount(comm, count);
}

ncclResult_t fakeCommCuDevice(ncclComm_t const comm, int* device)
{
    if (gHookRank == gFailCommCuDeviceOnRank)
    {
        return ncclUnhandledCudaError;
    }
    return ncclCommCuDevice(comm, device);
}

cudaError_t gInjectedByBusIdError = cudaSuccess;
bool gFakeNvmlPeerAccessResult = false;
int gNvmlPeerAccessCallCount = 0;
int gWindowRegisterCallCount = 0;
int gLastPciBusIdDevice = -1;

cudaError_t fakeDevicePciBusId(char* pciBusId, int len, int device)
{
    gLastPciBusIdDevice = device;
    if (gHookRank == gFailPciBusIdOnRank)
    {
        (void) cudaSetDevice(-1);
        return cudaErrorInitializationError;
    }
    return cudaDeviceGetPCIBusId(pciBusId, len, device);
}

cudaError_t fakeDeviceByPciBusId(int* device, char const* pciBusId)
{
    if (gInjectedByBusIdError != cudaSuccess)
    {
        (void) cudaSetDevice(-1);
        return gInjectedByBusIdError;
    }
    return cudaDeviceGetByPCIBusId(device, pciBusId);
}

cudaError_t fakeCanAccessPeer(int* canAccessPeer, int device, int peerDevice)
{
    if (gHookRank == gDisableP2pOnRank)
    {
        if (canAccessPeer)
        {
            *canAccessPeer = 0;
        }
        return cudaSuccess;
    }
    return cudaDeviceCanAccessPeer(canAccessPeer, device, peerDevice);
}

bool fakeNvmlPeerAccess(char const* /*localPciBusId*/, char const* /*peerPciBusId*/) noexcept
{
    ++gNvmlPeerAccessCallCount;
    return gFakeNvmlPeerAccessResult;
}

ncclResult_t countingWindowRegister(ncclComm_t comm, void* ptr, size_t size, ncclWindow_t* win, int winFlags)
{
    ++gWindowRegisterCallCount;
    return ncclCommWindowRegister(comm, ptr, size, win, winFlags);
}

ncclResult_t probeOnlyWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t* win, int)
{
    ++gWindowRegisterCallCount;
    if (win)
    {
        *win = nullptr;
    }
    return ncclInvalidUsage;
}

class ScopedWindowRegisterCounter
{
public:
    explicit ScopedWindowRegisterCounter(nccl_util::NCCLWindowAllocator& alloc)
        : mAllocator(alloc)
        , mPrevWindowRegister(
              nccl_util::NCCLWindowAllocatorTestAccess::exchangeWindowRegisterFunc(alloc, &countingWindowRegister))
    {
        gWindowRegisterCallCount = 0;
    }

    ~ScopedWindowRegisterCounter()
    {
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeWindowRegisterFunc(mAllocator, mPrevWindowRegister);
    }

private:
    nccl_util::NCCLWindowAllocator& mAllocator;
    nccl_util::NCCLWindowAllocatorTestAccess::WindowRegisterFunc mPrevWindowRegister;
};

class ScopedWindowCapabilityHooks
{
public:
    ScopedWindowCapabilityHooks(nccl_util::NCCLWindowAllocator& alloc, int rank, int disableP2pOnRank,
        cudaError_t byBusIdError = cudaSuccess, bool nvmlResult = false, int failPciBusIdOnRank = -1,
        bool useRealNvml = false)
        : mAllocator(alloc)
        , mPrevPciBusId(
              nccl_util::NCCLWindowAllocatorTestAccess::exchangeDevicePciBusIdFunc(alloc, &fakeDevicePciBusId))
        , mPrevByBusId(
              nccl_util::NCCLWindowAllocatorTestAccess::exchangeDeviceByPciBusIdFunc(alloc, &fakeDeviceByPciBusId))
        , mPrevCanAccess(nccl_util::NCCLWindowAllocatorTestAccess::exchangeCanAccessPeerFunc(alloc, &fakeCanAccessPeer))
        , mPrevNvml(nccl_util::NCCLWindowAllocatorTestAccess::exchangeNvmlPeerAccessFunc(
              alloc, useRealNvml ? nullptr : &fakeNvmlPeerAccess))
        , mRegisterCounter(alloc)
    {
        gHookRank = rank;
        gDisableP2pOnRank = disableP2pOnRank;
        gInjectedByBusIdError = byBusIdError;
        gFakeNvmlPeerAccessResult = nvmlResult;
        gFailPciBusIdOnRank = failPciBusIdOnRank;
        gNvmlPeerAccessCallCount = 0;
        gLastPciBusIdDevice = -1;
    }

    ~ScopedWindowCapabilityHooks()
    {
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeNvmlPeerAccessFunc(mAllocator, mPrevNvml);
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeCanAccessPeerFunc(mAllocator, mPrevCanAccess);
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeDeviceByPciBusIdFunc(mAllocator, mPrevByBusId);
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeDevicePciBusIdFunc(mAllocator, mPrevPciBusId);
        gHookRank = -1;
        gDisableP2pOnRank = -1;
        gInjectedByBusIdError = cudaSuccess;
        gFakeNvmlPeerAccessResult = false;
        gFailPciBusIdOnRank = -1;
        gLastPciBusIdDevice = -1;
    }

private:
    nccl_util::NCCLWindowAllocator& mAllocator;
    nccl_util::NCCLWindowAllocatorTestAccess::CudaDeviceGetPciBusIdFunc mPrevPciBusId;
    nccl_util::NCCLWindowAllocatorTestAccess::CudaDeviceGetByPciBusIdFunc mPrevByBusId;
    nccl_util::NCCLWindowAllocatorTestAccess::CudaDeviceCanAccessPeerFunc mPrevCanAccess;
    nccl_util::NCCLWindowAllocatorTestAccess::NvmlPeerAccessFunc mPrevNvml;
    ScopedWindowRegisterCounter mRegisterCounter;
};

class RestoreRequested
{
public:
    explicit RestoreRequested(nccl_util::NCCLWindowAllocator& alloc, bool newValue = false)
        : mAllocator(alloc)
        , mPrevRequested(nccl_util::NCCLWindowAllocatorTestAccess::exchangeBufferRequested(alloc, newValue))
    {
    }

    ~RestoreRequested()
    {
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeBufferRequested(mAllocator, mPrevRequested);
    }

private:
    nccl_util::NCCLWindowAllocator& mAllocator;
    bool mPrevRequested;
};

int gatherLocalCommPciBusIds(
    ncclComm_t comm, MPI_Comm mpiComm, std::string& myBusId, std::vector<std::string>& localPeerBusIds)
{
    int commDevice = -1;
    char busIdBuf[64]{};
    if (ncclCommCuDevice(comm, &commDevice) != ncclSuccess || commDevice < 0
        || cudaDeviceGetPCIBusId(busIdBuf, static_cast<int>(sizeof(busIdBuf)), commDevice) != cudaSuccess)
    {
        static_cast<void>(cudaGetLastError());
        commDevice = -1;
        busIdBuf[0] = '\0';
    }
    busIdBuf[sizeof(busIdBuf) - 1] = '\0';
    myBusId = busIdBuf;

    int mpiRank = 0;
    MPICHECK(MPI_Comm_rank(mpiComm, &mpiRank));
    MPI_Comm localComm = MPI_COMM_NULL;
    MPICHECK(MPI_Comm_split_type(mpiComm, MPI_COMM_TYPE_SHARED, mpiRank, MPI_INFO_NULL, &localComm));
    int localSize = 1;
    MPICHECK(MPI_Comm_size(localComm, &localSize));
    std::vector<char> allBusIds(static_cast<size_t>(localSize) * sizeof(busIdBuf), '\0');
    MPICHECK(MPI_Allgather(busIdBuf, static_cast<int>(sizeof(busIdBuf)), MPI_BYTE, allBusIds.data(),
        static_cast<int>(sizeof(busIdBuf)), MPI_BYTE, localComm));
    MPICHECK(MPI_Comm_free(&localComm));

    localPeerBusIds.clear();
    localPeerBusIds.reserve(static_cast<size_t>(localSize));
    for (int idx = 0; idx < localSize; ++idx)
    {
        char const* entry = allBusIds.data() + static_cast<size_t>(idx) * sizeof(busIdBuf);
        localPeerBusIds.emplace_back(entry, strnlen(entry, sizeof(busIdBuf)));
    }
    return commDevice;
}

bool allRanksHaveVisibleHardwareP2p(ncclComm_t comm, MPI_Comm mpiComm)
{
    std::string myBusId;
    std::vector<std::string> peerBusIds;
    int const commDevice = gatherLocalCommPciBusIds(comm, mpiComm, myBusId, peerBusIds);
    bool localOk = (commDevice >= 0 && !myBusId.empty());
    if (localOk)
    {
        for (auto const& peerBusId : peerBusIds)
        {
            if (peerBusId.empty())
            {
                localOk = false;
                break;
            }
            if (peerBusId == myBusId)
            {
                continue;
            }
            int peerDevice = -1;
            int canAccess = 0;
            if (cudaDeviceGetByPCIBusId(&peerDevice, peerBusId.c_str()) != cudaSuccess || peerDevice < 0
                || cudaDeviceCanAccessPeer(&canAccess, commDevice, peerDevice) != cudaSuccess || canAccess == 0)
            {
                static_cast<void>(cudaGetLastError());
                localOk = false;
                break;
            }
        }
    }
    return nccl_util::hostAllTrue(comm, localOk);
}

bool nativeNvmlConfirmsSameHostPeersP2p(ncclComm_t comm, MPI_Comm mpiComm)
{
    std::string myBusId;
    std::vector<std::string> peerBusIds;
    int const commDevice = gatherLocalCommPciBusIds(comm, mpiComm, myBusId, peerBusIds);
    bool hasOtherLocalPeer = false;
    bool localOk = (commDevice >= 0 && !myBusId.empty());
    if (localOk)
    {
        for (auto const& peerBusId : peerBusIds)
        {
            if (peerBusId.empty())
            {
                localOk = false;
                break;
            }
            if (peerBusId != myBusId)
            {
                hasOtherLocalPeer = true;
            }
        }
    }
    if (!localOk || !hasOtherLocalPeer)
    {
        return nccl_util::hostAllTrue(comm, false);
    }

    // Query libnvidia-ml directly (independent of NVMLWrapper) so this preflight fails if NVMLWrapper breaks.
    void* nvmlHandle = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (nvmlHandle == nullptr)
    {
        return nccl_util::hostAllTrue(comm, false);
    }
    using NvmlInitFn = nvmlReturn_t (*)();
    using NvmlShutdownFn = nvmlReturn_t (*)();
    using NvmlByBusFn = nvmlReturn_t (*)(char const*, nvmlDevice_t*);
    using NvmlP2pFn = nvmlReturn_t (*)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t, nvmlGpuP2PStatus_t*);
    auto const initFn = reinterpret_cast<NvmlInitFn>(dlsym(nvmlHandle, "nvmlInit_v2"));
    auto const shutdownFn = reinterpret_cast<NvmlShutdownFn>(dlsym(nvmlHandle, "nvmlShutdown"));
    auto const byBusFn = reinterpret_cast<NvmlByBusFn>(dlsym(nvmlHandle, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto const p2pFn = reinterpret_cast<NvmlP2pFn>(dlsym(nvmlHandle, "nvmlDeviceGetP2PStatus"));

    bool confirmed = false;
    if (initFn != nullptr && shutdownFn != nullptr && byBusFn != nullptr && p2pFn != nullptr
        && initFn() == NVML_SUCCESS)
    {
        nvmlDevice_t localDev{};
        confirmed = (byBusFn(myBusId.c_str(), &localDev) == NVML_SUCCESS);
        for (auto const& peerBusId : peerBusIds)
        {
            if (!confirmed)
            {
                break;
            }
            if (peerBusId == myBusId)
            {
                continue;
            }
            nvmlDevice_t peerDev{};
            nvmlGpuP2PStatus_t readStatus = NVML_P2P_STATUS_UNKNOWN;
            nvmlGpuP2PStatus_t writeStatus = NVML_P2P_STATUS_UNKNOWN;
            if (byBusFn(peerBusId.c_str(), &peerDev) != NVML_SUCCESS
                || p2pFn(localDev, peerDev, NVML_P2P_CAPS_INDEX_READ, &readStatus) != NVML_SUCCESS
                || p2pFn(localDev, peerDev, NVML_P2P_CAPS_INDEX_WRITE, &writeStatus) != NVML_SUCCESS
                || readStatus != NVML_P2P_STATUS_OK || writeStatus != NVML_P2P_STATUS_OK)
            {
                confirmed = false;
            }
        }
        static_cast<void>(shutdownFn());
    }
    dlclose(nvmlHandle);
    return nccl_util::hostAllTrue(comm, confirmed);
}

cudaError_t fakeCudaGetLastError()
{
    ++gCudaGetLastErrorCallCount;
    return cudaErrorLaunchFailure;
}

class ExpectedLifecycleWarning
{
public:
    explicit ExpectedLifecycleWarning(nccl_util::NCCLWindowAllocator& allocator)
        : mAllocator(allocator)
    {
        nccl_util::NCCLWindowAllocatorTestAccess::suppressLifecycleWarningAssertions(mAllocator, true);
    }

    ~ExpectedLifecycleWarning()
    {
        nccl_util::NCCLWindowAllocatorTestAccess::suppressLifecycleWarningAssertions(mAllocator, false);
    }

private:
    nccl_util::NCCLWindowAllocator& mAllocator;
};

} // namespace

#if TLLM_NCCL_WINDOW_LIFECYCLE_ASSERT
TEST(NCCLWindowLifecycleAssertionTest, UnexpectedWarningIsFatal)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    ASSERT_DEATH(nccl_util::NCCLWindowAllocatorTestAccess::assertLifecycleWarning(allocator), "");
}

TEST(NCCLWindowLifecycleAssertionTest, UnscopedLeaseReleaseIsFatal)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    {
        ExpectedLifecycleWarning const expectedWarning{allocator};
        allocator.releaseTensorLeaseScopeLeases({}, 0, nullptr);
    }
    ASSERT_DEATH(allocator.releaseTensorLeaseScopeLeases({}, 0, nullptr), "");
}
#endif

TEST(NCCLWindowAllocatorWarningTest, FallbackWarningsAreLatchedIndependentlyPerCommunicator)
{
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto const comm = reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x1234U));
    nccl_util::NCCLWindowAllocatorTestAccess::clearFallbackWarnings(allocator, comm);

    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::markCaptureStateUnknownWarning(allocator, comm));
    EXPECT_FALSE(nccl_util::NCCLWindowAllocatorTestAccess::markCaptureStateUnknownWarning(allocator, comm));
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::markCaptureWithoutOwnerWarning(allocator, comm));
    EXPECT_FALSE(nccl_util::NCCLWindowAllocatorTestAccess::markCaptureWithoutOwnerWarning(allocator, comm));
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::markNoEligibleCaptureBufferWarning(allocator, comm));
    EXPECT_FALSE(nccl_util::NCCLWindowAllocatorTestAccess::markNoEligibleCaptureBufferWarning(allocator, comm));
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::markDestructorFallbackWarning(allocator, comm));
    EXPECT_FALSE(nccl_util::NCCLWindowAllocatorTestAccess::markDestructorFallbackWarning(allocator, comm));

    nccl_util::NCCLWindowAllocatorTestAccess::clearFallbackWarnings(allocator, comm);
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::markCaptureStateUnknownWarning(allocator, comm));
    nccl_util::NCCLWindowAllocatorTestAccess::clearFallbackWarnings(allocator, comm);
#else
    GTEST_SKIP() << "NCCL window buffers are not compiled in";
#endif
}

TEST(NCCLWindowAllocatorUsageTest, UsageIsReadWithoutWaitingForAnAllocationInProgress)
{
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto lock = nccl_util::NCCLWindowAllocatorTestAccess::holdAllocatorLock(allocator);
    auto reading = std::async(std::launch::async, [&allocator] { return allocator.getDeviceUsage(0); });
    bool const returned = reading.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    lock.unlock();
    reading.wait();
    EXPECT_TRUE(returned) << "getDeviceUsage waited for the allocator lock";
#else
    GTEST_SKIP() << "NCCL window buffers need NCCL 2.28";
#endif
}

// Helper function to create a split communicator for testing
// This allows us to test cleanup behavior explicitly by controlling the lifetime
std::shared_ptr<ncclComm_t> createSplitComm(ncclComm_t parentComm, int color, int key)
{
    ncclComm_t newComm;
    ncclResult_t result = ncclCommSplit(parentComm, color, key, &newComm, nullptr);
    if (result != ncclSuccess)
    {
        TLLM_THROW("ncclCommSplit failed with error: %d", result);
    }

    // Create a shared_ptr with custom deleter that cleans up resources first
    return std::shared_ptr<ncclComm_t>(new ncclComm_t(newComm),
        [](ncclComm_t* comm)
        {
            if (comm && *comm)
            {
                // STEP 1: Clean up all registered resources FIRST
                tensorrt_llm::common::nccl_util::NcclCommResourceManager::getInstance().cleanupResources(*comm);

                // STEP 2: Now destroy the NCCL communicator
                ncclResult_t result = ncclCommDestroy(*comm);
                if (result != ncclSuccess)
                {
                    TLLM_LOG_WARNING("ncclCommDestroy failed with error: %d", result);
                }

                // STEP 3: Free the memory
                delete comm;
            }
        });
}

//==============================================================================
// NcclCommResourceManager Tests
//==============================================================================

class NcclCommResourceManagerTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        auto& comm = mpi::MpiComm::world();
        mWorldSize = comm.getSize();
        mRank = comm.getRank();

        if (mWorldSize < 2)
        {
            GTEST_SKIP() << "Requires at least 2 ranks (got " << mWorldSize << ")";
        }

        // Set CUDA device for this rank (required before NCCL initialization)
        int deviceCount = 0;
        TLLM_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount > 0)
        {
            int deviceId = mRank % deviceCount;
            TLLM_CUDA_CHECK(cudaSetDevice(deviceId));
        }

        // Create a communicator for testing
        std::set<int> group;
        for (int i = 0; i < mWorldSize; ++i)
        {
            group.insert(i);
        }
        mComm = getComm(group);
    }

    void TearDown() override
    {
        // Communicator cleanup happens automatically via shared_ptr deleter
        mComm.reset();
    }

    int mWorldSize;
    int mRank;
    std::shared_ptr<ncclComm_t> mComm;
};

TEST_F(NcclCommResourceManagerTest, ResourceRegistration)
{
    auto& manager = nccl_util::NcclCommResourceManager::getInstance();

    // Create a separate comm using split for this test
    auto testComm = createSplitComm(*mComm, 0, mRank);

    // Register a resource
    bool cleanupCalled = false;
    manager.registerResource(
        *testComm, [&cleanupCalled]() { cleanupCalled = true; }, "TestResource");

    EXPECT_TRUE(manager.hasResources(*testComm));
    EXPECT_EQ(manager.getResourceCount(*testComm), 1);
    EXPECT_FALSE(cleanupCalled); // Cleanup not called yet

    // Store the raw comm value before destruction
    ncclComm_t rawComm = *testComm;

    // Cleanup should be called when comm is destroyed
    testComm.reset();

    // Verify cleanup was called
    EXPECT_TRUE(cleanupCalled);

    // Verify cleanup: check that the old comm (now destroyed) no longer has resources
    // Note: The comm is destroyed, but we can still check the manager's internal state
    // The cleanup should have removed all resources for this comm
    EXPECT_FALSE(manager.hasResources(rawComm));
    EXPECT_EQ(manager.getResourceCount(rawComm), 0);
}

TEST_F(NcclCommResourceManagerTest, MultipleResources)
{
    auto& manager = nccl_util::NcclCommResourceManager::getInstance();

    // Create a separate comm using split for this test
    auto testComm = createSplitComm(*mComm, 0, mRank);

    std::vector<int> cleanupOrder;
    manager.registerResource(
        *testComm, [&cleanupOrder]() { cleanupOrder.push_back(1); }, "Resource1");
    manager.registerResource(
        *testComm, [&cleanupOrder]() { cleanupOrder.push_back(2); }, "Resource2");
    manager.registerResource(
        *testComm, [&cleanupOrder]() { cleanupOrder.push_back(3); }, "Resource3");

    EXPECT_EQ(manager.getResourceCount(*testComm), 3);

    // Cleanup order should be preserved - destroy comm and verify order
    testComm.reset();

    // Verify cleanup order was preserved (1, 2, 3)
    EXPECT_EQ(cleanupOrder.size(), 3);
    EXPECT_EQ(cleanupOrder[0], 1);
    EXPECT_EQ(cleanupOrder[1], 2);
    EXPECT_EQ(cleanupOrder[2], 3);
}

TEST_F(NcclCommResourceManagerTest, ResourceCount)
{
    auto& manager = nccl_util::NcclCommResourceManager::getInstance();

    // Create a separate comm using split for this test
    auto testComm = createSplitComm(*mComm, 0, mRank);

    EXPECT_FALSE(manager.hasResources(*testComm));
    EXPECT_EQ(manager.getResourceCount(*testComm), 0);

    manager.registerResource(
        *testComm, []() {}, "Test1");
    EXPECT_EQ(manager.getResourceCount(*testComm), 1);

    manager.registerResource(
        *testComm, []() {}, "Test2");
    EXPECT_EQ(manager.getResourceCount(*testComm), 2);

    testComm.reset();
}

//==============================================================================
// NCCLWindowAllocator Tests
//==============================================================================

// Allocator tests need the same membership and rank order for host consensus.
std::shared_ptr<ncclComm_t> createWindowComm(ncclComm_t parentComm, int color, int key)
{
    auto comm = createSplitComm(parentComm, color, key);
    // These fixtures split all world ranks with the same color and preserve rank order.
    std::vector<int> ranks(mpi::MpiComm::world().getSize());
    std::iota(ranks.begin(), ranks.end(), 0);
    nccl_util::registerHostCommunicator(*comm, mpi::MpiComm::world(), ranks);
    return comm;
}

class NCCLWindowAllocatorTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        auto& comm = mpi::MpiComm::world();
        mWorldSize = comm.getSize();
        mRank = comm.getRank();

        if (mWorldSize < 2)
        {
            GTEST_SKIP() << "Requires at least 2 ranks (got " << mWorldSize << ")";
        }

        // Set CUDA device for this rank (required before NCCL initialization)
        int deviceCount = 0;
        TLLM_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount > 0)
        {
            int deviceId = mRank % deviceCount;
            TLLM_CUDA_CHECK(cudaSetDevice(deviceId));
        }

        // Check if NCCL window buffer support is available
        if (!nccl_util::isNcclWindowSupported())
        {
            GTEST_SKIP() << "NCCL window buffer support is not available";
        }

        std::set<int> group;
        for (int i = 0; i < mWorldSize; ++i)
        {
            group.insert(i);
        }
        mComm = getComm(group);
    }

    void TearDown() override
    {
        // Keep graph-capture ownership local to each test, including when a
        // capture assertion throws before the test can restore eager mode.
        nccl_util::NCCLWindowAllocator::getInstance().setGraphPoolOwner(-1);
        // Cleanup happens automatically
        mComm.reset();
    }

    int mWorldSize;
    int mRank;
    std::shared_ptr<ncclComm_t> mComm;
};

TEST_F(NCCLWindowAllocatorTest, HostConsensusBorrowsCommunicators)
{
    auto comm = createSplitComm(*mComm, 0, mRank);
    EXPECT_ANY_THROW(nccl_util::hostAllTrue(*comm, true));
    auto host = mpi::MpiComm::world().split(0, mRank);
    std::vector<int> ranks(mWorldSize);
    std::iota(ranks.begin(), ranks.end(), 0);
    nccl_util::registerHostCommunicator(*comm, host, ranks);
    EXPECT_EQ(comm.use_count(), 1);
    EXPECT_TRUE(nccl_util::hostAllTrue(*comm, true));
    EXPECT_FALSE(nccl_util::hostAllTrue(*comm, mRank != 0));
    nccl_util::NcclCommResourceManager::getInstance().cleanupResources(*comm);
    EXPECT_ANY_THROW(nccl_util::hostAllTrue(*comm, true));
    EXPECT_EQ(host.getSize(), mWorldSize);
    nccl_util::registerHostCommunicator(*comm, host, ranks);
    EXPECT_TRUE(nccl_util::hostAllTrue(*comm, true));
    std::weak_ptr<ncclComm_t> weakComm = comm;
    comm.reset();
    EXPECT_TRUE(weakComm.expired());
    EXPECT_EQ(host.getRank(), mRank);
}

TEST_F(NCCLWindowAllocatorTest, BasicAllocation)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    const size_t bufferSize = 1024 * 1024; // 1MB
    auto buffer = allocator.requestBuffer(*mComm, bufferSize);

    EXPECT_TRUE(buffer.isValid());
    EXPECT_NE(buffer.ptr, nullptr);
    EXPECT_NE(buffer.window, nullptr);
    EXPECT_EQ(buffer.size, bufferSize);
    EXPECT_GE(buffer.handle, 0);

    // Verify we can search for it
    auto found = allocator.searchBuffer(*mComm, buffer.ptr);
    EXPECT_TRUE(found.isValid());
    EXPECT_EQ(found.ptr, buffer.ptr);

    // Release the buffer
    allocator.releaseBuffer(*mComm, buffer.ptr);
}

TEST_F(NCCLWindowAllocatorTest, RequestedBuffersFollowUnsuppressedRequests)
{
    using Access = nccl_util::NCCLWindowAllocatorTestAccess;
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto const testComm = createWindowComm(*mComm, 0, mRank);
    size_t constexpr kBufferSize = 4 * 1024;

    // The flag is process-wide: start from an unrequested state and restore it on every exit.
    RestoreRequested const restore{allocator, false};

    // Suppressed sections are not SPMD, so their requests are not recorded.
    bool const previouslySuppressed = allocator.setWindowAllocationSuppressed(true);
    EXPECT_FALSE(allocator.requestBuffer(*testComm, kBufferSize).isValid());
    allocator.setWindowAllocationSuppressed(previouslySuppressed);
    EXPECT_FALSE(allocator.hasRequestedBuffers());

    auto const buffer = allocator.requestBuffer(*testComm, kBufferSize);
    ASSERT_TRUE(buffer.isValid());
    EXPECT_TRUE(allocator.hasRequestedBuffers());
    allocator.releaseBuffer(*testComm, buffer.ptr);
    EXPECT_TRUE(allocator.hasRequestedBuffers());

    // A request that gets no buffer is recorded too: every rank makes it.
    Access::exchangeBufferRequested(allocator, false);
    Access::recordSymmetricFailure(allocator, *testComm, 2 * kBufferSize);
    EXPECT_FALSE(allocator.requestBuffer(*testComm, 2 * kBufferSize).isValid());
    EXPECT_TRUE(allocator.hasRequestedBuffers());
}

TEST_F(NCCLWindowAllocatorTest, ExplicitStreamAllocationAndCapture)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto const testComm = createWindowComm(*mComm, 0, mRank);
    tr::CudaStream const stream;
    size_t constexpr kBufferSize = 4 * 1024;
    int64_t constexpr kOwner = 505;

    auto const buffer = allocator.requestBuffer(*testComm, kBufferSize, stream.get());
    ASSERT_TRUE(buffer.isValid());
    allocator.releaseBuffer(*testComm, buffer.ptr);

    TLLM_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    allocator.setGraphPoolOwner(kOwner);
    nccl_util::NCCLWindowBuffer reusedBuffer;
    nccl_util::NCCLWindowBuffer newBuffer;
    EXPECT_NO_THROW(reusedBuffer = allocator.requestBuffer(*testComm, kBufferSize, stream.get()));
    {
        if (nccl_util::isNcclWindowRegistrationCaptureSupported())
        {
            EXPECT_NO_THROW(newBuffer = allocator.requestBuffer(*testComm, kBufferSize * 2, stream.get()));
        }
        else
        {
            ExpectedLifecycleWarning const expectedWarning{allocator};
            EXPECT_NO_THROW(newBuffer = allocator.requestBuffer(*testComm, kBufferSize * 2, stream.get()));
        }
    }
    allocator.setGraphPoolOwner(-1);
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamEndCapture(stream.get(), &graph), cudaSuccess);
    if (graph)
    {
        TLLM_CUDA_CHECK(cudaGraphDestroy(graph));
    }

    EXPECT_TRUE(reusedBuffer.isValid());
    EXPECT_EQ(reusedBuffer.ptr, buffer.ptr);
    bool const captureSupported = nccl_util::isNcclWindowRegistrationCaptureSupported();
    EXPECT_EQ(newBuffer.isValid(), captureSupported);
    EXPECT_EQ(allocator.getBufferCount(*testComm), captureSupported ? 2 : 1);
    allocator.releaseBuffer(*testComm, reusedBuffer.ptr);
    allocator.releaseBuffer(*testComm, newBuffer.ptr);
    allocator.releaseGraphPoolOwner(kOwner);

    nccl_util::ScopedNCCLWindowBuffer const scopedBuffer(testComm, kBufferSize * 2, stream.get());
    EXPECT_TRUE(scopedBuffer.getBuffer().isValid());
}

TEST_F(NCCLWindowAllocatorTest, DeviceUsageFollowsTheBufferPool)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    auto const before = allocator.getDeviceUsage(device);
    auto testComm = createWindowComm(*mComm, 0, mRank);
    size_t constexpr kBufferSize = 256 * 1024;

    auto buffer = allocator.requestBuffer(*testComm, kBufferSize);
    ASSERT_TRUE(buffer.isValid());
    auto const held = allocator.getDeviceUsage(device);
    EXPECT_EQ(held.bufferCount, before.bufferCount + 1);
    EXPECT_EQ(held.totalBytes, before.totalBytes + kBufferSize);
    EXPECT_EQ(held.inUseBytes, before.inUseBytes + kBufferSize);

    allocator.releaseBuffer(*testComm, buffer.ptr);
    auto const pooled = allocator.getDeviceUsage(device);
    EXPECT_EQ(pooled.bufferCount, before.bufferCount + 1);
    EXPECT_EQ(pooled.totalBytes, before.totalBytes + kBufferSize);
    EXPECT_EQ(pooled.inUseBytes, before.inUseBytes);

    testComm.reset();
    auto const after = allocator.getDeviceUsage(device);
    EXPECT_EQ(after.bufferCount, before.bufferCount);
    EXPECT_EQ(after.totalBytes, before.totalBytes);
    EXPECT_EQ(after.inUseBytes, before.inUseBytes);
}

TEST_F(NCCLWindowAllocatorTest, BufferReuse)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    const size_t bufferSize = 512 * 1024; // 512KB

    // Allocate first buffer
    auto buffer1 = allocator.requestBuffer(*mComm, bufferSize);
    EXPECT_TRUE(buffer1.isValid());
    void* ptr1 = buffer1.ptr;

    // Release it
    allocator.releaseBuffer(*mComm, ptr1);

    // Request another buffer of the same size - should reuse
    auto buffer2 = allocator.requestBuffer(*mComm, bufferSize);
    EXPECT_TRUE(buffer2.isValid());
    EXPECT_EQ(buffer2.ptr, ptr1); // Should be the same buffer

    allocator.releaseBuffer(*mComm, buffer2.ptr);
}

TEST_F(NCCLWindowAllocatorTest, EagerRequestInsideGraphOwnerScopeUsesUnownedBuffer)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    allocator.setGraphPoolOwner(404);
    auto buffer = allocator.requestBuffer(*mComm, 128 * 1024);
    allocator.setGraphPoolOwner(-1);

    ASSERT_TRUE(buffer.isValid());
    allocator.releaseBuffer(*mComm, buffer.ptr);
}

TEST_F(NCCLWindowAllocatorTest, CaptureWithoutOwnerUsesUnregisteredFallback)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    ExpectedLifecycleWarning const expectedWarning{allocator};
    auto const captureStream = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard const streamGuard{captureStream};
    auto const stream = captureStream.stream();
    auto marker = torch::empty({1}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
    cudaGraph_t graph = nullptr;

    allocator.setGraphPoolOwner(-1);
    TLLM_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    TLLM_CUDA_CHECK(cudaMemsetAsync(marker.data_ptr(), 0, 1, stream));
    auto buffer = allocator.requestBuffer(*mComm, 512 * 1024, stream);
    EXPECT_FALSE(buffer.isValid());
    TLLM_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TLLM_CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_F(NCCLWindowAllocatorTest, GraphPoolsReserveAndReuseBuffers)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    constexpr size_t bufferSize = 512 * 1024;
    auto const captureStream = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard const streamGuard{captureStream};
    auto const stream = captureStream.stream();

    auto eagerBuffer = allocator.requestBuffer(*mComm, bufferSize, stream);
    ASSERT_TRUE(eagerBuffer.isValid());
    void* const firstPtr = eagerBuffer.ptr;
    allocator.releaseBuffer(*mComm, firstPtr);

    auto captureRequest = [&](int64_t owner, bool release = true)
    {
        cudaGraph_t graph = nullptr;
        TLLM_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        allocator.setGraphPoolOwner(owner);
        auto buffer = allocator.requestBuffer(*mComm, bufferSize, stream);
        EXPECT_TRUE(buffer.isValid());
        TLLM_CUDA_CHECK(cudaMemsetAsync(buffer.ptr, 0, 1, stream));
        if (release)
        {
            allocator.releaseBuffer(*mComm, buffer.ptr);
        }
        TLLM_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        TLLM_CUDA_CHECK(cudaGraphDestroy(graph));
        allocator.setGraphPoolOwner(-1);
        return buffer.ptr;
    };

    EXPECT_EQ(captureRequest(101), firstPtr);
    EXPECT_EQ(captureRequest(101), firstPtr); // A different graph sharing the pool.

    auto secondEagerBuffer = allocator.requestBuffer(*mComm, bufferSize, stream);
    ASSERT_TRUE(secondEagerBuffer.isValid());
    void* const secondPtr = secondEagerBuffer.ptr;
    EXPECT_NE(secondPtr, firstPtr);
    allocator.releaseBuffer(*mComm, secondPtr);

    EXPECT_EQ(captureRequest(202), secondPtr);

    auto thirdEagerBuffer = allocator.requestBuffer(*mComm, bufferSize, stream);
    ASSERT_TRUE(thirdEagerBuffer.isValid());
    EXPECT_NE(thirdEagerBuffer.ptr, firstPtr);
    EXPECT_NE(thirdEagerBuffer.ptr, secondPtr);
    allocator.releaseGraphPoolOwner(101);
    allocator.releaseGraphPoolOwner(202);
    auto reclaimedBuffer = allocator.requestBuffer(*mComm, bufferSize, stream);
    EXPECT_TRUE(reclaimedBuffer.ptr == firstPtr || reclaimedBuffer.ptr == secondPtr);
    allocator.releaseBuffer(*mComm, reclaimedBuffer.ptr);
    allocator.releaseBuffer(*mComm, thirdEagerBuffer.ptr);

    void* const deferredPtr = captureRequest(303, false);
    {
        ExpectedLifecycleWarning const expectedWarning{allocator};
        allocator.releaseGraphPoolOwner(303);
    }
    allocator.releaseBuffer(*mComm, deferredPtr);
    auto deferredReclaimedBuffer = allocator.requestBuffer(*mComm, bufferSize, stream);
    EXPECT_EQ(deferredReclaimedBuffer.ptr, deferredPtr);
    allocator.releaseBuffer(*mComm, deferredReclaimedBuffer.ptr);
}

TEST_F(NCCLWindowAllocatorTest, BestFitReuse)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    // Allocate buffers of different sizes
    auto buffer1MB = allocator.requestBuffer(*mComm, 1024 * 1024);
    auto buffer2MB = allocator.requestBuffer(*mComm, 2 * 1024 * 1024);
    auto buffer512KB = allocator.requestBuffer(*mComm, 512 * 1024);

    void* ptr1MB = buffer1MB.ptr;
    void* ptr2MB = buffer2MB.ptr;
    void* ptr512KB = buffer512KB.ptr;

    // Release all
    allocator.releaseBuffer(*mComm, ptr1MB);
    allocator.releaseBuffer(*mComm, ptr2MB);
    allocator.releaseBuffer(*mComm, ptr512KB);

    // Request 768KB - should reuse 1MB (best fit, smallest that fits)
    auto buffer768KB = allocator.requestBuffer(*mComm, 768 * 1024);
    EXPECT_TRUE(buffer768KB.isValid());
    EXPECT_EQ(buffer768KB.ptr, ptr1MB);       // Should reuse 1MB buffer
    EXPECT_EQ(buffer768KB.size, 1024 * 1024); // Original size

    allocator.releaseBuffer(*mComm, buffer768KB.ptr);
}

TEST_F(NCCLWindowAllocatorTest, FailureCacheIsSizeAwareForNewAllocations)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto testComm = createWindowComm(*mComm, 0, mRank);

    constexpr size_t failureSize = 1024 * 1024;
    nccl_util::NCCLWindowAllocatorTestAccess::recordSymmetricFailure(allocator, *testComm, failureSize);

    auto smallBuffer = allocator.requestBuffer(*testComm, failureSize / 2);
    ASSERT_TRUE(smallBuffer.isValid());
    EXPECT_EQ(allocator.getBufferCount(*testComm), 1);

    auto failedBuffer = allocator.requestBuffer(*testComm, failureSize);
    EXPECT_FALSE(failedBuffer.isValid());
    EXPECT_EQ(allocator.getBufferCount(*testComm), 1);

    allocator.releaseBuffer(*testComm, smallBuffer.ptr);
    testComm.reset();
}

TEST_F(NCCLWindowAllocatorTest, DisablesWindowRegistrationWhenPeerAccessUnsupported)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    constexpr size_t kBufferSize = 256 * 1024;

    {
        RestoreRequested const restoreRequested{allocator, false};

        ScopedWindowCapabilityHooks const hooks{allocator, mRank, /*disableP2pOnRank=*/1};
        auto noP2pComm = createWindowComm(*mComm, 0, mRank);

        auto const first = allocator.requestBuffer(*noP2pComm, kBufferSize);
        EXPECT_FALSE(first.isValid());
        EXPECT_FALSE(allocator.hasRequestedBuffers());
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        if (first.isValid())
        {
            allocator.releaseBuffer(*noP2pComm, first.ptr);
        }

        auto const second = allocator.requestBuffer(*noP2pComm, kBufferSize);
        EXPECT_FALSE(second.isValid());
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        if (second.isValid())
        {
            allocator.releaseBuffer(*noP2pComm, second.ptr);
        }

        // A communicator disabled for windows must return early during graph capture without requiring an owner.
        {
            auto const captureStream = at::cuda::getStreamFromPool();
            c10::cuda::CUDAStreamGuard const streamGuard{captureStream};
            auto const stream = captureStream.stream();
            cudaGraph_t graph = nullptr;
            allocator.setGraphPoolOwner(-1);
            TLLM_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            auto const capturedBuf = allocator.requestBuffer(*noP2pComm, kBufferSize, stream);
            EXPECT_FALSE(capturedBuf.isValid());
            EXPECT_EQ(gWindowRegisterCallCount, 0);
            TLLM_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            TLLM_CUDA_CHECK(cudaGraphDestroy(graph));
        }

#if BUILD_PYT
        auto [tensor, buf] = nccl_util::createNCCLWindowTensor(noP2pComm, {16, 16}, torch::kFloat32);
        EXPECT_FALSE(buf.isValid());
        EXPECT_FALSE(tensor.defined());
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        if (tensor.defined() && buf.isValid())
        {
            allocator.releaseTensorBuffer(
                *noP2pComm, tensor.storage().unsafeGetStorageImpl(), at::cuda::getCurrentCUDAStream().stream());
        }
#endif
        EXPECT_EQ(allocator.getBufferCount(*noP2pComm), 0);
    }

    {
        // Registration must inspect ncclCommCuDevice(comm), not the calling thread's current CUDA device.
        ScopedWindowCapabilityHooks const hooks{allocator, mRank, /*disableP2pOnRank=*/1};
        auto borrowedComm = createSplitComm(*mComm, 0, mRank);
        std::vector<int> ranks(static_cast<size_t>(mWorldSize));
        std::iota(ranks.begin(), ranks.end(), 0);
        {
            c10::cuda::CUDAGuard const deviceGuard(0);
            nccl_util::registerHostCommunicator(*borrowedComm, MPI_COMM_WORLD, ranks);
        }
        int commDevice = -1;
        TLLM_NCCL_CHECK(ncclCommCuDevice(*borrowedComm, &commDevice));
        EXPECT_EQ(gLastPciBusIdDevice, commDevice);

        auto const buf = allocator.requestBuffer(*borrowedComm, kBufferSize);
        EXPECT_FALSE(buf.isValid());
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        if (buf.isValid())
        {
            allocator.releaseBuffer(*borrowedComm, buf.ptr);
        }
    }

    {
        auto p2pComm = createWindowComm(*mComm, 0, mRank);
        if (allRanksHaveVisibleHardwareP2p(*p2pComm, MPI_COMM_WORLD))
        {
            ScopedWindowRegisterCounter const counter{allocator};
            auto const buf = allocator.requestBuffer(*p2pComm, kBufferSize);
            ASSERT_TRUE(buf.isValid());
            EXPECT_EQ(gWindowRegisterCallCount, 1);
            allocator.releaseBuffer(*p2pComm, buf.ptr);
        }
    }
}

TEST_F(NCCLWindowAllocatorTest, MaskedPeerDiscoveryAndUnrelatedErrorHandling)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    constexpr size_t kBufferSize = 256 * 1024;

    {
        ScopedWindowCapabilityHooks const hooks{
            allocator, mRank, /*disableP2pOnRank=*/-1, cudaErrorInvalidDevice, /*nvmlResult=*/false};
        auto maskedNoP2pComm = createWindowComm(*mComm, 0, mRank);

        auto const buf = allocator.requestBuffer(*maskedNoP2pComm, kBufferSize);
        EXPECT_FALSE(buf.isValid());
        EXPECT_GT(gNvmlPeerAccessCallCount, 0);
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        if (buf.isValid())
        {
            allocator.releaseBuffer(*maskedNoP2pComm, buf.ptr);
        }
    }

    if (nativeNvmlConfirmsSameHostPeersP2p(*mComm, MPI_COMM_WORLD))
    {
        // On a natively NVML-P2P-capable same-host pair, exercise the real NVMLWrapper::nvmlDeviceGetP2PStatus
        // fallback path and assert that the eligibility gate permits the registration attempt.
        ScopedWindowCapabilityHooks const hooks{allocator, mRank, /*disableP2pOnRank=*/-1, cudaErrorInvalidDevice,
            /*nvmlResult=*/false, /*failPciBusIdOnRank=*/-1, /*useRealNvml=*/true};
        auto const prevRegister
            = nccl_util::NCCLWindowAllocatorTestAccess::exchangeWindowRegisterFunc(allocator, &probeOnlyWindowRegister);
        auto realNvmlComm = createWindowComm(*mComm, 0, mRank);

        auto const buf = allocator.requestBuffer(*realNvmlComm, kBufferSize);
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeWindowRegisterFunc(allocator, prevRegister);
        EXPECT_EQ(gNvmlPeerAccessCallCount, 0);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_EQ(gWindowRegisterCallCount, 1);
        EXPECT_FALSE(buf.isValid());
    }

    {
        ScopedWindowCapabilityHooks const hooks{
            allocator, mRank, /*disableP2pOnRank=*/-1, cudaErrorUnknown, /*nvmlResult=*/true};
        auto unrelatedErrComm = createWindowComm(*mComm, 0, mRank);

        auto const buf = allocator.requestBuffer(*unrelatedErrComm, kBufferSize);
        EXPECT_FALSE(buf.isValid());
        EXPECT_EQ(gNvmlPeerAccessCallCount, 0);
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        if (buf.isValid())
        {
            allocator.releaseBuffer(*unrelatedErrComm, buf.ptr);
        }
    }

    {
        ScopedWindowCapabilityHooks const hooks{
            allocator, mRank, /*disableP2pOnRank=*/-1, cudaSuccess, /*nvmlResult=*/false, /*failPciBusIdOnRank=*/1};
        std::shared_ptr<ncclComm_t> errComm;
        EXPECT_NO_THROW(errComm = createWindowComm(*mComm, 0, mRank));
        ASSERT_NE(errComm, nullptr);
        nccl_util::NCCLWindowBuffer buf;
        EXPECT_NO_THROW(buf = allocator.requestBuffer(*errComm, kBufferSize));
        EXPECT_FALSE(buf.isValid());
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        if (buf.isValid())
        {
            allocator.releaseBuffer(*errComm, buf.ptr);
        }
    }

    {
        auto failedSetupComm = createSplitComm(*mComm, 0, mRank);
        std::vector<int> ranks(static_cast<size_t>(mWorldSize));
        std::iota(ranks.begin(), ranks.end(), 0);
        gHookRank = mRank;
        gFailCommCountOnRank = 1;
        auto prevCommCount = nccl_util::NCCLWindowAllocatorTestAccess::exchangeCommCountFunc(&fakeCommCount);
        EXPECT_ANY_THROW(nccl_util::registerHostCommunicator(*failedSetupComm, MPI_COMM_WORLD, ranks));
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeCommCountFunc(prevCommCount);
        gFailCommCountOnRank = -1;
        gHookRank = -1;
        EXPECT_ANY_THROW(nccl_util::hostAllTrue(*failedSetupComm, true));

        gHookRank = mRank;
        gFailCommCuDeviceOnRank = 1;
        auto prevCommCuDevice = nccl_util::NCCLWindowAllocatorTestAccess::exchangeCommCuDeviceFunc(&fakeCommCuDevice);
        EXPECT_ANY_THROW(nccl_util::registerHostCommunicator(*failedSetupComm, MPI_COMM_WORLD, ranks));
        nccl_util::NCCLWindowAllocatorTestAccess::exchangeCommCuDeviceFunc(prevCommCuDevice);
        gFailCommCuDeviceOnRank = -1;
        gHookRank = -1;
        EXPECT_ANY_THROW(nccl_util::hostAllTrue(*failedSetupComm, true));

        // Verify a failed asymmetric re-registration with wrong rank order preserves a prior valid registration.
        nccl_util::registerHostCommunicator(*failedSetupComm, MPI_COMM_WORLD, ranks);
        std::vector<int> wrongOrderRanks(ranks.rbegin(), ranks.rend());
        auto const& candidateRanks = (mRank == mWorldSize - 1) ? wrongOrderRanks : ranks;
        EXPECT_ANY_THROW(nccl_util::registerHostCommunicator(*failedSetupComm, MPI_COMM_WORLD, candidateRanks));
        EXPECT_TRUE(nccl_util::hostAllTrue(*failedSetupComm, true));
    }
}

#if BUILD_PYT
TEST(PgUtilsTest, InitPgValidatesAndPreservesLocalWorldRanksAtomically)
{
    class PgCleanup
    {
    public:
        ~PgCleanup()
        {
            tensorrt_llm::pg_utils::shutdown_pg();
        }
    } const pgCleanup{};

    constexpr int kRank = 0;
    constexpr int kWorldSize = 2;
    auto world1 = c10::make_intrusive<c10d::ProcessGroup>(kRank, kWorldSize);
    auto local1 = c10::make_intrusive<c10d::ProcessGroup>(kRank, kWorldSize);
    auto world2 = c10::make_intrusive<c10d::ProcessGroup>(kRank, kWorldSize);
    auto local2 = c10::make_intrusive<c10d::ProcessGroup>(kRank, kWorldSize);
    std::vector<int> const ranks{0, 1};
    std::unordered_set<int> const expectedRanks(ranks.begin(), ranks.end());
    tensorrt_llm::pg_utils::init_pg(world1, local1, ranks);
    EXPECT_EQ(tensorrt_llm::pg_utils::get_local_world_ranks(), expectedRanks);
    EXPECT_ANY_THROW(tensorrt_llm::pg_utils::init_pg(world2, local2, {}));
    EXPECT_EQ(tensorrt_llm::pg_utils::get_world_pg(), world1);
    EXPECT_EQ(tensorrt_llm::pg_utils::get_local_pg(), local1);
    EXPECT_EQ(tensorrt_llm::pg_utils::get_local_world_ranks(), expectedRanks);
    EXPECT_NO_THROW(tensorrt_llm::pg_utils::init_pg(world2, nullptr, {}));
    EXPECT_EQ(tensorrt_llm::pg_utils::get_world_pg(), world2);
    EXPECT_EQ(tensorrt_llm::pg_utils::get_local_pg(), nullptr);
    EXPECT_TRUE(tensorrt_llm::pg_utils::get_local_world_ranks().empty());
}
#endif

TEST_F(NCCLWindowAllocatorTest, RegistrationCapabilityProbesDoNotBlockOnAllocatorMutex)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto const expectedWorldSupported = nccl_util::NCCLWindowAllocatorTestAccess::storedCommWindowSupported(*mComm);
    EXPECT_TRUE(expectedWorldSupported.has_value());

    auto comm = createSplitComm(*mComm, 0, mRank);
    std::vector<int> ranks(static_cast<size_t>(mWorldSize));
    std::iota(ranks.begin(), ranks.end(), 0);

    // Hold mMutex on rank 0 as an in-flight window allocation holding mMutex across a host collective would,
    // while another thread on rank 0 and all peers register a new communicator.
    std::unique_lock<std::mutex> heldLock;
    if (mRank == 0)
    {
        heldLock = nccl_util::NCCLWindowAllocatorTestAccess::holdAllocatorLock(allocator);
    }
    auto regFuture = std::async(
        std::launch::async, [&comm, &ranks]() { nccl_util::registerHostCommunicator(*comm, MPI_COMM_WORLD, ranks); });
    bool const completedWhileHeld = (regFuture.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    if (heldLock.owns_lock())
    {
        heldLock.unlock();
    }
    regFuture.get();
    EXPECT_TRUE(completedWhileHeld) << "registerHostCommunicator blocked on NCCLWindowAllocator::mMutex";
    EXPECT_EQ(nccl_util::NCCLWindowAllocatorTestAccess::storedCommWindowSupported(*comm), expectedWorldSupported);
    if (expectedWorldSupported.has_value())
    {
        EXPECT_EQ(nccl_util::NCCLWindowAllocatorTestAccess::isCommWindowSupported(*comm), *expectedWorldSupported);
    }

    // Two distinct full-world communicators on MPI_COMM_WORLD (as with a tuned communicator created alongside
    // the default communicator): a full-world registration must use kNcclWindowRegistration rather than tagless
    // MPI_Allreduce so it cannot collide with an in-flight allocation vote on the already-registered communicator.
    {
        auto secondWorldComm = createSplitComm(*mComm, 0, mRank);
        int const allocTag = static_cast<int>(mpi::MpiTag::kNcclWindowAllocation);
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

        if (mRank == 0)
        {
            auto allocFuture
                = std::async(std::launch::async, [this]() { return nccl_util::hostAllTrue(*mComm, false); });
            bool sawTaggedSetup = false;
            bool allocCollidedWithSetup = false;
            int probedTag = MPI_ANY_TAG;
            while (!sawTaggedSetup && !allocCollidedWithSetup)
            {
                int flag = 0;
                MPI_Status status{};
                MPICHECK(MPI_Iprobe(/*source=*/1, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &status));
                if (flag != 0)
                {
                    sawTaggedSetup = true;
                    probedTag = status.MPI_TAG;
                    break;
                }
                if (allocFuture.wait_for(std::chrono::milliseconds(1)) == std::future_status::ready)
                {
                    allocCollidedWithSetup = true;
                    break;
                }
            }
            EXPECT_TRUE(sawTaggedSetup) << "full-world registration bypassed tagged exchange";
            EXPECT_NE(probedTag, allocTag) << "full-world registration reused kNcclWindowAllocation";
            EXPECT_FALSE(allocCollidedWithSetup)
                << "full-world allocation vote collided with concurrent full-world registration";
            if (sawTaggedSetup)
            {
                std::unique_lock<std::mutex> lock;
                if (completedWhileHeld)
                {
                    lock = nccl_util::NCCLWindowAllocatorTestAccess::holdAllocatorLock(allocator);
                }
                nccl_util::registerHostCommunicator(*secondWorldComm, MPI_COMM_WORLD, ranks);
                EXPECT_FALSE(allocFuture.get()) << "full-world allocation vote did not observe rank 0 false vote";
            }
            else
            {
                // Drain non-zero ranks' post-registration hostAllTrue(*mComm, true) so no rank hangs on mismatch.
                (void) allocFuture.get();
                (void) nccl_util::hostAllTrue(*mComm, true);
            }
        }
        else
        {
            bool setupThrew = false;
            try
            {
                nccl_util::registerHostCommunicator(*secondWorldComm, MPI_COMM_WORLD, ranks);
            }
            catch (std::exception const&)
            {
                setupThrew = true;
            }
            EXPECT_FALSE(setupThrew) << "full-world registration collided with pending allocation allreduce";
            EXPECT_FALSE(nccl_util::hostAllTrue(*mComm, true)) << "full-world allocation vote missed rank 0 false vote";
        }

        EXPECT_EQ(nccl_util::NCCLWindowAllocatorTestAccess::storedCommWindowSupported(*secondWorldComm),
            expectedWorldSupported)
            << "stored full-world capability diverged from uncontended registration";
        if (expectedWorldSupported.has_value())
        {
            EXPECT_EQ(nccl_util::NCCLWindowAllocatorTestAccess::isCommWindowSupported(*secondWorldComm),
                *expectedWorldSupported);
        }
    }

    if (mWorldSize >= 4)
    {
        // Verify strict-subgroup registration ({0, 1, 2}) does not reuse kNcclWindowAllocation and stores the
        // same capability as an uncontended registration. Probing rank 1's incoming setup message with MPI_Probe
        // inspects its tag without consuming it or relying on MPI send buffering, so a shared-tag regression fails
        // cleanly even under rendezvous-only transports.
        bool const inSub = (mRank == 0 || mRank == 1);
        auto subComm = createSplitComm(*mComm, inSub ? 0 : 1, mRank);
        if (inSub)
        {
            nccl_util::registerHostCommunicator(*subComm, MPI_COMM_WORLD, {0, 1});
        }
        bool const inSetup = (mRank == 0 || mRank == 1 || mRank == 2);
        auto baselineSetupComm = createSplitComm(*mComm, inSetup ? 0 : 1, mRank);
        std::optional<bool> expectedSetupSupported;
        if (inSetup)
        {
            nccl_util::registerHostCommunicator(*baselineSetupComm, MPI_COMM_WORLD, {0, 1, 2});
            expectedSetupSupported
                = nccl_util::NCCLWindowAllocatorTestAccess::storedCommWindowSupported(*baselineSetupComm);
            EXPECT_TRUE(expectedSetupSupported.has_value());
        }
        auto setupComm = createSplitComm(*mComm, inSetup ? 0 : 1, mRank);

        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        int const allocTag = static_cast<int>(mpi::MpiTag::kNcclWindowAllocation);
        if (mRank == 0)
        {
            MPI_Status probeStatus{};
            MPICHECK(MPI_Probe(/*source=*/1, MPI_ANY_TAG, MPI_COMM_WORLD, &probeStatus));
            EXPECT_NE(probeStatus.MPI_TAG, allocTag) << "strict-subgroup registration reused kNcclWindowAllocation";

            std::unique_lock<std::mutex> lock;
            if (completedWhileHeld)
            {
                lock = nccl_util::NCCLWindowAllocatorTestAccess::holdAllocatorLock(allocator);
            }
            nccl_util::registerHostCommunicator(*setupComm, MPI_COMM_WORLD, {0, 1, 2});
        }
        else if (mRank == 1 || mRank == 2)
        {
            nccl_util::registerHostCommunicator(*setupComm, MPI_COMM_WORLD, {0, 1, 2});
        }

        if (mRank == 0)
        {
            EXPECT_FALSE(nccl_util::hostAllTrue(*subComm, true));
        }
        else if (mRank == 1)
        {
            EXPECT_FALSE(nccl_util::hostAllTrue(*subComm, false));
        }

        if (inSetup)
        {
            EXPECT_EQ(
                nccl_util::NCCLWindowAllocatorTestAccess::storedCommWindowSupported(*setupComm), expectedSetupSupported)
                << "stored window capability diverged from uncontended registration";
            if (expectedSetupSupported.has_value())
            {
                EXPECT_EQ(nccl_util::NCCLWindowAllocatorTestAccess::isCommWindowSupported(*setupComm),
                    *expectedSetupSupported);
            }
        }
    }
}

TEST_F(NCCLWindowAllocatorTest, SubgroupWindowCapabilityUsesCommunicatorMembersOnly)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    constexpr size_t kBufferSize = 256 * 1024;

    {
        ScopedWindowCapabilityHooks const hooks{allocator, mRank, /*disableP2pOnRank=*/mWorldSize - 1};
        auto reversedComm = createSplitComm(*mComm, 0, mWorldSize - 1 - mRank);
        std::vector<int> reversedRanks(static_cast<size_t>(mWorldSize));
        for (int idx = 0; idx < mWorldSize; ++idx)
        {
            reversedRanks[static_cast<size_t>(idx)] = mWorldSize - 1 - idx;
        }
        nccl_util::registerHostCommunicator(*reversedComm, MPI_COMM_WORLD, reversedRanks);

        auto const buf = allocator.requestBuffer(*reversedComm, kBufferSize);
        EXPECT_FALSE(buf.isValid());
        EXPECT_EQ(gWindowRegisterCallCount, 0);
        if (buf.isValid())
        {
            allocator.releaseBuffer(*reversedComm, buf.ptr);
        }
    }

    if (mWorldSize >= 4)
    {
        bool const isMember = (mRank == 1 || mRank == 3);
        auto subComm = createSplitComm(*mComm, isMember ? 1 : 0, mRank);
        if (isMember)
        {
            ScopedWindowCapabilityHooks const hooks{allocator, mRank, /*disableP2pOnRank=*/3};
            nccl_util::registerHostCommunicator(*subComm, MPI_COMM_WORLD, {1, 3});
            auto const buf = allocator.requestBuffer(*subComm, kBufferSize);
            EXPECT_FALSE(buf.isValid());
            EXPECT_EQ(gWindowRegisterCallCount, 0);
            if (buf.isValid())
            {
                allocator.releaseBuffer(*subComm, buf.ptr);
            }
            // Asymmetric rank-order mismatch on a strict subgroup must fail without hanging and preserve prior state.
            std::vector<int> const mismatchedSubRanks = (mRank == 3) ? std::vector<int>{3, 1} : std::vector<int>{1, 3};
            EXPECT_ANY_THROW(nccl_util::registerHostCommunicator(*subComm, MPI_COMM_WORLD, mismatchedSubRanks));
            EXPECT_TRUE(nccl_util::hostAllTrue(*subComm, true));
        }

        // Canonical sorted MPI_Group_incl handles callers whose own-position check passes despite differing peer order.
        bool const isThreeMember = (mRank < 3);
        auto threeComm = createSplitComm(*mComm, isThreeMember ? 1 : 0, mRank);
        if (isThreeMember)
        {
            ScopedWindowCapabilityHooks const hooks{allocator, mRank, /*disableP2pOnRank=*/2};
            std::vector<int> const threeRanks = (mRank == 0) ? std::vector<int>{0, 2, 1} : std::vector<int>{0, 1, 2};
            EXPECT_NO_THROW(nccl_util::registerHostCommunicator(*threeComm, MPI_COMM_WORLD, threeRanks));
            auto const buf = allocator.requestBuffer(*threeComm, kBufferSize);
            EXPECT_FALSE(buf.isValid());
            EXPECT_EQ(gWindowRegisterCallCount, 0);
            if (buf.isValid())
            {
                allocator.releaseBuffer(*threeComm, buf.ptr);
            }
        }
    }
    else
    {
        auto subComm = createSplitComm(*mComm, mRank, 0);
        if (mRank == 1)
        {
            ScopedWindowRegisterCounter const counter{allocator};
            nccl_util::registerHostCommunicator(*subComm, MPI_COMM_WORLD, {1});
            auto const buf = allocator.requestBuffer(*subComm, kBufferSize);
            ASSERT_TRUE(buf.isValid());
            EXPECT_EQ(gWindowRegisterCallCount, 1);
            allocator.releaseBuffer(*subComm, buf.ptr);
        }
    }
}

TEST_F(NCCLWindowAllocatorTest, FailureCacheDoesNotDisableReusableBuffers)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto testComm = createWindowComm(*mComm, 0, mRank);

    auto buffer1MB = allocator.requestBuffer(*testComm, 1024 * 1024);
    ASSERT_TRUE(buffer1MB.isValid());
    void* ptr1MB = buffer1MB.ptr;
    allocator.releaseBuffer(*testComm, ptr1MB);

    nccl_util::NCCLWindowAllocatorTestAccess::recordSymmetricFailure(allocator, *testComm, 512 * 1024);

    auto reusedBuffer = allocator.requestBuffer(*testComm, 768 * 1024);
    ASSERT_TRUE(reusedBuffer.isValid());
    EXPECT_EQ(reusedBuffer.ptr, ptr1MB);
    EXPECT_EQ(allocator.getBufferCount(*testComm), 1);
    allocator.releaseBuffer(*testComm, reusedBuffer.ptr);

    auto failedBuffer = allocator.requestBuffer(*testComm, 2 * 1024 * 1024);
    EXPECT_FALSE(failedBuffer.isValid());
    EXPECT_EQ(allocator.getBufferCount(*testComm), 1);

    testComm.reset();
}

TEST_F(NCCLWindowAllocatorTest, FailureCachePreservesCaptureFallbackAndReuse)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto testComm = createWindowComm(*mComm, 0, mRank);
    constexpr size_t kBufferSize = 512 * 1024;
    constexpr int64_t kOwner = 404;
    auto const captureStream = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard const streamGuard{captureStream};
    auto const stream = captureStream.stream();

    auto eagerBuffer = allocator.requestBuffer(*testComm, kBufferSize, stream);
    ASSERT_TRUE(eagerBuffer.isValid());
    allocator.releaseBuffer(*testComm, eagerBuffer.ptr);
    nccl_util::NCCLWindowAllocatorTestAccess::recordSymmetricFailure(allocator, *testComm, kBufferSize);
    std::vector<float> values(2 * kBufferSize / sizeof(float), 1.0F);
    float* plainBuffer = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&plainBuffer, 2 * kBufferSize));
    TLLM_CUDA_CHECK(cudaMemcpyAsync(plainBuffer, values.data(), 2 * kBufferSize, cudaMemcpyHostToDevice, stream));
    TLLM_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    allocator.setGraphPoolOwner(kOwner);
    TLLM_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    auto reusedBuffer = allocator.requestBuffer(*testComm, kBufferSize, stream);
    EXPECT_EQ(reusedBuffer.ptr, eagerBuffer.ptr);
    // Assertions remain enabled: known allocation failure must not be a lifecycle warning.
    EXPECT_FALSE(allocator.requestBuffer(*testComm, kBufferSize, stream).isValid());
    allocator.releaseBuffer(*testComm, reusedBuffer.ptr);
    auto failedBuffer = allocator.requestBuffer(*testComm, 2 * kBufferSize, stream);
    EXPECT_FALSE(failedBuffer.isValid());
    TLLM_NCCL_CHECK(ncclAllReduce(plainBuffer, plainBuffer, values.size(), ncclFloat, ncclSum, *testComm, stream));
    TLLM_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    allocator.setGraphPoolOwner(-1);

    cudaGraphExec_t executable = nullptr;
    TLLM_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    TLLM_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    TLLM_CUDA_CHECK(cudaStreamSynchronize(stream));
    TLLM_CUDA_CHECK(cudaMemcpy(values.data(), plainBuffer, 2 * kBufferSize, cudaMemcpyDeviceToHost));
    for (auto const value : values)
    {
        EXPECT_EQ(value, static_cast<float>(mWorldSize));
    }
    TLLM_CUDA_CHECK(cudaFree(plainBuffer));
    TLLM_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TLLM_CUDA_CHECK(cudaGraphDestroy(graph));
    allocator.releaseGraphPoolOwner(kOwner);
    testComm.reset();
}

TEST_F(NCCLWindowAllocatorTest, FailureCacheKeepsSmallestFailureSize)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    auto testComm = createWindowComm(*mComm, 0, mRank);

    nccl_util::NCCLWindowAllocatorTestAccess::recordSymmetricFailure(allocator, *testComm, 2 * 1024 * 1024);
    nccl_util::NCCLWindowAllocatorTestAccess::recordSymmetricFailure(allocator, *testComm, 1024 * 1024);

    auto smallBuffer = allocator.requestBuffer(*testComm, 768 * 1024);
    ASSERT_TRUE(smallBuffer.isValid());
    EXPECT_EQ(allocator.getBufferCount(*testComm), 1);

    auto failedBuffer = allocator.requestBuffer(*testComm, 1536 * 1024);
    EXPECT_FALSE(failedBuffer.isValid());
    EXPECT_EQ(allocator.getBufferCount(*testComm), 1);

    allocator.releaseBuffer(*testComm, smallBuffer.ptr);
    testComm.reset();
}

TEST_F(NCCLWindowAllocatorTest, ClearsCudaErrorAfterLocalAllocationFailure)
{
    auto const clearCudaErrorIfFailed = [](int localAllocOk)
    {
        return nccl_util::NCCLWindowAllocatorTestAccess::clearCudaErrorIfSymmetricAllocationFailed(
            localAllocOk, fakeCudaGetLastError);
    };

    gCudaGetLastErrorCallCount = 0;
    EXPECT_EQ(clearCudaErrorIfFailed(1), cudaSuccess);
    EXPECT_EQ(gCudaGetLastErrorCallCount, 0);

    EXPECT_EQ(clearCudaErrorIfFailed(0), cudaErrorLaunchFailure);
    EXPECT_EQ(gCudaGetLastErrorCallCount, 1);
}

TEST_F(NCCLWindowAllocatorTest, CaptureQueryFailureUsesFallbackAndClearsCudaError)
{
    auto const clearCudaErrorIfFailed = [](cudaError_t captureError)
    {
        return nccl_util::NCCLWindowAllocatorTestAccess::clearCudaErrorIfCaptureQueryFailed(
            captureError, fakeCudaGetLastError);
    };

    gCudaGetLastErrorCallCount = 0;
    EXPECT_TRUE(clearCudaErrorIfFailed(cudaErrorStreamCaptureImplicit));
    EXPECT_EQ(gCudaGetLastErrorCallCount, 1);

    EXPECT_FALSE(clearCudaErrorIfFailed(cudaSuccess));
    EXPECT_TRUE(clearCudaErrorIfFailed(cudaErrorInvalidValue));
    EXPECT_EQ(gCudaGetLastErrorCallCount, 2);
}

TEST_F(NCCLWindowAllocatorTest, MultipleBuffers)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    const size_t bufferSize = 256 * 1024;
    std::vector<void*> ptrs;

    // Allocate multiple buffers
    for (int i = 0; i < 5; ++i)
    {
        auto buffer = allocator.requestBuffer(*mComm, bufferSize);
        EXPECT_TRUE(buffer.isValid());
        ptrs.push_back(buffer.ptr);
    }

    EXPECT_EQ(allocator.getBufferCount(*mComm), 5);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 5);

    // Release all
    for (auto* ptr : ptrs)
    {
        allocator.releaseBuffer(*mComm, ptr);
    }

    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
    EXPECT_EQ(allocator.getBufferCount(*mComm), 5); // Buffers still exist, just not in use
}

TEST_F(NCCLWindowAllocatorTest, SearchBuffer)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    const size_t bufferSize = 128 * 1024;
    auto buffer = allocator.requestBuffer(*mComm, bufferSize);

    // Test searchBuffer
    auto found = allocator.searchBuffer(*mComm, buffer.ptr);
    EXPECT_TRUE(found.isValid());
    EXPECT_EQ(found.ptr, buffer.ptr);
    // Compare against actual allocated size (ncclMemAlloc may allocate more than requested)
    EXPECT_EQ(found.size, buffer.size);
    EXPECT_GE(found.size, bufferSize); // At least the requested size

    // Test search for non-existent buffer
    void* fakePtr = reinterpret_cast<void*>(0xDEADBEEF);
    auto notFound = allocator.searchBuffer(*mComm, fakePtr);
    EXPECT_FALSE(notFound.isValid());

    allocator.releaseBuffer(*mComm, buffer.ptr);
}

TEST_F(NCCLWindowAllocatorTest, LateDestructorCannotReleaseNewLease)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    size_t const bufferSize = 128 * 1024;
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();

    auto firstLease = allocator.requestBuffer(*mComm, bufferSize, stream);
    ASSERT_TRUE(firstLease.isValid());
    ASSERT_TRUE(allocator.releaseBuffer(*mComm, firstLease.ptr, stream));

    auto secondLease = allocator.requestBuffer(*mComm, bufferSize, stream);
    ASSERT_TRUE(secondLease.isValid());
    EXPECT_EQ(secondLease.ptr, firstLease.ptr);
    EXPECT_NE(secondLease.leaseId, firstLease.leaseId);

    allocator.releaseBufferFromDestructor(*mComm, firstLease.ptr, firstLease.leaseId);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);

    EXPECT_TRUE(allocator.releaseBuffer(*mComm, secondLease.ptr, stream));
}

TEST_F(NCCLWindowAllocatorTest, GetWindowAndSize)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    const size_t bufferSize = 64 * 1024;
    auto buffer = allocator.requestBuffer(*mComm, bufferSize);

    // Test getWindow
    auto window = allocator.getWindow(*mComm, buffer.ptr);
    EXPECT_NE(window, nullptr);
    EXPECT_EQ(window, buffer.window);

    // Test getSize - compare against actual allocated size (ncclMemAlloc may allocate more than requested)
    auto size = allocator.getSize(*mComm, buffer.ptr);
    EXPECT_EQ(size, buffer.size);
    EXPECT_GE(size, bufferSize); // At least the requested size

    // Test with invalid pointer
    void* fakePtr = reinterpret_cast<void*>(0xDEADBEEF);
    EXPECT_EQ(allocator.getWindow(*mComm, fakePtr), nullptr);
    EXPECT_EQ(allocator.getSize(*mComm, fakePtr), 0);

    allocator.releaseBuffer(*mComm, buffer.ptr);
}

TEST_F(NCCLWindowAllocatorTest, GetBufferInfo)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    const size_t bufferSize = 32 * 1024;
    auto buffer = allocator.requestBuffer(*mComm, bufferSize);

    auto info = allocator.getBufferInfo(*mComm, buffer.ptr);
    EXPECT_TRUE(info.isValid());
    EXPECT_EQ(info.ptr, buffer.ptr);
    EXPECT_EQ(info.size, buffer.size);
    EXPECT_EQ(info.handle, buffer.handle);
    EXPECT_EQ(info.window, buffer.window);

    allocator.releaseBuffer(*mComm, buffer.ptr);
}

TEST_F(NCCLWindowAllocatorTest, ScopedBuffer)
{
    const size_t bufferSize = 16 * 1024;

    {
        nccl_util::ScopedNCCLWindowBuffer scopedBuffer(mComm, bufferSize);
        EXPECT_TRUE(scopedBuffer.getBuffer().isValid());
        EXPECT_NE(scopedBuffer.getPtr(), nullptr);
        // Compare against actual allocated size (ncclMemAlloc may allocate more than requested)
        EXPECT_EQ(scopedBuffer.getSize(), scopedBuffer.getBuffer().size);
        EXPECT_GE(scopedBuffer.getSize(), bufferSize); // At least the requested size
        EXPECT_NE(scopedBuffer.getWindow(), nullptr);

        // Buffer should be in use
        auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
        EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    }

    // Buffer should be released when scoped buffer goes out of scope
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
}

TEST_F(NCCLWindowAllocatorTest, CleanupOnCommDestroy)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    // Create a separate comm using split for this test
    auto testComm = createWindowComm(*mComm, 0, mRank);

    // Store the raw comm value before destruction
    ncclComm_t rawComm = *testComm;

    // Allocate some buffers
    const size_t bufferSize = 8 * 1024;
    auto buffer1 = allocator.requestBuffer(*testComm, bufferSize);
    auto buffer2 = allocator.requestBuffer(*testComm, bufferSize * 2);

    EXPECT_EQ(allocator.getBufferCount(*testComm), 2);
    EXPECT_EQ(allocator.getBufferInUseCount(*testComm), 2);

    // Verify buffers are valid
    EXPECT_TRUE(buffer1.isValid());
    EXPECT_TRUE(buffer2.isValid());

    // Manually release buffers before cleanup to avoid warnings
    allocator.releaseBuffer(*testComm, buffer1.ptr);
    allocator.releaseBuffer(*testComm, buffer2.ptr);

    // Verify buffers are released but still exist in pool
    EXPECT_EQ(allocator.getBufferInUseCount(*testComm), 0);
    EXPECT_EQ(allocator.getBufferCount(*testComm), 2); // Buffers still exist, just not in use

    // Destroy the communicator - buffers should be cleaned up automatically
    testComm.reset();

    // Verify cleanup: check that the old comm (now destroyed) no longer has buffers
    // Note: The comm is destroyed, but we can still check the allocator's internal state
    // The cleanup should have removed all buffers for this comm
    EXPECT_EQ(allocator.getBufferCount(rawComm), 0);
    EXPECT_EQ(allocator.getBufferInUseCount(rawComm), 0);
    // Note: isCommValid only checks for null, not cleaned-up state, because NCCL can reuse addresses
    // The real check is that buffers are gone, which we verify above
}

TEST_F(NCCLWindowAllocatorTest, CommValidity)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    // Valid comm should be valid
    EXPECT_TRUE(allocator.isCommValid(*mComm));

    // Null comm should be invalid
    EXPECT_FALSE(allocator.isCommValid(nullptr));
}

//==============================================================================
// Integration Tests
//==============================================================================

TEST_F(NCCLWindowAllocatorTest, MultipleComms)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    // Create two different communicators using split (different colors)
    auto comm1 = createWindowComm(*mComm, 0, mRank);
    auto comm2 = createWindowComm(*mComm, 1, mRank);

    const size_t bufferSize = 4 * 1024;

    // Allocate buffers from both comms
    auto buffer1 = allocator.requestBuffer(*comm1, bufferSize);
    auto buffer2 = allocator.requestBuffer(*comm2, bufferSize);

    EXPECT_TRUE(buffer1.isValid());
    EXPECT_TRUE(buffer2.isValid());

    // Buffers should be tracked separately per comm
    EXPECT_EQ(allocator.getBufferCount(*comm1), 1);
    EXPECT_EQ(allocator.getBufferCount(*comm2), 1);
    EXPECT_NE(buffer1.ptr, buffer2.ptr); // Different buffers from different comms

    allocator.releaseBuffer(*comm1, buffer1.ptr);
    allocator.releaseBuffer(*comm2, buffer2.ptr);

    // Clean up comms
    comm1.reset();
    comm2.reset();
}

#if ENABLE_MULTI_DEVICE && BUILD_PYT
//==============================================================================
// createNCCLWindowTensor Tests
//==============================================================================

class CreateNCCLWindowTensorTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        auto& comm = mpi::MpiComm::world();
        mWorldSize = comm.getSize();
        mRank = comm.getRank();

        if (mWorldSize < 2)
        {
            GTEST_SKIP() << "Requires at least 2 ranks (got " << mWorldSize << ")";
        }

        // Set CUDA device for this rank (required before NCCL initialization)
        int deviceCount = 0;
        TLLM_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount > 0)
        {
            int deviceId = mRank % deviceCount;
            TLLM_CUDA_CHECK(cudaSetDevice(deviceId));
        }

        // Check if NCCL window buffer support is available
        if (!nccl_util::isNcclWindowSupported())
        {
            GTEST_SKIP() << "NCCL window buffer support is not available";
        }

        std::set<int> group;
        for (int i = 0; i < mWorldSize; ++i)
        {
            group.insert(i);
        }
        mComm = getComm(group);
    }

    void TearDown() override
    {
        mComm.reset();
    }

    void releaseTensor(torch::Tensor const& tensor)
    {
        auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
        ASSERT_TRUE(allocator.releaseTensorBuffer(
            *mComm, tensor.storage().unsafeGetStorageImpl(), at::cuda::getCurrentCUDAStream()));
    }

    int mWorldSize;
    int mRank;
    std::shared_ptr<ncclComm_t> mComm;
};

TEST_F(CreateNCCLWindowTensorTest, BasicTensorCreation)
{
    using nccl_util::createNCCLWindowTensor;

    // Create a tensor with shape [4, 8] and float32 dtype
    std::vector<int64_t> shape = {4, 8};
    auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);

    // Verify tensor properties
    EXPECT_TRUE(tensor.defined());
    EXPECT_EQ(tensor.dtype(), torch::kFloat32);
    EXPECT_EQ(tensor.device().type(), torch::kCUDA);
    EXPECT_EQ(tensor.dim(), 2);
    EXPECT_EQ(tensor.size(0), 4);
    EXPECT_EQ(tensor.size(1), 8);
    EXPECT_EQ(tensor.numel(), 4 * 8);

    // Verify buffer properties
    EXPECT_TRUE(buffer.isValid());
    EXPECT_NE(buffer.ptr, nullptr);
    // ncclMemAlloc may allocate more than requested, so check at least the requested size
    EXPECT_GE(buffer.size, 4 * 8 * sizeof(float));
    EXPECT_NE(buffer.window, nullptr);

    // Verify tensor data pointer matches buffer pointer
    EXPECT_EQ(tensor.data_ptr(), buffer.ptr);

    // Tensor should be in use
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    releaseTensor(tensor);
}

TEST_F(CreateNCCLWindowTensorTest, CurrentStreamCapture)
{
    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    ExpectedLifecycleWarning const expectedWarning{allocator};
    allocator.setGraphPoolOwner(-1);
    auto const testComm = createWindowComm(*mComm, 0, mRank);
    auto const stream = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard const streamGuard(stream);

    TLLM_CUDA_CHECK(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeThreadLocal));
    torch::Tensor tensor;
    nccl_util::NCCLWindowBuffer buffer;
    EXPECT_NO_THROW(std::tie(tensor, buffer) = nccl_util::createNCCLWindowTensor(testComm, {4, 8}, torch::kFloat32));
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamEndCapture(stream.stream(), &graph), cudaSuccess);
    if (graph)
    {
        TLLM_CUDA_CHECK(cudaGraphDestroy(graph));
    }

    EXPECT_FALSE(tensor.defined());
    EXPECT_FALSE(buffer.isValid());
    EXPECT_EQ(allocator.getBufferCount(*testComm), 0);
}

TEST_F(CreateNCCLWindowTensorTest, DifferentDtypes)
{
    using nccl_util::createNCCLWindowTensor;

    std::vector<int64_t> shape = {10};

    // Test float32
    {
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
        EXPECT_EQ(tensor.dtype(), torch::kFloat32);
        // ncclMemAlloc may allocate more than requested, so check at least the requested size
        EXPECT_GE(buffer.size, 10 * sizeof(float));
        EXPECT_EQ(tensor.data_ptr(), buffer.ptr);
        releaseTensor(tensor);
    }

    // Test float16
    {
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat16);
        EXPECT_EQ(tensor.dtype(), torch::kFloat16);
        // ncclMemAlloc may allocate more than requested, so check at least the requested size
        EXPECT_GE(buffer.size, 10 * sizeof(at::Half));
        EXPECT_EQ(tensor.data_ptr(), buffer.ptr);
        releaseTensor(tensor);
    }

    // Test int32
    {
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kInt32);
        EXPECT_EQ(tensor.dtype(), torch::kInt32);
        // ncclMemAlloc may allocate more than requested, so check at least the requested size
        EXPECT_GE(buffer.size, 10 * sizeof(int32_t));
        EXPECT_EQ(tensor.data_ptr(), buffer.ptr);
        releaseTensor(tensor);
    }
}

TEST_F(CreateNCCLWindowTensorTest, DifferentShapes)
{
    using nccl_util::createNCCLWindowTensor;

    // 1D tensor
    {
        std::vector<int64_t> shape = {100};
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
        EXPECT_EQ(tensor.dim(), 1);
        EXPECT_EQ(tensor.size(0), 100);
        // ncclMemAlloc may allocate more than requested, so check at least the requested size
        EXPECT_GE(buffer.size, 100 * sizeof(float));
        releaseTensor(tensor);
    }

    // 3D tensor
    {
        std::vector<int64_t> shape = {2, 3, 4};
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
        EXPECT_EQ(tensor.dim(), 3);
        EXPECT_EQ(tensor.size(0), 2);
        EXPECT_EQ(tensor.size(1), 3);
        EXPECT_EQ(tensor.size(2), 4);
        // ncclMemAlloc may allocate more than requested, so check at least the requested size
        EXPECT_GE(buffer.size, 2 * 3 * 4 * sizeof(float));
        releaseTensor(tensor);
    }

    // 4D tensor
    {
        std::vector<int64_t> shape = {1, 2, 3, 4};
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
        EXPECT_EQ(tensor.dim(), 4);
        EXPECT_EQ(tensor.numel(), 1 * 2 * 3 * 4);
        // ncclMemAlloc may allocate more than requested, so check at least the requested size
        EXPECT_GE(buffer.size, 1 * 2 * 3 * 4 * sizeof(float));
        releaseTensor(tensor);
    }
}

TEST_F(CreateNCCLWindowTensorTest, TensorDeleterQuarantinesBuffer)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    ExpectedLifecycleWarning const expectedWarning{allocator};
    void* bufferPtr = nullptr;
    int device = -1;

    {
        std::vector<int64_t> shape = {16, 16};
        auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);

        EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
        EXPECT_TRUE(buffer.isValid());
        bufferPtr = buffer.ptr;
        device = tensor.get_device();

        // Tensor goes out of scope - the fallback deleter makes it inactive but not reusable.
    }

    // Buffer should be released (not in use anymore)
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);

    // The quarantined buffer remains registered until communicator teardown.
    EXPECT_GE(allocator.getBufferCount(*mComm), 1);
    allocator.promoteBufferReleases(device, allocator.getBufferReleaseEpoch());
    // Promotion must not make destructor-released storage reusable.
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::isQuarantined(allocator, *mComm, bufferPtr));
}

TEST_F(CreateNCCLWindowTensorTest, ExplicitReleaseThroughViewMakesBufferReusableOnStream)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};
    auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(buffer.isValid());

    auto view = tensor.view({-1});
    EXPECT_TRUE(allocator.releaseTensorBuffer(*mComm, view.storage().unsafeGetStorageImpl(), stream));
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, buffer.ptr, stream));
    EXPECT_FALSE(allocator.releaseTensorBuffer(*mComm, tensor.storage().unsafeGetStorageImpl(), stream));
}

TEST_F(CreateNCCLWindowTensorTest, SynchronizedReleaseCanBeReusedOnDifferentStream)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    cudaStream_t const warmupStream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};
    auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(buffer.isValid());
    ASSERT_TRUE(allocator.releaseTensorBuffer(*mComm, tensor.storage().unsafeGetStorageImpl(), warmupStream));

    auto const releaseEpoch = allocator.getBufferReleaseEpoch();
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    allocator.promoteBufferReleases(tensor.get_device(), releaseEpoch);

    auto const captureStream = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard const streamGuard{captureStream};
    auto const reused = allocator.requestBuffer(*mComm, buffer.size, captureStream.stream());
    ASSERT_TRUE(reused.isValid());
    EXPECT_EQ(reused.ptr, buffer.ptr);
    EXPECT_TRUE(allocator.releaseBuffer(*mComm, reused.ptr, captureStream));
}

TEST_F(CreateNCCLWindowTensorTest, PromotionExcludesReleasesAfterSnapshot)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};
    auto [first, firstBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    auto [second, secondBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(firstBuffer.isValid());
    ASSERT_TRUE(secondBuffer.isValid());

    ASSERT_TRUE(allocator.releaseTensorBuffer(first.storage().unsafeGetStorageImpl(), stream));
    auto const releaseEpoch = allocator.getBufferReleaseEpoch();
    ASSERT_TRUE(allocator.releaseTensorBuffer(second.storage().unsafeGetStorageImpl(), stream));
    allocator.promoteBufferReleases(device, releaseEpoch);

    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnAnyStream(allocator, *mComm, firstBuffer.ptr));
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, secondBuffer.ptr, stream));
}

TEST_F(CreateNCCLWindowTensorTest, TensorLeaseScopeReleasesTemporariesAndEscapesOutputs)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};
    auto [input, inputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(inputBuffer.isValid());

    allocator.beginTensorLeaseScope({input.storage().unsafeGetStorageImpl()}, device);
    EXPECT_TRUE(allocator.releaseTensorBuffer(input.storage().unsafeGetStorageImpl(), stream));
    nccl_util::NCCLWindowBuffer temporaryBuffer;
    {
        auto [temporary, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
        temporaryBuffer = buffer;
        ASSERT_TRUE(temporaryBuffer.isValid());
    }
    // The dead storage's lease remains owned by the scope until this deterministic exit.
    auto [output, outputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(temporaryBuffer.isValid());
    ASSERT_TRUE(outputBuffer.isValid());

    allocator.endTensorLeaseScope({output.storage().unsafeGetStorageImpl()}, device, stream, false);

    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, inputBuffer.ptr, stream));
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, temporaryBuffer.ptr, stream));
    EXPECT_TRUE(allocator.releaseTensorBuffer(output.storage().unsafeGetStorageImpl(), stream));
}

TEST_F(CreateNCCLWindowTensorTest, ScopeLeaseReleaseKeepsScopeAndKeptStorages)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};

    allocator.beginTensorLeaseScope({}, device);
    nccl_util::NCCLWindowBuffer temporaryBuffer;
    {
        auto [temporary, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
        temporaryBuffer = buffer;
        ASSERT_TRUE(temporaryBuffer.isValid());
    }
    auto [live, liveBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    auto [output, outputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(liveBuffer.isValid());
    ASSERT_TRUE(outputBuffer.isValid());
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 3);

    // As at a successful scope exit, the dead temporary and the live tensor that is not kept become
    // reusable on the stream. The kept output stays with the scope, which stays open.
    allocator.releaseTensorLeaseScopeLeases({output.storage().unsafeGetStorageImpl()}, device, stream);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, temporaryBuffer.ptr, stream));
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, liveBuffer.ptr, stream));

    allocator.endTensorLeaseScope({}, device, stream, false);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, outputBuffer.ptr, stream));
}

TEST_F(CreateNCCLWindowTensorTest, ScopeLeaseReleaseWithoutScopeReleasesNothing)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    ExpectedLifecycleWarning const expectedWarning{allocator};
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    auto [tensor, buffer] = createNCCLWindowTensor(mComm, {16, 16}, torch::kFloat32);
    ASSERT_TRUE(buffer.isValid());
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);

    // No scope is open, so the unscoped lease stays in use.
    allocator.releaseTensorLeaseScopeLeases({}, device, stream);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    releaseTensor(tensor);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
}

TEST_F(CreateNCCLWindowTensorTest, AuxiliaryStreamTensorJoinsCurrentThreadScope)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const completionStream = at::cuda::getCurrentCUDAStream();
    auto const auxiliaryStream = at::cuda::getStreamFromPool();
    std::vector<int64_t> shape = {16, 16};

    allocator.beginTensorLeaseScope({}, device);
    torch::Tensor tensor;
    nccl_util::NCCLWindowBuffer buffer;
    {
        c10::cuda::CUDAStreamGuard const streamGuard{auxiliaryStream};
        std::tie(tensor, buffer) = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    }
    ASSERT_TRUE(buffer.isValid());
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);

    allocator.endTensorLeaseScope({}, device, completionStream, false);

    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, buffer.ptr, completionStream));
}

TEST_F(CreateNCCLWindowTensorTest, AsymmetricTensorDestructionKeepsPoolSelectionRankSymmetric)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};
    size_t const size = 16 * 16 * sizeof(float);

    auto const bufferA = allocator.requestBuffer(*mComm, size, stream);
    auto const bufferB = allocator.requestBuffer(*mComm, size, stream);
    ASSERT_TRUE(bufferA.isValid());
    ASSERT_TRUE(bufferB.isValid());
    ASSERT_NE(bufferA.ptr, bufferB.ptr);
    EXPECT_TRUE(allocator.releaseBuffer(*mComm, bufferA.ptr, stream));
    EXPECT_TRUE(allocator.releaseBuffer(*mComm, bufferB.ptr, stream));

    allocator.beginTensorLeaseScope({}, device);
    auto [first, firstBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(firstBuffer.isValid());
    EXPECT_EQ(firstBuffer.ptr, bufferA.ptr);

    // Emulate rank-dependent Python GC timing. A remains logically in use until scope exit,
    // so the next same-sized request must select B on every rank.
    if (mRank == 0)
    {
        first = torch::Tensor();
    }
    mpi::MpiComm::world().barrier();
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);

    auto [second, secondBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(secondBuffer.isValid());
    EXPECT_EQ(secondBuffer.ptr, bufferB.ptr);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 2);

    second.fill_(static_cast<float>(mRank + 1));
    TLLM_NCCL_CHECK(
        ncclAllReduce(second.data_ptr(), second.data_ptr(), second.numel(), ncclFloat32, ncclSum, *mComm, stream));
    TLLM_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto const result = second.cpu();

    allocator.endTensorLeaseScope({}, device, stream, false);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);

    float const expected = static_cast<float>(mWorldSize * (mWorldSize + 1) / 2);
    auto const* values = result.data_ptr<float>();
    for (int64_t index = 0; index < result.numel(); ++index)
    {
        EXPECT_FLOAT_EQ(values[index], expected);
    }
}

TEST_F(CreateNCCLWindowTensorTest, NestedTensorLeaseScopesTransferEscapedOutputs)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};

    allocator.beginTensorLeaseScope({}, device);
    auto [outerInput, outerInputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(outerInputBuffer.isValid());

    allocator.beginTensorLeaseScope({outerInput.storage().unsafeGetStorageImpl()}, device);
    auto [innerOutput, innerOutputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(innerOutputBuffer.isValid());
    allocator.endTensorLeaseScope({innerOutput.storage().unsafeGetStorageImpl()}, device, stream, false);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);

    allocator.endTensorLeaseScope({}, device, stream, false);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, innerOutputBuffer.ptr, stream));
}

TEST_F(CreateNCCLWindowTensorTest, FailedCompiledScopesUnwindToEagerEntryDepth)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};

    auto const parentDepth = allocator.beginTensorLeaseScope({}, device);
    auto [input, inputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(inputBuffer.isValid());
    auto* inputStorage = input.storage().unsafeGetStorageImpl();
    auto const eagerDepth = allocator.beginTensorLeaseScope({inputStorage}, device);

    // Model two compiled boundaries whose end operations never execute after an exception.
    allocator.beginTensorLeaseScope({inputStorage}, device);
    auto [temporary, temporaryBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(temporaryBuffer.isValid());
    allocator.beginTensorLeaseScope({inputStorage}, device);
    auto [detached, detachedBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(detachedBuffer.isValid());
    detached = torch::Tensor();

    allocator.endTensorLeaseScope({inputStorage}, device, stream, true, eagerDepth);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::isQuarantined(allocator, *mComm, temporaryBuffer.ptr));
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::isQuarantined(allocator, *mComm, detachedBuffer.ptr));

    // The legitimate parent and escaped input survive; a subsequent invocation starts cleanly.
    auto const retryDepth = allocator.beginTensorLeaseScope({inputStorage}, device);
    EXPECT_EQ(retryDepth, eagerDepth);
    auto [output, outputBuffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(outputBuffer.isValid());
    EXPECT_NE(outputBuffer.ptr, temporaryBuffer.ptr);
    EXPECT_NE(outputBuffer.ptr, detachedBuffer.ptr);
    allocator.endTensorLeaseScope({inputStorage}, device, stream, false, retryDepth);
    EXPECT_TRUE(
        nccl_util::NCCLWindowAllocatorTestAccess::isReusableOnStream(allocator, *mComm, outputBuffer.ptr, stream));
    allocator.endTensorLeaseScope({}, device, stream, false, parentDepth);
    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);

    auto const freshDepth = allocator.beginTensorLeaseScope({}, device);
    EXPECT_EQ(freshDepth, parentDepth);
    allocator.endTensorLeaseScope({}, device, stream, false, freshDepth);
}

TEST_F(CreateNCCLWindowTensorTest, FailedTensorLeaseScopeQuarantinesBuffers)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};

    allocator.beginTensorLeaseScope({}, device);
    auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(buffer.isValid());
    allocator.endTensorLeaseScope({}, device, stream, true);

    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 0);
    EXPECT_TRUE(nccl_util::NCCLWindowAllocatorTestAccess::isQuarantined(allocator, *mComm, buffer.ptr));
}

TEST_F(CreateNCCLWindowTensorTest, FailedTensorLeaseScopePreservesEscapedInputs)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();
    int const device = at::cuda::current_device();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
    std::vector<int64_t> shape = {16, 16};
    auto [input, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    ASSERT_TRUE(buffer.isValid());

    auto* storage = input.storage().unsafeGetStorageImpl();
    allocator.beginTensorLeaseScope({storage}, device);
    allocator.endTensorLeaseScope({storage}, device, stream, true);

    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 1);
    EXPECT_TRUE(allocator.releaseTensorBuffer(storage, stream));
}

TEST_F(CreateNCCLWindowTensorTest, MultipleTensors)
{
    using nccl_util::createNCCLWindowTensor;

    auto& allocator = nccl_util::NCCLWindowAllocator::getInstance();

    std::vector<int64_t> shape = {8, 8};
    auto [tensor1, buffer1] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    auto [tensor2, buffer2] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);
    auto [tensor3, buffer3] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);

    EXPECT_EQ(allocator.getBufferInUseCount(*mComm), 3);
    EXPECT_NE(buffer1.ptr, buffer2.ptr);
    EXPECT_NE(buffer2.ptr, buffer3.ptr);
    EXPECT_NE(buffer1.ptr, buffer3.ptr);

    // All tensors should be valid
    EXPECT_TRUE(tensor1.defined());
    EXPECT_TRUE(tensor2.defined());
    EXPECT_TRUE(tensor3.defined());

    releaseTensor(tensor1);
    releaseTensor(tensor2);
    releaseTensor(tensor3);
}

TEST_F(CreateNCCLWindowTensorTest, TensorStrides)
{
    using nccl_util::createNCCLWindowTensor;

    std::vector<int64_t> shape = {3, 4, 5};
    auto [tensor, buffer] = createNCCLWindowTensor(mComm, shape, torch::kFloat32);

    // Verify strides are correct (row-major order)
    EXPECT_EQ(tensor.stride(0), 4 * 5); // stride for first dimension
    EXPECT_EQ(tensor.stride(1), 5);     // stride for second dimension
    EXPECT_EQ(tensor.stride(2), 1);     // stride for third dimension
    releaseTensor(tensor);
}

#endif // ENABLE_MULTI_DEVICE && BUILD_PYT

#endif // ENABLE_MULTI_DEVICE
