/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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
#pragma once

#include "tensorrt_llm/runtime/mcastGroupComm.h"

#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <exception>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::runtime
{
struct IpcNvlsHandle
{
    // Begin internal kernel visible fields
    // Changes to these fields must sync with ipcNvlsMemory.h in internal kernel repo
    size_t size = 0;
    // Device pointers used by kernels
    uintptr_t uc_ptr = 0;
    uintptr_t mc_ptr = 0;
    // End internal kernel visible fields
    std::vector<uintptr_t> ipc_uc_ptrs;
    // Device pointers
    CUdeviceptr uc_va;
    CUdeviceptr mc_va;
    std::vector<CUdeviceptr> ipc_uc_vas;
    // Device allocation handles
    CUmemGenericAllocationHandle uc_handle;
    CUmemGenericAllocationHandle mc_handle;
    std::vector<CUmemGenericAllocationHandle> ipc_uc_handles;
};

void MPI_group_barrier(std::set<int> ranks);

//! \brief Whether NVLS (NVLink SHARP) multicast memory can be allocated on this
//! node. Checks only the static capability (CUDA driver >= 12010 and
//! CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED). This is the precondition for
//! ipcNvlsAllocate(): the allocator itself selects a fabric or POSIX-FD handle
//! via getMemHandleType(), so single-node NVLS works over POSIX-FD even when the
//! fabric/IMEX plane is not provisioned. The result is cached.
bool ipcNvlsSupported();

//! \brief Whether the NVLink fabric/IMEX plane is provisioned so that NVLS
//! multicast memory can actually be *bound* (not merely statically supported).
//! Extends ipcNvlsSupported() with a live fabric probe (getMemHandleType() must
//! resolve to CU_MEM_HANDLE_TYPE_FABRIC). Use this to decide whether NCCL may
//! attempt NVLS: on an unprovisioned node the static multicast attribute is a
//! false positive and NCCL aborts during init, so callers should disable
//! NCCL_NVLS when this returns false. The (heavy) result is cached.
bool ipcNvlsFabricUsable();

//! \brief Set TRTLLM's NCCL environment defaults, keeping any value that is already set.
//!
//! NCCL reads these variables when the first communicator of the process is created and keeps
//! the values, so every code path that may create that communicator needs to call this first.
//! It sets NCCL_RUNTIME_CONNECT=0, NCCL_GRAPH_REGISTER=0 and when ipcNvlsFabricUsable()
//! returns false, NCCL_NVLS_ENABLE=0. It does nothing if there is no multi-device support.
//! It caches ipcNvlsFabricUsable() result, so OK to call it a second time with no perf impact.
void setNcclEnvDefaults();

//! \brief Allocate NVLS multicast memory shared by \p ranks, exchanging the memory handles over
//! the MPI session communicator. The process must therefore be part of an MPI job.
//!
//! Kept as a distinct overload rather than a defaulted argument on the one below: a default
//! argument lives at the call site, not in the symbol, so folding the two would drop this mangled
//! name and break prebuilt archives that link against it.
IpcNvlsHandle* ipcNvlsAllocate(size_t size, std::set<int> ranks);

//! \brief Allocate NVLS multicast memory shared by \p ranks.
//! \param groupComm Host collective covering exactly \p ranks, used to exchange the memory
//! handles. Non-MPI orchestrators (Ray) pass a ProcessGroup-backed collective here. Passing null
//! is equivalent to the overload above.
IpcNvlsHandle* ipcNvlsAllocate(size_t size, std::set<int> ranks, std::shared_ptr<McastGroupComm> groupComm);

void ipcNvlsFree(IpcNvlsHandle* handle);

enum class IpcNvlsRendezvousKind
{
    kMPI,
    kTorchDist,
};

//! An unsupported NVLS transport agreed by every rank before exchanging allocation handles.
class IpcNvlsUnsupportedError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

//! An NVLS allocation failure agreed by every rank before exchanging allocation handles.
class IpcNvlsAllocationError : public std::runtime_error
{
public:
    IpcNvlsAllocationError(CUresult result, size_t rank)
        : std::runtime_error("NVLS allocation failed on group rank " + std::to_string(rank) + " with CUDA result "
            + std::to_string(static_cast<int>(result)))
        , mResult(result)
    {
    }

    [[nodiscard]] CUresult result() const
    {
        return mResult;
    }

private:
    CUresult mResult;
};

//! Type-erased rendezvous used by NVLS allocations. Implementations own their
//! communication group, so the group remains alive for the allocation lifetime.
class IpcNvlsRendezvous
{
public:
    virtual ~IpcNvlsRendezvous() = default;

    virtual IpcNvlsHandle* allocate(size_t bytes) const = 0;
    virtual void barrier() const = 0;
    //! Gather equal-length host metadata in group-rank order, outside CUDA graph capture.
    virtual std::vector<int64_t> allGather(std::vector<int64_t> const& values) const = 0;
    [[nodiscard]] virtual int rank() const = 0;
    [[nodiscard]] virtual int size() const = 0;
    [[nodiscard]] virtual uintptr_t identity() const = 0;
    [[nodiscard]] virtual IpcNvlsRendezvousKind kind() const = 0;
    [[nodiscard]] virtual std::string describe() const = 0;

    //! Exchange local allocation outcomes before any rank enters the handle exchange.
    //! Prefer unexpected errors over OOM so optional-workspace fallback cannot hide them.
    //! Return optional metadata in rank order, with each rank's result as its first field.
    std::vector<int64_t> checkAllocationResult(CUresult result, std::vector<int64_t> metadata = {}) const
    {
        metadata.insert(metadata.begin(), static_cast<int64_t>(result));
        auto const results = allGather(metadata);
        size_t failedRank = results.size();
        for (size_t peer = 0; peer < results.size() / metadata.size(); ++peer)
        {
            auto const peerResult = results[peer * metadata.size()];
            if (peerResult != CUDA_SUCCESS)
            {
                if (failedRank == results.size())
                {
                    failedRank = peer;
                }
                if (peerResult != CUDA_ERROR_OUT_OF_MEMORY)
                {
                    failedRank = peer;
                    break;
                }
            }
        }
        if (failedRank != results.size())
        {
            throw IpcNvlsAllocationError(static_cast<CUresult>(results[failedRank * metadata.size()]), failedRank);
        }
        return results;
    }

    //! Run a local setup phase on every rank and exchange its outcome before continuing.
    //! The callback must not contain collectives. This cannot recover from process death
    //! or a failure inside the rendezvous itself.
    template <typename Setup>
    void runLocalSetup(char const* phase, Setup&& setup) const
    {
        std::exception_ptr localError;
        try
        {
            std::forward<Setup>(setup)();
        }
        catch (std::exception const&)
        {
            localError = std::current_exception();
        }

        auto const failures = allGather({localError ? 1 : 0});
        if (localError)
        {
            std::rethrow_exception(localError);
        }
        for (size_t peer = 0; peer < failures.size(); ++peer)
        {
            if (failures[peer])
            {
                throw std::runtime_error(
                    std::string("NVLS ") + phase + " failed on group rank " + std::to_string(peer));
            }
        }
    }
};

using IpcNvlsRendezvousPtr = std::shared_ptr<IpcNvlsRendezvous const>;

IpcNvlsRendezvousPtr makeMpiIpcNvlsRendezvous(std::set<int> ranks);

template <typename T>
class DeviceAllocationNvls
{
public:
    DeviceAllocationNvls() = default;

    ~DeviceAllocationNvls()
    {
        this->free();
    }

    void reset(size_t size, IpcNvlsRendezvousPtr rendezvous)
    {
        this->free();
        mRendezvous = std::move(rendezvous);
        if (!mRendezvous)
        {
            throw std::invalid_argument("NVLS rendezvous must not be null");
        }
        mHandle = mRendezvous->allocate(size * sizeof(T));
        mCapacity = size;
    }

    // Preserve the existing MPI API.
    void reset(size_t size, std::set<int> const& ranks)
    {
        reset(size, makeMpiIpcNvlsRendezvous(ranks));
    }

    // Return device pointer to multicast memory
    [[nodiscard]] T* getMulticastPointer() const
    {
        return reinterpret_cast<T*>(mHandle->mc_ptr);
    }

    // Return device pointer for current rank
    [[nodiscard]] T* getUnicastPointer() const
    {
        return reinterpret_cast<T*>(mHandle->uc_ptr);
    }

    // Return host list of device pointers to memory on each rank
    [[nodiscard]] T** getIpcUnicastPointers()
    {
        return reinterpret_cast<T**>(mHandle->ipc_uc_ptrs.data());
    }

    [[nodiscard]] size_t getCapacity() const
    {
        return mCapacity;
    }

    void free()
    {
        if (mHandle != nullptr)
        {
            ipcNvlsFree(mHandle);
            mHandle = nullptr;
        }
        mCapacity = 0;
        mRendezvous.reset();
    }

private:
    size_t mCapacity{0};
    IpcNvlsHandle* mHandle{nullptr};
    IpcNvlsRendezvousPtr mRendezvous;
};
} // namespace tensorrt_llm::runtime
