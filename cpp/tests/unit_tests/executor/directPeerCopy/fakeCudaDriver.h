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

#pragma once

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/cudaDriverOps.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct::test
{

//! A CUDA driver without a GPU, for the unit tests of direct peer copy. It models allocations, shareable handles
//! (FABRIC handles encode the allocation; POSIX_FD handles are real memfd file descriptors, so the handle server
//! passes real descriptors), VA reservations and mappings, streams whose work completes when the test says so, and
//! events. It counts calls, injects failures, and records every copy that writes a VA range that is not mapped or
//! that is unmapped while a copy to it is still pending ("violations").
class FakeCudaDriver
{
public:
    //! The process-wide fake (the ops table holds plain function pointers).
    static FakeCudaDriver& get();
    //! The ops table backed by get().
    static CudaDriverOps const& ops();

    //! Forget every allocation, mapping, stream, event, counter and hook.
    void reset();

    //! A simulated allocation in this process at [va, va + size). VMM allocations can be retained and exported with
    //! `handleTypes`; others behave like cudaMalloc memory.
    void addAllocation(std::uint64_t va, std::uint64_t size, unsigned handleTypes, bool vmm = true);

    //! Zero the observation counters.
    void resetCounters();

    //! Complete every pending stream operation.
    void completeAll();

    // Settings, read when the call happens.
    int driverVersion{13000};
    bool vmmSupported{true};
    bool fabricSupported{true};
    bool posixFdSupported{true};
    bool nvlink{true};
    //! When true every stream operation completes as soon as it is enqueued.
    bool autoComplete{true};
    std::array<unsigned char, 16> uuid{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::string pciBusId{"0000:01:00.0"};

    //! `fault` is called at the start of each driver call with its name (for example "memImport" or
    //! "launchCopyKernel"). A result other than CUDA_SUCCESS fails the call. It runs on the thread that calls the
    //! driver, without the lock of the fake.
    void setFault(std::function<CUresult(std::string_view call)> fault);

    // Observations.
    std::atomic<int> imports{0};
    std::atomic<int> maps{0};
    std::atomic<int> unmaps{0};
    std::atomic<int> addressFrees{0};
    std::atomic<int> kernelLaunches{0};
    std::atomic<int> batchCalls{0};
    std::atomic<int> batchCopies{0};
    std::atomic<int> streamSyncs{0};
    std::atomic<int> violations{0};
    std::atomic<std::uint32_t> lastKernelCtas{0};
    std::atomic<std::uint32_t> lastKernelUnits{0};

    //! The ranges the copies wrote, in submission order (local addresses).
    [[nodiscard]] std::vector<std::pair<std::uint64_t, std::uint64_t>> writtenRanges() const;
    //! Bytes mapped now.
    [[nodiscard]] std::uint64_t mappedBytes() const;
    //! Stream operations not completed yet.
    [[nodiscard]] int pendingOperations() const;

    // Implementations behind the ops table.
    CUresult call(std::string_view name);
    CUresult memGetAddressRange(CUdeviceptr* base, std::size_t* size, CUdeviceptr address);
    CUresult memRetainAllocationHandle(CUmemGenericAllocationHandle* handle, void* address);
    CUresult memGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle);
    CUresult memCreate(CUmemGenericAllocationHandle* handle, std::size_t size);
    CUresult memRelease(CUmemGenericAllocationHandle handle);
    CUresult memExport(void* shareable, CUmemGenericAllocationHandle handle, CUmemAllocationHandleType type);
    CUresult memImport(CUmemGenericAllocationHandle* handle, void* shareable, CUmemAllocationHandleType type);
    CUresult memAddressReserve(CUdeviceptr* address, std::size_t size, std::size_t alignment);
    CUresult memAddressFree(CUdeviceptr address, std::size_t size);
    CUresult memMap(CUdeviceptr address, std::size_t size, CUmemGenericAllocationHandle handle);
    CUresult memUnmap(CUdeviceptr address, std::size_t size);
    CUresult memAlloc(CUdeviceptr* address, std::size_t size);
    CUresult memFree(CUdeviceptr address);
    CUresult memcpyHtoD(CUdeviceptr dst, void const* src, std::size_t size, CUstream stream);
    CUresult memcpyBatch(CUdeviceptr* dsts, std::size_t* sizes, std::size_t count, CUstream stream);
    CUresult launchKernel(CUdeviceptr plan, std::uint32_t units, std::uint32_t ctas, CUstream stream);
    CUresult streamCreate(CUstream* stream);
    CUresult streamSynchronize(CUstream stream);
    CUresult eventCreate(CUevent* event);
    CUresult eventRecord(CUevent event, CUstream stream);
    CUresult eventQuery(CUevent event);

private:
    struct Allocation
    {
        std::uint64_t va{0};
        std::uint64_t size{0};
        unsigned handleTypes{0};
        bool vmm{true};
    };

    struct Mapping
    {
        std::uint64_t size{0};
        std::uint64_t allocation{0};
    };

    struct PendingWrite
    {
        std::uint64_t stream{0};
        std::uint64_t sequence{0};
        std::uint64_t begin{0};
        std::uint64_t end{0};
    };

    struct Stream
    {
        std::uint64_t submitted{0};
        std::uint64_t completed{0};
    };

    struct Event
    {
        std::uint64_t stream{0};
        std::uint64_t sequence{0};
    };

    //! Enqueue one operation writing `ranges` on `stream` (caller holds mMutex).
    void enqueueLocked(CUstream stream, std::vector<std::pair<std::uint64_t, std::uint64_t>> const& ranges);
    [[nodiscard]] bool isMappedLocked(std::uint64_t begin, std::uint64_t end) const;

    std::mutex mFaultMutex;
    std::function<CUresult(std::string_view call)> mFault;
    mutable std::mutex mMutex;
    std::uint64_t mNextId{1};
    std::uint64_t mNextVa{0x7f0000000000ULL};
    std::map<std::uint64_t, Allocation> mAllocations;       // by id
    std::map<std::uint64_t, std::uint64_t> mAllocationByVa; // va -> id
    std::map<CUmemGenericAllocationHandle, std::uint64_t> mHandles;
    std::map<std::uint64_t, std::uint64_t> mFdInodes;       // memfd inode -> allocation id
    std::map<std::uint64_t, std::uint64_t> mReservations;   // va -> size
    std::map<std::uint64_t, Mapping> mMappings;             // va -> mapping
    std::map<std::uint64_t, std::vector<std::uint8_t>> mDeviceMemory;
    std::map<std::uint64_t, Stream> mStreams;
    std::map<std::uint64_t, Event> mEvents;
    std::vector<PendingWrite> mPending;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> mWritten;
};

} // namespace tensorrt_llm::executor::kv_cache::direct::test
