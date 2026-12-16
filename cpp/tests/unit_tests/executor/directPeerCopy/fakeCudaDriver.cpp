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

#include "fakeCudaDriver.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace tensorrt_llm::executor::kv_cache::direct::test
{
namespace
{

constexpr char kFabricMagic[8] = {'F', 'A', 'K', 'E', 'F', 'A', 'B', '\0'};
constexpr std::uint64_t kGranularity = 2ULL << 20;

thread_local CUcontext tCurrentContext = nullptr;

template <typename T>
std::uint64_t idOf(T handle)
{
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
}

template <typename T>
T handleOf(std::uint64_t id)
{
    return reinterpret_cast<T>(static_cast<std::uintptr_t>(id));
}

FakeCudaDriver& fake()
{
    return FakeCudaDriver::get();
}

namespace thunk
{

CUresult getErrorName(CUresult error, char const** name)
{
    switch (error)
    {
    case CUDA_SUCCESS: *name = "CUDA_SUCCESS"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_READY: *name = "CUDA_ERROR_NOT_READY"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_PERMITTED: *name = "CUDA_ERROR_NOT_PERMITTED"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_VALUE: *name = "CUDA_ERROR_INVALID_VALUE"; return CUDA_SUCCESS;
    case CUDA_ERROR_LAUNCH_FAILED: *name = "CUDA_ERROR_LAUNCH_FAILED"; return CUDA_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY: *name = "CUDA_ERROR_OUT_OF_MEMORY"; return CUDA_SUCCESS;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *name = "CUDA_ERROR_ILLEGAL_ADDRESS"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_SUPPORTED: *name = "CUDA_ERROR_NOT_SUPPORTED"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_CONTEXT: *name = "CUDA_ERROR_INVALID_CONTEXT"; return CUDA_SUCCESS;
    case CUDA_ERROR_UNKNOWN: *name = "CUDA_ERROR_UNKNOWN"; return CUDA_SUCCESS;
    default: return CUDA_ERROR_INVALID_VALUE;
    }
}

CUresult init(unsigned)
{
    return fake().call("init");
}

CUresult driverGetVersion(int* version)
{
    *version = fake().driverVersion;
    return CUDA_SUCCESS;
}

CUresult deviceGet(CUdevice* device, int ordinal)
{
    *device = ordinal;
    return fake().call("deviceGet");
}

CUresult deviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice)
{
    switch (attribute)
    {
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: *value = fake().vmmSupported ? 1 : 0; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED: *value = fake().fabricSupported ? 1 : 0; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED:
        *value = fake().posixFdSupported ? 1 : 0;
        break;
    default: *value = 0; break;
    }
    return CUDA_SUCCESS;
}

CUresult deviceGetUuid(CUuuid* uuid, CUdevice)
{
    std::memcpy(uuid->bytes, fake().uuid.data(), sizeof(uuid->bytes));
    return CUDA_SUCCESS;
}

CUresult deviceGetPciBusId(char* busId, int length, CUdevice)
{
    std::snprintf(busId, static_cast<std::size_t>(length), "%s", fake().pciBusId.c_str());
    return CUDA_SUCCESS;
}

CUresult primaryCtxRetain(CUcontext* context, CUdevice)
{
    *context = handleOf<CUcontext>(0x1000);
    return fake().call("devicePrimaryCtxRetain");
}

CUresult primaryCtxRelease(CUdevice)
{
    return CUDA_SUCCESS;
}

CUresult ctxGetCurrent(CUcontext* context)
{
    *context = tCurrentContext;
    return CUDA_SUCCESS;
}

CUresult ctxSetCurrent(CUcontext context)
{
    tCurrentContext = context;
    return CUDA_SUCCESS;
}

CUresult streamCreate(CUstream* stream, unsigned)
{
    return fake().streamCreate(stream);
}

CUresult streamDestroy(CUstream)
{
    return CUDA_SUCCESS;
}

CUresult streamSynchronize(CUstream stream)
{
    return fake().streamSynchronize(stream);
}

CUresult eventCreate(CUevent* event, unsigned)
{
    return fake().eventCreate(event);
}

CUresult eventDestroy(CUevent)
{
    return CUDA_SUCCESS;
}

CUresult eventRecord(CUevent event, CUstream stream)
{
    return fake().eventRecord(event, stream);
}

CUresult eventQuery(CUevent event)
{
    return fake().eventQuery(event);
}

CUresult memGetAddressRange(CUdeviceptr* base, std::size_t* size, CUdeviceptr address)
{
    return fake().memGetAddressRange(base, size, address);
}

CUresult memRetainAllocationHandle(CUmemGenericAllocationHandle* handle, void* address)
{
    return fake().memRetainAllocationHandle(handle, address);
}

CUresult memGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle)
{
    return fake().memGetAllocationPropertiesFromHandle(prop, handle);
}

CUresult memGetAllocationGranularity(
    std::size_t* granularity, CUmemAllocationProp const*, CUmemAllocationGranularity_flags)
{
    *granularity = kGranularity;
    return CUDA_SUCCESS;
}

CUresult memCreate(
    CUmemGenericAllocationHandle* handle, std::size_t size, CUmemAllocationProp const*, unsigned long long)
{
    return fake().memCreate(handle, size);
}

CUresult memRelease(CUmemGenericAllocationHandle handle)
{
    return fake().memRelease(handle);
}

CUresult memExportToShareableHandle(
    void* shareable, CUmemGenericAllocationHandle handle, CUmemAllocationHandleType type, unsigned long long)
{
    return fake().memExport(shareable, handle, type);
}

CUresult memImportFromShareableHandle(
    CUmemGenericAllocationHandle* handle, void* shareable, CUmemAllocationHandleType type)
{
    return fake().memImport(handle, shareable, type);
}

CUresult memAddressReserve(
    CUdeviceptr* address, std::size_t size, std::size_t alignment, CUdeviceptr, unsigned long long)
{
    return fake().memAddressReserve(address, size, alignment);
}

CUresult memAddressFree(CUdeviceptr address, std::size_t size)
{
    return fake().memAddressFree(address, size);
}

CUresult memMap(
    CUdeviceptr address, std::size_t size, std::size_t, CUmemGenericAllocationHandle handle, unsigned long long)
{
    return fake().memMap(address, size, handle);
}

CUresult memUnmap(CUdeviceptr address, std::size_t size)
{
    return fake().memUnmap(address, size);
}

CUresult memSetAccess(CUdeviceptr, std::size_t, CUmemAccessDesc const*, std::size_t)
{
    return fake().call("memSetAccess");
}

CUresult memAlloc(CUdeviceptr* address, std::size_t size)
{
    return fake().memAlloc(address, size);
}

CUresult memFree(CUdeviceptr address)
{
    return fake().memFree(address);
}

CUresult memAllocHost(void** address, std::size_t size)
{
    if (CUresult const result = fake().call("memAllocHost"); result != CUDA_SUCCESS)
    {
        return result;
    }
    *address = std::malloc(size);
    return *address != nullptr ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}

CUresult memFreeHost(void* address)
{
    std::free(address);
    return CUDA_SUCCESS;
}

CUresult memcpyHtoDAsync(CUdeviceptr dst, void const* src, std::size_t size, CUstream stream)
{
    return fake().memcpyHtoD(dst, src, size, stream);
}

CUresult memcpyBatchAsync(CUdeviceptr* dsts, CUdeviceptr*, std::size_t* sizes, std::size_t count, CUstream stream)
{
    return fake().memcpyBatch(dsts, sizes, count, stream);
}

cudaError_t getCopyKernel(CUfunction* function)
{
    // A placeholder: the fake launch never calls it.
    *function = reinterpret_cast<CUfunction>(&fake());
    return fake().call("getCopyKernel") == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidDeviceFunction;
}

CUresult launchCopyKernel(CUfunction, CUdeviceptr plan, std::uint32_t units, std::uint32_t ctas, CUstream stream)
{
    return fake().launchKernel(plan, units, ctas, stream);
}

bool nvlinkConnected(char const*, char const*)
{
    return fake().nvlink;
}

} // namespace thunk

} // namespace

FakeCudaDriver& FakeCudaDriver::get()
{
    static FakeCudaDriver sFake;
    return sFake;
}

CudaDriverOps const& FakeCudaDriver::ops()
{
    static CudaDriverOps const kOps{
        /*getErrorName=*/&thunk::getErrorName,
        /*init=*/&thunk::init,
        /*driverGetVersion=*/&thunk::driverGetVersion,
        /*deviceGet=*/&thunk::deviceGet,
        /*deviceGetAttribute=*/&thunk::deviceGetAttribute,
        /*deviceGetUuid=*/&thunk::deviceGetUuid,
        /*deviceGetPciBusId=*/&thunk::deviceGetPciBusId,
        /*devicePrimaryCtxRetain=*/&thunk::primaryCtxRetain,
        /*devicePrimaryCtxRelease=*/&thunk::primaryCtxRelease,
        /*ctxGetCurrent=*/&thunk::ctxGetCurrent,
        /*ctxSetCurrent=*/&thunk::ctxSetCurrent,
        /*streamCreate=*/&thunk::streamCreate,
        /*streamDestroy=*/&thunk::streamDestroy,
        /*streamSynchronize=*/&thunk::streamSynchronize,
        /*eventCreate=*/&thunk::eventCreate,
        /*eventDestroy=*/&thunk::eventDestroy,
        /*eventRecord=*/&thunk::eventRecord,
        /*eventQuery=*/&thunk::eventQuery,
        /*memGetAddressRange=*/&thunk::memGetAddressRange,
        /*memRetainAllocationHandle=*/&thunk::memRetainAllocationHandle,
        /*memGetAllocationPropertiesFromHandle=*/&thunk::memGetAllocationPropertiesFromHandle,
        /*memGetAllocationGranularity=*/&thunk::memGetAllocationGranularity,
        /*memCreate=*/&thunk::memCreate,
        /*memRelease=*/&thunk::memRelease,
        /*memExportToShareableHandle=*/&thunk::memExportToShareableHandle,
        /*memImportFromShareableHandle=*/&thunk::memImportFromShareableHandle,
        /*memAddressReserve=*/&thunk::memAddressReserve,
        /*memAddressFree=*/&thunk::memAddressFree,
        /*memMap=*/&thunk::memMap,
        /*memUnmap=*/&thunk::memUnmap,
        /*memSetAccess=*/&thunk::memSetAccess,
        /*memAlloc=*/&thunk::memAlloc,
        /*memFree=*/&thunk::memFree,
        /*memAllocHost=*/&thunk::memAllocHost,
        /*memFreeHost=*/&thunk::memFreeHost,
        /*memcpyHtoDAsync=*/&thunk::memcpyHtoDAsync,
        /*memcpyBatchAsync=*/&thunk::memcpyBatchAsync,
        /*getCopyKernel=*/&thunk::getCopyKernel,
        /*launchCopyKernel=*/&thunk::launchCopyKernel,
        /*nvlinkConnected=*/&thunk::nvlinkConnected,
    };
    return kOps;
}

void FakeCudaDriver::reset()
{
    setFault(nullptr);
    std::lock_guard<std::mutex> lock(mMutex);
    mNextId = 1;
    mAllocations.clear();
    mAllocationByVa.clear();
    mHandles.clear();
    mFdInodes.clear();
    mReservations.clear();
    mMappings.clear();
    mDeviceMemory.clear();
    mStreams.clear();
    mEvents.clear();
    mPending.clear();
    mWritten.clear();
    driverVersion = 13000;
    vmmSupported = true;
    fabricSupported = true;
    posixFdSupported = true;
    nvlink = true;
    autoComplete = true;
    uuid = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    pciBusId = "0000:01:00.0";
    resetCounters();
}

void FakeCudaDriver::resetCounters()
{
    imports = 0;
    maps = 0;
    unmaps = 0;
    addressFrees = 0;
    kernelLaunches = 0;
    batchCalls = 0;
    batchCopies = 0;
    streamSyncs = 0;
    violations = 0;
    lastKernelCtas = 0;
    lastKernelUnits = 0;
}

void FakeCudaDriver::addAllocation(std::uint64_t va, std::uint64_t size, unsigned handleTypes, bool vmm)
{
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t const id = mNextId++;
    mAllocations[id] = Allocation{va, size, handleTypes, vmm};
    mAllocationByVa[va] = id;
}

void FakeCudaDriver::setFault(std::function<CUresult(std::string_view call)> fault)
{
    std::lock_guard<std::mutex> lock(mFaultMutex);
    mFault = std::move(fault);
}

CUresult FakeCudaDriver::call(std::string_view name)
{
    std::function<CUresult(std::string_view)> hook;
    {
        std::lock_guard<std::mutex> lock(mFaultMutex);
        hook = mFault;
    }
    return hook ? hook(name) : CUDA_SUCCESS;
}

void FakeCudaDriver::completeAll()
{
    std::lock_guard<std::mutex> lock(mMutex);
    for (auto& [id, stream] : mStreams)
    {
        stream.completed = stream.submitted;
    }
    mPending.clear();
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> FakeCudaDriver::writtenRanges() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mWritten;
}

std::uint64_t FakeCudaDriver::mappedBytes() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t bytes = 0;
    for (auto const& [va, mapping] : mMappings)
    {
        bytes += mapping.size;
    }
    return bytes;
}

int FakeCudaDriver::pendingOperations() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    int pending = 0;
    for (auto const& [id, stream] : mStreams)
    {
        pending += static_cast<int>(stream.submitted - stream.completed);
    }
    return pending;
}

CUresult FakeCudaDriver::memGetAddressRange(CUdeviceptr* base, std::size_t* size, CUdeviceptr address)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mAllocationByVa.upper_bound(address);
    if (it == mAllocationByVa.begin())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    --it;
    auto const& allocation = mAllocations.at(it->second);
    if (address >= allocation.va + allocation.size)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *base = allocation.va;
    *size = allocation.size;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memRetainAllocationHandle(CUmemGenericAllocationHandle* handle, void* address)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mAllocationByVa.find(reinterpret_cast<std::uintptr_t>(address));
    if (it == mAllocationByVa.end() || !mAllocations.at(it->second).vmm)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *handle = mNextId++;
    mHandles[*handle] = it->second;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memGetAllocationPropertiesFromHandle(
    CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mHandles.find(handle);
    if (it == mHandles.end())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *prop = CUmemAllocationProp{};
    prop->type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop->location.id = 0;
    prop->requestedHandleTypes = static_cast<CUmemAllocationHandleType>(mAllocations.at(it->second).handleTypes);
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memCreate(CUmemGenericAllocationHandle* handle, std::size_t size)
{
    if (CUresult const result = call("memCreate"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t const id = mNextId++;
    mAllocations[id] = Allocation{0, size, CU_MEM_HANDLE_TYPE_FABRIC, true};
    *handle = mNextId++;
    mHandles[*handle] = id;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memRelease(CUmemGenericAllocationHandle handle)
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mHandles.erase(handle) > 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult FakeCudaDriver::memExport(void* shareable, CUmemGenericAllocationHandle handle, CUmemAllocationHandleType type)
{
    if (CUresult const result = call(type == CU_MEM_HANDLE_TYPE_FABRIC ? "memExportFabric" : "memExportPosixFd");
        result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mHandles.find(handle);
    if (it == mHandles.end())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::uint64_t const id = it->second;
    if ((mAllocations.at(id).handleTypes & static_cast<unsigned>(type)) == 0)
    {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (type == CU_MEM_HANDLE_TYPE_FABRIC)
    {
        auto* bytes = static_cast<unsigned char*>(shareable);
        std::memset(bytes, 0, sizeof(CUmemFabricHandle));
        std::memcpy(bytes, kFabricMagic, sizeof(kFabricMagic));
        std::memcpy(bytes + sizeof(kFabricMagic), &id, sizeof(id));
        return CUDA_SUCCESS;
    }
    int const fd = ::memfd_create("fake-chunk", MFD_CLOEXEC);

    struct stat info
    {
    };

    if (fd < 0 || ::fstat(fd, &info) != 0)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    mFdInodes[info.st_ino] = id;
    *static_cast<int*>(shareable) = fd;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memImport(
    CUmemGenericAllocationHandle* handle, void* shareable, CUmemAllocationHandleType type)
{
    ++imports;
    if (CUresult const result = call("memImport"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t id = 0;
    if (type == CU_MEM_HANDLE_TYPE_FABRIC)
    {
        auto const* bytes = static_cast<unsigned char const*>(shareable);
        if (std::memcmp(bytes, kFabricMagic, sizeof(kFabricMagic)) != 0)
        {
            return CUDA_ERROR_INVALID_VALUE;
        }
        std::memcpy(&id, bytes + sizeof(kFabricMagic), sizeof(id));
    }
    else
    {
        struct stat info
        {
        };

        int const fd = static_cast<int>(reinterpret_cast<std::uintptr_t>(shareable));
        auto it = ::fstat(fd, &info) == 0 ? mFdInodes.find(info.st_ino) : mFdInodes.end();
        if (it == mFdInodes.end())
        {
            return CUDA_ERROR_INVALID_VALUE;
        }
        id = it->second;
    }
    if (mAllocations.count(id) == 0)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *handle = mNextId++;
    mHandles[*handle] = id;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memAddressReserve(CUdeviceptr* address, std::size_t size, std::size_t alignment)
{
    if (CUresult const result = call("memAddressReserve"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t const align = alignment == 0 ? kGranularity : alignment;
    mNextVa = (mNextVa + align - 1) / align * align;
    *address = mNextVa;
    mReservations[mNextVa] = size;
    mNextVa += size + align;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memAddressFree(CUdeviceptr address, std::size_t)
{
    ++addressFrees;
    std::lock_guard<std::mutex> lock(mMutex);
    return mReservations.erase(address) > 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult FakeCudaDriver::memMap(CUdeviceptr address, std::size_t size, CUmemGenericAllocationHandle handle)
{
    if (CUresult const result = call("memMap"); result != CUDA_SUCCESS)
    {
        return result;
    }
    ++maps;
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mHandles.find(handle);
    if (it == mHandles.end())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    mMappings[address] = Mapping{size, it->second};
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memUnmap(CUdeviceptr address, std::size_t size)
{
    ++unmaps;
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t const end = address + size;
    for (auto const& write : mPending)
    {
        if (write.begin < end && address < write.end && mStreams[write.stream].completed < write.sequence)
        {
            ++violations;
        }
    }
    for (auto it = mMappings.lower_bound(address); it != mMappings.end() && it->first < end;)
    {
        it = mMappings.erase(it);
    }
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memAlloc(CUdeviceptr* address, std::size_t size)
{
    if (CUresult const result = call("memAlloc"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    mNextVa = (mNextVa + kGranularity - 1) / kGranularity * kGranularity;
    *address = mNextVa;
    mDeviceMemory[mNextVa].assign(size, 0);
    mNextVa += size + kGranularity;
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memFree(CUdeviceptr address)
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mDeviceMemory.erase(address) > 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

bool FakeCudaDriver::isMappedLocked(std::uint64_t begin, std::uint64_t end) const
{
    while (begin < end)
    {
        auto it = mMappings.upper_bound(begin);
        if (it == mMappings.begin())
        {
            return false;
        }
        --it;
        if (begin >= it->first + it->second.size)
        {
            return false;
        }
        begin = it->first + it->second.size;
    }
    return true;
}

void FakeCudaDriver::enqueueLocked(CUstream stream, std::vector<std::pair<std::uint64_t, std::uint64_t>> const& ranges)
{
    auto const streamId = idOf(stream);
    auto& state = mStreams[streamId];
    ++state.submitted;
    for (auto const& [begin, end] : ranges)
    {
        if (!isMappedLocked(begin, end))
        {
            ++violations;
        }
        mWritten.emplace_back(begin, end);
        if (!autoComplete)
        {
            mPending.push_back(PendingWrite{streamId, state.submitted, begin, end});
        }
    }
    if (autoComplete)
    {
        state.completed = state.submitted;
    }
}

CUresult FakeCudaDriver::memcpyHtoD(CUdeviceptr dst, void const* src, std::size_t size, CUstream stream)
{
    if (CUresult const result = call("memcpyHtoDAsync"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mDeviceMemory.upper_bound(dst);
    if (it == mDeviceMemory.begin())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    --it;
    if (dst - it->first + size > it->second.size())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memcpy(it->second.data() + (dst - it->first), src, size);
    enqueueLocked(stream, {});
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::memcpyBatch(CUdeviceptr* dsts, std::size_t* sizes, std::size_t count, CUstream stream)
{
    ++batchCalls;
    if (CUresult const result = call("memcpyBatchAsync"); result != CUDA_SUCCESS)
    {
        return result;
    }
    batchCopies += static_cast<int>(count);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (std::size_t i = 0; i < count; ++i)
    {
        ranges.emplace_back(dsts[i], dsts[i] + sizes[i]);
    }
    std::lock_guard<std::mutex> lock(mMutex);
    enqueueLocked(stream, ranges);
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::launchKernel(CUdeviceptr plan, std::uint32_t units, std::uint32_t ctas, CUstream stream)
{
    ++kernelLaunches;
    if (CUresult const result = call("launchCopyKernel"); result != CUDA_SUCCESS)
    {
        return result;
    }
    lastKernelCtas = ctas;
    lastKernelUnits = units;
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mDeviceMemory.upper_bound(plan);
    if (it == mDeviceMemory.begin())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    --it;
    auto const* base = it->second.data() + (plan - it->first);
    auto const layout = copyPlanLayout(units);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (std::uint32_t i = 0; i < units; ++i)
    {
        std::uint64_t dst = 0;
        std::uint32_t size = 0;
        std::memcpy(&dst, base + layout.dsts + i * sizeof(std::uint64_t), sizeof(dst));
        std::memcpy(&size, base + layout.sizes + i * sizeof(std::uint32_t), sizeof(size));
        ranges.emplace_back(dst, dst + size);
    }
    enqueueLocked(stream, ranges);
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::streamCreate(CUstream* stream)
{
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t const id = mNextId++;
    mStreams[id] = Stream{};
    *stream = handleOf<CUstream>(id);
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::streamSynchronize(CUstream stream)
{
    ++streamSyncs;
    if (CUresult const result = call("streamSynchronize"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    auto const id = idOf(stream);
    auto& state = mStreams[id];
    state.completed = state.submitted;
    std::erase_if(mPending, [id](PendingWrite const& write) { return write.stream == id; });
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::eventCreate(CUevent* event)
{
    if (CUresult const result = call("eventCreate"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    std::uint64_t const id = mNextId++;
    mEvents[id] = Event{};
    *event = handleOf<CUevent>(id);
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::eventRecord(CUevent event, CUstream stream)
{
    if (CUresult const result = call("eventRecord"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    auto const streamId = idOf(stream);
    mEvents[idOf(event)] = Event{streamId, mStreams[streamId].submitted};
    return CUDA_SUCCESS;
}

CUresult FakeCudaDriver::eventQuery(CUevent event)
{
    if (CUresult const result = call("eventQuery"); result != CUDA_SUCCESS)
    {
        return result;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    auto const& recorded = mEvents[idOf(event)];
    return mStreams[recorded.stream].completed >= recorded.sequence ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

} // namespace tensorrt_llm::executor::kv_cache::direct::test
