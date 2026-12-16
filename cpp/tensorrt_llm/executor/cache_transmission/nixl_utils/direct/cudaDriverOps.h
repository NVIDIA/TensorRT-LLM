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

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Every CUDA driver call direct peer copy makes, as a table of function pointers. Production uses real(); unit
//! tests supply a fake table to drive each failure branch without a GPU.
struct CudaDriverOps
{
    CUresult (*getErrorName)(CUresult error, char const** name){nullptr};
    CUresult (*init)(unsigned int flags){nullptr};
    CUresult (*driverGetVersion)(int* version){nullptr};
    CUresult (*deviceGet)(CUdevice* device, int ordinal){nullptr};
    CUresult (*deviceGetAttribute)(int* value, CUdevice_attribute attribute, CUdevice device){nullptr};
    CUresult (*deviceGetUuid)(CUuuid* uuid, CUdevice device){nullptr};
    CUresult (*deviceGetPciBusId)(char* busId, int length, CUdevice device){nullptr};
    CUresult (*devicePrimaryCtxRetain)(CUcontext* context, CUdevice device){nullptr};
    CUresult (*devicePrimaryCtxRelease)(CUdevice device){nullptr};
    CUresult (*ctxGetCurrent)(CUcontext* context){nullptr};
    CUresult (*ctxSetCurrent)(CUcontext context){nullptr};
    CUresult (*streamCreate)(CUstream* stream, unsigned int flags){nullptr};
    CUresult (*streamDestroy)(CUstream stream){nullptr};
    CUresult (*streamSynchronize)(CUstream stream){nullptr};
    CUresult (*eventCreate)(CUevent* event, unsigned int flags){nullptr};
    CUresult (*eventDestroy)(CUevent event){nullptr};
    CUresult (*eventRecord)(CUevent event, CUstream stream){nullptr};
    CUresult (*eventQuery)(CUevent event){nullptr};
    CUresult (*memGetAddressRange)(CUdeviceptr* base, std::size_t* size, CUdeviceptr address){nullptr};
    CUresult (*memRetainAllocationHandle)(CUmemGenericAllocationHandle* handle, void* address){nullptr};
    CUresult (*memGetAllocationPropertiesFromHandle)(CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle){
        nullptr};
    CUresult (*memGetAllocationGranularity)(
        std::size_t* granularity, CUmemAllocationProp const* prop, CUmemAllocationGranularity_flags option){nullptr};
    CUresult (*memCreate)(CUmemGenericAllocationHandle* handle, std::size_t size, CUmemAllocationProp const* prop,
        unsigned long long flags){nullptr};
    CUresult (*memRelease)(CUmemGenericAllocationHandle handle){nullptr};
    CUresult (*memExportToShareableHandle)(void* shareableHandle, CUmemGenericAllocationHandle handle,
        CUmemAllocationHandleType type, unsigned long long flags){nullptr};
    CUresult (*memImportFromShareableHandle)(
        CUmemGenericAllocationHandle* handle, void* shareableHandle, CUmemAllocationHandleType type){nullptr};
    CUresult (*memAddressReserve)(CUdeviceptr* address, std::size_t size, std::size_t alignment, CUdeviceptr hint,
        unsigned long long flags){nullptr};
    CUresult (*memAddressFree)(CUdeviceptr address, std::size_t size){nullptr};
    CUresult (*memMap)(CUdeviceptr address, std::size_t size, std::size_t offset, CUmemGenericAllocationHandle handle,
        unsigned long long flags){nullptr};
    CUresult (*memUnmap)(CUdeviceptr address, std::size_t size){nullptr};
    CUresult (*memSetAccess)(CUdeviceptr address, std::size_t size, CUmemAccessDesc const* desc, std::size_t count){
        nullptr};
    CUresult (*memAlloc)(CUdeviceptr* address, std::size_t size){nullptr};
    CUresult (*memFree)(CUdeviceptr address){nullptr};
    CUresult (*memAllocHost)(void** address, std::size_t size){nullptr};
    CUresult (*memFreeHost)(void* address){nullptr};
    CUresult (*memcpyHtoDAsync)(CUdeviceptr dst, void const* src, std::size_t size, CUstream stream){nullptr};
    //! cuMemcpyBatchAsync of `count` copies, with stream source access order and the compute-overlap hint.
    CUresult (*memcpyBatchAsync)(
        CUdeviceptr* dsts, CUdeviceptr* srcs, std::size_t* sizes, std::size_t count, CUstream stream){nullptr};
    //! The SM copy kernel as a driver function (see copyKernel.h).
    cudaError_t (*getCopyKernel)(CUfunction* function){nullptr};
    //! Launch the SM copy kernel `function` on `stream` over the `units` plan entries stored at `plan`.
    CUresult (*launchCopyKernel)(
        CUfunction function, CUdeviceptr plan, std::uint32_t units, std::uint32_t ctas, CUstream stream){nullptr};
    //! Not a driver call: whether NVML reports NVLink peer-to-peer support between the two GPUs of this host with
    //! these PCI bus ids. False when NVML cannot tell.
    bool (*nvlinkConnected)(char const* busIdA, char const* busIdB){nullptr};

    //! The table backed by the CUDA driver and NVML.
    [[nodiscard]] static CudaDriverOps const& real();
};

//! "CUDA_ERROR_xxx" for `result`, or "CUresult(<n>)" when the driver does not know it.
[[nodiscard]] std::string cuErrorName(CudaDriverOps const& ops, CUresult result);

//! The primary context of one device, retained for as long as any holder of this object lives.
class DeviceContext
{
public:
    //! Retain the primary context of `deviceOrdinal`. Returns nullptr and sets `error` on failure.
    [[nodiscard]] static std::shared_ptr<DeviceContext> retain(
        CudaDriverOps const& ops, int deviceOrdinal, CUresult& error);

    ~DeviceContext();
    DeviceContext(DeviceContext const&) = delete;
    DeviceContext& operator=(DeviceContext const&) = delete;

    [[nodiscard]] CudaDriverOps const& ops() const noexcept
    {
        return *mOps;
    }

    [[nodiscard]] int ordinal() const noexcept
    {
        return mOrdinal;
    }

    [[nodiscard]] CUdevice device() const noexcept
    {
        return mDevice;
    }

    [[nodiscard]] CUcontext context() const noexcept
    {
        return mContext;
    }

private:
    DeviceContext(CudaDriverOps const& ops, int ordinal, CUdevice device, CUcontext context);

    CudaDriverOps const* mOps;
    int mOrdinal;
    CUdevice mDevice;
    CUcontext mContext;
};

//! Makes a context current on this thread for the lifetime of the object and restores the previous one after.
class ScopedContext
{
public:
    explicit ScopedContext(DeviceContext const& device) noexcept;
    ~ScopedContext();
    ScopedContext(ScopedContext const&) = delete;
    ScopedContext& operator=(ScopedContext const&) = delete;

    //! False when the context could not be made current; driver calls must then not be made.
    [[nodiscard]] bool ok() const noexcept
    {
        return mOk;
    }

private:
    CudaDriverOps const* mOps;
    CUcontext mPrevious{nullptr};
    bool mSwitched{false};
    bool mOk{false};
};

} // namespace tensorrt_llm::executor::kv_cache::direct
