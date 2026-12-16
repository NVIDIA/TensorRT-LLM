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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/cudaDriverOps.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/nvmlWrapper.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

#include <nvml.h>

#include <exception>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

CUresult realMemcpyBatchAsync(
    CUdeviceptr* dsts, CUdeviceptr* srcs, std::size_t* sizes, std::size_t count, CUstream stream)
{
    CUmemcpyAttributes attributes{};
    attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    attributes.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    std::size_t attributeIndex = 0;
#if CUDA_VERSION >= 13000
    return cuMemcpyBatchAsync(dsts, srcs, sizes, count, &attributes, &attributeIndex, 1, stream);
#else
    std::size_t failIndex = 0;
    return cuMemcpyBatchAsync(dsts, srcs, sizes, count, &attributes, &attributeIndex, 1, &failIndex, stream);
#endif
}

//! NVML answers with the P2P status of the pair, so a GPU it cannot see never counts as connected.
bool realNvlinkConnected(char const* busIdA, char const* busIdB)
{
    try
    {
        auto nvml = tensorrt_llm::common::NVMLWrapper::getInstance();
        if (nvml->nvmlInit() != NVML_SUCCESS)
        {
            return false;
        }
        nvmlDevice_t deviceA{};
        nvmlDevice_t deviceB{};
        nvmlGpuP2PStatus_t status = NVML_P2P_STATUS_UNKNOWN;
        bool const connected = nvml->nvmlDeviceGetHandleByPciBusId(busIdA, &deviceA) == NVML_SUCCESS
            && nvml->nvmlDeviceGetHandleByPciBusId(busIdB, &deviceB) == NVML_SUCCESS
            && nvml->nvmlDeviceGetP2PStatus(deviceA, deviceB, NVML_P2P_CAPS_INDEX_NVLINK, &status) == NVML_SUCCESS
            && status == NVML_P2P_STATUS_OK;
        (void) nvml->nvmlShutdown();
        return connected;
    }
    catch (std::exception const&)
    {
        return false;
    }
}

} // namespace

CudaDriverOps const& CudaDriverOps::real()
{
    static CudaDriverOps const kReal{
        /*getErrorName=*/&cuGetErrorName,
        /*init=*/&cuInit,
        /*driverGetVersion=*/&cuDriverGetVersion,
        /*deviceGet=*/&cuDeviceGet,
        /*deviceGetAttribute=*/&cuDeviceGetAttribute,
        /*deviceGetUuid=*/&cuDeviceGetUuid,
        /*deviceGetPciBusId=*/&cuDeviceGetPCIBusId,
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
        /*memGetAddressRange=*/&cuMemGetAddressRange,
        /*memRetainAllocationHandle=*/&cuMemRetainAllocationHandle,
        /*memGetAllocationPropertiesFromHandle=*/&cuMemGetAllocationPropertiesFromHandle,
        /*memGetAllocationGranularity=*/&cuMemGetAllocationGranularity,
        /*memCreate=*/&cuMemCreate,
        /*memRelease=*/&cuMemRelease,
        /*memExportToShareableHandle=*/&cuMemExportToShareableHandle,
        /*memImportFromShareableHandle=*/&cuMemImportFromShareableHandle,
        /*memAddressReserve=*/&cuMemAddressReserve,
        /*memAddressFree=*/&cuMemAddressFree,
        /*memMap=*/&cuMemMap,
        /*memUnmap=*/&cuMemUnmap,
        /*memSetAccess=*/&cuMemSetAccess,
        /*memAlloc=*/&cuMemAlloc,
        /*memFree=*/&cuMemFree,
        /*memAllocHost=*/&cuMemAllocHost,
        /*memFreeHost=*/&cuMemFreeHost,
        /*memcpyHtoDAsync=*/&cuMemcpyHtoDAsync,
        /*memcpyBatchAsync=*/&realMemcpyBatchAsync,
        // Qualified: inside CudaDriverOps the plain names are its members.
        /*getCopyKernel=*/&direct::getCopyKernel,
        /*launchCopyKernel=*/&direct::launchCopyKernel,
        /*nvlinkConnected=*/&realNvlinkConnected,
    };
    return kReal;
}

std::string cuErrorName(CudaDriverOps const& ops, CUresult result)
{
    char const* name = nullptr;
    if (ops.getErrorName != nullptr && ops.getErrorName(result, &name) == CUDA_SUCCESS && name != nullptr)
    {
        return name;
    }
    return "CUresult(" + std::to_string(static_cast<int>(result)) + ")";
}

std::shared_ptr<DeviceContext> DeviceContext::retain(CudaDriverOps const& ops, int deviceOrdinal, CUresult& error)
{
    CUdevice device = 0;
    CUcontext context = nullptr;
    error = ops.deviceGet(&device, deviceOrdinal);
    if (error == CUDA_SUCCESS)
    {
        error = ops.devicePrimaryCtxRetain(&context, device);
    }
    if (error != CUDA_SUCCESS)
    {
        return nullptr;
    }
    return std::shared_ptr<DeviceContext>(new DeviceContext(ops, deviceOrdinal, device, context));
}

DeviceContext::DeviceContext(CudaDriverOps const& ops, int ordinal, CUdevice device, CUcontext context)
    : mOps{&ops}
    , mOrdinal{ordinal}
    , mDevice{device}
    , mContext{context}
{
}

DeviceContext::~DeviceContext()
{
    (void) mOps->devicePrimaryCtxRelease(mDevice);
}

ScopedContext::ScopedContext(DeviceContext const& device) noexcept
    : mOps{&device.ops()}
{
    if (mOps->ctxGetCurrent(&mPrevious) != CUDA_SUCCESS)
    {
        return;
    }
    if (mPrevious == device.context())
    {
        mOk = true;
        return;
    }
    mSwitched = mOps->ctxSetCurrent(device.context()) == CUDA_SUCCESS;
    mOk = mSwitched;
}

ScopedContext::~ScopedContext()
{
    if (mSwitched)
    {
        (void) mOps->ctxSetCurrent(mPrevious);
    }
}

} // namespace tensorrt_llm::executor::kv_cache::direct
