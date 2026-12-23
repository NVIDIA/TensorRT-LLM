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

#include "tensorrt_llm/common/assert.h"

#include <cuda.h>

#include <cstddef>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct::test
{

//! A VMM allocation on device 0 of `chunks` chunks of the minimum granularity, which can export handles of
//! `handleType`: a small KV pool for the tests. Like the KV pools, it asks for GPUDirect RDMA where the device supports
//! it. NIXL registers the pool with UCX, and the gdr_copy transport of UCX cannot pin VMM memory without it. The
//! constructor throws when an allocation step fails.
class VmmPool
{
public:
    explicit VmmPool(
        std::size_t chunks, CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    {
        CUdevice device = 0;
        TLLM_CHECK(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
        int rdma = 0;
        (void) cuDeviceGetAttribute(&rdma, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        prop.requestedHandleTypes = handleType;
        prop.allocFlags.gpuDirectRDMACapable = rdma != 0 ? 1 : 0;
        std::size_t chunk = 0;
        TLLM_CHECK(cuMemGetAllocationGranularity(&chunk, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS);
        mBytes = chunks * chunk;
        TLLM_CHECK(cuMemAddressReserve(&mBase, mBytes, chunk, 0, 0) == CUDA_SUCCESS);
        mHandles.resize(chunks);
        for (std::size_t i = 0; i < chunks; ++i)
        {
            TLLM_CHECK(cuMemCreate(&mHandles[i], chunk, &prop, 0) == CUDA_SUCCESS);
            TLLM_CHECK(cuMemMap(mBase + i * chunk, chunk, 0, mHandles[i], 0) == CUDA_SUCCESS);
        }
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = 0;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        TLLM_CHECK(cuMemSetAccess(mBase, mBytes, &access, 1) == CUDA_SUCCESS);
    }

    ~VmmPool()
    {
        (void) cuMemUnmap(mBase, mBytes);
        for (auto handle : mHandles)
        {
            (void) cuMemRelease(handle);
        }
        (void) cuMemAddressFree(mBase, mBytes);
    }

    VmmPool(VmmPool const&) = delete;
    VmmPool& operator=(VmmPool const&) = delete;

    [[nodiscard]] char* data() const noexcept
    {
        return reinterpret_cast<char*>(mBase);
    }

    [[nodiscard]] std::size_t bytes() const noexcept
    {
        return mBytes;
    }

private:
    CUdeviceptr mBase{0};
    std::size_t mBytes{0};
    std::vector<CUmemGenericAllocationHandle> mHandles;
};

} // namespace tensorrt_llm::executor::kv_cache::direct::test
