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

#include "tensorrt_llm/common/cudaUtils.h"

#include <gtest/gtest.h>

#include <cstdlib>

// Set the environment variable before the first pool allocation in each test process.
class KVCacheManagerFabricMemoryTest : public ::testing::Test
{
protected:
    static bool isFabricVmmAllocation(void* ptr)
    {
        CUmemGenericAllocationHandle handle{};
        auto ret = cuMemRetainAllocationHandle(&handle, ptr);
        if (ret != CUDA_SUCCESS)
        {
            return false; // Not a VMM allocation (e.g. cudaMalloc)
        }

        CUmemAllocationProp prop{};
        auto ret2 = cuMemGetAllocationPropertiesFromHandle(&prop, handle);
        cuMemRelease(handle);
        if (ret2 != CUDA_SUCCESS)
        {
            return false;
        }

        return (prop.requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC) != 0;
    }

    static void SetUpTestSuite()
    {
        setenv("TRTLLM_KVCACHE_POOL_USE_FABRIC_MEMORY", "1", 1);
    }

    void SetUp() override
    {
        if (tensorrt_llm::common::getDeviceCount() == 0)
        {
            GTEST_SKIP() << "No CUDA device available";
        }
    }
};
