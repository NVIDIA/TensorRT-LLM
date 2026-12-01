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
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <array>
#include <atomic>
#include <cuda_runtime_api.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::visual_gen
{

// Launch-time facts of one CUDA device, cached per device index rather than per thread: a thread can launch on several
// devices (a per-thread cache answers with the first device's value), and several threads can launch on one.
inline constexpr int kMaxCachedDevices = 64;

// The SM count of `device`.
inline int smCountOf(int device)
{
    static std::array<std::atomic<int>, kMaxCachedDevices> cache{};
    TLLM_CHECK_WITH_INFO(device >= 0 && device < kMaxCachedDevices, "device index %d out of range", device);
    int count = cache[device].load(std::memory_order_relaxed);
    if (count == 0)
    {
        TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        cache[device].store(count, std::memory_order_relaxed);
    }
    return count;
}

// Sets `kernel`'s max dynamic shared memory on `device` once per (call site, device). Each instantiation of the caller
// passes its own `flags` array (a function-local static), so different kernels do not share a flag. Setting the
// attribute twice is harmless, so a race between two first calls only repeats it.
template <typename Kernel>
inline void setMaxDynamicSmemOnce(
    std::array<std::atomic<bool>, kMaxCachedDevices>& flags, Kernel kernel, int device, int smemBytes)
{
    TLLM_CHECK_WITH_INFO(device >= 0 && device < kMaxCachedDevices, "device index %d out of range", device);
    if (!flags[device].load(std::memory_order_acquire))
    {
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes));
        flags[device].store(true, std::memory_order_release);
    }
}

} // namespace kernels::visual_gen

TRTLLM_NAMESPACE_END
