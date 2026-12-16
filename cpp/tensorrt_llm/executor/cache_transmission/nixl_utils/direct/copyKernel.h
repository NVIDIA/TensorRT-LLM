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

namespace tensorrt_llm::executor::kv_cache::direct
{

constexpr std::uint32_t kWarpSize = 32;
//! Threads per CTA of the copy kernel: 16 warps. Each warp copies one plan unit at a time.
constexpr std::uint32_t kCopyKernelThreads = 512;
//! Plan units per CTA, one per warp.
constexpr std::uint32_t kCopyKernelUnitsPerCta = kCopyKernelThreads / kWarpSize;
//! Largest plan unit. Small units keep the warps evenly loaded when segment sizes differ.
constexpr std::uint32_t kCopyKernelMaxUnitBytes = 32U << 10;

//! A plan of `units` entries is one buffer: the source addresses (uint64) at offset 0, then the destination
//! addresses (uint64), then the byte counts (uint32).
struct CopyPlanLayout
{
    std::size_t dsts{0};
    std::size_t sizes{0};
    std::size_t bytes{0};
};

[[nodiscard]] constexpr CopyPlanLayout copyPlanLayout(std::uint32_t units) noexcept
{
    std::size_t const addresses = static_cast<std::size_t>(units) * sizeof(std::uint64_t);
    std::size_t const sizes = static_cast<std::size_t>(units) * sizeof(std::uint32_t);
    return CopyPlanLayout{addresses, 2 * addresses, 2 * addresses + sizes};
}

//! The copy kernel as a driver function. Get it once, with the device context current: the lookup can load the
//! module.
[[nodiscard]] cudaError_t getCopyKernel(CUfunction* function);

//! Launch the copy kernel `function` (from getCopyKernel): `ctas` CTAs of kCopyKernelThreads threads copy every unit
//! of the plan at `plan` (device memory). A unit whose source, destination and size are 16-byte aligned is copied
//! with 16-byte streaming loads; any other unit is copied byte by byte.
[[nodiscard]] CUresult launchCopyKernel(
    CUfunction function, CUdeviceptr plan, std::uint32_t units, std::uint32_t ctas, CUstream stream);

} // namespace tensorrt_llm::executor::kv_cache::direct
