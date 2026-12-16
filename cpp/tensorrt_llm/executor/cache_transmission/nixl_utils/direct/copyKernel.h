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

#include "tensorrt_llm/executor/transferAgent.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

//! The copy plan of one request: which pieces merge, which copy method runs, and the SM copy kernel.

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Largest copy that a merge makes.
constexpr std::uint64_t kMaxCoalescedBytes = 16ULL << 20;
//! Threads per CTA of the copy kernel: 16 warps. Each warp copies one plan unit at a time.
constexpr std::uint32_t kCopyKernelThreads = 512;
constexpr std::uint32_t kCopyKernelUnitsPerCta = kCopyKernelThreads / 32;
//! Largest plan unit. Small units keep the warps evenly loaded when segment sizes differ.
constexpr std::uint32_t kCopyKernelMaxUnitBytes = 32U << 10;
//! Units of one launch. The plan is the kernel parameter, which can hold at most 32,764 bytes.
constexpr std::uint32_t kKernelPlanUnits = 1536;
//! SM kernel CTAs when the configuration sets 0. It is the measured choice on GB200 / GB300 while the GPU also
//! computes (about 5% of the SMs).
constexpr std::uint32_t kDefaultSmKernelMaxCtas = 8;

//! One descriptor of a request, with local addresses. Pieces merge only in one source region and one destination
//! region.
struct CopyPiece
{
    std::uint64_t src{0};
    std::uint64_t dst{0};
    std::uint64_t size{0};
    void const* srcRegion{nullptr};
    void const* dstRegion{nullptr};
};

//! The merged copies of one request: copy i moves sizes[i] bytes from srcs[i] to dsts[i]. The arrays are the
//! arguments of cuMemcpyBatchAsync.
struct CopySegments
{
    std::vector<CUdeviceptr> srcs;
    std::vector<CUdeviceptr> dsts;
    std::vector<std::size_t> sizes;
};

//! Merge consecutive pieces whose sources and destinations are both contiguous, in one source region and one
//! destination region. A merged copy stays at most kMaxCoalescedBytes; a larger piece stays one copy. Empty pieces
//! are dropped.
[[nodiscard]] CopySegments coalesce(std::vector<CopyPiece> const& pieces);

enum class CopyPath
{
    kSmKernel,
    kCopyEngine,
};

//! kAUTO uses the copy engine when the average copy is at least `copyEngineMinBytes`, else the SM kernel. An empty
//! request takes the copy engine with every method: it then needs no copy call.
[[nodiscard]] CopyPath chooseCopyPath(
    DirectPeerCopyMethod method, std::uint64_t copyEngineMinBytes, CopySegments const& segments);

//! The units of one kernel launch: unit i copies sizes[i] bytes from srcs[i] to dsts[i].
struct KernelPlan
{
    std::uint64_t srcs[kKernelPlanUnits];
    std::uint64_t dsts[kKernelPlanUnits];
    std::uint32_t sizes[kKernelPlanUnits];
    std::uint32_t units;
};

static_assert(sizeof(KernelPlan) <= 32764, "the kernel parameters exceed the CUDA limit");

//! Split every copy into units of at most kCopyKernelMaxUnitBytes, with at most kKernelPlanUnits units per plan.
[[nodiscard]] std::vector<KernelPlan> buildKernelPlans(CopySegments const& segments);

//! CTAs for `units` plan units: one per kCopyKernelUnitsPerCta units, at most `maxCtas` (0: the default), at least 1.
[[nodiscard]] std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept;

//! The copy kernel as a driver function. Get it once, with the context current: the lookup can load the module, which
//! a CUDA graph capture on another thread refuses.
[[nodiscard]] cudaError_t getCopyKernel(CUfunction* function);

//! Launch the copy kernel `function` on `plan`. A unit whose source, destination and size are 16-byte aligned is
//! copied with 16-byte streaming loads; any other unit is copied byte by byte.
[[nodiscard]] CUresult launchCopyKernel(
    CUfunction function, KernelPlan const& plan, std::uint32_t maxCtas, CUstream stream) noexcept;

} // namespace tensorrt_llm::executor::kv_cache::direct
