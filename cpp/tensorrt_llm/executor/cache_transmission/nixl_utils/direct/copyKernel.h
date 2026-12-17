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
//! request takes the copy engine with every method, so kAUTO never divides by zero.
[[nodiscard]] CopyPath chooseCopyPath(
    DirectPeerCopyMethod method, std::uint64_t copyEngineMinBytes, CopySegments const& segments);

//! The units of one request: unit i copies sizes[i] bytes from srcs[i] to dsts[i]. One kernel launch copies all of
//! them.
struct KernelPlan
{
    std::vector<std::uint64_t> srcs;
    std::vector<std::uint64_t> dsts;
    std::vector<std::uint64_t> sizes;
};

//! Split every copy into units of at most kCopyKernelMaxUnitBytes.
[[nodiscard]] KernelPlan buildKernelPlan(CopySegments const& segments);

//! CTAs for `units` plan units: one per kCopyKernelUnitsPerCta units, at most `maxCtas`, at least 1.
[[nodiscard]] std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept;

//! The copy kernel as a driver function, with the dynamic shared memory of each launch.
struct CopyKernel
{
    CUfunction function{nullptr};
    //! More than a third of the shared memory of an SM, which the kernel does not use. Thus at most two CTAs of the
    //! kernel share an SM, and the CTAs spread over more SMs when compute kernels hold most of them.
    std::uint32_t sharedBytes{0};
};

//! Get the copy kernel for `device`. Get it once, with the context current: the lookup can load the module, which a
//! CUDA graph capture on another thread refuses.
[[nodiscard]] CUresult getCopyKernel(CUdevice device, CopyKernel* kernel);

//! A memory pool on `device` for the plan buffers of the copy kernel. Freed buffers stay in the pool for later plans.
[[nodiscard]] CUresult createPlanPool(CUdevice device, CUmemoryPool* pool);

//! The result of enqueueCopyKernel.
struct KernelLaunch
{
    CUresult result{CUDA_SUCCESS};
    //! The first call that failed, or nullptr.
    char const* failedCall{nullptr};
    //! The copy kernel is on the stream. Until then, the calls wrote only the plan buffer.
    bool launched{false};
};

//! Copy `plan` with one launch of `kernel` on `stream`. Take a plan buffer from `pool` and upload the plan on
//! `uploadStream`, so that the upload overlaps the earlier copies on `stream`. Then, on `stream`, launch the kernel
//! after the upload and give the buffer back. A unit whose source, destination and size are 16-byte aligned is copied
//! with 16-byte streaming loads; any other unit is copied byte by byte. `plan` must have at least one unit.
[[nodiscard]] KernelLaunch enqueueCopyKernel(CopyKernel const& kernel, CUmemoryPool pool, KernelPlan const& plan,
    std::uint32_t maxCtas, CUstream uploadStream, CUstream stream) noexcept;

} // namespace tensorrt_llm::executor::kv_cache::direct
