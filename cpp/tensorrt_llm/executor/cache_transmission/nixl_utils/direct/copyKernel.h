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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

//! The copy plan of one request: which pieces merge, which copy method runs, and the SM copy kernel.

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Largest copy that a merge makes.
constexpr std::uint64_t kMaxCoalescedBytes = 16ULL << 20;
//! At most this many CTAs of the copy kernel share an SM. Reserved shared memory sets the cap, so the cap holds
//! whatever the register count of the kernel is.
constexpr std::uint32_t kCopyKernelMaxCtasPerSm = 2;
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

//! kAUTO uses the copy engine when the average copy is at least `copyEngineMinBytes`, or when the SM kernel would copy
//! more than half of the bytes one at a time (see buildKernelPlan). Else it uses the SM kernel. An empty request takes
//! the copy engine with every method, so kAUTO never divides by zero.
[[nodiscard]] CopyPath chooseCopyPath(
    DirectPeerCopyMethod method, std::uint64_t copyEngineMinBytes, CopySegments const& segments);

//! One unit of the copy kernel: copy `size` bytes from `src` to `dst`.
struct CopyUnit
{
    std::uint64_t src{0};
    std::uint64_t dst{0};
    std::uint64_t size{0};
};

//! The units of one request. One kernel launch copies all of them.
using KernelPlan = std::vector<CopyUnit>;

//! Split every copy into units of at most kCopyKernelMaxUnitBytes. When the source and the destination of a copy have
//! the same offset from a 16-byte boundary, the copy becomes a head of less than 16 bytes, a body that the kernel
//! copies in 16-byte vectors, and a tail of less than 16 bytes. The kernel copies the other copies byte by byte.
[[nodiscard]] KernelPlan buildKernelPlan(CopySegments const& segments);

//! CTAs for `units` plan units: one per `unitsPerCta` units, at most `maxCtas`, at least 1.
[[nodiscard]] std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t unitsPerCta, std::uint32_t maxCtas) noexcept;

//! The SM copy kernels. Both copy a plan with one warp per unit. The TMA-load ring kernel keeps its loads in flight in
//! shared memory. Thus it keeps its rate while compute kernels make loads slow. Its bulk loads need compute capability
//! 9.0, so older GPUs use the register kernel.
enum class CopyKernelKind
{
    kTmaRing,
    kRegister,
};

//! A copy kernel as a driver function, with its launch shape.
struct CopyKernel
{
    CopyKernelKind kind{CopyKernelKind::kRegister};
    CUfunction function{nullptr};
    //! Threads per CTA. Each warp copies its own plan units.
    std::uint32_t threads{0};
    //! Dynamic shared memory of each launch: at least enough to cap the CTAs on an SM at kCopyKernelMaxCtasPerSm. The
    //! TMA-load ring kernel keeps its rings in it. A freed SM takes as many waiting CTAs as fit. Thus the cap spreads
    //! the CTAs over more SMs while compute kernels hold most of them.
    std::uint32_t sharedBytes{0};
};

//! Get the copy kernel for `device`: the TMA-load ring kernel on compute capability 9.0 and newer, else the register
//! kernel. If the TMA-load ring kernel cannot be set up, or the loaded code has no ring code, the register kernel is
//! used, with a warning. Returns an empty string, or what failed. Get it once, with the context current: the lookup can
//! load the module, which a CUDA graph capture on another thread refuses.
[[nodiscard]] std::string getCopyKernel(CUdevice device, CopyKernel* kernel);

//! A memory pool on `device` for the plan buffers of the copy kernel (see enqueueCopyKernel). It is not the default
//! pool of the device, because its attributes would apply to every user of that pool. On failure, `*pool` can hold a
//! pool that the caller destroys.
[[nodiscard]] CUresult createPlanPool(CUdevice device, CUmemoryPool* pool);

//! The result of enqueueCopyKernel. When `failedCall` is nullptr, the kernel is on the stream. Otherwise the calls
//! wrote only the plan buffer, and `result` tells why `failedCall` failed.
struct KernelLaunch
{
    CUresult result{CUDA_SUCCESS};
    char const* failedCall{nullptr};
};

//! Copy `plan`, which has at least one unit, with one launch of `kernel` on `stream`. The plan goes to a buffer from
//! `pool` on `uploadStream`, and the kernel waits for it with an event. An upload from pageable memory above 64 KiB
//! can block the caller until the earlier work on its stream is done. `uploadStream` runs only uploads, so the caller
//! does not wait for the earlier copies on `stream`. Both kernels copy a unit whose source, destination and size are
//! 16-byte aligned in 16-byte vectors, and any other unit byte by byte. Call it in relaxed capture mode: a CUDA graph
//! capture in global mode on another thread refuses the plan allocation and the upload from pageable memory.
[[nodiscard]] KernelLaunch enqueueCopyKernel(CopyKernel const& kernel, CUmemoryPool pool, KernelPlan const& plan,
    std::uint32_t maxCtas, CUstream uploadStream, CUstream stream) noexcept;

} // namespace tensorrt_llm::executor::kv_cache::direct
