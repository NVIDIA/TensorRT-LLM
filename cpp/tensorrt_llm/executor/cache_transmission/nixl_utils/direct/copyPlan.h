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

#include <cstdint>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Largest segment a merge may produce.
constexpr std::uint64_t kMaxCoalescedBytes = 16ULL << 20;
//! Copy engine copies per cuMemcpyBatchAsync call.
constexpr std::size_t kMaxCopyEngineBatch = 8192;
//! SM kernel CTAs when the configuration leaves the bound at 0. It is the measured choice on GB200 / GB300 while the
//! GPU also computes (about 5% of the SMs).
constexpr std::uint32_t kDefaultSmKernelMaxCtas = 8;

//! One descriptor of a request, translated: `src` and `dst` are local addresses.
struct CopyPiece
{
    std::uint64_t src{0};
    std::uint64_t dst{0};
    std::uint64_t size{0};
    //! The region and the mapping the piece lies in. Pieces merge only within one source region and one destination
    //! mapping.
    void const* srcRegion{nullptr};
    void const* dstMapping{nullptr};
};

struct CopySegment
{
    std::uint64_t src{0};
    std::uint64_t dst{0};
    std::uint64_t size{0};
};

//! Merge consecutive pieces whose sources and destinations are both contiguous, in one source region and one
//! destination mapping. A merged size stays at most kMaxCoalescedBytes; a larger piece stays one segment. Zero-length
//! pieces are dropped.
[[nodiscard]] std::vector<CopySegment> coalesce(std::vector<CopyPiece> const& pieces);

//! What copies a request: the SM copy kernel or the copy engine.
enum class CopyPath
{
    kSmKernel,
    kCopyEngine,
};

//! kAUTO uses the copy engine when the average segment is at least `copyEngineMinBytes`, else the SM kernel. An empty
//! segment list takes the copy engine with every method: it needs no plan upload and no launch.
[[nodiscard]] CopyPath chooseCopyPath(
    DirectPeerCopyMethod method, std::uint64_t copyEngineMinBytes, std::vector<CopySegment> const& segments);

//! The SM kernel plan: every segment split into units of at most kCopyKernelMaxUnitBytes.
struct KernelPlan
{
    std::vector<std::uint64_t> srcs;
    std::vector<std::uint64_t> dsts;
    std::vector<std::uint32_t> sizes;
};

[[nodiscard]] KernelPlan buildKernelPlan(std::vector<CopySegment> const& segments);

//! Write `plan` to `host`, which holds at least copyPlanLayout(units).bytes, in the layout the kernel reads.
void writeKernelPlan(KernelPlan const& plan, void* host) noexcept;

//! CTAs for `units` plan units: one per kCopyKernelUnitsPerCta units, at most `maxCtas` (0: the default), at least 1.
[[nodiscard]] std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept;

} // namespace tensorrt_llm::executor::kv_cache::direct
