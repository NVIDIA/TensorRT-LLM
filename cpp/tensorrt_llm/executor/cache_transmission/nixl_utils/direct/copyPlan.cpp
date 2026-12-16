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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyPlan.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyKernel.h"

#include <algorithm>
#include <cstring>

namespace tensorrt_llm::executor::kv_cache::direct
{

std::vector<CopySegment> coalesce(std::vector<CopyPiece> const& pieces)
{
    std::vector<CopySegment> segments;
    segments.reserve(pieces.size());
    CopyPiece const* previous = nullptr;
    for (auto const& piece : pieces)
    {
        if (piece.size == 0)
        {
            continue;
        }
        if (previous != nullptr && piece.srcRegion == previous->srcRegion && piece.dstMapping == previous->dstMapping)
        {
            auto& last = segments.back();
            // Sizes are far below 2^63, so the sum cannot overflow.
            if (last.src + last.size == piece.src && last.dst + last.size == piece.dst
                && last.size + piece.size <= kMaxCoalescedBytes)
            {
                last.size += piece.size;
                previous = &piece;
                continue;
            }
        }
        segments.push_back(CopySegment{piece.src, piece.dst, piece.size});
        previous = &piece;
    }
    return segments;
}

CopyPath chooseCopyPath(
    DirectPeerCopyMethod method, std::uint64_t copyEngineMinBytes, std::vector<CopySegment> const& segments)
{
    if (segments.empty())
    {
        return CopyPath::kCopyEngine;
    }
    switch (method)
    {
    case DirectPeerCopyMethod::kCOPY_ENGINE: return CopyPath::kCopyEngine;
    case DirectPeerCopyMethod::kSM_KERNEL: return CopyPath::kSmKernel;
    case DirectPeerCopyMethod::kAUTO: break;
    }
    std::uint64_t total = 0;
    for (auto const& segment : segments)
    {
        total += segment.size;
    }
    return total / segments.size() >= copyEngineMinBytes ? CopyPath::kCopyEngine : CopyPath::kSmKernel;
}

KernelPlan buildKernelPlan(std::vector<CopySegment> const& segments)
{
    KernelPlan plan;
    std::size_t units = 0;
    for (auto const& segment : segments)
    {
        units += (segment.size + kCopyKernelMaxUnitBytes - 1) / kCopyKernelMaxUnitBytes;
    }
    plan.srcs.reserve(units);
    plan.dsts.reserve(units);
    plan.sizes.reserve(units);
    for (auto const& segment : segments)
    {
        for (std::uint64_t offset = 0; offset < segment.size; offset += kCopyKernelMaxUnitBytes)
        {
            plan.srcs.push_back(segment.src + offset);
            plan.dsts.push_back(segment.dst + offset);
            plan.sizes.push_back(
                static_cast<std::uint32_t>(std::min<std::uint64_t>(kCopyKernelMaxUnitBytes, segment.size - offset)));
        }
    }
    return plan;
}

void writeKernelPlan(KernelPlan const& plan, void* host) noexcept
{
    auto const units = static_cast<std::uint32_t>(plan.sizes.size());
    auto const layout = copyPlanLayout(units);
    auto* bytes = static_cast<char*>(host);
    std::memcpy(bytes, plan.srcs.data(), units * sizeof(std::uint64_t));
    std::memcpy(bytes + layout.dsts, plan.dsts.data(), units * sizeof(std::uint64_t));
    std::memcpy(bytes + layout.sizes, plan.sizes.data(), units * sizeof(std::uint32_t));
}

std::uint32_t kernelCtas(std::uint32_t units, std::uint32_t maxCtas) noexcept
{
    std::uint32_t const bound = maxCtas == 0 ? kDefaultSmKernelMaxCtas : maxCtas;
    std::uint32_t const needed = (units + kCopyKernelUnitsPerCta - 1) / kCopyKernelUnitsPerCta;
    return std::max<std::uint32_t>(1, std::min(needed, bound));
}

} // namespace tensorrt_llm::executor::kv_cache::direct
