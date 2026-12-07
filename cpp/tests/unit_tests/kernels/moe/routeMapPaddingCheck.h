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

#include "tensorrt_llm/runtime/bufferManager.h"
#include "tensorrt_llm/runtime/cudaStream.h"
#include "tensorrt_llm/runtime/iBuffer.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tensorrt_llm::tests::kernels::moeRoutingPadding
{

//! Upper bound on the number of active routing CTAs for a token/expert shape.
inline int32_t maxNumCtasInBatchDim(int32_t numTokens, int32_t topK, int32_t numExperts, int32_t tileTokensDim)
{
    int32_t remaining = numTokens * topK;
    int32_t const filled = std::min(numExperts, remaining);
    remaining -= filled;
    return filled + remaining / tileTokensDim;
}

//! Copy a device buffer to the host and wait for its stream to finish.
template <typename T>
std::vector<T> copyToHost(tensorrt_llm::runtime::BufferManager const& bufferManager,
    tensorrt_llm::runtime::CudaStream const& stream, tensorrt_llm::runtime::IBuffer const& deviceBuffer)
{
    std::vector<T> host(deviceBuffer.getSize());
    bufferManager.copy(deviceBuffer, host.data(), tensorrt_llm::runtime::MemoryType::kCPU);
    stream.synchronize();
    return host;
}

//! Check valid token indices and require every observed active-tile padding slot to hold -1.
void assertActiveTilePaddingIsNegOne(int32_t numTokens, int32_t topK, int32_t tileTokensDim, int32_t permutedIdxSize,
    int32_t numNonExitingCtas, std::vector<int32_t> const& ctaLimits, std::vector<int32_t> const& p2t,
    std::vector<int32_t> const& expandedToPermuted);

} // namespace tensorrt_llm::tests::kernels::moeRoutingPadding
