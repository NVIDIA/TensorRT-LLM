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

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! The split-K reduce of the MoE router GEMM (DEP_ROUTER_SPLITK_REDUCE): out[i] = ((p[0][i] + p[1][i]) + p[2][i]) + ...
//! for i < numElems, the FP32 partials p [splits, numElems] added in split order with round-to-nearest adds, which is
//! what cuBLASLt's split-K reduce launch computes from the same partials. One thread per output, every split's load
//! issued before the first add; numElems / kRouterSplitkReduceThreads CTAs. splits must be one of
//! routerSplitkReduceSplits(). With pdl the launch waits on its predecessor in the kernel and lets its successor
//! launch once its output is written.
constexpr int kRouterSplitkReduceThreads = 64;

bool routerSplitkReduceSplits(int splits);

cudaError_t invokeRouterSplitkReduce(
    float const* partials, float* out, int splits, int numElems, bool pdl, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
