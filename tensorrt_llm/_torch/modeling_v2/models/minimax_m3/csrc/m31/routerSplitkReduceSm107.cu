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

#include "minimax_m3/csrc/m31/routerSplitkReduceSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

namespace
{

template <int kSplits>
__global__ void __launch_bounds__(kRouterSplitkReduceThreads)
    routerSplitkReduceKernel(float const* __restrict__ partials, float* __restrict__ out, int numElems)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    int const i = blockIdx.x * kRouterSplitkReduceThreads + threadIdx.x;
    if (i < numElems)
    {
        float v[kSplits];
#pragma unroll
        for (int s = 0; s < kSplits; ++s)
        {
            v[s] = __ldg(partials + static_cast<int64_t>(s) * numElems + i);
        }
        float acc = v[0];
#pragma unroll
        for (int s = 1; s < kSplits; ++s)
        {
            acc = __fadd_rn(acc, v[s]);
        }
        out[i] = acc;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <int kSplits>
cudaError_t launch(float const* partials, float* out, int numElems, bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((numElems + kRouterSplitkReduceThreads - 1) / kRouterSplitkReduceThreads);
    cfg.blockDim = dim3(kRouterSplitkReduceThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, routerSplitkReduceKernel<kSplits>, partials, out, numElems);
}

} // namespace

bool routerSplitkReduceSplits(int splits)
{
    return splits == 16 || splits == 32;
}

cudaError_t invokeRouterSplitkReduce(
    float const* partials, float* out, int splits, int numElems, bool pdl, cudaStream_t stream)
{
    if (numElems <= 0)
    {
        return cudaSuccess;
    }
    switch (splits)
    {
    case 16: return launch<16>(partials, out, numElems, pdl, stream);
    case 32: return launch<32>(partials, out, numElems, pdl, stream);
    default: return cudaErrorInvalidValue;
    }
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
