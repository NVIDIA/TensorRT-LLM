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

#include "dsparkStage0.h"

namespace tensorrt_llm::kernels
{

#if !defined(PLACEHOLDER_KERNELS)
namespace
{

constexpr int kThreads = 128;
constexpr int kEmbeddingValuesPerVector = sizeof(uint4) / sizeof(__nv_bfloat16);

// Match the table's independently validated contraction choice for each component.
__device__ float rotate(float a, float b, float c, float d, int mode)
{
    if (mode == 1)
    {
        return __fmaf_rn(a, b, __fmul_rn(c, d));
    }
    if (mode == 2)
    {
        return __fmaf_rn(c, d, __fmul_rn(a, b));
    }
    return __fadd_rn(__fmul_rn(a, b), __fmul_rn(c, d));
}

template <bool Pdl>
__global__ void dsparkStage0(DSparkStage0Params p)
{
    if constexpr (Pdl)
    {
        // The previous step may produce the bonus token and start position on-device.
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    auto const row = static_cast<int>(blockIdx.x);
    auto const head = static_cast<int>(blockIdx.y);
    auto const lane = static_cast<int>(threadIdx.x);
    auto const rawId = row == 0 ? *p.bonus : p.noise;
    auto const token = rawId >= 0 && rawId < p.vocab ? rawId : p.vocab;
    auto const start = *p.startPos;
    auto const headDim = p.nope + p.rope;
    auto const halfRope = p.rope / 2;
    // Valid decode and padded decode positions are covered by the model's RoPE table.
    auto const blockFreq
        = start >= 0 && start < p.numPositions - 1 - row ? p.frequencies + (start + 1 + row) * p.rope : nullptr;

    if (head == p.heads + 1)
    {
        auto const width = p.hidden / kEmbeddingValuesPerVector;
        auto const* src = reinterpret_cast<uint4 const*>(p.embedding);
        auto* dst = reinterpret_cast<uint4*>(p.residual) + row * p.hc * width;
        for (int col = lane; col < width; col += blockDim.x)
        {
            auto const value = token == p.vocab ? uint4{} : src[token * width + col];
            for (int h = 0; h < p.hc; ++h)
            {
                dst[h * width + col] = value;
            }
        }
        if (lane == 0)
        {
            p.ids[row] = rawId;
        }
        if (lane < p.hc)
        {
            p.mix[row * p.hc + lane] = lane == 0 ? 1.0F : 0.0F;
        }
        for (int col = lane; col < p.rope; col += blockDim.x)
        {
            p.blockFrequencies[row * p.rope + col] = blockFreq ? blockFreq[col] : 0.0F;
            if (row == 0)
            {
                p.mainFrequencies[col]
                    = start >= 0 && start < p.numPositions ? p.frequencies[start * p.rope + col] : 0.0F;
            }
        }
    }
    else
    {
        bool const isKv = head == p.heads;
        auto const srcRow = isKv ? token : token * p.heads + head;
        auto const* nope = isKv ? p.kvNope : p.queryNope;
        auto const* rope = isKv ? p.kvRope : p.queryRope;
        auto* out = isKv ? p.draftBlock + row * headDim : p.query + (row * p.heads + head) * headDim;
        for (int col = lane; col < p.nope; col += blockDim.x)
        {
            out[col] = nope[srcRow * p.nope + col];
        }
        for (int pair = lane; pair < halfRope; pair += blockDim.x)
        {
            auto const offset = 2 * pair;
            auto const cos = blockFreq ? blockFreq[offset] : 0.0F;
            auto const sin = blockFreq ? blockFreq[offset + 1] : 0.0F;
            auto const re = rope[srcRow * p.rope + offset];
            auto const im = rope[srcRow * p.rope + offset + 1];
            out[p.nope + offset]
                = __float2bfloat16_rn(rotate(re, cos, -im, sin, isKv ? p.kvRealMode : p.queryRealMode));
            out[p.nope + offset + 1]
                = __float2bfloat16_rn(rotate(im, cos, re, sin, isKv ? p.kvImagMode : p.queryImagMode));
            if (isKv)
            {
                p.ropeTable[row * p.rope + pair] = cos;
                p.ropeTable[row * p.rope + halfRope + pair] = sin;
            }
        }
        if (isKv && p.coefficients != nullptr)
        {
            auto const hcSquared = p.hc * p.hc;
            auto const* src = p.coefficients + token * (2 * p.hc + hcSquared);
            if (lane < p.hc)
            {
                p.pre[row * p.hc + lane] = src[lane];
                p.post[row * p.hc + lane] = src[p.hc + lane];
            }
            for (int col = lane; col < hcSquared; col += blockDim.x)
            {
                p.combine[row * hcSquared + col] = src[2 * p.hc + col];
            }
        }
        if (isKv && row == 0)
        {
            for (int col = lane; col < (kDSparkStage0Storage - p.block) * headDim; col += blockDim.x)
            {
                p.draftBlock[p.block * headDim + col] = __float2bfloat16_rn(0.0F);
            }
        }
    }
    if constexpr (Pdl)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
}

} // namespace

bool isDSparkStage0Compiled()
{
    return true;
}

cudaError_t invokeDSparkStage0(DSparkStage0Params const& params, bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(params.block, params.heads + 2);
    config.blockDim = dim3(kThreads);
    config.stream = stream;
    if (pdl)
    {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attr;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, dsparkStage0<true>, params);
    }
    return cudaLaunchKernelEx(&config, dsparkStage0<false>, params);
}
#else
bool isDSparkStage0Compiled()
{
    return false;
}

cudaError_t invokeDSparkStage0(DSparkStage0Params const&, bool, cudaStream_t)
{
    return cudaErrorNotSupported;
}
#endif

} // namespace tensorrt_llm::kernels
