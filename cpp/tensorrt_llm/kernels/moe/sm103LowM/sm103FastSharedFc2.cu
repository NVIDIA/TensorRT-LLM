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

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoe.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoePtx.cuh"

#include <cstdint>
#include <cuda_bf16.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe
{

namespace
{

template <int kCtas>
constexpr int kTilesPerWarp = kCtas <= 32 ? 2 : 1;

template <int kCtas>
constexpr int kWarpsPerCta = kFastSharedHidden / (kCtas * kTilesPerWarp<kCtas> * 16);

//! Each warp owns 16 output columns, or two consecutive tiles in the compact grids.
//! The MMA's A operand holds weights and B holds up to eight tokens at a time.
template <int kCtas, int kWidth>
__global__ void __launch_bounds__(kWarpsPerCta<kCtas> * 32, 2) fastSharedFc2AbKernel(FastSharedFc2Params params)
{
#if defined(__CUDA_ARCH__)
    constexpr int kTiles = kTilesPerWarp<kCtas>;
    constexpr int kWarps = kWarpsPerCta<kCtas>;
    static_assert(kWarps * kCtas * kTiles * 16 == kFastSharedHidden);
    constexpr int kChunks = kWidth / 64;
    // Match default_k_warps: K=640 has two independent 320-wide FP32 sums.
    constexpr int kParts = kWidth == 640 ? 2 : 1;
    int const r = (threadIdx.x & 31) >> 2;
    int const q = threadIdx.x & 3;
    int const warp = blockIdx.x * kWarps + (threadIdx.x >> 5);
    auto const* hidden = static_cast<__nv_bfloat16 const*>(params.hidden);
    auto* out = static_cast<__nv_bfloat16*>(params.out);

#pragma unroll 1
    for (int tile = 0; tile < kTiles; ++tile)
    {
        int const col = (warp * kTiles + tile) * 16 + r;
        uint4 weights[kChunks][2];
        uint32_t scales[kChunks][2];
#pragma unroll
        for (int c = 0; c < kChunks; ++c)
        {
#pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                int const offset = (col + 8 * i) * kWidth + c * 64 + q * 16;
                weights[c][i] = detail::ldGlobalCsV4(params.weights + offset);
                scales[c][i] = detail::u8ToS2(params.scales[offset / 32]);
            }
        }

        // The kernel reads only immutable weights and scales before the FC1 dependency completes.
        if (params.enablePdl && tile == 0)
        {
            detail::pdlWait();
            detail::pdlLaunchDependents();
        }

#pragma unroll 1
        for (int row = 0; row < params.numTokens; row += 8)
        {
            float acc[kParts][4]{};
#pragma unroll
            for (int c = 0; c < kChunks; ++c)
            {
                auto& d = acc[c / (kChunks / kParts)];
                uint4 x[2]{};
                if (row + r < params.numTokens)
                {
                    auto const* ptr = hidden + (row + r) * kWidth + c * 64 + q * 16;
                    x[0] = detail::ldGlobalCaV4(ptr);
                    x[1] = detail::ldGlobalCaV4(ptr + 8);
                }
                auto const* b = reinterpret_cast<uint32_t const*>(x);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    uint32_t a0, a1, a2, a3;
                    detail::fp8x4ToBf16x4S2(reinterpret_cast<uint32_t const*>(&weights[c][0])[j], scales[c][0], a0, a2);
                    detail::fp8x4ToBf16x4S2(reinterpret_cast<uint32_t const*>(&weights[c][1])[j], scales[c][1], a1, a3);
                    detail::mmaM16n8k16Bf16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b[2 * j], b[2 * j + 1]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int const token = row + 2 * q + (i & 1);
                if (token < params.numTokens)
                {
                    float sum = 0.0F;
#pragma unroll
                    for (int p = 0; p < kParts; ++p)
                    {
                        sum = detail::addRn(sum, acc[p][i]);
                    }
                    out[token * kFastSharedHidden + col + 8 * (i / 2)] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
#endif
}

template <int kCtas, int kWidth>
void launchFc2(FastSharedFc2Params const& params, cudaStream_t stream)
{
    common::launchWithPdl("sm103FastSharedFc2Ab", params.enablePdl, fastSharedFc2AbKernel<kCtas, kWidth>, dim3(kCtas),
        dim3(kWarpsPerCta<kCtas> * 32), 0U, stream, params);
}

template <int kWidth>
void dispatchFc2(FastSharedFc2Params const& params, cudaStream_t stream)
{
    switch (params.ctas)
    {
    case 20: return launchFc2<20, kWidth>(params, stream);
    case 32: return launchFc2<32, kWidth>(params, stream);
    case 40: return launchFc2<40, kWidth>(params, stream);
    case 80: return launchFc2<80, kWidth>(params, stream);
    case 160: return launchFc2<160, kWidth>(params, stream);
    default: TLLM_THROW("sm103_fast_shared_fc2_ab: invalid CTA count %d", params.ctas);
    }
}
} // namespace

void runFastSharedFc2(FastSharedFc2Params const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSupported(), "sm103_fast_shared_fc2_ab requires an SM103 GPU");
    TLLM_CHECK_WITH_INFO(params.numTokens >= 1 && params.numTokens <= kFastSharedFc2MaxTokens,
        "sm103_fast_shared_fc2_ab: expected 1 to %d tokens", kFastSharedFc2MaxTokens);
    switch (params.k)
    {
    case 320: return dispatchFc2<320>(params, stream);
    case 576: return dispatchFc2<576>(params, stream);
    case 640: return dispatchFc2<640>(params, stream);
    default: TLLM_THROW("sm103_fast_shared_fc2_ab: invalid K %d", params.k);
    }
}

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
