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
#include "minimax_m3/csrc/m31/tailBk3Sm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{

// One block per row; 16-byte copies when the row allows them (rank % 8 == 0 and aligned rows), else element copies.
__global__ void markovPrevEmbedKernel(
    int64_t const* prev, __nv_bfloat16 const* w1, int64_t vocab, int32_t rank, __nv_bfloat16* out)
{
    int32_t const i = blockIdx.x;
    int64_t const p = prev[i];
    bool const valid = p >= 0 && p < vocab;
    __nv_bfloat16* dst = out + static_cast<int64_t>(i) * rank;
    __nv_bfloat16 const* src = w1 + (valid ? p : 0) * static_cast<int64_t>(rank);
    bool const vec = (rank % 8) == 0 && (reinterpret_cast<uintptr_t>(src) % 16) == 0
        && (reinterpret_cast<uintptr_t>(dst) % 16) == 0;
    if (vec)
    {
        int32_t const nv = rank / 8;
        for (int32_t c = threadIdx.x; c < nv; c += blockDim.x)
        {
            uint4 v = valid ? reinterpret_cast<uint4 const*>(src)[c] : make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(dst)[c] = v;
        }
    }
    else
    {
        for (int32_t c = threadIdx.x; c < rank; c += blockDim.x)
        {
            dst[c] = valid ? src[c] : __float2bfloat16_rn(0.0f);
        }
    }
}

} // namespace

void invokeMarkovPrevEmbed(int64_t const* prev, int32_t n, __nv_bfloat16 const* w1, int64_t vocab, int32_t rank,
    __nv_bfloat16* out, cudaStream_t stream)
{
    if (n <= 0 || rank <= 0)
    {
        return;
    }
    int32_t const threads = rank / 8 >= 128 ? 128 : 64;
    markovPrevEmbedKernel<<<n, threads, 0, stream>>>(prev, w1, vocab, rank, out);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
