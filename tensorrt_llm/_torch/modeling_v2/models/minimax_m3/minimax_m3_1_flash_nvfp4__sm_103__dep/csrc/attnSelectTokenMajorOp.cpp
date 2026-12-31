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

// minimax_m31_dep_select_token_major: the generation rows' top-16 select written token-major (attnSelectTokenMajor.cu).

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/attnSelectTokenMajor.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

void selectTokenMajor(
    torch::Tensor const& scores, torch::Tensor const& rowN, torch::Tensor& out, int64_t rowsPerHead, int64_t heads)
{
    namespace k = TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep;
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.dim() == 2 && scores.stride(1) == 1
            && scores.stride(0) >= scores.size(1),
        "minimax_m31_dep_select_token_major: scores must be FP32 rows with unit column stride");
    TORCH_CHECK(scores.size(1) > 0 && scores.size(1) <= k::selectTokenMajorMaxColumns(),
        "minimax_m31_dep_select_token_major: score columns out of range");
    TORCH_CHECK(scores.stride(0) <= std::numeric_limits<int>::max(),
        "minimax_m31_dep_select_token_major: score row stride exceeds int32");
    TORCH_CHECK(rowN.is_cuda() && rowN.device() == scores.device() && rowN.is_contiguous()
            && rowN.scalar_type() == at::kInt && rowN.numel() == scores.size(0),
        "minimax_m31_dep_select_token_major: row_n");
    TORCH_CHECK(out.is_cuda() && out.device() == scores.device() && out.is_contiguous() && out.scalar_type() == at::kInt
            && out.numel() == scores.size(0) * 16,
        "minimax_m31_dep_select_token_major: out");
    // Non-negative and within int32 each, so the product cannot overflow; a non-empty product makes both positive.
    TORCH_CHECK(rowsPerHead >= 0 && heads >= 0 && rowsPerHead <= std::numeric_limits<int>::max()
            && heads <= std::numeric_limits<int>::max() && scores.size(0) <= std::numeric_limits<int>::max()
            && rowsPerHead * heads == scores.size(0),
        "minimax_m31_dep_select_token_major: rows");
    c10::cuda::CUDAGuard guard(scores.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    C10_CUDA_CHECK(k::invokeSelectTokenMajor(scores.data_ptr<float>(), static_cast<int>(scores.stride(0)),
        static_cast<int>(scores.size(1)), rowN.data_ptr<int32_t>(), out.data_ptr<int32_t>(),
        static_cast<int>(scores.size(0)), static_cast<int>(rowsPerHead), static_cast<int>(heads), stream));
}

} // namespace

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_select_token_major(Tensor scores, Tensor row_n, Tensor(a!) out, int rows_per_head, int heads) "
        "-> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_select_token_major", &TRTLLM_MV2_NS::torch_ext::selectTokenMajor);
}
