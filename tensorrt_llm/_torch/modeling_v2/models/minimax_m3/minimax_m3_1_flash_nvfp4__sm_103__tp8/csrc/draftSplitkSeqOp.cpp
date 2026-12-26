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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/draftSplitkSeqSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::launchDraftSplitkSeq into `y`.
void draftSplitkSeq(at::Tensor const& x, at::Tensor const& w, at::Tensor& y, int64_t split, bool pdl)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
        "x must be a contiguous 2-D bf16 CUDA tensor");
    TORCH_CHECK(w.device() == x.device() && w.dim() == 2 && w.scalar_type() == at::kBFloat16 && w.is_contiguous(),
        "w must be a contiguous 2-D bf16 tensor on x's device");
    int64_t const m = x.size(0);
    int64_t const k = x.size(1);
    int64_t const n = w.size(0);
    TORCH_CHECK(m >= 1 && m <= kernels::kDraftSplitkSeqMaxRows && w.size(1) == k && n % 16 == 0,
        "minimax_m31_tp8_draft_splitk_seq takes 1..8 rows and N a multiple of 16");
    TORCH_CHECK(k == 6144 && split == 2048,
        "minimax_m31_tp8_draft_splitk_seq supports only K 6144 with split 2048, got K ", k, ", split ", split);
    TORCH_CHECK(y.device() == x.device() && y.scalar_type() == at::kBFloat16 && y.is_contiguous() && y.dim() == 2
            && y.size(0) == m && y.size(1) == n,
        "y must be a contiguous bf16 [M, N] tensor on x's device");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "x and w must be 16-byte aligned");
    c10::cuda::CUDAGuard const deviceGuard{x.device()};
    cudaError_t const err = kernels::launchDraftSplitkSeq(reinterpret_cast<__nv_bfloat16 const*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), static_cast<int>(split), pdl,
        at::cuda::getCurrentCUDAStream(x.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_tp8_draft_splitk_seq (K ", k, ", split ", split,
            ") launch failed: ", cudaGetErrorString(err));
    }
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m31_tp8_draft_splitk_seq(Tensor x, Tensor w, Tensor(a!) y, int split, bool pdl) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp8_draft_splitk_seq", &TRTLLM_MV2_NS::torch_ext::draftSplitkSeq);
}
