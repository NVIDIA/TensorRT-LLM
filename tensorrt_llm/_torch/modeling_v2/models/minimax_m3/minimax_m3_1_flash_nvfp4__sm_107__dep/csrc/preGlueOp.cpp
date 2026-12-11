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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/csrc/preGlueSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! minimax_m31_pre_glue_history: preGlueSm107.h's invokePreGlueHistory. sched: int32, >= batch + 1 (+ grid + 1 with
//! grid > 0) elements, contiguous.
void minimaxM31PreGlueHistory(torch::Tensor const& seqLens, int64_t page, int64_t cols, int64_t grid, int64_t lateFirst,
    int64_t earlyWeight, int64_t lateWeight, torch::Tensor& sched)
{
    namespace mk = TRTLLM_MV2_NS::kernels::minimaxM31;
    int64_t const batch = seqLens.numel();
    TORCH_CHECK(seqLens.is_cuda() && seqLens.scalar_type() == at::kInt && seqLens.dim() == 1 && seqLens.is_contiguous()
            && batch >= 1 && batch <= mk::kPreGlueMaxBatch,
        "minimax_m31_pre_glue_history: seq_lens must be a contiguous int32 CUDA vector of 1..", mk::kPreGlueMaxBatch,
        " requests");
    TORCH_CHECK(sched.is_cuda() && sched.scalar_type() == at::kInt && sched.is_contiguous()
            && sched.device() == seqLens.device() && sched.numel() >= batch + 1 + (grid > 0 ? grid + 1 : 0),
        "minimax_m31_pre_glue_history: sched must be a contiguous int32 tensor of batch + 1 (+ grid + 1) elements");
    at::cuda::CUDAGuard const guard(seqLens.device());
    cudaError_t const e = mk::invokePreGlueHistory(seqLens.data_ptr<int32_t>(), static_cast<int>(batch),
        static_cast<int>(page), static_cast<int>(cols), static_cast<int>(grid), static_cast<int>(lateFirst),
        static_cast<int>(earlyWeight), static_cast<int>(lateWeight), sched.data_ptr<int32_t>(),
        at::cuda::getCurrentCUDAStream(seqLens.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_pre_glue_history launch: ", cudaGetErrorString(e));
}

//! minimax_m31_pre_glue_embed: out[r] = table[ids[r]], a zero row for an id outside [0, V). ids: int32 / int64
//! contiguous [rows]; table: contiguous [V, D] with 16-byte rows and base; out: contiguous [rows, D] of table's dtype.
void minimaxM31PreGlueEmbed(torch::Tensor const& ids, torch::Tensor const& table, torch::Tensor& out)
{
    TORCH_CHECK(
        ids.is_cuda() && (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) && ids.is_contiguous(),
        "minimax_m31_pre_glue_embed: ids must be contiguous int32 / int64 on CUDA");
    int64_t const rowBytes = table.dim() == 2 ? table.size(1) * table.element_size() : 0;
    TORCH_CHECK(table.is_cuda() && table.dim() == 2 && table.is_contiguous() && rowBytes % 16 == 0
            && reinterpret_cast<uintptr_t>(table.data_ptr()) % 16 == 0 && table.device() == ids.device(),
        "minimax_m31_pre_glue_embed: table must be a contiguous [V, D] CUDA tensor of 16-byte rows");
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == table.scalar_type() && out.device() == ids.device()
            && out.numel() == ids.numel() * table.size(1) && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
        "minimax_m31_pre_glue_embed: out must be a contiguous, 16-byte-aligned [rows, D] of table's dtype");
    at::cuda::CUDAGuard const guard(ids.device());
    cudaError_t const e = TRTLLM_MV2_NS::kernels::minimaxM31::invokePreGlueEmbed(ids.data_ptr(),
        ids.scalar_type() == at::kLong, table.data_ptr(), table.size(0), static_cast<int>(rowBytes / 16),
        static_cast<int>(ids.numel()), out.data_ptr(), at::cuda::getCurrentCUDAStream(ids.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_pre_glue_embed launch: ", cudaGetErrorString(e));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_pre_glue_history(Tensor seq_lens, int page, int cols, int grid, int late_first, int "
        "early_weight, int late_weight, Tensor(a!) sched) -> ()");
    m.def("minimax_m31_pre_glue_embed(Tensor ids, Tensor table, Tensor(a!) out) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_pre_glue_history", &TRTLLM_MV2_NS::torch_ext::minimaxM31PreGlueHistory);
    m.impl("minimax_m31_pre_glue_embed", &TRTLLM_MV2_NS::torch_ext::minimaxM31PreGlueEmbed);
}
