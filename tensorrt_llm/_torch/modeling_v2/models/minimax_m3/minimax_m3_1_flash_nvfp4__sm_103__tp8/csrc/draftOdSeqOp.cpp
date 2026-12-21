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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/draftOdSeqSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::launchDraftOdSeq into `y`; with `flags` it also pushes the rows into the all-reduce whose multicast
//! exchange is at `wsMc` (`rank` of `world`, `maxt` tokens).
void draftOdSeq(at::Tensor const& x, at::Tensor const& w, at::Tensor& y, bool pdl,
    std::optional<at::Tensor> const& flags, int64_t wsMc, int64_t rank, int64_t world, int64_t maxt)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
        "x must be a contiguous 2-D bf16 CUDA tensor");
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == at::kBFloat16 && w.is_contiguous(),
        "w must be a contiguous 2-D bf16 CUDA tensor");
    int64_t const m = x.size(0);
    int64_t const k = x.size(1);
    int64_t const n = w.size(0);
    TORCH_CHECK(
        m >= 1 && m <= kernels::kDraftOdSeqMaxRows && w.size(1) == k && (k == 1024 || k == 1536) && n % 128 == 0,
        "minimax_m31_tp8_draft_od_seq takes 1..8 rows, K 1024 or 1536 and N a multiple of 128");
    TORCH_CHECK(
        y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.is_contiguous() && y.size(0) == m && y.size(1) == n,
        "y must be a contiguous bf16 [M, N] CUDA tensor");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "x and w must be 16-byte aligned");
    kernels::DraftOdSeqPush push{};
    if (flags.has_value())
    {
        TORCH_CHECK(wsMc != 0 && flags->scalar_type() == at::kInt && flags->is_cuda() && flags->numel() >= m * 8
                && world >= 1 && world <= 8 && rank >= 0 && rank < world && m <= maxt,
            "push: a multicast exchange, int32 call counters for every (token, column slice), rank < world <= 8 and "
            "M within the exchange's tokens");
        push = kernels::DraftOdSeqPush{reinterpret_cast<int*>(wsMc), flags->data_ptr<int>(), static_cast<int>(rank),
            static_cast<int>(world), static_cast<int>(maxt)};
    }
    c10::cuda::CUDAGuard const deviceGuard{x.device()};
    cudaError_t const err = kernels::launchDraftOdSeq(reinterpret_cast<__nv_bfloat16 const*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), flags.has_value() ? &push : nullptr, pdl,
        at::cuda::getCurrentCUDAStream(x.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_tp8_draft_od_seq launch failed: ", cudaGetErrorString(err));
    }
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp8_draft_od_seq(Tensor x, Tensor w, Tensor(a!) y, bool pdl, Tensor? flags, int ws_mc, int rank, "
        "int world, int maxt) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp8_draft_od_seq", &TRTLLM_MV2_NS::torch_ext::draftOdSeq);
}
