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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/draftArNormSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::launchDraftArNorm on a TP4 group's multicast workspace (`wsMcPtr` is its multicast address): the normed
//! rows; `residual` is updated in place.
at::Tensor draftArNorm(at::Tensor const& x, at::Tensor& residual, at::Tensor const& weight, double eps,
    double weightBias, at::Tensor& wsUc, int64_t wsMcPtr, at::Tensor& flags, int64_t rank, int64_t world, int64_t maxt,
    bool pdl)
{
    constexpr int64_t kH = kernels::kDraftArNormHidden;
    constexpr int64_t kWorld = kernels::kDraftArNormWorld;
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kH && x.is_contiguous()
            && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
        "x must be a contiguous, 16-byte aligned bf16 [M, ", kH, "] tensor");
    int64_t const m = x.size(0);
    TORCH_CHECK(residual.device() == x.device() && residual.scalar_type() == at::kBFloat16
            && residual.sizes() == x.sizes() && residual.is_contiguous()
            && reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16 == 0,
        "residual must be a contiguous, 16-byte aligned bf16 tensor shaped as x on x's device");
    TORCH_CHECK(weight.device() == x.device() && weight.scalar_type() == at::kBFloat16 && weight.numel() == kH
            && weight.is_contiguous() && reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
        "weight must be a contiguous, 16-byte aligned bf16 [", kH, "] tensor on x's device");
    TORCH_CHECK(world == kWorld, "world ", world, " (the kernel is built for ", kWorld, " ranks)");
    TORCH_CHECK(m >= 1 && m <= maxt, m, " rows do not fit the ", maxt, "-row workspace");
    TORCH_CHECK(wsUc.device() == x.device() && wsUc.scalar_type() == at::kInt && wsUc.is_contiguous()
            && wsUc.numel() >= 2 * maxt * kWorld * (kH / 2) && reinterpret_cast<uintptr_t>(wsUc.data_ptr()) % 16 == 0,
        "ws_uc must be a contiguous, 16-byte aligned int32 workspace of at least 2 * maxt * world * H / 2 words on x's "
        "device");
    TORCH_CHECK(wsMcPtr != 0 && wsMcPtr % 16 == 0, "ws_mc_ptr must be a non-null, 16-byte aligned address");
    TORCH_CHECK(flags.device() == x.device() && flags.scalar_type() == at::kInt && flags.is_contiguous()
            && flags.numel() >= maxt,
        "flags must be a contiguous int32 [>= maxt] tensor on x's device");
    TORCH_CHECK(rank >= 0 && rank < kWorld, "rank ", rank);
    c10::cuda::CUDAGuard const guard{x.device()};
    auto out = torch::empty_like(x);
    cudaError_t const err = kernels::launchDraftArNorm(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr()), static_cast<float>(eps),
        static_cast<float>(weightBias), wsUc.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(wsMcPtr),
        flags.data_ptr<int32_t>(), static_cast<int>(rank), static_cast<int>(maxt), static_cast<int>(m),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), pdl, at::cuda::getCurrentCUDAStream(x.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_tp4_draft_ar_norm launch: ", cudaGetErrorString(err));
    }
    return out;
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp4_draft_ar_norm(Tensor x, Tensor(a!) residual, Tensor weight, float eps, float weight_bias, "
        "Tensor(b!) ws_uc, int ws_mc_ptr, Tensor(c!) flags, int rank, int world, int maxt, bool pdl) -> Tensor");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp4_draft_ar_norm", &TRTLLM_MV2_NS::torch_ext::draftArNorm);
}
