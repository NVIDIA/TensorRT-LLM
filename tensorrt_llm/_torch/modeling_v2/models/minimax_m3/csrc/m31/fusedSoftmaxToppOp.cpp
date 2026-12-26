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

#include "minimax_m3/csrc/m31/fusedSoftmaxToppSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! kernels::minimaxM31::launchFusedSoftmaxTopp into `out`.
void fusedSoftmaxTopp(at::Tensor const& logits, at::Tensor const& temperatures, at::Tensor const& topP, at::Tensor& out,
    at::Tensor& workspace)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.scalar_type() == at::kFloat && logits.is_contiguous()
            && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0,
        "logits must be a contiguous, 16-byte aligned fp32 [rows, d] CUDA tensor");
    int64_t const rows = logits.size(0);
    int64_t const d = logits.size(1);
    TORCH_CHECK(rows <= 65535 && d <= INT32_MAX
            && kernels::minimaxM31::fusedSoftmaxToppNumSlices(static_cast<int>(rows), static_cast<int>(d)) > 0,
        "minimax_m31_fused_softmax_topp takes d % 4 == 0 and 24576 <= d <= 262144");
    TORCH_CHECK(rows * kernels::minimaxM31::kFusedSoftmaxToppCtasPerRow
            <= at::cuda::getDeviceProperties(logits.get_device())->multiProcessorCount,
        "minimax_m31_fused_softmax_topp: rows x ", kernels::minimaxM31::kFusedSoftmaxToppCtasPerRow,
        " CTAs must be co-resident");
    for (auto const* t : {&temperatures, &topP})
    {
        TORCH_CHECK(t->dim() == 1 && t->size(0) == rows && t->scalar_type() == at::kFloat && t->is_contiguous()
                && t->device() == logits.device(),
            "temperatures and top_p must be contiguous fp32 [rows] tensors on logits' device");
    }
    TORCH_CHECK(out.sizes() == logits.sizes() && out.scalar_type() == at::kFloat && out.is_contiguous()
            && out.device() == logits.device() && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
        "out must be a contiguous, 16-byte aligned fp32 tensor like logits");
    TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && workspace.device() == logits.device()
            && reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0
            && static_cast<size_t>(workspace.nbytes())
                >= kernels::minimaxM31::fusedSoftmaxToppWsBytesPerRow() * static_cast<size_t>(rows),
        "workspace must hold ", kernels::minimaxM31::fusedSoftmaxToppWsBytesPerRow(), " bytes per row");
    c10::cuda::CUDAGuard const deviceGuard{logits.device()};
    cudaError_t const err = kernels::minimaxM31::launchFusedSoftmaxTopp(logits.data_ptr<float>(),
        temperatures.data_ptr<float>(), topP.data_ptr<float>(), out.data_ptr<float>(), workspace.data_ptr(),
        static_cast<int>(rows), static_cast<int>(d), at::cuda::getCurrentCUDAStream(logits.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_fused_softmax_topp launch failed: ", cudaGetErrorString(err));
    }
}

int64_t fusedSoftmaxToppWsBytes()
{
    return static_cast<int64_t>(kernels::minimaxM31::fusedSoftmaxToppWsBytesPerRow());
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_fused_softmax_topp(Tensor logits, Tensor temperatures, Tensor top_p, Tensor(a!) out, "
        "Tensor(b!) workspace) -> ()");
    // No tensor arguments: a catch-all kernel, callable without a device.
    m.def("minimax_m31_fused_softmax_topp_ws_bytes() -> int");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_fused_softmax_topp", &TRTLLM_MV2_NS::torch_ext::fusedSoftmaxTopp);
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("minimax_m31_fused_softmax_topp_ws_bytes", &TRTLLM_MV2_NS::torch_ext::fusedSoftmaxToppWsBytes);
}
