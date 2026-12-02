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

#include "minimax_m3/csrc/m3/sm107/swigluOai.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! The dense MLP's swigluoai activation (see kernels/minimaxM3Sm107/swigluOai.h): x bf16 [rows, 2d] -> out bf16
//! [rows, d], PDL-launched with an early release when `pdl`.
template <int kTp>
void minimaxM3Sm107SwigluOai(torch::Tensor const& x, torch::Tensor& out, bool pdl)
{
    constexpr char const* kOpName = kTp == 2 ? "minimax_m3_sm107_tp2_swiglu_oai"
        : kTp == 4                           ? "minimax_m3_sm107_tp4_swiglu_oai"
                                             : "minimax_m3_sm107_tp8_swiglu_oai";
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(), kOpName,
        ": x must be a contiguous 2-D bfloat16 CUDA tensor");
    int64_t const rows = x.size(0);
    int64_t const d = x.size(1) / 2;
    TORCH_CHECK(x.size(1) % 4 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0, kOpName,
        ": x rows must be 4-byte aligned with an even half width");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.dim() == 2 && out.is_contiguous()
            && out.size(0) == rows && out.size(1) == d && reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0,
        kOpName, ": out must be a contiguous, 4-byte aligned bfloat16 [rows, d]");
    if (rows == 0)
    {
        return;
    }
    c10::cuda::CUDAGuard const deviceGuard{x.device()};
    auto const err = TRTLLM_MV2_NS::kernels::minimaxM3Sm107::invokeSwigluOai(
        reinterpret_cast<uint32_t const*>(x.data_ptr()), reinterpret_cast<uint32_t*>(out.data_ptr()), rows, d / 2, pdl,
        at::cuda::getCurrentCUDAStream(x.get_device()));
    TORCH_CHECK(err == cudaSuccess, kOpName, " launch failed: ", cudaGetErrorString(err));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m3_sm107_tp2_swiglu_oai(Tensor x, Tensor(a!) out, bool pdl) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m3_sm107_tp2_swiglu_oai", &TRTLLM_MV2_NS::torch_ext::minimaxM3Sm107SwigluOai<2>);
}

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m3_sm107_tp4_swiglu_oai(Tensor x, Tensor(a!) out, bool pdl) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m3_sm107_tp4_swiglu_oai", &TRTLLM_MV2_NS::torch_ext::minimaxM3Sm107SwigluOai<4>);
}

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m3_sm107_tp8_swiglu_oai(Tensor x, Tensor(a!) out, bool pdl) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m3_sm107_tp8_swiglu_oai", &TRTLLM_MV2_NS::torch_ext::minimaxM3Sm107SwigluOai<8>);
}
