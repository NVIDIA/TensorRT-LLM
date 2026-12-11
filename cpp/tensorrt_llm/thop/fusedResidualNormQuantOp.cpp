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

#include "tensorrt_llm/kernels/fusedResidualNormQuantKernel.h"
#include "tensorrt_llm/thop/thUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace tk = tensorrt_llm::kernels;

void checkContiguousAligned(torch::Tensor const& t, char const* name, c10::Device device)
{
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
    TORCH_CHECK(t.device() == device, name, " must be on the device of x");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
}

// fp32 tensor of `rows` x hidden elements (rows = 1 for per-channel tensors).
float const* fp32Rows(
    c10::optional<torch::Tensor> const& t, int64_t rows, int64_t hidden, char const* name, c10::Device device)
{
    if (!t.has_value())
    {
        return nullptr;
    }
    TORCH_CHECK(t->scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t->numel() == rows * hidden, name, " must have ", rows * hidden, " elements, got ", t->numel());
    checkContiguousAligned(*t, name, device);
    return t->data_ptr<float>();
}

} // namespace

// Gated residual update and LayerNorm / AdaLN + static FP8 quantization of each row of x [rows, hidden].
// mode 0: x_out = x + gate * (y + y_bias), no normalized output.
// mode 1: LayerNorm(x_out or x) with affine weight / bias [hidden], quantized with inv_out_scale.
// mode 2: LayerNorm(x_out or x) * (1 + weight[b]) + bias[b] with weight / bias [batch, hidden].
// mode 3: RMSNorm, weight * bf16((x_out or x) * rsqrt(mean(x^2) + eps)) rounded to bf16, with weight [hidden]
//   holding bf16 values in fp32 and no bias.
// gate is [batch, hidden]; batch b covers rows [b * rows_per_batch, (b + 1) * rows_per_batch).
// Returns (x_out, normed); x_out is empty without y and normed is empty in mode 0.
std::tuple<torch::Tensor, torch::Tensor> fused_residual_norm_quant(torch::Tensor const& x,
    c10::optional<torch::Tensor> const& y, c10::optional<torch::Tensor> const& y_bias,
    c10::optional<torch::Tensor> const& gate, int64_t mode, c10::optional<torch::Tensor> const& weight,
    c10::optional<torch::Tensor> const& bias, c10::SymInt rows_per_batch_sym, double eps,
    c10::optional<torch::Tensor> const& inv_out_scale)
{
    int64_t const rows_per_batch = rows_per_batch_sym.guard_int(__FILE__, __LINE__);
    TORCH_CHECK(mode >= 0 && mode <= 3, "fused_residual_norm_quant: mode must be 0, 1, 2 or 3");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    checkContiguousAligned(x, "x", x.device());
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "fused_residual_norm_quant: x must have a non-empty last dimension");
    int64_t const hidden = x.size(-1);
    int64_t const rows = x.numel() / hidden;
    TORCH_CHECK(
        hidden <= std::numeric_limits<int>::max() && tk::residualNormQuantSupportsHidden(static_cast<int>(hidden)),
        "fused_residual_norm_quant: unsupported hidden size ", hidden);
    TORCH_CHECK(rows_per_batch > 0 && rows % rows_per_batch == 0, "rows_per_batch (", rows_per_batch,
        ") must evenly divide the rows (", rows, ")");
    int64_t const batch = rows / rows_per_batch;
    bool const normalizes = mode != 0;
    TORCH_CHECK(y.has_value() || normalizes, "fused_residual_norm_quant: mode 0 needs y");
    TORCH_CHECK(!y_bias.has_value() || y.has_value(), "y_bias needs y");
    TORCH_CHECK(!gate.has_value() || y.has_value(), "gate needs y");

    c10::cuda::CUDAGuard const deviceGuard(x.device());
    tk::ResidualNormQuantParams p;
    p.x = x.data_ptr();
    if (y.has_value())
    {
        TORCH_CHECK(
            y->scalar_type() == torch::kBFloat16 && y->sizes() == x.sizes(), "y must be bfloat16 shaped like x");
        checkContiguousAligned(*y, "y", x.device());
        p.y = y->data_ptr();
    }
    if (y_bias.has_value())
    {
        TORCH_CHECK(
            y_bias->scalar_type() == torch::kBFloat16 && y_bias->numel() == hidden, "y_bias must be bfloat16 [hidden]");
        checkContiguousAligned(*y_bias, "y_bias", x.device());
        p.yBias = y_bias->data_ptr();
    }
    p.gate = fp32Rows(gate, batch, hidden, "gate", x.device());
    int64_t const modRows = mode == 2 ? batch : 1;
    if (normalizes)
    {
        bool const rms = mode == 3;
        TORCH_CHECK(weight.has_value() && inv_out_scale.has_value() && bias.has_value() != rms,
            "modes 1 and 2 need weight, bias and inv_out_scale; mode 3 needs weight and inv_out_scale and no bias");
        p.weight = fp32Rows(weight, modRows, hidden, "weight", x.device());
        p.bias = fp32Rows(bias, modRows, hidden, "bias", x.device());
        TORCH_CHECK(inv_out_scale->scalar_type() == torch::kFloat32 && inv_out_scale->numel() == 1,
            "inv_out_scale must be float32 [1]");
        TORCH_CHECK(inv_out_scale->is_cuda() && inv_out_scale->device() == x.device(),
            "inv_out_scale must be a CUDA tensor on the device of x");
        p.invOutScale = inv_out_scale->data_ptr<float>();
    }

    auto x_out = y.has_value() ? torch::empty_like(x) : x.new_empty({0});
    auto normed = normalizes ? torch::empty(x.sizes(), x.options().dtype(torch::kFloat8_e4m3fn))
                             : x.new_empty({0}, x.options().dtype(torch::kFloat8_e4m3fn));
    p.xOut = y.has_value() ? x_out.data_ptr() : nullptr;
    p.normed = normalizes ? normed.data_ptr() : nullptr;
    p.rows = rows;
    p.hidden = static_cast<int>(hidden);
    p.rowsPerBatch = rows_per_batch;
    p.eps = static_cast<float>(eps);
    p.mode = static_cast<tk::ResidualNormMode>(mode);
    tk::launchResidualNormQuant(p, at::cuda::getCurrentCUDAStream(x.get_device()));
    return {x_out, normed};
}

bool fused_residual_norm_quant_supported(int64_t hidden)
{
    return hidden > 0 && hidden <= std::numeric_limits<int>::max()
        && tk::residualNormQuantSupportsHidden(static_cast<int>(hidden));
}

// AdaLN modulation of x [rows, hidden] (bf16) with scale / shift [batch, hidden] (fp32):
// bf16(x * (1 + scale[b]) + shift[b]), each operation rounded like the eager ops, where batch b
// covers rows [b * rows_per_batch, (b + 1) * rows_per_batch).
torch::Tensor dit_ada_modulate(
    torch::Tensor const& x, torch::Tensor const& scale, torch::Tensor const& shift, c10::SymInt rows_per_batch_sym)
{
    int64_t const rows_per_batch = rows_per_batch_sym.guard_int(__FILE__, __LINE__);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(x.dim() >= 1, "dit_ada_modulate: x must have a hidden dimension");
    checkContiguousAligned(x, "x", x.device());
    int64_t const hidden = x.size(-1);
    TORCH_CHECK(hidden > 0 && hidden % 8 == 0 && hidden <= std::numeric_limits<int>::max(),
        "dit_ada_modulate: hidden (", hidden, ") must be a multiple of 8 that fits in int");
    int64_t const rows = x.numel() / hidden;
    TORCH_CHECK(rows_per_batch > 0 && rows % rows_per_batch == 0, "rows_per_batch (", rows_per_batch,
        ") must evenly divide the rows (", rows, ")");
    int64_t const batch = rows / rows_per_batch;
    if (rows == 0)
    {
        // No rows to modulate: the batch count is unknown, so check each tensor's type and layout only.
        TORCH_CHECK(scale.numel() % hidden == 0 && shift.numel() % hidden == 0,
            "dit_ada_modulate: scale and shift must hold whole rows of ", hidden, " elements");
        fp32Rows(scale, scale.numel() / hidden, hidden, "scale", x.device());
        fp32Rows(shift, shift.numel() / hidden, hidden, "shift", x.device());
        return torch::empty_like(x);
    }

    c10::cuda::CUDAGuard const deviceGuard(x.device());
    tk::AdaModulateParams p;
    p.x = x.data_ptr();
    p.scale = fp32Rows(scale, batch, hidden, "scale", x.device());
    p.shift = fp32Rows(shift, batch, hidden, "shift", x.device());
    auto out = torch::empty_like(x);
    p.out = out.data_ptr();
    p.rows = rows;
    p.hidden = static_cast<int>(hidden);
    p.rowsPerBatch = rows_per_batch;
    tk::launchAdaModulate(p, at::cuda::getCurrentCUDAStream(x.get_device()));
    return out;
}

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "fused_residual_norm_quant(Tensor x, Tensor? y, Tensor? y_bias, Tensor? gate, int mode, Tensor? weight, "
        "Tensor? bias, SymInt rows_per_batch, float eps, Tensor? inv_out_scale) -> (Tensor, Tensor)");
    m.def("fused_residual_norm_quant_supported(int hidden) -> bool");
    m.def("dit_ada_modulate(Tensor x, Tensor scale, Tensor shift, SymInt rows_per_batch) -> Tensor");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("fused_residual_norm_quant", &tensorrt_llm::torch_ext::fused_residual_norm_quant);
    m.impl("dit_ada_modulate", &tensorrt_llm::torch_ext::dit_ada_modulate);
}

// No tensor arguments, so dispatch cannot pick a backend from the inputs.
TORCH_LIBRARY_IMPL(trtllm, CompositeExplicitAutograd, m)
{
    m.impl("fused_residual_norm_quant_supported", &tensorrt_llm::torch_ext::fused_residual_norm_quant_supported);
}
