/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <optional>
#include <torch/extension.h>

#include "tensorrt_llm/common/config.h"

namespace th = torch;

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
th::Tensor& cublas_mm_out(
    th::Tensor const& mat_a, th::Tensor const& mat_b, std::optional<at::Tensor> const& bias, th::Tensor& out);

th::Tensor cublas_mm(th::Tensor const& mat_a, th::Tensor const& mat_b, std::optional<at::Tensor> const& bias,
    std::optional<c10::ScalarType> out_dtype, int64_t output_buffer_kind = 0,
    c10::optional<torch::List<int64_t>> group = c10::nullopt);

th::Tensor cublas_mm_tactic(th::Tensor const& mat_a, th::Tensor const& mat_b, std::optional<at::Tensor> const& bias,
    std::optional<c10::ScalarType> out_dtype, int64_t output_buffer_kind, c10::optional<torch::List<int64_t>> group,
    int64_t tactic);

int64_t cublas_mm_num_tactics(th::Tensor const& mat_a, th::Tensor const& mat_b, std::optional<at::Tensor> const& bias);

th::Tensor cublas_scaled_mm(th::Tensor const& mat_a, th::Tensor const& mat_b, th::Tensor const& scale_a,
    th::Tensor const& scale_b, std::optional<at::Tensor> const& bias, std::optional<c10::ScalarType> out_dtype,
    int64_t output_buffer_kind = 0, c10::optional<torch::List<int64_t>> group = c10::nullopt, int64_t epilogue = 0,
    std::optional<at::Tensor> const& d_scale = std::nullopt);

th::Tensor& cublas_scaled_mm_out(th::Tensor const& mat_a, th::Tensor const& mat_b, th::Tensor const& scale_a,
    th::Tensor const& scale_b, std::optional<at::Tensor> const& bias, th::Tensor& out, int64_t epilogue = 0,
    std::optional<at::Tensor> const& d_scale = std::nullopt);
} // namespace torch_ext

TRTLLM_NAMESPACE_END
