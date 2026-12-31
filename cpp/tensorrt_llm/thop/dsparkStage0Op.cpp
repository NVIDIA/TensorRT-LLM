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

#include "tensorrt_llm/kernels/dsparkStage0/dsparkStage0.h"
#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace tensorrt_llm::torch_ext
{
namespace
{

std::vector<at::Tensor> dsparkStage0(at::Tensor const& bonus, at::Tensor const& start, at::Tensor const& embedding,
    at::Tensor const& frequencies, at::Tensor const& queryNope, at::Tensor const& queryRope, at::Tensor const& kvNope,
    at::Tensor const& kvRope, std::optional<at::Tensor> const& coefficients, int64_t block, int64_t hc, int64_t noise,
    at::IntArrayRef modes, bool pdl)
{
    auto const verify = [&bonus](at::Tensor const& t, at::ScalarType dtype)
    {
        TORCH_CHECK(t.is_cuda() && t.device() == bonus.device() && t.is_contiguous() && t.scalar_type() == dtype,
            "DSpark stage-0 operands must be contiguous CUDA tensors of the expected dtype on the same device");
    };
    verify(bonus, at::kLong);
    verify(start, at::kLong);
    verify(embedding, at::kBFloat16);
    verify(frequencies, at::kFloat);
    verify(queryNope, at::kBFloat16);
    verify(queryRope, at::kFloat);
    verify(kvNope, at::kBFloat16);
    verify(kvRope, at::kFloat);
    TORCH_CHECK(bonus.sizes() == at::IntArrayRef{1} && start.sizes() == bonus.sizes(),
        "DSpark stage-0 requires a single decode request");
    TORCH_CHECK(embedding.dim() == 2 && embedding.size(0) > 0 && embedding.size(1) > 0 && embedding.size(1) <= 32768
            && embedding.size(1) % 8 == 0 && reinterpret_cast<uintptr_t>(embedding.const_data_ptr()) % 16 == 0
            && frequencies.dim() == 2 && frequencies.size(0) > block && frequencies.size(1) > 0
            && frequencies.size(1) <= 128 && frequencies.size(1) % 2 == 0,
        "Unsupported DSpark stage-0 embedding or frequency layout");
    TORCH_CHECK(block > 0 && block <= kernels::kDSparkStage0Storage && hc > 0 && hc <= 32,
        "Unsupported DSpark stage-0 block size or residual stream count");
    TORCH_CHECK(
        modes.size() == 4 && std::all_of(modes.begin(), modes.end(), [](int64_t m) { return 0 <= m && m <= 2; }),
        "Expected four DSpark stage-0 RoPE contraction modes");

    auto const vocab = embedding.size(0);
    auto const hidden = embedding.size(1);
    auto const rope = frequencies.size(1);
    TORCH_CHECK(queryNope.dim() == 3, "Expected stage-0 query table [vocab + 1, heads, nope]");
    auto const heads = queryNope.size(1);
    auto const nope = queryNope.size(2);
    auto const verifyShape = [](at::Tensor const& t, at::IntArrayRef shape)
    { TORCH_CHECK(t.sizes() == shape, "Invalid DSpark stage-0 table shape"); };
    TORCH_CHECK(heads > 0 && heads <= 256 && nope > 0 && nope + rope <= 1024, "Unsupported stage-0 query shape");
    verifyShape(queryNope, {vocab + 1, heads, nope});
    verifyShape(queryRope, {vocab + 1, heads, rope});
    verifyShape(kvNope, {vocab + 1, nope});
    verifyShape(kvRope, {vocab + 1, rope});
    if (coefficients)
    {
        verify(*coefficients, at::kFloat);
        verifyShape(*coefficients, {vocab + 1, hc * (hc + 2)});
    }
    c10::cuda::CUDAGuard const guard(bonus.device());
    auto const* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 10 && props->minor == 3, "DSpark stage-0 requires SM103");
    auto const f32 = frequencies.options();
    auto const bf16 = embedding.options();
    auto const headDim = nope + rope;
    auto ids = at::empty({1, block}, bonus.options());
    auto residual = at::empty({1, block, hc, hidden}, bf16);
    auto mainFrequencies = at::empty({1, 1, rope / 2, 2}, f32);
    auto blockFrequencies = at::empty({1, block, rope / 2, 2}, f32);
    auto mix = at::empty({1, block, hc, 1}, f32);
    auto query = at::empty({block, heads * headDim}, bf16);
    auto draftBlock = at::empty({1, kernels::kDSparkStage0Storage, headDim}, bf16);
    auto ropeTable = at::empty({block, 2, rope / 2}, f32);
    auto pre = at::empty({coefficients ? block : 0, hc, 1}, f32);
    auto post = at::empty_like(pre);
    auto combine = at::empty({coefficients ? block : 0, hc, hc}, f32);
    auto const readBf16
        = [](at::Tensor const& t) { return reinterpret_cast<__nv_bfloat16 const*>(t.const_data_ptr<at::BFloat16>()); };
    auto const writeBf16
        = [](at::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.mutable_data_ptr<at::BFloat16>()); };
    kernels::DSparkStage0Params const params{
        .bonus = bonus.const_data_ptr<int64_t>(),
        .startPos = start.const_data_ptr<int64_t>(),
        .embedding = readBf16(embedding),
        .frequencies = frequencies.const_data_ptr<float>(),
        .queryNope = readBf16(queryNope),
        .queryRope = queryRope.const_data_ptr<float>(),
        .kvNope = readBf16(kvNope),
        .kvRope = kvRope.const_data_ptr<float>(),
        .coefficients = coefficients ? coefficients->const_data_ptr<float>() : nullptr,
        .ids = ids.mutable_data_ptr<int64_t>(),
        .residual = writeBf16(residual),
        .mainFrequencies = mainFrequencies.mutable_data_ptr<float>(),
        .blockFrequencies = blockFrequencies.mutable_data_ptr<float>(),
        .mix = mix.mutable_data_ptr<float>(),
        .query = writeBf16(query),
        .draftBlock = writeBf16(draftBlock),
        .ropeTable = ropeTable.mutable_data_ptr<float>(),
        .pre = pre.mutable_data_ptr<float>(),
        .post = post.mutable_data_ptr<float>(),
        .combine = combine.mutable_data_ptr<float>(),
        .noise = noise,
        .vocab = vocab,
        .numPositions = frequencies.size(0),
        .hidden = static_cast<int>(hidden),
        .hc = static_cast<int>(hc),
        .block = static_cast<int>(block),
        .heads = static_cast<int>(heads),
        .nope = static_cast<int>(nope),
        .rope = static_cast<int>(rope),
        .queryRealMode = static_cast<int>(modes[0]),
        .queryImagMode = static_cast<int>(modes[1]),
        .kvRealMode = static_cast<int>(modes[2]),
        .kvImagMode = static_cast<int>(modes[3]),
    };
    auto const error = kernels::invokeDSparkStage0(params, pdl, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(error == cudaSuccess, "DSpark stage-0 CUDA launch failed: ", cudaGetErrorString(error));
    return {residual, ids, mainFrequencies, blockFrequencies, mix, query, draftBlock, ropeTable, pre, post, combine};
}

} // namespace
} // namespace tensorrt_llm::torch_ext

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("dspark_stage0_sm103_supported() -> bool", &tensorrt_llm::kernels::isDSparkStage0Compiled);
    m.def(
        "dspark_stage0_sm103(Tensor bonus, Tensor start, Tensor embedding, Tensor frequencies, Tensor query_nope, "
        "Tensor query_rope, Tensor kv_nope, Tensor kv_rope, Tensor? coefficients, int block, int hc, int noise, "
        "int[] modes, bool pdl) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("dspark_stage0_sm103", &tensorrt_llm::torch_ext::dsparkStage0);
}
