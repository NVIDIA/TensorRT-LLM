/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "tensorrt_llm/kernels/moe/sm103LowM/sm103DraftMoe.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <optional>
#include <torch/library.h>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{
namespace draft = kernels::sm103DraftMoe;
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;

bool aligned(Tensor const& x, int bytes)
{
    return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0;
}

bool matches(Tensor const& x, at::Device device, at::ScalarType type, at::IntArrayRef shape, int alignment = 1)
{
    return x.device() == device && x.scalar_type() == type && x.sizes() == shape && x.is_contiguous()
        && aligned(x, alignment);
}

bool matrix(Tensor const& x, at::Device device, at::ScalarType type, int64_t rows, int64_t cols)
{
    return x.device() == device && x.scalar_type() == type && x.dim() == 2 && x.size(0) == rows && x.size(1) >= cols
        && x.stride(1) == 1 && x.stride(0) >= x.size(1);
}

std::tuple<Tensor, Tensor, Tensor> draftMoe(Tensor const& x, Tensor const& scales, Tensor const& w1, Tensor const& s1,
    Tensor const& w2, Tensor const& s2, OptionalTensor const& clamp, Tensor const& ids, Tensor const& weights,
    int64_t offset, int64_t local, OptionalTensor const& table)
{
    TORCH_CHECK_NOT_IMPLEMENTED(x.is_cuda(), "Draft MoE requires CUDA");
    auto const* props = at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK_NOT_IMPLEMENTED(props->major == 10 && props->minor == 3 && x.dim() == 2 && local >= 1
            && local <= draft::kExperts && offset >= 0 && offset <= draft::kExperts - local,
        "SM103 draft MoE requires a 2D input and a valid local expert range");
    auto const dev = x.device();
    auto const rows = x.size(0);
    TORCH_CHECK_NOT_IMPLEMENTED(rows >= 1 && rows <= draft::kMaxRows
            && matches(x, dev, at::kFloat8_e4m3fn, {rows, draft::kHDim}, 16)
            && matches(scales, dev, at::kByte, {rows * (draft::kHDim / 32)}, 4)
            && matches(w1, dev, at::kByte, {local, 2 * draft::kIPad, draft::kHDim / 2}, 32)
            && matches(s1, dev, at::kByte, {local, 2 * draft::kIPad, (draft::kHDim / 32)}, 16)
            && matches(w2, dev, at::kByte, {local, draft::kHDim, draft::kIPad / 2}, 32)
            && matches(s2, dev, at::kByte, {local, draft::kHDim, draft::kIPad / 32}, 16)
            && (!clamp || matches(*clamp, dev, at::kFloat, {local}))
            && matches(ids, dev, at::kInt, {rows, draft::kTopK})
            && matches(weights, dev, at::kBFloat16, {rows, draft::kTopK}),
        "Unsupported SM103 draft MoE input layout or alignment");
    int64_t const routes = rows * draft::kTopK;
    int64_t const used = std::min(local, routes);
    int64_t const capacity = used + (routes - used) / draft::kTileRows;
    TORCH_CHECK_NOT_IMPLEMENTED(!table
            || (rows <= draft::kTileRows
                && matrix(*table, dev, at::kInt, 5, std::max(routes, capacity * draft::kTileRows))
                && table->is_contiguous()),
        "Unsupported SM103 draft MoE routing table");
    c10::cuda::CUDAGuard const guard(dev);
    // Graph-private allocations keep the workspace alive across replay and isolate concurrent streams.
    auto const scratch = at::empty({capacity * draft::kTileRows, draft::kIPad + draft::kIPad / 32}, s1.options());
    auto const output = at::empty({capacity * draft::kTileRows, draft::kHDim}, weights.options());
    auto const permutation = at::empty({table ? 0 : rows, table ? draft::kTileRows : draft::kTopK}, ids.options());
    auto const emptyWeights = at::empty({0, draft::kTopK}, weights.options());
    auto const routing = table ? *table : at::empty({capacity * (draft::kTileRows + 2) + 1}, ids.options());
    auto* tokens = routing.data_ptr<int>() + (table ? table->stride(0) : 0);
    auto* experts = tokens + (table ? table->stride(0) : capacity * draft::kTileRows);
    auto* limits = experts + (table ? table->stride(0) : capacity);
    auto* count = limits + (table ? table->stride(0) : capacity);
    draft::Draft const p{
        .x = static_cast<uint8_t const*>(x.data_ptr()),
        .xScale = scales.data_ptr<uint8_t>(),
        .fc1 = w1.data_ptr<uint8_t>(),
        .fc1Scale = s1.data_ptr<uint8_t>(),
        .fc2 = w2.data_ptr<uint8_t>(),
        .fc2Scale = s2.data_ptr<uint8_t>(),
        .clamp = clamp ? clamp->data_ptr<float>() : nullptr,
        .ids = ids.data_ptr<int>(),
        .permutation = table ? nullptr : permutation.data_ptr<int>(),
        .rowToToken = tokens,
        .experts = experts,
        .limits = limits,
        .count = count,
        .intermediate = scratch.data_ptr<uint8_t>(),
        .intermediateScale = scratch.data_ptr<uint8_t>() + capacity * draft::kTileRows * draft::kIPad,
        .output = output.data_ptr(),
        .rows = static_cast<int>(rows),
        .offset = static_cast<int>(offset),
        .local = static_cast<int>(local),
        .capacity = static_cast<int>(capacity),
        .device = x.get_device(),
        .smCount = props->multiProcessorCount,
    };
    C10_CUDA_CHECK(draft::draftMoe(p, at::cuda::getCurrentCUDAStream()));
    return {output, emptyWeights, permutation};
}
} // namespace
} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "dsv4_draft_moe_sm103(Tensor x, Tensor scales, Tensor w1, Tensor s1, Tensor w2, Tensor s2, Tensor? clamp, "
        "Tensor ids, Tensor weights, int offset, int local, Tensor? table) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("dsv4_draft_moe_sm103", &tensorrt_llm::torch_ext::draftMoe);
}
