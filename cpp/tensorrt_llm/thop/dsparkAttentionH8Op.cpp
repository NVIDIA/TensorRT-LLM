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

#include "tensorrt_llm/kernels/dsparkAttentionH8/dsparkAttentionH8.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <optional>
#include <torch/library.h>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{

namespace h8 = kernels::dsparkAttentionH8;
constexpr int kCopyAlignment = 16;

bool supportsMetadata(at::Tensor const& q, at::Tensor const& draftKv, at::Tensor const& pages, at::Tensor const& tables,
    at::Tensor const& positions, at::Tensor const& validLengths, at::Tensor const& capacities, at::Tensor const& sink,
    at::Tensor const& freqs, double scale)
{
    if (q.dim() != 4 || q.size(2) != h8::kHeads || q.size(3) != h8::kHeadDim || h8::clusterSizeForBatch(q.size(0)) == 0
        || q.size(1) < 1 || q.size(1) > h8::kDraftStorage || !std::isfinite(scale))
    {
        return false;
    }

    auto const device = q.device();
    auto const batch = q.size(0);
    auto const block = q.size(1);
    auto matches = [&](at::Tensor const& tensor, at::ScalarType dtype, at::IntArrayRef shape)
    { return tensor.device() == device && tensor.scalar_type() == dtype && tensor.sizes() == shape; };
    auto metadata
        = [&](at::Tensor const& tensor) { return matches(tensor, at::kLong, {batch}) && tensor.is_contiguous(); };

    return q.scalar_type() == at::kBFloat16 && q.is_contiguous()
        && matches(draftKv, at::kBFloat16, {batch, h8::kDraftStorage, h8::kHeadDim}) && draftKv.is_contiguous()
        && pages.device() == device && pages.scalar_type() == at::kBFloat16 && pages.dim() == 3
        && pages.size(2) == h8::kHeadDim && pages.size(1) >= 16 && pages.size(1) <= 256
        && (pages.size(1) & (pages.size(1) - 1)) == 0 && pages.stride(2) == 1 && pages.stride(1) == h8::kHeadDim
        && pages.stride(0) > 0 && pages.stride(0) % (kCopyAlignment / sizeof(uint16_t)) == 0
        && tables.device() == device && tables.scalar_type() == at::kInt && tables.dim() == 2 && tables.size(0) == batch
        && tables.stride(1) == 1 && metadata(positions) && metadata(validLengths) && metadata(capacities)
        && matches(sink, at::kFloat, {h8::kHeads}) && sink.is_contiguous()
        && matches(freqs, at::kFloat, {batch, block, h8::kRopeDim / 2, 2}) && freqs.is_contiguous();
}

//! Use the native kernel only for the SM103 BF16 layout. The caller owns the fallback.
std::optional<at::Tensor> tryDsparkAttentionH8(at::Tensor const& q, at::Tensor const& draftKv, at::Tensor const& pages,
    at::Tensor const& tables, at::Tensor const& positions, at::Tensor const& validLengths, at::Tensor const& capacities,
    at::Tensor const& sink, at::Tensor const& freqs, double scale, bool pdl, bool earlyRelease)
{
    if (!q.is_cuda()
        || !supportsMetadata(q, draftKv, pages, tables, positions, validLengths, capacities, sink, freqs, scale))
    {
        return std::nullopt;
    }
    auto const device = q.device();
    auto const* props = at::cuda::getDeviceProperties(device.index());
    // The kernel launches one CTA cluster per draft token along grid.y.
    auto const batch = q.size(0);
    auto const block = q.size(1);
    auto const* qPtr = static_cast<uint16_t const*>(q.data_ptr());
    auto const* draftPtr = static_cast<uint16_t const*>(draftKv.data_ptr());
    auto const* pagesPtr = static_cast<uint16_t const*>(pages.data_ptr());
    auto aligned = [](void const* ptr) { return reinterpret_cast<uintptr_t>(ptr) % kCopyAlignment == 0; };
    if (props->major != 10 || props->minor != 3 || batch > props->maxGridSize[1] / block || !aligned(qPtr)
        || !aligned(draftPtr) || !aligned(pagesPtr))
    {
        return std::nullopt;
    }

    c10::cuda::CUDAGuard const guard(device);
    auto output = at::empty_like(q);
    constexpr double kLog2e = 1.4426950408889634;
    h8::Params const params{
        .q = qPtr,
        .draftKv = draftPtr,
        .kvPages = pagesPtr,
        .blockTables = tables.data_ptr<int32_t>(),
        .positions = positions.data_ptr<int64_t>(),
        .validLengths = validLengths.data_ptr<int64_t>(),
        .capacities = capacities.data_ptr<int64_t>(),
        .attnSink = sink.data_ptr<float>(),
        .inverseRopeFreqs = freqs.data_ptr<float>(),
        .out = static_cast<uint16_t*>(output.data_ptr()),
        .pageStride = pages.stride(0),
        .tableStride = tables.stride(0),
        .pageCount = pages.size(0),
        .tableCols = tables.size(1),
        .batch = static_cast<int>(batch),
        .blockSize = static_cast<int>(block),
        .pageSize = static_cast<int>(pages.size(1)),
        .scaleLog2 = static_cast<float>(scale * kLog2e),
        .usePdl = pdl,
        .releaseEarly = pdl && earlyRelease,
    };
    C10_CUDA_CHECK(h8::launch(params, at::cuda::getCurrentCUDAStream(device.index())));
    return output;
}

std::optional<at::Tensor> dsparkAttentionH8Meta(at::Tensor const& q, at::Tensor const& draftKv, at::Tensor const& pages,
    at::Tensor const& tables, at::Tensor const& positions, at::Tensor const& validLengths, at::Tensor const& capacities,
    at::Tensor const& sink, at::Tensor const& freqs, double scale, bool /*pdl*/, bool /*earlyRelease*/)
{
    // CUDA hardware and address checks are deferred to the real launch.
    if (!supportsMetadata(q, draftKv, pages, tables, positions, validLengths, capacities, sink, freqs, scale))
    {
        return std::nullopt;
    }
    return at::empty_like(q);
}

} // namespace
} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "try_dspark_attention_h8_sm103(Tensor q, Tensor draft_kv, Tensor pages, Tensor tables, Tensor positions, "
        "Tensor valid_lengths, Tensor capacities, Tensor sink, Tensor freqs, float scale, bool pdl, "
        "bool early_release=False) -> Tensor?");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("try_dspark_attention_h8_sm103", &tensorrt_llm::torch_ext::tryDsparkAttentionH8);
}

TORCH_LIBRARY_IMPL(trtllm, Meta, m)
{
    m.impl("try_dspark_attention_h8_sm103", &tensorrt_llm::torch_ext::dsparkAttentionH8Meta);
}
