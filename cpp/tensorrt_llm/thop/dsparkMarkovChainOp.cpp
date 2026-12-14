/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "tensorrt_llm/kernels/dsparkMarkovChain.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/linear.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <optional>
#include <tuple>

namespace tensorrt_llm::torch_ext
{
namespace
{

namespace dspark = kernels::dspark;

std::tuple<at::Tensor, std::optional<at::Tensor>> dsparkMarkovChain(
    at::Tensor const& base, at::Tensor const& w2, at::Tensor const& w1, at::Tensor const& bonus, bool nextTokens)
{
    TORCH_CHECK(base.is_cuda() && base.dim() == 3 && base.size(0) == 1, "Expected one CUDA Markov logits row");
    auto const hops = base.size(1);
    auto const vocab = base.size(2);
    TORCH_CHECK(hops > 1 && hops <= dspark::kMaxHops, "Expected 2 to ", dspark::kMaxHops, " Markov hops, got ", hops);
    TORCH_CHECK(
        vocab >= dspark::kMinVocabulary && vocab <= dspark::kMaxVocabulary && vocab % dspark::kColumnsPerVector == 0,
        "Expected a Markov vocabulary from ", dspark::kMinVocabulary, " to ", dspark::kMaxVocabulary,
        " in multiples of ", dspark::kColumnsPerVector, ", got ", vocab);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(base.data_ptr()) % alignof(uint4) == 0, "Markov logits must be aligned");
    for (auto const& input : {base, w2, w1, bonus})
    {
        TORCH_CHECK(input.device() == base.device() && input.is_contiguous(), "Expected contiguous same-device inputs");
    }
    TORCH_CHECK(base.scalar_type() == at::kBFloat16 && w1.scalar_type() == at::kBFloat16
            && w2.scalar_type() == at::kBFloat16 && w1.sizes() == at::IntArrayRef({vocab, dspark::kMarkovWidth})
            && w2.sizes() == w1.sizes() && bonus.sizes() == at::IntArrayRef({1}) && bonus.scalar_type() == at::kLong,
        "Expected BF16 logits, BF16 [vocab, ", dspark::kMarkovWidth, "] Markov weights and one int64 anchor token");
    c10::cuda::CUDAGuard const guard(base.device());
    auto const* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 10 && props->minor == 3, "Expected an SM103 device");
    auto const stream = at::cuda::getCurrentCUDAStream();
    auto const latent = at::empty({1, dspark::kMarkovWidth}, base.options());
    auto const arrivals = at::empty({hops}, base.options().dtype(at::kInt));
    auto const candidates = at::empty(
        {(vocab + dspark::kColumnsPerBlock - 1) / dspark::kColumnsPerBlock}, base.options().dtype(at::kLong));
    auto const tokens = at::empty({1, hops}, base.options().dtype(at::kLong));
    std::optional<at::Tensor> next;
    int32_t* nextPtr = nullptr;
    if (nextTokens)
    {
        next = at::empty({1, hops + 1}, base.options().dtype(at::kInt));
        nextPtr = next->data_ptr<int32_t>();
    }

    auto const* basePtr = static_cast<__nv_bfloat16 const*>(base.const_data_ptr());
    auto const* embeddings = static_cast<__nv_bfloat16 const*>(w1.const_data_ptr());
    auto* latentPtr = static_cast<__nv_bfloat16*>(latent.mutable_data_ptr());
    auto* arrivalsPtr = arrivals.data_ptr<int>();
    auto* candidatePtr = static_cast<unsigned long long*>(candidates.mutable_data_ptr());
    auto* tokenPtr = tokens.data_ptr<int64_t>();
    dspark::initializeMarkovChain(
        embeddings, bonus.data_ptr<int64_t>(), vocab, hops, latentPtr, arrivalsPtr, nextPtr, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    for (int hop = 0; hop < hops; ++hop)
    {
        // Use the same BF16 projection as the unfused path, including its accumulation order.
        auto const bias = at::linear(latent, w2);
        TORCH_CHECK(bias.scalar_type() == at::kBFloat16, "Expected a BF16 Markov projection");
        dspark::launchMarkovHop(basePtr + hop * vocab, static_cast<__nv_bfloat16 const*>(bias.const_data_ptr()),
            embeddings, vocab, candidatePtr, arrivalsPtr + hop, tokenPtr + hop,
            /*nextToken=*/nextPtr == nullptr ? nullptr : nextPtr + hop + 1,
            /*nextLatent=*/hop + 1 < hops ? latentPtr : nullptr, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {tokens, next};
}

} // namespace
} // namespace tensorrt_llm::torch_ext

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "dspark_markov_chain_sm103(Tensor base, Tensor w2, Tensor w1, Tensor bonus, bool next_tokens) "
        "-> (Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("dspark_markov_chain_sm103", &tensorrt_llm::torch_ext::dsparkMarkovChain);
}
