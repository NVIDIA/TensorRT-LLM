/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace
{
constexpr int kHeadDim = 128;
constexpr int kThreads = 256;

//! Each block appends one packed token. Only the last token of a finished prompt or decode request emits a query.
template <typename Pack>
__global__ void appendKvSelectLastKernel(Pack const* qkv, Pack const* residual, Pack* pool, int32_t const* offsets,
    int32_t const* seqLens, int32_t const* kvLens, Pack* query, Pack* keptResidual, int64_t batch, int64_t unfinished,
    int64_t queryWidth, int64_t hiddenWidth, int64_t kvHeads, int blockSize, int64_t maxBlocks, int64_t pages)
{
    constexpr int kHeadPacks = kHeadDim * sizeof(uint16_t) / sizeof(Pack);
    int const token = blockIdx.x;
    int const lane = threadIdx.x;

    // Find the request in the packed batch. The short length vector is common to all threads.
    int64_t row = 0;
    int64_t end = seqLens[0];
    while (token >= end && row + 1 < batch)
    {
        ++row;
        end += seqLens[row];
    }
    // KV lengths include this step. The last token goes to kvLens[row] - 1.
    int64_t const position = kvLens[row] - (end - token);
    CUDA_KERNEL_ASSERT(token < end && position >= 0);
    int const block = static_cast<int>(position) / blockSize;
    int const slot = static_cast<int>(position) % blockSize;
    CUDA_KERNEL_ASSERT(block < maxBlocks);
    int64_t const index = row * 2 * maxBlocks + block;
    int32_t const key = offsets[index];
    // Each HND page consists of two consecutive planes in the attention block table.
    CUDA_KERNEL_ASSERT(key >= 0 && key % 2 == 0 && key / 2 < pages && offsets[index + maxBlocks] == key + 1);
    int64_t const kvWidth = 2 * kvHeads * kHeadPacks;
    auto const* input = qkv + token * (queryWidth + kvWidth);
    auto* page = pool + static_cast<int64_t>(key) * kvHeads * blockSize * kHeadPacks;
    for (int64_t i = lane; i < kvWidth; i += kThreads)
    {
        int64_t const head = i / kHeadPacks;
        page[(head * blockSize + slot) * kHeadPacks + i % kHeadPacks] = input[queryWidth + i];
    }
    if (row >= unfinished && token == end - 1)
    {
        int64_t const outRow = row - unfinished;
        for (int64_t i = lane; i < queryWidth; i += kThreads)
        {
            query[outRow * queryWidth + i] = input[i];
        }
        for (int64_t i = lane; i < hiddenWidth; i += kThreads)
        {
            keptResidual[outRow * hiddenWidth + i] = residual[token * hiddenWidth + i];
        }
    }
}

//! Append BF16 K/V to a dense HND pool and select the last queries and residuals after the unfinished prefix.
std::tuple<at::Tensor, at::Tensor> appendKvSelectLast(at::Tensor const& qkv, at::Tensor const& residual,
    at::Tensor& pool, at::Tensor const& offsets, at::Tensor const& seqLens, at::Tensor const& kvLens,
    int64_t unfinished)
{
    TORCH_CHECK(qkv.is_cuda(), "Expected CUDA inputs");
    for (auto const* tensor : {&qkv, &residual, &offsets, &seqLens, &kvLens})
    {
        TORCH_CHECK(
            tensor->device() == qkv.device() && tensor->is_contiguous(), "Expected contiguous inputs on one GPU");
    }
    TORCH_CHECK(pool.device() == qkv.device() && pool.is_contiguous(), "Expected a contiguous pool on the input GPU");
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16
            && pool.scalar_type() == at::kBFloat16,
        "Expected BF16 QKV, residual and pool");
    TORCH_CHECK(
        offsets.scalar_type() == at::kInt && seqLens.scalar_type() == at::kInt && kvLens.scalar_type() == at::kInt,
        "Expected int32 page offsets and lengths");
    TORCH_CHECK(pool.dim() == 5 && pool.size(1) == 2 && pool.size(4) == kHeadDim && pool.numel() > 0
            && pool.size(3) <= std::numeric_limits<int>::max(),
        "Expected [pages, 2, kv_heads, block_size, 128] pool");
    int64_t const batch = seqLens.numel();
    TORCH_CHECK(seqLens.dim() == 1 && kvLens.dim() == 1 && kvLens.numel() == batch && batch > 0 && unfinished >= 0
            && unfinished <= batch,
        "Invalid batch lengths or unfinished prefix");
    TORCH_CHECK(offsets.dim() == 3 && offsets.size(0) == batch && offsets.size(1) == 2 && offsets.size(2) > 0,
        "Expected [batch, 2, max_blocks] offsets");
    TORCH_CHECK(qkv.dim() == 2 && residual.dim() == 2 && qkv.size(0) == residual.size(0) && residual.size(1) > 0
            && qkv.size(0) >= batch && qkv.size(0) <= std::numeric_limits<int>::max(),
        "Invalid packed token dimensions");
    int64_t const width = qkv.size(1) - 2 * pool.size(2) * kHeadDim;
    TORCH_CHECK(width > 0 && width % kHeadDim == 0, "Expected fused QKV with 128 elements per head");

    c10::cuda::CUDAGuard const guard(qkv.device());
    auto query = at::empty({batch - unfinished, width}, qkv.options());
    auto keptResidual = at::empty({batch - unfinished, residual.size(1)}, residual.options());
    auto const launch = [&]<typename Pack>()
    {
        constexpr int kElements = sizeof(Pack) / sizeof(uint16_t);
        appendKvSelectLastKernel<Pack>
            <<<static_cast<int>(qkv.size(0)), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
                static_cast<Pack const*>(qkv.data_ptr()), static_cast<Pack const*>(residual.data_ptr()),
                static_cast<Pack*>(pool.data_ptr()), offsets.data_ptr<int32_t>(), seqLens.data_ptr<int32_t>(),
                kvLens.data_ptr<int32_t>(), static_cast<Pack*>(query.data_ptr()),
                static_cast<Pack*>(keptResidual.data_ptr()), batch, unfinished, width / kElements,
                residual.size(1) / kElements, pool.size(2), static_cast<int>(pool.size(3)), offsets.size(2),
                pool.size(0));
    };
    auto const aligned
        = [](at::Tensor const& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignof(uint4) == 0; };
    if (aligned(qkv) && aligned(pool) && aligned(residual)
        && residual.size(1) % (sizeof(uint4) / sizeof(uint16_t)) == 0)
    {
        launch.operator()<uint4>();
    }
    else
    {
        launch.operator()<uint16_t>();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {query, keptResidual};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "append_kv_select_last(Tensor qkv, Tensor residual, Tensor(a!) pool, Tensor offsets, Tensor seq_lens, "
        "Tensor kv_lens, int unfinished) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("append_kv_select_last", &appendKvSelectLast);
}
