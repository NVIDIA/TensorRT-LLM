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

// Attention over an existing paged HND cache. The staged FP8 entry requires a precompiled kernel by default.

#include "tensorrt_llm/kernels/multiHeadAttentionCommon.h"
#include "tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaMaskSelection.h"
#include "tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.h"
#include "tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaSoftmaxStatsToLse.h"
#include "tensorrt_llm/thop/thUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace tk = tensorrt_llm::kernels;

// The runner owns its loaded cubins and NVRTC cache. FP8 inputs produce BF16 outputs.
tk::TllmGenFmhaRunner& runnerFor(int device, tk::Data_type type)
{
    static std::mutex mutex;
    static std::map<std::pair<int, tk::Data_type>, std::unique_ptr<tk::TllmGenFmhaRunner>> runners;
    std::lock_guard<std::mutex> lock(mutex);
    auto& runner = runners[{device, type}];
    if (!runner)
    {
        auto const outputType = type == tk::DATA_TYPE_E4M3 ? tk::DATA_TYPE_BF16 : type;
        runner = std::make_unique<tk::TllmGenFmhaRunner>(type, type, type, outputType);
    }
    return *runner;
}

// The shape-independent part of the runner params: layout, mask, kernel type, head dims, page size and stage.
tk::TllmGenFmhaRunnerParams makeParams(int64_t headDim, int64_t tokensPerPage, int64_t headDimPerStageKv)
{
    tk::TllmGenFmhaRunnerParams p{};
    p.mQkvLayout = tk::QkvLayout::PagedKv;
    p.mKernelType = tk::FmhaKernelType::Context;
    p.mTileScheduler = tk::TileScheduler::Persistent;
    p.mHeadDimQk = static_cast<int>(headDim);
    p.mHeadDimV = static_cast<int>(headDim);
    p.mNumTokensPerPage = static_cast<int>(tokensPerPage);
    p.mHeadDimPerStageKv = static_cast<int>(headDimPerStageKv);
    return p;
}

// Page IDs refer to individual K and V planes in the physical pool.
bool runPagedContext(torch::Tensor const& q, torch::Tensor const& kv_pool, torch::Tensor const& block_tables,
    torch::Tensor const& seq_lens_kv, torch::Tensor const& cu_seqlens_q, torch::Tensor const& cu_seqlens_kv,
    torch::Tensor& out, torch::Tensor const& scale_bmm1, torch::Tensor const& scale_out, int64_t max_q_len,
    int64_t max_kv_len, int64_t head_dim_per_stage_kv, bool allow_nvrtc, bool causal, int64_t windowLeft,
    double qScaling, std::optional<torch::Tensor> const& lse)
{
    bool const fp8 = q.scalar_type() == c10::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(q.is_cuda() && (fp8 || q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16)
            && kv_pool.scalar_type() == q.scalar_type(),
        "fmha_paged_context: expected matching FP16, BF16 or E4M3 inputs");
    TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && q.numel() > 0,
        "fmha_paged_context: q must be a contiguous [T, H, D] tensor");
    TORCH_CHECK(kv_pool.dim() == 4 && kv_pool.size(0) > 0 && kv_pool.size(2) > 0 && kv_pool.is_contiguous()
            && kv_pool.size(3) == q.size(2),
        "fmha_paged_context: kv_pool must be a contiguous [pages, Hkv, tokens_per_page, D] tensor");
    // && short-circuits: the multiple check divides by the KV heads only once there are some.
    TORCH_CHECK(kv_pool.size(1) > 0 && q.size(1) % kv_pool.size(1) == 0,
        "fmha_paged_context: kv_pool must have KV heads and Q heads must be a multiple of them");
    TORCH_CHECK(
        out.scalar_type() == (fp8 ? at::kBFloat16 : q.scalar_type()) && out.is_contiguous() && out.numel() == q.numel(),
        "fmha_paged_context: out must be a contiguous tensor of the output dtype with q's element count");
    TORCH_CHECK(block_tables.scalar_type() == c10::ScalarType::Int && block_tables.dim() == 3
            && block_tables.size(1) == 2 && block_tables.is_contiguous(),
        "fmha_paged_context: block_tables must be a contiguous int32 [B, 2, max_pages] tensor");
    int64_t const batch = block_tables.size(0);
    TORCH_CHECK(batch > 0 && block_tables.size(2) > 0 && qScaling > 0 && std::isfinite(qScaling),
        "fmha_paged_context: invalid page table or query scaling");
    TORCH_CHECK(windowLeft >= -1 && windowLeft < INT_MAX && (causal || windowLeft == -1),
        "fmha_paged_context: only causal attention supports a left window");
    for (auto const* t : {&seq_lens_kv, &cu_seqlens_q, &cu_seqlens_kv})
    {
        TORCH_CHECK(t->scalar_type() == c10::ScalarType::Int && t->dim() == 1 && t->is_contiguous(),
            "fmha_paged_context: sequence lengths must be int32 vectors");
    }
    TORCH_CHECK(seq_lens_kv.numel() >= batch && cu_seqlens_q.numel() > batch && cu_seqlens_kv.numel() > batch,
        "fmha_paged_context: sequence length vectors are shorter than the batch");
    if (fp8)
    {
        TORCH_CHECK(scale_bmm1.defined() && scale_out.defined() && scale_bmm1.device() == q.device()
                && scale_out.device() == q.device() && scale_bmm1.scalar_type() == at::kFloat
                && scale_out.scalar_type() == at::kFloat && scale_bmm1.is_contiguous() && scale_bmm1.numel() >= 2
                && scale_out.numel() >= 1,
            "fmha_paged_context: invalid FP8 scales");
    }
    TORCH_CHECK(max_q_len > 0 && max_kv_len > 0 && max_q_len <= INT_MAX && max_kv_len <= INT_MAX,
        "fmha_paged_context: invalid max sequence lengths");
    for (auto const* t : std::initializer_list<at::Tensor const*>{
             &kv_pool, &block_tables, &seq_lens_kv, &cu_seqlens_q, &cu_seqlens_kv, &out})
    {
        TORCH_CHECK(t->device() == q.device(), "fmha_paged_context: all tensors must be on the device of q");
    }
    c10::cuda::CUDAGuard const deviceGuard(q.device());
    int const device = q.get_device();
    int64_t const numTokens = q.size(0);
    int64_t const numHeadsQ = q.size(1);
    int64_t const numHeadsKv = kv_pool.size(1);
    int64_t const headDim = q.size(2);

    tk::TllmGenFmhaRunnerParams p = makeParams(headDim, kv_pool.size(2), head_dim_per_stage_kv);
    p.mMultiCtasKvMode = false;
    p.qPtr = q.data_ptr();
    p.kvPtr = kv_pool.data_ptr();
    p.kvPageIdxPtr = block_tables.data_ptr<int>();
    p.seqLensKvPtr = seq_lens_kv.data_ptr<int>();
    p.cumSeqLensQPtr = cu_seqlens_q.data_ptr<int>();
    p.cumSeqLensKvPtr = cu_seqlens_kv.data_ptr<int>();
    p.oPtr = out.data_ptr();
    torch::Tensor stats;
    if (lse)
    {
        TORCH_CHECK(lse->device() == q.device() && lse->scalar_type() == at::kFloat && lse->is_contiguous()
                && lse->dim() == 2 && lse->size(0) == numTokens && lse->size(1) == numHeadsQ,
            "fmha_paged_context: expected contiguous FP32 LSE [tokens, heads]");
        // The final tile can store stats past the live rows. Use the same guard as generation.
        constexpr int64_t kGuardBytes = 1 << 20;
        stats = torch::empty(
            {numTokens * numHeadsQ * static_cast<int64_t>(sizeof(float2)) + kGuardBytes}, q.options().dtype(at::kByte));
        p.softmaxStatsPtr = reinterpret_cast<float2*>(stats.data_ptr());
    }
    if (fp8)
    {
        p.scaleSoftmaxLog2Ptr = scale_bmm1.data_ptr<float>() + tk::kIdxScaleSoftmaxLog2Ptr;
        p.outputScalePtr = scale_out.data_ptr<float>();
    }
    p.mNumHeadsQ = static_cast<int>(numHeadsQ);
    p.mNumHeadsKv = static_cast<int>(numHeadsKv);
    p.mNumHeadsQPerKv = static_cast<int>(numHeadsQ / numHeadsKv);
    p.mBatchSize = static_cast<int>(batch);
    p.mMaxSeqLenQ = static_cast<int>(max_q_len);
    p.mMaxSeqLenKv = static_cast<int>(max_kv_len);
    p.mMaxSeqLenCacheKv = static_cast<int>(max_kv_len);
    p.mSumOfSeqLensQ = static_cast<int>(numTokens);
    p.mSumOfSeqLensKv = static_cast<int>(std::min<int64_t>(batch * max_kv_len, INT_MAX));
    p.mMaxNumPagesPerSeqKv = static_cast<int>(block_tables.size(2));
    p.mNumPagesInMemPool = static_cast<int>(std::min<int64_t>(kv_pool.size(0), INT_MAX));
    tk::applyTrtllmGenMaskSelection(p,
        tk::detail::selectTrtllmGenMask(
            causal ? tk::ContextAttentionMaskType::CAUSAL : tk::ContextAttentionMaskType::PADDING,
            static_cast<int>(windowLeft + 1), 0, p.mMaxSeqLenKv));
    p.mScaleQ = static_cast<float>(qScaling);
    int smCount = 0;
    TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device));
    p.mMultiProcessorCount = smCount;
    p.stream = at::cuda::getCurrentCUDAStream(device);
    auto const type = fp8 ? tk::DATA_TYPE_E4M3 : q.scalar_type() == at::kHalf ? tk::DATA_TYPE_FP16 : tk::DATA_TYPE_BF16;
    tk::TllmGenFmhaRunner& runner = runnerFor(device, type);
    if (!allow_nvrtc && runner.usesNvrtc(p))
    {
        return false;
    }
    runner.run(p);
    if (lse)
    {
        tk::invokeFmhaSoftmaxStatsToLse(p.softmaxStatsPtr, lse->data_ptr<float>(), p.mSumOfSeqLensQ, p.mNumHeadsQ,
            lse->stride(0), lse->stride(1), p.stream);
    }
    return true;
}
} // namespace

bool fmha_paged_context_fp8(torch::Tensor const& q, torch::Tensor const& kv_pool, torch::Tensor const& block_tables,
    torch::Tensor const& seq_lens_kv, torch::Tensor const& cu_seqlens_q, torch::Tensor const& cu_seqlens_kv,
    torch::Tensor& out, torch::Tensor const& scale_bmm1, torch::Tensor const& scale_out, int64_t max_q_len,
    int64_t max_kv_len, int64_t head_dim_per_stage_kv, bool allow_nvrtc)
{
    TORCH_CHECK(q.scalar_type() == c10::ScalarType::Float8_e4m3fn && kv_pool.is_contiguous(),
        "fmha_paged_context_fp8: expected E4M3 inputs and a contiguous pool");
    TORCH_CHECK(head_dim_per_stage_kv > 0, "fmha_paged_context_fp8: head_dim_per_stage_kv must be > 0");
    TORCH_CHECK(max_kv_len >= max_q_len, "fmha_paged_context_fp8: invalid max sequence lengths");
    return runPagedContext(q, kv_pool, block_tables, seq_lens_kv, cu_seqlens_q, cu_seqlens_kv, out, scale_bmm1,
        scale_out, max_q_len, max_kv_len, head_dim_per_stage_kv, allow_nvrtc, true, -1, 1.0, std::nullopt);
}

void fmhaPagedContext(torch::Tensor const& q, torch::Tensor const& kvPool, torch::Tensor const& blockTables,
    torch::Tensor const& seqLensKv, torch::Tensor const& cuSeqLensQ, torch::Tensor const& cuSeqLensKv,
    torch::Tensor& out, int64_t maxQLen, int64_t maxKvLen, bool causal, int64_t windowLeft, double qScaling,
    std::optional<torch::Tensor> const& bmm1Scale, std::optional<torch::Tensor> const& bmm2Scale,
    std::optional<torch::Tensor> const& lse)
{
    runPagedContext(q, kvPool, blockTables, seqLensKv, cuSeqLensQ, cuSeqLensKv, out, bmm1Scale.value_or(at::Tensor{}),
        bmm2Scale.value_or(at::Tensor{}), maxQLen, maxKvLen, 0, true, causal, windowLeft, qScaling, lse);
}

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "fmha_paged_context(Tensor q, Tensor kv_pool, Tensor block_tables, Tensor seq_lens_kv, "
        "Tensor cu_seqlens_q, Tensor cu_seqlens_kv, Tensor(a!) out, int max_q_len, int max_kv_len, bool causal, "
        "int window_left, float q_scaling, Tensor? bmm1_scale, Tensor? bmm2_scale, Tensor(b!)? lse) -> ()");
    m.def(
        "fmha_paged_context_fp8(Tensor q, Tensor kv_pool, Tensor block_tables, Tensor seq_lens_kv, "
        "Tensor cu_seqlens_q, Tensor cu_seqlens_kv, Tensor(a!) out, Tensor scale_bmm1, Tensor scale_out, "
        "int max_q_len, int max_kv_len, int head_dim_per_stage_kv, bool allow_nvrtc=False) -> bool");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("fmha_paged_context", &tensorrt_llm::torch_ext::fmhaPagedContext);
    m.impl("fmha_paged_context_fp8", &tensorrt_llm::torch_ext::fmha_paged_context_fp8);
}
