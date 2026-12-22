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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/specDraftDecodeStats.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <string>

// The trtllm-gen runner in specDraftDecodeStats.cu fetches each kernel's cubin on its first launch through this
// function (FlashInfer's fmhaKernels.cuh declares it). The cubins are FlashInfer's: the same files, checked against the
// same SHA-256 of FlashInfer's kernel meta info, that FlashInfer's own decode loads
// (flashinfer.jit.cubin_loader.get_artifact reads its cubin cache, downloading a missing file).
namespace flashinfer::trtllm_cubin_loader
{
std::string getCubin(std::string const& name, std::string const& sha256)
{
    pybind11::gil_scoped_acquire gil;
    pybind11::bytes const cubin
        = pybind11::module_::import("flashinfer.jit.cubin_loader").attr("get_artifact")(name, sha256);
    return std::string(cubin);
}
} // namespace flashinfer::trtllm_cubin_loader

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

using TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep::DraftDecodeStatsDtype;

DraftDecodeStatsDtype statsDtype(torch::Tensor const& t, char const* what)
{
    if (t.scalar_type() == at::kBFloat16)
    {
        return DraftDecodeStatsDtype::kBf16;
    }
    TORCH_CHECK(
        t.scalar_type() == at::kFloat8_e4m3fn, "minimax_m31_dep_draft_decode_stats: ", what, " must be bf16 or e4m3");
    return DraftDecodeStatsDtype::kE4m3;
}

} // namespace

//! FlashInfer's trtllm-gen decode (flashinfer.decode.trtllm_batch_decode_with_kv_cache, backend "trtllm-gen", HND,
//! shared page table, q_len_per_req = max_q_len, bmm2_scale 1, with an LSE requested) into out, with the softmax stats
//! left in the workspace in place of the LSE (see specDraftDecodeStats.h): workspace[:8 * T * Hq] holds the float2
//! (max, sum) of row t * Hq + h. query / out: [T, Hq, D] (T = batch * max_q_len), out bf16; key_cache / value_cache:
//! [pages, Hkv, page_size, D] views of one HND pool, bf16 or e4m3.
void draftDecodeStats(torch::Tensor& out, torch::Tensor const& query, torch::Tensor const& keyCache,
    torch::Tensor const& valueCache, torch::Tensor& workspace, torch::Tensor& counters,
    torch::Tensor const& blockTables, torch::Tensor const& seqLens, int64_t maxQLen, int64_t maxSeqLen,
    double bmm1Scale, int64_t windowLeft, int64_t smCount, bool enablePdl, int64_t bf16qFp8kvTransformMode)
{
    TORCH_CHECK(query.dim() == 3 && out.sizes() == query.sizes() && out.strides() == query.strides(),
        "minimax_m31_dep_draft_decode_stats: query / out [T, Hq, D] with the same strides");
    TORCH_CHECK(keyCache.dim() == 4 && valueCache.sizes() == keyCache.sizes()
            && valueCache.strides() == keyCache.strides() && keyCache.scalar_type() == valueCache.scalar_type(),
        "minimax_m31_dep_draft_decode_stats: key / value cache [pages, Hkv, page_size, D] of one layout and dtype");
    TORCH_CHECK(blockTables.scalar_type() == at::kInt && blockTables.dim() == 2 && blockTables.is_contiguous()
            && seqLens.scalar_type() == at::kInt && seqLens.dim() == 1 && seqLens.is_contiguous(),
        "minimax_m31_dep_draft_decode_stats: contiguous int32 block_tables [B, pages] and seq_lens [B]");
    TORCH_CHECK(workspace.is_contiguous() && counters.is_contiguous(),
        "minimax_m31_dep_draft_decode_stats: contiguous workspace and counters");
    TORCH_CHECK(maxQLen > 0 && query.size(0) % maxQLen == 0,
        "minimax_m31_dep_draft_decode_stats: T must be a multiple of max_q_len");
    TORCH_CHECK(query.stride(2) == 1 && keyCache.stride(3) == 1,
        "minimax_m31_dep_draft_decode_stats: query / out and key / value cache with unit-stride head dimensions");
    TORCH_CHECK(keyCache.size(1) > 0 && query.size(2) == keyCache.size(3) && query.size(1) % keyCache.size(1) == 0,
        "minimax_m31_dep_draft_decode_stats: query and cache head shapes disagree");
    TORCH_CHECK(blockTables.size(0) == query.size(0) / maxQLen && seqLens.size(0) == blockTables.size(0),
        "minimax_m31_dep_draft_decode_stats: block_tables and seq_lens need one row per request (T / max_q_len)");
    TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep::DraftDecodeStatsParams p{};
    p.out = out.data_ptr();
    p.query = query.data_ptr();
    p.keyCache = keyCache.data_ptr();
    p.valueCache = valueCache.data_ptr();
    p.workspace = workspace.data_ptr();
    p.workspaceBytes = workspace.numel() * workspace.element_size();
    p.counters = counters.data_ptr();
    p.counterBytes = counters.numel() * counters.element_size();
    p.blockTables = blockTables.data_ptr<int>();
    p.seqLens = seqLens.data_ptr<int>();
    p.qDtype = statsDtype(query, "query");
    p.kvDtype = statsDtype(keyCache, "key / value cache");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16, "minimax_m31_dep_draft_decode_stats: bf16 out");
    p.oDtype = DraftDecodeStatsDtype::kBf16;
    p.batch = query.size(0) / maxQLen;
    p.maxQLen = maxQLen;
    p.maxKvLen = maxSeqLen;
    p.numPagesInMemPool = keyCache.data_ptr() == valueCache.data_ptr() ? keyCache.size(0) : keyCache.size(0) * 2;
    p.numQoHeads = query.size(1);
    p.numKvHeads = keyCache.size(1);
    p.headDim = query.size(2);
    p.pageSize = keyCache.size(2);
    p.qStrideTokens = query.stride(0);
    p.qStrideHeads = query.stride(1);
    p.kvStrideKeysValues = keyCache.stride(2);
    p.kvStrideHeads = keyCache.stride(1);
    p.kvStrideBatch = keyCache.stride(0);
    p.maxNumBlocksPerSeq = blockTables.size(1);
    p.sumSeqQ = query.size(0);
    p.windowLeft = windowLeft;
    p.smCount = smCount;
    p.bf16qFp8kvTransformMode = bf16qFp8kvTransformMode;
    p.bmm1Scale = bmm1Scale;
    p.bmm2Scale = 1.0;
    p.enablePdl = enablePdl;
    at::cuda::CUDAGuard const guard(out.device());
    std::string error;
    cudaError_t const e = TRTLLM_MV2_NS::kernels::minimaxM31Sm103Dep::invokeDraftDecodeStats(
        p, at::cuda::getCurrentCUDAStream(out.get_device()), &error);
    TORCH_CHECK(
        e == cudaSuccess, "minimax_m31_dep_draft_decode_stats: ", error.empty() ? cudaGetErrorString(e) : error);
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_draft_decode_stats(Tensor(a!) out, Tensor query, Tensor key_cache, Tensor value_cache, "
        "Tensor(b!) "
        "workspace, Tensor(c!) counters, Tensor block_tables, Tensor seq_lens, int max_q_len, int max_seq_len, float "
        "bmm1_scale, int window_left, int sm_count, bool enable_pdl, int bf16q_fp8kv_transform_mode) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_draft_decode_stats", &TRTLLM_MV2_NS::torch_ext::draftDecodeStats);
}
