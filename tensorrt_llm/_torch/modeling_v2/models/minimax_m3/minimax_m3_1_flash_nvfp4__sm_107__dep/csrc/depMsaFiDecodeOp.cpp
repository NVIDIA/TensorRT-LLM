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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/csrc/fiMsaSm107/fiMsaDecodeSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

constexpr int64_t kHeadsPerKv = 16;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kPage = 128;
constexpr int64_t kTopK = 16;

void checkView(torch::Tensor const& t, int64_t inner, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.element_size() == 1 && t.dim() == 4 && t.size(2) == kPage && t.size(3) == inner
            && t.stride(3) == 1 && t.stride(2) == inner && t.stride(1) % 16 == 0 && t.stride(0) % 16 == 0
            && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
        "minimax_m31_dep_msa_fi_decode: ", name, " must be a 16-byte aligned [pages, kv_heads, 128, ", inner,
        "] byte view with dense rows");
}

int smCountOf(int device)
{
    int sms = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess,
        "minimax_m31_dep_msa_fi_decode: SM count query failed");
    return sms;
}

} // namespace

//! The split factor the decode below takes for a step of `total_q` rows at `num_kv_heads` KV heads and a block table
//! of `max_pages` columns on the current device, or 0 when no built program takes it (more (row, KV head) items than
//! SMs). Host-only.
int64_t minimaxM31DepMsaFiDecodeSplits(int64_t totalQ, int64_t numKvHeads, int64_t maxPages)
{
    int device = 0;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess, "minimax_m31_dep_msa_fi_decode_splits: no CUDA device");
    return TRTLLM_MV2_NS::kernels::minimaxM31::fiMsaDecodeSplits(
        static_cast<int>(totalQ), static_cast<int>(numKvHeads), static_cast<int>(maxPages), smCountOf(device));
}

//! One DEP sparse decode step (E4M3 q, packed-NVFP4 cache, top-k 16, 16 q heads per KV head) on FlashInfer 0.7.5's
//! persistent NVFP4 MSA decode programs: BF16 rows into `output` and, given `q8` / `sf`, their MXFP8 form as
//! trtllm::mxfp8_quantize(output, true) writes it (the o_proj hand-off). Argument order as the LC2 op's. BF16 P in
//! the PV MMA, each softmax warp's anchor fixed at its first page pair's maximum. `pdl_trigger`: the program releases
//! its PDL dependent (o_proj) at its start; the outputs are the same (the dependent reads them after its own
//! griddepcontrol.wait). `pdl_launch`: the program launches with PDL behind the stream's previous kernel and waits for
//! its predecessors after its setup, before any read of their outputs; the outputs are the same.
void minimaxM31DepMsaFiDecode(torch::Tensor const& q, torch::Tensor const& kPaged, torch::Tensor const& vPaged,
    torch::Tensor const& kBlockScale, torch::Tensor const& vBlockScale, torch::Tensor const& kGlobalScale,
    torch::Tensor const& vGlobalScale, torch::Tensor const& topkIdx, torch::Tensor const& blockTable,
    torch::Tensor const& seqLens, torch::Tensor& output, std::optional<torch::Tensor> q8,
    std::optional<torch::Tensor> sf, int64_t numSfKTiles, int64_t decodeQueryLen, double smScale, bool pdlTrigger,
    bool pdlLaunch)
{
    TORCH_CHECK(q.is_cuda() && q.element_size() == 1 && q.is_contiguous() && q.dim() >= 2,
        "minimax_m31_dep_msa_fi_decode: q must be dense E4M3 rows");
    int64_t const totalQ = q.size(0);
    int64_t const width = q.numel() / totalQ;
    TORCH_CHECK(width % (kHeadsPerKv * kHeadDim) == 0, "minimax_m31_dep_msa_fi_decode: q width ", width);
    int64_t const numQHeads = width / kHeadDim;
    int64_t const numKvHeads = numQHeads / kHeadsPerKv;
    checkView(kPaged, kHeadDim / 2, "k");
    checkView(vPaged, kHeadDim / 2, "v");
    checkView(kBlockScale, kHeadDim / 16, "k block scales");
    checkView(vBlockScale, kHeadDim / 16, "v block scales");
    TORCH_CHECK(kPaged.size(1) == numKvHeads && vPaged.sizes() == kPaged.sizes()
            && kBlockScale.size(0) == kPaged.size(0) && kBlockScale.size(1) == numKvHeads
            && vBlockScale.sizes() == kBlockScale.sizes(),
        "minimax_m31_dep_msa_fi_decode: cache views disagree");
    TORCH_CHECK(kGlobalScale.is_cuda() && kGlobalScale.scalar_type() == at::kFloat && kGlobalScale.numel() == 1
            && vGlobalScale.is_cuda() && vGlobalScale.scalar_type() == at::kFloat && vGlobalScale.numel() == 1,
        "minimax_m31_dep_msa_fi_decode: global scales must be one float32 each on the device");
    TORCH_CHECK(topkIdx.is_cuda() && topkIdx.scalar_type() == at::kInt && topkIdx.is_contiguous() && topkIdx.dim() == 3
            && topkIdx.size(0) == numKvHeads && topkIdx.size(1) == totalQ && topkIdx.size(2) == kTopK,
        "minimax_m31_dep_msa_fi_decode: top-k must be contiguous int32 [kv_heads, rows, 16]");
    TORCH_CHECK(blockTable.is_cuda() && blockTable.scalar_type() == at::kInt && blockTable.is_contiguous()
            && blockTable.dim() == 2 && seqLens.is_cuda() && seqLens.scalar_type() == at::kInt
            && seqLens.is_contiguous() && seqLens.dim() == 1 && blockTable.size(0) == seqLens.size(0)
            && seqLens.size(0) * decodeQueryLen == totalQ,
        "minimax_m31_dep_msa_fi_decode: block table / seq_lens must be contiguous int32 covering the rows");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous()
            && output.numel() == totalQ * width,
        "minimax_m31_dep_msa_fi_decode: output must be contiguous BF16 [rows, width]");
    TORCH_CHECK(q8.has_value() == sf.has_value(), "minimax_m31_dep_msa_fi_decode: q8 and sf go together");
    if (q8.has_value())
    {
        TORCH_CHECK(numSfKTiles * 128 == width, "minimax_m31_dep_msa_fi_decode: num_sf_k_tiles ", numSfKTiles);
        TORCH_CHECK(q8->is_cuda() && q8->element_size() == 1 && q8->is_contiguous() && q8->numel() >= totalQ * width,
            "minimax_m31_dep_msa_fi_decode: q8 must hold the rows");
        TORCH_CHECK(sf->is_cuda() && sf->element_size() == 1 && sf->is_contiguous()
                && sf->numel() >= (totalQ + 127) / 128 * 128 * (width / 32),
            "minimax_m31_dep_msa_fi_decode: sf must hold the swizzled scales of the rows");
    }
    at::cuda::CUDAGuard const guard(q.device());
    int const sms = smCountOf(q.get_device());
    int const splits = TRTLLM_MV2_NS::kernels::minimaxM31::fiMsaDecodeSplits(
        static_cast<int>(totalQ), static_cast<int>(numKvHeads), static_cast<int>(blockTable.size(1)), sms);
    TORCH_CHECK(splits > 0, "minimax_m31_dep_msa_fi_decode: ", totalQ, " rows at ", numKvHeads,
        " KV heads exceed one CTA per SM (", sms, ")");
    TRTLLM_MV2_NS::kernels::minimaxM31::FiMsaDecodeParams p{};
    p.q = reinterpret_cast<uint8_t const*>(q.data_ptr());
    p.k = kPaged.data_ptr();
    p.v = vPaged.data_ptr();
    p.kScale = kBlockScale.data_ptr();
    p.vScale = vBlockScale.data_ptr();
    p.numPages = kPaged.size(0);
    p.kTokenStride = kPaged.stride(2);
    p.kHeadStride = kPaged.stride(1);
    p.kPageStride = kPaged.stride(0);
    p.vTokenStride = vPaged.stride(2);
    p.vHeadStride = vPaged.stride(1);
    p.vPageStride = vPaged.stride(0);
    p.kScaleHeadStride = kBlockScale.stride(1);
    p.kScalePageStride = kBlockScale.stride(0);
    p.vScaleHeadStride = vBlockScale.stride(1);
    p.vScalePageStride = vBlockScale.stride(0);
    p.blockTable = blockTable.data_ptr<int>();
    p.maxPages = static_cast<int>(blockTable.size(1));
    p.topk = topkIdx.data_ptr<int>();
    p.seqLens = seqLens.data_ptr<int>();
    p.kGlobalScale = kGlobalScale.data_ptr<float>();
    p.vGlobalScale = vGlobalScale.data_ptr<float>();
    p.out = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    p.q8 = q8.has_value() ? reinterpret_cast<uint8_t*>(q8->data_ptr()) : nullptr;
    p.sf = sf.has_value() ? reinterpret_cast<uint8_t*>(sf->data_ptr()) : nullptr;
    p.numSfKTiles = static_cast<int>(numQHeads);
    p.smScale = static_cast<float>(smScale);
    p.totalQ = static_cast<int>(totalQ);
    p.seqlenQ = static_cast<int>(decodeQueryLen);
    p.numQHeads = static_cast<int>(numQHeads);
    p.numKvHeads = static_cast<int>(numKvHeads);
    p.pdlTrigger = pdlTrigger;
    p.pdlLaunch = pdlLaunch;
    cudaError_t const err = TRTLLM_MV2_NS::kernels::minimaxM31::launchFiMsaDecode(
        p, splits, sms, at::cuda::getCurrentCUDAStream(q.get_device()));
    TORCH_CHECK(err == cudaSuccess, "minimax_m31_dep_msa_fi_decode: launch failed: ", cudaGetErrorString(err));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_dep_msa_fi_decode(Tensor q, Tensor k_paged, Tensor v_paged, Tensor k_block_scale, "
        "Tensor v_block_scale, Tensor k_global_scale, Tensor v_global_scale, Tensor topk_idx, Tensor block_table, "
        "Tensor seq_lens, Tensor(a!) output, Tensor(b!)? q8, Tensor(c!)? sf, int num_sf_k_tiles, "
        "int decode_query_len, float sm_scale, bool pdl_trigger=False, bool pdl_launch=False) -> ()");
    m.def("minimax_m31_dep_msa_fi_decode_splits(int total_q, int num_kv_heads, int max_pages) -> int");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_dep_msa_fi_decode", &TRTLLM_MV2_NS::torch_ext::minimaxM31DepMsaFiDecode);
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("minimax_m31_dep_msa_fi_decode_splits", &TRTLLM_MV2_NS::torch_ext::minimaxM31DepMsaFiDecodeSplits);
}
