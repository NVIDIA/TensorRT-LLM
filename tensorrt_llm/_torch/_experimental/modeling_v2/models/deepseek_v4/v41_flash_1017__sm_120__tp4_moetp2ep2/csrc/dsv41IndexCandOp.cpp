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

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/dsv41IndexCand.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! Compacted-candidate FP4 index scores of the CSA2 prefill indexer (ops/indexer/cand.py documents the contract).
//!
//! @param q BF16 [m, h, 128], contiguous: the decoded index queries (h = 8, 16 or 32).
//! @param kData uint8/int8 [c, 64] packed E2M1 key codes, unit column stride, 16-B aligned rows.
//! @param kScale int32 [c] (or [c, 1]), contiguous: each key's four UE8M0 scale bytes.
//! @param w BF16 [m, h], contiguous: the scaled index weights.
//! @param mask bool [m, c], unit column stride: the positions to score.
//! @param out BF16 [m, c], unit column stride: the score where mask, else -inf; every column written.
//! @param nbc 8-key blocks per CTA (a multiple of 4 in [32, 1024]).
void dsv41IndexScoresCand(torch::Tensor const& q, torch::Tensor const& kData, torch::Tensor const& kScale,
    torch::Tensor const& w, torch::Tensor const& mask, torch::Tensor& out, int64_t nbc)
{
    TORCH_CHECK(
        q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == 128 && q.is_contiguous(),
        "q must be a contiguous BF16 [m, h, 128] CUDA tensor");
    int64_t const m = q.size(0);
    int64_t const h = q.size(1);
    TORCH_CHECK(h == 8 || h == 16 || h == 32, "dsv41_index_scores_cand: heads must be 8, 16 or 32");
    TORCH_CHECK((kData.scalar_type() == at::kByte || kData.scalar_type() == at::kChar) && kData.dim() == 2
            && kData.size(1) == 64 && kData.stride(1) == 1 && kData.get_device() == q.get_device(),
        "k_data must be a uint8/int8 [c, 64] tensor with unit column stride on q's device");
    int64_t const c = kData.size(0);
    TORCH_CHECK((c <= 1 || kData.stride(0) % 16 == 0) && reinterpret_cast<uintptr_t>(kData.data_ptr()) % 16 == 0,
        "k_data rows must be 16-byte aligned");
    TORCH_CHECK(kScale.scalar_type() == at::kInt && kScale.is_contiguous() && kScale.numel() == c
            && kScale.get_device() == q.get_device(),
        "k_scale must be a contiguous int32 [c] tensor of UE8M0 words");
    TORCH_CHECK(
        w.scalar_type() == at::kBFloat16 && w.is_contiguous() && w.dim() == 2 && w.size(0) == m && w.size(1) == h,
        "w must be a contiguous BF16 [m, h] tensor");
    TORCH_CHECK(mask.scalar_type() == at::kBool && mask.dim() == 2 && mask.size(0) == m && mask.size(1) == c
            && (c <= 1 || mask.stride(1) == 1) && mask.get_device() == q.get_device(),
        "mask must be a bool [m, c] tensor with unit column stride");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(0) == m && out.size(1) == c
            && (c <= 1 || out.stride(1) == 1) && out.get_device() == q.get_device(),
        "out must be a BF16 [m, c] tensor with unit column stride");
    TORCH_CHECK(m < 65536 && c < (int64_t{1} << 30), "dsv41_index_scores_cand: shape m=", m, " c=", c);
    TORCH_CHECK(nbc >= 32 && nbc <= TRTLLM_MV2_NS::kernels::kDsv41IndexCandMaxNbc && nbc % 4 == 0,
        "dsv41_index_scores_cand: nbc must be a multiple of 4 in [32, 1024]");
    if (m == 0 || c == 0)
    {
        return;
    }
    TRTLLM_MV2_NS::kernels::Dsv41IndexCandParams p{};
    p.q = reinterpret_cast<uint16_t const*>(q.data_ptr());
    p.kData = reinterpret_cast<uint8_t const*>(kData.data_ptr());
    p.kPitch = c > 1 ? kData.stride(0) : 64;
    p.kScale = reinterpret_cast<uint32_t const*>(kScale.data_ptr());
    p.w = reinterpret_cast<uint16_t const*>(w.data_ptr());
    p.mask = reinterpret_cast<uint8_t const*>(mask.data_ptr());
    p.maskStride = m > 1 ? mask.stride(0) : c;
    p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
    p.outStride = m > 1 ? out.stride(0) : c;
    p.m = static_cast<int32_t>(m);
    p.h = static_cast<int32_t>(h);
    p.c = static_cast<int32_t>(c);
    p.nbc = static_cast<int32_t>(nbc);
    c10::cuda::CUDAGuard const deviceGuard{q.device()};
    TRTLLM_MV2_NS::kernels::invokeDsv41IndexCand(p, at::cuda::getCurrentCUDAStream(q.get_device()));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "dsv41_index_scores_cand(Tensor q, Tensor k_data, Tensor k_scale, Tensor w, Tensor mask, Tensor(a!) out, "
        "int nbc=512) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("dsv41_index_scores_cand", &TRTLLM_MV2_NS::torch_ext::dsv41IndexScoresCand);
}
