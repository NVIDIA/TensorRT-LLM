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

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/dsv41IndexSelect.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! Exact radix top-k of the CSA2 indexer tail (ops/indexer/select.py documents the contract).
//!
//! @param score BF16 [m, c], unit column stride (-inf = masked).
//! @param out int32 [m, k] (unit column stride, any row stride): ascending selected columns, or
//!        positions[min(pos_row0 + r, P - 1), column] with a positions map, then -1 for selected -inf entries.
//! @param lens optional int64 [m] or [m, 1]: columns >= lens[r] are masked.
//! @param positions optional int32 [P, c] (unit column stride): the emitted value of each column.
//! @param cluster CTAs per row (1, 2, 4, 8); @param threads 512 or 1024; @param pdl launch the PDL twin (512 threads,
//!        shared-memory slices) with the programmatic-serialization attribute (also gated by TRTLLM_ENABLE_PDL).
void dsv41IndexSelect(torch::Tensor const& score, torch::Tensor& out, std::optional<torch::Tensor> const& lens,
    std::optional<torch::Tensor> const& positions, int64_t posRow0, int64_t cluster, int64_t threads, bool pdl)
{
    TORCH_CHECK(score.is_cuda() && score.dim() == 2 && score.scalar_type() == at::kBFloat16
            && (score.size(1) <= 1 || score.stride(1) == 1),
        "score must be a 2-D bf16 CUDA tensor with unit column stride");
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kInt
            && (out.size(1) <= 1 || out.stride(1) == 1) && out.size(0) == score.size(0)
            && out.get_device() == score.get_device(),
        "out must be an int32 [m, k] tensor with unit column stride on score's device");
    int64_t const m = score.size(0);
    int64_t const c = score.size(1);
    int64_t const k = out.size(1);
    TORCH_CHECK(m < 65536 && k > 0 && k <= c && c < (int64_t{1} << 30), "dsv41_index_select: shape m=", m, " c=", c,
        " k=", k);
    TORCH_CHECK(TRTLLM_MV2_NS::kernels::isDsv41IndexSelectSupported(
                    static_cast<int32_t>(cluster), static_cast<int32_t>(threads)),
        "dsv41_index_select: cluster must be 1, 2, 4 or 8 and threads 512 or 1024");
    TRTLLM_MV2_NS::kernels::Dsv41IndexSelectParams p{};
    p.score = reinterpret_cast<uint16_t const*>(score.data_ptr());
    p.scoreStride = m > 1 ? score.stride(0) : c;
    if (lens.has_value())
    {
        TORCH_CHECK(lens->is_cuda() && lens->scalar_type() == at::kLong && lens->size(0) == m
                && (lens->dim() == 1 || (lens->dim() == 2 && lens->size(1) == 1)),
            "lens must be int64 [m] or [m, 1]");
        p.lens = lens->data_ptr<int64_t>();
        p.lensStride = lens->stride(0);
    }
    if (positions.has_value())
    {
        TORCH_CHECK(positions->is_cuda() && positions->scalar_type() == at::kInt && positions->dim() == 2
                && positions->size(1) == c && positions->size(0) > 0 && positions->size(0) < (int64_t{1} << 31)
                && (c <= 1 || positions->stride(1) == 1),
            "positions must be an int32 [P, c] tensor with unit column stride");
        TORCH_CHECK(posRow0 >= 0 && posRow0 < (int64_t{1} << 31), "pos_row0 out of range");
        p.positions = positions->data_ptr<int32_t>();
        p.posStride = positions->size(0) > 1 ? positions->stride(0) : c;
        p.posRow0 = static_cast<int32_t>(posRow0);
        p.posRows = static_cast<int32_t>(positions->size(0));
    }
    p.out = out.data_ptr<int32_t>();
    p.outStride = m > 1 ? out.stride(0) : k;
    p.m = static_cast<int32_t>(m);
    p.c = static_cast<int32_t>(c);
    p.k = static_cast<int32_t>(k);
    if (m == 0)
    {
        return;
    }
    c10::cuda::CUDAGuard const deviceGuard{score.device()};
    TRTLLM_MV2_NS::kernels::invokeDsv41IndexSelect(p, static_cast<int32_t>(cluster), static_cast<int32_t>(threads),
        pdl && tensorrt_llm::common::getEnvEnablePDL(), at::cuda::getCurrentCUDAStream(score.get_device()));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "dsv41_index_select(Tensor score, Tensor(a!) out, Tensor? lens=None, Tensor? positions=None, "
        "int pos_row0=0, int cluster=1, int threads=512, bool pdl=False) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("dsv41_index_select", &TRTLLM_MV2_NS::torch_ext::dsv41IndexSelect);
}
