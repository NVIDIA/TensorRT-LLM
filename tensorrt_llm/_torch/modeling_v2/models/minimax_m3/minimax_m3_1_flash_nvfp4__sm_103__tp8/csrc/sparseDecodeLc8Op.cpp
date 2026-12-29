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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/sparseDecodeLc8Sm103.h"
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

namespace
{

void checkBytes(at::Tensor const& t, c10::Device device, char const* name)
{
    TORCH_CHECK(t.device() == device && t.element_size() == 1, "minimax_m31_tp8_sparse_decode_lc8: ", name,
        " must be a one-byte view (uint8 / e4m3 / packed e2m1) on q's device");
}

bool aligned(void const* p, uintptr_t bytes)
{
    return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

//! A 4-D page view whose `row`-byte token rows are dense and whose pages start on `align`-byte boundaries: the
//! kernel reads only the page stride.
void checkPages(at::Tensor const& t, int64_t row, uintptr_t align, char const* name)
{
    TORCH_CHECK(t.dim() == 4 && t.stride(3) == 1 && t.stride(2) == row && aligned(t.data_ptr(), align)
            && t.stride(0) % static_cast<int64_t>(align) == 0,
        "minimax_m31_tp8_sparse_decode_lc8: ", name, " must be a 4-D page view with dense ", row, "-byte rows and ",
        align, "-byte aligned pages");
}

} // namespace

//! kernels::launchSparseDecodeLc8 into `out` (and, with `q8` / `sf`, the MXFP8 copy); the operands of
//! trtllm::minimax_m3_tp8_sparse_decode_lc8.
void sparseDecodeLc8(at::Tensor const& q, at::Tensor const& k, at::Tensor const& v, at::Tensor const& kBlockScale,
    at::Tensor const& vBlockScale, at::Tensor const& kGlobalScale, at::Tensor const& vGlobalScale,
    at::Tensor const& topk, at::Tensor const& blockTable, at::Tensor const& seqLens, at::Tensor& out,
    std::optional<at::Tensor> const& q8, std::optional<at::Tensor> const& sf, int64_t numSfKTiles,
    int64_t decodeQueryLen, double smScale, bool linearSoftmax, bool pdl, bool prewait)
{
    TORCH_CHECK(q.is_cuda(), "minimax_m31_tp8_sparse_decode_lc8: q must be a CUDA tensor");
    c10::cuda::CUDAGuard const deviceGuard{q.device()};
    c10::Device const device = q.device();
    checkBytes(q, device, "q");
    checkBytes(k, device, "k");
    checkBytes(v, device, "v");
    checkBytes(kBlockScale, device, "k_block_scale");
    checkBytes(vBlockScale, device, "v_block_scale");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && q.size(2) == 128 && q.stride(2) == 1 && aligned(q.data_ptr(), 16)
            && q.stride(0) % 16 == 0 && q.stride(1) % 16 == 0,
        "minimax_m31_tp8_sparse_decode_lc8: q must be [T, 8, 128] with unit last-dim stride and 16-byte aligned rows");
    int64_t const numTokens = q.size(0);
    checkPages(k, 64, 16, "k");
    checkPages(v, 64, 16, "v");
    checkPages(kBlockScale, 8, 8, "k_block_scale");
    checkPages(vBlockScale, 8, 8, "v_block_scale");
    TORCH_CHECK(kGlobalScale.scalar_type() == at::kFloat && vGlobalScale.scalar_type() == at::kFloat
            && kGlobalScale.numel() == 1 && vGlobalScale.numel() == 1 && kGlobalScale.device() == device
            && vGlobalScale.device() == device,
        "minimax_m31_tp8_sparse_decode_lc8: global scales must be one-element float32 tensors on q's device");
    TORCH_CHECK(topk.scalar_type() == at::kInt && topk.dim() == 2 && topk.size(0) >= numTokens && topk.size(1) == 16
            && topk.device() == device,
        "minimax_m31_tp8_sparse_decode_lc8: topk must be int32 [T, 16] on q's device");
    TORCH_CHECK(decodeQueryLen >= 1 && numTokens % decodeQueryLen == 0,
        "minimax_m31_tp8_sparse_decode_lc8: decode_query_len must be positive and divide the token count");
    int64_t const numRequests = numTokens / decodeQueryLen;
    TORCH_CHECK(blockTable.scalar_type() == at::kInt && blockTable.dim() == 2 && blockTable.stride(1) == 1
            && blockTable.size(0) >= numRequests && blockTable.device() == device,
        "minimax_m31_tp8_sparse_decode_lc8: block_table must be int32 [requests, blocks] with unit column stride on "
        "q's device");
    TORCH_CHECK(seqLens.scalar_type() == at::kInt && seqLens.dim() == 1 && seqLens.stride(0) == 1
            && seqLens.size(0) >= numRequests && seqLens.device() == device,
        "minimax_m31_tp8_sparse_decode_lc8: seq_lens must be a dense int32 [requests] vector on q's device");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(0) == numTokens
            && out.size(1) == 8 * 128 && out.stride(1) == 1 && out.device() == device,
        "minimax_m31_tp8_sparse_decode_lc8: out must be bfloat16 [T, 1024] with unit last-dim stride on q's device");
    bool const mxfp8 = q8.has_value();
    TORCH_CHECK(mxfp8 == sf.has_value(), "minimax_m31_tp8_sparse_decode_lc8: q8 and sf go together");
    if (mxfp8)
    {
        checkBytes(*q8, device, "q8");
        checkBytes(*sf, device, "sf");
        // q8 rows are num_sf_k_tiles * 128 bytes wide; sf holds num_sf_k_tiles 512-byte tiles per 128 rows.
        TORCH_CHECK(numSfKTiles == 8 && q8->is_contiguous() && q8->numel() >= numTokens * numSfKTiles * 128
                && sf->is_contiguous() && sf->numel() >= (numTokens + 127) / 128 * numSfKTiles * 512,
            "minimax_m31_tp8_sparse_decode_lc8: num_sf_k_tiles must be 8, and q8 and sf contiguous buffers holding "
            "every row of the step");
    }
    kernels::SparseDecodeLc8Params prm{};
    prm.q = reinterpret_cast<uint8_t const*>(q.data_ptr());
    prm.q_tok = q.stride(0);
    prm.q_head = q.stride(1);
    prm.k = reinterpret_cast<uint8_t const*>(k.data_ptr());
    prm.v = reinterpret_cast<uint8_t const*>(v.data_ptr());
    prm.k_blk = k.stride(0);
    prm.v_blk = v.stride(0);
    prm.ksc = reinterpret_cast<uint8_t const*>(kBlockScale.data_ptr());
    prm.vsc = reinterpret_cast<uint8_t const*>(vBlockScale.data_ptr());
    prm.ksc_blk = kBlockScale.stride(0);
    prm.vsc_blk = vBlockScale.stride(0);
    prm.kgs = kGlobalScale.data_ptr<float>();
    prm.vgs = vGlobalScale.data_ptr<float>();
    prm.topk = topk.data_ptr<int>();
    prm.t_tok = topk.stride(0);
    prm.t_k = topk.stride(1);
    prm.block_table = blockTable.data_ptr<int>();
    prm.bt_stride = blockTable.stride(0);
    prm.seq_lens = seqLens.data_ptr<int>();
    prm.dql = static_cast<int>(decodeQueryLen);
    prm.sm_scale = static_cast<float>(smScale);
    prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    prm.out_stride = out.stride(0);
    prm.q8 = mxfp8 ? reinterpret_cast<uint8_t*>(q8->data_ptr()) : nullptr;
    prm.sf = mxfp8 ? reinterpret_cast<uint8_t*>(sf->data_ptr()) : nullptr;
    prm.num_sf_k_tiles = static_cast<int>(numSfKTiles);
    cudaError_t const err = kernels::launchSparseDecodeLc8(prm, static_cast<int>(q.size(0)), linearSoftmax, mxfp8,
        prewait, pdl, at::cuda::getCurrentCUDAStream(q.get_device()));
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "minimax_m31_tp8_sparse_decode_lc8 launch failed: ", cudaGetErrorString(err));
    }
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp8_sparse_decode_lc8(Tensor q, Tensor k, Tensor v, Tensor k_block_scale, Tensor v_block_scale, "
        "Tensor k_global_scale, Tensor v_global_scale, Tensor topk, Tensor block_table, Tensor seq_lens, "
        "Tensor(a!) out, Tensor(b!)? q8, Tensor(c!)? sf, int num_sf_k_tiles, int decode_query_len, float sm_scale, "
        "bool linear_softmax, bool pdl, bool prewait) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp8_sparse_decode_lc8", &TRTLLM_MV2_NS::torch_ext::sparseDecodeLc8);
}
