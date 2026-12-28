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

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/csrc/sparseDecodeLcTp4.h"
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

constexpr int64_t kHeads = 16;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kTopK = 16;
constexpr int64_t kPage = 128;
constexpr int64_t kPackedRowBytes = kHeadDim / 2;
constexpr int64_t kScaleRowBytes = kHeadDim / 16;
constexpr int64_t kSfKTiles = kHeads * kHeadDim / 128;

bool aligned(torch::Tensor const& t, int64_t bytes)
{
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}

void checkBytes(torch::Tensor const& t, torch::Device const& device, char const* name)
{
    TORCH_CHECK(t.device() == device && t.element_size() == 1, "minimax_m31_tp4_sparse_decode_lc: ", name,
        " must be a one-byte view (uint8 / e4m3 / packed e2m1) on q's device");
}

//! One [pages, 1, 128, rowBytes] page pool: token rows of rowBytes contiguous bytes, pages `align`-byte aligned.
void checkPages(torch::Tensor const& t, torch::Device const& device, int64_t rowBytes, int64_t align, char const* name)
{
    checkBytes(t, device, name);
    TORCH_CHECK(t.dim() == 4 && t.size(1) == 1 && t.size(2) == kPage && t.size(3) == rowBytes && t.stride(3) == 1
            && t.stride(2) == rowBytes && t.stride(0) % align == 0 && aligned(t, align),
        "minimax_m31_tp4_sparse_decode_lc: ", name, " must be [pages, 1, 128, ", rowBytes,
        "] with dense token rows and ", align, "-byte aligned pages");
}

} // namespace

//! kernels::invokeMinimaxM31Tp4SparseDecodeLc over the selected NVFP4 blocks.
//!
//! @param q E4M3 bytes [T, 16, 128], unit stride in the last dim.
//! @param k, v Packed E2M1 bytes [pages, 1, 128, 64] (the per-layer HND views).
//! @param kBlockScale, vBlockScale E4M3 bytes [pages, 1, 128, 8]: K token-major, V in 4x4 token-quad order.
//! @param kGlobalScale, vGlobalScale One-element float32 per-tensor dequant scales.
//! @param topk Int32 [T, 16] ascending selected block ids with -1 tail (kv head 0 of the head-major table).
//! @param out BF16 [T, 2048], written. q8 / sf, when given, receive the MXFP8 copy and its swizzled UE8M0 scales.
void minimaxM31Tp4SparseDecodeLc(torch::Tensor const& q, torch::Tensor const& k, torch::Tensor const& v,
    torch::Tensor const& kBlockScale, torch::Tensor const& vBlockScale, torch::Tensor const& kGlobalScale,
    torch::Tensor const& vGlobalScale, torch::Tensor const& topk, torch::Tensor const& blockTable,
    torch::Tensor const& seqLens, torch::Tensor& out, std::optional<torch::Tensor> q8, std::optional<torch::Tensor> sf,
    int64_t numSfKTiles, int64_t decodeQueryLen, double smScale, bool linearSoftmax, bool usePdl, bool btsmem)
{
    TORCH_CHECK(q.is_cuda(), "minimax_m31_tp4_sparse_decode_lc: q must be a CUDA tensor");
    c10::cuda::CUDAGuard const deviceGuard{q.device()};
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 10,
        "minimax_m31_tp4_sparse_decode_lc requires an SM100-family GPU");
    torch::Device const device = q.device();
    checkBytes(q, device, "q");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kHeadDim && q.stride(2) == 1
            && q.stride(1) % 16 == 0 && q.stride(0) % 16 == 0 && aligned(q, 16),
        "minimax_m31_tp4_sparse_decode_lc: q must be [T, 16, 128] with unit last-dim stride, 16-byte multiple token "
        "and head strides and a 16-byte aligned base");
    int64_t const numTokens = q.size(0);
    checkPages(k, device, kPackedRowBytes, 16, "k");
    checkPages(v, device, kPackedRowBytes, 16, "v");
    checkPages(kBlockScale, device, kScaleRowBytes, 8, "k_block_scale");
    checkPages(vBlockScale, device, kScaleRowBytes, 8, "v_block_scale");
    TORCH_CHECK(kGlobalScale.device() == device && vGlobalScale.device() == device
            && kGlobalScale.scalar_type() == torch::kFloat32 && vGlobalScale.scalar_type() == torch::kFloat32
            && kGlobalScale.numel() >= 1 && vGlobalScale.numel() >= 1,
        "minimax_m31_tp4_sparse_decode_lc: global scales must be float32 on q's device");
    TORCH_CHECK(topk.device() == device && topk.scalar_type() == torch::kInt32 && topk.dim() == 2
            && topk.size(0) == numTokens && topk.size(1) == kTopK,
        "minimax_m31_tp4_sparse_decode_lc: topk must be int32 [T, 16] on q's device");
    TORCH_CHECK(decodeQueryLen > 0, "minimax_m31_tp4_sparse_decode_lc: decode_query_len must be positive");
    int64_t const numRequests = (numTokens + decodeQueryLen - 1) / decodeQueryLen;
    TORCH_CHECK(blockTable.device() == device && blockTable.scalar_type() == torch::kInt32 && blockTable.dim() == 2
            && blockTable.size(0) >= numRequests && (blockTable.stride(1) == 1 || blockTable.size(1) <= 1),
        "minimax_m31_tp4_sparse_decode_lc: block_table must be int32 [>= requests, blocks] with unit column stride "
        "on q's device");
    TORCH_CHECK(seqLens.device() == device && seqLens.scalar_type() == torch::kInt32 && seqLens.is_contiguous()
            && seqLens.numel() >= numRequests,
        "minimax_m31_tp4_sparse_decode_lc: seq_lens must be contiguous int32 [>= requests] on q's device");
    TORCH_CHECK(out.device() == device && out.scalar_type() == torch::kBFloat16 && out.dim() == 2
            && out.size(0) == numTokens && out.size(1) == kHeads * kHeadDim && out.stride(1) == 1,
        "minimax_m31_tp4_sparse_decode_lc: out must be bfloat16 [T, 2048] with unit last-dim stride on q's device");
    TORCH_CHECK(q8.has_value() == sf.has_value(), "minimax_m31_tp4_sparse_decode_lc: pass both q8 and sf, or neither");
    bool const mxfp8 = q8.has_value();
    if (mxfp8)
    {
        // q8 rows are num_sf_k_tiles * 128 bytes; sf holds 128-row slabs of num_sf_k_tiles * 512 bytes, the last
        // one whole even when the step ends inside it.
        TORCH_CHECK(numSfKTiles == kSfKTiles, "minimax_m31_tp4_sparse_decode_lc: num_sf_k_tiles must be ", kSfKTiles,
            " (the 2048-wide row)");
        checkBytes(*q8, device, "q8");
        checkBytes(*sf, device, "sf");
        TORCH_CHECK(q8->is_contiguous() && q8->numel() >= numTokens * numSfKTiles * 128,
            "minimax_m31_tp4_sparse_decode_lc: q8 must be contiguous with at least T rows of num_sf_k_tiles * 128 "
            "bytes");
        TORCH_CHECK(sf->is_contiguous() && sf->numel() >= (numTokens + 127) / 128 * numSfKTiles * 512,
            "minimax_m31_tp4_sparse_decode_lc: sf must be contiguous with every 128-row scale slab of the T rows");
    }

    kernels::MinimaxM31Tp4SparseDecodeLcParams prm{};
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

    auto const stream = at::cuda::getCurrentCUDAStream(q.get_device());
    cudaError_t const err = kernels::invokeMinimaxM31Tp4SparseDecodeLc(
        prm, static_cast<int32_t>(q.size(0)), linearSoftmax, mxfp8, btsmem, usePdl, stream);
    TORCH_CHECK(err == cudaSuccess, "minimax_m31_tp4_sparse_decode_lc launch failed: ", cudaGetErrorString(err));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m31_tp4_sparse_decode_lc(Tensor q, Tensor k, Tensor v, Tensor k_block_scale, Tensor v_block_scale, "
        "Tensor k_global_scale, Tensor v_global_scale, Tensor topk, Tensor block_table, Tensor seq_lens, "
        "Tensor(a!) out, Tensor(b!)? q8, Tensor(c!)? sf, int num_sf_k_tiles, int decode_query_len, float sm_scale, "
        "bool linear_softmax, bool use_pdl, bool btsmem) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_tp4_sparse_decode_lc", &TRTLLM_MV2_NS::torch_ext::minimaxM31Tp4SparseDecodeLc);
}
