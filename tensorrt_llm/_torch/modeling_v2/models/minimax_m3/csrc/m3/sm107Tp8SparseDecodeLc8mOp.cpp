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

#include "minimax_m3/csrc/m3/sm107Tp8SparseDecodeLc8m.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <limits>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <initializer_list>
#include <optional>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

constexpr int64_t kHeads = 8;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kTopK = 16;

void checkBytes(torch::Tensor const& t, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.element_size() == 1, "minimax_m3_sm107_tp8_sparse_decode_lc8: ", name,
        " must be a one-byte CUDA view (uint8 / e4m3 / packed e2m1)");
}

} // namespace

//! One-launch MiniMax-M3 TP8 long-context sparse decode over the selected NVFP4 blocks (8 query heads on one KV head,
//! head_dim 128, page 128, top-k 16). Dependents are released right after the grid dependency wait.
//!
//! @param q E4M3 bytes [T, 8, 128], unit stride in the last dim.
//! @param k, v Packed E2M1 bytes [pages, 1, 128, 64] (the per-layer HND views).
//! @param kBlockScale, vBlockScale E4M3 bytes [pages, 1, 128, 8]: K token-major, V in 4x4 token-quad order.
//! @param kGlobalScale, vGlobalScale One-element float32 per-tensor dequant scales.
//! @param topk Int32 [T, 16] ascending selected block ids with -1 tail (kv head 0 of the head-major table).
//! @param out BF16 [T, 1024], written. q8 / sf, when given, receive the MXFP8 copy and its swizzled UE8M0 scales.
//! @param prewait Stage seq_lens, q and the request's block-table row before the grid dependency wait (same output).
//! @param extract LC8_EXTRACT: dequantize each K / V byte with fewer moves (same output); false keeps the plain dequant (same output).
void minimaxM3Sm107Tp8SparseDecodeLc8(torch::Tensor const& q, torch::Tensor const& k, torch::Tensor const& v,
    torch::Tensor const& kBlockScale, torch::Tensor const& vBlockScale, torch::Tensor const& kGlobalScale,
    torch::Tensor const& vGlobalScale, torch::Tensor const& topk, torch::Tensor const& blockTable,
    torch::Tensor const& seqLens, torch::Tensor& out, std::optional<torch::Tensor> q8, std::optional<torch::Tensor> sf,
    int64_t numSfKTiles, int64_t decodeQueryLen, double smScale, bool linearSoftmax, bool usePdl, bool prewait,
    std::optional<torch::Tensor> prefetchA, std::optional<torch::Tensor> prefetchB, std::optional<torch::Tensor> n1Self,
    std::optional<torch::Tensor> n1Next, std::optional<torch::Tensor> n1K, std::optional<torch::Tensor> n1V,
    std::optional<torch::Tensor> n1KScale, std::optional<torch::Tensor> n1VScale, bool identity, bool oneDiv,
    bool identityStep, bool extract)
{
    TORCH_CHECK(q.is_cuda(), "minimax_m3_sm107_tp8_sparse_decode_lc8: q must be a CUDA tensor");
    c10::cuda::CUDAGuard const deviceGuard{q.device()};
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 10,
        "minimax_m3_sm107_tp8_sparse_decode_lc8 requires an SM100-family GPU");
    checkBytes(q, "q");
    checkBytes(k, "k");
    checkBytes(v, "v");
    checkBytes(kBlockScale, "k_block_scale");
    checkBytes(vBlockScale, "v_block_scale");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kHeadDim && q.stride(2) == 1,
        "minimax_m3_sm107_tp8_sparse_decode_lc8: q must be [T, 8, 128] with unit last-dim stride");
    TORCH_CHECK(kGlobalScale.scalar_type() == torch::kFloat32 && vGlobalScale.scalar_type() == torch::kFloat32,
        "minimax_m3_sm107_tp8_sparse_decode_lc8: global scales must be float32");
    TORCH_CHECK(topk.scalar_type() == torch::kInt32 && topk.dim() == 2 && topk.size(1) == kTopK,
        "minimax_m3_sm107_tp8_sparse_decode_lc8: topk must be int32 [T, 16]");
    TORCH_CHECK(blockTable.scalar_type() == torch::kInt32 && seqLens.scalar_type() == torch::kInt32,
        "minimax_m3_sm107_tp8_sparse_decode_lc8: block_table and seq_lens must be int32");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.dim() == 2 && out.size(0) == q.size(0)
            && out.size(1) == kHeads * kHeadDim && out.stride(1) == 1,
        "minimax_m3_sm107_tp8_sparse_decode_lc8: out must be bfloat16 [T, 1024] with unit last-dim stride");
    TORCH_CHECK(
        q8.has_value() == sf.has_value(), "minimax_m3_sm107_tp8_sparse_decode_lc8: pass both q8 and sf, or neither");
    bool const mxfp8 = q8.has_value();
    if (mxfp8)
    {
        checkBytes(*q8, "q8");
        checkBytes(*sf, "sf");
        int64_t const tokens = q.size(0);
        TORCH_CHECK(numSfKTiles == 8 && q8->is_contiguous() && q8->numel() >= tokens * 1024,
            "sparse_decode_lc8: q8 must hold contiguous T * 1024 bytes with num_sf_k_tiles=8");
        TORCH_CHECK(sf->is_contiguous() && sf->numel() >= ((tokens + 127) / 128) * 128 * 32,
            "sparse_decode_lc8: sf must hold the padded 128-row MXFP8 scale tiles");
    }
    // The kernel dereferences every operand on q's device.
    for (torch::Tensor const* t : std::initializer_list<torch::Tensor const*>{
             &k, &v, &kBlockScale, &vBlockScale, &kGlobalScale, &vGlobalScale, &topk, &blockTable, &seqLens, &out})
    {
        TORCH_CHECK(
            t->device() == q.device(), "minimax_m3_sm107_tp8_sparse_decode_lc8: every operand must be on q's device");
    }
    for (std::optional<torch::Tensor> const* t : std::initializer_list<std::optional<torch::Tensor> const*>{
             &q8, &sf, &prefetchA, &prefetchB, &n1Self, &n1Next, &n1K, &n1V, &n1KScale, &n1VScale})
    {
        TORCH_CHECK(!t->has_value() || (*t)->device() == q.device(),
            "minimax_m3_sm107_tp8_sparse_decode_lc8: every optional operand must be on q's device");
    }

    TRTLLM_MV2_NS::kernels::minimaxM3Sm107Tp8::MinimaxM3Tp8SparseDecodeLc8Params prm{};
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
    TORCH_CHECK(
        decodeQueryLen > 0 && decodeQueryLen <= std::numeric_limits<int>::max() && q.size(0) % decodeQueryLen == 0,
        "sparse_decode: decode_query_len must be positive and divide the query token count");
    TORCH_CHECK(
        seqLens.device() == q.device() && seqLens.is_contiguous() && seqLens.numel() >= q.size(0) / decodeQueryLen,
        "sparse_decode: seq_lens must be contiguous and hold every request");
    prm.dql = static_cast<int>(decodeQueryLen);
    prm.sm_scale = static_cast<float>(smScale);
    prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    prm.out_stride = out.stride(0);
    prm.q8 = mxfp8 ? reinterpret_cast<uint8_t*>(q8->data_ptr()) : nullptr;
    prm.sf = mxfp8 ? reinterpret_cast<uint8_t*>(sf->data_ptr()) : nullptr;
    prm.num_sf_k_tiles = static_cast<int>(numSfKTiles);
    prm.identity = identity ? 1 : 0;
    prm.identity_step = (identity || identityStep) ? 1 : 0;
    prm.one_div = oneDiv ? 1 : 0;
    auto const prefetchRange = [](std::optional<torch::Tensor> const& t, uint8_t const*& ptr, int64_t& bytes)
    {
        ptr = nullptr;
        bytes = 0;
        if (t.has_value())
        {
            TORCH_CHECK(t->is_cuda() && t->is_contiguous(),
                "minimax_m3_sm107_tp8_sparse_decode_lc8: a prefetch range must be a contiguous CUDA tensor");
            ptr = reinterpret_cast<uint8_t const*>(t->data_ptr());
            bytes = t->numel() * static_cast<int64_t>(t->element_size());
        }
    };
    prefetchRange(prefetchA, prm.pf0, prm.pf0_bytes);
    prefetchRange(prefetchB, prm.pf1, prm.pf1_bytes);
    bool const n1 = n1Self.has_value();
    TORCH_CHECK(n1 == n1Next.has_value() && n1 == n1K.has_value() && n1 == n1V.has_value() && n1 == n1KScale.has_value()
            && n1 == n1VScale.has_value(),
        "minimax_m3_sm107_tp8_sparse_decode_lc8: pass all six next-layer prefetch tensors, or none");
    if (n1)
    {
        for (auto const* t : {&*n1Self, &*n1Next})
        {
            TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kInt32 && t->is_contiguous() && t->dim() == 2
                    && t->size(1) == kTopK && t->size(0) >= q.size(0),
                "minimax_m3_sm107_tp8_sparse_decode_lc8: the id buffers must be contiguous int32 [>= T, 16]");
        }
        TORCH_CHECK(n1K->stride(0) == k.stride(0) && n1V->stride(0) == v.stride(0)
                && n1KScale->stride(0) == kBlockScale.stride(0) && n1VScale->stride(0) == vBlockScale.stride(0)
                && n1K->size(0) == k.size(0),
            "minimax_m3_sm107_tp8_sparse_decode_lc8: the next layer's pools must have this layer's page strides");
        prm.n1_self = n1Self->data_ptr<int>();
        prm.n1_next = n1Next->data_ptr<int>();
        prm.n1_k = reinterpret_cast<uint8_t const*>(n1K->data_ptr());
        prm.n1_v = reinterpret_cast<uint8_t const*>(n1V->data_ptr());
        prm.n1_ksc = reinterpret_cast<uint8_t const*>(n1KScale->data_ptr());
        prm.n1_vsc = reinterpret_cast<uint8_t const*>(n1VScale->data_ptr());
        prm.n1_pages = n1K->size(0);
    }

    auto const stream = at::cuda::getCurrentCUDAStream(q.get_device());
    cudaError_t const err = TRTLLM_MV2_NS::kernels::minimaxM3Sm107Tp8::invokeSparseDecodeLc8m(
        prm, static_cast<int32_t>(q.size(0)), linearSoftmax, mxfp8, prewait, usePdl, stream, extract);
    TORCH_CHECK(err == cudaSuccess, "minimax_m3_sm107_tp8_sparse_decode_lc8 launch failed: ", cudaGetErrorString(err));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "minimax_m3_sm107_tp8_sparse_decode_lc8(Tensor q, Tensor k, Tensor v, Tensor k_block_scale, Tensor "
        "v_block_scale, "
        "Tensor k_global_scale, Tensor v_global_scale, Tensor topk, Tensor block_table, Tensor seq_lens, "
        "Tensor(a!) out, Tensor(b!)? q8, Tensor(c!)? sf, int num_sf_k_tiles, int decode_query_len, float sm_scale, "
        "bool linear_softmax, bool use_pdl, bool prewait, Tensor? prefetch_a=None, Tensor? prefetch_b=None, "
        "Tensor(d!)? n1_self=None, Tensor? n1_next=None, Tensor? n1_k=None, Tensor? n1_v=None, Tensor? "
        "n1_k_scale=None, Tensor? n1_v_scale=None, bool identity=False, bool one_div=False, bool identity_step=False, "
        "bool extract=True) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m3_sm107_tp8_sparse_decode_lc8", &TRTLLM_MV2_NS::torch_ext::minimaxM3Sm107Tp8SparseDecodeLc8);
}
