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

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/czieMoeMxPrefill.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cudaTypedefs.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace k = TRTLLM_MV2_NS::kernels;

//! czie served the w2 chunks with evict 5: partial store L2 evict_last (1) + weight TMA L2 evict_first (4).
constexpr int32_t kW2Evict = 5;

PFN_cuTensorMapEncodeTiled_v12000 getEncode()
{
    static PFN_cuTensorMapEncodeTiled_v12000 const fn = []()
    {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(p != nullptr, "czie_moe_mx: cuTensorMapEncodeTiled entry point");
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }();
    return fn;
}

//! Rows between consecutive experts in w's storage; w: 1-byte [E, N, K/2] with contiguous rows (a row-slice view of
//! a fused stack is fine).
int64_t expertRows(torch::Tensor const& w, char const* name)
{
    TORCH_CHECK(w.is_cuda() && w.dim() == 3 && w.element_size() == 1, name, " must be a 1-byte [E, N, K/2] CUDA tensor");
    int64_t const kh = w.size(2);
    TORCH_CHECK(w.stride(2) == 1 && w.stride(1) == kh && w.stride(0) % kh == 0 && w.stride(0) / kh >= w.size(1),
        name, " rows must be contiguous with an expert stride that is a whole number of rows");
    return w.stride(0) / kh;
}

//! s: the weight's UE8M0 scales as TRT-LLM stores them, 128x4-swizzled per expert (block_scale_interleave), viewed
//! as 1-byte [E, N * K/32]: expert stride es * K/32 bytes (es = the weight's rows per expert, a multiple of 128), N a
//! multiple of 128, K/32 a multiple of 4 (no padding), and the view starting on a 128-row tile of its storage (a
//! row-slice operand such as w1 = rows [I, 2I) of the fused w3_w1 block needs I % 128 == 0).
void checkScales(torch::Tensor const& s, torch::Tensor const& w, int64_t es, char const* name)
{
    int64_t const ks = w.size(2) * 2 / 32;
    int64_t const tile = 128 * ks;
    TORCH_CHECK(ks % 4 == 0 && es % 128 == 0 && w.size(1) % 128 == 0, name,
        ": the swizzled scale path needs K/32 % 4 == 0 and 128-row-aligned experts and rows");
    TORCH_CHECK(s.is_cuda() && s.dim() == 2 && s.element_size() == 1 && s.size(0) == w.size(0)
            && s.size(1) == w.size(1) * ks,
        name, " must be 1-byte [E, N * K/32] 128x4-swizzled UE8M0 scales matching its weight");
    TORCH_CHECK(s.stride(1) == 1 && s.stride(0) == es * ks && s.storage_offset() % tile == 0, name,
        " must have the weight's expert stride and start on a 128-row tile");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(s.data_ptr()) % 4 == 0, name, " must be 4-byte aligned");
}

CUtensorMap makeMap(void* ptr, int64_t rowsTotal, int64_t kh, int bn)
{
    // 2D map over [rowsTotal rows, 2 * kh elements] packed E2M1 bytes, box [bn rows, BK elements]
    CUtensorMap tm;
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(kh * 2), static_cast<cuuint64_t>(rowsTotal)};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(kh)};
    cuuint32_t box[2] = {static_cast<cuuint32_t>(k::kCzieMoeMxBK), static_cast<cuuint32_t>(bn)};
    cuuint32_t es[2] = {1, 1};
    CUresult const r = getEncode()(&tm, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 2, ptr, gdim, gstr, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "czie_moe_mx: cuTensorMapEncodeTiled(16U4_ALIGN16B) failed: ", static_cast<int>(r),
        " ptr ", ptr, " gdim {", static_cast<long long>(gdim[0]), ", ", static_cast<long long>(gdim[1]), "} gstride ",
        static_cast<long long>(gstr[0]), " box {", box[0], ", ", box[1], "}");
    return tm;
}

//! The weight's TMA map in GLOBAL memory, one 128-byte map per (weight view, bn), encoded and uploaded on first use and
//! kept for the process (the expert weights have static addresses; the map is a pure function of the key). czie idea
//! 480: __grid_constant__ map params make every TMA take a generic param address, which sm_120 lowers to a driver
//! call that raises the per-thread stack to 14.6 KB at first launch; a plain global pointer has neither. The upload
//! is a blocking copy, so the first call per (weight, bn) must not run under CUDA-graph capture: call
//! czie_moe_mx_prepare at load / warmup.
CUtensorMap const* mapDev(torch::Tensor const& w, int64_t es, int bn)
{
    using Key = std::tuple<uintptr_t, int64_t, int64_t, int64_t, int>;
    static std::mutex mu;
    static auto* cache = new std::map<Key, torch::Tensor>(); // never destroyed: no CUDA frees at exit
    int64_t const rowsTotal = (w.size(0) - 1) * es + w.size(1);
    Key const key{reinterpret_cast<uintptr_t>(w.data_ptr()), rowsTotal, w.size(2), static_cast<int64_t>(w.get_device()),
        bn};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache->find(key);
    if (it == cache->end())
    {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TLLM_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(w.get_device()), &status));
        TORCH_CHECK(status == cudaStreamCaptureStatusNone,
            "czie_moe_mx: TMA descriptor of a new weight requested during CUDA-graph capture; run czie_moe_mx_prepare "
            "for this layer before capture");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 32 == 0 && w.size(2) % 32 == 0,
            "czie_moe_mx: weight rows must be 32-byte aligned for the 16U4_ALIGN16B TMA");
        CUtensorMap const tm = makeMap(w.data_ptr(), rowsTotal, w.size(2), bn);
        torch::Tensor h = torch::empty({static_cast<int64_t>(sizeof(CUtensorMap))}, torch::dtype(torch::kUInt8));
        std::memcpy(h.data_ptr(), &tm, sizeof(CUtensorMap));
        torch::Tensor d = h.to(w.device());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(d.data_ptr()) % 64 == 0, "czie_moe_mx: tensor map alignment");
        it = cache->emplace(key, d).first;
    }
    return reinterpret_cast<CUtensorMap const*>(it->second.data_ptr());
}

void checkSm(torch::Tensor const& t)
{
    int const sm = tensorrt_llm::common::getSMVersion();
    TORCH_CHECK(sm / 10 == 12, "czie_moe_mx requires SM12x (built for 120f), got SM", sm);
    TORCH_CHECK(t.is_cuda(), "czie_moe_mx: CUDA tensors only");
}

int32_t numSms(torch::Tensor const& t)
{
    return at::cuda::getDeviceProperties(t.get_device())->multiProcessorCount;
}

template <typename T>
T const* cptr(torch::Tensor const& t)
{
    return reinterpret_cast<T const*>(t.data_ptr());
}

} // namespace

//! hq/hs (E4M3 [P, N] + UE8M0 [P, N/32], written in place for the rows of non-empty tiles) = the w13 GEMM of this
//! rank's sorted pairs with czie's fused epilogue (bf16 g / u, clamped SwiGLU, x route weight, bf16, 1x32 FP8 quant).
//! @param xq E4M3 [T, K] (1-byte view), @param xs UE8M0 [T, K/32]; @param rows int32 [P], @param tiles int32
//! [3 * nTiles] (route_device's w13 table at BM 64); @param w1, w3 1-byte [E, N, K/2] packed E2M1 (gate, up; row-slice
//! views of the fused w3_w1 stack are fine), @param s1, s3 their 128x4-swizzled UE8M0 scales [E, N * K/32] (see
//! checkScales);
//! @param wsel float32 [P]; @param limit SwiGLU clamp (none when <= 0).
void czieMoeMxW13(torch::Tensor const& xq, torch::Tensor const& xs, torch::Tensor const& rows,
    torch::Tensor const& tiles, int64_t nTiles, torch::Tensor const& w1, torch::Tensor const& s1,
    torch::Tensor const& w3, torch::Tensor const& s3, torch::Tensor const& wsel, torch::Tensor const& hq,
    torch::Tensor const& hs, double limit)
{
    checkSm(xq);
    int64_t const es = expertRows(w1, "w1");
    TORCH_CHECK(expertRows(w3, "w3") == es && w3.sizes() == w1.sizes(), "w1 and w3 must share shape and expert stride");
    checkScales(s1, w1, es, "s1");
    checkScales(s3, w3, es, "s3");
    int64_t const n = w1.size(1);
    int64_t const kk = w1.size(2) * 2;
    int64_t const p = rows.numel();
    TORCH_CHECK(kk % k::kCzieMoeMxBK == 0 && n % k::kCzieMoeMxW13BN == 0, "czie_moe_mx_w13: N % 64, K % 128");
    TORCH_CHECK(xq.dim() == 2 && xq.size(1) == kk && xq.element_size() == 1 && xq.is_contiguous()
            && reinterpret_cast<uintptr_t>(xq.data_ptr()) % 16 == 0,
        "xq must be a contiguous 16-byte aligned 1-byte [T, K] tensor");
    TORCH_CHECK(xs.dim() == 2 && xs.size(0) == xq.size(0) && xs.size(1) == kk / 32 && xs.element_size() == 1
            && xs.is_contiguous() && reinterpret_cast<uintptr_t>(xs.data_ptr()) % 4 == 0,
        "xs must be a contiguous 4-byte aligned uint8 [T, K/32] tensor");
    TORCH_CHECK(rows.scalar_type() == at::kInt && rows.is_contiguous(), "rows must be contiguous int32");
    TORCH_CHECK(tiles.scalar_type() == at::kInt && tiles.is_contiguous() && tiles.numel() >= 3 * nTiles,
        "tiles must be contiguous int32 [>= 3 * n_tiles]");
    TORCH_CHECK(wsel.scalar_type() == at::kFloat && wsel.is_contiguous() && wsel.numel() >= p,
        "wsel must be contiguous float32 [P]");
    TORCH_CHECK(hq.dim() == 2 && hq.size(0) >= p && hq.size(1) == n && hq.element_size() == 1 && hq.is_contiguous()
            && reinterpret_cast<uintptr_t>(hq.data_ptr()) % 16 == 0 && n % 16 == 0,
        "hq must be a contiguous 16-byte aligned 1-byte [P, N] tensor");
    TORCH_CHECK(hs.dim() == 2 && hs.size(0) >= p && hs.size(1) == n / 32 && hs.element_size() == 1 && hs.is_contiguous(),
        "hs must be a contiguous uint8 [P, N/32] tensor");
    c10::cuda::CUDAGuard const guard{xq.device()};
    k::CzieMoeMxW13Params params{};
    params.tm1 = mapDev(w1, es, k::kCzieMoeMxW13BN);
    params.tm3 = mapDev(w3, es, k::kCzieMoeMxW13BN);
    params.xq = cptr<uint8_t>(xq);
    params.xs = cptr<uint8_t>(xs);
    params.rows = cptr<int32_t>(rows);
    params.tiles = cptr<int32_t>(tiles);
    params.s1 = cptr<uint8_t>(s1);
    params.s3 = cptr<uint8_t>(s3);
    params.wsel = cptr<float>(wsel);
    params.hq = reinterpret_cast<uint8_t*>(hq.data_ptr());
    params.hs = reinterpret_cast<uint8_t*>(hs.data_ptr());
    params.limit = static_cast<float>(limit);
    params.n = static_cast<int32_t>(n);
    params.k = static_cast<int32_t>(kk);
    params.expertRows = static_cast<int32_t>(es);
    params.nTiles = nTiles;
    k::invokeCzieMoeMxW13(params, numSms(xq), at::cuda::getCurrentCUDAStream(xq.get_device()));
}

//! One w2 chunk: out[p, j * 128 + c] (FP32, j < nbc) = sum_k hq[p, k] * W2[e, (nb0 + j) * 128 + c, k] for the rows of
//! every non-empty tile. @param hq E4M3 [P, K] (1-byte view), @param hs UE8M0 [P, K/32]; @param tiles route_device's w2
//! table at BM 64; @param w2 1-byte [E, N, K/2], @param s2 its 128x4-swizzled UE8M0 scales [E, N * K/32]; @param out
//! float32 [>= P, >= nbc*128].
void czieMoeMxW2Chunk(torch::Tensor const& hq, torch::Tensor const& hs, torch::Tensor const& tiles, int64_t nTiles,
    torch::Tensor const& w2, torch::Tensor const& s2, torch::Tensor const& out, int64_t nb0, int64_t nbc)
{
    checkSm(hq);
    int64_t const es = expertRows(w2, "w2");
    checkScales(s2, w2, es, "s2");
    int64_t const n = w2.size(1);
    int64_t const kk = w2.size(2) * 2;
    TORCH_CHECK(kk % k::kCzieMoeMxBK == 0 && (kk / 32) % 4 == 0, "czie_moe_mx_w2_chunk: K % 128");
    TORCH_CHECK(hq.dim() == 2 && hq.size(1) == kk && hq.element_size() == 1 && hq.is_contiguous()
            && reinterpret_cast<uintptr_t>(hq.data_ptr()) % 16 == 0,
        "hq must be a contiguous 16-byte aligned 1-byte [P, K] tensor");
    TORCH_CHECK(hs.dim() == 2 && hs.size(0) == hq.size(0) && hs.size(1) == kk / 32 && hs.element_size() == 1
            && hs.is_contiguous() && reinterpret_cast<uintptr_t>(hs.data_ptr()) % 4 == 0,
        "hs must be a contiguous 4-byte aligned uint8 [P, K/32] tensor");
    TORCH_CHECK(tiles.scalar_type() == at::kInt && tiles.is_contiguous() && tiles.numel() >= 3 * nTiles,
        "tiles must be contiguous int32 [>= 3 * n_tiles]");
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.dim() == 2 && out.is_contiguous() && out.size(0) >= hq.size(0)
            && reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
        "out must be a contiguous 8-byte aligned float32 [>= P, C] tensor");
    TORCH_CHECK(n % k::kCzieMoeMxW2BN == 0 && nb0 >= 0 && nbc > 0 && (nb0 + nbc) * k::kCzieMoeMxW2BN <= n
            && out.size(1) >= nbc * k::kCzieMoeMxW2BN,
        "czie_moe_mx_w2_chunk: chunk range");
    c10::cuda::CUDAGuard const guard{hq.device()};
    k::CzieMoeMxW2Params params{};
    params.tm = mapDev(w2, es, k::kCzieMoeMxW2BN);
    params.hq = cptr<uint8_t>(hq);
    params.hs = cptr<uint8_t>(hs);
    params.tiles = cptr<int32_t>(tiles);
    params.s2 = cptr<uint8_t>(s2);
    params.out = reinterpret_cast<float*>(out.data_ptr());
    params.n = static_cast<int32_t>(n);
    params.k = static_cast<int32_t>(kk);
    params.expertRows = static_cast<int32_t>(es);
    params.nb0 = static_cast<int32_t>(nb0);
    params.nbc = static_cast<int32_t>(nbc);
    params.outStride = static_cast<int32_t>(out.size(1));
    params.evict = kW2Evict;
    params.nTiles = nTiles;
    k::invokeCzieMoeMxW2Chunk(params, numSms(hq), at::cuda::getCurrentCUDAStream(hq.get_device()));
}

//! Encode and upload the TMA descriptors one layer's prefill MoE uses (w1 / w3 at BN 64, w2 at BN 128), so no later
//! call (in particular none under CUDA-graph capture) has to.
void czieMoeMxPrepare(torch::Tensor const& w1, torch::Tensor const& w3, torch::Tensor const& w2)
{
    checkSm(w1);
    c10::cuda::CUDAGuard const guard{w1.device()};
    mapDev(w1, expertRows(w1, "w1"), k::kCzieMoeMxW13BN);
    mapDev(w3, expertRows(w3, "w3"), k::kCzieMoeMxW13BN);
    mapDev(w2, expertRows(w2, "w2"), k::kCzieMoeMxW2BN);
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "czie_moe_mx_w13(Tensor xq, Tensor xs, Tensor rows, Tensor tiles, int n_tiles, Tensor w1, Tensor s1, "
        "Tensor w3, Tensor s3, Tensor wsel, Tensor(a!) hq, Tensor(b!) hs, float limit) -> ()");
    m.def(
        "czie_moe_mx_w2_chunk(Tensor hq, Tensor hs, Tensor tiles, int n_tiles, Tensor w2, Tensor s2, Tensor(a!) out, "
        "int nb0, int nbc) -> ()");
    m.def("czie_moe_mx_prepare(Tensor w1, Tensor w3, Tensor w2) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("czie_moe_mx_w13", &TRTLLM_MV2_NS::torch_ext::czieMoeMxW13);
    m.impl("czie_moe_mx_w2_chunk", &TRTLLM_MV2_NS::torch_ext::czieMoeMxW2Chunk);
    m.impl("czie_moe_mx_prepare", &TRTLLM_MV2_NS::torch_ext::czieMoeMxPrepare);
}
