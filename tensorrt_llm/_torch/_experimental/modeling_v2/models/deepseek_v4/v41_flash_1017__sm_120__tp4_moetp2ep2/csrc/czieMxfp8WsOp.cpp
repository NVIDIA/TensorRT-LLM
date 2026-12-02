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

// Host side of czie's mxfp8_ws (recipes/deepseek_v41/kernels/mxfp8_ws.cu `mxfp8_ws_mm`, main 217fcdc4): operand
// checks, host-encoded tensor maps (passed by value in the launch params; no device memory), launch. The checks and
// map parameters are czie's.

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/czieMxfp8Ws.h"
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
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace k = TRTLLM_MV2_NS::kernels;

constexpr int64_t kBM = k::kCzieMxfp8WsBM;

PFN_cuTensorMapEncodeTiled_v12000 getEncode()
{
    static PFN_cuTensorMapEncodeTiled_v12000 const fn = []()
    {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(p != nullptr, "czie_mxfp8_ws: cuTensorMapEncodeTiled entry point");
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }();
    return fn;
}

//! [rows, cols] uint8 with row stride ld bytes -> box [boxRows, bk], SWIZZLE_{bk}B
CUtensorMap makeMap(void const* ptr, int64_t rows, int64_t cols, int64_t ld, int boxRows, int bk)
{
    CUtensorMap tm;
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(ld)};
    cuuint32_t box[2] = {static_cast<cuuint32_t>(bk), static_cast<cuuint32_t>(boxRows)};
    cuuint32_t es[2] = {1, 1};
    CUresult const r = getEncode()(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), gdim, gstr, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, bk == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "czie_mxfp8_ws: cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
    return tm;
}

//! out [rows, cols] BF16, row stride ld bytes -> box [128 rows, 64 cols], SWIZZLE_128B (TMA-store epilogue)
CUtensorMap makeOutMap(void const* ptr, int64_t rows, int64_t cols, int64_t ld)
{
    CUtensorMap tm;
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(ld)};
    cuuint32_t box[2] = {64, static_cast<cuuint32_t>(kBM)};
    cuuint32_t es[2] = {1, 1};
    CUresult const r = getEncode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), gdim, gstr, box,
        es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "czie_mxfp8_ws: cuTensorMapEncodeTiled(out) failed: ", static_cast<int>(r));
    return tm;
}

//! Weight maps: encoded once per (pointer, shape, stride, box, device) on the host and kept for the process (a map is
//! a pure function of its key; it is copied by value into each launch's params).
CUtensorMap weightMap(torch::Tensor const& w, int bn, int bk)
{
    using Key = std::tuple<uintptr_t, int64_t, int64_t, int64_t, int, int, int>;
    static std::mutex mu;
    static auto* cache = new std::map<Key, CUtensorMap>();
    Key const key{reinterpret_cast<uintptr_t>(w.data_ptr()), w.size(0), w.size(1), w.stride(0), bn, bk,
        static_cast<int>(w.get_device())};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache->find(key);
    if (it == cache->end())
    {
        it = cache->emplace(key, makeMap(w.data_ptr(), w.size(0), w.size(1), w.stride(0), bn, bk)).first;
    }
    return it->second;
}

} // namespace

//! out[i] (BF16 [M, N], written in place) = xq[i] [M, K] E4M3 @ w[i] [N, K]^T E4M3 for up to 8 problems in one
//! persistent launch. xq[i]: 1-byte [M, K] (row stride a multiple of 16); xs[i]: its flat 128x4-swizzled UE8M0 scales
//! (TRT-LLM mxfp8_quantize(x, True) / quant.quant_act(x, swizzle=True)); w[i]: 1-byte [N, K] (row stride a multiple of
//! 16); s[i]: raw UE8M0 [N/32, K/32] (last dim contiguous); out[i]: BF16 [M, N] (last dim contiguous, any row stride).
//! (bn, bk, stages, epi) in (128, 128, 3, 0), (128, 64, 4, 1), (128, 128, 2, 1), (256, 128, 2, 0); epi 1 is the
//! TMA-store epilogue (out rows 16-byte aligned). ctas: persistent CTAs (0: the SM count).
void czieMxfp8WsMm(std::vector<torch::Tensor> const& xq, std::vector<torch::Tensor> const& xs,
    std::vector<torch::Tensor> const& w, std::vector<torch::Tensor> const& s, std::vector<torch::Tensor> const& out,
    int64_t bn, int64_t bk, int64_t stages, int64_t epi, int64_t ctas)
{
    int const np = static_cast<int>(xq.size());
    TORCH_CHECK(np >= 1 && np <= k::kCzieMxfp8WsMaxProblems && static_cast<int>(xs.size()) == np
            && static_cast<int>(w.size()) == np && static_cast<int>(s.size()) == np
            && static_cast<int>(out.size()) == np,
        "czie_mxfp8_ws: 1..8 problems, one of each operand per problem");
    TORCH_CHECK(k::czieMxfp8WsConfigSupported(static_cast<int32_t>(bn), static_cast<int32_t>(bk),
                    static_cast<int32_t>(stages), epi != 0),
        "czie_mxfp8_ws: (bn, bk, stages, epi) in (128,128,3,0), (128,64,4,1), (128,128,2,1), (256,128,2,0)");
    TORCH_CHECK(xq[0].is_cuda(), "czie_mxfp8_ws: CUDA tensors only");
    int const sm = tensorrt_llm::common::getSMVersion();
    TORCH_CHECK(sm / 10 == 12, "czie_mxfp8_ws requires SM12x (built for 120f), got SM", sm);
    c10::cuda::CUDAGuard const guard{xq[0].device()};
    int const dev = static_cast<int>(xq[0].get_device());
    k::CzieMxfp8WsParams params;
    std::memset(&params, 0, sizeof(params));
    int64_t total = 0;
    for (int i = 0; i < np; ++i)
    {
        torch::Tensor const& a = xq[i];
        torch::Tensor const& x = xs[i];
        torch::Tensor const& b = w[i];
        torch::Tensor const& sc = s[i];
        torch::Tensor const& o = out[i];
        TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && sc.dim() == 2 && o.dim() == 2 && x.dim() == 1,
            "czie_mxfp8_ws: ranks");
        TORCH_CHECK(a.element_size() == 1 && b.element_size() == 1 && sc.element_size() == 1 && x.element_size() == 1
                && o.scalar_type() == at::kBFloat16,
            "czie_mxfp8_ws: dtypes");
        int64_t const M = a.size(0), K = a.size(1), N = b.size(0);
        TORCH_CHECK(b.size(1) == K && K % 128 == 0 && N % bn == 0 && M > 0, "czie_mxfp8_ws: shapes (K % 128, N % bn)");
        TORCH_CHECK(o.size(0) == M && o.size(1) == N && o.stride(1) == 1 && (o.stride(0) % 2) == 0
                && (reinterpret_cast<uintptr_t>(o.data_ptr()) % 4) == 0,
            "czie_mxfp8_ws: out [M, N], last dim contiguous, 4-byte bf16x2 stores");
        TORCH_CHECK(a.stride(1) == 1 && (a.stride(0) % 16) == 0 && (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16) == 0,
            "czie_mxfp8_ws: A");
        TORCH_CHECK(b.stride(1) == 1 && (b.stride(0) % 16) == 0 && (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16) == 0,
            "czie_mxfp8_ws: W");
        TORCH_CHECK(sc.size(0) * 32 >= N && sc.size(1) == K / 32 && sc.stride(1) == 1 && (sc.stride(0) % 4) == 0
                && (reinterpret_cast<uintptr_t>(sc.data_ptr()) % 4) == 0,
            "czie_mxfp8_ws: weight scales [N/32, K/32], u32-aligned rows");
        int64_t const MT = (M + kBM - 1) / kBM;
        TORCH_CHECK(x.is_contiguous() && x.numel() >= MT * kBM * (K / 32)
                && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
            "czie_mxfp8_ws: swizzled activation scales");
        TORCH_CHECK(a.get_device() == dev && b.get_device() == dev && o.get_device() == dev && x.get_device() == dev
                && sc.get_device() == dev,
            "czie_mxfp8_ws: one device");
        params.ma[i] = makeMap(a.data_ptr(), M, K, a.stride(0), static_cast<int>(kBM), static_cast<int>(bk));
        params.mb[i] = weightMap(b, static_cast<int>(bn), static_cast<int>(bk));
        if (epi)
        {
            TORCH_CHECK((o.stride(0) % 8) == 0 && (reinterpret_cast<uintptr_t>(o.data_ptr()) % 16) == 0,
                "czie_mxfp8_ws: TMA-store epilogue needs 16-byte aligned out rows");
            params.mo[i] = makeOutMap(o.data_ptr(), M, N, o.stride(0) * 2);
        }
        k::CzieMxfp8WsProblem& q = params.p[i];
        q.sfa = reinterpret_cast<uint8_t const*>(x.data_ptr());
        q.sfb = reinterpret_cast<uint8_t const*>(sc.data_ptr());
        q.out = reinterpret_cast<__nv_bfloat16*>(o.data_ptr());
        q.sfb_ld = sc.stride(0);
        q.ldo = o.stride(0);
        q.M = static_cast<int>(M);
        q.N = static_cast<int>(N);
        q.K = static_cast<int>(K);
        q.MT = static_cast<int>(MT);
        q.tile0 = static_cast<int>(total);
        int64_t const tiles = MT * (N / bn);
        TORCH_CHECK(total + tiles < (int64_t(1) << 31), "czie_mxfp8_ws: tiles");
        total += tiles;
    }
    params.np = np;
    params.total = static_cast<int>(total);
    int32_t const numCtas
        = ctas > 0 ? static_cast<int32_t>(ctas) : at::cuda::getDeviceProperties(dev)->multiProcessorCount;
    k::invokeCzieMxfp8Ws(params, static_cast<int32_t>(bn), static_cast<int32_t>(bk), static_cast<int32_t>(stages),
        epi != 0, numCtas, at::cuda::getCurrentCUDAStream(dev));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "czie_mxfp8_ws_mm(Tensor[] xq, Tensor[] xs, Tensor[] w, Tensor[] s, Tensor(a!)[] out, int bn, int bk, "
        "int stages, int epi, int ctas) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("czie_mxfp8_ws_mm", &TRTLLM_MV2_NS::torch_ext::czieMxfp8WsMm);
}
