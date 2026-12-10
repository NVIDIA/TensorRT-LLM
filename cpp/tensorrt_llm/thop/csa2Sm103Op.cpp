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

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/csa2Sm103Kernels/csa2Sm103Kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ArrayRef.h>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <torch/library.h>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{

namespace csa2 = kernels::csa2Sm103;

template <typename T>
T* ptr(at::Tensor const& t)
{
    return static_cast<T*>(t.data_ptr());
}

bool aln(at::Tensor const& t, size_t a)
{
    return t.numel() == 0 || (reinterpret_cast<uintptr_t>(t.data_ptr()) % a) == 0;
}

int32_t i32(int64_t v, char const* c)
{
    TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int32_t>::max(), c, ": int32 overflow");
    return static_cast<int32_t>(v);
}

void chkC(at::Device d, char const* c, std::initializer_list<std::tuple<at::Tensor const*, at::ScalarType, int64_t>> ss)
{
    for (auto const& [t, dt, n] : ss)
        TORCH_CHECK(t->is_cuda() && t->device() == d && t->scalar_type() == dt && t->is_contiguous() && t->numel() >= n,
            c, ": contiguous CUDA contract violated");
}

void chk2d(at::Tensor const& t, at::Device d, at::ScalarType dt, int64_t minR, int64_t cols, bool cg, size_t a,
    int64_t sm, char const* c)
{
    TORCH_CHECK(t.is_cuda() && t.device() == d && t.scalar_type() == dt && t.dim() == 2 && t.size(0) >= minR
            && (cols < 0 || t.size(1) == cols) && (!cg || t.is_contiguous())
            && (sm == 0 || (t.stride(1) == 1 && (t.stride(0) % sm) == 0)) && (a == 0 || aln(t, a)),
        c, ": 2D CUDA contract violated");
}

int64_t chkTbl(at::Tensor const& t, at::Device d, int64_t minR, char const* c)
{
    chk2d(t, d, at::kInt, minR, -1, false, 0, 0, c);
    TORCH_CHECK(t.size(1) <= 1 || t.stride(1) == 1, c, ": unit column stride required");
    return t.size(0) > 1 ? t.stride(0) : t.size(1);
}

void csa2PrefixGatherSm103(at::Tensor const& pages, at::Tensor const& tbl, at::Tensor const& vis,
    at::Tensor const& desc, at::Tensor& kOut, at::Tensor& sOut, at::Tensor& vOut, at::Tensor& rOut, int64_t ps,
    int64_t maxPos)
{
    constexpr char const* k = "csa2_prefix_gather_sm103";
    auto const dev = pages.device();
    TORCH_CHECK(kOut.is_cuda() && kOut.device() == dev && kOut.is_contiguous() && kOut.dim() == 2 && kOut.size(1) == 64
            && (kOut.scalar_type() == at::kChar || kOut.scalar_type() == at::kByte) && desc.dim() == 2
            && desc.size(1) == 5 && rOut.dim() == 2 && rOut.size(0) == 5
            && (desc.size(0) > 0 || (kOut.size(0) == 0 && rOut.size(1) == 0)) && ps > 0 && aln(pages, 16)
            && aln(kOut, 16) && vis.is_cuda() && vis.device() == dev && vis.is_contiguous()
            && (rOut.size(1) == 0 || vis.numel() > 0)
            && (vis.scalar_type() == at::kInt || vis.scalar_type() == at::kLong) && vOut.is_cuda()
            && vOut.device() == dev && vOut.is_contiguous() && vOut.numel() >= kOut.size(0)
            && (vOut.scalar_type() == at::kBool || vOut.scalar_type() == at::kByte),
        k, ": invalid contract");
    int64_t const tk = kOut.size(0), tStr = chkTbl(tbl, dev, 0, k);
    chkC(dev, k, {{&pages, at::kByte, 0}, {&desc, at::kInt, 0}, {&sOut, at::kInt, tk}, {&rOut, at::kInt, 0}});
    c10::cuda::CUDAGuard const guard(dev);
    int64_t const cap = (static_cast<int64_t>(pages.numel()) * pages.element_size()) / (4LL * 64LL * 17LL) * 64LL;
    csa2::runPrefixGather(
        {ptr<uint32_t const>(pages), ptr<int32_t const>(tbl), ptr<int32_t const>(desc), vis.data_ptr(),
            ptr<uint32_t>(kOut), ptr<int32_t>(sOut), ptr<int32_t>(rOut), ptr<uint8_t>(vOut), i32(desc.size(0), k),
            i32(tbl.size(0), k), i32(tbl.size(1), k), i32(ps, k), i32(rOut.size(1), k), tStr, maxPos, cap, tk,
            vis.numel(), vis.scalar_type() == at::kInt},
        at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2SharedCompactWorklistSm103(std::vector<at::Tensor> const& ro, at::Tensor& swaS, at::Tensor& sel,
    at::Tensor& idx, at::Tensor& lens, at::Tensor& wlR, at::Tensor& wlS, at::Tensor& wlM, c10::IntArrayRef d,
    bool reuse, bool pre)
{
    constexpr char const* k = "csa2_shared_compact_worklist_sm103";
    TORCH_CHECK(ro.size() == 12 && d.size() == 8, k, ": bad arity");
    auto const &mp = ro[0], &sw = ro[1], &ml = ro[2], &ms = ro[3], &pos = ro[4], &tbl = ro[5];
    auto const dev = mp.device();
    chk2d(mp, dev, at::kByte, 0, csa2::kMainRowBytes, false, 16, 16, k);
    chk2d(sw, dev, at::kLong, 0, -1, false, 0, 0, k);
    int64_t const cnt = sw.size(0), reqN = i32(d[5], k), tStr = chkTbl(tbl, dev, 0, k);
    chk2d(idx, dev, at::kInt, cnt, i32(d[6], k), true, 0, 0, k);
    TORCH_CHECK(d[1] >= 1 && d[1] <= i32(d[0], k) && d[6] >= 1 && d[3] > 0 && ml.is_cuda() && ml.device() == dev
            && ml.dim() == 2 && ml.size(0) == cnt && (ml.scalar_type() == at::kInt || ml.scalar_type() == at::kLong)
            && (!pre
                || (ms.is_cuda() && ms.device() == dev && ms.scalar_type() == at::kLong && ms.dim() == 2
                    && ms.size(0) == cnt && ms.size(1) >= ml.size(1))),
        k, ": invalid contract");
    chkC(dev, k,
        {{&ro[6], at::kLong, cnt}, {&pos, at::kInt, cnt}, {&swaS, at::kLong, reqN}, {&ro[7], at::kLong, reqN},
            {&ro[8], at::kLong, reqN}, {&ro[9], at::kLong, reqN + 1}, {&ro[10], at::kLong, reqN + 1},
            {&ro[11], at::kLong, cnt}, {&sel, at::kInt, d[0]}, {&lens, at::kInt, cnt}, {&wlR, at::kInt, 0},
            {&wlS, at::kInt, wlR.numel()}, {&wlM, at::kInt, 4}});
    c10::cuda::CUDAGuard const guard(dev);
    int32_t const swW = i32(sw.size(1), k), mlW = i32(ml.size(1), k);
    csa2::SharedCompactWorklistParams p{ptr<uint8_t const>(mp), ml.data_ptr(), ptr<int64_t const>(sw),
        pre ? ptr<int64_t const>(ms) : nullptr,
        {ptr<int64_t const>(ro[6]), ptr<int64_t const>(ro[7]), ptr<int64_t const>(ro[8]), ptr<int64_t const>(ro[9]),
            ptr<int64_t const>(ro[10]), ptr<int64_t const>(ro[11])},
        ptr<int32_t const>(pos), ptr<int32_t const>(tbl), ptr<int64_t>(swaS), ptr<int32_t>(sel), ptr<int32_t>(idx),
        ptr<int32_t>(lens), {ptr<int32_t>(wlR), ptr<int32_t>(wlS), ptr<int32_t>(wlM)},
        {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]}, sw.stride(0), swW > 0 ? sw.stride(1) : 1,
        mlW > 0 ? ml.stride(0) : 0, mlW > 0 ? ml.stride(1) : 1, (pre && ms.size(1) > 0) ? ms.stride(0) : 0,
        (pre && ms.size(1) > 0) ? ms.stride(1) : 1, mp.size(0), mp.stride(0), tStr, i32(wlR.numel(), k), i32(cnt, k),
        swW, mlW, i32(tbl.size(0), k), i32(tbl.size(1), k), reuse, pre, ml.scalar_type() == at::kLong};
    csa2::runSharedCompactWorklist(p, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2SharedDecodeWorklistSm103(std::vector<at::Tensor> const& ro, at::Tensor& wlM, at::Tensor& bank,
    at::Tensor& bmm1, at::Tensor& bmm2, at::Tensor& cnt, at::Tensor& mSc, c10::IntArrayRef d, double smScale)
{
    constexpr char const* k = "csa2_shared_decode_worklist_sm103";
    TORCH_CHECK(ro.size() == 13 && d.size() == 6, k, ": bad arity");
    auto const &sp = ro[0], &mp = ro[1], &swp = ro[2], &mnp = ro[3];
    auto const dev = bank.device();
    chk2d(bank, dev, at::kFloat8_e4m3fn, 0, csa2::kHeadDim, true, 32, 0, k);
    chk2d(sp, dev, at::kByte, 0, csa2::kSwaRowBytes, false, 16, 16, k);
    chk2d(mp, dev, at::kByte, 0, csa2::kMainRowBytes, false, 16, 16, k);
    int64_t const rows = bank.size(0), reqN = i32(d[3], k);
    int64_t const swStr = chkTbl(swp, dev, reqN, k), mnStr = chkTbl(mnp, dev, reqN, k);
    TORCH_CHECK(d[0] >= 1 && d[0] <= rows && (d[5] == 0 || d[5] == 1) && d[1] > 0 && d[2] > 0, k, ": bad dims");
    chkC(dev, k,
        {{&ro[4], at::kLong, reqN}, {&ro[5], at::kLong, reqN + 1}, {&ro[6], at::kLong, reqN + 1},
            {&ro[7], at::kInt, rows}, {&ro[8], at::kInt, 0}, {&ro[9], at::kInt, ro[8].numel()}, {&wlM, at::kInt, 4},
            {&ro[10], at::kFloat, 1}, {&ro[11], at::kFloat, 1}, {&ro[12], at::kFloat, 1}, {&bmm1, at::kFloat, 2},
            {&bmm2, at::kFloat, 1}, {&cnt, at::kUInt32, 1}, {&mSc, at::kInt, 2}});
    c10::cuda::CUDAGuard const guard(dev);
    csa2::SharedDecodeWorklistParams p{ptr<uint8_t const>(sp), ptr<uint8_t const>(mp), ptr<int32_t const>(swp),
        ptr<int32_t const>(mnp), ptr<int32_t const>(ro[7]), ptr<int32_t const>(ro[8]), ptr<int32_t const>(ro[9]),
        {ptr<int64_t const>(ro[4]), ptr<int64_t const>(ro[5]), ptr<int64_t const>(ro[6])},
        {ptr<float const>(ro[10]), ptr<float const>(ro[11]), ptr<float const>(ro[12])}, ptr<int32_t>(wlM),
        ptr<int32_t>(mSc), ptr<uint8_t>(bank), ptr<float>(bmm1), ptr<float>(bmm2), ptr<uint32_t>(cnt),
        {d[0], d[1], d[2], d[3], d[4], d[5]}, sp.size(0), sp.stride(0), mp.size(0), mp.stride(0), swStr, mnStr,
        i32(rows, k), i32(swp.size(1), k), i32(mnp.size(1), k), i32(ro[8].numel(), k), static_cast<float>(smScale)};
    csa2::runSharedDecodeWorklist(p, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor csa2GatherRmsNormBf16D512Sm103(at::Tensor const& src, at::Tensor const& idx, at::Tensor const& w, double eps)
{
    constexpr char const* k = "csa2_gather_rmsnorm_bf16_d512_sm103";
    auto const dev = src.device();
    int64_t const n = idx.numel();
    chk2d(src, dev, at::kBFloat16, n > 0 ? 1 : 0, csa2::kHeadDim, false, 32, 16, k);
    chkC(dev, k, {{&w, at::kBFloat16, csa2::kHeadDim}});
    TORCH_CHECK(w.numel() == csa2::kHeadDim && aln(w, 16) && idx.is_cuda() && idx.device() == dev && idx.dim() == 1
            && idx.is_contiguous() && (idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong),
        k, ": invalid weight or indices");
    c10::cuda::CUDAGuard const guard(dev);
    at::Tensor out = at::empty({n, csa2::kHeadDim}, src.options());
    if (n > 0)
    {
        TORCH_CHECK(aln(out, 32), k, ": 32-B output alignment required");
        csa2::runGatherRmsNormBf16D512(src.data_ptr(), idx.data_ptr(), idx.scalar_type() == at::kLong, w.data_ptr(),
            out.data_ptr(), n, src.size(0), src.stride(0), static_cast<float>(eps),
            at::cuda::getCurrentCUDAStream(dev.index()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

} // namespace
} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("csa2_aux_sm103_supported() -> bool", &tensorrt_llm::kernels::csa2Sm103::isSupported);
    m.def(
        "csa2_prefix_gather_sm103(Tensor pages, Tensor table, Tensor visible, Tensor descriptors, Tensor(a!) keys_out, "
        "Tensor(b!) scales_out, Tensor(c!) valid_out, Tensor(d!) rows_out, int page_size, int max_positions) -> ()");
    m.def(
        "csa2_shared_compact_worklist_sm103(Tensor[] ro, Tensor(a!) swa_starts, Tensor(b!) selected, Tensor(c!) "
        "indices, Tensor(d!) lengths, Tensor(e!) wl_rows, Tensor(f!) wl_slots, Tensor(g!) wl_meta, int[] dims, "
        "bool reuse_main, bool premapped) -> ()");
    m.def(
        "csa2_shared_decode_worklist_sm103(Tensor[] ro, Tensor(a!) wl_meta, Tensor(b!) bank, Tensor(c!) bmm1_scale, "
        "Tensor(d!) bmm2_scale, Tensor(e!) counter, Tensor(f!) main_scales, int[] dims, float softmax_scale) -> ()");
    m.def("csa2_gather_rmsnorm_bf16_d512_sm103(Tensor src, Tensor indices, Tensor weight, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("csa2_prefix_gather_sm103", &tensorrt_llm::torch_ext::csa2PrefixGatherSm103);
    m.impl("csa2_shared_compact_worklist_sm103", &tensorrt_llm::torch_ext::csa2SharedCompactWorklistSm103);
    m.impl("csa2_shared_decode_worklist_sm103", &tensorrt_llm::torch_ext::csa2SharedDecodeWorklistSm103);
    m.impl("csa2_gather_rmsnorm_bf16_d512_sm103", &tensorrt_llm::torch_ext::csa2GatherRmsNormBf16D512Sm103);
}
