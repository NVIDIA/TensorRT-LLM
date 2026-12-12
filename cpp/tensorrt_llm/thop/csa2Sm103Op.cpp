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

int32_t i32(int64_t v, char const* op, char const* field)
{
    TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int32_t>::max(), op, ": ", field, " out of int32 range (", v, ")");
    return static_cast<int32_t>(v);
}

void chkC(at::Device d, char const* op,
    std::initializer_list<std::tuple<char const*, at::Tensor const*, at::ScalarType, int64_t>> ss)
{
    for (auto const& [name, t, dt, n] : ss)
    {
        TORCH_CHECK(t->is_cuda() && t->device() == d, op, ": ", name, " must be on CUDA device ", d);
        TORCH_CHECK(t->scalar_type() == dt, op, ": ", name, " expected dtype ", dt, ", got ", t->scalar_type());
        TORCH_CHECK(t->is_contiguous(), op, ": ", name, " must be contiguous");
        TORCH_CHECK(t->numel() >= n, op, ": ", name, " requires at least ", n, " elements, got ", t->numel());
    }
}

void chk2d(at::Tensor const& t, at::Device d, at::ScalarType dt, int64_t minR, int64_t cols, bool cg, size_t a,
    int64_t sm, char const* op, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.device() == d, op, ": ", name, " must be on CUDA device ", d);
    TORCH_CHECK(t.scalar_type() == dt, op, ": ", name, " expected dtype ", dt, ", got ", t.scalar_type());
    TORCH_CHECK(t.dim() == 2, op, ": ", name, " must be 2D, got dim=", t.dim());
    TORCH_CHECK(t.size(0) >= minR, op, ": ", name, " requires at least ", minR, " rows, got ", t.size(0));
    TORCH_CHECK(cols < 0 || t.size(1) == cols, op, ": ", name, " expected ", cols, " cols, got ", t.size(1));
    TORCH_CHECK(!cg || t.is_contiguous(), op, ": ", name, " must be contiguous");
    TORCH_CHECK(sm == 0 || (t.stride(1) == 1 && (t.stride(0) % sm) == 0), op, ": ", name,
        " requires unit col stride and row stride multiple of ", sm);
    TORCH_CHECK(a == 0 || aln(t, a), op, ": ", name, " requires ", a, "-byte alignment");
}

int64_t chkTbl(at::Tensor const& t, at::Device d, int64_t minR, char const* op, char const* name)
{
    chk2d(t, d, at::kInt, minR, -1, false, 0, 0, op, name);
    TORCH_CHECK(t.size(1) <= 1 || t.stride(1) == 1, op, ": ", name, " requires unit column stride");
    return t.size(0) > 1 ? t.stride(0) : t.size(1);
}

void csa2PrefixGatherSm103(at::Tensor const& pages, at::Tensor const& tbl, at::Tensor const& vis,
    at::Tensor const& desc, at::Tensor& kOut, at::Tensor& sOut, at::Tensor& vOut, at::Tensor& rOut, int64_t ps,
    int64_t maxPos)
{
    constexpr char const* k = "csa2_prefix_gather_sm103";
    auto const dev = pages.device();
    TORCH_CHECK(ps > 0, k, ": page_size must be positive, got ", ps);
    TORCH_CHECK(aln(pages, 16), k, ": pages must be 16-byte aligned");
    TORCH_CHECK(kOut.is_cuda() && kOut.device() == dev && kOut.is_contiguous() && kOut.dim() == 2 && kOut.size(1) == 64
            && (kOut.scalar_type() == at::kChar || kOut.scalar_type() == at::kByte) && aln(kOut, 16),
        k, ": keys_out must be contiguous 16-byte-aligned [N, 64] int8/uint8 on ", dev);
    TORCH_CHECK(desc.dim() == 2 && desc.size(1) == csa2::kPrefixDescWidth, k, ": descriptors must have shape [P, ",
        csa2::kPrefixDescWidth, "]");
    TORCH_CHECK(rOut.dim() == 2 && rOut.size(0) == csa2::kPrefixDescWidth, k, ": rows_out must have shape [",
        csa2::kPrefixDescWidth, ", R]");
    TORCH_CHECK(desc.size(0) > 0 || (kOut.size(0) == 0 && rOut.size(1) == 0), k,
        ": nonempty keys_out/rows_out require at least one descriptor");
    TORCH_CHECK(vis.is_cuda() && vis.device() == dev && vis.is_contiguous()
            && (vis.scalar_type() == at::kInt || vis.scalar_type() == at::kLong)
            && (rOut.size(1) == 0 || vis.numel() > 0),
        k, ": visible must be contiguous int32/int64 on ", dev);
    TORCH_CHECK(vOut.is_cuda() && vOut.device() == dev && vOut.is_contiguous() && vOut.numel() >= kOut.size(0)
            && (vOut.scalar_type() == at::kBool || vOut.scalar_type() == at::kByte),
        k, ": valid_out must be contiguous bool/uint8 with at least ", kOut.size(0), " elements");
    int64_t const tk = kOut.size(0);
    int64_t const tStr = chkTbl(tbl, dev, 0, k, "table");
    chkC(dev, k,
        {{"pages", &pages, at::kByte, 0}, {"descriptors", &desc, at::kInt, 0}, {"scales_out", &sOut, at::kInt, tk},
            {"rows_out", &rOut, at::kInt, 0}});
    c10::cuda::CUDAGuard const guard(dev);
    int64_t const cap = (static_cast<int64_t>(pages.numel()) * pages.element_size()) / (4LL * 64LL * 17LL) * 64LL;
    csa2::PrefixGatherParams const params{
        .pages = ptr<uint32_t const>(pages),
        .table = ptr<int32_t const>(tbl),
        .descriptors = ptr<int32_t const>(desc),
        .visible = vis.data_ptr(),
        .keysOut = ptr<uint32_t>(kOut),
        .scalesOut = ptr<int32_t>(sOut),
        .rowsOut = ptr<int32_t>(rOut),
        .validOut = ptr<uint8_t>(vOut),
        .pieces = i32(desc.size(0), k, "descriptors.size(0)"),
        .tableRows = i32(tbl.size(0), k, "table.size(0)"),
        .columns = i32(tbl.size(1), k, "table.size(1)"),
        .pageSize = i32(ps, k, "page_size"),
        .rows = i32(rOut.size(1), k, "rows_out.size(1)"),
        .tableStride = tStr,
        .maxPositions = maxPos,
        .capacity = cap,
        .totalKeys = tk,
        .visibleLen = vis.numel(),
        .visibleInt32 = vis.scalar_type() == at::kInt,
    };
    csa2::runPrefixGather(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2SharedCompactWorklistSm103(std::vector<at::Tensor> const& ro, at::Tensor& swaS, at::Tensor& sel,
    at::Tensor& idx, at::Tensor& lens, at::Tensor& wlR, at::Tensor& wlS, at::Tensor& wlM, c10::IntArrayRef d,
    bool reuse, bool pre)
{
    constexpr char const* k = "csa2_shared_compact_worklist_sm103";
    TORCH_CHECK(ro.size() == 12, k, ": expected 12 read-only tensors in ro, got ", ro.size());
    TORCH_CHECK(d.size() == 8, k, ": expected 8 integers in dims, got ", d.size());
    auto const &mp = ro[0], &sw = ro[1], &ml = ro[2], &ms = ro[3], &pos = ro[4], &tbl = ro[5];
    auto const dev = mp.device();
    chk2d(mp, dev, at::kByte, 0, csa2::kMainRowBytes, false, 16, 16, k, "main_pool");
    chk2d(sw, dev, at::kLong, 0, -1, false, 0, 0, k, "swa_slots");
    int64_t const cnt = sw.size(0);
    int64_t const reqN = i32(d[5], k, "num_requests");
    int64_t const tStr = chkTbl(tbl, dev, 0, k, "main_table");
    chk2d(idx, dev, at::kInt, cnt, i32(d[6], k, "index_capacity"), true, 0, 0, k, "indices");
    TORCH_CHECK(
        d[1] >= 1 && d[1] <= i32(d[0], k, "bank_rows"), k, ": main_base (", d[1], ") must be in [1, ", d[0], "]");
    TORCH_CHECK(d[6] >= 1, k, ": index_capacity must be >= 1, got ", d[6]);
    TORCH_CHECK(d[3] > 0, k, ": main_page_size must be positive, got ", d[3]);
    TORCH_CHECK(ml.is_cuda() && ml.device() == dev && ml.dim() == 2 && ml.size(0) == cnt
            && (ml.scalar_type() == at::kInt || ml.scalar_type() == at::kLong),
        k, ": main_logical must be 2D int32/int64 with ", cnt, " rows on ", dev);
    TORCH_CHECK(!pre
            || (ms.is_cuda() && ms.device() == dev && ms.scalar_type() == at::kLong && ms.dim() == 2
                && ms.size(0) == cnt && ms.size(1) >= ml.size(1)),
        k, ": premapped main_slots must be 2D int64 matching main_logical on ", dev);
    chkC(dev, k,
        {{"query_requests", &ro[6], at::kLong, cnt}, {"query_positions", &pos, at::kInt, cnt},
            {"swa_starts", &swaS, at::kLong, reqN}, {"swa_first", &ro[7], at::kLong, reqN},
            {"swa_floors", &ro[8], at::kLong, reqN}, {"swa_offsets", &ro[9], at::kLong, reqN + 1},
            {"main_offsets", &ro[10], at::kLong, reqN + 1}, {"visible", &ro[11], at::kLong, cnt},
            {"selected", &sel, at::kInt, d[0]}, {"lengths", &lens, at::kInt, cnt}, {"wl_rows", &wlR, at::kInt, 0},
            {"wl_slots", &wlS, at::kInt, wlR.numel()}, {"wl_meta", &wlM, at::kInt, 4}});
    c10::cuda::CUDAGuard const guard(dev);
    int32_t const swW = i32(sw.size(1), k, "swa_slots.size(1)");
    int32_t const mlW = i32(ml.size(1), k, "main_logical.size(1)");
    csa2::SharedCompactWorklistParams const params{
        .mainPool = ptr<uint8_t const>(mp),
        .mainLogical = ml.data_ptr(),
        .swaSlots = ptr<int64_t const>(sw),
        .mainSlots = pre ? ptr<int64_t const>(ms) : nullptr,
        .p64 = {ptr<int64_t const>(ro[6]), ptr<int64_t const>(ro[7]), ptr<int64_t const>(ro[8]),
            ptr<int64_t const>(ro[9]), ptr<int64_t const>(ro[10]), ptr<int64_t const>(ro[11])},
        .positions = ptr<int32_t const>(pos),
        .table = ptr<int32_t const>(tbl),
        .swaStarts = ptr<int64_t>(swaS),
        .selected = ptr<int32_t>(sel),
        .indices = ptr<int32_t>(idx),
        .lengths = ptr<int32_t>(lens),
        .wl = {ptr<int32_t>(wlR), ptr<int32_t>(wlS), ptr<int32_t>(wlM)},
        .d = {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]},
        .swaRs = sw.stride(0),
        .swaCs = swW > 0 ? sw.stride(1) : 1,
        .mainRs = mlW > 0 ? ml.stride(0) : 0,
        .mainCs = mlW > 0 ? ml.stride(1) : 1,
        .slotRs = (pre && ms.size(1) > 0) ? ms.stride(0) : 0,
        .slotCs = (pre && ms.size(1) > 0) ? ms.stride(1) : 1,
        .mainCapacity = mp.size(0),
        .mainStride = mp.stride(0),
        .tableStride = tStr,
        .wlCap = i32(wlR.numel(), k, "wl_rows.numel()"),
        .count = i32(cnt, k, "count"),
        .swaWidth = swW,
        .mainWidth = mlW,
        .tableRows = i32(tbl.size(0), k, "main_table.size(0)"),
        .tableCols = i32(tbl.size(1), k, "main_table.size(1)"),
        .reuseMain = reuse,
        .premapped = pre,
        .logicalInt64 = ml.scalar_type() == at::kLong,
    };
    csa2::runSharedCompactWorklist(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2SharedDecodeWorklistSm103(std::vector<at::Tensor> const& ro, at::Tensor& wlM, at::Tensor& bank,
    at::Tensor& bmm1, at::Tensor& bmm2, at::Tensor& cnt, at::Tensor& mSc, c10::IntArrayRef d, double smScale)
{
    constexpr char const* k = "csa2_shared_decode_worklist_sm103";
    TORCH_CHECK(ro.size() == 13, k, ": expected 13 read-only tensors in ro, got ", ro.size());
    TORCH_CHECK(d.size() == 6, k, ": expected 6 integers in dims, got ", d.size());
    auto const &sp = ro[0], &mp = ro[1], &swp = ro[2], &mnp = ro[3];
    auto const dev = bank.device();
    chk2d(bank, dev, at::kFloat8_e4m3fn, 0, csa2::kHeadDim, true, 32, 0, k, "bank");
    chk2d(sp, dev, at::kByte, 0, csa2::kSwaRowBytes, false, 16, 16, k, "swa_pool");
    chk2d(mp, dev, at::kByte, 0, csa2::kMainRowBytes, false, 16, 16, k, "main_pool");
    int64_t const rows = bank.size(0);
    int64_t const reqN = i32(d[3], k, "num_requests");
    int64_t const swStr = chkTbl(swp, dev, reqN, k, "swa_pages");
    int64_t const mnStr = chkTbl(mnp, dev, reqN, k, "main_pages");
    TORCH_CHECK(d[0] >= 1 && d[0] <= rows, k, ": main_base (", d[0], ") must be in [1, ", rows, "]");
    TORCH_CHECK(d[1] > 0 && d[2] > 0, k, ": swa_page_size (", d[1], ") and main_page_size (", d[2], ") must be > 0");
    TORCH_CHECK(d[5] == 0 || d[5] == 1, k, ": parity must be 0 or 1, got ", d[5]);
    chkC(dev, k,
        {{"swa_starts", &ro[4], at::kLong, reqN}, {"swa_offsets", &ro[5], at::kLong, reqN + 1},
            {"main_offsets", &ro[6], at::kLong, reqN + 1}, {"selected", &ro[7], at::kInt, rows},
            {"wl_rows", &ro[8], at::kInt, 0}, {"wl_slots", &ro[9], at::kInt, ro[8].numel()},
            {"wl_meta", &wlM, at::kInt, 4}, {"kv_scale_orig_quant", &ro[10], at::kFloat, 1},
            {"q_scale_quant_orig", &ro[11], at::kFloat, 1}, {"kv_scale_quant_orig", &ro[12], at::kFloat, 1},
            {"bmm1_scale", &bmm1, at::kFloat, 2}, {"bmm2_scale", &bmm2, at::kFloat, 1},
            {"counter", &cnt, at::kUInt32, 1}, {"main_scales", &mSc, at::kInt, 2}});
    c10::cuda::CUDAGuard const guard(dev);
    csa2::SharedDecodeWorklistParams const params{
        .swaPool = ptr<uint8_t const>(sp),
        .mainPool = ptr<uint8_t const>(mp),
        .swaPages = ptr<int32_t const>(swp),
        .mainPages = ptr<int32_t const>(mnp),
        .selected = ptr<int32_t const>(ro[7]),
        .wlRows = ptr<int32_t const>(ro[8]),
        .wlSlots = ptr<int32_t const>(ro[9]),
        .p64 = {ptr<int64_t const>(ro[4]), ptr<int64_t const>(ro[5]), ptr<int64_t const>(ro[6])},
        .sc = {ptr<float const>(ro[10]), ptr<float const>(ro[11]), ptr<float const>(ro[12])},
        .wlMeta = ptr<int32_t>(wlM),
        .mainScales = ptr<int32_t>(mSc),
        .bank = ptr<uint8_t>(bank),
        .bmm1Scale = ptr<float>(bmm1),
        .bmm2Scale = ptr<float>(bmm2),
        .counter = ptr<uint32_t>(cnt),
        .d = {d[0], d[1], d[2], d[3], d[4], d[5]},
        .swaCapacity = sp.size(0),
        .swaStride = sp.stride(0),
        .mainCapacity = mp.size(0),
        .mainStride = mp.stride(0),
        .swaPageStride = swStr,
        .mainPageStride = mnStr,
        .rows = i32(rows, k, "bank.size(0)"),
        .swaPageCols = i32(swp.size(1), k, "swa_pages.size(1)"),
        .mainPageCols = i32(mnp.size(1), k, "main_pages.size(1)"),
        .wlCap = i32(ro[8].numel(), k, "wl_rows.numel()"),
        .softmaxScale = static_cast<float>(smScale),
    };
    csa2::runSharedDecodeWorklist(params, at::cuda::getCurrentCUDAStream(dev.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor csa2GatherRmsNormBf16D512Sm103(at::Tensor const& src, at::Tensor const& idx, at::Tensor const& w, double eps)
{
    constexpr char const* k = "csa2_gather_rmsnorm_bf16_d512_sm103";
    auto const dev = src.device();
    int64_t const n = idx.numel();
    chk2d(src, dev, at::kBFloat16, n > 0 ? 1 : 0, csa2::kHeadDim, false, 32, 16, k, "src");
    chkC(dev, k, {{"weight", &w, at::kBFloat16, csa2::kHeadDim}});
    TORCH_CHECK(w.numel() == csa2::kHeadDim && aln(w, 16), k, ": weight must be 16-byte-aligned with ", csa2::kHeadDim,
        " elements");
    TORCH_CHECK(idx.is_cuda() && idx.device() == dev && idx.dim() == 1 && idx.is_contiguous()
            && (idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong),
        k, ": indices must be contiguous 1D int32/int64 on ", dev);
    c10::cuda::CUDAGuard const guard(dev);
    at::Tensor out = at::empty({n, csa2::kHeadDim}, src.options());
    if (n > 0)
    {
        TORCH_CHECK(aln(out, 32), k, ": 32-byte output alignment required");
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
