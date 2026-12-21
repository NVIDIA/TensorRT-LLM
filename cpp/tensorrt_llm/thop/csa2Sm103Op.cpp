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
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <torch/library.h>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{
namespace csa2 = kernels::csa2Sm103;
using OptT = std::optional<at::Tensor>;

constexpr double kLog2E = 1.4426950408889634;

inline bool isAligned(at::Tensor const& t, uintptr_t align)
{
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0;
}

inline bool isCosSinTable(at::Tensor const& cs, at::Device dev)
{
    return cs.is_cuda() && cs.device() == dev && cs.scalar_type() == at::kFloat && cs.is_contiguous() && cs.numel() > 0
        && (cs.numel() % 64) == 0;
}

inline bool isContig(at::Tensor const& t, at::Device dev, at::ScalarType dtype, int64_t numel, uintptr_t align = 1)
{
    return t.is_cuda() && t.device() == dev && t.scalar_type() == dtype && t.is_contiguous() && t.numel() == numel
        && isAligned(t, align);
}

void dispatchLowM(bool isNorm, at::Tensor const& x, at::Tensor& qOut, at::Tensor& sOut, int64_t width, OptT const& wOpt,
    OptT const& yOpt, OptT const& pOpt, OptT const& csOpt, double eps, bool enablePdl)
{
    auto const dev = x.device();
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == width
            && x.stride(1) == 1 && x.size(0) >= 0 && x.size(0) < (1LL << 30)
            && (x.size(0) <= 1 || (x.stride(0) % 8) == 0) && isAligned(x, 16),
        "csa2 SM103 low-M MXFP8: x must be 16B-aligned CUDA BF16 [M, ", width, "] with 8-element row stride");
    int64_t const rows = x.size(0), sfRows = ((rows + 127) / 128) * 128;
    TORCH_CHECK(isContig(qOut, dev, at::kFloat8_e4m3fn, rows * width, 8),
        "csa2 SM103 low-M MXFP8: q_out must be contiguous 8B-aligned E4M3 with ", rows * width, " elements");
    TORCH_CHECK(isContig(sOut, dev, at::kByte, sfRows * (width / 32), 4),
        "csa2 SM103 low-M MXFP8: s_out must be contiguous 4B-aligned uint8 with ", sfRows * (width / 32), " bytes");
    if (isNorm)
    {
        TORCH_CHECK(wOpt && isContig(*wOpt, dev, at::kBFloat16, width, 16),
            "csa2_rms_norm_mxfp8_1280: weight must be contiguous 16B-aligned CUDA BF16 [", width, "]");
        TORCH_CHECK(!yOpt || isContig(*yOpt, dev, at::kBFloat16, rows * width, 16),
            "csa2_rms_norm_mxfp8_1280: y must be contiguous 16B-aligned CUDA BF16 with ", rows * width, " elements");
    }
    else
    {
        TORCH_CHECK(pOpt && isContig(*pOpt, dev, at::kInt, rows),
            "csa2_invrope_mxfp8_4096: positions must be contiguous CUDA int32 [", rows, "]");
        TORCH_CHECK(csOpt && isCosSinTable(*csOpt, dev),
            "csa2_invrope_mxfp8_4096: cos_sin must be contiguous non-empty CUDA FP32 with numel % 64 == 0");
    }
    c10::cuda::CUDAGuard const deviceGuard(dev);
    csa2::runLowMMxfp8(isNorm, x.data_ptr(), isNorm ? wOpt->data_ptr() : nullptr,
        isNorm ? nullptr : pOpt->data_ptr<int32_t>(), isNorm ? nullptr : csOpt->data_ptr<float>(),
        yOpt ? yOpt->data_ptr() : nullptr, static_cast<uint8_t*>(qOut.data_ptr()),
        static_cast<uint8_t*>(sOut.data_ptr()), static_cast<int32_t>(rows), x.stride(0), static_cast<float>(eps),
        enablePdl, at::cuda::getCurrentCUDAStream(x.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2H8SparseDecode(at::Tensor const& q, at::Tensor const& swaPool, at::Tensor const& swaIndices,
    OptT const& mainPoolOpt, OptT const& mainIndicesOpt, at::Tensor const& sink, double scale, OptT const& outputOpt,
    OptT const& outFp8Opt, OptT const& outSfOpt, OptT const& tableOpt, int64_t pageSize, int64_t maxPositions,
    OptT const& requestsOpt, OptT const& visibleOpt, OptT const& qPositionsOpt, OptT const& qCosSinOpt, bool outputRope,
    OptT const& slotsOutOpt, OptT const& rowsOutOpt, OptT const& rowsInOpt, bool inputsReady, bool mainReady,
    bool plainEdge, bool enablePdl)
{
    auto const dev = q.device();
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() && q.dim() == 3 && q.size(0) > 0
            && q.size(0) <= 65535 && q.size(1) == csa2::kH8Heads && q.size(2) == csa2::kHeadDim && isAligned(q, 16),
        "csa2_h8_sparse_decode: q must be contiguous 16B-aligned CUDA BF16 [1..65535, 8, 512]");
    int64_t const rows = q.size(0), sfRows = ((rows + 127) / 128) * 128;
    bool const outMx = outFp8Opt.has_value();
    TORCH_CHECK(
        !mainIndicesOpt || mainIndicesOpt->dim() == 2, "csa2_h8_sparse_decode: main_indices must be 2-D when provided");
    bool const hasMain = mainIndicesOpt && mainIndicesOpt->size(1) > 0;
    bool const mapped = hasMain && tableOpt.has_value();
    bool const hasRope = qPositionsOpt && qCosSinOpt;
    auto ok2d = [&](at::Tensor const& t, int64_t cols, bool isPool)
    {
        return t.is_cuda() && t.device() == dev && t.dim() == 2 && t.size(1) == cols && t.stride(1) == 1
            && (isPool ? (t.scalar_type() == at::kByte && t.size(0) < (1LL << 31) && isAligned(t, 4)
                    && (t.stride(0) % 4) == 0)
                       : (t.size(0) == rows && (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong)));
    };
    TORCH_CHECK(ok2d(swaPool, csa2::kSwaRowBytes, /*isPool=*/true),
        "csa2_h8_sparse_decode: swa_pool must be 4B-aligned CUDA uint8 [cap, 528]");
    TORCH_CHECK(ok2d(swaIndices, 128, /*isPool=*/false),
        "csa2_h8_sparse_decode: swa_indices must be CUDA int32/int64 [", rows, ", 128]");
    TORCH_CHECK(isContig(sink, dev, at::kFloat, csa2::kH8Heads),
        "csa2_h8_sparse_decode: sink must be contiguous CUDA FP32 [8]");
    if (outMx)
    {
        TORCH_CHECK(outSfOpt && isContig(*outFp8Opt, dev, at::kFloat8_e4m3fn, rows * 4096, 4)
                && isContig(*outSfOpt, dev, at::kByte, sfRows * 128, 4),
            "csa2_h8_sparse_decode: out_fp8/out_sf must be contiguous 4B-aligned CUDA E4M3/uint8 buffers");
    }
    else
    {
        TORCH_CHECK(
            outputOpt && isContig(*outputOpt, dev, at::kBFloat16, q.numel(), 4) && outputOpt->sizes() == q.sizes(),
            "csa2_h8_sparse_decode: output must match contiguous 4B-aligned CUDA BF16 query geometry");
    }
    if (hasMain)
    {
        TORCH_CHECK(mainPoolOpt && ok2d(*mainPoolOpt, csa2::kMainRowBytes, /*isPool=*/true),
            "csa2_h8_sparse_decode: main_pool must be 4B-aligned CUDA uint8 [cap, 288]");
        TORCH_CHECK(ok2d(*mainIndicesOpt, 512, /*isPool=*/false),
            "csa2_h8_sparse_decode: main_indices must be CUDA int32/int64 [", rows, ", 512]");
    }
    if (mapped)
    {
        TORCH_CHECK(pageSize > 0 && pageSize <= INT32_MAX && maxPositions >= 0 && requestsOpt && visibleOpt
                && tableOpt->is_cuda() && tableOpt->device() == dev && tableOpt->scalar_type() == at::kInt
                && tableOpt->dim() == 2 && tableOpt->size(0) < (1LL << 31) && tableOpt->size(1) < (1LL << 31)
                && (tableOpt->size(1) <= 1 || tableOpt->stride(1) == 1) && isContig(*requestsOpt, dev, at::kLong, rows)
                && isContig(*visibleOpt, dev, at::kLong, rows),
            "csa2_h8_sparse_decode: mapped main lookup requires valid page_size, max_positions, table, requests, "
            "visible");
    }
    TORCH_CHECK(qPositionsOpt.has_value() == qCosSinOpt.has_value() && (!(outMx || outputRope) || hasRope)
            && (!hasRope || (isContig(*qPositionsOpt, dev, at::kInt, rows) && isCosSinTable(*qCosSinOpt, dev))),
        "csa2_h8_sparse_decode: invalid or missing RoPE positions/cos_sin buffers");
    int64_t const rowBytes = rows * 512 * csa2::kH8KeyRowBytes;
    TORCH_CHECK(!slotsOutOpt || (mapped && isContig(*slotsOutOpt, dev, at::kLong, rows * 512, 8)),
        "csa2_h8_sparse_decode: slots_out requires mapped mode and contiguous 8B-aligned int64 [", rows, ", 512]");
    TORCH_CHECK(!(rowsOutOpt && rowsInOpt), "csa2_h8_sparse_decode: rows_out and rows_in are mutually exclusive");
    TORCH_CHECK(!rowsOutOpt || (hasMain && isContig(*rowsOutOpt, dev, at::kByte, rowBytes, 16)),
        "csa2_h8_sparse_decode: rows_out requires main keys and 16B-aligned uint8 buffer of ", rowBytes, " bytes");
    TORCH_CHECK(!rowsInOpt || (hasMain && isContig(*rowsInOpt, dev, at::kByte, rowBytes, 16)),
        "csa2_h8_sparse_decode: rows_in requires main keys and 16B-aligned uint8 buffer of ", rowBytes, " bytes");

    c10::cuda::CUDAGuard const deviceGuard(dev);
    auto u8 = [](OptT const& o, bool on) { return on && o ? static_cast<uint8_t*>(o->data_ptr()) : nullptr; };
    auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    uint32_t const flags = (mapped ? csa2::kH8FlagMapped : 0U)
        | (swaIndices.scalar_type() == at::kLong ? csa2::kH8FlagSwaI64 : 0U)
        | (hasMain && mainIndicesOpt->scalar_type() == at::kLong ? csa2::kH8FlagMainI64 : 0U)
        | (hasRope ? (csa2::kH8FlagQRope | ((outputRope || outMx) ? csa2::kH8FlagORope : 0U)) : 0U)
        | (isAligned(swaPool, 16) && (swaPool.stride(0) % 16) == 0 ? csa2::kH8FlagSwaVec16 : 0U)
        | (hasMain && isAligned(*mainPoolOpt, 8) && (mainPoolOpt->stride(0) % 8) == 0 ? csa2::kH8FlagMainVec8 : 0U)
        | (enablePdl ? csa2::kH8FlagUsePdl : 0U) | (inputsReady ? csa2::kH8FlagInputsReady : 0U)
        | (mainReady ? csa2::kH8FlagMainReady : 0U) | (plainEdge ? csa2::kH8FlagPlainEdge : 0U);
    csa2::H8SparseDecodeParams const p{
        .q = static_cast<uint16_t const*>(q.data_ptr()),
        .swaPool = static_cast<uint8_t const*>(swaPool.data_ptr()),
        .mainPool = u8(mainPoolOpt, hasMain),
        .rowsIn = u8(rowsInOpt, true),
        .swaIndices = swaIndices.data_ptr(),
        .mainIndices = hasMain ? mainIndicesOpt->data_ptr() : nullptr,
        .table = mapped ? tableOpt->data_ptr<int32_t>() : nullptr,
        .qPositions = hasRope ? qPositionsOpt->data_ptr<int32_t>() : nullptr,
        .requests = mapped ? requestsOpt->data_ptr<int64_t>() : nullptr,
        .visible = mapped ? visibleOpt->data_ptr<int64_t>() : nullptr,
        .sink = sink.data_ptr<float>(),
        .qCosSin = hasRope ? qCosSinOpt->data_ptr<float>() : nullptr,
        .out = outMx ? nullptr : static_cast<uint16_t*>(outputOpt->data_ptr()),
        .outFp8 = u8(outFp8Opt, outMx),
        .outSf = u8(outSfOpt, outMx),
        .rowsOut = u8(rowsOutOpt, true),
        .slotsOut = slotsOutOpt ? slotsOutOpt->data_ptr<int64_t>() : nullptr,
        .swaStride = swaPool.stride(0),
        .mainStride = hasMain ? mainPoolOpt->stride(0) : csa2::kMainRowBytes,
        .swaIdxStride = swaIndices.stride(0),
        .mainIdxStride = hasMain ? mainIndicesOpt->stride(0) : 0,
        .tableStride = mapped ? (tableOpt->size(0) > 1 ? tableOpt->stride(0) : tableOpt->size(1)) : 1,
        .pageSize = mapped ? pageSize : 1,
        .maxPositions = mapped ? maxPositions : (1LL << 62),
        .swaCap = swaPool.size(0),
        .mainCap = hasMain ? mainPoolOpt->size(0) : 0,
        .rows = i32(rows),
        .sfRows = i32(sfRows),
        .swaWidth = i32(swaIndices.size(1)),
        .mainWidth = hasMain ? i32(mainIndicesOpt->size(1)) : 0,
        .tableRows = mapped ? i32(tableOpt->size(0)) : 0,
        .tableCols = mapped ? i32(tableOpt->size(1)) : 0,
        .scaleLog2 = static_cast<float>(scale * kLog2E),
        .flags = flags,
        .outMxfp8 = outMx,
    };
    csa2::runH8SparseDecode(p, at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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

void csa2IndexRopePack(at::Tensor const& query, at::Tensor const& positions, at::Tensor const& cosSin,
    at::Tensor& packed, at::Tensor& scales)
{
    auto const dev = query.device();
    constexpr char const* k = "csa2_index_rope_pack_sm103";
    TORCH_CHECK(query.dim() == 3 && query.size(1) == 32 && query.size(2) == 128
            && isContig(query, dev, at::kBFloat16, query.numel(), 32),
        k, ": expected contiguous 32-byte aligned BF16 queries [M, 32, 128]");
    int32_t const rows = i32(query.size(0), k, "rows");
    TORCH_CHECK(isContig(positions, dev, at::kInt, rows, 4) && isCosSinTable(cosSin, dev), k,
        ": expected int32 positions and an FP32 RoPE table");
    TORCH_CHECK(isContig(packed, dev, at::kChar, rows * 2048LL, 8) && isContig(scales, dev, at::kByte, rows * 128LL), k,
        ": invalid packed outputs");
    c10::cuda::CUDAGuard const guard(dev);
    csa2::runIndexRopePack(query.data_ptr(), positions.data_ptr<int32_t>(), cosSin.data_ptr<float>(),
        cosSin.numel() / 64, packed.data_ptr(), scales.data_ptr<uint8_t>(), rows,
        at::cuda::getCurrentCUDAStream(dev.index()));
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
    TORCH_CHECK(i32(d[3], k, "main_page_size") > 0, k, ": main_page_size must be positive, got ", d[3]);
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
    TORCH_CHECK(i32(d[1], k, "swa_page_size") > 0 && i32(d[2], k, "main_page_size") > 0, k, ": swa_page_size (", d[1],
        ") and main_page_size (", d[2], ") must be > 0");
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
    m.def("csa2_sm103_kernels_supported() -> bool", &tensorrt_llm::kernels::csa2Sm103::isSupported);
    m.def(
        "csa2_h8_sparse_decode(Tensor q, Tensor swa_pool, Tensor swa_indices, Tensor? main_pool, "
        "Tensor? main_indices, Tensor sink, float scale, Tensor(a!)? output, Tensor(b!)? out_fp8, "
        "Tensor(c!)? out_sf, Tensor? table, int page_size, int max_positions, Tensor? requests, "
        "Tensor? visible, Tensor? q_positions, Tensor? q_cos_sin, bool output_rope, "
        "Tensor(d!)? slots_out, Tensor(e!)? rows_out, Tensor? rows_in, bool inputs_ready, "
        "bool main_ready, bool plain_edge, bool enable_pdl) -> ()");
    m.def(
        "csa2_rms_norm_mxfp8_1280(Tensor x, Tensor weight, Tensor(a!)? y, Tensor(b!) q_out, "
        "Tensor(c!) s_out, float eps, bool enable_pdl) -> ()");
    m.def(
        "csa2_invrope_mxfp8_4096(Tensor x, Tensor positions, Tensor cos_sin, Tensor(a!) q_out, "
        "Tensor(b!) s_out, bool enable_pdl) -> ()");
    m.def(
        "csa2_index_rope_pack_sm103(Tensor query, Tensor positions, Tensor cos_sin, Tensor(a!) packed, Tensor(b!) "
        "scales) -> ()");
    m.def("csa2_aux_sm103_supported() -> bool", &tensorrt_llm::kernels::csa2Sm103::isAuxSupported);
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
    using OptT = std::optional<at::Tensor>;
    m.impl("csa2_h8_sparse_decode", &tensorrt_llm::torch_ext::csa2H8SparseDecode);
    m.impl("csa2_rms_norm_mxfp8_1280",
        [](at::Tensor const& x, at::Tensor const& w, OptT const& y, at::Tensor& q, at::Tensor& s, double eps, bool pdl)
        {
            tensorrt_llm::torch_ext::dispatchLowM(/*isNorm=*/true, x, q, s, /*width=*/1280, w, y,
                /*pOpt=*/std::nullopt, /*csOpt=*/std::nullopt, eps, pdl);
        });
    m.impl("csa2_invrope_mxfp8_4096",
        [](at::Tensor const& x, at::Tensor const& pos, at::Tensor const& cs, at::Tensor& q, at::Tensor& s, bool pdl)
        {
            tensorrt_llm::torch_ext::dispatchLowM(/*isNorm=*/false, x, q, s, /*width=*/4096, /*wOpt=*/std::nullopt,
                /*yOpt=*/std::nullopt, pos, cs, /*eps=*/0.0, pdl);
        });
    m.impl("csa2_index_rope_pack_sm103", &tensorrt_llm::torch_ext::csa2IndexRopePack);
    m.impl("csa2_prefix_gather_sm103", &tensorrt_llm::torch_ext::csa2PrefixGatherSm103);
    m.impl("csa2_shared_compact_worklist_sm103", &tensorrt_llm::torch_ext::csa2SharedCompactWorklistSm103);
    m.impl("csa2_shared_decode_worklist_sm103", &tensorrt_llm::torch_ext::csa2SharedDecodeWorklistSm103);
    m.impl("csa2_gather_rmsnorm_bf16_d512_sm103", &tensorrt_llm::torch_ext::csa2GatherRmsNormBf16D512Sm103);
}
