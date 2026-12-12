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

#include "tensorrt_llm/kernels/csa2Sm103Kernels/csa2Sm103Kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <cstdint>
#include <optional>
#include <torch/library.h>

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
}
