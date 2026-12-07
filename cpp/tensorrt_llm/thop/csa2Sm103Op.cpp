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
#define CSA2_AL(t, a) (reinterpret_cast<uintptr_t>((t).data_ptr()) % (a) == 0)
#define CSA2_CS(cs, d)                                                                                                 \
    ((cs).is_cuda() && (cs).device() == (d) && (cs).scalar_type() == at::kFloat && (cs).is_contiguous()                \
        && (cs).numel() > 0 && (cs).numel() % 64 == 0)

bool isContig(at::Tensor const& t, at::Device dev, at::ScalarType dtype, int64_t numel, uintptr_t a = 1)
{
    return t.is_cuda() && t.device() == dev && t.scalar_type() == dtype && t.is_contiguous() && t.numel() == numel
        && CSA2_AL(t, a);
}

void dispatchLowM(bool isNorm, at::Tensor const& x, at::Tensor& qOut, at::Tensor& sOut, int64_t width, OptT const& wOpt,
    OptT const& yOpt, OptT const& pOpt, OptT const& csOpt, double eps, bool enablePdl)
{
    auto const dev = x.device();
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == width
            && x.stride(1) == 1 && x.size(0) >= 0 && x.size(0) < (1LL << 30)
            && (x.size(0) <= 1 || (x.stride(0) % 8) == 0) && CSA2_AL(x, 16)
            && isContig(qOut, dev, at::kFloat8_e4m3fn, x.size(0) * width, 8)
            && isContig(sOut, dev, at::kByte, (((x.size(0) + 127) / 128) * 128) * (width / 32), 4)
            && (isNorm ? (wOpt && isContig(*wOpt, dev, at::kBFloat16, width, 16)
                    && (!yOpt || isContig(*yOpt, dev, at::kBFloat16, x.size(0) * width, 16)))
                       : (pOpt && csOpt && isContig(*pOpt, dev, at::kInt, x.size(0)) && CSA2_CS(*csOpt, dev))),
        "csa2 SM103 low-M MXFP8: invalid inputs or outputs");
    c10::cuda::CUDAGuard const deviceGuard(dev);
    csa2::runLowMMxfp8(isNorm, x.data_ptr(), isNorm ? wOpt->data_ptr() : nullptr,
        isNorm ? nullptr : pOpt->data_ptr<int32_t>(), isNorm ? nullptr : csOpt->data_ptr<float>(),
        yOpt ? yOpt->data_ptr() : nullptr, static_cast<uint8_t*>(qOut.data_ptr()),
        static_cast<uint8_t*>(sOut.data_ptr()), static_cast<int32_t>(x.size(0)), x.stride(0), static_cast<float>(eps),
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
            && q.size(0) <= 65535 && q.size(1) == csa2::kH8Heads && q.size(2) == csa2::kHeadDim && CSA2_AL(q, 16),
        "csa2_h8_sparse_decode: invalid q");
    int64_t const rows = q.size(0), sfRows = ((rows + 127) / 128) * 128;
    bool const outMx = outFp8Opt.has_value(),
               hasMain = mainIndicesOpt && mainIndicesOpt->dim() == 2 && mainIndicesOpt->size(1) > 0,
               mapped = hasMain && tableOpt.has_value(), hasRope = qPositionsOpt && qCosSinOpt;
    auto ok2d = [&](at::Tensor const& t, int64_t c, bool pool)
    {
        return t.is_cuda() && t.device() == dev && t.dim() == 2 && t.size(1) == c && t.stride(1) == 1
            && (pool
                    ? (t.scalar_type() == at::kByte && t.size(0) < (1LL << 31) && CSA2_AL(t, 4) && t.stride(0) % 4 == 0)
                    : (t.size(0) == rows && (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong)));
    };
    int64_t const rb = rows * 512 * csa2::kH8KeyRowBytes;
    TORCH_CHECK(ok2d(swaPool, csa2::kSwaRowBytes, true) && ok2d(swaIndices, 128, false)
            && isContig(sink, dev, at::kFloat, csa2::kH8Heads) && (!mainIndicesOpt || mainIndicesOpt->dim() == 2)
            && (outMx ? (outSfOpt && isContig(*outFp8Opt, dev, at::kFloat8_e4m3fn, rows * 4096, 4)
                    && isContig(*outSfOpt, dev, at::kByte, sfRows * 128, 4))
                      : (outputOpt && isContig(*outputOpt, dev, at::kBFloat16, q.numel(), 4)
                          && outputOpt->sizes() == q.sizes()))
            && (!hasMain
                || (mainPoolOpt && ok2d(*mainPoolOpt, csa2::kMainRowBytes, true) && ok2d(*mainIndicesOpt, 512, false)))
            && (!mapped
                || (pageSize > 0 && pageSize <= INT32_MAX && maxPositions >= 0 && requestsOpt && visibleOpt
                    && tableOpt->is_cuda() && tableOpt->device() == dev && tableOpt->scalar_type() == at::kInt
                    && tableOpt->dim() == 2 && tableOpt->size(0) < (1LL << 31) && tableOpt->size(1) < (1LL << 31)
                    && (tableOpt->size(1) <= 1 || tableOpt->stride(1) == 1)
                    && isContig(*requestsOpt, dev, at::kLong, rows) && isContig(*visibleOpt, dev, at::kLong, rows)))
            && (qPositionsOpt.has_value() == qCosSinOpt.has_value()) && (!(outMx || outputRope) || hasRope)
            && (!hasRope || (isContig(*qPositionsOpt, dev, at::kInt, rows) && CSA2_CS(*qCosSinOpt, dev)))
            && (!slotsOutOpt || (mapped && isContig(*slotsOutOpt, dev, at::kLong, rows * 512, 8)))
            && !(rowsOutOpt && rowsInOpt) && (!rowsOutOpt || (hasMain && isContig(*rowsOutOpt, dev, at::kByte, rb, 16)))
            && (!rowsInOpt || (hasMain && isContig(*rowsInOpt, dev, at::kByte, rb, 16))),
        "csa2_h8_sparse_decode: invalid input or output tensors");
    c10::cuda::CUDAGuard const deviceGuard(dev);
    auto u8 = [](OptT const& o, bool on) { return on && o ? static_cast<uint8_t*>(o->data_ptr()) : nullptr; };
    auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    uint32_t const flags = (mapped ? csa2::kH8FlagMapped : 0U)
        | (swaIndices.scalar_type() == at::kLong ? csa2::kH8FlagSwaI64 : 0U)
        | (hasMain && mainIndicesOpt->scalar_type() == at::kLong ? csa2::kH8FlagMainI64 : 0U)
        | (hasRope ? (csa2::kH8FlagQRope | ((outputRope || outMx) ? csa2::kH8FlagORope : 0U)) : 0U)
        | (CSA2_AL(swaPool, 16) && swaPool.stride(0) % 16 == 0 ? csa2::kH8FlagSwaVec16 : 0U)
        | (hasMain && CSA2_AL(*mainPoolOpt, 8) && mainPoolOpt->stride(0) % 8 == 0 ? csa2::kH8FlagMainVec8 : 0U)
        | (enablePdl ? csa2::kH8FlagUsePdl : 0U) | (inputsReady ? csa2::kH8FlagInputsReady : 0U)
        | (mainReady ? csa2::kH8FlagMainReady : 0U) | (plainEdge ? csa2::kH8FlagPlainEdge : 0U);
    csa2::H8SparseDecodeParams const p{static_cast<uint16_t const*>(q.data_ptr()),
        static_cast<uint8_t const*>(swaPool.data_ptr()), u8(mainPoolOpt, hasMain), u8(rowsInOpt, true),
        swaIndices.data_ptr(), hasMain ? mainIndicesOpt->data_ptr() : nullptr,
        mapped ? tableOpt->data_ptr<int32_t>() : nullptr, hasRope ? qPositionsOpt->data_ptr<int32_t>() : nullptr,
        mapped ? requestsOpt->data_ptr<int64_t>() : nullptr, mapped ? visibleOpt->data_ptr<int64_t>() : nullptr,
        sink.data_ptr<float>(), hasRope ? qCosSinOpt->data_ptr<float>() : nullptr,
        outMx ? nullptr : static_cast<uint16_t*>(outputOpt->data_ptr()), u8(outFp8Opt, outMx), u8(outSfOpt, outMx),
        u8(rowsOutOpt, true), slotsOutOpt ? slotsOutOpt->data_ptr<int64_t>() : nullptr, swaPool.stride(0),
        hasMain ? mainPoolOpt->stride(0) : csa2::kMainRowBytes, swaIndices.stride(0),
        hasMain ? mainIndicesOpt->stride(0) : 0,
        mapped ? (tableOpt->size(0) > 1 ? tableOpt->stride(0) : tableOpt->size(1)) : 1, mapped ? pageSize : 1,
        mapped ? maxPositions : (1LL << 62), swaPool.size(0), hasMain ? mainPoolOpt->size(0) : 0, i32(rows),
        i32(sfRows), i32(swaIndices.size(1)), hasMain ? i32(mainIndicesOpt->size(1)) : 0,
        mapped ? i32(tableOpt->size(0)) : 0, mapped ? i32(tableOpt->size(1)) : 0,
        static_cast<float>(scale * 1.4426950408889634), flags, outMx};
    csa2::runH8SparseDecode(p, at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#undef CSA2_AL
#undef CSA2_CS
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
        [](at::Tensor const& x, at::Tensor const& w, OptT const& y, at::Tensor& q, at::Tensor& s, double e, bool p)
        { tensorrt_llm::torch_ext::dispatchLowM(true, x, q, s, 1280, w, y, std::nullopt, std::nullopt, e, p); });
    m.impl("csa2_invrope_mxfp8_4096",
        [](at::Tensor const& x, at::Tensor const& pos, at::Tensor const& cs, at::Tensor& q, at::Tensor& s, bool p)
        { tensorrt_llm::torch_ext::dispatchLowM(false, x, q, s, 4096, std::nullopt, std::nullopt, pos, cs, 0.0, p); });
}
