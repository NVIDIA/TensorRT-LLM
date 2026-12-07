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

bool isContig(at::Tensor const& t, at::Device dev, at::ScalarType dtype, int64_t numel)
{
    return t.is_cuda() && t.device() == dev && t.scalar_type() == dtype && t.is_contiguous() && t.numel() == numel;
}

bool csa2Sm103KernelsSupported()
{
    return csa2::isSupported();
}

void dispatchLowM(bool isNorm, at::Tensor const& x, at::Tensor& qOut, at::Tensor& sOut, int64_t width,
    void const* weight, int32_t const* positions, float const* cosSin, void* yOpt, float eps, bool enablePdl)
{
    int64_t const rows = x.size(0), sfRows = ((rows + 127) / 128) * 128;
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == width
            && x.stride(1) == 1 && (rows <= 1 || (x.stride(0) % 8) == 0)
            && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0
            && isContig(qOut, x.device(), at::kFloat8_e4m3fn, rows * width)
            && isContig(sOut, x.device(), at::kByte, sfRows * (width / 32)),
        "csa2 SM103 low-M MXFP8: invalid x, q_out, or s_out");
    c10::cuda::CUDAGuard const deviceGuard(x.device());
    csa2::runLowMMxfp8(isNorm, x.data_ptr(), weight, positions, cosSin, yOpt, static_cast<uint8_t*>(qOut.data_ptr()),
        static_cast<uint8_t*>(sOut.data_ptr()), static_cast<int32_t>(rows), x.stride(0), eps, enablePdl,
        at::cuda::getCurrentCUDAStream(x.get_device()));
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
    int32_t const rows = static_cast<int32_t>(q.size(0)), sfRows = ((rows + 127) / 128) * 128;
    bool const outMx = outFp8Opt.has_value(), hasMain = mainIndicesOpt && mainIndicesOpt->size(1) > 0,
               mapped = hasMain && tableOpt.has_value(), hasRope = qPositionsOpt && qCosSinOpt;
    auto ok2d = [&](at::Tensor const& t, int64_t c, bool pool)
    {
        return t.is_cuda() && t.device() == dev && t.dim() == 2 && t.size(1) == c && t.stride(1) == 1
            && (pool ? t.scalar_type() == at::kByte
                     : (t.size(0) == rows && (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong)));
    };
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() && q.dim() == 3 && rows > 0
            && q.size(1) == csa2::kH8Heads && q.size(2) == csa2::kHeadDim
            && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && ok2d(swaPool, csa2::kSwaRowBytes, true)
            && ok2d(swaIndices, 128, false) && isContig(sink, dev, at::kFloat, csa2::kH8Heads)
            && (outMx ? (outSfOpt && isContig(*outFp8Opt, dev, at::kFloat8_e4m3fn, static_cast<int64_t>(rows) * 4096)
                    && isContig(*outSfOpt, dev, at::kByte, static_cast<int64_t>(sfRows) * 128))
                      : (outputOpt && isContig(*outputOpt, dev, at::kBFloat16, q.numel())
                          && outputOpt->sizes() == q.sizes()))
            && (!hasMain
                || (mainPoolOpt && ok2d(*mainPoolOpt, csa2::kMainRowBytes, true) && ok2d(*mainIndicesOpt, 512, false)))
            && (!mapped
                || (pageSize > 0 && requestsOpt && visibleOpt && tableOpt->is_cuda() && tableOpt->device() == dev
                    && tableOpt->scalar_type() == at::kInt && tableOpt->dim() == 2
                    && (tableOpt->size(1) <= 1 || tableOpt->stride(1) == 1)
                    && isContig(*requestsOpt, dev, at::kLong, rows) && isContig(*visibleOpt, dev, at::kLong, rows)))
            && (qPositionsOpt.has_value() == qCosSinOpt.has_value())
            && (!hasRope
                || (isContig(*qPositionsOpt, dev, at::kInt, rows) && qCosSinOpt->is_cuda()
                    && qCosSinOpt->device() == dev && qCosSinOpt->scalar_type() == at::kFloat
                    && qCosSinOpt->is_contiguous() && qCosSinOpt->numel() % 64 == 0)),
        "csa2_h8_sparse_decode: invalid input or output tensors");
    c10::cuda::CUDAGuard const deviceGuard(dev);
    auto ptr = [](OptT const& o) -> void* { return o ? o->data_ptr() : nullptr; };
    auto aligned = [](at::Tensor const& t, uintptr_t a)
    { return reinterpret_cast<uintptr_t>(t.data_ptr()) % a == 0 && t.stride(0) % a == 0; };
    uint32_t const flags = (mapped ? csa2::kH8FlagMapped : 0U)
        | (swaIndices.scalar_type() == at::kLong ? csa2::kH8FlagSwaI64 : 0U)
        | (hasMain && mainIndicesOpt->scalar_type() == at::kLong ? csa2::kH8FlagMainI64 : 0U)
        | (hasRope ? (csa2::kH8FlagQRope | ((outputRope || outMx) ? csa2::kH8FlagORope : 0U)) : 0U)
        | (aligned(swaPool, 16) ? csa2::kH8FlagSwaVec16 : 0U)
        | (hasMain && aligned(*mainPoolOpt, 8) ? csa2::kH8FlagMainVec8 : 0U) | (enablePdl ? csa2::kH8FlagUsePdl : 0U)
        | (inputsReady ? csa2::kH8FlagInputsReady : 0U) | (mainReady ? csa2::kH8FlagMainReady : 0U)
        | (plainEdge ? csa2::kH8FlagPlainEdge : 0U);
    csa2::H8SparseDecodeParams const p{static_cast<uint16_t const*>(q.data_ptr()),
        static_cast<uint8_t const*>(swaPool.data_ptr()),
        hasMain ? static_cast<uint8_t const*>(mainPoolOpt->data_ptr()) : nullptr,
        static_cast<uint8_t const*>(ptr(rowsInOpt)), swaIndices.data_ptr(), hasMain ? ptr(mainIndicesOpt) : nullptr,
        mapped ? tableOpt->data_ptr<int32_t>() : nullptr, hasRope ? qPositionsOpt->data_ptr<int32_t>() : nullptr,
        mapped ? requestsOpt->data_ptr<int64_t>() : nullptr, mapped ? visibleOpt->data_ptr<int64_t>() : nullptr,
        sink.data_ptr<float>(), hasRope ? qCosSinOpt->data_ptr<float>() : nullptr,
        outMx ? nullptr : static_cast<uint16_t*>(outputOpt->data_ptr()),
        outMx ? static_cast<uint8_t*>(outFp8Opt->data_ptr()) : nullptr,
        outMx ? static_cast<uint8_t*>(outSfOpt->data_ptr()) : nullptr, static_cast<uint8_t*>(ptr(rowsOutOpt)),
        static_cast<int64_t*>(ptr(slotsOutOpt)), swaPool.stride(0),
        hasMain ? mainPoolOpt->stride(0) : csa2::kMainRowBytes, swaIndices.stride(0),
        hasMain ? mainIndicesOpt->stride(0) : 0,
        mapped ? (tableOpt->size(0) > 1 ? tableOpt->stride(0) : tableOpt->size(1)) : 1, mapped ? pageSize : 1,
        mapped ? maxPositions : (1LL << 62), swaPool.size(0), hasMain ? mainPoolOpt->size(0) : 0, rows, sfRows,
        static_cast<int32_t>(swaIndices.size(1)), hasMain ? static_cast<int32_t>(mainIndicesOpt->size(1)) : 0,
        mapped ? static_cast<int32_t>(tableOpt->size(0)) : 0, mapped ? static_cast<int32_t>(tableOpt->size(1)) : 0,
        static_cast<float>(scale * 1.4426950408889634), flags, outMx};
    csa2::runH8SparseDecode(p, at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2RmsNormMxfp81280(at::Tensor const& x, at::Tensor const& weight, OptT const& yOpt, at::Tensor& qOut,
    at::Tensor& sOut, double eps, bool enablePdl)
{
    TORCH_CHECK(isContig(weight, x.device(), at::kBFloat16, 1280)
            && (!yOpt || isContig(*yOpt, x.device(), at::kBFloat16, x.size(0) * 1280)),
        "csa2_rms_norm_mxfp8_1280: invalid weight or y");
    dispatchLowM(true, x, qOut, sOut, 1280, weight.data_ptr(), nullptr, nullptr, yOpt ? yOpt->data_ptr() : nullptr,
        static_cast<float>(eps), enablePdl);
}

void csa2InvRopeMxfp84096(at::Tensor const& x, at::Tensor const& positions, at::Tensor const& cosSin, at::Tensor& qOut,
    at::Tensor& sOut, bool enablePdl)
{
    TORCH_CHECK(isContig(positions, x.device(), at::kInt, x.size(0)) && cosSin.is_cuda()
            && cosSin.device() == x.device() && cosSin.scalar_type() == at::kFloat && cosSin.is_contiguous()
            && cosSin.numel() % 64 == 0,
        "csa2_invrope_mxfp8_4096: invalid positions or cos_sin");
    dispatchLowM(false, x, qOut, sOut, 4096, nullptr, positions.data_ptr<int32_t>(), cosSin.data_ptr<float>(), nullptr,
        0.0F, enablePdl);
}
} // namespace
} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("csa2_sm103_kernels_supported() -> bool", &tensorrt_llm::torch_ext::csa2Sm103KernelsSupported);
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
    m.impl("csa2_h8_sparse_decode", &tensorrt_llm::torch_ext::csa2H8SparseDecode);
    m.impl("csa2_rms_norm_mxfp8_1280", &tensorrt_llm::torch_ext::csa2RmsNormMxfp81280);
    m.impl("csa2_invrope_mxfp8_4096", &tensorrt_llm::torch_ext::csa2InvRopeMxfp84096);
}
