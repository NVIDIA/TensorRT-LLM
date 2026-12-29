/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/csa2SparseContext/csa2SparseContext.h"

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

namespace csa2 = kernels::csa2SparseContext;

constexpr int64_t kMaxTokens = int64_t{1} << 24;
constexpr int64_t kMaxKeys = int64_t{1} << 28;

struct ByteRange
{
    uintptr_t begin;
    uintptr_t end;
};

ByteRange tensorByteRange(at::Tensor const& t)
{
    if (t.numel() == 0)
    {
        return {0, 0};
    }
    int64_t maxOff = 0;
    for (int64_t d = 0; d < t.dim(); ++d)
    {
        TORCH_CHECK(t.stride(d) >= 0, "csa2_sparse: negative tensor strides are unsupported");
        if (t.size(d) > 1)
        {
            maxOff += (t.size(d) - 1) * t.stride(d);
        }
    }
    auto const begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    auto const bytes = static_cast<uintptr_t>(maxOff + 1) * static_cast<uintptr_t>(t.element_size());
    return {begin, begin + bytes};
}

bool rangesOverlap(ByteRange a, ByteRange b)
{
    return a.begin < a.end && b.begin < b.end && a.begin < b.end && b.begin < a.end;
}

void checkNoOutputAlias(at::Tensor const& out, std::optional<at::Tensor> const& outScale,
    std::initializer_list<at::Tensor const*> inputs, char const* opName)
{
    TORCH_CHECK(!out.is_neg() && (!outScale.has_value() || !outScale->is_neg()), opName,
        ": lazy-negated output tensors are unsupported");
    ByteRange const outRange = tensorByteRange(out);
    ByteRange const scaleRange = outScale.has_value() ? tensorByteRange(*outScale) : ByteRange{0, 0};
    TORCH_CHECK(!rangesOverlap(outRange, scaleRange), opName, ": output and output_scale must not overlap");
    for (at::Tensor const* in : inputs)
    {
        if (in != nullptr)
        {
            TORCH_CHECK(!in->is_neg(), opName, ": lazy-negated input tensors are unsupported");
            ByteRange const inRange = tensorByteRange(*in);
            TORCH_CHECK(!rangesOverlap(outRange, inRange) && !rangesOverlap(scaleRange, inRange), opName,
                ": writable output tensors must not alias inputs");
        }
    }
}

void checkDeviceScalars(at::Tensor const& tensor, int64_t count, at::Device device, char const* name)
{
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == device && tensor.scalar_type() == at::kFloat
            && tensor.numel() >= count && tensor.is_contiguous(),
        "csa2_sparse_context: ", name, " must be a contiguous CUDA float32 tensor of at least ", count,
        " elements on the query device");
}

void checkMxfp8Output(
    at::Tensor const& output, at::Tensor const& outputScale, at::Device dev, int64_t numTokens, char const* opName)
{
    TORCH_CHECK(output.is_cuda() && output.device() == dev && output.scalar_type() == at::kFloat8_e4m3fn
            && output.dim() == 3 && output.size(0) == csa2::kMxfp8OutputGroups && output.size(1) == numTokens
            && output.size(2) == csa2::kNumHeads / csa2::kMxfp8OutputGroups * csa2::kHeadDim && output.is_contiguous(),
        opName, ": MXFP8 output must be contiguous CUDA float8_e4m3fn [8, num_tokens, 4096]");
    TORCH_CHECK(outputScale.is_cuda() && outputScale.device() == dev && outputScale.scalar_type() == at::kByte
            && outputScale.is_contiguous()
            && outputScale.numel() == csa2::kMxfp8OutputGroups * ((numTokens + 127) / 128 * 128) * 128,
        opName, ": output_scale must be contiguous CUDA uint8 [8 * align128(num_tokens) * 128]");
}

//! FP8 CSA2 sparse context attention over the shared KV bank; see kernels/csa2SparseContext/csa2SparseContext.h.
//! q is E4M3 [M, 64, 512], or BF16 [M, 64, 512] with q_scale (FP32 [1]) to quantize it with. Writes output
//! (BF16 [M, 64, 512]) on the current stream; allocates nothing and needs no workspace. With output_scale, output is
//! instead the o_a projection's input made of the output, rotated back at positions (int32 or int64 [M]) with
//! rope_cos_sin (FP32, 32 cos then 32 sin per position): with an FP32 output_scale, what
//! fused_inv_rope_fp8_quant_vllm_port (GPT-J pairs) makes of it, quantized from FP32: E4M3 [groups, M,
//! heads_per_group * 512] and output_scale [groups, heads_per_group * 4, M rounded up to 4] (unit token stride, or unit
//! block stride for token-major storage); with a uint8 output_scale, eight MXFP8 groups E4M3 [8, M, 4096] and
//! CUTLASS-swizzled UE8M0 output_scale [8 * (M rounded up to 128) * 128]: from the SM103 engine (E4M3 Q, at most 128
//! keys) what mxfp8_quantize makes of the rotated BF16 output, otherwise what projection.inverse_rope_mxfp8 makes of
//! the BF16 output.
//! full_swa_window hints at one continuation with a full first window. The kernel verifies overlap before reuse.
void csa2SparseContext(at::Tensor const& bank, at::Tensor const& q, std::optional<at::Tensor> const& qScale,
    at::Tensor const& indices, at::Tensor const& lens, at::Tensor const& bmm1Scale, at::Tensor const& bmm2Scale,
    std::optional<at::Tensor> const& attnSinks, at::Tensor& output, std::optional<at::Tensor> const& outputScale,
    std::optional<at::Tensor> const& positions, std::optional<at::Tensor> const& ropeCosSin, bool fullSwaWindow)
{
    bool const qBf16 = q.scalar_type() == at::kBFloat16;
    TORCH_CHECK(q.is_cuda() && (qBf16 || q.scalar_type() == at::kFloat8_e4m3fn) && q.dim() == 3
            && q.size(1) == csa2::kNumHeads && q.size(2) == csa2::kHeadDim && q.stride(2) == 1,
        "csa2_sparse_context: q must be CUDA BF16 or float8_e4m3fn [num_tokens, 64, 512] with unit channel stride");
    bool const fp8Out = outputScale.has_value();
    bool const mxfp8Out = fp8Out && outputScale->scalar_type() == at::kByte;
    if (fp8Out)
    {
        if (mxfp8Out)
        {
            checkMxfp8Output(output, *outputScale, q.device(), q.size(0), "csa2_sparse_context");
        }
        else
        {
            TORCH_CHECK(output.is_cuda() && output.device() == q.device() && output.scalar_type() == at::kFloat8_e4m3fn
                    && output.dim() == 3 && output.size(1) == q.size(0) && output.size(2) % csa2::kHeadDim == 0
                    && output.size(0) * output.size(2) == csa2::kNumHeads * csa2::kHeadDim && output.stride(2) == 1,
                "csa2_sparse_context: an FP8 output must be CUDA float8_e4m3fn [groups, num_tokens, heads_per_group * "
                "512] with unit channel stride");
            TORCH_CHECK(outputScale->is_cuda() && outputScale->device() == q.device()
                    && outputScale->scalar_type() == at::kFloat && outputScale->dim() == 3
                    && outputScale->size(0) == output.size(0) && outputScale->size(1) == output.size(2) / 128
                    && outputScale->size(2) == (q.size(0) + 3) / 4 * 4
                    && (outputScale->stride(2) == 1 || outputScale->stride(1) == 1),
                "csa2_sparse_context: output_scale must be CUDA float32 [groups, heads_per_group * 4, num_tokens "
                "rounded up to 4] with unit token or block stride");
        }
        TORCH_CHECK(positions.has_value() && positions->is_cuda() && positions->device() == q.device()
                && (positions->scalar_type() == at::kInt || positions->scalar_type() == at::kLong)
                && positions->dim() == 1 && positions->size(0) >= q.size(0) && positions->is_contiguous(),
            "csa2_sparse_context: an FP8 output needs contiguous CUDA int32 or int64 positions [>= num_tokens]");
        TORCH_CHECK(ropeCosSin.has_value() && ropeCosSin->is_cuda() && ropeCosSin->device() == q.device()
                && ropeCosSin->scalar_type() == at::kFloat && ropeCosSin->numel() > 0 && ropeCosSin->numel() % 64 == 0
                && ropeCosSin->is_contiguous(),
            "csa2_sparse_context: an FP8 output needs a non-empty contiguous CUDA float32 rope_cos_sin of 64 values "
            "per position");
    }
    else
    {
        TORCH_CHECK(output.is_cuda() && output.device() == q.device() && output.scalar_type() == at::kBFloat16
                && output.sizes() == q.sizes() && output.stride(2) == 1 && output.stride(1) >= csa2::kHeadDim
                && (q.size(0) <= 1 || output.stride(0) >= csa2::kNumHeads * output.stride(1)),
            "csa2_sparse_context: output must be non-overlapping CUDA BF16 shaped like q with unit channel stride");
        TORCH_CHECK(!positions.has_value() && !ropeCosSin.has_value(),
            "csa2_sparse_context: positions and rope_cos_sin apply to an FP8 output only");
    }
    int64_t const numTokens = q.size(0);
    TORCH_CHECK(numTokens <= kMaxTokens, "csa2_sparse_context: too many query tokens");
    if (numTokens == 0)
    {
        return;
    }
    c10::cuda::CUDAGuard const deviceGuard(q.device());

    TORCH_CHECK(bank.is_cuda() && bank.device() == q.device()
            && (bank.scalar_type() == at::kFloat8_e4m3fn || bank.scalar_type() == at::kByte) && bank.dim() == 2
            && bank.size(1) == csa2::kHeadDim && bank.stride(1) == 1
            && (bank.size(0) <= 1 || bank.stride(0) == csa2::kHeadDim),
        "csa2_sparse_context: bank must be a CUDA float8_e4m3fn (or uint8) [rows, 512] tensor with contiguous rows");
    TORCH_CHECK(indices.is_cuda() && indices.device() == q.device() && indices.scalar_type() == at::kInt
            && indices.dim() == 2 && indices.size(0) >= numTokens && indices.size(1) > 0 && indices.size(1) <= kMaxKeys
            && (indices.size(1) == 1 || indices.stride(1) == 1),
        "csa2_sparse_context: indices must be CUDA int32 [>= num_tokens, keys] with unit column stride");
    TORCH_CHECK(lens.is_cuda() && lens.device() == q.device() && lens.scalar_type() == at::kInt && lens.dim() == 1
            && lens.size(0) >= numTokens && (lens.size(0) <= 1 || lens.stride(0) == 1),
        "csa2_sparse_context: lens must be a contiguous CUDA int32 [>= num_tokens] tensor");
    checkDeviceScalars(bmm1Scale, 2, q.device(), "bmm1_scale");
    checkDeviceScalars(bmm2Scale, 1, q.device(), "bmm2_scale");

    csa2::Csa2SparseContextParams params{};
    params.numTokens = static_cast<int>(numTokens);
    params.q = q.data_ptr();
    params.qBf16 = qBf16;
    params.qTokenStride = q.stride(0);
    params.qHeadStride = q.stride(1);
    if (qBf16)
    {
        TORCH_CHECK(qScale.has_value(), "csa2_sparse_context: BF16 q needs q_scale");
        checkDeviceScalars(*qScale, 1, q.device(), "q_scale");
        params.qScale = qScale->data_ptr<float>();
    }
    else
    {
        TORCH_CHECK(!qScale.has_value(), "csa2_sparse_context: q_scale applies to BF16 q only");
    }
    params.bank = bank.data_ptr();
    params.bankRows = bank.size(0);
    params.indices = indices.data_ptr<int32_t>();
    params.indexStride = numTokens > 1 ? indices.stride(0) : 0;
    params.maxKeys = static_cast<int>(indices.size(1));
    params.fullSwaWindow = fullSwaWindow;
    params.lens = lens.data_ptr<int32_t>();
    params.bmm1Scale = bmm1Scale.data_ptr<float>();
    params.bmm2Scale = bmm2Scale.data_ptr<float>();
    if (attnSinks.has_value())
    {
        TORCH_CHECK(attnSinks->is_cuda() && attnSinks->device() == q.device() && attnSinks->scalar_type() == at::kFloat
                && attnSinks->numel() == csa2::kNumHeads && attnSinks->is_contiguous(),
            "csa2_sparse_context: attn_sinks must be a contiguous CUDA float32 [64] tensor");
        params.attnSinks = attnSinks->data_ptr<float>();
    }
    if (fp8Out)
    {
        if (mxfp8Out)
        {
            params.mxfp8Out = output.data_ptr();
            params.mxfp8Scale = outputScale->data_ptr();
        }
        else
        {
            params.fp8Out = output.data_ptr();
            params.fp8GroupStride = output.stride(0);
            params.fp8TokenStride = output.stride(1);
            params.headsPerGroup = static_cast<int>(output.size(2) / csa2::kHeadDim);
            params.fp8Scale = outputScale->data_ptr<float>();
            params.fp8ScaleGroupStride = outputScale->stride(0);
            params.fp8ScaleBlockStride = outputScale->stride(1);
            params.fp8ScaleTokenStride = outputScale->stride(2);
            params.fp8ScaleRows = static_cast<int>(outputScale->size(2));
        }
        params.positions = positions->data_ptr();
        params.positions64 = positions->scalar_type() == at::kLong;
        params.ropeCosSin = ropeCosSin->data_ptr<float>();
        params.ropeCosSinRows = ropeCosSin->numel() / 64;
    }
    else
    {
        params.out = output.data_ptr();
        params.outTokenStride = output.stride(0);
        params.outHeadStride = output.stride(1);
    }
    checkNoOutputAlias(output, outputScale,
        {&bank, &q, qScale.has_value() ? &(*qScale) : nullptr, &indices, &lens, &bmm1Scale, &bmm2Scale,
            attnSinks.has_value() ? &(*attnSinks) : nullptr, positions.has_value() ? &(*positions) : nullptr,
            ropeCosSin.has_value() ? &(*ropeCosSin) : nullptr},
        "csa2_sparse_context");

    csa2::run(params, at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

//! Whether csa2_sparse_context can run on the current device.
bool csa2SparseContextSupported()
{
    return csa2::isSupported();
}

//! Sets csa2_sparse_context's shared-memory attributes on the current device ahead of its first launch; whether its
//! four-slot KV ring (SM107) is available.
bool csa2SparseContextPrepare()
{
    return csa2::prepare();
}

//! SM103 exact-softmax CSA2 generation FMHA over the staged E4M3 bank (BF16 or grouped MXFP8 output).
void csa2SparseGenFmha(at::Tensor const& bank, at::Tensor const& q, at::Tensor const& indices, at::Tensor const& lens,
    at::Tensor const& bmm1Scale, at::Tensor const& bmm2Scale, std::optional<at::Tensor> const& attnSinks,
    at::Tensor& output, std::optional<at::Tensor> const& outputScale, std::optional<at::Tensor> const& positions,
    std::optional<at::Tensor> const& ropeCosSin, bool enablePdl)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kFloat8_e4m3fn && q.dim() == 3 && q.size(1) == csa2::kNumHeads
            && q.size(2) == csa2::kHeadDim && q.stride(2) == 1,
        "csa2_sparse_gen_fmha: q must be CUDA float8_e4m3fn [num_tokens, 64, 512] with unit channel stride");
    int64_t const numTokens = q.size(0);
    TORCH_CHECK(numTokens <= kMaxTokens, "csa2_sparse_gen_fmha: too many query tokens");
    if (numTokens == 0)
    {
        return;
    }
    auto const dev = q.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);

    bool const mxfp8Out = outputScale.has_value();
    auto onDev = [&](at::Tensor const& t) { return t.is_cuda() && t.device() == dev; };
    if (mxfp8Out)
    {
        checkMxfp8Output(output, *outputScale, dev, numTokens, "csa2_sparse_gen_fmha");
        TORCH_CHECK(positions.has_value() && onDev(*positions)
                && (positions->scalar_type() == at::kInt || positions->scalar_type() == at::kLong)
                && positions->dim() == 1 && positions->size(0) >= numTokens && positions->is_contiguous(),
            "csa2_sparse_gen_fmha: MXFP8 output needs contiguous CUDA int32/int64 positions [>= num_tokens]");
        TORCH_CHECK(ropeCosSin.has_value() && onDev(*ropeCosSin) && ropeCosSin->scalar_type() == at::kFloat
                && ropeCosSin->numel() > 0 && ropeCosSin->numel() % 64 == 0 && ropeCosSin->is_contiguous(),
            "csa2_sparse_gen_fmha: MXFP8 output needs non-empty contiguous CUDA float32 rope_cos_sin (64/position)");
    }
    else
    {
        TORCH_CHECK(onDev(output) && output.scalar_type() == at::kBFloat16 && output.sizes() == q.sizes()
                && output.stride(2) == 1 && output.stride(1) >= csa2::kHeadDim
                && (numTokens <= 1 || output.stride(0) >= csa2::kNumHeads * output.stride(1)) && !positions.has_value()
                && !ropeCosSin.has_value(),
            "csa2_sparse_gen_fmha: BF16 output must be non-overlapping, match q with unit channel stride, and omit "
            "RoPE tensors");
    }

    TORCH_CHECK(onDev(bank) && (bank.scalar_type() == at::kFloat8_e4m3fn || bank.scalar_type() == at::kByte)
            && bank.dim() == 2 && bank.size(1) == csa2::kHeadDim && bank.stride(1) == 1
            && (bank.size(0) <= 1 || bank.stride(0) == csa2::kHeadDim),
        "csa2_sparse_gen_fmha: bank must be CUDA float8_e4m3fn/uint8 [rows, 512] with contiguous rows");
    TORCH_CHECK(onDev(indices) && indices.scalar_type() == at::kInt && indices.dim() == 2
            && indices.size(0) >= numTokens && indices.size(1) > 0 && indices.size(1) <= kMaxKeys
            && (indices.size(1) == 1 || indices.stride(1) == 1),
        "csa2_sparse_gen_fmha: indices must be CUDA int32 [>= num_tokens, keys] with unit column stride");
    TORCH_CHECK(onDev(lens) && lens.scalar_type() == at::kInt && lens.dim() == 1 && lens.size(0) >= numTokens
            && (lens.size(0) <= 1 || lens.stride(0) == 1),
        "csa2_sparse_gen_fmha: lens must be contiguous CUDA int32 [>= num_tokens]");
    checkDeviceScalars(bmm1Scale, 2, dev, "bmm1_scale");
    checkDeviceScalars(bmm2Scale, 1, dev, "bmm2_scale");

    csa2::Csa2SparseContextParams params{};
    params.numTokens = static_cast<int>(numTokens);
    params.outputMode = mxfp8Out ? csa2::OutputMode::kMxfp8 : csa2::OutputMode::kBf16;
    params.zeroOnEmpty = true;
    params.enablePdl = enablePdl;
    params.q = q.data_ptr();
    params.qTokenStride = q.stride(0);
    params.qHeadStride = q.stride(1);
    params.bank = bank.data_ptr();
    params.bankRows = bank.size(0);
    params.indices = indices.data_ptr<int32_t>();
    params.indexStride = numTokens > 1 ? indices.stride(0) : 0;
    params.maxKeys = static_cast<int>(indices.size(1));
    params.lens = lens.data_ptr<int32_t>();
    params.bmm1Scale = bmm1Scale.data_ptr<float>();
    params.bmm2Scale = bmm2Scale.data_ptr<float>();
    if (attnSinks.has_value())
    {
        TORCH_CHECK(onDev(*attnSinks) && attnSinks->scalar_type() == at::kFloat && attnSinks->numel() == csa2::kNumHeads
                && attnSinks->is_contiguous(),
            "csa2_sparse_gen_fmha: attn_sinks must be contiguous CUDA float32 [64]");
        params.attnSinks = attnSinks->data_ptr<float>();
    }
    if (mxfp8Out)
    {
        params.mxfp8Out = output.data_ptr();
        params.mxfp8Scale = outputScale->data_ptr();
        params.positions = positions->data_ptr();
        params.positions64 = positions->scalar_type() == at::kLong;
        params.ropeCosSin = ropeCosSin->data_ptr<float>();
        params.ropeCosSinRows = ropeCosSin->numel() / 64;
    }
    else
    {
        params.out = output.data_ptr();
        params.outTokenStride = output.stride(0);
        params.outHeadStride = output.stride(1);
    }
    checkNoOutputAlias(output, outputScale,
        {&bank, &q, &indices, &lens, &bmm1Scale, &bmm2Scale, attnSinks.has_value() ? &(*attnSinks) : nullptr,
            positions.has_value() ? &(*positions) : nullptr, ropeCosSin.has_value() ? &(*ropeCosSin) : nullptr},
        "csa2_sparse_gen_fmha");

    csa2::run(params, at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

//! Whether csa2_sparse_gen_fmha can run on the current device (SM103 only).
bool csa2SparseGenFmhaSupported()
{
    return csa2::isSm103EngineSupported();
}

} // namespace

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "csa2_sparse_context(Tensor bank, Tensor q, Tensor? q_scale, Tensor indices, Tensor lens, "
        "Tensor bmm1_scale, Tensor bmm2_scale, Tensor? attn_sinks, Tensor(a!) output, Tensor(b!)? output_scale=None, "
        "Tensor? positions=None, Tensor? rope_cos_sin=None, bool full_swa_window=False) -> ()");
    m.def("csa2_sparse_context_supported() -> bool", &tensorrt_llm::torch_ext::csa2SparseContextSupported);
    m.def("csa2_sparse_context_prepare() -> bool", &tensorrt_llm::torch_ext::csa2SparseContextPrepare);
    m.def(
        "csa2_sparse_gen_fmha(Tensor bank, Tensor q, Tensor indices, Tensor lens, "
        "Tensor bmm1_scale, Tensor bmm2_scale, Tensor? attn_sinks, Tensor(a!) output, Tensor(b!)? output_scale=None, "
        "Tensor? positions=None, Tensor? rope_cos_sin=None, bool enable_pdl=False) -> ()");
    m.def("csa2_sparse_gen_fmha_supported() -> bool", &tensorrt_llm::torch_ext::csa2SparseGenFmhaSupported);
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("csa2_sparse_context", &tensorrt_llm::torch_ext::csa2SparseContext);
    m.impl("csa2_sparse_gen_fmha", &tensorrt_llm::torch_ext::csa2SparseGenFmha);
}
