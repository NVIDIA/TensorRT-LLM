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

#include "tensorrt_llm/kernels/fp8BlockGateUp/fp8BlockGateUp.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
//! Report build support without creating a CUDA context or allocating tensors.
bool fp8BlockGateUpAvailable(std::optional<int64_t> numSms = std::nullopt)
{
#if defined(TLLM_ENABLE_FP8_BLOCK_GATE_UP)
    return !numSms || *numSms == kernels::kB300SmCount || *numSms == kernels::kGB300SmCount;
#else
    (void) numSms;
    return false;
#endif
}

//! Validate the TMA layouts and allocate the FP8 output and its packed scales on the input device.
std::tuple<at::Tensor, at::Tensor> fp8BlockGateUp(
    at::Tensor const& input, at::Tensor const& inputScale, at::Tensor const& weight, at::Tensor const& weightScale)
{
    using namespace kernels::fp8BlockGateUp;
    TORCH_CHECK(fp8BlockGateUpAvailable(), "FP8 block Gate/Up requires BUILD_DEEP_GEMM=ON and SM103 in the build");
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(1) == kHiddenSize && input.is_contiguous(),
        "input must be contiguous CUDA [M,", kHiddenSize, "]");
    c10::cuda::CUDAGuard const guard(input.device());
    for (auto const& tensor : {inputScale, weight, weightScale})
    {
        TORCH_CHECK(
            tensor.device() == input.device() && tensor.dim() == 2, "all inputs must be matrices on one CUDA device");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0, "TMA inputs must be 16-byte aligned");
    }
    TORCH_CHECK(input.scalar_type() == at::ScalarType::Float8_e4m3fn && weight.scalar_type() == input.scalar_type(),
        "input/weight must be E4M3 FP8");
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({kWeightRows, kHiddenSize}) && weight.is_contiguous(),
        "weight must be contiguous [", kWeightRows, ",", kHiddenSize, "]");
    int64_t const rows = input.size(0);
    TORCH_CHECK(rows <= std::numeric_limits<uint32_t>::max() - (kRowsPerCluster - 1), "too many rows");
    int64_t const ld = (rows + 3) / 4 * 4;
    TORCH_CHECK(inputScale.scalar_type() == at::kInt && inputScale.sizes() == at::IntArrayRef({rows, kInputScaleCols})
            && inputScale.stride(0) == 1 && inputScale.stride(1) == ld,
        "input scales must be packed column-major UE8M0 [M,", kInputScaleCols, "], ld=round_up(M,4)");
    TORCH_CHECK(weightScale.scalar_type() == at::kInt
            && weightScale.sizes() == at::IntArrayRef({kWeightRows, kInputScaleCols}) && weightScale.stride(0) == 1
            && weightScale.stride(1) == kWeightRows,
        "weight scales must be packed column-major UE8M0 [", kWeightRows, ",", kInputScaleCols, "]");
    auto const* properties = at::cuda::getDeviceProperties(input.get_device());
    int const numSms = properties->multiProcessorCount;
    TORCH_CHECK(properties->major == 10 && properties->minor == 3 && fp8BlockGateUpAvailable(numSms),
        "FP8 block Gate/Up requires a supported SM103 GPU. Got SM", properties->major, properties->minor, " with ",
        numSms, " SMs");
    auto const stream = at::cuda::getCurrentCUDAStream(input.get_device());
    cudaStreamCaptureStatus capture;
    TORCH_CHECK(cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone,
        "FP8 block Gate/Up is an eager-only operator");
    auto scaleStorage = inputScale;
    if (inputScale.storage().nbytes() < (inputScale.storage_offset() + ld * kInputScaleCols) * sizeof(uint32_t))
    {
        // A logical strided view may omit trailing padding in its last column.
        // TMA describes the aligned leading dimension, including those rows.
        scaleStorage = at::zeros({kInputScaleCols, ld}, inputScale.options()).transpose(0, 1);
        scaleStorage.narrow(0, 0, rows).copy_(inputScale);
    }
    auto output = at::empty({rows, kIntermediateSize}, input.options());
    auto scales = at::zeros({kOutputScaleCols, ld}, inputScale.options()).transpose(0, 1).narrow(0, 0, rows);
#if defined(TLLM_ENABLE_FP8_BLOCK_GATE_UP)
    if (rows != 0)
    {
        // Contiguous FP8 slices can start at a byte offset. TMA needs a 16-byte aligned base address.
        auto const alignedInput = reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 ? input : input.clone();
        kernels::invokeFp8BlockGateThenUp(alignedInput.data_ptr(), weight.data_ptr(),
            reinterpret_cast<uint32_t const*>(scaleStorage.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t const*>(weightScale.data_ptr<int32_t>()), output.data_ptr(),
            reinterpret_cast<uint32_t*>(scales.data_ptr<int32_t>()), static_cast<uint32_t>(rows),
            static_cast<uint32_t>(ld), numSms, stream);
    }
#endif
    return {output, scales};
}
} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("fp8_block_gate_up_available(int? num_sms=None) -> bool", &tensorrt_llm::torch_ext::fp8BlockGateUpAvailable);
    // Earlier kernels with the same tensor shapes required row-interleaved weights and scales.
    m.def(
        "fp8_block_gate_up_swiglu_gate_first(Tensor input, Tensor input_scale, Tensor weight, Tensor weight_scale) -> "
        "(Tensor, "
        "Tensor)");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("fp8_block_gate_up_swiglu_gate_first", &tensorrt_llm::torch_ext::fp8BlockGateUp);
}
