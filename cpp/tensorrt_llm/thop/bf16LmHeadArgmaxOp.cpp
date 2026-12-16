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

#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/lmHeadArgmax/bf16LmHeadArgmaxSm103.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <torch/library.h>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{

namespace lha = kernels::lm_head_argmax;
constexpr int64_t kVocabLimit = 1 << 18;

int64_t maxRows(int64_t hidden, int64_t validVocab, int64_t offset)
{
    return hidden == lha::kSm103HeadHidden && validVocab > 0 && validVocab < kVocabLimit && offset >= 0
            && offset < kVocabLimit - validVocab
        ? lha::kSm103HeadMaxRows
        : 0;
}

int64_t prepareBf16HeadSm103(int64_t device, int64_t hidden, int64_t validVocab, int64_t offset)
{
    auto const rows = maxRows(hidden, validVocab, offset);
    if (rows == 0)
    {
        return 0;
    }
    c10::cuda::CUDAGuard const guard(static_cast<c10::DeviceIndex>(device));
    auto const* props = at::cuda::getCurrentDeviceProperties();
    return props->major == 10 && props->minor == 3 && lha::prepareBf16HeadSm103() ? rows : 0;
}

bool isBf16Operand(at::Tensor const& t)
{
    return t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous()
        && t.size(1) == lha::kSm103HeadHidden && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

//! Fold BF16-rounded logits into the caller's pre-zeroed ordered keys.
bool bf16HeadArgmaxKeysSm103(
    at::Tensor const& x, at::Tensor const& weight, int64_t validVocab, int64_t offset, at::Tensor& keys)
{
    if (!isBf16Operand(x) || !isBf16Operand(weight) || x.device() != weight.device() || validVocab > weight.size(0)
        || x.size(0) <= 0 || x.size(0) > maxRows(x.size(1), validVocab, offset))
    {
        return false;
    }
    auto const rows = x.size(0);
    TORCH_CHECK(keys.device() == x.device() && keys.is_contiguous() && keys.scalar_type() == at::kLong
            && keys.dim() == 1 && keys.numel() >= rows,
        "expected [>=rows] int64 keys on the input device");

    c10::cuda::CUDAGuard const guard(x.device());
    auto const* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 10 && props->minor == 3, "SM103 BF16 LM head requires an SM103 GPU");
    auto const status = lha::launchBf16HeadSm103(static_cast<__nv_bfloat16 const*>(x.data_ptr()),
        static_cast<__nv_bfloat16 const*>(weight.data_ptr()), static_cast<unsigned long long*>(keys.data_ptr()),
        static_cast<int>(rows), static_cast<int>(weight.size(0)), static_cast<int>(validVocab),
        static_cast<int>(offset), props->multiProcessorCount, common::getEnvEnablePDL(),
        at::cuda::getCurrentCUDAStream(x.get_device()));
    // A rejected tensor map or launch leaves the keys untouched. The rank can still
    // publish its contribution through the existing fallback in this round.
    if (status == cudaErrorInvalidValue || status == cudaErrorInvalidConfiguration
        || status == cudaErrorLaunchOutOfResources || status == cudaErrorNotSupported
        || status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice)
    {
        auto const pending = cudaGetLastError();
        if (pending != status)
        {
            C10_CUDA_CHECK(pending);
        }
        return false;
    }
    C10_CUDA_CHECK(status);
    return true;
}

} // namespace
} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("prepare_bf16_head_sm103(int device, int hidden, int valid_vocab, int offset) -> int",
        &tensorrt_llm::torch_ext::prepareBf16HeadSm103);
    m.def("bf16_head_argmax_keys_sm103(Tensor x, Tensor weight, int valid_vocab, int offset, Tensor(a!) keys) -> bool");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("bf16_head_argmax_keys_sm103", &tensorrt_llm::torch_ext::bf16HeadArgmaxKeysSm103);
}
