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
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cublasLt.h>
#include <optional>
#include <torch/library.h>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace
{

namespace lha = kernels::lm_head_argmax;
constexpr int64_t kVocabLimit = 1 << 18;

bool prepareBf16HeadSm103(int64_t device)
{
    c10::cuda::CUDAGuard const guard(static_cast<c10::DeviceIndex>(device));
    auto const* props = at::cuda::getCurrentDeviceProperties();
    return props->major == 10 && props->minor == 3 && lha::prepareBf16HeadSm103();
}

bool isBf16Operand(at::Tensor const& t)
{
    return t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous()
        && t.size(1) == lha::kSm103HeadHidden && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

//! Short full-logit projections for a TP8 shard or one of its three aligned slices.
std::optional<at::Tensor> bf16HeadLogitsSm103(at::Tensor const& x, at::Tensor const& weight)
{
    if (!isBf16Operand(x) || !isBf16Operand(weight) || x.device() != weight.device())
    {
        return std::nullopt;
    }
    auto const m = x.size(0);
    auto const n = weight.size(0);
    if (m < 1 || m > 6 || (n != 5376 && n != 5408 && n != 16160))
    {
        return std::nullopt;
    }

    c10::cuda::CUDAGuard const guard(x.device());
    auto const* props = at::cuda::getCurrentDeviceProperties();
    if (props->major != 10 || props->minor != 3)
    {
        return std::nullopt;
    }

    // Column-major W^T X. Descriptors live only until the matmul is enqueued.
    constexpr int kHidden = lha::kSm103HeadHidden;
    auto const handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDescOpaque_t desc{};
    cublasLtMatrixLayoutOpaque_t wLayout{}, xLayout{}, yLayout{};
    cublasLtMatmulAlgo_t algo{};
    cublasOperation_t const trans = CUBLAS_OP_T;
    if (cublasLtMatmulDescInit(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS
        || cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))
            != CUBLAS_STATUS_SUCCESS
        || cublasLtMatrixLayoutInit(&wLayout, CUDA_R_16BF, kHidden, n, kHidden) != CUBLAS_STATUS_SUCCESS
        || cublasLtMatrixLayoutInit(&xLayout, CUDA_R_16BF, kHidden, m, kHidden) != CUBLAS_STATUS_SUCCESS
        || cublasLtMatrixLayoutInit(&yLayout, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS
        || cublasLtMatmulAlgoInit(
               handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 66, &algo)
            != CUBLAS_STATUS_SUCCESS)
    {
        return std::nullopt;
    }

    // Split K on narrow slices to expose more parallelism. Reduce the partial sums in FP32.
    bool const split = n != 16160;
    uint32_t const tile = !split ? CUBLASLT_MATMUL_TILE_128x8
        : n == 5376              ? CUBLASLT_MATMUL_TILE_192x16
                                 : CUBLASLT_MATMUL_TILE_192x8;
    uint16_t const cluster = n == 5408 ? CUBLASLT_CLUSTER_SHAPE_2x1x1 : CUBLASLT_CLUSTER_SHAPE_4x1x1;
    auto const set = [&](cublasLtMatmulAlgoConfigAttributes_t attr, auto value)
    { return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &value, sizeof(value)) == CUBLAS_STATUS_SUCCESS; };
    cublasLtMatmulHeuristicResult_t info{};
    if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) || !set(CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_MATMUL_STAGES_64xAUTO)
        || !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split ? 5U : 1U)
        || !set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            split ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE)
        || !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 1U) || !set(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cluster)
        || cublasLtMatmulAlgoCheck(handle, &desc, &wLayout, &xLayout, &yLayout, &yLayout, &algo, &info)
            != CUBLAS_STATUS_SUCCESS
        || info.state != CUBLAS_STATUS_SUCCESS)
    {
        return std::nullopt;
    }

    auto out = at::empty({m, n}, x.options());
    // A stream-local allocation also gives graph replay its own stable workspace.
    auto workspace = at::empty({static_cast<int64_t>(info.workspaceSize)}, x.options().dtype(at::kByte));
    constexpr float kAlpha = 1.F;
    constexpr float kBeta = 0.F;
    auto const status = cublasLtMatmul(handle, &desc, &kAlpha, weight.data_ptr(), &wLayout, x.data_ptr(), &xLayout,
        &kBeta, out.data_ptr(), &yLayout, out.data_ptr(), &yLayout, &algo, workspace.data_ptr(), info.workspaceSize,
        at::cuda::getCurrentCUDAStream());
    if (status == CUBLAS_STATUS_NOT_SUPPORTED)
    {
        return std::nullopt;
    }
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "SM103 BF16 projection failed: ", cublasGetStatusString(status));
    return out;
}

//! Folds BF16-rounded logits into the caller's pre-zeroed ordered-key buffer.
bool bf16HeadSm103(at::Tensor const& x, at::Tensor const& weight, int64_t validVocab, int64_t offset, at::Tensor& out)
{
    TORCH_CHECK(isBf16Operand(x) && isBf16Operand(weight) && x.device() == weight.device(),
        "expected contiguous, aligned CUDA BF16 operands with hidden size 5120 on the same device");
    auto const rows = x.size(0);
    TORCH_CHECK(rows > 0 && rows <= lha::kSm103HeadMaxRows && validVocab > 0 && validVocab <= weight.size(0)
            && validVocab < kVocabLimit && offset >= 0 && offset < kVocabLimit - validVocab,
        "unsupported SM103 BF16 LM head shape or vocabulary offset");
    TORCH_CHECK(out.device() == x.device() && out.is_contiguous() && out.scalar_type() == at::kLong && out.dim() == 1
            && out.numel() >= rows,
        "expected [>=rows] int64 keys on the input device");

    c10::cuda::CUDAGuard const guard(x.device());
    auto const* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 10 && props->minor == 3, "SM103 BF16 LM head requires an SM103 GPU");
    auto const status = lha::launchBf16HeadSm103(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr()),
        reinterpret_cast<unsigned long long*>(out.data_ptr()), static_cast<int>(rows), static_cast<int>(weight.size(0)),
        static_cast<int>(validVocab), static_cast<int>(offset), props->multiProcessorCount, common::getEnvEnablePDL(),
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
    m.def("prepare_bf16_head_sm103(int device) -> bool", &tensorrt_llm::torch_ext::prepareBf16HeadSm103);
    m.def("bf16_head_logits_sm103(Tensor x, Tensor weight) -> Tensor?");
    m.def("bf16_head_sm103(Tensor x, Tensor weight, int valid_vocab, int offset, Tensor(a!) out) -> bool");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("bf16_head_logits_sm103", &tensorrt_llm::torch_ext::bf16HeadLogitsSm103);
    m.impl("bf16_head_sm103", &tensorrt_llm::torch_ext::bf16HeadSm103);
}
