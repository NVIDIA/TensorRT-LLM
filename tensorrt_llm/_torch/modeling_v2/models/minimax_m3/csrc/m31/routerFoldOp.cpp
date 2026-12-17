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

// DEP_ROUTER_FOLD (minimax_m3/router_fold.py): the three ops of the MoE router folded through o_proj and the
// post-attention RMSNorm.
//  - minimax_m31_router_fold_operand: [exact BF16 of o_proj's MXFP8 activation | residual] as one GEMM operand.
//  - minimax_m31_router_fold_gemm: the folded weight's partial products over S K-chunks, one strided-batched cuBLASLt
//    launch (BF16 x BF16 -> fp32), no split-K reduce launch: the norm reduces the S partials in a fixed order.
//  - minimax_m31_add_rmsnorm_fold: minimax_m31_add_rmsnorm (bit for bit its outputs) that also writes the logits,
//    rstd x the partials summed.
// DEP_ROUTER_SPLITK_REDUCE (minimax_m31_nvfp4__sm_107__dep/router_splitk.py), on the stock router GEMM:
//  - minimax_m31_router_splitk_reduce: the split-K reduce of minimax_m31_router_fold_gemm's partials in split order,
//    one thread per logit: with the stock GEMM's split count it is the stock router's logits bit for bit.

#include "minimax_m3/csrc/m31/addRmsNormSm107.h"
#include "minimax_m3/csrc/m31/routerFoldSm107.h"
#include "minimax_m3/csrc/m31/routerSplitkReduceSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <torch/extension.h>

#include <cstdint>
#include <unordered_map>
#include <utility>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

#define M31_FOLD_CUBLASLT_CHECK(call)                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        cublasStatus_t const status_ = (call);                                                                         \
        TORCH_CHECK(status_ == CUBLAS_STATUS_SUCCESS, #call " failed with status ", static_cast<int>(status_));        \
    } while (0)

constexpr size_t kFoldWorkspaceBytes = size_t{32} << 20;

bool aligned16(torch::Tensor const& t)
{
    return t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

// One workspace per (device, stream), reused so a captured graph keeps a valid pointer.
at::Tensor const& foldWorkspace(c10::Device device, cudaStream_t stream)
{
    struct KeyHash
    {
        std::size_t operator()(std::pair<int, cudaStream_t> const& key) const noexcept
        {
            return std::hash<int>()(key.first) ^ (std::hash<cudaStream_t>()(key.second) << 1);
        }
    };

    thread_local std::unordered_map<std::pair<int, cudaStream_t>, at::Tensor, KeyHash> workspaces;
    auto const key = std::make_pair(static_cast<int>(device.index()), stream);
    auto it = workspaces.find(key);
    if (it == workspaces.end())
    {
        it = workspaces
                 .emplace(key,
                     torch::empty(static_cast<int64_t>(kFoldWorkspaceBytes),
                         torch::TensorOptions().dtype(torch::kUInt8).device(device)))
                 .first;
    }
    return it->second;
}

//! The nine CUBLASLT_ALGO_CONFIG attributes of a pinned fold GEMM configuration, in the order `algo` lists them.
cublasLtMatmulAlgoConfigAttributes_t const kFoldAlgoAttrs[9]
    = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
        CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

} // namespace

//! out (bf16 [M, W + H]) = [exact BF16 of q (E4M3 [M, W]) with its swizzled UE8M0 scales sf | residual (bf16 [M, H])].
void minimaxM31RouterFoldOperand(
    torch::Tensor const& q, torch::Tensor const& sf, torch::Tensor const& residual, torch::Tensor& out)
{
    TORCH_CHECK(q.is_cuda() && q.dim() == 2 && q.scalar_type() == at::kFloat8_e4m3fn && aligned16(q),
        "minimax_m31_router_fold_operand: q must be a contiguous 16-byte-aligned E4M3 [M, W]");
    int64_t const rows = q.size(0), width = q.size(1);
    TORCH_CHECK(width % 32 == 0, "minimax_m31_router_fold_operand: W must be a multiple of 32");
    TORCH_CHECK(residual.dim() == 2 && residual.size(0) == rows && residual.scalar_type() == at::kBFloat16
            && residual.size(1) % 8 == 0 && aligned16(residual),
        "minimax_m31_router_fold_operand: residual must be a contiguous 16-byte-aligned bf16 [M, H], H % 8 == 0");
    int64_t const hidden = residual.size(1);
    int64_t const sfBytes = (rows + 127) / 128 * 128 * ((width / 32 + 3) / 4 * 4);
    TORCH_CHECK(sf.is_contiguous() && sf.numel() * sf.element_size() >= sfBytes,
        "minimax_m31_router_fold_operand: sf must hold the swizzled scales of M rows");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == rows && out.size(1) == width + hidden
            && out.scalar_type() == at::kBFloat16 && aligned16(out),
        "minimax_m31_router_fold_operand: out must be a contiguous 16-byte-aligned bf16 [M, W + H]");
    TORCH_CHECK(sf.device() == q.device() && residual.device() == q.device() && out.device() == q.device(),
        "minimax_m31_router_fold_operand: every operand on q's device");
    TORCH_CHECK(rows <= INT32_MAX, "minimax_m31_router_fold_operand: too many rows");
    at::cuda::CUDAGuard const guard(q.device());
    cudaError_t const e = TRTLLM_MV2_NS::kernels::minimaxM31::invokeRouterFoldOperand(
        reinterpret_cast<uint8_t const*>(q.data_ptr()), reinterpret_cast<uint8_t const*>(sf.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(residual.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int>(rows), static_cast<int>(width), static_cast<int>(hidden),
        at::cuda::getCurrentCUDAStream(q.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_router_fold_operand launch: ", cudaGetErrorString(e));
}

//! partials (fp32 [S, M, N]) [s] = operand[:, chunk s] x weight[:, chunk s]^T over S equal K-chunks; operand bf16
//! [M, K], weight bf16 [N, K], K % (8 S) == 0. One strided-batched cuBLASLt matmul at a 32 MiB workspace: cuBLASLt's
//! own heuristic, or the configuration `algo` names (the nine CUBLASLT_ALGO_CONFIG attributes: id, tile, stages,
//! split-K, reduction scheme, CTA swizzling, custom option, inner shape, cluster shape), which must have split-K 1 so
//! every partial keeps the heuristic's in-order K accumulation; a configuration cuBLASLt rejects for the problem
//! raises. Deterministic for a given (M, N, K, S, algo) and build.
void minimaxM31RouterFoldGemm(
    torch::Tensor const& operand, torch::Tensor const& weight, torch::Tensor& partials, at::OptionalIntArrayRef algo)
{
    TORCH_CHECK(operand.is_cuda() && operand.dim() == 2 && operand.scalar_type() == at::kBFloat16 && aligned16(operand),
        "minimax_m31_router_fold_gemm: operand must be a contiguous 16-byte-aligned bf16 [M, K]");
    TORCH_CHECK(weight.dim() == 2 && weight.scalar_type() == at::kBFloat16 && aligned16(weight)
            && weight.size(1) == operand.size(1),
        "minimax_m31_router_fold_gemm: weight must be a contiguous 16-byte-aligned bf16 [N, K]");
    TORCH_CHECK(partials.dim() == 3 && partials.scalar_type() == at::kFloat && partials.is_contiguous()
            && partials.size(1) == operand.size(0) && partials.size(2) == weight.size(0) && partials.size(0) >= 1,
        "minimax_m31_router_fold_gemm: partials must be a contiguous fp32 [S, M, N]");
    TORCH_CHECK(weight.device() == operand.device() && partials.device() == operand.device(),
        "minimax_m31_router_fold_gemm: every operand on one device");
    int64_t const m = operand.size(0), k = operand.size(1), n = weight.size(0), s = partials.size(0);
    TORCH_CHECK(k % (8 * s) == 0, "minimax_m31_router_fold_gemm: K must split into S chunks of a multiple of 8");
    if (m == 0)
    {
        return;
    }
    int64_t const kc = k / s;
    at::cuda::CUDAGuard const guard(operand.device());
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(operand.get_device());
    auto handle = reinterpret_cast<cublasLtHandle_t>(at::cuda::getCurrentCUDABlasLtHandle());
    cublasLtMatmulDesc_t op{nullptr};
    cublasLtMatrixLayout_t a{nullptr}, b{nullptr}, c{nullptr};
    cublasOperation_t const transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    M31_FOLD_CUBLASLT_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    M31_FOLD_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
    M31_FOLD_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
    // Column-major: D[N, M] (batch s) = op(A)[N, Kc] x B[Kc, M], A = weight chunk s (Kc x N, ld K), B = operand chunk s
    // (Kc x M, ld K), D = partials[s] (N x M, ld N).
    M31_FOLD_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, kc, n, k));
    M31_FOLD_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, kc, m, k));
    M31_FOLD_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, n, m, n));
    int32_t const batch = static_cast<int32_t>(s);
    int64_t const strideA = kc, strideB = kc, strideC = m * n;
    for (auto [layout, stride] : {std::make_pair(a, strideA), std::make_pair(b, strideB), std::make_pair(c, strideC)})
    {
        M31_FOLD_CUBLASLT_CHECK(
            cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        M31_FOLD_CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    }
    cublasLtMatmulAlgo_t pinned{};
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (algo.has_value())
    {
        auto const config = *algo;
        TORCH_CHECK(config.size() == 9,
            "minimax_m31_router_fold_gemm: algo must list the nine CUBLASLT_ALGO_CONFIG "
            "attributes, got ",
            config.size());
        TORCH_CHECK(config[3] == 1, "minimax_m31_router_fold_gemm: a pinned algo must have split-K 1");
        status = cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F,
            CUDA_R_32F, static_cast<int>(config[0]), &pinned);
        for (size_t i = 1; i < 9 && status == CUBLAS_STATUS_SUCCESS; ++i)
        {
            size_t size = 0;
            status = cublasLtMatmulAlgoConfigGetAttribute(&pinned, kFoldAlgoAttrs[i], nullptr, 0, &size);
            uint64_t const value = static_cast<uint64_t>(config[i]);
            if (status == CUBLAS_STATUS_SUCCESS)
            {
                status = size > 0 && size <= sizeof(value)
                    ? cublasLtMatmulAlgoConfigSetAttribute(&pinned, kFoldAlgoAttrs[i], &value, size)
                    : CUBLAS_STATUS_INVALID_VALUE;
            }
        }
        cublasLtMatmulHeuristicResult_t check{};
        if (status == CUBLAS_STATUS_SUCCESS)
        {
            status = cublasLtMatmulAlgoCheck(handle, op, a, b, c, c, &pinned, &check);
        }
        if (status == CUBLAS_STATUS_SUCCESS && check.workspaceSize > kFoldWorkspaceBytes)
        {
            status = CUBLAS_STATUS_NOT_SUPPORTED;
        }
    }
    float const alpha = 1.0f, beta = 0.0f;
    auto const& ws = foldWorkspace(operand.device(), stream);
    if (status == CUBLAS_STATUS_SUCCESS)
    {
        status = cublasLtMatmul(handle, op, &alpha, weight.data_ptr(), a, operand.data_ptr(), b, &beta,
            partials.data_ptr(), c, partials.data_ptr(), c, algo.has_value() ? &pinned : nullptr, ws.data_ptr(),
            kFoldWorkspaceBytes, stream);
    }
    cublasLtMatrixLayoutDestroy(c);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(a);
    cublasLtMatmulDescDestroy(op);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "minimax_m31_router_fold_gemm: cuBLASLt status ",
        static_cast<int>(status), algo.has_value() ? " (pinned algo)" : "");
}

//! minimax_m31_add_rmsnorm(input, residual, weight, eps, q, sf) (bit for bit its outputs) that also writes logits
//! (fp32 [M, E]) = rstd x the partials (fp32 [S, M, terms x E]) summed split-major, term-minor.
void minimaxM31AddRmsNormFold(torch::Tensor& input, torch::Tensor& residual, torch::Tensor const& weight, double eps,
    std::optional<torch::Tensor> q, std::optional<torch::Tensor> sf, torch::Tensor const& partials,
    torch::Tensor& logits, int64_t terms, bool pdl)
{
    constexpr int64_t kH = TRTLLM_MV2_NS::kernels::minimaxM31::kAddRmsNormHidden;
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(1) == kH && residual.sizes() == input.sizes()
            && weight.dim() == 1 && weight.size(0) == kH,
        "minimax_m31_add_rmsnorm_fold: input / residual [M, 6144], weight [6144]");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16
            && weight.scalar_type() == at::kBFloat16,
        "minimax_m31_add_rmsnorm_fold: bf16 input / residual / weight");
    TORCH_CHECK(aligned16(input) && aligned16(residual) && aligned16(weight),
        "minimax_m31_add_rmsnorm_fold: contiguous 16-byte-aligned input / residual / weight");
    int64_t const rows = input.size(0);
    TORCH_CHECK(rows <= 65535, "minimax_m31_add_rmsnorm_fold: at most 65535 rows");
    TORCH_CHECK(q.has_value() == sf.has_value(), "minimax_m31_add_rmsnorm_fold: q and sf come together");
    TORCH_CHECK(terms >= 1, "minimax_m31_add_rmsnorm_fold: terms >= 1");
    TORCH_CHECK(partials.dim() == 3 && partials.scalar_type() == at::kFloat && partials.is_contiguous()
            && partials.size(1) == rows && partials.size(0) >= 1 && partials.size(2) % terms == 0,
        "minimax_m31_add_rmsnorm_fold: partials must be a contiguous fp32 [S, M, terms x E]");
    int64_t const experts = partials.size(2) / terms;
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) == rows && logits.size(1) == experts
            && logits.scalar_type() == at::kFloat && logits.is_contiguous(),
        "minimax_m31_add_rmsnorm_fold: logits must be a contiguous fp32 [M, E]");
    TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormParams p{};
    if (q.has_value())
    {
        int64_t const sfBytes = (rows + 127) / 128 * 128 * ((kH / 32 + 3) / 4 * 4);
        TORCH_CHECK(q->scalar_type() == at::kFloat8_e4m3fn && q->dim() == 2 && q->size(0) == rows && q->size(1) == kH
                && aligned16(*q),
            "minimax_m31_add_rmsnorm_fold: q must be a contiguous 16-byte-aligned E4M3 [M, 6144]");
        TORCH_CHECK(sf->scalar_type() == at::kByte && sf->is_contiguous() && sf->numel() >= sfBytes
                && reinterpret_cast<uintptr_t>(sf->data_ptr()) % 4 == 0,
            "minimax_m31_add_rmsnorm_fold: sf must be contiguous 4-byte-aligned uint8 of at least scale_bytes(M, "
            "6144)");
        p.q = reinterpret_cast<uint64_t*>(q->data_ptr());
        p.sfWords = reinterpret_cast<uint32_t*>(sf->data_ptr());
    }
    TORCH_CHECK(residual.device() == input.device() && weight.device() == input.device()
            && partials.device() == input.device() && logits.device() == input.device()
            && (!q.has_value() || (q->device() == input.device() && sf->device() == input.device())),
        "minimax_m31_add_rmsnorm_fold: every operand on input's device");
    p.input = reinterpret_cast<__nv_bfloat16*>(input.data_ptr());
    p.residual = reinterpret_cast<__nv_bfloat16*>(residual.data_ptr());
    p.weight = reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr());
    p.numRows = static_cast<int>(rows);
    p.eps = static_cast<float>(eps);
    TRTLLM_MV2_NS::kernels::minimaxM31::AddRmsNormFold fold{};
    fold.partials = partials.data_ptr<float>();
    fold.logits = logits.data_ptr<float>();
    fold.splits = static_cast<int>(partials.size(0));
    fold.terms = static_cast<int>(terms);
    fold.experts = static_cast<int>(experts);
    at::cuda::CUDAGuard const guard(input.device());
    cudaError_t const e = TRTLLM_MV2_NS::kernels::minimaxM31::invokeAddRmsNormFold(
        p, fold, pdl, at::cuda::getCurrentCUDAStream(input.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_add_rmsnorm_fold launch: ", cudaGetErrorString(e));
}

//! logits (fp32 [M, N]) = partials (fp32 [S, M, N]) summed over S in order (round-to-nearest adds).
void minimaxM31RouterSplitkReduce(torch::Tensor const& partials, torch::Tensor& logits, bool pdl)
{
    TORCH_CHECK(
        partials.is_cuda() && partials.dim() == 3 && partials.scalar_type() == at::kFloat && partials.is_contiguous(),
        "minimax_m31_router_splitk_reduce: partials must be a contiguous fp32 [S, M, N]");
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) == partials.size(1) && logits.size(1) == partials.size(2)
            && logits.scalar_type() == at::kFloat && logits.is_contiguous() && logits.device() == partials.device(),
        "minimax_m31_router_splitk_reduce: logits must be a contiguous fp32 [M, N] on the partials' device");
    int const splits = static_cast<int>(partials.size(0));
    TORCH_CHECK(TRTLLM_MV2_NS::kernels::minimaxM31::routerSplitkReduceSplits(splits),
        "minimax_m31_router_splitk_reduce: unsupported split count ", splits);
    int64_t const numElems = partials.size(1) * partials.size(2);
    TORCH_CHECK(numElems <= INT32_MAX, "minimax_m31_router_splitk_reduce: too many logits");
    at::cuda::CUDAGuard const guard(partials.device());
    cudaError_t const e = TRTLLM_MV2_NS::kernels::minimaxM31::invokeRouterSplitkReduce(partials.data_ptr<float>(),
        logits.data_ptr<float>(), splits, static_cast<int>(numElems), pdl,
        at::cuda::getCurrentCUDAStream(partials.get_device()));
    TORCH_CHECK(e == cudaSuccess, "minimax_m31_router_splitk_reduce launch: ", cudaGetErrorString(e));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m31_router_fold_operand(Tensor q, Tensor sf, Tensor residual, Tensor(a!) out) -> ()");
    m.def("minimax_m31_router_fold_gemm(Tensor operand, Tensor weight, Tensor(a!) partials, int[]? algo=None) -> ()");
    m.def(
        "minimax_m31_add_rmsnorm_fold(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps, "
        "Tensor(c!)? q, Tensor(d!)? sf, Tensor partials, Tensor(e!) logits, int terms=3, bool pdl=True) -> ()");
    m.def("minimax_m31_router_splitk_reduce(Tensor partials, Tensor(a!) logits, bool pdl=True) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_router_fold_operand", &TRTLLM_MV2_NS::torch_ext::minimaxM31RouterFoldOperand);
    m.impl("minimax_m31_router_fold_gemm", &TRTLLM_MV2_NS::torch_ext::minimaxM31RouterFoldGemm);
    m.impl("minimax_m31_add_rmsnorm_fold", &TRTLLM_MV2_NS::torch_ext::minimaxM31AddRmsNormFold);
    m.impl("minimax_m31_router_splitk_reduce", &TRTLLM_MV2_NS::torch_ext::minimaxM31RouterSplitkReduce);
}
