/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "cublasScaledMM.h"
#include "cublasScaledMMLut.h"
#include "tensorrt_llm/common/cublasMMWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/kernels/userbuffers/ub_interface.h"
#include "tensorrt_llm/runtime/torchUtils.h"
#include "tensorrt_llm/thop/outputTensor.h"
#include "tensorrt_llm/thop/thUtils.h"
#include "userbuffersTensor.h"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <array>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <torch/extension.h>
#include <tuple>
#include <type_traits>
#include <unordered_map>

using torch::Tensor;

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

using tensorrt_llm::common::check;
using tensorrt_llm::common::CublasMMWrapper;

using cublas_lut::AlgoListType;

CUcontext getCurrentCudaContext()
{
    CUcontext context{};
    CUresult result = cuCtxGetCurrent(&context);
    if (result == CUDA_ERROR_NOT_INITIALIZED || context == nullptr)
    {
        TLLM_CUDA_CHECK(cudaFree(nullptr));
        result = cuCtxGetCurrent(&context);
    }
    TLLM_CHECK_WITH_INFO(result == CUDA_SUCCESS, "cuCtxGetCurrent failed with error %d", result);
    TLLM_CHECK_WITH_INFO(context != nullptr, "Current CUDA context is null");
    return context;
}

// Each locality domain runs under its own green CUDA context, so the wrapper
// cannot be a single thread-local instance.
std::shared_ptr<CublasMMWrapper> getCublasWrapper()
{
    thread_local std::unordered_map<CUcontext, std::shared_ptr<CublasMMWrapper>> cublasWrappers;
    auto& cublasWrapper = cublasWrappers[getCurrentCudaContext()];
    if (!cublasWrapper)
    {
        auto cublasHandle = getCublasHandle();
        auto cublasLtHandle = getCublasLtHandle();
        cublasWrapper = std::make_shared<CublasMMWrapper>(cublasHandle, cublasLtHandle, nullptr, nullptr);
    }

    return cublasWrapper;
}

void set_algo_attr(cublasLtMatmulAlgo_t& algo, std::array<int, 8> const& attr_list)
{
    auto const& [algoId, tileID, stagesID, numsK, reduction, swizzle, customOption_, cga_] = attr_list;
    uint32_t customOption = customOption_;
    uint16_t cga = cga_;
    check_cuda_error(
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tileID, sizeof(tileID)));
    check_cuda_error(
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stagesID, sizeof(stagesID)));
    check_cuda_error(
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &numsK, sizeof(numsK)));
    check_cuda_error(cublasLtMatmulAlgoConfigSetAttribute(
        &algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof(reduction)));
    check_cuda_error(
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle, sizeof(swizzle)));
    check_cuda_error(cublasLtMatmulAlgoConfigSetAttribute(
        &algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &customOption, sizeof(customOption)));
    check_cuda_error(
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cga, sizeof(cga)));
}

bool find_special_algo(cublasLtMatmulAlgo_t& algo, std::shared_ptr<CublasMMWrapper> const& cublasWrapper, int32_t m,
    int32_t n, int32_t k, cublasComputeType_t compType, cudaDataType_t scaleType, cudaDataType_t aType,
    cudaDataType_t bType, cudaDataType_t outType)
{
    int32_t mp2 = std::max(nextPowerOfTwo(m), 8);
    AlgoListType const* algo_list = nullptr;
    if ((aType == CUDA_R_16BF || aType == CUDA_R_16F) && (outType == aType || outType == CUDA_R_32F)
        && compType == CUBLAS_COMPUTE_32F)
    {
        if (tensorrt_llm::common::getSMVersion() == 120)
        {
            if (auto iter = cublas_lut::sm120_bf16_algo_list.find({mp2, k, n});
                iter != cublas_lut::sm120_bf16_algo_list.end())
            {
                check_cuda_error(cublasLtMatmulAlgoInit(cublasWrapper->getCublasLtHandle(), compType, scaleType, aType,
                    bType, outType, outType, iter->second[0], &algo));
                set_algo_attr(algo, iter->second);
                TLLM_LOG_DEBUG("Found SM120 cublasLt algo for m=%d, k=%d, n=%d\n", m, k, n);
                return true;
            }
        }
        // TODO: remove this after cublas fix the heuristic for Spark
        algo_list = tensorrt_llm::common::getSMVersion() == 121 ? &cublas_lut::spark_bf16_algo_list
                                                                : &cublas_lut::bf16_algo_list;
    }
    else if (aType == CUDA_R_8F_E4M3 && compType == CUBLAS_COMPUTE_32F)
    {
        if (tensorrt_llm::common::getSMVersion() == 103)
        {
            // Configs for an exact m take precedence on the architecture they were tuned on.
            if (auto exact_iter = cublas_lut::sm103_fp8_exact_m_algo_list.find({m, k, n});
                exact_iter != cublas_lut::sm103_fp8_exact_m_algo_list.end())
            {
                check_cuda_error(cublasLtMatmulAlgoInit(cublasWrapper->getCublasLtHandle(), compType, scaleType, aType,
                    bType, outType, outType, exact_iter->second[0], &algo));
                set_algo_attr(algo, exact_iter->second);
                // The exact-m configs were tuned with the inner shape left undefined.
                uint16_t const innerShape = CUBLASLT_MATMUL_INNER_SHAPE_UNDEFINED;
                check_cuda_error(cublasLtMatmulAlgoConfigSetAttribute(
                    &algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &innerShape, sizeof(innerShape)));
                TLLM_LOG_DEBUG("Found exact-m cublasLt algo for m=%d, k=%d, n=%d\n", m, k, n);
                return true;
            }
        }
        algo_list = &cublas_lut::fp8_algo_list;
    }
    else
    {
        TLLM_LOG_DEBUG(
            "No special cublasLt algo found for aType=%d, outType=%d, compType=%d\n", aType, outType, compType);
        return false;
    }
    if (auto algo_iter = algo_list->find({mp2, k, n}); algo_iter != algo_list->end())
    {
        int const algoID = algo_iter->second[0];
        check_cuda_error(cublasLtMatmulAlgoInit(
            cublasWrapper->getCublasLtHandle(), compType, scaleType, aType, bType, outType, outType, algoID, &algo));
        TLLM_LOG_DEBUG("Found special cublasLt algo for m=%d, k=%d, n=%d\n", m, k, n);
        set_algo_attr(algo, algo_iter->second);
    }
    else
    {
        int const algoID = 66; // CUBLASLT_MATMUL_ALGO_NVJET
        check_cuda_error(cublasLtMatmulAlgoInit(
            cublasWrapper->getCublasLtHandle(), compType, scaleType, aType, bType, outType, outType, algoID, &algo));
        TLLM_LOG_DEBUG("No special cublasLt algo found for m=%d, k=%d, n=%d\n", m, k, n);
        return false;
    }
    TLLM_LOG_DEBUG("Found special cublasLt algo for m=%d, k=%d, n=%d\n", m, k, n);
    return true;
}

bool find_special_algo_deprecated(cublasLtMatmulAlgo_t& algo, std::shared_ptr<CublasMMWrapper> const& cublasWrapper,
    int32_t m, int32_t n, int32_t k, cublasComputeType_t compType, cudaDataType_t scaleType, cudaDataType_t aType,
    cudaDataType_t bType, cudaDataType_t outType)
{
    int32_t mp2 = std::max(nextPowerOfTwo(m), 8);
    if (aType != CUDA_R_8F_E4M3 || compType != CUBLAS_COMPUTE_32F)
    {
        return false;
    }
    int const algoID = 52;
    check_cuda_error(cublasLtMatmulAlgoInit(
        cublasWrapper->getCublasLtHandle(), compType, scaleType, aType, bType, outType, outType, algoID, &algo));
    int tileID = CUBLASLT_MATMUL_TILE_256x128;
    int swizzle = 0;
    uint16_t cga = CUBLASLT_CLUSTER_SHAPE_2x1x1;
    int const stagesID = CUBLASLT_MATMUL_STAGES_128xAUTO;
    int const numsK = -1;
    int const reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (mp2 <= 64)
    {
        tileID = CUBLASLT_MATMUL_TILE_64x64;
        swizzle = 1;
        if (n > k) // qkv & gate_up
            cga = CUBLASLT_CLUSTER_SHAPE_13x1x1;
        else       // o & down
            cga = CUBLASLT_CLUSTER_SHAPE_10x1x1;
    }
    else if (mp2 <= 256)
    {
        if (n > k) // qkv & gate_up
            tileID = CUBLASLT_MATMUL_TILE_192x128;
        else       // o & down
            tileID = CUBLASLT_MATMUL_TILE_128x128;
        swizzle = 1;
        cga = CUBLASLT_CLUSTER_SHAPE_1x2x1;
    }
    else if (mp2 <= 2048)
    {
        if (n > k) // qkv & gate_up
            tileID = CUBLASLT_MATMUL_TILE_160x128;
        else       // o & down
            tileID = CUBLASLT_MATMUL_TILE_256x128;
    }
    else
    {
        return false;
    }
    set_algo_attr(algo, {tileID, stagesID, numsK, reduction, swizzle, 0, cga});
    return true;
}

// Helper function: Get or create a workspace tensor for the given (device, stream).
// Workspace is reused across multiple GEMM calls so the pointer captured by the
// cublasLt kernel remains valid for CUDA-graph capture/replay. Keyed by
// (device, stream) so concurrent GEMMs on different streams of the same device
// don't race on the same scratch bytes.
inline at::Tensor const& getWorkspaceTensor(c10::Device device, cudaStream_t stream)
{
    struct KeyHash
    {
        std::size_t operator()(std::pair<int, cudaStream_t> const& key) const noexcept
        {
            return std::hash<int>()(key.first) ^ (std::hash<cudaStream_t>()(key.second) << 1);
        }
    };

    thread_local std::unordered_map<std::pair<int, cudaStream_t>, at::Tensor, KeyHash> workspace_tensors;
    auto key = std::make_pair(device.index(), stream);

    if (workspace_tensors.find(key) == workspace_tensors.end())
    {
        workspace_tensors[key]
            = torch::empty(CUBLAS_WORKSPACE_SIZE, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    }

    return workspace_tensors[key];
}

void cublas_gemm_caller(torch::Tensor& out, torch::Tensor const& a, torch::Tensor const& b,
    std::optional<at::Tensor> const& scale_a, std::optional<at::Tensor> const& scale_b,
    std::optional<at::Tensor> const& bias, bool fast_acc = false)
{
    bool use_scale = false;
    if (scale_a.has_value() && scale_b.has_value())
    {
        use_scale = true;
    }

    int32_t m = a.sizes()[0];
    int32_t n = b.sizes()[1];
    int32_t k = a.sizes()[1];

    at::cuda::CUDAGuard deviceGuard(a.device());
    auto cublasWrapper = getCublasWrapper();

    cudaDataType_t aType = convert_torch_dtype(a.scalar_type());
    cudaDataType_t bType = convert_torch_dtype(b.scalar_type());
    cudaDataType_t outType = convert_torch_dtype(out.scalar_type());

    // hardcode compute type for FP8
    cublasComputeType_t compType = CUBLAS_COMPUTE_32F;
    cudaDataType_t scaleType = CUDA_R_32F;
    cublasWrapper->setGemmConfig(aType, bType, outType, /*computeType=*/scaleType);

    auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
    auto const& workspace = getWorkspaceTensor(a.device(), stream.stream());

    auto* a_ptr = static_cast<void*>(a.data_ptr());
    auto* b_ptr = static_cast<void*>(b.data_ptr());
    auto* out_ptr = static_cast<void*>(out.data_ptr());
    auto* ws_ptr = static_cast<void*>(workspace.data_ptr());
    void* a_scale = nullptr;
    void* b_scale = nullptr;
    if (use_scale)
    {
        a_scale = static_cast<void*>(scale_a.value().data_ptr());
        b_scale = static_cast<void*>(scale_b.value().data_ptr());
    }

    bool use_bias = bias.has_value();
    void* bias_ptr = nullptr;
    if (use_bias)
    {
        bias_ptr = static_cast<void*>(bias.value().data_ptr());
    }

    cublasWrapper->setStream(stream);
    cublasWrapper->setWorkspace(ws_ptr);

    // set algo according to m/n/k
    cublasLtMatmulAlgo_t algo;
#if CUDART_VERSION < 12080
    // nvjet is not supported
    bool has_algo
        = find_special_algo_deprecated(algo, cublasWrapper, m, n, k, compType, scaleType, aType, bType, outType);
#else
    bool has_algo = find_special_algo(algo, cublasWrapper, m, n, k, compType, scaleType, aType, bType, outType);
#endif

    // swap A and B. A is column major, B is row major.
    cublasWrapper->createDescriptors(
        CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, /*lda=*/k, /*ldb=*/k, /*ldc=*/n, /*fastAcc=*/fast_acc);
    if (use_scale)
        cublasWrapper->setScaleDescriptors(a_scale, b_scale);
    if (use_bias)
        cublasWrapper->setBiasDescriptor(bias_ptr);
    cublasWrapper->Gemm(CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, /*A=*/b_ptr, /*lda=*/k, /*B=*/a_ptr, /*ldb=*/k, out_ptr,
        /*ldc=*/n, 1.0F, 0.0F, algo, has_algo, true);
    cublasWrapper->destroyDescriptors();
}

// cuBLASLt epilogues of cublas_scaled_mm beyond the default bias add.
enum class ScaledMmEpilogue : int64_t
{
    kDefault = 0, // bias added when given
    kGelu = 1,    // tanh GELU after the optional bias
};

struct EpilogueAlgoKey
{
    int device;
    int64_t m, n, k, lda, ldb, ldd;
    int epilogue;
    int outType;
    int biasType;

    bool operator<(EpilogueAlgoKey const& o) const
    {
        return std::tie(device, m, n, k, lda, ldb, ldd, epilogue, outType, biasType)
            < std::tie(o.device, o.m, o.n, o.k, o.lda, o.ldb, o.ldd, o.epilogue, o.outType, o.biasType);
    }
};

// FP8 x FP8 GEMM with a GELU / bias epilogue and an optional e4m3 output scaled by d_scale, on the
// same CublasMMWrapper pipeline as cublas_gemm_caller: a tuned LUT algorithm when one exists and
// passes checkTactic, otherwise the heuristic's first choice, cached per problem.
void cublaslt_fp8_epilogue_gemm(Tensor& out, Tensor const& a, Tensor const& b, Tensor const& scale_a,
    Tensor const& scale_b, std::optional<at::Tensor> const& bias, ScaledMmEpilogue epilogue,
    std::optional<at::Tensor> const& d_scale)
{
    int32_t const m = a.size(0);
    int32_t const n = b.size(1);
    int32_t const k = a.size(1);
    bool const outFp8 = out.scalar_type() == torch::kFloat8_e4m3fn;
    TORCH_CHECK(outFp8 || out.scalar_type() == torch::kBFloat16, "cublas_scaled_mm epilogues output bf16 or e4m3");
    TORCH_CHECK(outFp8 == d_scale.has_value(), "e4m3 output needs d_scale, and d_scale needs e4m3 output");
    if (outFp8)
    {
        CHECK_TH_CUDA(d_scale.value());
        TORCH_CHECK(d_scale->scalar_type() == torch::kFloat32 && d_scale->numel() == 1,
            "cublas_scaled_mm: d_scale must be float32 [1]");
    }
    TORCH_CHECK(scale_a.numel() == 1 && scale_b.numel() == 1, "cublas_scaled_mm epilogues need per-tensor scales");
    TORCH_CHECK(scale_a.scalar_type() == torch::kFloat32 && scale_b.scalar_type() == torch::kFloat32,
        "cublas_scaled_mm epilogues need float32 scales");
    cudaDataType_t biasType = CUDA_R_16BF;
    if (bias.has_value())
    {
        TORCH_CHECK(bias->numel() == n && bias->is_contiguous(), "bias must be contiguous [n]");
        TORCH_CHECK(bias->is_cuda() && bias->device() == a.device(), "bias must be on the device of mat_a");
        biasType = convert_torch_dtype(bias->scalar_type());
    }

    at::cuda::CUDAGuard deviceGuard(a.device());
    auto cublasWrapper = getCublasWrapper();
    auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
    auto const& workspace = getWorkspaceTensor(a.device(), stream.stream());

    cudaDataType_t const outType = convert_torch_dtype(out.scalar_type());
    cublasComputeType_t const compType = CUBLAS_COMPUTE_32F;
    cudaDataType_t const scaleType = CUDA_R_32F;
    // An e4m3 D still takes a bf16 C descriptor; C is not read with beta = 0.
    cublasWrapper->setGemmConfig(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, /*computeType=*/scaleType);
    cublasWrapper->setStream(stream);
    cublasWrapper->setWorkspace(workspace.data_ptr());

    bool const gelu = epilogue == ScaledMmEpilogue::kGelu;
    // The tuned LUT covers the default path's case (bf16 output, no GELU); look it up before the
    // descriptors exist, as cublas_gemm_caller does. Gemm() checks the algorithm against them.
    cublasLtMatmulAlgo_t algo;
    bool hasAlgo = false;
    if (!outFp8 && !gelu)
    {
#if CUDART_VERSION < 12080
        hasAlgo = find_special_algo_deprecated(
            algo, cublasWrapper, m, n, k, compType, scaleType, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, outType);
#else
        hasAlgo = find_special_algo(
            algo, cublasWrapper, m, n, k, compType, scaleType, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, outType);
#endif
    }

    int32_t const lda = b.stride(1);
    int32_t const ldb = a.stride(0);
    int32_t const ldd = out.stride(0);
    // Row-major out = a @ b is column-major out^T = b^T (A, transposed) x a^T (B).
    cublasWrapper->createDescriptors(CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, lda, ldb, ldd, /*fastAcc=*/1);
    cublasWrapper->setScaleDescriptors(scale_b.data_ptr(), scale_a.data_ptr());
    cublasLtEpilogue_t const epi = bias.has_value() ? (gelu ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_BIAS)
                                                    : (gelu ? CUBLASLT_EPILOGUE_GELU : CUBLASLT_EPILOGUE_DEFAULT);
    cublasWrapper->setEpilogueDescriptor(epi, bias.has_value() ? bias->data_ptr() : nullptr, biasType);
    if (outFp8)
    {
        cublasWrapper->setOutputDescriptor(outType);
        cublasWrapper->setDScaleDescriptor(d_scale->data_ptr());
    }

    if (!hasAlgo)
    {
        static std::mutex algoMutex;
        // The first valid heuristic per problem; absent when none fits the workspace.
        static std::map<EpilogueAlgoKey, std::optional<cublasLtMatmulAlgo_t>> algos;
        std::lock_guard<std::mutex> lock(algoMutex);
        EpilogueAlgoKey const key{a.get_device(), m, n, k, lda, ldb, ldd, static_cast<int>(epi),
            static_cast<int>(outType), static_cast<int>(biasType)};
        auto it = algos.find(key);
        if (it == algos.end())
        {
            std::optional<cublasLtMatmulAlgo_t> best;
            for (auto const& h : cublasWrapper->getTactics(CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, lda, ldb, ldd))
            {
                if (h.state == CUBLAS_STATUS_SUCCESS && h.workspaceSize <= CUBLAS_WORKSPACE_SIZE)
                {
                    best = h.algo;
                    break;
                }
            }
            if (!best)
            {
                TLLM_LOG_WARNING(
                    "cublas_scaled_mm: no cuBLASLt algorithm for m=%d, n=%d, k=%d, epilogue=%d; using the default", m,
                    n, k, static_cast<int>(epi));
            }
            it = algos.emplace(key, best).first;
        }
        hasAlgo = it->second.has_value();
        if (hasAlgo)
        {
            algo = *it->second;
        }
    }
    cublasWrapper->Gemm(CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, /*A=*/b.data_ptr(), lda, /*B=*/a.data_ptr(), ldb,
        out.data_ptr(), ldd, 1.0F, 0.0F, algo, hasAlgo, /*usingCublasLt=*/true);
    cublasWrapper->destroyDescriptors();
}

} // namespace

Tensor& cublas_scaled_mm_out(Tensor const& mat_a, Tensor const& mat_b, Tensor const& scale_a, Tensor const& scale_b,
    std::optional<at::Tensor> const& bias, Tensor& out, int64_t epilogue, std::optional<at::Tensor> const& d_scale)
{
    // Check device
    CHECK_TH_CUDA(mat_a);
    CHECK_TH_CUDA(mat_b);
    CHECK_TH_CUDA(scale_a);
    CHECK_TH_CUDA(scale_b);
    CHECK_TH_CUDA(out);

    TORCH_CHECK(mat_a.dim() == 2 && mat_b.dim() == 2 && out.dim() == 2);
    TORCH_CHECK(out.sizes()[0] == mat_a.sizes()[0] && mat_a.sizes()[1] == mat_b.sizes()[0]
        && mat_b.sizes()[1] == out.sizes()[1]);
    TORCH_CHECK(scale_a.numel() == 1 || scale_a.numel() == mat_a.sizes()[0]);
    TORCH_CHECK(scale_b.numel() == 1 || scale_b.numel() == mat_b.sizes()[1]);

    // Check for strides and alignment
    TORCH_CHECK(mat_a.strides()[1] == 1 && out.strides()[1] == 1);           // Row-major
    TORCH_CHECK(mat_b.strides()[0] == 1);                                    // Column-major
    TORCH_CHECK(out.strides()[0] % 16 == 0 && mat_b.strides()[1] % 16 == 0); // 16 Byte Alignment
    TORCH_CHECK(scale_a.is_contiguous() && scale_b.is_contiguous());

    TORCH_CHECK(mat_a.dtype() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(mat_b.dtype() == torch::kFloat8_e4m3fn);

    TORCH_CHECK(epilogue == static_cast<int64_t>(ScaledMmEpilogue::kDefault)
            || epilogue == static_cast<int64_t>(ScaledMmEpilogue::kGelu),
        "cublas_scaled_mm: epilogue must be 0 (default) or 1 (GELU)");
    if (epilogue == static_cast<int64_t>(ScaledMmEpilogue::kDefault) && !d_scale.has_value())
    {
        cublas_gemm_caller(out, mat_a, mat_b, scale_a, scale_b, bias, true);
        return out;
    }
    cublaslt_fp8_epilogue_gemm(
        out, mat_a, mat_b, scale_a, scale_b, bias, static_cast<ScaledMmEpilogue>(epilogue), d_scale);
    return out;
}

// epilogue: 0 adds the optional bias; 1 applies tanh GELU after the optional bias.
// d_scale: float32 [1] multiplier applied before an e4m3 output (1 / output dequant scale).
Tensor cublas_scaled_mm(Tensor const& mat_a, Tensor const& mat_b, Tensor const& scale_a, Tensor const& scale_b,
    std::optional<at::Tensor> const& bias, std::optional<c10::ScalarType> out_dtype, int64_t output_buffer_kind,
    c10::optional<torch::List<int64_t>> group, int64_t epilogue, std::optional<at::Tensor> const& d_scale)
{
    TORCH_CHECK(mat_a.dim() == 2 && mat_b.dim() == 2);
    auto const out_dtype_ = out_dtype.value_or(mat_a.scalar_type());

    std::vector<int64_t> output_size = {mat_a.sizes()[0], mat_b.sizes()[1]};

    auto [out, _] = torch_ext::allocate_output(
        output_size, out_dtype_, mat_a.device(), static_cast<torch_ext::BufferKind>(output_buffer_kind), group);

    return cublas_scaled_mm_out(mat_a, mat_b, scale_a, scale_b, bias, out, epilogue, d_scale);
}

Tensor& cublas_mm_out(Tensor const& mat_a, Tensor const& mat_b, std::optional<at::Tensor> const& bias, Tensor& out)
{
    // Check device
    CHECK_TH_CUDA(mat_a);
    CHECK_TH_CUDA(mat_b);
    CHECK_TH_CUDA(out);

    TORCH_CHECK(mat_a.dim() == 2 && mat_b.dim() == 2 && out.dim() == 2);
    // TODO: consider remove mat_b.to() and add extra transa & transb flag like trt's matmul
    TORCH_CHECK(out.sizes()[0] == mat_a.sizes()[0] && mat_a.sizes()[1] == mat_b.sizes()[0]
        && mat_b.sizes()[1] == out.sizes()[1]);

    // Check for strides and alignment
    TORCH_CHECK(mat_a.strides()[1] == 1 && out.strides()[1] == 1); // Row-major
    TORCH_CHECK(mat_b.strides()[0] == 1);                          // Column-major

    cublas_gemm_caller(out, mat_a, mat_b, at::nullopt, at::nullopt, bias, false);
    return out;
}

Tensor cublas_mm(Tensor const& mat_a, Tensor const& mat_b, std::optional<at::Tensor> const& bias,
    std::optional<c10::ScalarType> out_dtype, int64_t output_buffer_kind, c10::optional<torch::List<int64_t>> group)
{
    TORCH_CHECK(mat_a.dim() == 2 && mat_b.dim() == 2);
    auto const out_dtype_ = out_dtype.value_or(mat_a.scalar_type());
    std::vector<int64_t> output_size = {mat_a.sizes()[0], mat_b.sizes()[1]};
    auto [out, _] = torch_ext::allocate_output(
        output_size, out_dtype_, mat_a.device(), static_cast<torch_ext::BufferKind>(output_buffer_kind), group);
    return cublas_mm_out(mat_a, mat_b, bias, out);
}

namespace
{

template <typename T>
bool setAlgoConfigId(cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr, int64_t id)
{
    T const value = static_cast<T>(id);
    return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &value, sizeof(value)) == CUBLAS_STATUS_SUCCESS;
}

template <typename T>
std::optional<T> getAlgoCap(cublasLtMatmulAlgo_t const& algo, cublasLtMatmulAlgoCapAttributes_t attr)
{
    T value{};
    size_t written = 0;
    return cublasLtMatmulAlgoCapGetAttribute(&algo, attr, &value, sizeof(value), &written) == CUBLAS_STATUS_SUCCESS
        ? std::optional<T>(value)
        : std::nullopt;
}

// Whether id is 0 (undefined) or one of the algo's uint32 ids of an array capability.
bool algoCapListHas(cublasLtMatmulAlgo_t const& algo, cublasLtMatmulAlgoCapAttributes_t attr, int64_t id)
{
    if (id == 0)
    {
        return true;
    }
    size_t bytes = 0;
    if (id < 0 || id > 0xFFFFFFFFLL
        || cublasLtMatmulAlgoCapGetAttribute(&algo, attr, nullptr, 0, &bytes) != CUBLAS_STATUS_SUCCESS)
    {
        return false;
    }
    std::vector<uint32_t> ids(bytes / sizeof(uint32_t));
    if (ids.empty())
    {
        return false;
    }
    return cublasLtMatmulAlgoCapGetAttribute(&algo, attr, ids.data(), ids.size() * sizeof(uint32_t), &bytes)
        == CUBLAS_STATUS_SUCCESS
        && std::find(ids.begin(), ids.end(), static_cast<uint32_t>(id)) != ids.end();
}

// Whether config ids (tile, stages, split-K, reduction, swizzle, custom option, cluster, inner shape) are within the
// capabilities of the initialized algo: cublasLtMatmulAlgoCheck does not range-check every id.
bool algoCapsAllow(cublasLtMatmulAlgo_t const& algo, int64_t const* ids, int64_t innerShape)
{
    auto const splitK = getAlgoCap<int32_t>(algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT);
    auto const reductions = getAlgoCap<uint32_t>(algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK);
    auto const swizzling = getAlgoCap<uint32_t>(algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT);
    auto const customMax = getAlgoCap<int32_t>(algo, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    return splitK && reductions && swizzling && customMax && algoCapListHas(algo, CUBLASLT_ALGO_CAP_TILE_IDS, ids[0])
        && algoCapListHas(algo, CUBLASLT_ALGO_CAP_STAGES_IDS, ids[1]) && ids[2] >= 0 && (ids[2] <= 1 || *splitK != 0)
        && ids[2] <= 0x7FFFFFFFLL && ids[3] >= 0 && ids[3] <= 0xFFFFFFFFLL
        && (static_cast<uint64_t>(ids[3]) & ~static_cast<uint64_t>(*reductions)) == 0 && ids[4] >= 0
        && ids[4] <= static_cast<int64_t>(*swizzling) && ids[5] >= 0 && ids[5] <= *customMax && ids[6] >= 0
        && ids[6] < CUBLASLT_CLUSTER_SHAPE_END && innerShape >= 0 && innerShape < CUBLASLT_MATMUL_INNER_SHAPE_END;
}

// This thread's cuBLASLt handle in the current CUDA context, which green contexts of one device do not share.
cublasLtHandle_t threadCublasLtHandle()
{
    thread_local std::unordered_map<CUcontext, std::shared_ptr<cublasLtHandle_t>> handles;
    auto& handle = handles[getCurrentCudaContext()];
    if (!handle)
    {
        handle = getCublasLtHandle();
    }
    return *handle;
}

using MatmulDesc = std::unique_ptr<std::remove_pointer_t<cublasLtMatmulDesc_t>, decltype(&cublasLtMatmulDescDestroy)>;
using MatrixLayout
    = std::unique_ptr<std::remove_pointer_t<cublasLtMatrixLayout_t>, decltype(&cublasLtMatrixLayoutDestroy)>;

MatrixLayout makeLayout(cudaDataType_t type, int64_t rows, int64_t cols, int64_t ld)
{
    cublasLtMatrixLayout_t layout = nullptr;
    check_cuda_error(cublasLtMatrixLayoutCreate(&layout, type, rows, cols, ld));
    return MatrixLayout(layout, &cublasLtMatrixLayoutDestroy);
}

// One problem's descriptors and algo: out[M, N] = x[M, K] @ w[N, K]^T with BF16 inputs and FP32 accumulation, as
// the column-major D(N x M) = W^T X. The algo is the tactic's when this cuBLAS accepts it, else the heuristic's best.
class Bf16GemmPlan
{
public:
    // dims = {M, N, K, ldx, ldw, ldo}; tactic = {} or {SM count target, 8 or 9 config ids}.
    Bf16GemmPlan(
        cublasLtHandle_t handle, std::array<int64_t, 6> const& dims, bool outFp32, std::vector<int64_t> const& tactic)
        : mOp(nullptr, &cublasLtMatmulDescDestroy)
        , mA(makeLayout(CUDA_R_16BF, dims[2], dims[1], dims[4]))
        , mB(makeLayout(CUDA_R_16BF, dims[2], dims[0], dims[3]))
        , mD(makeLayout(outFp32 ? CUDA_R_32F : CUDA_R_16BF, dims[1], dims[0], dims[5]))
        , mOutType(outFp32 ? CUDA_R_32F : CUDA_R_16BF)
    {
        cublasLtMatmulDesc_t op = nullptr;
        check_cuda_error(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        mOp.reset(op);
        cublasOperation_t const transA = CUBLAS_OP_T;
        cublasOperation_t const transB = CUBLAS_OP_N;
        check_cuda_error(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        check_cuda_error(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        if (!tactic.empty() && tactic[0] > 0)
        {
            int32_t const target = static_cast<int32_t>(tactic[0]);
            check_cuda_error(
                cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &target, sizeof(target)));
        }
        mHasAlgo = !tactic.empty() && algoFromIds(handle, tactic.data() + 1, tactic.size() - 1);
        mRejected = !tactic.empty() && !mHasAlgo;
        if (!mHasAlgo)
        {
            auto const best = heuristics(handle, 1);
            mHasAlgo = !best.empty();
            if (mHasAlgo)
            {
                mAlgo = best.front().algo;
            }
        }
    }

    bool rejected() const
    {
        return mRejected;
    }

    void run(cublasLtHandle_t handle, Tensor const& x, Tensor const& w, Tensor& out) const
    {
        auto const stream = at::cuda::getCurrentCUDAStream(x.get_device());
        auto const& workspace = getWorkspaceTensor(x.device(), stream.stream());
        float const alpha = 1.F;
        float const beta = 0.F;
        check_cuda_error(cublasLtMatmul(handle, mOp.get(), &alpha, w.data_ptr(), mA.get(), x.data_ptr(), mB.get(),
            &beta, out.data_ptr(), mD.get(), out.data_ptr(), mD.get(), mHasAlgo ? &mAlgo : nullptr,
            workspace.data_ptr(), CUBLAS_WORKSPACE_SIZE, stream.stream()));
    }

private:
    std::vector<cublasLtMatmulHeuristicResult_t> heuristics(cublasLtHandle_t handle, int maxAlgos) const
    {
        cublasLtMatmulPreference_t pref = nullptr;
        check_cuda_error(cublasLtMatmulPreferenceCreate(&pref));
        uint64_t const workspaceBytes = CUBLAS_WORKSPACE_SIZE;
        cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceBytes, sizeof(workspaceBytes));
        std::vector<cublasLtMatmulHeuristicResult_t> results(maxAlgos);
        int found = 0;
        if (status == CUBLAS_STATUS_SUCCESS)
        {
            status = cublasLtMatmulAlgoGetHeuristic(
                handle, mOp.get(), mA.get(), mB.get(), mD.get(), mD.get(), pref, maxAlgos, results.data(), &found);
        }
        cublasLtMatmulPreferenceDestroy(pref);
        results.resize(status == CUBLAS_STATUS_SUCCESS ? found : 0);
        results.erase(std::remove_if(results.begin(), results.end(),
                          [](auto const& result) { return result.state != CUBLAS_STATUS_SUCCESS; }),
            results.end());
        return results;
    }

    // The algo of config ids (the inner shape is undefined when omitted), if this cuBLAS accepts it here.
    bool algoFromIds(cublasLtHandle_t handle, int64_t const* ids, size_t count)
    {
        if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, mOutType, mOutType,
                static_cast<int>(ids[0]), &mAlgo)
            != CUBLAS_STATUS_SUCCESS)
        {
            return false;
        }
        int64_t const innerShape = count > 8 ? ids[8] : static_cast<int64_t>(CUBLASLT_MATMUL_INNER_SHAPE_UNDEFINED);
        if (!algoCapsAllow(mAlgo, ids + 1, innerShape))
        {
            return false;
        }
        bool const set = setAlgoConfigId<uint32_t>(mAlgo, CUBLASLT_ALGO_CONFIG_TILE_ID, ids[1])
            && setAlgoConfigId<uint32_t>(mAlgo, CUBLASLT_ALGO_CONFIG_STAGES_ID, ids[2])
            && setAlgoConfigId<int32_t>(mAlgo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, ids[3])
            && setAlgoConfigId<uint32_t>(mAlgo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, ids[4])
            && setAlgoConfigId<uint32_t>(mAlgo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, ids[5])
            && setAlgoConfigId<uint32_t>(mAlgo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, ids[6])
            && setAlgoConfigId<uint16_t>(mAlgo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, ids[7])
            && setAlgoConfigId<uint16_t>(mAlgo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, innerShape);
        cublasLtMatmulHeuristicResult_t result{};
        return set
            && cublasLtMatmulAlgoCheck(handle, mOp.get(), mA.get(), mB.get(), mD.get(), mD.get(), &mAlgo, &result)
            == CUBLAS_STATUS_SUCCESS
            && result.state == CUBLAS_STATUS_SUCCESS && result.workspaceSize <= CUBLAS_WORKSPACE_SIZE;
    }

    MatmulDesc mOp;
    MatrixLayout mA;
    MatrixLayout mB;
    MatrixLayout mD;
    cudaDataType_t mOutType;
    cublasLtMatmulAlgo_t mAlgo{};
    bool mHasAlgo = false;
    bool mRejected = false;
};

std::array<int64_t, 6> checkedBf16GemmDims(Tensor const& x, Tensor const& w, Tensor const& out)
{
    CHECK_TH_CUDA(x);
    CHECK_TH_CUDA(w);
    CHECK_TH_CUDA(out);
    TORCH_CHECK(
        w.device() == x.device() && out.device() == x.device(), "cublaslt_bf16_gemm takes x, w and out on one device");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && out.dim() == 2, "cublaslt_bf16_gemm takes 2-D tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "BF16 inputs expected");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat, "BF16 or FP32 output expected");
    TORCH_CHECK(x.size(1) == w.size(1) && out.size(0) == x.size(0) && out.size(1) == w.size(0), "shape mismatch");
    TORCH_CHECK(x.stride(1) == 1 && w.stride(1) == 1 && out.stride(1) == 1, "rows need a unit inner stride");
    return {x.size(0), w.size(0), x.size(1), x.stride(0), w.stride(0), out.stride(0)};
}

} // namespace

void CublasLtBf16GemmRunner::runGemm(
    Tensor const& x, Tensor const& w, Tensor out, std::vector<int64_t> const& tactic) const
{
    TORCH_CHECK(tactic.empty() || tactic.size() == 9 || tactic.size() == 10,
        "a cublaslt_bf16_gemm tactic is an SM count target and 8 or 9 algo config ids");
    auto const dims = checkedBf16GemmDims(x, w, out);
    at::cuda::CUDAGuard deviceGuard(x.device());
    bool const outFp32 = out.scalar_type() == at::kFloat;
    cublasLtHandle_t const handle = threadCublasLtHandle();
    // Plans are built once per thread, problem and tactic.
    thread_local std::map<std::vector<int64_t>, std::unique_ptr<Bf16GemmPlan>> plans;
    std::vector<int64_t> key{x.get_device(), dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], outFp32};
    key.insert(key.end(), tactic.begin(), tactic.end());
    auto& plan = plans[key];
    if (!plan)
    {
        plan = std::make_unique<Bf16GemmPlan>(handle, dims, outFp32, tactic);
        if (plan->rejected())
        {
            TLLM_LOG_WARNING(
                "cublaslt_bf16_gemm: this cuBLAS rejects the tactic's algo for m=%ld n=%ld k=%ld; "
                "running the heuristic's best",
                dims[0], dims[1], dims[2]);
        }
    }
    plan->run(handle, x, w, out);
}

} // namespace torch_ext

TRTLLM_NAMESPACE_END
