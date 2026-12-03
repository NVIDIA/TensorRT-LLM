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

// FC_SHARD (the MiniMax-M3.1 SM107 TP2 / TP4 DSpark drafters): y[M, N] = x[M, K] @ w[N, K]^T in bf16 (fp32 accumulate)
// through cuBLASLt with a caller-given algo config (ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING,
// CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID). Pinning a column shard of the drafter's fc to the algo
// cuBLASLt picks for the full fc makes every output column the same sum of the same K-split partials as the full GEMM,
// so the shard is bit for bit the matching columns of torch.nn.functional.linear(x, w_full).
// minimax_m31_fc_heuristic_cfgs lists the configs cuBLASLt's heuristic ranks for the full fc at a row count, and
// minimax_m31_fc_cfg_check says whether cuBLASLt accepts one for the shard, so the caller can find the one the full fc
// takes on this GPU and cuBLASLt instead of a fixed one.

#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <torch/extension.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace
{

constexpr int64_t kWorkspaceBytes = 32LL << 20;

void checkLt(cublasStatus_t st, char const* op, char const* what)
{
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, op, ": ", what, " failed with cuBLAS status ", static_cast<int>(st));
}

//! The statuses with which cuBLASLt declines a config for a shape (as opposed to a failure of the call itself).
bool isCfgRejection(cublasStatus_t st)
{
    return st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_INVALID_VALUE || st == CUBLAS_STATUS_ARCH_MISMATCH;
}

struct DeviceState
{
    cublasLtHandle_t handle{nullptr};
    cublasLtMatmulDesc_t desc{nullptr};
    at::Tensor workspace;
    // (m, n, k, config) -> the initialized algo after a passing AlgoCheck
    std::map<std::tuple<int64_t, int64_t, int64_t, std::vector<int64_t>>, cublasLtMatmulAlgo_t> algos;
};

std::mutex gMutex;
std::map<int, DeviceState> gStates;

DeviceState& stateFor(at::Device const& device)
{
    auto& st = gStates[device.index()];
    if (st.handle == nullptr)
    {
        char const* op = "minimax_m31_fc_shard";
        checkLt(cublasLtCreate(&st.handle), op, "cublasLtCreate");
        checkLt(cublasLtMatmulDescCreate(&st.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), op, "cublasLtMatmulDescCreate");
        cublasOperation_t const ta = CUBLAS_OP_T;
        cublasOperation_t const tb = CUBLAS_OP_N;
        checkLt(cublasLtMatmulDescSetAttribute(st.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), op, "transa");
        checkLt(cublasLtMatmulDescSetAttribute(st.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), op, "transb");
        st.workspace = at::empty({kWorkspaceBytes}, at::TensorOptions().dtype(at::kByte).device(device));
    }
    return st;
}

struct Layouts
{
    cublasLtMatrixLayout_t a{nullptr}, b{nullptr}, c{nullptr};

    Layouts(int64_t m, int64_t n, int64_t k)
    {
        // op(A) = W (row-major [m, k] = column-major k x m, transposed); B = x (row-major [n, k] = column-major
        // k x n); D = column-major m x n = row-major [n, m].
        char const* op = "minimax_m31_fc_shard";
        checkLt(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, m, k), op, "layout A");
        checkLt(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, n, k), op, "layout B");
        checkLt(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, m), op, "layout D");
    }

    ~Layouts()
    {
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
    }
};

char const* const kHeuristicOp = "minimax_m31_fc_heuristic_cfgs";

template <typename T>
int64_t getCfg(cublasLtMatmulAlgo_t const& algo, cublasLtMatmulAlgoConfigAttributes_t attr, char const* what)
{
    T v{};
    size_t written = 0;
    checkLt(cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, sizeof(v), &written), kHeuristicOp, what);
    return static_cast<int64_t>(v);
}

//! Sets one config attribute; false when cuBLASLt declines the value (any other failure throws).
template <typename T>
bool setCfg(cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr, int64_t value, char const* op,
    char const* what)
{
    T const v = static_cast<T>(value);
    cublasStatus_t const st = cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &v, sizeof(v));
    if (isCfgRejection(st))
    {
        return false;
    }
    checkLt(st, op, what);
    return true;
}

using AlgoKey = std::tuple<int64_t, int64_t, int64_t, std::vector<int64_t>>;

//! The algo for config ``cfg`` at y[n, m] = x[n, k] @ w[m, k]^T, initialized and checked once per (shape, config) and
//! cached; nullptr when cuBLASLt declines the config for this shape or it needs more than this op's workspace. Any
//! other cuBLASLt failure throws. Call with gMutex held.
cublasLtMatmulAlgo_t const* algoFor(DeviceState& st, Layouts const& lay, int64_t m, int64_t n, int64_t k,
    std::vector<int64_t> const& cfg, char const* op)
{
    TORCH_CHECK(cfg.size() == 9, op, ": cfg must hold 9 values");
    AlgoKey key = std::make_tuple(m, n, k, cfg);
    auto it = st.algos.find(key);
    if (it != st.algos.end())
    {
        return &it->second;
    }
    cublasLtMatmulAlgo_t algo;
    cublasStatus_t s = cublasLtMatmulAlgoInit(st.handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
        CUDA_R_16BF, CUDA_R_16BF, static_cast<int>(cfg[0]), &algo);
    if (isCfgRejection(s))
    {
        return nullptr;
    }
    checkLt(s, op, "cublasLtMatmulAlgoInit");
    bool const ok = setCfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID, cfg[1], op, "TILE_ID")
        && setCfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, cfg[2], op, "SPLITK_NUM")
        && setCfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, cfg[3], op, "REDUCTION_SCHEME")
        && setCfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, cfg[4], op, "CTA_SWIZZLING")
        && setCfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, cfg[5], op, "CUSTOM_OPTION")
        && setCfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, cfg[6], op, "STAGES_ID")
        && setCfg<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, cfg[7], op, "INNER_SHAPE_ID")
        && setCfg<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cfg[8], op, "CLUSTER_SHAPE_ID");
    if (!ok)
    {
        return nullptr;
    }
    cublasLtMatmulHeuristicResult_t result{};
    s = cublasLtMatmulAlgoCheck(st.handle, st.desc, lay.a, lay.b, lay.c, lay.c, &algo, &result);
    if (isCfgRejection(s)
        || (s == CUBLAS_STATUS_SUCCESS && result.workspaceSize > static_cast<size_t>(kWorkspaceBytes)))
    {
        return nullptr;
    }
    checkLt(s, op, "cublasLtMatmulAlgoCheck");
    return &st.algos.emplace(std::move(key), algo).first->second;
}

void checkShardArgs(at::Tensor const& w, char const* op)
{
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.is_contiguous() && w.scalar_type() == at::kBFloat16, op,
        ": w must be a contiguous 2-D bf16 CUDA tensor");
}

} // namespace

namespace torch_ext
{

//! x: bf16 [M, K] contiguous; w: bf16 [N, K] contiguous (a row slice of the full weight); cfg: the 9 config values
//! above, one minimax_m31_fc_cfg_check accepted. Returns bf16 [M, N]. Throws if cuBLASLt declines the config.
at::Tensor minimaxM31FcShardGemm(at::Tensor const& x, at::Tensor const& w, std::vector<int64_t> const& cfg)
{
    char const* op = "minimax_m31_fc_shard_gemm";
    checkShardArgs(w, op);
    TORCH_CHECK(x.is_cuda() && x.get_device() == w.get_device(), op, ": x and w must be on one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous() && x.size(1) == w.size(1), op,
        ": x must be a contiguous bf16 [M, K] with w's K");
    c10::cuda::CUDAGuard guard(x.device());
    int64_t const n = x.size(0);
    int64_t const k = x.size(1);
    int64_t const m = w.size(0);
    auto y = at::empty({n, m}, x.options());
    if (n == 0)
    {
        return y;
    }
    std::lock_guard<std::mutex> lock(gMutex);
    auto& st = stateFor(x.device());
    Layouts lay(m, n, k);
    cublasLtMatmulAlgo_t const* algo = algoFor(st, lay, m, n, k, cfg, op);
    TORCH_CHECK(algo != nullptr, op, ": cuBLASLt declines this config for [", n, ", ", k, "] x [", m, ", ", k,
        "]^T; check it with minimax_m31_fc_cfg_check first");
    float const alpha = 1.0f;
    float const beta = 0.0f;
    checkLt(cublasLtMatmul(st.handle, st.desc, &alpha, w.data_ptr(), lay.a, x.data_ptr(), lay.b, &beta, y.data_ptr(),
                lay.c, y.data_ptr(), lay.c, algo, st.workspace.data_ptr(), kWorkspaceBytes,
                at::cuda::getCurrentCUDAStream(x.get_device()).stream()),
        op, "cublasLtMatmul");
    return y;
}

//! w: the bf16 shard weight [N, K]; rows: M; cfg: 9 config values. Returns true when cuBLASLt accepts the config for
//! minimax_m31_fc_shard_gemm at this shape and workspace, false when it declines it. Other failures throw.
bool minimaxM31FcCfgCheck(at::Tensor const& w, int64_t rows, std::vector<int64_t> const& cfg)
{
    char const* op = "minimax_m31_fc_cfg_check";
    checkShardArgs(w, op);
    TORCH_CHECK(rows > 0, op, ": rows must be positive");
    c10::cuda::CUDAGuard guard(w.device());
    std::lock_guard<std::mutex> lock(gMutex);
    auto& st = stateFor(w.device());
    Layouts lay(w.size(0), rows, w.size(1));
    return algoFor(st, lay, w.size(0), rows, w.size(1), cfg, op) != nullptr;
}

//! w: the full bf16 weight [N, K] (its device and shape only); rows: M. Returns up to max_count configs (9 values
//! each, flattened, in the order above), cuBLASLt's heuristic ranking for y[M, N] = x[M, K] @ w^T with this op's
//! descriptor and workspace, best first. Empty when cuBLASLt returns none.
std::vector<int64_t> minimaxM31FcHeuristicCfgs(at::Tensor const& w, int64_t rows, int64_t maxCount)
{
    char const* op = kHeuristicOp;
    TORCH_CHECK(
        w.is_cuda() && w.dim() == 2 && w.scalar_type() == at::kBFloat16, op, ": w must be a 2-D bf16 CUDA tensor");
    TORCH_CHECK(rows > 0 && maxCount > 0 && maxCount <= 256, op, ": rows must be positive and max_count in [1, 256]");
    c10::cuda::CUDAGuard guard(w.device());
    std::lock_guard<std::mutex> lock(gMutex);
    auto& st = stateFor(w.device());
    Layouts lay(w.size(0), rows, w.size(1));
    cublasLtMatmulPreference_t pref{nullptr};
    checkLt(cublasLtMatmulPreferenceCreate(&pref), op, "cublasLtMatmulPreferenceCreate");
    std::vector<cublasLtMatmulHeuristicResult_t> results(static_cast<size_t>(maxCount));
    int returned = 0;
    uint64_t const workspace = static_cast<uint64_t>(kWorkspaceBytes);
    cublasStatus_t st1 = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace));
    cublasStatus_t st2 = st1 == CUBLAS_STATUS_SUCCESS ? cublasLtMatmulAlgoGetHeuristic(st.handle, st.desc, lay.a, lay.b,
                             lay.c, lay.c, pref, static_cast<int>(maxCount), results.data(), &returned)
                                                      : st1;
    cublasLtMatmulPreferenceDestroy(pref);
    checkLt(st1, op, "max workspace preference");
    if (st2 == CUBLAS_STATUS_NOT_SUPPORTED)
    {
        return {};
    }
    checkLt(st2, op, "cublasLtMatmulAlgoGetHeuristic");
    std::vector<int64_t> out;
    for (int i = 0; i < returned; ++i)
    {
        auto const& r = results[static_cast<size_t>(i)];
        if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > static_cast<size_t>(kWorkspaceBytes))
        {
            continue;
        }
        out.push_back(getCfg<int32_t>(r.algo, CUBLASLT_ALGO_CONFIG_ID, "ID"));
        out.push_back(getCfg<uint32_t>(r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, "TILE_ID"));
        out.push_back(getCfg<uint32_t>(r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, "SPLITK_NUM"));
        out.push_back(getCfg<uint32_t>(r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, "REDUCTION_SCHEME"));
        out.push_back(getCfg<uint32_t>(r.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, "CTA_SWIZZLING"));
        out.push_back(getCfg<uint32_t>(r.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, "CUSTOM_OPTION"));
        out.push_back(getCfg<uint32_t>(r.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, "STAGES_ID"));
        out.push_back(getCfg<uint16_t>(r.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, "INNER_SHAPE_ID"));
        out.push_back(getCfg<uint16_t>(r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, "CLUSTER_SHAPE_ID"));
    }
    return out;
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("minimax_m31_fc_shard_gemm(Tensor x, Tensor w, int[] cfg) -> Tensor");
    m.def("minimax_m31_fc_heuristic_cfgs(Tensor w, int rows, int max_count) -> int[]");
    m.def("minimax_m31_fc_cfg_check(Tensor w, int rows, int[] cfg) -> bool");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("minimax_m31_fc_shard_gemm", &TRTLLM_MV2_NS::torch_ext::minimaxM31FcShardGemm);
    m.impl("minimax_m31_fc_heuristic_cfgs", &TRTLLM_MV2_NS::torch_ext::minimaxM31FcHeuristicCfgs);
    m.impl("minimax_m31_fc_cfg_check", &TRTLLM_MV2_NS::torch_ext::minimaxM31FcCfgCheck);
}
