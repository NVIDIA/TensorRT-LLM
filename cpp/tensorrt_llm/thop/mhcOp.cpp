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

#include "tensorrt_llm/kernels/mhcKernels/mhcKernels.h"
#include "tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.h"
#include "tensorrt_llm/thop/thUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <torch/extension.h>

namespace tk = tensorrt_llm::kernels::mhc;
namespace sm103 = tensorrt_llm::kernels::mhc::sm103;

namespace
{

void mhcBigFuseOp(torch::Tensor y_acc, torch::Tensor r_acc, torch::Tensor residual, torch::Tensor hc_scale,
    torch::Tensor hc_base, torch::Tensor post_mix, torch::Tensor comb_mix, torch::Tensor layer_input, int64_t M,
    int64_t K, int64_t hidden_size, double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double hc_post_mult_value, int64_t sinkhorn_repeat, int64_t num_splits, int64_t block_size,
    c10::optional<torch::Tensor> norm_weight, double norm_eps, c10::optional<torch::Tensor> pre_mix_ext,
    c10::optional<torch::Tensor> pre_mix_out)
{
    auto stream = at::cuda::getCurrentCUDAStream();

    // Optional fused next-layer RMSNorm on layer_input and the lagged (V4.1) pre-mix: collapse with
    // pre_mix_ext and write this boundary's own pre-mix to pre_mix_out.
    __nv_bfloat16 const* norm_weight_ptr = nullptr;
    if (norm_weight.has_value() && norm_weight->defined())
    {
        TORCH_CHECK(norm_weight->dtype() == torch::kBFloat16 && norm_weight->is_contiguous()
                && norm_weight->numel() == hidden_size,
            "mhc_big_fuse: norm_weight must be a contiguous bf16 [hidden_size] tensor");
        norm_weight_ptr = reinterpret_cast<__nv_bfloat16 const*>(norm_weight->data_ptr<at::BFloat16>());
    }
    float const* pre_ext_ptr = nullptr;
    float* pre_out_ptr = nullptr;
    if (pre_mix_ext.has_value() && pre_mix_ext->defined())
    {
        TORCH_CHECK(
            pre_mix_ext->dtype() == torch::kFloat32 && pre_mix_ext->is_contiguous() && pre_mix_ext->numel() == M * 4,
            "mhc_big_fuse: pre_mix_ext must be a contiguous fp32 [M, 4] tensor");
        pre_ext_ptr = pre_mix_ext->data_ptr<float>();
    }
    if (pre_mix_out.has_value() && pre_mix_out->defined())
    {
        TORCH_CHECK(
            pre_mix_out->dtype() == torch::kFloat32 && pre_mix_out->is_contiguous() && pre_mix_out->numel() == M * 4,
            "mhc_big_fuse: pre_mix_out must be a contiguous fp32 [M, 4] tensor");
        pre_out_ptr = pre_mix_out->data_ptr<float>();
    }

    // The kernel sums one partial per split: y_acc [num_splits, M, 24] and r_acc [num_splits, M] (hc_mult = 4).
    int64_t constexpr kNumMixes = 4 * (2 + 4);
    TORCH_CHECK(num_splits >= 1, "mhc_big_fuse: num_splits must be >= 1, got ", num_splits);
    TORCH_CHECK(y_acc.numel() >= num_splits * M * kNumMixes && r_acc.numel() >= num_splits * M,
        "mhc_big_fuse: num_splits=", num_splits, " needs y_acc of ", num_splits * M * kNumMixes, " and r_acc of ",
        num_splits * M, " fp32 elements, got ", y_acc.numel(), " and ", r_acc.numel());

    tk::mhcBigFuseLaunch(y_acc.data_ptr<float>(), r_acc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 const*>(residual.data_ptr<at::BFloat16>()), hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(), post_mix.data_ptr<float>(), comb_mix.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(layer_input.data_ptr<at::BFloat16>()), static_cast<int>(M),
        static_cast<int>(K), static_cast<int>(hidden_size), static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),
        static_cast<float>(hc_sinkhorn_eps), static_cast<float>(hc_post_mult_value), static_cast<int>(sinkhorn_repeat),
        static_cast<int>(num_splits), static_cast<int>(block_size), norm_weight_ptr, static_cast<float>(norm_eps),
        stream, pre_ext_ptr, pre_out_ptr);
}

void mhcGemmSqrsumFmaOp(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor r, int64_t M, int64_t N,
    int64_t K, int64_t tile_n, int64_t tile_m)
{
    auto stream = at::cuda::getCurrentCUDAStream();

    tk::mhcGemmSqrsumFmaLaunch(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>()), w.data_ptr<float>(),
        y.data_ptr<float>(), r.data_ptr<float>(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(tile_n), static_cast<int>(tile_m), stream);
}

void mhcHcHeadApplyOp(torch::Tensor mixes, torch::Tensor sqrsum, torch::Tensor x, torch::Tensor out,
    torch::Tensor scale, torch::Tensor base_t, int64_t M, int64_t mult, int64_t hidden_size, int64_t K, double norm_eps,
    double eps)
{
    auto stream = at::cuda::getCurrentCUDAStream();

    tk::mhcHcHeadApplyLaunch(mixes.data_ptr<float>(), sqrsum.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), scale.data_ptr<float>(),
        base_t.data_ptr<float>(), static_cast<int>(M), static_cast<int>(mult), static_cast<int>(hidden_size),
        static_cast<int>(K), static_cast<float>(norm_eps), static_cast<float>(eps), stream);
}

void mhcPostMappingOp(torch::Tensor residual, torch::Tensor x, torch::Tensor post_mix, torch::Tensor comb_mix,
    torch::Tensor out, int64_t B, int64_t hidden_size)
{
    auto stream = at::cuda::getCurrentCUDAStream();

    tk::mhcPostMappingLaunch(reinterpret_cast<__nv_bfloat16 const*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>()), post_mix.data_ptr<float>(),
        comb_mix.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), static_cast<int>(B),
        static_cast<int>(hidden_size), stream);
}

bool mhcFusedHcMmaEnabledOp()
{
#ifdef TRTLLM_MHC_ENABLE_FUSED_HC
    return true;
#else
    return false;
#endif
}

void mhcFusedHcOp(torch::Tensor x_prev, torch::Tensor residual_prev, torch::Tensor post_mix_prev,
    torch::Tensor comb_mix_prev, torch::Tensor w, torch::Tensor hc_scale, torch::Tensor hc_base,
    torch::Tensor residual_cur, torch::Tensor post_mix_cur, torch::Tensor comb_mix_cur, torch::Tensor layer_input_cur,
    torch::Tensor y_acc_workspace, torch::Tensor r_acc_workspace, torch::Tensor done_counter_workspace, int64_t M,
    int64_t hidden_size, int64_t hc_mult, double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double hc_post_mult_value, int64_t sinkhorn_repeat, int64_t backend, int64_t tile_n, int64_t num_k_splits,
    int64_t bigfuse_block_size, int64_t tile_m, c10::optional<torch::Tensor> norm_weight, double norm_eps,
    c10::optional<torch::Tensor> pre_mix_ext, c10::optional<torch::Tensor> pre_mix_out)
{
    auto stream = at::cuda::getCurrentCUDAStream();

    // Lagged (DeepSeek-V4.1) pre-mix: collapse with pre_mix_ext (computed one boundary earlier) and hand
    // this boundary's own pre-mix back through pre_mix_out. All four backends carry it as a template
    // variant of their epilogue (bigfuse for the half paths, the Phase 4 tail for the all-in-one paths).
    float const* pre_ext_ptr = nullptr;
    float* pre_out_ptr = nullptr;
    if (pre_mix_ext.has_value() && pre_mix_ext->defined())
    {
        TORCH_CHECK(pre_mix_ext->dtype() == torch::kFloat32 && pre_mix_ext->is_contiguous()
                && pre_mix_ext->numel() == M * hc_mult,
            "mhc_fused_hc: pre_mix_ext must be a contiguous fp32 [M, hc_mult] tensor");
        pre_ext_ptr = pre_mix_ext->data_ptr<float>();
    }
    if (pre_mix_out.has_value() && pre_mix_out->defined())
    {
        TORCH_CHECK(pre_mix_out->dtype() == torch::kFloat32 && pre_mix_out->is_contiguous()
                && pre_mix_out->numel() == M * hc_mult,
            "mhc_fused_hc: pre_mix_out must be a contiguous fp32 [M, hc_mult] tensor");
        pre_out_ptr = pre_mix_out->data_ptr<float>();
    }
    TORCH_CHECK((pre_ext_ptr == nullptr) == (pre_out_ptr == nullptr),
        "mhc_fused_hc: pre_mix_ext and pre_mix_out must be given together (V4.1) or both omitted (V4)");

    // Fused next-layer RMSNorm on layer_input_cur. All four backends (Path B/D
    // for MMA and Path E/F for FMA) support it now: Path B/E fuse the norm into
    // the bigfuse kernel's Phase 2 layer_input write; Path D/F fuse it into the
    // single-kernel Phase 4 epilogue. When norm_weight is null, layer_input is
    // left un-normalized (caller must run RMSNorm separately).
    __nv_bfloat16 const* norm_weight_ptr = nullptr;
    if (norm_weight.has_value() && norm_weight->defined())
    {
        TORCH_CHECK(norm_weight->dtype() == torch::kBFloat16, "mhc_fused_hc: norm_weight must be bfloat16");
        TORCH_CHECK(norm_weight->is_contiguous(), "mhc_fused_hc: norm_weight must be contiguous");
        TORCH_CHECK(norm_weight->numel() == hidden_size,
            "mhc_fused_hc: norm_weight numel=%ld must equal hidden_size=%ld", norm_weight->numel(), hidden_size);
        norm_weight_ptr = reinterpret_cast<__nv_bfloat16 const*>(norm_weight->data_ptr<at::BFloat16>());
    }

    TORCH_CHECK(backend >= 0 && backend <= 3, "mhc_fused_hc: unknown backend code ", backend, " (expected 0..3)");

    // Backends 0 (fused_half_mma), 1 (fused_half_fma) and 2 (fused_all_mma) store one partial per split, so the
    // workspaces must hold [ks, M, hc_mult * (2 + hc_mult)] and [ks, M] for the split count the launcher actually
    // runs with. Path F (3) accumulates its at most two splits into one zeroed [M, ...] slot.
    if (backend != 3)
    {
        // Only fused_half_mma resolves num_k_splits <= 0 with a heuristic; the other two run max(num_k_splits, 1).
        int64_t const numSplits = backend == 0
            ? tk::mhcFusedHcMmaKSplits(static_cast<int>(M), static_cast<int>(num_k_splits), /*allInOne=*/false)
            : std::max<int64_t>(num_k_splits, 1);
        int64_t const shapeN = hc_mult * (2 + hc_mult);
        TORCH_CHECK(y_acc_workspace.numel() >= numSplits * M * shapeN && r_acc_workspace.numel() >= numSplits * M,
            "mhc_fused_hc: backend ", backend, " with num_k_splits=", num_k_splits, " runs ", numSplits,
            " splits and needs y_acc_workspace of ", numSplits * M * shapeN, " and r_acc_workspace of ", numSplits * M,
            " fp32 elements, got ", y_acc_workspace.numel(), " and ", r_acc_workspace.numel());
    }

    // backend codes:
    //   0 = fused_half_mma (2-kernel: fused_tf32_pmap_gemm_rout + mhcBigFuseKernel)
    //   1 = fused_half_fma (2-kernel: fused_pmap_gemm_fma_ksplit + mhcBigFuseKernel)
    //   2 = fused_all_mma  (1-kernel: fused_allinone_tf32_pmap_gemm_atomic_impl, Path D)
    //   3 = fused_all_fma  (1-kernel: fused_pmap_gemm_fma_allinone,            Path F)
    if (backend == 3)
    {
        tk::mhcFusedHcFmaAllInOneLaunch(reinterpret_cast<__nv_bfloat16 const*>(x_prev.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16 const*>(residual_prev.data_ptr<at::BFloat16>()),
            post_mix_prev.data_ptr<float>(), comb_mix_prev.data_ptr<float>(), w.data_ptr<float>(),
            hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(residual_cur.data_ptr<at::BFloat16>()), post_mix_cur.data_ptr<float>(),
            comb_mix_cur.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(layer_input_cur.data_ptr<at::BFloat16>()),
            y_acc_workspace.data_ptr<float>(), r_acc_workspace.data_ptr<float>(),
            done_counter_workspace.data_ptr<int>(), static_cast<int>(M), static_cast<int>(hidden_size),
            static_cast<int>(hc_mult), static_cast<int>(tile_n), static_cast<int>(num_k_splits),
            static_cast<int>(tile_m), static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),
            static_cast<float>(hc_sinkhorn_eps), static_cast<float>(hc_post_mult_value),
            static_cast<int>(sinkhorn_repeat), norm_weight_ptr, static_cast<float>(norm_eps), stream, pre_ext_ptr,
            pre_out_ptr);
        return;
    }
    if (backend == 2)
    {
        tk::mhcFusedHcAllInOneLaunch(reinterpret_cast<__nv_bfloat16 const*>(x_prev.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16 const*>(residual_prev.data_ptr<at::BFloat16>()),
            post_mix_prev.data_ptr<float>(), comb_mix_prev.data_ptr<float>(), w.data_ptr<float>(),
            hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(residual_cur.data_ptr<at::BFloat16>()), post_mix_cur.data_ptr<float>(),
            comb_mix_cur.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(layer_input_cur.data_ptr<at::BFloat16>()),
            y_acc_workspace.data_ptr<float>(), r_acc_workspace.data_ptr<float>(),
            done_counter_workspace.data_ptr<int>(), static_cast<int>(M), static_cast<int>(hidden_size),
            static_cast<int>(hc_mult), static_cast<int>(num_k_splits), static_cast<float>(rms_eps),
            static_cast<float>(hc_pre_eps), static_cast<float>(hc_sinkhorn_eps), static_cast<float>(hc_post_mult_value),
            static_cast<int>(sinkhorn_repeat), norm_weight_ptr, static_cast<float>(norm_eps), stream, pre_ext_ptr,
            pre_out_ptr);
        return;
    }
    if (backend == 1)
    {
        tk::mhcFusedHcFmaLaunch(reinterpret_cast<__nv_bfloat16 const*>(x_prev.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16 const*>(residual_prev.data_ptr<at::BFloat16>()),
            post_mix_prev.data_ptr<float>(), comb_mix_prev.data_ptr<float>(), w.data_ptr<float>(),
            hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(residual_cur.data_ptr<at::BFloat16>()), post_mix_cur.data_ptr<float>(),
            comb_mix_cur.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(layer_input_cur.data_ptr<at::BFloat16>()),
            y_acc_workspace.data_ptr<float>(), r_acc_workspace.data_ptr<float>(), static_cast<int>(M),
            static_cast<int>(hidden_size), static_cast<int>(hc_mult), static_cast<int>(tile_n),
            static_cast<int>(num_k_splits), static_cast<int>(bigfuse_block_size), static_cast<float>(rms_eps),
            static_cast<float>(hc_pre_eps), static_cast<float>(hc_sinkhorn_eps), static_cast<float>(hc_post_mult_value),
            static_cast<int>(sinkhorn_repeat), norm_weight_ptr, static_cast<float>(norm_eps), stream, pre_ext_ptr,
            pre_out_ptr);
        return;
    }

    tk::mhcFusedHcLaunch(reinterpret_cast<__nv_bfloat16 const*>(x_prev.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 const*>(residual_prev.data_ptr<at::BFloat16>()), post_mix_prev.data_ptr<float>(),
        comb_mix_prev.data_ptr<float>(), w.data_ptr<float>(), hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(residual_cur.data_ptr<at::BFloat16>()), post_mix_cur.data_ptr<float>(),
        comb_mix_cur.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(layer_input_cur.data_ptr<at::BFloat16>()),
        y_acc_workspace.data_ptr<float>(), r_acc_workspace.data_ptr<float>(), static_cast<int>(M),
        static_cast<int>(hidden_size), static_cast<int>(hc_mult), static_cast<int>(num_k_splits),
        static_cast<int>(bigfuse_block_size), static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),
        static_cast<float>(hc_sinkhorn_eps), static_cast<float>(hc_post_mult_value), static_cast<int>(sinkhorn_repeat),
        norm_weight_ptr, static_cast<float>(norm_eps), stream, pre_ext_ptr, pre_out_ptr);
}

bool mhcSm103SupportedOp()
{
    return sm103::isSupported();
}

void mhcCoefSm103Op(torch::Tensor residual, torch::Tensor weight, torch::Tensor scale, torch::Tensor base,
    torch::Tensor preOut, torch::Tensor postOut, torch::Tensor combOut, int64_t sinkhornIters, double rmsEps,
    double hcEps, double sinkhornEps, double postMult, bool usePdl, bool releaseAfterWait)
{
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.dtype() == torch::kBFloat16,
        "mhc_coef_sm103: residual must be contiguous CUDA bf16");
    auto const dev = residual.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);
    TORCH_CHECK(weight.device() == dev && weight.is_contiguous()
            && (weight.dtype() == torch::kFloat32 || weight.dtype() == torch::kBFloat16),
        "mhc_coef_sm103: weight must be contiguous CUDA fp32 or bf16 on residual's device");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(residual.data_ptr()) % 32 == 0
            && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 32 == 0,
        "mhc_coef_sm103: residual and weight must be 32-byte aligned");
    int64_t const M = residual.size(0);
    int64_t const K = residual.size(1);
    TORCH_CHECK(residual.dim() == 2 && (K % 4 == 0), "mhc_coef_sm103: expected residual [M, 4*H]");
    int weightMode = 0;
    if (weight.dim() == 3)
    {
        TORCH_CHECK(
            weight.dtype() == torch::kBFloat16 && weight.size(0) == 3 && weight.size(1) == 24 && weight.size(2) == K,
            "mhc_coef_sm103: 3D weight must be bf16 [3, 24, 4*H]");
        weightMode = 3;
    }
    else
    {
        TORCH_CHECK(weight.dim() == 2 && weight.size(0) == 24 && weight.size(1) == K,
            "mhc_coef_sm103: 2D weight must be [24, 4*H]");
        weightMode = (weight.dtype() == torch::kBFloat16) ? 1 : 0;
    }
    TORCH_CHECK(
        scale.device() == dev && scale.is_contiguous() && scale.dtype() == torch::kFloat32 && scale.numel() >= 3,
        "mhc_coef_sm103: scale must be contiguous CUDA fp32 on residual's device with at least 3 elements");
    TORCH_CHECK(base.device() == dev && base.is_contiguous() && base.dtype() == torch::kFloat32 && base.numel() >= 24,
        "mhc_coef_sm103: base must be contiguous CUDA fp32 on residual's device with at least 24 elements");
    TORCH_CHECK(preOut.device() == dev && preOut.is_contiguous() && preOut.dtype() == torch::kFloat32
            && preOut.numel() >= M * 4,
        "mhc_coef_sm103: preOut must be contiguous CUDA fp32 on residual's device with at least M * 4 elements");
    TORCH_CHECK(postOut.device() == dev && postOut.is_contiguous() && postOut.dtype() == torch::kFloat32
            && postOut.numel() >= M * 4,
        "mhc_coef_sm103: postOut must be contiguous CUDA fp32 on residual's device with at least M * 4 elements");
    TORCH_CHECK(combOut.device() == dev && combOut.is_contiguous() && combOut.dtype() == torch::kFloat32
            && combOut.numel() >= M * 16,
        "mhc_coef_sm103: combOut must be contiguous CUDA fp32 on residual's device with at least M * 16 elements");
    auto stream = at::cuda::getCurrentCUDAStream(residual.get_device());
    sm103::launchMhcCoefSm103(reinterpret_cast<__nv_bfloat16 const*>(residual.data_ptr<at::BFloat16>()),
        weight.data_ptr(), weightMode, scale.data_ptr<float>(), base.data_ptr<float>(), preOut.data_ptr<float>(),
        postOut.data_ptr<float>(), combOut.data_ptr<float>(), static_cast<int>(M), static_cast<int>(K / 4),
        static_cast<int>(sinkhornIters), static_cast<float>(rmsEps), static_cast<float>(hcEps),
        static_cast<float>(sinkhornEps), static_cast<float>(postMult), usePdl, releaseAfterWait, stream);
}

void mhcPostCollapseNormSm103Op(torch::Tensor x, torch::Tensor res, torch::Tensor post, torch::Tensor comb,
    torch::Tensor pre, torch::Tensor weight, torch::Tensor resOut, torch::Tensor out, int64_t qAddr, int64_t sfAddr,
    int64_t nvfp4ScaleAddr, int64_t sqAddr, int64_t foldRowsAddr, int64_t foldSfAddr, int64_t foldScoresAddr,
    int64_t foldIdxAddr, int64_t planeRowBytes, int64_t planeKBytes, int64_t sfRowElems, int64_t sfKElems,
    int64_t idxRowElems, int64_t pf0Addr, int64_t pf0Bytes, int64_t pf1Addr, int64_t pf1Bytes, double normEps,
    int64_t foldMode, int64_t foldTopk, int64_t foldNumExperts, bool postUpdate, bool foldHasScores, bool foldIdxI32,
    int64_t quantMode, bool resAfterWait, int64_t clusterSize, bool usePdl)
{
    TORCH_CHECK(res.is_cuda() && res.is_contiguous() && res.dtype() == torch::kBFloat16
            && reinterpret_cast<std::uintptr_t>(res.data_ptr()) % 32 == 0,
        "mhc_post_collapse_norm_sm103: res must be contiguous 32-byte aligned CUDA bf16");
    auto const dev = res.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);
    TORCH_CHECK(weight.device() == dev && weight.is_contiguous() && weight.dtype() == torch::kBFloat16
            && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 32 == 0,
        "mhc_post_collapse_norm_sm103: weight must be contiguous 32-byte aligned CUDA bf16 on res's device");
    int64_t const M = res.size(0);
    int64_t const hiddenSize = weight.numel();
    TORCH_CHECK(res.numel() == M * 4 * hiddenSize, "mhc_post_collapse_norm_sm103: res shape mismatch");
    TORCH_CHECK(out.device() == dev && out.is_contiguous() && out.dtype() == torch::kBFloat16
            && out.numel() == M * hiddenSize && reinterpret_cast<std::uintptr_t>(out.data_ptr()) % 32 == 0,
        "mhc_post_collapse_norm_sm103: out must be contiguous 32-byte aligned CUDA bf16 [M, H] on res's device");
    TORCH_CHECK(resOut.device() == dev && resOut.is_contiguous() && resOut.dtype() == torch::kBFloat16
            && resOut.numel() == M * 4 * hiddenSize && reinterpret_cast<std::uintptr_t>(resOut.data_ptr()) % 32 == 0,
        "mhc_post_collapse_norm_sm103: resOut must be contiguous 32-byte aligned CUDA bf16 [M, 4*H] on res's device");
    TORCH_CHECK(pre.device() == dev && pre.is_contiguous() && pre.dtype() == torch::kFloat32 && pre.numel() == M * 4
            && reinterpret_cast<std::uintptr_t>(pre.data_ptr()) % 16 == 0,
        "mhc_post_collapse_norm_sm103: pre must be contiguous 16-byte aligned CUDA fp32 [M, 4] on res's device");
    if (postUpdate)
    {
        TORCH_CHECK(x.device() == dev && x.is_contiguous() && x.dtype() == torch::kBFloat16
                && x.numel() == M * hiddenSize && reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 32 == 0,
            "mhc_post_collapse_norm_sm103: x must be contiguous 32-byte aligned CUDA bf16 [M, H] on res's device");
        TORCH_CHECK(post.device() == dev && post.is_contiguous() && post.dtype() == torch::kFloat32
                && post.numel() == M * 4 && reinterpret_cast<std::uintptr_t>(post.data_ptr()) % 16 == 0,
            "mhc_post_collapse_norm_sm103: post must be contiguous 16-byte aligned CUDA fp32 [M, 4] on res's device");
        TORCH_CHECK(comb.device() == dev && comb.is_contiguous() && comb.dtype() == torch::kFloat32
                && comb.numel() == M * 16 && reinterpret_cast<std::uintptr_t>(comb.data_ptr()) % 16 == 0,
            "mhc_post_collapse_norm_sm103: comb must be contiguous 16-byte aligned CUDA fp32 [M, 16] on res's device");
    }
    TORCH_CHECK(quantMode >= 0 && quantMode <= 3, "mhc_post_collapse_norm_sm103: invalid quantMode");
    if (quantMode > 0)
    {
        TORCH_CHECK(qAddr != 0 && sfAddr != 0, "mhc_post_collapse_norm_sm103: quantized outputs require non-null ptrs");
        TORCH_CHECK(quantMode != 3 || nvfp4ScaleAddr != 0,
            "mhc_post_collapse_norm_sm103: NVFP4 quantMode requires non-null nvfp4ScaleAddr");
    }
    TORCH_CHECK(foldMode >= 0 && foldMode <= 5, "mhc_post_collapse_norm_sm103: invalid foldMode");
    if (foldMode > 0)
    {
        TORCH_CHECK(postUpdate && foldRowsAddr != 0,
            "mhc_post_collapse_norm_sm103: deferred fold requires postUpdate and non-null foldRowsAddr");
        if (foldMode == static_cast<int64_t>(sm103::PostCollapseFoldMode::kFp4)
            || foldMode == static_cast<int64_t>(sm103::PostCollapseFoldMode::kFp4Two))
        {
            TORCH_CHECK((static_cast<std::uintptr_t>(foldRowsAddr) % 8 == 0) && foldSfAddr != 0
                    && (M <= 1 || planeRowBytes % 8 == 0) && (foldTopk <= 1 || planeKBytes % 8 == 0),
                "mhc_post_collapse_norm_sm103: FP4 fold requires 8-byte aligned foldRows and non-null foldSf");
        }
        else
        {
            TORCH_CHECK((static_cast<std::uintptr_t>(foldRowsAddr) % 16 == 0)
                    && (foldMode == static_cast<int64_t>(sm103::PostCollapseFoldMode::kSharedAdd)
                        || ((M <= 1 || planeRowBytes % 16 == 0) && (foldTopk <= 1 || planeKBytes % 16 == 0))),
                "mhc_post_collapse_norm_sm103: BF16/shared_add fold requires 16-byte aligned foldRows");
        }
        if (foldHasScores && foldMode != static_cast<int64_t>(sm103::PostCollapseFoldMode::kSharedAdd))
        {
            TORCH_CHECK(foldScoresAddr != 0 && (static_cast<std::uintptr_t>(foldScoresAddr) % 4 == 0),
                "mhc_post_collapse_norm_sm103: weighted fold requires non-null 4-byte aligned foldScoresAddr");
        }
    }

    sm103::MhcPostCollapseNormSm103Params params{};
    params.x = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
    params.res = reinterpret_cast<__nv_bfloat16 const*>(res.data_ptr<at::BFloat16>());
    params.post = post.data_ptr<float>();
    params.comb = comb.data_ptr<float>();
    params.pre = pre.data_ptr<float>();
    params.weight = reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr<at::BFloat16>());
    params.resOut = reinterpret_cast<__nv_bfloat16*>(resOut.data_ptr<at::BFloat16>());
    params.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    params.qOut = reinterpret_cast<uint8_t*>(qAddr);
    params.sfOut = reinterpret_cast<uint8_t*>(sfAddr);
    params.nvfp4Scale = reinterpret_cast<float const*>(nvfp4ScaleAddr);
    params.sqOut = reinterpret_cast<float*>(sqAddr);
    params.foldRows = reinterpret_cast<void const*>(foldRowsAddr);
    params.foldSf = reinterpret_cast<uint16_t const*>(foldSfAddr);
    params.foldScores = reinterpret_cast<float const*>(foldScoresAddr);
    params.foldIdx = reinterpret_cast<void const*>(foldIdxAddr);
    params.planeRowBytes = planeRowBytes;
    params.planeKBytes = planeKBytes;
    params.sfRowElems = sfRowElems;
    params.sfKElems = sfKElems;
    params.idxRowElems = idxRowElems;
    params.pf0Addr = pf0Addr;
    params.pf0Bytes = pf0Bytes;
    params.pf1Addr = pf1Addr;
    params.pf1Bytes = pf1Bytes;
    params.M = static_cast<int>(M);
    params.hiddenSize = static_cast<int>(hiddenSize);
    params.normEps = static_cast<float>(normEps);
    params.foldMode = static_cast<sm103::PostCollapseFoldMode>(foldMode);
    params.foldTopk = static_cast<int>(foldTopk);
    params.foldNumExperts = static_cast<int>(foldNumExperts);
    params.postUpdate = postUpdate;
    params.foldHasScores = foldHasScores;
    params.foldIdxI32 = foldIdxI32;
    params.quantMode = static_cast<int>(quantMode);
    params.resAfterWait = resAfterWait;
    params.clusterSize = static_cast<int>(clusterSize);
    params.usePdl = usePdl;

    auto stream = at::cuda::getCurrentCUDAStream(res.get_device());
    sm103::launchMhcPostCollapseNormSm103(params, stream);
}

void mhcTopkReduceFp4V256Op(torch::Tensor combineQuant, torch::Tensor combineSf,
    c10::optional<torch::Tensor> topkIndices, c10::optional<torch::Tensor> extraTerm, torch::Tensor out,
    int64_t numExperts, bool usePdl)
{
    TORCH_CHECK(out.is_cuda(), "mhc_topk_reduce_fp4_v256: tensors must be on CUDA");
    auto const dev = out.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);
    TORCH_CHECK(combineQuant.device() == dev && combineSf.device() == dev,
        "mhc_topk_reduce_fp4_v256: combine_quant and combine_sf must be on out's device");
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1,
        "mhc_topk_reduce_fp4_v256: out must be 2D CUDA bf16 with unit last stride");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(out.data_ptr()) % 32 == 0
            && (out.size(0) <= 1 || (out.stride(0) * 2) % 32 == 0),
        "mhc_topk_reduce_fp4_v256: out rows must be 32-byte aligned");
    TORCH_CHECK(combineQuant.dim() == 3 && combineSf.dim() == 3,
        "mhc_topk_reduce_fp4_v256: combine_quant and combine_sf must be 3D [M, topk, ...]");
    int64_t const M = out.size(0);
    int64_t const hiddenSize = out.size(1);
    int64_t const topk = combineQuant.size(1);
    TORCH_CHECK(combineQuant.size(0) >= M && combineSf.size(0) >= M && combineSf.size(1) == topk,
        "mhc_topk_reduce_fp4_v256: shape mismatch");

    auto qU8 = combineQuant.view(torch::kUInt8);
    auto sfU16 = combineSf.view(torch::kUInt16);
    TORCH_CHECK(hiddenSize > 0 && (hiddenSize % 16 == 0),
        "mhc_topk_reduce_fp4_v256: hidden_size must be a positive multiple of 16");
    TORCH_CHECK(qU8.stride(2) == 1 && sfU16.stride(2) == 1, "mhc_topk_reduce_fp4_v256: unit inner stride required");
    TORCH_CHECK(qU8.size(2) >= hiddenSize / 2 && sfU16.size(2) >= hiddenSize / 16,
        "mhc_topk_reduce_fp4_v256: combine_quant and combine_sf must cover hidden_size");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(qU8.data_ptr()) % 8 == 0 && (M <= 1 || qU8.stride(0) % 8 == 0)
            && (topk <= 1 || qU8.stride(1) % 8 == 0),
        "mhc_topk_reduce_fp4_v256: combine_quant rows and expert planes must be 8-byte aligned");

    void const* idxPtr = nullptr;
    int64_t idxRowElems = 0;
    bool idxIsI32 = true;
    if (topkIndices.has_value() && topkIndices->defined())
    {
        TORCH_CHECK(topkIndices->device() == dev && topkIndices->dim() == 2 && topkIndices->stride(1) == 1,
            "mhc_topk_reduce_fp4_v256: topk_indices must be 2D CUDA on out's device with unit inner stride");
        TORCH_CHECK(topkIndices->dtype() == torch::kInt32 || topkIndices->dtype() == torch::kInt64,
            "mhc_topk_reduce_fp4_v256: topk_indices must be int32 or int64");
        TORCH_CHECK(topkIndices->size(0) >= M && topkIndices->size(1) >= topk,
            "mhc_topk_reduce_fp4_v256: topk_indices must cover M rows and topk columns");
        idxPtr = topkIndices->data_ptr();
        idxRowElems = topkIndices->stride(0);
        idxIsI32 = (topkIndices->dtype() == torch::kInt32);
    }

    __nv_bfloat16 const* extraPtr = nullptr;
    int64_t exRowElems = 0;
    if (extraTerm.has_value() && extraTerm->defined())
    {
        TORCH_CHECK(extraTerm->device() == dev && extraTerm->dtype() == torch::kBFloat16 && extraTerm->dim() == 2
                && extraTerm->stride(1) == 1,
            "mhc_topk_reduce_fp4_v256: extra_term must be 2D CUDA bf16 on out's device with unit inner stride");
        TORCH_CHECK(extraTerm->size(0) >= M && extraTerm->size(1) >= hiddenSize,
            "mhc_topk_reduce_fp4_v256: extra_term must cover M rows and hidden_size columns");
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(extraTerm->data_ptr()) % 32 == 0
                && (M <= 1 || (extraTerm->stride(0) * 2) % 32 == 0),
            "mhc_topk_reduce_fp4_v256: extra_term rows must be 32-byte aligned");
        extraPtr = reinterpret_cast<__nv_bfloat16 const*>(extraTerm->data_ptr<at::BFloat16>());
        exRowElems = extraTerm->stride(0);
    }

    auto stream = at::cuda::getCurrentCUDAStream(out.get_device());
    sm103::launchTopkReduceFp4V256(qU8.data_ptr<uint8_t>(), sfU16.data_ptr<uint16_t>(), idxPtr, extraPtr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), qU8.stride(0), qU8.stride(1), sfU16.stride(0),
        sfU16.stride(1), idxRowElems, exRowElems, out.stride(0), static_cast<int>(M), static_cast<int>(hiddenSize),
        static_cast<int>(topk), static_cast<int>(numExperts), idxIsI32, usePdl, stream);
}

void mhcRmsNormMxfp81280Sm103Op(torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> normOut,
    torch::Tensor quantOut, torch::Tensor scaleOut, double eps, bool usePdl)
{
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.size(1) == 1280 && x.stride(1) == 1,
        "mhc_rms_norm_mxfp8_1280_sm103: x must be CUDA bf16 [M, 1280] with unit inner stride");
    auto const dev = x.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);
    int64_t const M = x.size(0);
    int64_t const paddedM = ((M + 127) / 128) * 128;
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0 && (M <= 1 || x.stride(0) % 8 == 0),
        "mhc_rms_norm_mxfp8_1280_sm103: x rows must be 16-byte aligned");
    TORCH_CHECK(weight.device() == dev && weight.dtype() == torch::kBFloat16 && weight.is_contiguous()
            && weight.numel() == 1280 && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0,
        "mhc_rms_norm_mxfp8_1280_sm103: weight must be contiguous 16-byte aligned CUDA bf16[1280] on x's device");
    TORCH_CHECK(quantOut.device() == dev && quantOut.is_contiguous() && quantOut.element_size() == 1
            && quantOut.numel() >= M * 1280 && reinterpret_cast<std::uintptr_t>(quantOut.data_ptr()) % 16 == 0,
        "mhc_rms_norm_mxfp8_1280_sm103: quantOut must be contiguous 16-byte aligned CUDA byte tensor on x's device "
        "with >= M * 1280 elements");
    TORCH_CHECK(scaleOut.device() == dev && scaleOut.is_contiguous() && scaleOut.element_size() == 1
            && scaleOut.numel() >= paddedM * 40 && reinterpret_cast<std::uintptr_t>(scaleOut.data_ptr()) % 4 == 0,
        "mhc_rms_norm_mxfp8_1280_sm103: scaleOut must be contiguous 4-byte aligned CUDA byte tensor on x's device "
        "covering paddedM * 40 elements");
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    __nv_bfloat16* normPtr = nullptr;
    if (normOut.has_value() && normOut->defined())
    {
        TORCH_CHECK(normOut->device() == dev && normOut->dtype() == torch::kBFloat16 && normOut->is_contiguous()
                && normOut->numel() >= M * 1280 && reinterpret_cast<std::uintptr_t>(normOut->data_ptr()) % 16 == 0,
            "mhc_rms_norm_mxfp8_1280_sm103: normOut must be contiguous 16-byte aligned CUDA bf16 on x's device with >= "
            "M * 1280 elements");
        normPtr = reinterpret_cast<__nv_bfloat16*>(normOut->data_ptr<at::BFloat16>());
    }
    sm103::launchRmsNormMxfp81280Sm103(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr<at::BFloat16>()), normPtr,
        reinterpret_cast<uint8_t*>(quantOut.data_ptr()), reinterpret_cast<uint8_t*>(scaleOut.data_ptr()),
        static_cast<int32_t>(M), x.stride(0), static_cast<float>(eps), usePdl, stream);
}

void mhcFusedQNormMxfp8SwaScatterSm103Op(torch::Tensor combined, torch::Tensor qNormW, torch::Tensor qFp8,
    torch::Tensor qSf, torch::Tensor kvNormW, torch::Tensor positions, torch::Tensor cosSin, torch::Tensor swaPool,
    torch::Tensor swaSlots, double qEps, double kvEps, bool usePdl)
{
    TORCH_CHECK(combined.is_cuda() && combined.dtype() == torch::kBFloat16 && combined.dim() == 2
            && combined.size(1) == 1792 && combined.stride(1) == 1,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: combined must be CUDA bf16 [M, 1792]");
    auto const dev = combined.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);
    int64_t const M = combined.size(0);
    int64_t const paddedM = ((M + 127) / 128) * 128;
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(combined.data_ptr()) % 16 == 0 && (M <= 1 || combined.stride(0) % 8 == 0),
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: combined rows must be 16-byte aligned");
    TORCH_CHECK(qNormW.device() == dev && qNormW.dtype() == torch::kBFloat16 && qNormW.is_contiguous()
            && qNormW.numel() == 1280 && reinterpret_cast<std::uintptr_t>(qNormW.data_ptr()) % 16 == 0,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: qNormW must be contiguous 16-byte aligned CUDA bf16[1280] on "
        "combined's device");
    TORCH_CHECK(kvNormW.device() == dev && kvNormW.dtype() == torch::kBFloat16 && kvNormW.is_contiguous()
            && kvNormW.numel() == 512 && reinterpret_cast<std::uintptr_t>(kvNormW.data_ptr()) % 16 == 0,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: kvNormW must be contiguous 16-byte aligned CUDA bf16[512] on "
        "combined's device");
    TORCH_CHECK(qFp8.device() == dev && qFp8.is_contiguous() && qFp8.element_size() == 1 && qFp8.numel() >= M * 1280
            && reinterpret_cast<std::uintptr_t>(qFp8.data_ptr()) % 16 == 0,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: qFp8 must be contiguous 16-byte aligned CUDA byte tensor on "
        "combined's device with >= M * 1280 elements");
    TORCH_CHECK(qSf.device() == dev && qSf.is_contiguous() && qSf.element_size() == 1 && qSf.numel() >= paddedM * 40
            && reinterpret_cast<std::uintptr_t>(qSf.data_ptr()) % 4 == 0,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: qSf must be contiguous 4-byte aligned CUDA byte tensor on combined's "
        "device covering paddedM * 40 elements");
    TORCH_CHECK(positions.device() == dev && positions.dtype() == torch::kInt32 && positions.is_contiguous()
            && positions.numel() >= M,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: positions must be contiguous CUDA int32 on combined's device with >= "
        "M elements");
    TORCH_CHECK(cosSin.device() == dev && cosSin.dtype() == torch::kFloat32 && cosSin.is_contiguous()
            && cosSin.dim() >= 1 && cosSin.size(-1) == 64,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: cosSin must be contiguous CUDA fp32 [..., 64] on combined's device");
    TORCH_CHECK(
        swaSlots.device() == dev && swaSlots.dtype() == torch::kInt64 && swaSlots.dim() == 1 && swaSlots.size(0) >= M,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: swaSlots must be 1D CUDA int64 on combined's device with >= M "
        "elements");
    TORCH_CHECK(swaPool.device() == dev && swaPool.dtype() == torch::kUInt8 && swaPool.dim() == 2
            && swaPool.size(1) >= 528 && swaPool.stride(1) == 1
            && reinterpret_cast<std::uintptr_t>(swaPool.data_ptr()) % 16 == 0 && swaPool.stride(0) % 16 == 0,
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103: swaPool rows must be 16-byte aligned on combined's device with width "
        ">= 528");
    int64_t const cosSinRows = cosSin.numel() / 64;
    auto stream = at::cuda::getCurrentCUDAStream(combined.get_device());
    sm103::launchFusedQNormMxfp8SwaScatterSm103(
        reinterpret_cast<__nv_bfloat16 const*>(combined.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 const*>(qNormW.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint8_t*>(qFp8.data_ptr()), reinterpret_cast<uint8_t*>(qSf.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(kvNormW.data_ptr<at::BFloat16>()), positions.data_ptr<int32_t>(),
        cosSin.data_ptr<float>(), cosSinRows, reinterpret_cast<uint8_t*>(swaPool.data_ptr()),
        swaSlots.data_ptr<int64_t>(), static_cast<int32_t>(M), combined.stride(0), swaPool.size(0), swaPool.stride(0),
        swaSlots.stride(0), static_cast<float>(qEps), static_cast<float>(kvEps), usePdl, stream);
}

void mhcMxfp8QuantizeV256Sm103Op(torch::Tensor x, torch::Tensor quantOut, torch::Tensor scaleOut, bool usePdl)
{
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1,
        "mhc_mxfp8_quantize_v256_sm103: x must be CUDA bf16 2D with unit inner stride");
    auto const dev = x.device();
    c10::cuda::CUDAGuard const deviceGuard(dev);
    int64_t const M = x.size(0);
    int64_t const N = x.size(1);
    int64_t const paddedM = ((M + 127) / 128) * 128;
    TORCH_CHECK(N > 0 && (N % 128 == 0), "mhc_mxfp8_quantize_v256_sm103: x width must be a positive multiple of 128");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 32 == 0 && (M <= 1 || x.stride(0) % 16 == 0),
        "mhc_mxfp8_quantize_v256_sm103: x rows must be 32-byte aligned with row stride a multiple of 16 elements");
    TORCH_CHECK(quantOut.device() == dev && quantOut.is_contiguous() && quantOut.element_size() == 1
            && quantOut.numel() >= M * N && reinterpret_cast<std::uintptr_t>(quantOut.data_ptr()) % 16 == 0,
        "mhc_mxfp8_quantize_v256_sm103: quantOut must be contiguous 16-byte aligned CUDA byte tensor on x's device "
        "with >= M * N elements");
    TORCH_CHECK(scaleOut.device() == dev && scaleOut.is_contiguous() && scaleOut.element_size() == 1
            && scaleOut.numel() >= paddedM * (N / 32) && reinterpret_cast<std::uintptr_t>(scaleOut.data_ptr()) % 4 == 0,
        "mhc_mxfp8_quantize_v256_sm103: scaleOut must be contiguous 4-byte aligned CUDA byte tensor on x's device "
        "covering paddedM * (N / 32) elements");
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    sm103::launchMxfp8QuantizeV256Sm103(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint8_t*>(quantOut.data_ptr()), reinterpret_cast<uint8_t*>(scaleOut.data_ptr()), M, N,
        x.stride(0), usePdl, stream);
}

} // anonymous namespace

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "mhc_big_fuse("
        "Tensor y_acc, Tensor r_acc, Tensor residual, "
        "Tensor hc_scale, Tensor hc_base, "
        "Tensor(a!) post_mix, Tensor(b!) comb_mix, Tensor(c!) layer_input, "
        "int M, int K, int hidden_size, "
        "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, "
        "float hc_post_mult_value, int sinkhorn_repeat, int num_splits, "
        "int block_size=0, Tensor? norm_weight=None, float norm_eps=0.0, "
        "Tensor? pre_mix_ext=None, Tensor(d!)? pre_mix_out=None) -> ()");

    m.def(
        "mhc_gemm_sqrsum_fma("
        "Tensor x, Tensor w, Tensor(a!) y, Tensor(b!) r, "
        "int M, int N, int K, "
        "int tile_n=0, int tile_m=0) -> ()");

    m.def(
        "mhc_hc_head_apply("
        "Tensor mixes, Tensor sqrsum, Tensor x, Tensor(a!) out, "
        "Tensor scale, Tensor base_t, "
        "int M, int mult, int hidden_size, int K, "
        "float norm_eps, float eps) -> ()");

    m.def(
        "mhc_post_mapping("
        "Tensor residual, Tensor x, "
        "Tensor post_mix, Tensor comb_mix, Tensor(a!) out, "
        "int B, int hidden_size) -> ()");

    m.def("mhc_fused_hc_mma_enabled() -> bool");

    m.def(
        "mhc_fused_hc("
        "Tensor x_prev, Tensor residual_prev, "
        "Tensor post_mix_prev, Tensor comb_mix_prev, "
        "Tensor w, Tensor hc_scale, Tensor hc_base, "
        "Tensor(a!) residual_cur, Tensor(b!) post_mix_cur, "
        "Tensor(c!) comb_mix_cur, Tensor(d!) layer_input_cur, "
        "Tensor(e!) y_acc_workspace, Tensor(f!) r_acc_workspace, "
        "Tensor(g!) done_counter_workspace, "
        "int M, int hidden_size, int hc_mult, "
        "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, "
        "float hc_post_mult_value, int sinkhorn_repeat, "
        "int backend=0, int tile_n=0, int num_k_splits=0, int bigfuse_block_size=0, "
        "int tile_m=1, Tensor? norm_weight=None, float norm_eps=0.0, "
        "Tensor? pre_mix_ext=None, Tensor(h!)? pre_mix_out=None) -> ()");

    m.def("mhc_sm103_supported() -> bool");
    m.def(
        "mhc_coef_sm103("
        "Tensor residual, Tensor weight, Tensor scale, Tensor base, "
        "Tensor(a!) pre_out, Tensor(b!) post_out, Tensor(c!) comb_out, "
        "int sinkhorn_iters, float rms_eps, float hc_eps, float sinkhorn_eps, "
        "float post_mult, bool use_pdl=True, bool release_after_wait=False) -> ()");
    m.def(
        "mhc_post_collapse_norm_sm103("
        "Tensor x, Tensor res, Tensor post, Tensor comb, Tensor pre, Tensor weight, "
        "Tensor(a!) res_out, Tensor(b!) out, "
        "int q_addr, int sf_addr, int nvfp4_scale_addr, int sq_addr, "
        "int fold_rows_addr, int fold_sf_addr, int fold_scores_addr, int fold_idx_addr, "
        "int plane_row_bytes, int plane_k_bytes, int sf_row_elems, int sf_k_elems, int idx_row_elems, "
        "int pf0_addr, int pf0_bytes, int pf1_addr, int pf1_bytes, "
        "float norm_eps, int fold_mode, int fold_topk, int fold_num_experts, "
        "bool post_update, bool fold_has_scores, bool fold_idx_i32, int quant_mode, "
        "bool res_after_wait, int cluster_size=0, bool use_pdl=True) -> ()");
    m.def(
        "mhc_topk_reduce_fp4_v256("
        "Tensor combine_quant, Tensor combine_sf, Tensor? topk_indices, Tensor? extra_term, "
        "Tensor(a!) out, int num_experts, bool use_pdl=True) -> ()");
    m.def(
        "mhc_rms_norm_mxfp8_1280_sm103("
        "Tensor x, Tensor weight, Tensor(a!)? norm_out, Tensor(b!) quant_out, Tensor(c!) scale_out, "
        "float eps, bool use_pdl=True) -> ()");
    m.def(
        "mhc_fused_qnorm_mxfp8_swa_scatter_sm103("
        "Tensor combined, Tensor q_norm_w, Tensor(a!) q_fp8, Tensor(b!) q_sf, "
        "Tensor kv_norm_w, Tensor positions, Tensor cos_sin, Tensor(c!) swa_pool, Tensor swa_slots, "
        "float q_eps, float kv_eps, bool use_pdl=True) -> ()");
    m.def(
        "mhc_mxfp8_quantize_v256_sm103("
        "Tensor x, Tensor(a!) quant_out, Tensor(b!) scale_out, bool use_pdl=True) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("mhc_big_fuse", &mhcBigFuseOp);
    m.impl("mhc_gemm_sqrsum_fma", &mhcGemmSqrsumFmaOp);
    m.impl("mhc_hc_head_apply", &mhcHcHeadApplyOp);
    m.impl("mhc_post_mapping", &mhcPostMappingOp);
    m.impl("mhc_fused_hc", &mhcFusedHcOp);
    m.impl("mhc_coef_sm103", &mhcCoefSm103Op);
    m.impl("mhc_post_collapse_norm_sm103", &mhcPostCollapseNormSm103Op);
    m.impl("mhc_topk_reduce_fp4_v256", &mhcTopkReduceFp4V256Op);
    m.impl("mhc_rms_norm_mxfp8_1280_sm103", &mhcRmsNormMxfp81280Sm103Op);
    m.impl("mhc_fused_qnorm_mxfp8_swa_scatter_sm103", &mhcFusedQNormMxfp8SwaScatterSm103Op);
    m.impl("mhc_mxfp8_quantize_v256_sm103", &mhcMxfp8QuantizeV256Sm103Op);
}

TORCH_LIBRARY_IMPL(trtllm, CompositeExplicitAutograd, m)
{
    m.impl("mhc_fused_hc_mma_enabled", &mhcFusedHcMmaEnabledOp);
    m.impl("mhc_sm103_supported", &mhcSm103SupportedOp);
}
