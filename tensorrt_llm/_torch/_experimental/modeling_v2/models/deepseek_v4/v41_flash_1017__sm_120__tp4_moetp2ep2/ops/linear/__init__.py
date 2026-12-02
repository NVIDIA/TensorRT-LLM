# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense FP8 / BF16 linears for decode and mid batch sizes (M 9..128), ported from cz-inference-engine.

Source: cz-inference-engine main 04989526, recipes/deepseek_v41 (fast_ops.py dispatch, kernels/, quant_kernels.py)
and the shared kernels/pdl.py, kernels/l2_prefetch.py. Every constant is the engine's shipped value; nothing here
reads the environment.

Modules (see INTEGRATION.md for the call sites):
  api                 gate-and-fallback entry points (AttnProjections, SharedExpertProjection, linear_bf16_decode);
                      each returns None when it does not apply, and the caller keeps its existing path.
  weights             raw 32x32 UE8M0 scale recovery / expansion and the swizzled 1x32 layout, per Linear.
  linear_fp8_smallm   M <= 32: one Triton split-K GEMM, activation quant in the prologue, MX block-scaled MMA,
                      fixed-order reduce folded into the launch at M <= 16 (self-resetting int32 counters).
  linear_epi          split-K reduce epilogues: + rmsnorm, + swiglu (dual-weight fold), + FP32 widen.
  wo_a_smallm         grouped wo_a with o's FP8 1x32 quant in the prologue (T <= 32) or a quant_act + MX GEMM (T > 32).
  linear_bf16_smallm  M <= 16 BF16 split-K for the indexer weights_proj / wk shapes.
  mm_arms             32 < M <= 128 and prefill FlashInfer mm_mxfp8 arms (cuDNN / CUTLASS tactic / race-fixed b12x).
  b12x_mxfp8_fixed    sha-checked patch-on-load of FlashInfer's b12x MXFP8 kernel (stage-release race fix).
  mxfp8_ws            persistent warp-specialized MXFP8 GEMM (native czie_mxfp8_ws_mm, czie landing 430) for the
                      prefill Engram WKV at M 2049..2112 (api.engram_wkv_prefill); fakes: its meta registration.
  quant, mx_kstep,    shared Triton helpers (DeepSeek act_quant semantics, dot_scaled k-step, rmsnorm / swiglu
  elementwise, pdl    with fused FP8 swizzled-scale epilogues, PDL launch switches).
  (L2 prefetch)       the one implementation is ops/prefetch/l2_prefetch.py (tables, experts, KV rows).
"""
