<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Unclassified & Cross-Axis Kernel Optimizations

Lists Modeling V2 kernel-adjacent optimizations that do not map cleanly to a single axis (`standard_ops`, `algorithm_and_instruction_selection`, `overlap`, `memory_access_pattern`, `memory_access_elimination`, `weight_preprocessing`) or span multiple modules/runtime boundaries, so their placement can be decided in a follow-up pass.

## 1. Compile-Time, Warmup & Tactic Determinism Mechanisms

- **AOT & warmup kernel compilation** (`minimax_m3/csrc/msa_aot/` `build_bf16x_extension.py`, `build_k2q_extension.py`, `pack_cute_aot.py`; `minimax_m3/msa/prewarm/`; `deepseek_v41/ops/residual/hc_mega_boundary.py` `prime()`; `kimi_k3_vl/dep16` MegaMoE prewarm): eliminates first-iteration JIT stalls and graph-capture failures.
- **Pinned tactic tables & autotuner bypass** (`minimax_m3/ops/gemm/mxfp8_cute_pinned_tactics.py`, `m3_mxfp8_pinned_gemm.py`, `m31_mxfp8_cublaslt.py`, `m3_draft_lowm.py`, `drafter_down_splitk.py`; `glm_moe_dsa/low_latency` & `mistral_large4` fixed tactics; `kimi_k31/ops/gemm/low_m_plans.py`): locks `(M, N, K)` kernel tactics to avoid cross-rank autotuner divergence and warmup time.

## 2. Dynamic Row-Count / Shape Dispatch & Guardrails

- **`FAST_PATHS` / `_CHOICES` / `FastPathUnavailable`** (`minimax_m3` `FAST_PATHS` + `m3_report.py` taken/missed telemetry; `glm5_next/fp8_tp4` `_CHOICES`; `glm5_next/nvfp4_tp4` `AR_MAX_TOKENS`/`IDX_SPLIT_MIN_T`; `qwen4_exp`, `qwen3_5`, `kimi_k31`, `glm_moe_dsa`): routes calls between specialized kernels and fallbacks; sits above individual optimization axes.

## 3. Bitwise-Exactness & Precision Preservation Kernels

- **Dual BF16 rounding preservation** (`kimi_k31/kernels/moe/rubin_moe_residual.py`, `kimi_k3_vl/kernels/k3r_moe/kimi_k3_moe_residual.py`): preserves exact BF16 addition rounding order (`(prefix + routed) + shared`).
- **Exact FP32 upcast / deterministic reductions** (`kimi_k31/ops/gemm/rubin_upcast_fp32.py`, `rubin_router_exact.py`, `dsa_index_key_norm.py` fixed reduction order; `minimax_m3` `logits_widen.py`, `m31_topp_det.py`; `qwen4_exp` `bf16_to_fp32.py`): enforces numerical/bitwise parity with reference paths rather than changing memory or warp overlap.

## 4. CUDA Graph Safety, Padding & Step-Loop Boundary Glue

- **In-place padding-row zeroing/masking** (`kimi_k31/kernels/spec/zero_padding_rows.py`, `minimax_m3/m3_1_dep/pad_fill.py`, `pad_mask.py`, `glm_moe_dsa/tp4/moe_frontend_zero.py`, `kimi_k31/dep16/rubin_moe_zero_rows.py`): suppresses garbage/padding work inside static CUDA graph buckets.
- **Graph PDL-edge & step-contract helpers** (`minimax_m3/m31_capture_fork.py` `cudaMemcpy2DAsync` fork to protect PDL chains, `m3_tokmap_guard.py`, `m3_spec_offsets.py`, `m3_step_prologue.py`; `kimi_k31/ops/common/host_datastack.py`).
- **`m3_prequant.SLOT` hand-off registry** (`minimax_m3`): the fused producer write is `memory_access_elimination`, while the global tensor-keyed `SLOT` hand-off table is an inter-kernel wiring mechanism.

## 5. Whole-Step Execution Engines & Micro-Arenas

- **Full-step C++ `StepProgram`** (`glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/step.cpp`): moves the entire 45+ layer loop and 3-step MTP chain into C++ to remove Python dispatch overhead.
- **`tp4c1` Static Arena & Stage Graph** (`minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/runtime/arena.py`, `comm.py`, `api/pdl.py`): pre-carves fixed static memory/IPC arenas and contract-checked stages across an entire transformer block.

## 6. Borderline Multi-Axis Optimizations

- **NVFP4 Index-K (`minimax_m3/msa/kernels/nvfp4_index_k.py`) / `Q8KV4` (`msa_v1_decode.py`) / Lossless 12-bit `lm_head` (`m3_target_head.py`)**: sit simultaneously in `memory_access_pattern` (packed bit/tile format), `memory_access_elimination` (halving HBM bytes transferred), and `weight_preprocessing` (offline weight encoding).
- **Fused `o_proj` + Router (`tp4c1/fused_o_proj`) & SM-sharing streaming Top-K (`glm_moe_dsa/low_latency/_full_context_topk.py`)**: sit in both `overlap` (CTA/SM co-scheduling) and `memory_access_elimination` (removing an intermediate barrier/pass).
