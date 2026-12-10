<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `RuntimeHooks` Step-Loop Adoption

## Introduction

Declares model-specific `RuntimeHooks` (`tensorrt_llm/_torch/pyexecutor/runtime_hooks.py`) to customize the shared `PyExecutor` step loop—covering `loop_on_execution_stream`, side-stream sampler D2H/timing, cross-rank tactic merging, ADP routing, and cache/memory overrides—without forking shared executor code.

## Adoption Statistics

- **Models**: 9/13 (69.2%)
- **Targets**: 37/49 (75.5%)
- **Score**: 1.447
- **Adopted by**: `deepseek_v41` (3), `glm_moe_dsa` (1: `sm_103__tp8`), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (5: SM107 targets), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2).

## Implementation Differences

- **Full zero-bubble step profile** (`minimax_m3`): sets `loop_on_execution_stream=True` (15/49 total across `deepseek_v41`, `glm_moe_dsa/tp8`, `minimax_m3`, `qwen4_exp`), `sampler_d2h_side_stream`, `iteration_timing_one_event`, `merge_tuned_tactics_across_ranks`, `late_compile_detect`, `skip_greedy_rng_upload`, `first_content_emit_iters`, and `runtime_hooks_compat.build(...)` for backward-compatible degradation.
- **ADP overhead reduction** (`deepseek_v41` `step_hooks.py`): enables `loop_on_execution_stream`, `prompts_to_owners`, `prioritize_decode_graphs`, `skip_adp_count_gather`, and `skip_verify_row_gather`.
- **Memory & admission profile** (`kimi_k31`, `kimi_k3_vl` SM107): focuses on `kv_cache_manager_cls`, `torch_mem_safety_margin`, `kv_balanced_admission_planner`, `dflash_policy`, and `exact_context_demotion`.
- **Minimal manager-only override** (`mistral_large4`, `inkling2`, `qwen3_5`): only sets `kv_cache_manager_cls`.
