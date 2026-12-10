<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Programmatic Dependent Launch (PDL)

## Introduction

Launches dependent kernels ahead of producer completion (`use_pdl=True`) so consumers preload static weights or issue L2 prefetches before `griddepcontrol.wait()`, then synchronize on `griddepcontrol.launch_dependents()` before reading dynamic producer outputs.

## Adoption Statistics

- **Models**: 9/13 (69.2%)
- **Targets**: 43/49 (87.8%)
- **Score**: 1.570
- **Adopted by**: `deepseek_v41` (3), `glm5_next` (2: `tp4` targets), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2). (Other targets only inherit stock FlashInfer defaults.)

## Implementation Differences

- **Phase emphasis**: predominantly deployed on **decode / low-M paths** (decode GEMVs, small-M GEMMs, sparse decode attention/indexer, Lamport collectives), and also enabled on selected **prefill / phase-shared ops** (`kimi_k3_vl/tp1` context server `rms_norm_gated` + MoE, `qwen4_exp/qsa_rowtile_attention_cute`, `mistral_large4` `cute_dsl_allreduce_add_rmsnorm` / `cute_dsl_indexer_q_side_fused`).
- **Gating style**: `kimi_k3_vl` SM107 targets hardcode `USE_PDL = True` and enforce `TRTLLM_ENABLE_PDL` in `routing.py`; `qwen4_exp`, `deepseek_v41`, `mistral_large4`, `glm5_next`, and `qwen3_5` check `get_env_enable_pdl()` / `TRTLLM_ENABLE_PDL`.
- **Pre-wait prefetch, early trigger & release policies**: `qwen4_exp/bf16_gemv_pdl.py`, `qwen3_5/_gemma_add_rmsnorm_early_trigger.py`, and `minimax_m3/idx_pdl.py` prefetch weights/KV pages before `wait()` and trigger dependents early; `mistral_large4/_lamport.py` uses `"output_safe"` / `"entry"` release points to avoid Lamport collective deadlocks.
