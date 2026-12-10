<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Level-2 Step Dispatch (`PrefillTarget` / `DecodeTarget`)

## Introduction

Separates per-step execution paths on the same loaded ModelCore weights: `PrefillTarget` runs context/mixed steps while `DecodeTarget` runs pure generation steps, keeping CUDA-graph capture paths free of context branching.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 36/49 (73.5%)
- **Score**: 1.581
- **Note**: 6 additional targets (`kimi_k3_vl` SM107 targets and `glm5_next/sm_100__default_mtp_fused`) dispatch inline via `attn_metadata.num_contexts == 0` without separate `PrefillTarget` / `DecodeTarget` classes.
- **Adopted by (class-based `PrefillTarget` / `DecodeTarget`)**:
  - `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (2: `tp4` targets), `glm_moe_dsa` (4), `gpt_oss` (1), `kimi_k31` (7), `minimax_m3` (8 non-`dep`/non-`ctx` targets), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2).

## Implementation Differences

- **Feature-annotated `step_targets`**: families supporting `PrefillCudaGraph` / `MoeLoadBalancer` list `step_targets = (PrefillTarget, DecodeTarget)` on the outer causal LM class (`deepseek_v41`, `glm_moe_dsa`, `qwen4_exp`, `minimax_m3` SM107 TP2) so `_features.py` evaluates features per phase.
- **Parallelism shift per phase**: `glm5_next/glm_5_3_flash_fp8__sm_10x__tp4` runs **sequence parallelism** in `PrefillTarget` (splitting mHC and MLA rows across ranks) while `DecodeTarget` runs full-row TP with fused one-shot all-reduce.
- **Inline phase branching vs. single path**: `kimi_k3_vl` SM107 targets branch inside layers on `num_contexts == 0`, while context-only targets (`kimi_k3_vl/tp1`, `minimax_m3/tp2ctx`, `dep2ctx`) and `inkling2` use a single forward path.
