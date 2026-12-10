<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `default` Adaptive ModelCore

## Introduction

Uses a single ModelCore implementation whose weight shapes, head slices, expert windows, and collective choices (TP all-reduce vs. attention-DP all-gather/reduce-scatter) are derived dynamically from `ModelConfig.mapping` at build time.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 8/49 (16.3%)
- **Score**: 0.548
- **Adopted by**:
  - `deepseek_v3` (1): `r1_0528_nvfp4__sm_10x__default`
  - `glm5_next` (2): `glm_5_3_flash_nvfp4__sm_100__default`, `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused`
  - `gpt_oss` (1): `gpt_oss_120b__sm_10x__default`
  - `kimi_k31` (2): `kimi_k31_pro_mxfp4__sm_10x__default`, `kimi_k31_pro_nvfp4__sm_10x__default`
  - `qwen4_exp` (2): `qwen3_8_flash_next_fp8__sm_10x__default`, `qwen3_8_flash_next_nvfp4__sm_10x__default`

## Implementation Differences

- **Pure catalog/op composition** (`deepseek_v3`, `gpt_oss`): wires TP, MNNVL TP, and ADP layouts cleanly at `__init__` via `catalog/` operators.
- **One-rank fast-path specialization inside `default`** (`qwen4_exp`): checks `mapping.world_size == 1` (`one_rank`) at construction to swap in TP1-only projections, `moe_fold`, and CuteDSL expert paths without duplicating the whole ModelCore.
- **Fallback behind specialized siblings** (`kimi_k31`, `glm5_next`): `routing.py` prioritizes tuned TP/DEP/Helix or fused-MTP ModelCores and routes general deployments to `default`.
