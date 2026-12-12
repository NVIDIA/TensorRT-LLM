<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Hoisted Router on `o_proj`, Shared Trigger CTAs & Cross-Layer Prefetch

Moves MoE routing earlier onto the `o_proj` grid, overlaps shared-expert CTAs as downstream triggers inside persistent MoE engines, or schedules cross-layer speculative routed-expert L2 prefetches.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: MoE models with an attention-TP/shared-expert stage ahead of MoE (`moe` & `shared_exp` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**35/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**3/49** Targets) — **25.0%** of eligible models / **8.6%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` (`bucket 8`) | `hoist/tp4c1/families/router/lr4_prr4.py` (router CTAs ride on `o_proj`) + `sht-x4` (shared CTAs trigger next stage) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | `TP2WC_MOE_ENGINE` decode steps (`M <= 8`) with `WC_EARLY_TRIG` | `TP2WC_MOE_ENGINE_EARLY_TRIG` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode TP8 steps (`M <= 16`) | `cross_layer_expert_prefetch/` + `shared_expert_prefetch/` |
