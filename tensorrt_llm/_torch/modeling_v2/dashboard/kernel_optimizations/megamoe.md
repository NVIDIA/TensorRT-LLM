<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MegaMoE (`MEGAMOE_CUTEDSL`)

## Introduction

Executes the MoE all-to-all dispatch, grouped expert GEMMs/activations, and combine in a single persistent CuTe DSL MegaMoE pass (`MEGAMOE_CUTEDSL` / `TrtllmCutedslMegaMoe`) for large EP/DEP deployments.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 6/49 (12.2%)
- **Score**: 0.507
- **Adopted by**:
  - `deepseek_v41` (1): `flash_nvfp4__sm_103__dep`
  - `glm_moe_dsa` (1): `glm_5_2_nvfp4__sm_107__high_throughput`
  - `kimi_k31` (2): `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16`
  - `kimi_k3_vl` (1): `kimi_k3_nvfp4__sm_107__dep16`
  - `minimax_m3` (1): `minimax_m3_1_flash_nvfp4__sm_107__dep`
  - Note: `kimi_k3_vl/tp1` uses `CUTEDSL` rather than `MEGAMOE_CUTEDSL`.

## Implementation Differences

- **Paired with static EPLB** (`deepseek_v41/dep`): registers `megamoe_placement.py` to rewrite slot tables when static EPLB is active, while declining EPLB on the TRTLLM-runner MoE path.
- **Paired with deferred Top-K reduce + Green Context** (`minimax_m3/m3_1_dep`): combines MegaMoE with `Deferred Top-K Reduce`, `Co-Run Band`, and an 184/28 SM Green Context split for the parallel shared expert.
- **Standard DEP integration** (`glm_moe_dsa/ht`, `kimi_k31/dep*`, `kimi_k3_vl/dep16`): uses `MEGAMOE_CUTEDSL` primarily as the high-throughput EP backend with `prewarm`/tactic tuning.
