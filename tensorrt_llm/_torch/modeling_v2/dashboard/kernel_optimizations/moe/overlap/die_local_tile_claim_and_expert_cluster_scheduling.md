<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Die-Local Persistent Tile Claiming & Device-Bound Cluster Scheduling

Uses warp-level die-local tile claims on dual-die GPUs (SM107) and device-bound expert-cluster tile schedulers to balance CTA occupancy across active experts.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: SM107 dual-die MoE targets (`sm107` & `moe`) or persistent clustered MoE targets (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**7/49** Targets) — **25.0%** of eligible models / **14.6%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8`, `tep8`, `default` | Generation `FC12` steps (`_FC12_DIE_CLAIM="uniform"`, `M <= 64`) | `rubin_fc12_claim.py` (scheduler warp executes die-local tile claim alongside TMA/MMA warps) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `helix8_moetp2ep4` | Generation `FC12` steps (`CUTEDSL_FC12`) | `k3r_moe/fc12.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_103__tp8` | Decode (`M <= 64`) & prefill (`M <= 8192`) MoE grouped GEMMs | `device_bound_scheduler.py`, `static_persistent_tile_scheduler.py`, `routed_moe/kernel_xc.py` |
