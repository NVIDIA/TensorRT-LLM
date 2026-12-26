<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Packed mHC Mixers, AttnRes Group Tables & Folded Post-Norm Weights

Packs `phi_pre`/`phi_post`/`phi_res` projection tensors and biases, builds AttnRes snapshot group index tables, or folds post-norm weights into hoisted routers during initialization.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Pre-packs `phi_pre`/`phi_post`/`phi_res` mixer weights, AttnRes snapshot group index tables, or hoist post-norm weights once at model load (`M`-invariant). (*Tracked dimensions*: `Residual Mechanism` (`M`-invariant init setup))
- **Eligibility Condition**: Models with mHC mixers, AttnRes layer groups, or folded hoist post-norms (`mhc` or `attn_res` or `minimax_m3_1/tp4`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**24/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**20/49** Targets) — **83.3%** of eligible models / **83.3%** of eligible targets

- **Stratified by Architecture**: `SM100`: **6/10** | `SM103`: **9/11** | `SM107`: **11/13** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `qwen4_exp` & `glm5_next` SM100 defaults: build HC weights lazily in Python layers (**4**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Per-Step Mixer Packing & Snapshot Indexing**: Pre-packing `phi` mixers, AttnRes group lookup tables, and folded hoist post-norms simplifies hot-loop addressing.
- **Limitations, Resource Costs & Prerequisites**:
  - **Load-Time Coupling**: Ties pre-packed weight layouts to fixed stream count (`4`) and snapshot group schedules.
- **Composable With**: `DeepGEMM Mega-mHC`, `Lagged Post+Sinkhorn+Pre+Norm`, `AttnRes+AR+RMSNorm`, `Hoisted Router on o_proj`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: lazy per-layer Python weight slicing.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | All decode (`M<=16` uniform pre-mix) & prefill tokens | `hc_mixes.py`, `common.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | All mHC boundary tokens (`T <= 256` in C++ `step.cpp`) | `layers/mhc.py`, `weights.py` |
| `kimi_k31` | All 7 `kimi_k31` targets | All AttnRes layers (`_PERSISTENT_MAX_CANDIDATES=9`) | `_attn_res_common.py`, `_rubin_norm_common.py` |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | All AttnRes steps | `attn_res.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` | `tp4c1/router_hoist_weights.py` |
