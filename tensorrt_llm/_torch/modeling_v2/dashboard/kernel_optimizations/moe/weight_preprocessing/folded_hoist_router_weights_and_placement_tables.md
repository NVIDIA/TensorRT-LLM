<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Folded Hoist Router Weights & Static Placement Tables

Folds post-attention RMSNorm weights together with hoisted MoE router weights, or builds static/warmup EPLB expert-to-slot placement tables ahead of serving.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Folds post-norm weights with hoisted routers (`tp4c1`) or builds static/online EPLB expert-to-slot mappings to balance `EP` skew. (*Tracked dimensions*: `Parallelism (EP / Hoist)`, `E (Experts)` (`M`-invariant))
- **Eligibility Condition**: MoE targets using hoisted routers or EP load-balanced expert placement (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**4/49** Targets) — **33.3%** of eligible models / **8.3%** of eligible targets

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **3/22** | `SM107`: **1/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **3/17** | `TP/TEP`: **1/26** | `Helix/Ctx`: **0/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Identity expert-to-slot mapping without EPLB or router weight folding (**44**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Static EP Balance & Eliminated Post-Norm Multiply**: EPLB placement tables smooth hot-expert skew across `EP` ranks; folding post-norm weights into hoisted routers skips a runtime elementwise multiply.
- **Limitations, Resource Costs & Prerequisites**:
  - **Static Workload Assumption / Extra Replicated Slots**: Static EPLB tables add VRAM if hot experts are replicated and can lag behind shifting distributions; hoisted router folding is tied to `tp4c1`.
- **Composable With**: `EPLB` placement composes with `MEGAMOE_CUTEDSL` & `A2A`; folded hoist weights compose with `Hoisted Router on o_proj`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `Identity Expert Mapping` (non-EPLB) vs. `Static EPLB Slot Tables`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` | `hoist/tp4c1/kernels/moe/engine/router_hoist_weights.py` (folded norm + router weights & route-line layouts) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Generation DEP (`M <= 8192`) | `megamoe_expert_slots.py` + `megamoe_placement.py` (MegaMoE static EPLB placement rewrites) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | Generation DEP16 (`M <= 256`) | `expert_placement.py` (static EP slot mapping) |
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | All MoE layers (including MTP) | `catalog/moe/eplb.py` (`static` & `online` EPLB slot layout registration) |
