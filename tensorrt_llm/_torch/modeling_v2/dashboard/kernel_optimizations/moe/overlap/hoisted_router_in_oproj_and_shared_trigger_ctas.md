<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Hoisted Router on `o_proj`, Shared Trigger CTAs & Cross-Layer Prefetch

Moves MoE routing earlier onto the `o_proj` grid, overlaps shared-expert CTAs as downstream triggers inside persistent MoE engines, or schedules cross-layer speculative routed-expert L2 prefetches.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Co-schedules MoE router CTAs inside `o_proj` grid or turns shared-expert CTAs into pipeline triggers so routed MoE enters without router tail latency. (*Tracked dimensions*: `M`, `Parallelism (TP)`, `Shared/Router Proximity`)
- **Eligibility Condition**: MoE models with an attention-TP/shared-expert stage ahead of MoE (`moe` & `shared_exp` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**35/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**3/49** Targets) — **25.0%** of eligible models / **8.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 3 (2) | 1 (1) | 0 | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/11** | `SM103`: **1/15** | `SM107`: **2/20** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **0/12** | `TP/TEP`: **3/19** | `Helix/Ctx`: **0/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard sequential `o_proj -> norm -> router -> MoE` pipeline (**32**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/tp4`: router hoist requires exact `TP4WC_HOIST_ROWS = 8` arena staging and `router_exchange` multicast slots.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Critical-Path Router Latency**: Embedding router CTAs inside the `o_proj` grid or turning shared-expert CTAs into pipeline triggers hides router GEMM + Top-K entirely behind `o_proj` / shared expert execution.
- **Limitations, Resource Costs & Prerequisites**:
  - **Extreme Shape/Topology Rigidity**: Requires exact batch buckets (`TP4WC_HOIST_ROWS = 8`), custom `router_exchange` multicast slots, and steals SMs from `o_proj` if `o_proj` itself is wide.
- **Composable With**: `Persistent Small-M MoE` (`tp4c1` / `routed_moe`), `AR_PUSH` (`o_proj`), `Folded Hoist Router Weights`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: standalone `Fused Router+TopK+Quant+Sort`, `Precision-Tiered Router`. `Resource-Budget Contention`: `TP4WC_HOIST_ROWS = 8` locks grid SMs and conflicts with `Green Context` SM partitioning.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` (`bucket 8`) | `hoist/tp4c1/families/router/lr4_prr4.py` (router CTAs ride on `o_proj`) + `sht-x4` (shared CTAs trigger next stage) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | `TP2WC_MOE_ENGINE` decode steps (`M <= 8`) with `WC_EARLY_TRIG` | `TP2WC_MOE_ENGINE_EARLY_TRIG` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode TP8 steps (`M <= 16`) | `cross_layer_expert_prefetch/` + `shared_expert_prefetch/` |
