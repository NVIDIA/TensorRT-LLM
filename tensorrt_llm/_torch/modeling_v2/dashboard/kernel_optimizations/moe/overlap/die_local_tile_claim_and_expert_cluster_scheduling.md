<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Die-Local Persistent Tile Claiming & Device-Bound Cluster Scheduling

Uses warp-level die-local tile claims on dual-die GPUs (SM107) and device-bound expert-cluster tile schedulers to balance CTA occupancy across active experts.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Warp-level die-local tile claim steals local-die expert work first on SM107 (`2` HBM stacks), or balances clustered MoE tiles across SMs on device. (*Tracked dimensions*: `Arch (SM107 Dual-Die)`, `M`, `E / Active Experts`)
- **Eligibility Condition**: SM107 dual-die MoE targets (`sm107` & `moe`) or persistent clustered MoE targets (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**7/49** Targets) — **25.0%** of eligible models / **14.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 7 (3) | 7 (3) | 6 (3) | 1 (1) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **3/22** | `SM107`: **5/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **1/17** | `TP/TEP`: **3/26** | `Helix/Ctx`: **3/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard static persistent tile scheduling or hardware CTA work distribution (note `minimax_m3` uses `local_moe` split-N pools) (**41**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Dynamic Die-Aware Load Balancing**: Warp-level `tile_claim` prioritizes expert tiles resident on each SM107 die's local HBM before stealing across dies, minimizing cross-die bandwidth under skewed routing.
- **Limitations, Resource Costs & Prerequisites**:
  - **Atomic Claim Contention & SM107 Coupling**: Shared tile-counter atomics add slight scheduling overhead at very high CTA counts, and die-local claiming targets SM107 dual-die hardware.
- **Composable With**: `Persistent Small-M FC12`, `Rubin Dual-Die Expert Sharding`, `Fused MoE FC1`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: shared tile-claim atomics add overhead at very high CTA grids; `SM107` die-local claiming is orthogonal to `SM100/103`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8`, `tep8`, `default` | Generation `FC12` steps (`_FC12_DIE_CLAIM="uniform"`, `M <= 64`) | `rubin_fc12_claim.py` (scheduler warp executes die-local tile claim alongside TMA/MMA warps) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `helix8_moetp2ep4` | Generation `FC12` steps (`CUTEDSL_FC12`) | `k3r_moe/fc12.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_103__tp8` | Decode (`M <= 64`) & prefill (`M <= 8192`) MoE grouped GEMMs | `device_bound_scheduler.py`, `static_persistent_tile_scheduler.py`, `routed_moe/kernel_xc.py` |
