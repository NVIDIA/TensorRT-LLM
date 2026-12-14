<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rubin SM107 Dual-Die Expert Placement & Split-N Sharding

Places routed experts alternatingly across SM107 Rubin dual-die HBM stacks or shards individual expert N-slices into die-local pools so each SM reads routed weights from its local die memory.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Alternates experts across SM107's two HBM stacks or splits expert `N` columns into die-local pools (`local_plan`) so SMs read expert weights from local die memory. (*Tracked dimensions*: `Arch (SM107 Dual-Die)`, `E / N_expert`, `M`)
- **Eligibility Condition**: SM107 Rubin dual-die MoE targets (`sm107` & `moe`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**26/49** Targets)
  - *Eligible breakdown*: `glm_moe_dsa` (2), `kimi_k31` (5), `kimi_k3_vl` (5), `minimax_m3` (9), `mistral_large4` (3), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**10/49** Targets) — **50.0%** of eligible models / **38.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 10 (3) | 7 (2) | 7 (2) | 1 (1) | 0 |

- **Stratified by Architecture**: `SM100`: **0/4** | `SM103`: **0/4** | `SM107`: **10/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **2/10** | `TP/TEP`: **4/11** | `Helix/Ctx`: **4/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Single-pool expert allocation relying on hardware crossbar (`glm_moe_dsa` SM107, `mistral_large4` SM107, `minimax_m3` M3 SM107, `kimi_k3_vl/tp1`, etc.) (**16**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1`: split-N die-local `local_moe` pools apply at `M <= 8` (`TP2WC_DIE_LOCAL_ROWS = 8`, `TP4WC_HOIST_ROWS = 8`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Local HBM Stack Bandwidth on Rubin SM107**: Alternating experts or splitting expert `N` columns across SM107's two HBM stacks keeps expert weight reads off the inter-die fabric.
- **Limitations, Resource Costs & Prerequisites**:
  - **Weight Layout Re-Sharding & Small-M Limit**: Split-N (`local_moe`) narrows per-die `N` tiles (capping `M <= 8` in `m3_1`), and die-aware placement is specific to SM107 dual-die GPUs.
- **Composable With**: `Die-Local Tile Claim`, `Persistent Small-M MoE / FC12`, `MEGAMOE_CUTEDSL` (`dep16`), `Grouped Weight Packing`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (weight placement): `Uniform Cross-Die Expert Pool` (`SM100/103/120` or non-sharded `SM107`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | All generation `FC12` / routed steps | `rubin_die_locality.py` (die-alternating expert placement + `SM -> die` lookup) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16`, `helix8*`, `helix16` | Generation `FC12` / routed steps | `k3r_moe/die_locality.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4`, `tp8` | `M <= 8` (`TP2WC_DIE_LOCAL_ROWS=8`, `LOCAL_MOE`, `TP4WC_HOIST_ROWS=8`) | `local_moe/local_plan.py` + `tp4c1/expert_shards.py` (split-N die-local pools) |
