<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rubin VR200 uGPU SM-Domain Locality Scheduling

Explicitly models two 100-SM uGPU domains (+ 12 remainder SMs) on SM107 Rubin GPUs to steer tile scheduling and memory placement so GEMM CTAs read weights from their local die domain.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Matches CTA grid across SM107's dual `100`-SM uGPU domains (+`12` remainder SMs) so streamed `N x K` weights hit local die HBM stacks. (*Tracked dimensions*: `Arch (SM107)`, `M`, `N`)
- **Eligibility Condition**: SM107 Rubin dual-die (`2 x 100`-SM uGPU) targets (`sm107`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**26/49** Targets)
  - *Eligible breakdown*: `glm_moe_dsa` (2), `kimi_k31` (5), `kimi_k3_vl` (5), `minimax_m3` (9), `mistral_large4` (3), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**4/49** Targets) — **16.7%** of eligible models / **15.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (1) | 4 (1) | 1 (1) | 0 | 0 |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 0 | 4 (1) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **0/4** | `SM103`: **0/4** | `SM107`: **4/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Other SM107 targets (22): rely on hardware default CTA scheduling without explicit 2x100-SM die-domain tables (though `kimi_k31`/`kimi_k3_vl` apply dual-die locality in MoE) (**22**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Models physical SM107 geometry (`2 x 100` uGPU domains + `12` remainder SMs); does not apply to monolithic SM100/SM103/SM120 dies.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Local-Die HBM Stack Affinity**: Steering CTA grids to SM107's dual `100`-SM uGPU domains (`+ 12` remainder SMs) keeps weight streaming local to each die's HBM stack, reducing cross-die interconnect traffic.
- **Limitations, Resource Costs & Prerequisites**:
  - **SM107 Physical Topology Lock-In & Remainder Imbalance**: Applicable only to Rubin SM107 dual-die chips; imperfect tile divisibility across `2 x 100 + 12` SMs can create tail waves if `N`-tiles do not match domain counts.
- **Composable With**: `tcgen05 Decode GEMV` (`m3_mx_gemv`), `PDL Pre-Wait`, `MXFP8 Bit-Recovery`, `AR_PUSH`, `Rubin SM107 Dual-Die MoE Sharding` (`local_moe`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (hardware tier): applies only on SM107 dual-die (`2 x 100`-SM) GPUs; competes with generic cross-die CTA distribution if `N`-tiles do not match die counts.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4`, `tp8`, `minimax_m3_nvfp4__sm_107__tp2` | Decode GEMV / `UGPU_HEAD` (`M <= 8..48`) & `local_moe` on SM107 multi-die GPUs | `ops/gemm/locality.py` (`2 x 100` SMs + `12` remainder domain descriptor) |
