<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lagged mHC Split-Boundary Coefficients on `aux_stream`

Computes Sinkhorn/pre/post hyper-connection mixing coefficients concurrently on `aux_stream` alongside attention/Engram work before the main stream collapses the 4 residual streams.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Computes Sinkhorn/pre/post mixing scalars concurrently on `aux_stream` while attention/Engram runs on main stream at small `M`. (*Tracked dimensions*: `M`, `mHC Residual`, `Stream Overlap`)
- **Eligibility Condition**: Models with 4-stream hyper-connection residual mixing (`mhc`).
- **Eligible (Architecture / Config Conditions)**: **3/13** Models (**9/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**4/49** Targets) — **66.7%** of eligible models / **44.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (2) | 4 (2) | 2 (1) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **2/6** | `SM103`: **4/7** | `SM107`: **2/2** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `deepseek_v41/dep2` (context) & `glm5_next` (4): use mega/fused single-stream mHC boundaries (**5**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Sinkhorn & Mixing Scalar Prep**: Running `phi_pre`/`phi_post`/Sinkhorn coefficient math on `aux_stream` hides boundary control latency behind attention or Engram work at `M <= 64`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Fork/Join Event Latency Above `M=64`**: Stream fork/join sync (~1–2 us) stops paying off once `M` saturates GPU SMs on the main stream.
- **Composable With**: `Lagged Post+Sinkhorn+Pre+Norm Fusion`, `Async Engram Overlap`, `4-Stream HC Layout`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `DeepGEMM Mega-mHC Boundary` (runs single-stream mega-kernel); `Resource-Budget Contention`: event sync overhead above `M > 64`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | Small-M decode steps (`M <= _ANY_COEFF_MAX_ROWS` / `SMALL_MAX_ROWS`) | `hc_lagged_coefficients.py` + `hc_coefficients.py` on `aux_stream` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4` | Small-M / `hc` fast-site steps | Concurrent HC projection & Sinkhorn prep |
