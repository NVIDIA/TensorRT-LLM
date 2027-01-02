<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lagged Post-Map + Sinkhorn + Pre-Map + RMSNorm Boundary Fusion

Lags sublayer *i-1* post-mapping into sublayer *i* Sinkhorn + pre-mapping + RMSNorm (+ optional all-reduce and FP8/NVFP4 quantization) in one launch, eliminating multi-pass reads over 4 residual streams.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Lags layer `i-1` post-map into layer `i` Sinkhorn + pre-map + RMSNorm in 1 kernel so 4 residual streams `[T, 4, H]` are read/written once per sublayer boundary. (*Tracked dimensions*: `M`, `mHC Residual (4 streams)`)
- **Eligibility Condition**: Models with 4-stream hyper-connection boundaries (`mhc`).
- **Eligible (Architecture / Config Conditions)**: **3/13** Models (**9/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**7/49** Targets) — **100.0%** of eligible models / **77.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 7 (3) | 7 (3) | 7 (3) | 7 (3) | 6 (3) |

- **Stratified by Architecture**: `SM100`: **4/6** | `SM103`: **7/7** | `SM107`: **2/2** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `glm5_next` SM100 default targets: execute separate Python/Triton HC steps (**2**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm5_next/nvfp4_tp4` caps `kFusedHcMaxTokens = 256` inside `step.cpp`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Cuts 4-Stream `[T, 4, H]` HBM Traffic by ~3×**: Lagging layer `i-1` `post_map` into layer `i` `Sinkhorn + pre_map + RMSNorm` reads and writes the 4 residual streams once per sublayer boundary instead of 3–4 times.
- **Limitations, Resource Costs & Prerequisites**:
  - **Cross-Layer State Lag & Token Cap**: Forces layer `i` boundary to own layer `i-1`'s `post_map` state (`kFusedHcMaxTokens=256` in `step.cpp`) and complicates layer-0/final-layer edge boundaries.
- **Composable With**: `DeepGEMM Mega-mHC`, `Lagged Coeffs on aux_stream`, `4-Stream HC Layout`, `Packed mHC Mixers`, `Lamport AR+mHC Boundary`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: separate Python/Triton `post_mapping` + `Sinkhorn` + `pre_mapping` + `RMSNorm` launches.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | All decode (`M <= 4096`) & context rows (`hc_mega_boundary`); AR+post collapse decode | `hc_mega_boundary.py`, `hc_boundary.py`, `hc_allreduce_post_collapse_norm.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `M <= 8` (`mhc_ar_boundary`) & all `M` (`mhc_fused_hc`); `nvfp4_tp4`: `T <= 256` (`kFusedHcMaxTokens=256`) | `mhc_big_fuse.py`, `mhc_fused_hc.py`, `mhc_ar_boundary.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | `hc_inject_norm` (`M >= 33`, `_HC_RSTD_MIN_ROWS=3072`), `up_gate_mean_fp4` (`MoE` sites) | `hcAllreduceInjectNorm.cu`, `qwen4_exp_hc_up_gate_mean_fp4__moe.py` |
