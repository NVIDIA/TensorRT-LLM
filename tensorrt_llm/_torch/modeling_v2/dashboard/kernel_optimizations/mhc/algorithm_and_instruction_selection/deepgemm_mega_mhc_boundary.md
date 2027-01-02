<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DeepGEMM Mega-mHC Boundary (`sm100_mega_mhc_impl`)

Executes lagged post-mapping, Sinkhorn normalization, pre-mapping collapse, and RMSNorm inside one DeepGEMM mega-kernel compiled across K buckets at warmup.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Combines post-map, Sinkhorn, pre-map collapse, and RMSNorm inside one DeepGEMM mega-kernel compiled per K bucket on SM100/103. (*Tracked dimensions*: `M`, `K` (Warmup Buckets), `mHC Residual`, `Arch`)
- **Eligibility Condition**: Models with 4-stream Sinkhorn mHC residual mixing (`mhc`) on SM100/SM103.
- **Eligible (Architecture / Config Conditions)**: **3/13** Models (**9/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **33.3%** of eligible models / **33.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 3 (1) | 3 (1) | 3 (1) | 3 (1) | 3 (1) |

- **Stratified by Architecture**: `SM100`: **0/6** | `SM103`: **3/7** | `SM107`: **0/2** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `glm5_next` (4) & `qwen4_exp` (2): use CUDA-core/CuTe DSL mHC (`mhc_fused_hc`, `mhc_gemm_sqrsum`, `hcAllreduceInjectNorm`) (**6**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Requires `hc_mega_boundary.prime()` per K bucket at warmup; decodes above `SMALL_M_ROWS` switch to MXFP8 path.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Single Mega-Kernel Sinkhorn + Norm Execution**: DeepGEMM compiles post-map, Sinkhorn, pre-map collapse, and RMSNorm into one persistent kernel per K bucket, removing 4+ kernel launches.
- **Limitations, Resource Costs & Prerequisites**:
  - **Warmup JIT/Compile Cost per K Bucket**: Requires explicit `hc_mega_boundary.prime()` during warmup for every K bucket on SM100/103 (`!sm107`/`!sm120`).
- **Composable With**: `4-Stream [T, 4, H] Layout`, `Lagged Post+Sinkhorn+Pre+Norm Fusion`, `Packed mHC Mixers`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same mHC boundary): `CUDA-Core FP32 Mixer` (`mhc_gemm_sqrsum`), `Lagged mHC on aux_stream` (when split into separate ops), `SM107` / `SM120` targets.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Decode & generation steps (`M > SMALL_M_ROWS` uses MXFP8 path; all rows within bucketed `prime()`) | `ops/residual/hc_mega_boundary.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context prefill & decode (`prime()` per K bucket) | `ops/residual/hc_mega_boundary.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Generation TEP8 (`M > SMALL_M_ROWS` MXFP8; all rows) | `ops/residual/hc_mega_boundary.py` |
