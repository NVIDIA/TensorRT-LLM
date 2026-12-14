<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL Pre-Wait & Early Trigger on Residual / AttnRes Boundaries

Launches AttnRes/residual+RMSNorm boundaries with PDL prologues and issues `griddepcontrol.launch_dependents()` early so subsequent QKV or MoE GEMMs start weight fetches immediately.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Fires `griddepcontrol.launch_dependents()` before residual/norm completion so downstream QKV/MoE GEMMs start weight TMA early at low `M`. (*Tracked dimensions*: `M`, `Arch`)
- **Eligibility Condition**: All PDL-capable targets executing residual add + RMSNorm / AttnRes / mHC boundaries.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**17/49** Targets) — **46.2%** of eligible models / **34.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 16 (6) | 15 (5) | 7 (4) | 3 (2) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **3/22** | `SM107`: **13/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard PDL-enabled `catalog/norm` / `mHC` kernels without early trigger (**32**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm5_next/nvfp4_tp4`: `mhc_et_used()` enables staged early trigger strictly at `T <= 4`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Overlaps Residual/Norm Tail with Next-Layer Weight TMA**: Firing `launch_dependents()` early lets QKV/MoE GEMMs start streaming weights before residual/AttnRes exits (`T <= 4..64`).
- **Limitations, Resource Costs & Prerequisites**:
  - **Memory Clobber Ordering & Tiny-`M` Window**: Requires strict `griddepcontrol` memory clobbers so downstream reads do not observe unnormalized rows; gain vanishes at larger `M`.
- **Composable With**: `CUDA-Core Mixer / 7-CTA AttnRes`, `Fused Add+RMSNorm+Quant`, `PDL GEMM Pre-Wait`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: `early_trigger` memory clobber boundaries only help at `M <= 4..64`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `dep16`, `tep8`, `helix8`, `sm_103__dep`, `tep` | `M <= pdl_max_m` (`32` on Rubin `dep16`/`tep8`/`helix8`, `1..32` on SM103) | `rubin_attn_res.py`, `rubin_attn_res_lamport_add_rmsnorm.py`, `attn_res.py` |
| `kimi_k3_vl` | `sm_107` (`tp1`, `dep16`, `helix8*`, `helix16`) | `M <= 64` (`dep16`), `M <= 128` (`_K3_ATTN_RES_PDL_MAX_M=128` on `helix8*`) | `k3_attn_res.py`, `k3_attn_res_ull.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Gemma add+RMSNorm decode when `TRTLLM_ENABLE_PDL` is on | `_gemma_add_rmsnorm_early_trigger.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Decode RMSNorm steps when PDL is enabled | `rmsnorm_early_trigger.py` |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep2ctx`) | Decode `M <= 48`; context `M >= 1024` (`_NORMQ_MIN_ROWS`) | `spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 4` (`mhc_et_used()` staged mHC early trigger) | `csrc/step.cpp` (`pdl.cuh`) |
