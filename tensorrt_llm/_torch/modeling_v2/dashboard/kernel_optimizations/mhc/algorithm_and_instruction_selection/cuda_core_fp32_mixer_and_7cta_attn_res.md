<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CUDA-Core FP32 Mixer, 7-CTA Cluster & Persistent AttnRes

Selects FP32 CUDA-core FMAs for tall-skinny 4-stream mHC mixers, 7-CTA clusters or persistent grids for AttnRes, and 1-row-per-CTA Gemma RMSNorms.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Uses FP32 CUDA-core FMAs for narrow `[T, 4]` mHC mixers, 7-CTA `7x1024` clusters or persistent grids for AttnRes, and 1-row/CTA Gemma RMSNorm. (*Tracked dimensions*: `M`, `H (Hidden/Stream Width)`, `Residual Family`)
- **Eligibility Condition**: Models with mHC (`mhc`), AttnRes (`attn_res`), or Gemma RMSNorm (`gemma_norm`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**30/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**14/49** Targets) — **71.4%** of eligible models / **46.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 14 (5) | 11 (5) | 8 (5) | 7 (5) | 7 (5) |

- **Stratified by Architecture**: `SM100`: **3/10** | `SM103`: **5/11** | `SM107`: **10/18** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `deepseek_v41` (3), `glm5_next` NVFP4 (3), `kimi_k3_vl/sm_100` (2), `kimi_k31` defaults (2), `minimax_m3_1` (6): use DeepGEMM Mega-mHC, C++ `StepProgram`, `k3_sandwich`, or `spAddNormq` (**16**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `kimi_k31`: `rubin_attn_res_persistent_x` activates across `33 <= M <= 4096` (`k <= 8`), chunked up to `16384`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Matches Narrow/Reduction Hardware Strengths**: FP32 CUDA-core FMAs avoid padded Tensor Core waste on `[T, 4]` mHC mixers; `7x1024` 7-CTA clusters split `H=7168` cleanly across SMs for low-`M` AttnRes.
- **Limitations, Resource Costs & Prerequisites**:
  - **Fixed `H` Cluster Geometry & `M` Crossover**: 7-CTA slicing (`7x1024`) assumes `H=7168` and saturates only at small `M`; larger `M` (`33..4096`) must switch to persistent AttnRes.
- **Composable With**: `AttnRes+AR+RMSNorm`, `PDL Early Trigger`, `Gemma Add+RMSNorm (+ NVFP4)`, `4-Stream / 7-CTA Mailbox Layout`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same boundary): `DeepGEMM Mega-mHC Boundary`, `k3_sandwich` (`SM100` `M <= 8`), stock `catalog/norm`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | All context & decode tokens (`[T, 4]` mixer) | `mhc_gemm_sqrsum.py` (FP32 CUDA-core FMA + row sum-of-squares) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Generation decode steps (`7` CTAs x `1024` cols per token) | `k3r_attn_res/ull/kernel.py` (7-CTA cluster AttnRes) |
| `kimi_k3_vl` | `sm_107` (`tp1`, `dep16`, `helix8*`) | `M <= 32` fused PDL (`_FUSED_ATTN_RES_MAX_TOKENS=32`) & `<= 16384` (`_ATTN_RES_OP_MAX_TOKENS`) | `k3AttnResPersistent.cu`, `k3_attn_res.py` |
| `kimi_k31` | `dep16`, `tep8`, `helix8`, `sm_103__dep`, `tep` | Persistent AttnRes `33 <= M <= 4096` (`_X_MAX_ROWS=4096`, `k <= 8`); chunked up to `16384` | `rubin_attn_res_persistent_x.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Gemma add+RMSNorm decode steps | `_gemma_add_rmsnorm_1row.py` (1 row/CTA CuTe DSL geometry) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | `M <= _HC_TC_FIRST_MAX_ROWS`, `1 <= M <= _HC_ROWS_TC_MAX_ROWS`, `>= 3072` rstd, `>= 512` 2-warp inject | `qwen4_exp_hc_decode_tc_first`, `hc_decode_rows_tc`, `hc_inject_norm` |
