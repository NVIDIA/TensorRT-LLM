<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MXFP8 Exact Bit-Recovery & Quantized Draft-Head Replicas

Recovers lossless E4M3 + UE8M0 MXFP8 tensors from BF16 checkpoint weights that originated as exact MXFP8 dequantizations, or builds MXFP8/NVFP4 replicas of BF16 drafter/head projections at load time.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Targets with BF16 linear/draft-head weights runnable on faster quantized `tcgen05` MXFP8/NVFP4 kernels.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**6/49** Targets) — **7.7%** of eligible models / **12.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 6 (1) | 4 (1) | 1 (1) | 1 (1) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **0/22** | `SM107`: **6/26** | `SM120`: **0/1**
- **Stratified by Topology**: `Attn-TP>1`: **4/33** | `Attn-DP/DEP`: **2/10** | `Helix/Other`: **0/6**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Targets whose linear weights are natively stored quantized in checkpoint (FP8/NVFP4) or remain BF16 (**43**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `mxfp8_recover.py`: recovers MXFP8 only when checkpoint BF16 weights match bit-exact dequantization of E4M3 x UE8M0; otherwise retains BF16.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` targets (`tp2`, `tp4`, `tp8`, `dep`, `tp2ctx`, `dep2ctx`) | Decode MXFP8 GEMV/GEMM (`M <= 48` & `> 32` pinned CuTe DSL / `>= 8192` cuBLASLt) | `ops/mxfp8_recover.py` (bit-exact BF16 -> MXFP8 weight recovery at load time) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | DSpark drafter decode `M <= 8` (`DRAFTER_MXFP8`, `DHEAD_MX8`, `DRAFT_HEAD_NVFP4`) | `drafter_mxfp8.py`, `dspark_draft_head.py`, `dspark_draft_head_fp4.py` |
