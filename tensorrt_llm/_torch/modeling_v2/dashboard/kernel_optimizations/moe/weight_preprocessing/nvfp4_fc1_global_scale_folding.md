<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load-Time NVFP4 FC1 Global Scale Folding

Merges separate `w1` (gate) and `w3` (up) NVFP4 global weight scales into a single unified FC1 scale factor once at load time, simplifying grouped-GEMM scale lookups at runtime.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Merges separate `w1` (gate) and `w3` (up) NVFP4 global scales into one unified FC1 scalar at load time (`M`-invariant). (*Tracked dimensions*: `Quant Precision (NVFP4)` (`M`-invariant load-time transform))
- **Eligibility Condition**: MoE models with NVFP4 routed experts (`nvfp4_moe`).
- **Eligible (Architecture / Config Conditions)**: **11/13** Models (**40/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (3), `glm_moe_dsa` (4), `inkling2` (1), `kimi_k31` (4), `kimi_k3_vl` (5), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (1)
- **Adopted (Actually Used)**: **3/13** Models (**13/49** Targets) — **27.3%** of eligible models / **32.5%** of eligible targets

- **Stratified by Architecture**: `SM100`: **1/6** | `SM103`: **4/16** | `SM107`: **10/24** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Checked/harmonized inside engine `fp4_block_scale_moe_runner` / `weights.py` (`deepseek_v3`, `beam`, `glm_moe_dsa`, `mistral_large4`, `minimax_m3` M3, `qwen4_exp`, etc.) (**27**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Single Unified Scale Multiply in FC1 MMA**: Folding separate `w1` (gate) and `w3` (up) global scales at load eliminates per-half scale lookups/rescaling inside FC1 kernels.
- **Limitations, Resource Costs & Prerequisites**:
  - **Dynamic-Range Compression Risk**: Assumes `w1` and `w3` global scales are compatible without losing precision when unified onto a single exponent/scale.
- **Composable With**: All `NVFP4` MoE runners (`fp4_block_scale_moe_runner`, `MEGAMOE_CUTEDSL`, `Fused MoE FC1`, `Persistent FC12`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: applies strictly to `NVFP4` experts (irrelevant to `MXFP4` / `FP8` experts).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | All routed NVFP4 MoE calls (`M = 1..8192+`) | `ops/moe/nvfp4_fc1_scale_fold.py` (`load_weights`) |
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` targets | All compressed-tensors NVFP4 routed expert calls | `m31_packed_nvfp4_experts.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8`, `default` | All NVFP4 routed expert calls | `weights.py` (`fc1` scale harmonization) |
