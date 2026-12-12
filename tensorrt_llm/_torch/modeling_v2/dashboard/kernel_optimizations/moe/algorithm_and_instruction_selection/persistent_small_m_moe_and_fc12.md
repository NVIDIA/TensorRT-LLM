<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Persistent Small-M MoE & Fused FC12 Kernels

Executes small-batch MoE (`FC1 + activation + FC2`, and often routing, shared expert, and combine) inside a single persistent weight-streaming CuTe DSL or CUDA launch without writing intermediate activations to HBM.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All MoE decode targets on SM100/103/107 (`moe` & `has_decode` & `!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**21/49** Targets) — **50.0%** of eligible models / **47.7%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_103`/`107` TP) | `M = 1..8` (`MOE_ENGINE_MAX_TOKENS=8`), `M = 9..13` (`MOE16_ENGINE` on `tp4` & `m3_sm103_tp4`), `tp4c1` `M = 8` | `m3_moe_engine.py`, `m3_moe16_engine.py`, `tp4c1/sht4-n48`, `local_moe/` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8`, `tep8`, `default` | Generation decode/verify steps (`FC12` grouped NVFP4) | `rubin_fc12.py` / `rubin_fc12_kernel.py` (FC1 + SiTU + FC2 in one SM107 kernel) |
| `kimi_k3_vl` | `sm_100` (`tp16_moetp16ep1`, `tp16_moetp4ep4`) & `sm_107` (`helix8*`, `helix16`) | `M <= 2` (`k3_moe_m1`/`m2`), `M <= 8..64` (`k3_moe_kernel` / `ull/experts_rubin64`), `FC12` generation | `k3_moe_kernel.py`, `fc12_kernel.py`, `ull/experts_rubin.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `M <= 4` (`decodeMoe.cu`); `nvfp4_tp4`: `M <= 4`, `9..16` (`moe_fp4.cu` in `step.cpp`) | `decode_moe.py`, `csrc/kernels/moe_fp4.cu` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `sm_107__low_latency` | `tp8` small-M decode (`routed_moe`), `ll` MTP layer (`M <= 8`) | `routed_moe/kernel.py`, `glmLowMBf16Moe.cu` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode `M <= 8` (`_MOE_TPB_MAX_ROWS=8`, shared `5..8`) | `moe_tpb_decode__decode.py` (4/8-CTA cluster over 128-row blocks) |
