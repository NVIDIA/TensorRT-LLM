<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused MoE Front & FC1 Gather + Grouped GEMM + Activation + Quant

Fuses MoE latent projection + routing + shared `gate_up` (`moe_front`) or FC1 token gather + grouped GEMM + SwiGLU/SiTU + NVFP4/MXFP8 requantization into single kernels.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All MoE models (`moe`; `moe_front` specifically requires `latent_moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**10/49** Targets) — **33.3%** of eligible models / **20.8%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `kimi_k31_pro_nvfp4__sm_107__tep8`, `helix8` | `sm_103__tep` `moe_front` `M <= 32` (`_K31_FRONT_FOLD_MAX_ROWS=32`), `tep8` `M <= 16` (`_MOE_ULL_FRONT_MAX_M=16`); `FC1` all non-MegaMoE steps | `moe_front.py`, `rubin_ull_front.py`, `rubin_cutedsl_fc1.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `k3_moe_front` `M <= 8` (`ull/front.py` / `front_tmem` at `B=64`) | `k3_moe_front.py`, `ull/front.py`, `ull/front_tmem.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `DECODE_MAX_ROWS=64`, `PREFILL_MIN_ROWS=65..8192`, `MTP` (`<= 64`) | `moe_gather_grouped_gemm_act_fusion.py`, `moe_prefill_nvfp4_gg1.py`, `mtp_moe_gather_grouped_gemm_act_fusion.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | Prefill `M = 4096..16384` (`_CUTE_DSL_MOE_MIN/MAX_ROWS`) & `moe_fold` on `tp1` | `cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` |
