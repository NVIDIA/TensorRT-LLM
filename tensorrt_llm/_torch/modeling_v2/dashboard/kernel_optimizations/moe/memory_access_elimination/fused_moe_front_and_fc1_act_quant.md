<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused MoE Front & FC1 Gather + Grouped GEMM + Activation + Quant

Fuses MoE latent projection + routing + shared `gate_up` (`moe_front`) or FC1 token gather + grouped GEMM + SwiGLU/SiTU + NVFP4/MXFP8 requantization into single kernels.

## Eligibility & Adoption Statistics

### Item 1: Fused MoE Front (`moe_front`: `[router; latent_down]` + AG + Routing + Shared `gate_up + SiTU`)

- **Eligibility Condition**: Latent MoE models with a shared expert (`latent_moe` & `shared_exp`: `kimi_k31`, `kimi_k3_vl`).
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**14/49** Targets) — `kimi_k31` (7), `kimi_k3_vl` (7)
- **Adopted (Actually Used)**: **2/13** Models (**8/49** Targets) — **100.0%** of eligible models / **57.1%** of eligible targets (`kimi_k31` `sm_103__tep`/`tep8` [2], `kimi_k3_vl` `sm_100` x2 + `helix8` x2 + `helix16` [5], plus `kimi_k31/helix8` route/shared ops)

### Item 2: Fused MoE FC1 (`gather + grouped GEMM + SwiGLU/SiTU + requant`)

- **Eligibility Condition**: All MoE models (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
- **Adopted (Actually Used)**: **4/13** Models (**10/49** Targets) — **33.3%** of eligible models / **20.8%** of eligible targets via standalone FC1 fusion (`kimi_k31`, `kimi_k3_vl`, `glm_moe_dsa/sm_103__tep4`, `qwen4_exp/nvfp4`; plus **6** additional DEP targets via `MEGAMOE_CUTEDSL`)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `kimi_k31_pro_nvfp4__sm_107__tep8`, `helix8` | `sm_103__tep` `moe_front` `M <= 32` (`_K31_FRONT_FOLD_MAX_ROWS=32`), `tep8` `M <= 16` (`_MOE_ULL_FRONT_MAX_M=16`); `FC1` all non-MegaMoE steps | `moe_front.py`, `rubin_ull_front.py`, `rubin_cutedsl_fc1.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `k3_moe_front` `M <= 8` (`ull/front.py` / `front_tmem` at `B=64`) | `k3_moe_front.py`, `ull/front.py`, `ull/front_tmem.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `DECODE_MAX_ROWS=64`, `PREFILL_MIN_ROWS=65..8192`, `MTP` (`<= 64`) | `moe_gather_grouped_gemm_act_fusion.py`, `moe_prefill_nvfp4_gg1.py`, `mtp_moe_gather_grouped_gemm_act_fusion.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | Prefill `M = 4096..16384` (`_CUTE_DSL_MOE_MIN/MAX_ROWS`) & `moe_fold` on `tp1` | `cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` |
