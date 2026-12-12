<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused `gate|up` + SwiGLU/SiTU (+ Quantization)

Merges dense MLP or MoE shared-expert `gate_up_proj` GEMM with gated SiLU/SiTU activation (and optional NVFP4/MXFP8 output quantization) in a single kernel launch.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All models with gated MLPs (`SwiGLU` / `SwiGLU-OAI` / `SiTU`) in dense layers or shared experts.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**5/49** Targets) — **30.8%** of eligible models / **10.2%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4`, `kimi_k3_nvfp4__sm_107__helix16` | Decode `B <= 32` (`splitk_situ`) & `B = 64` (`splitk_situ64`), `M <= 8` (`k3_ctm_gemv_swiglu`) | `ull/splitk_situ.py`, `ull/splitk_situ64.py`, `k3_ctm_gemv_swiglu.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Dense/shared decode (`M <= 64`) & prefill (`M = 65..8192`) | `cute_dsl_shared_gate_up_swiglu.py`, `cute_dsl_shared_up_swiglu_mxf8.py`, `cute_dsl_dense_up_swiglu_mxf8.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Dense MLP `M >= 41` (`_SWIGLU_EPILOGUE_MIN_ROWS=41`, non-tuning) | `nvfp4_gate_up_swiglu_nvfp4.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | DSpark drafter MLP `M = 14` rows (`7` draft x `batch 2`, `DRAFT_MLP_MXFP8_14_ROWS`) | `dspark_draft_mlp.py` |
