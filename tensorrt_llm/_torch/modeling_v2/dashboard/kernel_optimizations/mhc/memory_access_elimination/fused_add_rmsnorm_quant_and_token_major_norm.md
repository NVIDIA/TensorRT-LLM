<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Add + RMSNorm + Quantization & Token-Major Gated Norm

Fuses residual add + RMSNorm/Gemma-RMSNorm with NVFP4/MXFP8 quantization, or evaluates KDA/GDN gated RMSNorm directly on `[tokens, heads, N]` without transposing.

## Eligibility & Adoption Statistics

### Item 1: Fused Residual Add + RMSNorm + Quantization (`MXFP8` / `NVFP4`)

- **Eligibility Condition**: Targets feeding quantized `MXFP8` (`1x32`) or `NVFP4` (`1x16`) activations from residual/norm boundaries.
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**36/49** Targets)
- **Adopted (Actually Used)**: **3/13** Models (**6/49** Targets) — **30.0%** of eligible models / **16.7%** of eligible targets (`minimax_m3` [`m3_1` `tp2`/`tp4`/`tp8`/`dep2ctx`], `qwen3_5`, `glm_moe_dsa/low_latency`; plus `deepseek_v41` / `qwen4_exp` via mHC boundary fusion)

### Item 2: Token-Major Gated RMSNorm (`[tokens, heads, N]` without Transpose)

- **Eligibility Condition**: Hybrid linear-attention models (`kda` or `gdn`) applying per-head gated RMSNorm (`kimi_k31`, `kimi_k3_vl`, `glm5_next`, `qwen3_5`, `qwen4_exp`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**21/49** Targets) — `glm5_next` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**11/49** Targets) — **80.0%** of eligible models / **52.4%** of eligible targets (`kimi_k31` 7, `glm5_next/fp8_tp4` 1, `qwen3_5` 1, `qwen4_exp` 2)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep2ctx`) | Decode `M <= 48` (`spAddNormq`); Context `M >= 1024` (`_NORMQ_MIN_ROWS=1024`, `_C1_MIN_ROWS=12288`) | `spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Post-norm NVFP4 `M in [33, 112]` or `M >= 129`; GDN gated norm `M=1` & `5..32` | `gemma_add_rmsnorm_nvfp4.py`, `gdn_decode_t1_gated_norm.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency`, `sm_103__tep4` | `ll`: pre-MoE norm+FP4 `M <= 24`; `tep4`: `_LARGE_T_MIN_ROWS >= 65` & `WARP_ROW >= 256` | `pre_moe_fp4_linear.py`, `cute_dsl_qkv_a_rmsnorm_q8.py` (`<= 64`) |
| `kimi_k31` / `glm5_next` | `kimi_k31` (all 7), `glm_5_3_flash_fp8__sm_10x__tp4` | All KDA prefill/decode tokens (`[tokens, heads, N]`) | `rms_norm_gated_token_major.py` |
