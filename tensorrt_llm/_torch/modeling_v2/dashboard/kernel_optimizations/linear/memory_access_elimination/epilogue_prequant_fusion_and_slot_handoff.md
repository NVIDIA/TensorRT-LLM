<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Epilogue Pre-Quantization Fusion & `m3_prequant.SLOT` Handoff

Outputs FP8/MXFP8/NVFP4 quantized operands directly from upstream norms, activations, or GEMMs, eliminating separate BF16->quantize HBM round-trips.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Targets with FP8/MXFP8/NVFP4 linear or MoE input quantization (`mxfp8_lin` or `fp8_lin` or `nvfp4_lin` or `nvfp4_moe`).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **7/13** Models (**27/49** Targets) — **53.8%** of eligible models / **55.1%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) & `m3_*` | Decode `M <= 48` (`m3_mx_gemv`, `spAddNormq`), `dep` `M <= 32` (`norm_mxfp8` / `shared_mxfp8` / `merge_mxfp8`) | `m3_prequant.SLOT` registers MXFP8 pair under BF16 tensor; downstream `_linear` pops it |
| `minimax_m3` | `m3_1_flash_*` (`tp2ctx`, `dep2ctx`, `tp2`, `tp8`) | Context `M >= 1024` (`_NORMQ_MIN_ROWS=1024`), graphed `M >= 12288` (`_C1_MIN_ROWS=12288`) | `ctxBoundaryNormQuantSm107.cu`, `ctxResidualRmsNormMxfp8Sm103.cu`, `_combine_mxfp8_sink` |
| `kimi_k31` | `dep16`, `tep8`, `helix8` | Decode/verify rows (`M <= 32`/`224`), `KDA` `o_proj` `>= 3` requests (`_KDA_O_MX_MIN_REQUESTS=3`) | `rubin_mxfp8_epilogue.py`, `rubin_situ_and_mul_mxfp8.py`, `rubin_latent_fp8_gemm.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (5) targets | Decode `M <= 16` (`_Q_FUSED_MAX_TOKENS`) / `<= 64` | `k3_latent_fp8_gemm.py` (`EPI_NVFP4`), `mxfp8_fp8_out_gemm.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Post-norm NVFP4 `M in [33, 112]` or `M >= 129`; SwiGLU+NVFP4 `M >= 41` | `gemma_add_rmsnorm_nvfp4.py`, `nvfp4_gate_up_swiglu_nvfp4.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Decode `> SMALL_M_ROWS`; context `M >= FFN_QUANT_MIN_ROWS` / `FP8_1X128_MIN_ROWS` | `csa2_rms_norm_mxfp8.py`, `nvfp4_fp8_quantize.py` (dual NVFP4+MXFP8 pass) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | Decode `M <= 64` | `cute_dsl_fused_fp8_block_scale_linear.py`, `_fused_fp8_quant_gemv.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | MoE hyper-connection `M >= 1` | `qwen4_exp_hc_up_gate_mean_fp4__moe.py` |
