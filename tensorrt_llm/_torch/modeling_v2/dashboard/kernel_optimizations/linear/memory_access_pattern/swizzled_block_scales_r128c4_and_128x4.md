<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swizzled `R128c4` UE8M0 & `128x4` NVFP4 Activation Scale Layouts

Writes runtime activation quantization scale factors directly in tensor-core MMA swizzled memory order (`R128c4` UE8M0 for MXFP8, `128x4` E4M3 for NVFP4, or replicated `K32` UE8M0 for FP8) to avoid post-quantization scale repacking passes before dense/shared-expert GEMMs.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Targets whose dense / shared-MLP projections consume quantized MXFP8 (`1x32`) or NVFP4 (`1x16`) activations via tensor-core GEMMs/GEMVs (excludes pure BF16 dense targets, `1x128` DeepGEMM FP8 targets using FP32 scales, and targets whose only quantized activations feed `LINEAR`-scale routed MoE).
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**36/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (3 NVFP4 targets), `glm_moe_dsa` (4), `inkling2` (1), `kimi_k31` (4 NVFP4 targets), `kimi_k3_vl` (7), `minimax_m3` (11), `qwen3_5` (1) *(plus `mistral_large4` `sm_107` 3 targets using replicated `K32` UE8M0 for `FP8 x FP8`)*
- **Adopted (Actually Used)**: **10/13** Models (**30/49** Targets) — **100.0%** of eligible models / **83.3%** of eligible targets

### Why Remaining Targets / Paths Do Not Use Swizzled Activation Scales

1. **Routed MoE kernels contractually require `LINEAR` (row-major) activation scales**:
   - `128x4` swizzle forces 128-row padding (`pad_up(rows, 128)`), inflating scale memory at decode `M=1..32`, and binds scales to 128-row tiles that cannot be directly indexed during MoE token gather/dispatch/NVLink AllToAll.
   - Consequently, `deepseek_v3` (routed MoE), `gpt_oss` (`mxfp8_quantize(..., False)`), `qwen4_exp/nvfp4` (`fp4_quantize(..., False)`), `mistral_large4` (`_NVFP4_SF_LINEAR`), `glm_moe_dsa` (`cute_dsl_moe_quantize_nvfp4`, `pre_moe_fp4_linear`), `kimi_k31` (`noaux_tc_mxfp8_quant(..., False)` & NVFP4 MoE), and `kimi_k3_vl` (`moe.py` `mxfp8_quantize(..., False)`) deliberately emit `LINEAR` activation scales for MoE.
2. **Dense linear layers run BF16 or `1x128` DeepGEMM FP8 (not MXFP8/NVFP4)**:
   - `kimi_k31/sm_103` (`dep`, `tep`, `mxfp4_default`), `mistral_large4/sm_103`, `glm5_next/fp8_tp4`, and `qwen4_exp/fp8` run BF16 or `1x128` Block-FP8 (FP32 scales) on dense projections.
3. **Low-M weight-streaming GEMVs (`W4A16` / `W8A16` / `BF16 x FP8`) skip activation quantization**:
   - `qwen3_5` (`M <= 32/64`), `qwen4_exp/nvfp4` (`M <= 8/16`), and `kimi_k3_vl` (`M <= 8`) keep decode activations in BF16.
*(Note: Weight load-time `128x4` / K-major scale swizzling is separate and adopted across nearly all block-scaled NVFP4/MXFP4/MXFP8 checkpoints.)*

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `beam` | `full_model_nvfp4__sm_103__tp4` | Dense/expert FP4 quantization steps | `catalog/quantization/fp4_quantize` (`is_sf_swizzled_layout=True`) |
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Dense & shared-expert MLPs (`1..32768`); routed MoE uses `_SF_LINEAR=False` | `fp4_quantize(..., _SF_SWIZZLED=True)` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Dense CSA2 MXFP8 linear layers (`q/kv/o`) | `csa2_rms_norm_mxfp8.py`, `nvfp4_fp8_quantize.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 dense/MoE step paths (`csrc/kernels/nvfp4_q.cuh`) | Native CUTLASS SM100 K-major swizzled scales |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Prefill MXF8 dense projections (`1x32` UE8M0) | `cute_dsl_projection_mxf8.py`, `self_attn_prefill_act_quant_mxf8.py` |
| `inkling2` | `inkling_2_small_nvfp4__sm_103__tep4` | Dense/MXFP8 linear steps | `mxfp8_quantize` (`swizzled=True`) + `128x4` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8`, `sm_10x__default` | MXFP8 dense projections & epilogues (`R128c4` UE8M0; routed MoE uses `LINEAR`) | `rubin_mxfp8_epilogue.py`, `rubin_mxfp8_linear.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1`, `moetp4ep4`, `sm_107` (`dep16`, `helix8*`, `helix16`) | Latent MoE / `R128c4` MXFP8 low-M & `EPI_NVFP4` steps (`moe.py` uses `LINEAR`) | `k3_fp8w_lowm_mxfp8.py`, `k3_latent_fp8_gemm.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | Decode `M <= 48` (`m3_mx_gemv`), context `>= 1024` (`pad128` swizzled MXFP8 SF) | `m3_mx_gemv_kernel.py`, `ctxBoundaryNormQuantSm107.cu`, `dep2ctx/modeling.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M in [33, 112]` & `M >= 129`, `SwiGLU >= 41` (`128x4` swizzled NVFP4) | `_gemma_add_rmsnorm_nvfp4.py`, `nvfp4_gate_up_swiglu_nvfp4.py` |
