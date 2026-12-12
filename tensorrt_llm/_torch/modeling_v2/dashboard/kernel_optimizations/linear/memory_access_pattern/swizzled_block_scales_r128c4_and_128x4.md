<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swizzled `R128c4` UE8M0 & `128x4` NVFP4 Scale Layouts

Writes quantization scale factors directly in tensor-core MMA swizzled memory order (`R128c4` UE8M0, `128x4` NVFP4, replicated K32, or transposed 1x128 FP32) to avoid post-quantization scale repacking passes.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All targets consuming block-scaled FP8/MXFP8/NVFP4 linear/MoE operands.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**20/49** Targets) — **46.2%** of eligible models / **40.8%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | All MXFP8 epilogue steps (`R128c4` UE8M0 scales) | `rubin_mxfp8_epilogue.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M in [33, 112]` & `M >= 129`, `SwiGLU >= 41` (`128x4` swizzled NVFP4) | `_gemma_add_rmsnorm_nvfp4.py`, `nvfp4_gate_up_swiglu_nvfp4.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | Decode `M<=48` (`m3_mx_gemv`), context `>=1024` (`pad128` swizzled MXFP8 SF) | `m3_mx_gemv_kernel.py`, `ctxBoundaryNormQuantSm107.cu`, `dep2ctx/modeling.py` |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_107` FP8 block-scale) | Decode & prefill FP8 projections (`K128` quant + replicated `K32` UE8M0) | `cute_dsl_fp8_block_scale_linear.py`, `fp8_quantize_1x128_packed_ue8m0.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Prefill MXF8 projections (`1x32` UE8M0 scales) | `cute_dsl_projection_mxf8.py`, `self_attn_prefill_act_quant_mxf8.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | All dynamic 1x128 FP8 steps (`transposed` FP32 scales) | `ops/quantization/fp8_quantize_1x128.py` |
