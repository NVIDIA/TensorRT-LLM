<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swizzled `R128c4` UE8M0 & `128x4` NVFP4 Scale Layouts

Separately tracks **weight load-time scale swizzling** (`128x4` / K-major / `32x4x4` atoms) and **runtime activation scale swizzling** (`R128c4` UE8M0 for MXFP8, `128x4` E4M3 for NVFP4), because nearly all checkpoints swizzle weights at load time while routed MoE kernels deliberately require `LINEAR` (non-swizzled) activation scales.

## Eligibility & Adoption Statistics

### Item 1: Weight Load-Time Block-Scale Swizzle (`128x4` / K-major / `32x4x4` atoms)

- **Eligibility Condition**: Targets using block-scaled NVFP4 (`1x16`), MXFP4 (`1x32`), or MXFP8 (`1x32`) weights (excludes the 2 pure `1x128` Block-FP8 targets `glm5_next/fp8_tp4` and `qwen4_exp/fp8`).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (3 NVFP4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (1 NVFP4)
- **Adopted Explicitly in `modeling_v2`**: **11/13** Models (**35/49** Targets) — **84.6%** of eligible models / **74.5%** of eligible targets
  - *(The remaining 12 eligible targets — `glm5_next/sm_100__default*` [2], `glm_moe_dsa` [4], and `mistral_large4` [6] — rely on shared `_torch/modules/linear.Linear` and `_torch/moe` `post_load_weights` to swizzle weight scales internally, with `glm_moe_dsa/sm_103__tep4` additionally packing `moe_fc1_kblock`.)*

### Item 2: Runtime Activation Block-Scale Swizzle (`R128c4` UE8M0 / `128x4` NVFP4)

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

## Target Adoption & Active Shape Ranges

| Family | Target | Weight Swizzle | Activation Swizzle & Shape Range | Implementation & Notes |
|---|---|---|---|---|
| `beam` | `full_model_nvfp4__sm_103__tp4` | Yes (`128x4`) | Dense/expert FP4 quantization steps | `block_scale_interleave` + `catalog/quantization/fp4_quantize` (`is_sf_swizzled_layout=True`) |
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Yes (`128x4`) | Dense & shared MLPs (`1..32768`); routed MoE uses `_SF_LINEAR=False` | `fp4_quantize(..., _SF_SWIZZLED=True)` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Yes (`mxfp8` + NVFP4) | Dense CSA2 MXFP8 linear layers (`q/kv/o`) | `mxfp8_swizzled_scales`, `csa2_rms_norm_mxfp8.py`, `nvfp4_fp8_quantize.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | Yes (`swizzle_sf`) | NVFP4 dense/MoE step paths (`csrc/kernels/nvfp4_q.cuh`) | CUTLASS SM100 K-major swizzled scales |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Engine + `moe_fc1_kblock` | Prefill MXF8 dense projections (`1x32` UE8M0) | `cute_dsl_projection_mxf8.py`, `self_attn_prefill_act_quant_mxf8.py` |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | Yes (`128x4`) | None (MoE activation uses `mxfp8_quantize(..., False)` `LINEAR`) | `csrc/swizzleBlockScales.cu` (weights only) |
| `inkling2` | `inkling_2_small_nvfp4__sm_103__tep4` | Yes (`128x4`) | Dense/MXFP8 linear steps | `swizzle_block_scales` + `mxfp8_quantize` (`swizzled=True`) |
| `kimi_k31` | `sm_107` (`dep16`, `tep8`, `helix8`, `nvfp4_default`); `sm_103` (`dep`, `tep`, `mxfp4_default`) | Yes (all 7 targets) | `sm_107` 4 targets: MXFP8 dense/epilogue `R128c4` (NVFP4 MoE uses `LINEAR`); `sm_103`: BF16 dense + `LINEAR` MoE | `rubin_mxfp8_epilogue.py`, `rubin_mxfp8_linear.py`, `mxfp4_expert_pack.py` |
| `kimi_k3_vl` | `sm_100` (2), `sm_107` (`dep16`, `helix8*`, `helix16`, `tp1`) | Yes (all 7: `32x4x4` / `128x4`) | 6 gen targets: `R128c4` MXFP8 low-M & `EPI_NVFP4` (`moe.py` uses `LINEAR`) | `k3_fp8w_lowm_mxfp8.py`, `k3_latent_fp8_gemm.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | Yes (all 11) | Decode `M <= 48` (`m3_mx_gemv`), context `>= 1024` (`pad128` swizzled MXFP8 SF) | `m3_mx_gemv_kernel.py`, `ctxBoundaryNormQuantSm107.cu`, `dep2ctx/modeling.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Yes (`128x4`) | `M in [33, 112]` & `M >= 129`, `SwiGLU >= 41` (`128x4` swizzled NVFP4) | `_nvfp4_recipes.py`, `_gemma_add_rmsnorm_nvfp4.py`, `nvfp4_gate_up_swiglu_nvfp4.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | Yes (`128x4` FC1) | None (routed MoE uses `fp4_quantize(..., False)` `LINEAR`) | `weights.py` (expert scale swizzle only) |
