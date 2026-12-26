<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swizzled `R128c4` UE8M0 & `128x4` NVFP4 Scale Layouts

Separately tracks **weight load-time scale swizzling** (`128x4` / K-major / `32x4x4` atoms) and **runtime activation scale swizzling** (`R128c4` UE8M0 for MXFP8, `128x4` E4M3 for NVFP4), because nearly all checkpoints swizzle weights at load time while routed MoE kernels deliberately require `LINEAR` (non-swizzled) activation scales.

## Eligibility & Adoption Statistics

### Item 1: Weight Load-Time Block-Scale Swizzle (`128x4` / K-major / `32x4x4` atoms)

- **Governing Hardware Principle & Dimensions**: Static load-time scale reordering matching `tcgen05` `128x4`/`32x4x4` MMA scale copies (`M`-invariant; applies wherever weights use `1x16`/`1x32` block scales). (*Tracked dimensions*: `Quant Precision`, `Arch` (`M`-invariant load-time transform))
- **Eligibility Condition**: Targets using block-scaled NVFP4 (`1x16`), MXFP4 (`1x32`), or MXFP8 (`1x32`) weights (excludes 2 pure `1x128` Block-FP8 targets `glm5_next/fp8_tp4` and `qwen4_exp/fp8`).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (3), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (1)
- **Adopted (Actually Used)**: **11/13** Models (**35/49** Targets) — **84.6%** of eligible models / **74.5%** of eligible targets

- **Stratified by Weight Precision**: `NVFP4/MXFP4`: **32/44** | `MXFP8/Dual`: **35/47** | `1x128 Block-FP8`: **0/0**
- **Stratified by Architecture**: `SM100`: **8/10** | `SM103`: **15/20** | `SM107`: **20/25** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Delegated inside `_torch/modules/linear.Linear` / `_torch/moe` `post_load_weights` (`glm5_next` defaults [2], `glm_moe_dsa` [4], `mistral_large4` [6]) (**12**)

### Item 2: Runtime Activation Block-Scale Swizzle (`R128c4` UE8M0 / `128x4` NVFP4)

- **Governing Hardware Principle & Dimensions**: Emits `128`-row swizzled scales directly for `tcgen05` dense GEMMs (`pad_up(M, 128)`), while routed MoE token-gather/AllToAll paths keep `LINEAR` scales. (*Tracked dimensions*: `M`, `Consumer Role (Dense vs MoE)`, `Precision`, `Arch`)
- **Eligibility Condition**: Targets whose dense / shared-MLP projections consume quantized MXFP8 (`1x32`) or NVFP4 (`1x16`) activations via tensor-core GEMMs/GEMVs.
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**36/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (3), `glm_moe_dsa` (4), `inkling2` (1), `kimi_k31` (4), `kimi_k3_vl` (7), `minimax_m3` (11), `qwen3_5` (1)
- **Adopted (Actually Used)**: **10/13** Models (**30/49** Targets) — **100.0%** of eligible models / **83.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 28 (8) | 28 (8) | 25 (8) | 9 (7) | 11 (8) |

- **Stratified by Consumer Role**: `Dense / Shared MLP` (targets): **30/36** | `Routed MoE Input` (targets): **0/48** (explicitly `LINEAR` across all MoE targets)
- **Stratified by Architecture**: `SM100`: **5/7** | `SM103`: **11/12** | `SM107`: **17/20** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Delegated to `modules/linear.Linear` (`glm5_next` defaults [2], `glm_moe_dsa` [3]) or context-only BF16 (`kimi_k3_vl/tp1` [1]); routed MoE paths across 48/49 targets, `gpt_oss`, and `qwen4_exp/nvfp4` explicitly pass `swizzled=False` (`LINEAR` scales) (**6**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `128x4` swizzle pads rows to multiples of 128 (`pad_up(rows, 128)`), inflating decode scale bytes and coupling rows across 128-row tiles vs. per-token `LINEAR` indexing in MoE gather/AllToAll.
  - Dense BF16 / `1x128` DeepGEMM FP8 targets (`kimi_k31/sm_103` [3], `mistral_large4/sm_103` [3], `glm5_next/fp8` [1], `qwen4_exp/fp8` [1]) and low-M `W4A16/W8A16` routes (`qwen3_5 <=32`) do not produce MXFP8/NVFP4 activation scales.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hardware MMA Scale Atom Alignment**: Storing scales in `128x4` / `R128c4` / `32x4x4` layout matches `tcgen05.cp` bulk scale loads directly into TMEM, avoiding per-tile runtime scale transpose/scatter.
- **Limitations, Resource Costs & Prerequisites**:
  - **128-Row Padding Amplification & Gather Incompatibility**: Padding rows to multiples of 128 (`pad_up(M, 128)`) inflates decode scale memory at `M = 1..32` and couples rows across 128-row tiles—making it incompatible with per-token routed MoE gather/AllToAll (`LINEAR` required).
- **Composable With**: `Weight Scale Swizzle` composes with every NVFP4/MXFP4/MXFP8 Linear & MoE kernel; `Runtime Activation Swizzle` composes with `tcgen05` Dense/Shared GEMV, `Swap-AB`, `Epilogue Pre-Quant`, and `Persistent` GEMMs
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same tensor): `LINEAR` scales (mandatory across `48/49` Routed MoE activation paths) and `1x128` FP32/UE8M0 scales (`DeepGEMM`); `W4A16/W8A16` / `BF16` paths emit no activation scales.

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
