<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Add + RMSNorm + Quantization & Token-Major Gated Norm

Fuses residual add + RMSNorm/Gemma-RMSNorm with NVFP4/MXFP8 quantization, or evaluates KDA/GDN gated RMSNorm directly on `[tokens, heads, N]` without transposing.

## Eligibility & Adoption Statistics

### Item 1: Fused Residual Add + RMSNorm + Quantization (`MXFP8` / `NVFP4`)

- **Governing Hardware Principle & Dimensions**: Eliminates `[M, H]` BF16 write+read between residual/RMSNorm boundary and downstream block-scaled GEMMs. (*Tracked dimensions*: `M`, `Quant Precision`, `Arch`)
- **Eligibility Condition**: Targets feeding quantized `MXFP8` (`1x32`) or `NVFP4` (`1x16`) activations from residual/norm boundaries.
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**36/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (3), `glm_moe_dsa` (4), `inkling2` (1), `kimi_k31` (4), `kimi_k3_vl` (7), `minimax_m3` (11), `qwen3_5` (1)
- **Adopted (Actually Used)**: **3/13** Models (**7/49** Targets) — **30.0%** of eligible models / **19.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 5 (2) | 5 (2) | 3 (3) | 2 (2) | 3 (3) |

- **Stratified by Architecture**: `SM100`: **0/7** | `SM103`: **1/12** | `SM107`: **5/20** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `deepseek_v41` fuses inside `hc_mega_boundary` (**3**); Remaining targets run `m3_mc_allreduce_norm` / `AttnRes+MXFP8` or separate `catalog/norm` + `fp4_quantize`/`mxfp8_quantize` (**26**)

### Item 2: Token-Major Gated RMSNorm (`[tokens, heads, N]` without Transpose)

- **Governing Hardware Principle & Dimensions**: Evaluates gated RMSNorm directly on `[M, heads, D]` KDA/GDN outputs, eliminating transpose and scratch copies across all `M`. (*Tracked dimensions*: `M`, `Linear Attn (KDA / GDN)`)
- **Eligibility Condition**: Hybrid linear-attention models (`kda` or `gdn`) applying per-head gated RMSNorm (`kimi_k31`, `kimi_k3_vl`, `glm5_next`, `qwen3_5`, `qwen4_exp`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**21/49** Targets)
  - *Eligible breakdown*: `glm5_next` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**11/49** Targets) — **80.0%** of eligible models / **52.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (4) | 11 (4) | 11 (4) | 11 (4) | 11 (4) |

- **Stratified by Architecture**: `SM100`: **5/10** | `SM103`: **7/8** | `SM107`: **7/12** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `kimi_k3_vl` & `glm5_next` NVFP4: fold gated norm into KDA verify/decode kernels or run FLA `RMSNormGated` (**10**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Removes `[M, H]` Norm-to-Quant & Transpose Passes**: Fusing `Add+RMSNorm+Quant` writes `128x4`/`R128c4`/`LINEAR` scales directly without storing BF16; token-major gated norm avoids `[heads, T, D]` transposes.
- **Limitations, Resource Costs & Prerequisites**:
  - **Inline PTX Bit-Parity & Scale Format Binding**: Requires exact `rcp.approx.ftz`/`cvt` bit parity with `fp4_quantize`/`mxfp8_quantize` and commits to Dense vs. MoE scale layout inside the norm kernel.
- **Composable With**: `Epilogue Pre-Quant` (`_nvfp4_triton`, `rubin_mxfp8_epilogue`), `Runtime Activation Swizzle` (`128x4`/`R128c4`) or `LINEAR` MoE scale, `PDL Early Trigger`, `Fused KDA/GDN Recurrence`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same boundary): `W4A16/W8A16` (below `M=33` in `qwen3_5` keeps BF16), `Sandwich Forward` (`split_acc` folds norm into GEMV), standalone `catalog/norm` + `catalog/quantization`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep2ctx`) | Decode `M <= 48` (`spAddNormq`); Context `M >= 1024` (`_NORMQ_MIN_ROWS=1024`, `_C1_MIN_ROWS=12288`) | `spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Post-norm NVFP4 `M in [33, 112]` or `M >= 129`; GDN gated norm `M=1` & `5..32` | `gemma_add_rmsnorm_nvfp4.py`, `gdn_decode_t1_gated_norm.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency`, `sm_103__tep4` | `ll`: pre-MoE norm+FP4 `M <= 24`; `tep4`: `_LARGE_T_MIN_ROWS >= 65` & `WARP_ROW >= 256` | `pre_moe_fp4_linear.py`, `cute_dsl_qkv_a_rmsnorm_q8.py` (`<= 64`) |
| `kimi_k31` / `glm5_next` | `kimi_k31` (all 7), `glm_5_3_flash_fp8__sm_10x__tp4` | All KDA prefill/decode tokens (`[tokens, heads, N]`) | `rms_norm_gated_token_major.py` |
