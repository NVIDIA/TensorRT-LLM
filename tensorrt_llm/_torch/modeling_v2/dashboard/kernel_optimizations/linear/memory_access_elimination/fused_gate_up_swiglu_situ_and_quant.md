<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused `gate|up` + SwiGLU/SiTU (+ Quantization)

Merges dense MLP or MoE shared-expert `gate_up_proj` GEMM with gated SiLU/SiTU activation (and optional NVFP4/MXFP8 output quantization) in a single kernel launch.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Eliminates `[M, 2I]` intermediate HBM write+read and extra activation launch; bandwidth savings scale linearly with `M * 2I` (e.g., `2I = 34816` in `qwen3_5` vs. Split-K launch reduction at `M <= 64`). (*Tracked dimensions*: `M`, `N (2 x Intermediate Width)`, `Arch`)
- **Eligibility Condition**: All models with gated MLPs (`SwiGLU` / `SwiGLU-OAI` / `SiTU`) in dense layers or shared experts.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**5/49** Targets) — **30.8%** of eligible models / **10.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 3 (2) | 4 (3) | 4 (3) | 2 (2) | 2 (2) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 0 | 3 (2) | 2 (2) |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **1/22** | `SM107`: **2/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `gate_up` GEMM + `SiLU/SiTU` activation kernel (or folded SwiGLU inside *down_proj* prologue in `k3_ctm_gemv_swiglu` / `m3_mx_gemv`) (**44**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen3_5`: `_SWIGLU_EPILOGUE_MIN_ROWS = 41` (non-tuning); `M <= 40` stays on W4A16 GEMV/Marlin without activation quantization.
  - `minimax_m3_1/tp2`: `dspark_draft_mlp` targets `ROWS = (14,)` only (above 8-pass in-kernel quant limit, requiring 78 MB/layer interleaved MXFP8 weight copy).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Wide `[M, 2I]` HBM Round-Trip**: Keeping `gate` and `up` products in registers/SMEM removes massive `[M, 2*17408]` BF16 writes + reads + re-quantization in prefill (`M >= 41`/`65`) and cuts 1 launch + dependency hop in decode (`M <= 64`).
- **Limitations, Resource Costs & Prerequisites**:
  - **Row-Interleaved Weight Constraint & Tile Floor**: Requires load-time interleaving of `gate` and `up` weights matching accumulator lane pairs; W4A4 epilogue fusion (`qwen3_5`) loses to W4A16 Marlin below `M=41`, and `dspark_draft_mlp` (`M=14`) costs an extra `78 MB/layer` interleaved copy.
- **Composable With**: `Epilogue Pre-Quant` (`nvfp4_gate_up_swiglu_nvfp4`, `cute_dsl_dense_up_swiglu_mxf8`), `BF16 Split-K` (`splitk_situ`), `Inline PTX Quant`, `Runtime Activation Swizzle`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same MLP stage): `Separate gate_up + flashinfer_silu_and_mul`, `W4A16 Marlin` (`M <= 40` in `qwen3_5`), `SwiGLU-in-down_proj-Prologue` (`k3_ctm_gemv_swiglu`, `m3_mx_gemv` prologue).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4`, `kimi_k3_nvfp4__sm_107__helix16` | Decode `B <= 32` (`splitk_situ`) & `B = 64` (`splitk_situ64`), `M <= 8` (`k3_ctm_gemv_swiglu`) | `ull/splitk_situ.py`, `ull/splitk_situ64.py`, `k3_ctm_gemv_swiglu.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Dense/shared decode (`M <= 64`) & prefill (`M = 65..8192`) | `cute_dsl_shared_gate_up_swiglu.py`, `cute_dsl_shared_up_swiglu_mxf8.py`, `cute_dsl_dense_up_swiglu_mxf8.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Dense MLP `M >= 41` (`_SWIGLU_EPILOGUE_MIN_ROWS=41`, non-tuning) | `nvfp4_gate_up_swiglu_nvfp4.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | DSpark drafter MLP `M = 14` rows (`7` draft x `batch 2`, `DRAFT_MLP_MXFP8_14_ROWS`) | `dspark_draft_mlp.py` |
