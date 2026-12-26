<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused MoE Front & FC1 Gather + Grouped GEMM + Activation + Quant

Fuses MoE latent projection + routing + shared `gate_up` (`moe_front`) or FC1 token gather + grouped GEMM + SwiGLU/SiTU + NVFP4/MXFP8 requantization into single kernels.

## Eligibility & Adoption Statistics

### Item 1: Fused MoE Front (`moe_front`: `[router; latent_down]` + AG + Routing + Shared `gate_up + SiTU`)

- **Governing Hardware Principle & Dimensions**: Packs `[router; latent_down]` projections, all-gather, routing, and shared `gate_up + SiTU` ahead of expert dispatch for Latent MoE layers (`kimi_k31` / `kimi_k3_vl`). (*Tracked dimensions*: `M`, `Latent MoE Architecture`, `Arch`)
- **Eligibility Condition**: Latent MoE models with a shared expert (`latent_moe` & `shared_exp`: `kimi_k31`, `kimi_k3_vl`).
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**14/49** Targets)
  - *Eligible breakdown*: `kimi_k31` (7), `kimi_k3_vl` (7)
- **Adopted (Actually Used)**: **2/13** Models (**7/49** Targets) — **100.0%** of eligible models / **50.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 7 (2) | 1 (1) | 0 | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **2/4** | `SM103`: **1/4** | `SM107`: **4/10** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **0/5** | `TP/TEP`: **4/4** | `Helix/Ctx`: **3/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `latent_down` GEMM + `route_quant` + shared `gate_up` (`kimi_k31` other 5 targets + `kimi_k3_vl` `dep16`/`tp1`) (**7**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Capped at `M <= 32` (`_K31_FRONT_FOLD_MAX_ROWS=32` on SM103 `tep`) and `M <= 16` (`_MOE_ULL_FRONT_MAX_M=16` on SM107 `tep8`).

### Item 2: Fused MoE FC1 (`gather + grouped GEMM + SwiGLU/SiTU + requant`)

- **Governing Hardware Principle & Dimensions**: Fuses token gather, FC1 grouped GEMM, SwiGLU/SiTU, and NVFP4/MXFP8 requantization into 1 launch so unquantized intermediate `[M * topk, 2*I]` never hits HBM. (*Tracked dimensions*: `M`, `Quant Precision`, `Backend (CUTEDSL vs MegaMoE)`)
- **Eligibility Condition**: All MoE models (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**10/49** Targets) — **33.3%** of eligible models / **20.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 9 (3) | 9 (3) | 3 (2) | 1 (1) | 2 (2) |

- **Stratified by Architecture**: `SM100`: **3/12** | `SM103`: **3/22** | `SM107`: **6/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **1/17** | `TP/TEP`: **5/26** | `Helix/Ctx`: **4/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `MEGAMOE_CUTEDSL` / `FC12` single-kernel engines or stock `CUTEDSL` / TRTLLM-Gen FC1 runners (**38**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen4_exp/nvfp4`: `cute_dsl_nvfp4_gather_grouped_gemm_act_fusion` active in prefill `4096..16384`; `glm_moe_dsa/tep4` splits decode `<= 64` and prefill `65..8192`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Unquantized `[M * topk, 2I]` HBM Traffic**: Packing `[router; latent_down]` (`moe_front`) eliminates duplicate input reads; fusing `gather + FC1 + SwiGLU/SiTU + requant` keeps `[M * topk, 2I]` intermediates on chip.
- **Limitations, Resource Costs & Prerequisites**:
  - **Strict Latent/SMEM Caps & Lower Epilogue Occupancy**: `moe_front` applies only to Latent MoE (`kimi_k31`/`kimi_k3_vl`) at `M <= 16..32`; fused FC1 requant increases register pressure in the MMA epilogue.
- **Composable With**: `moe_front` composes with `Persistent Small-M MoE` / `FC1` (`M <= 16..32`); `Fused MoE FC1` composes with `W4A8 / CUTEDSL Grouped GEMM`, `Selective Row Zeroing`, `NVFP4 Scale Folding`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `moe_front` is exclusive with standalone `Fused Router+TopK+Quant` and `aux_stream Shared Expert`; `Fused MoE FC1` is exclusive with `MEGAMOE_CUTEDSL` (`FC1+FC2` single kernel) and `Persistent FC12`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `kimi_k31_pro_nvfp4__sm_107__tep8`, `helix8` | `sm_103__tep` `moe_front` `M <= 32` (`_K31_FRONT_FOLD_MAX_ROWS=32`), `tep8` `M <= 16` (`_MOE_ULL_FRONT_MAX_M=16`); `FC1` all non-MegaMoE steps | `moe_front.py`, `rubin_ull_front.py`, `rubin_cutedsl_fc1.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `k3_moe_front` `M <= 8` (`ull/front.py` / `front_tmem` at `B=64`) | `k3_moe_front.py`, `ull/front.py`, `ull/front_tmem.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `DECODE_MAX_ROWS=64`, `PREFILL_MIN_ROWS=65..8192`, `MTP` (`<= 64`) | `moe_gather_grouped_gemm_act_fusion.py`, `moe_prefill_nvfp4_gg1.py`, `mtp_moe_gather_grouped_gemm_act_fusion.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | Prefill `M = 4096..16384` (`_CUTE_DSL_MOE_MIN/MAX_ROWS`) & `moe_fold` on `tp1` | `cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` |
