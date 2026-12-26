<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Persistent Small-M MoE & Fused FC12 Kernels

Executes small-batch MoE (`FC1 + activation + FC2`, and often routing, shared expert, and combine) inside a single persistent weight-streaming CuTe DSL or CUDA launch without writing intermediate activations to HBM.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Holds intermediate `[M, I]` expert activations inside SMEM/TMEM (`M <= 8..16` or `<= 64` for FC12) while streaming expert weights once across FC1+Act+FC2. (*Tracked dimensions*: `M`, `Weight Streaming (TP/EP)`, `Arch`)
- **Eligibility Condition**: All MoE decode targets on SM100/103/107 (`moe` & `has_decode` & `!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**21/49** Targets) — **50.0%** of eligible models / **47.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 21 (6) | 12 (5) | 9 (3) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **6/12** | `SM103`: **7/21** | `SM107`: **14/23** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **2/15** | `TP/TEP`: **15/25** | `Helix/Ctx`: **4/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `MEGAMOE_CUTEDSL` DEP targets (`deepseek_v41/dep`, `kimi_k31` dep x2, `kimi_k3_vl/dep16`, `glm_moe_dsa/ht`, `minimax_m3_1/dep`) (**6**); Stock TRTLLM-Gen / `CUTEDSL` grouped MoE runners (`beam`, `deepseek_v3`, `gpt_oss`, `inkling2`, `mistral_large4`, `glm_moe_dsa/tep4`, `kimi_k31/sm_103` defaults, etc.) (**17**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3`: `m3_moe_engine` runs `M <= 8`; `m3_moe16_engine` extends to `M = 9..13` on `tp4` / `sm_103_tp4`; `glm5_next/fp8_tp4` `decode_moe` caps at `M <= 4`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates `[M * topk, I]` HBM Round-Trips**: Persistent `FC1 + Act + FC2` keeps intermediate expert activations inside SMEM/TMEM while streaming each active expert's weights once.
  - **Removes Multi-Kernel MoE Launch Overhead**: Collapses `gather + FC1 + act + FC2 + finalize` launches into one persistent grid at `M <= 8..64`.
- **Limitations, Resource Costs & Prerequisites**:
  - **SMEM/TMEM `M` Cap & Expert Imbalance**: Intermediate `[M, I]` capacity strictly caps `M` (`<= 4..16` for single-pass `m3_moe`/`decode_moe`, `<= 64` for `FC12`), and skewed routing leaves some persistent CTAs idle.
- **Composable With**: `Fused Router+TopK+Quant+Sort`, `Rubin Dual-Die Expert Sharding`, `Die-Local Tile Claim`, `MoE Tail + AR + Norm`, `Hoisted Router on o_proj`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same MoE call): `MEGAMOE_CUTEDSL` (EP/DEP), `W4A8 2-CTA / Compact Prefill Grouped GEMM` (`M > 64`), stock `fp4_block_scale_moe_runner`. `Resource-Budget Contention`: SMEM/TMEM intermediate `[M, I]` capacity caps `M <= 8..64`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_103`/`107` TP) | `M = 1..8` (`MOE_ENGINE_MAX_TOKENS=8`), `M = 9..13` (`MOE16_ENGINE` on `tp4` & `m3_sm103_tp4`), `tp4c1` `M = 8` | `m3_moe_engine.py`, `m3_moe16_engine.py`, `tp4c1/sht4-n48`, `local_moe/` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8`, `tep8`, `default` | Generation decode/verify steps (`FC12` grouped NVFP4) | `rubin_fc12.py` / `rubin_fc12_kernel.py` (FC1 + SiTU + FC2 in one SM107 kernel) |
| `kimi_k3_vl` | `sm_100` (`tp16_moetp16ep1`, `tp16_moetp4ep4`) & `sm_107` (`helix8*`, `helix16`) | `M <= 2` (`k3_moe_m1`/`m2`), `M <= 8..64` (`k3_moe_kernel` / `ull/experts_rubin64`), `FC12` generation | `k3_moe_kernel.py`, `fc12_kernel.py`, `ull/experts_rubin.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `M <= 4` (`decodeMoe.cu`); `nvfp4_tp4`: `M <= 4`, `9..16` (`moe_fp4.cu` in `step.cpp`) | `decode_moe.py`, `csrc/kernels/moe_fp4.cu` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `sm_107__low_latency` | `tp8` small-M decode (`routed_moe`), `ll` MTP layer (`M <= 8`) | `routed_moe/kernel.py`, `glmLowMBf16Moe.cu` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode `M <= 8` (`_MOE_TPB_MAX_ROWS=8`, shared `5..8`) | `moe_tpb_decode__decode.py` (4/8-CTA cluster over 128-row blocks) |
