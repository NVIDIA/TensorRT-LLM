<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# W4A8 2-CTA (`cta_group::2`) & Compact-M128 Prefill Grouped GEMMs

Uses Blackwell 2-CTA (`tcgen05` `cta_group::2`) W4A8 (`MXFP4 x MXFP8`) grouped GEMMs or compact M128 prefill grouped GEMMs for high-throughput expert execution.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Uses `cta_group::2` DSMEM weight/activation sharing or compact `M128` expert buckets to hit Tensor Core SOL when experts receive dense batches (`M > 64` or prefill). (*Tracked dimensions*: `M` (Wide Decode/Prefill), `Quant Precision`, `Arch`)
- **Eligibility Condition**: MoE models with MXFP4 (`W4A8`), NVFP4, or FP8 block-scaled grouped GEMMs (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**8/49** Targets) — **41.7%** of eligible models / **16.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 3 (1) | 3 (1) | 3 (1) | 8 (5) | 8 (5) |

- **Stratified by Architecture**: `SM100`: **4/12** | `SM103`: **8/22** | `SM107`: **3/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **5/17** | `TP/TEP`: **3/26** | `Helix/Ctx`: **0/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Stock `fp4_block_scale_moe_runner` / `CUTEDSL` / `MEGAMOE_CUTEDSL` (`beam`, `deepseek_v3`, `gpt_oss`, `inkling2`, `minimax_m3`, `mistral_large4`, `kimi_k3_vl`, etc.) (**40**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `deepseek_v41/dep2`: `cute_dsl_moe_nvfp4.py` switches CTA tile `128 -> 256` at `_MOE_TILE256_MIN_ROWS = 12288`.
  - `qwen4_exp/nvfp4`: `cute_dsl_nvfp4_grouped_gemm` runs strictly within `4096..16384` (`_CUTE_DSL_MOE_MIN/MAX_ROWS`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **2-CTA Tensor Core Sol & Compact Bucket Packing**: `cta_group::2` boosts MXFP4 (`W4A8`) Tensor Core throughput while compact `M128`/`M256` tiles cut empty token-slot MMA compute in prefill (`M >= 65..12288`).
- **Limitations, Resource Costs & Prerequisites**:
  - **High M Threshold & Tile Quantization Waste at Low M**: 2-CTA/M256 tiles waste MMA slots when experts get `< 64..128` tokens, and `W4A8` requires aligned E4M3/UE8M0 scales.
- **Composable With**: `Fused MoE FC1`, `Selective Output Zeroing`, `MegaMoE Bucket / LINEAR Scale`, `aux_stream Shared Expert`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same MoE call): `Persistent Small-M MoE / FC12` (`M <= 8..64`), `MEGAMOE_CUTEDSL` (`DEP` decode).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep`, `default` | W4A8 (`MXFP4 x MXFP8`) prefill & wide-decode batches (`M > small_m`) | `w4a8_moe_gemm.py` + `w4a8_moe_gemm2.py` (`cta_group::2`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Prefill `M = 65..8192` (`PREFILL_MIN_ROWS=65..8192`) | `moe_prefill_nvfp4_gg1.py` + `moe_prefill_nvfp4_gg2.py` (compact-M128) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Prefill `M > 4` (`prefill_moe`) | `grouped_blockwise_gemm.py` (contiguous CuTe DSL SM100 FP8 GEMM) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Prefill `M >= 2048` (`fp8`) / `4096..16384` (`nvfp4` `_CUTE_DSL_MOE_MIN/MAX_ROWS`) | `moe_prefill_grouped__prefill.py`, `cute_dsl_nvfp4_grouped_gemm.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context steps (`_MOE_TILE256_MIN_ROWS=12288` switches tile `128 -> 256`) | `cute_dsl_moe_nvfp4.py` |
