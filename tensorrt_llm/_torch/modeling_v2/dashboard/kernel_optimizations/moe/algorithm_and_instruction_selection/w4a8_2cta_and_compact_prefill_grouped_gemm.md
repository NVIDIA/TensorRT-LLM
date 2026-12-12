<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# W4A8 2-CTA (`cta_group::2`) & Compact-M128 Prefill Grouped GEMMs

Uses Blackwell 2-CTA (`tcgen05` `cta_group::2`) W4A8 (`MXFP4 x MXFP8`) grouped GEMMs or compact M128 prefill grouped GEMMs for high-throughput expert execution.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: MoE models with MXFP4 (`W4A8`), NVFP4, or FP8 block-scaled grouped GEMMs (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**8/49** Targets) — **41.7%** of eligible models / **16.7%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep`, `default` | W4A8 (`MXFP4 x MXFP8`) prefill & wide-decode batches (`M > small_m`) | `w4a8_moe_gemm.py` + `w4a8_moe_gemm2.py` (`cta_group::2`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Prefill `M = 65..8192` (`PREFILL_MIN_ROWS=65..8192`) | `moe_prefill_nvfp4_gg1.py` + `moe_prefill_nvfp4_gg2.py` (compact-M128) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Prefill `M > 4` (`prefill_moe`) | `grouped_blockwise_gemm.py` (contiguous CuTe DSL SM100 FP8 GEMM) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Prefill `M >= 2048` (`fp8`) / `4096..16384` (`nvfp4` `_CUTE_DSL_MOE_MIN/MAX_ROWS`) | `moe_prefill_grouped__prefill.py`, `cute_dsl_nvfp4_grouped_gemm.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context steps (`_MOE_TILE256_MIN_ROWS=12288` switches tile `128 -> 256`) | `cute_dsl_moe_nvfp4.py` |
