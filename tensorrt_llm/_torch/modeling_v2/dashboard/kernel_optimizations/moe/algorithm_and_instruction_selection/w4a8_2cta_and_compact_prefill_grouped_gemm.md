<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# W4A8 2-CTA (`cta_group::2`) & Compact-M128 Prefill Grouped GEMMs

Uses Blackwell 2-CTA (`tcgen05` `cta_group::2`) W4A8 (`MXFP4 x MXFP8`) grouped GEMMs or compact M128 prefill grouped GEMMs for high-throughput expert execution.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep`, `default` | W4A8 (`MXFP4 x MXFP8`) prefill & wide-decode batches (`M > small_m`) | `w4a8_moe_gemm.py` + `w4a8_moe_gemm2.py` (`cta_group::2`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Prefill `M = 65..8192` (`PREFILL_MIN_ROWS=65..8192`) | `moe_prefill_nvfp4_gg1.py` + `moe_prefill_nvfp4_gg2.py` (compact-M128) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Prefill `M > 4` (`prefill_moe`) | `grouped_blockwise_gemm.py` (contiguous CuTe DSL SM100 FP8 GEMM) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Prefill `M >= 2048` (`fp8`) / `4096..16384` (`nvfp4` `_CUTE_DSL_MOE_MIN/MAX_ROWS`) | `moe_prefill_grouped__prefill.py`, `cute_dsl_nvfp4_grouped_gemm.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context steps (`_MOE_TILE256_MIN_ROWS=12288` switches tile `128 -> 256`) | `cute_dsl_moe_nvfp4.py` |
