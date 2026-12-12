<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load-Time 12-Bit Coding, Multi-Layout NVFP4 Recipes & Scale Swizzling

Pre-packs `lm_head` into 12-bit fragments, builds per-kernel NVFP4/FP8 weight replicas (`W4A16` vs `W4A4`), swizzles block scales, or concatenates multi-projection matrices at weight load.

## Eligibility & Adoption Statistics

### Item 1: Lossless 12-Bit `lm_head` Coding

- **Eligibility Condition**: Decode targets whose `lm_head` stays in BF16 (excludes pure context targets without decode sampling).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**44/49** Targets)
- **Adopted (Actually Used)**: **1/13** Models (**6/49** Targets) — **7.7%** of eligible models / **13.6%** of eligible targets (`minimax_m3` `m3_*` `sm_103` x2, `sm_107` `tp4`/`tp8`, `m3_1` `tp2`/`tp4`)

### Item 2: Multi-Layout NVFP4 Weight Recipes & Scale Swizzling / Projection Packing

- **Eligibility Condition**: Targets using quantized NVFP4/MXFP4/FP8 linear weights or co-located attention/indexer projections.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
- **Adopted (Actually Used)**: **5/13** Models (**9/49** Targets) — **18.4%** of eligible targets (`qwen3_5`, `gpt_oss`, `qwen4_exp` x2, `glm_moe_dsa` x3, plus `kimi_k3_vl` KDA packing)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`), `m3_*` (`sm_103`/`107` TP) | `M <= 8` (`TARGET_HEAD_MAX_ROWS=8`) when round-trip check passes | `ops/gemm/m3_target_head.py` (12-bit lossless fragment encoder in `load_weights`) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M <= 3` (`gemv`) vs `<= 64` (`marlin`) vs `> 64` (`W4A4`) | `_nvfp4_recipes.py` (prepares Marlin/CUDA-core/SM120 W4A4 weight formats at load time) |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | All quantized linear projections | `csrc/swizzleBlockScales.cu` (swizzles MXFP4/FP8 scales at load time) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ll` | All MLA/indexer projection rows | `weights.py` concatenates `qkva + indexer` and `q_b + wq_b` weights |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Host lookup tables across all shapes | `chunk_broker.py` allocates & shares pinned `memfd` weights once at load |
