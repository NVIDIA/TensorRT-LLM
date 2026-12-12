<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load-Time 12-Bit Coding, Multi-Layout NVFP4 Recipes & Scale Swizzling

Pre-packs `lm_head` into 12-bit fragments, builds per-kernel NVFP4/FP8 weight replicas (`W4A16` vs `W4A4`), swizzles block scales, or concatenates multi-projection matrices at weight load.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All models with BF16 `lm_head`, quantized block scales, or multi-projection weights.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**13/49** Targets) — **38.5%** of eligible models / **26.5%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`), `m3_*` (`sm_103`/`107` TP) | `M <= 8` (`TARGET_HEAD_MAX_ROWS=8`) when round-trip check passes | `ops/gemm/m3_target_head.py` (12-bit lossless fragment encoder in `load_weights`) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M <= 3` (`gemv`) vs `<= 64` (`marlin`) vs `> 64` (`W4A4`) | `_nvfp4_recipes.py` (prepares Marlin/CUDA-core/SM120 W4A4 weight formats at load time) |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | All quantized linear projections | `csrc/swizzleBlockScales.cu` (swizzles MXFP4/FP8 scales at load time) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ll` | All MLA/indexer projection rows | `weights.py` concatenates `qkva + indexer` and `q_b + wq_b` weights |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Host lookup tables across all shapes | `chunk_broker.py` allocates & shares pinned `memfd` weights once at load |
