<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Head-Major to Row-Major Casts & Query Head Padding (`64/128`)

Converts head-major BMM outputs (`[H, R, D]`) into contiguous row-major FP8/BF16 views (`[R, H*D]`) and pads per-rank query heads to `32`, `64`, or `128` for tensor-core / TMA alignment.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Sparse MLA decode (`H=16`, `[H, R, 512] -> [R, H*512]`) & context (`d=128`) | `head_major.py` (`[H, R, D] -> [R, H*D]`) + `latent_values.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `helix8` (`96` heads), `tep8` (`12` heads) | Context & decode TRTLLM-Gen sparse MLA calls | `rubin_pad_heads.py` (pads `96 -> 128` heads in Triton), `rubin_mla_ctx_q_fp8.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Context steps with `< 64` query heads per rank (`H=16`) | `csa2_staged_context.py` (E4M3 staging + zero-weight head padding to `32/64`) |
