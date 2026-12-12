<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lossless 12-Bit LM Head Packing

Compresses BF16 `lm_head` / draft-head shards into lossless 12-bit fragments (`1.5 bytes/elem`) at load time, cutting weight-streaming HBM bandwidth by 25% on decode verify GEMVs.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Targets with BF16 `lm_head` / draft-head low-M decode/verify streaming (`has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**6/49** Targets) — **8.3%** of eligible models / **13.6%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`), `m3_*` (`sm_103`/`107` `tp4`, `tp8`) | Verify steps `1 <= M <= 8` (`TARGET_HEAD_MAX_ROWS=8` when `TARGET_HEAD_CODED`) | `ops/gemm/m3_target_head.py`, `ops/spec/draft_head_reference.py` |
