<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 12-Bit Draft-Head Coding, Quantized Draft Replicas, Vocab Sharding & MTP Weight Slicing

Packs BF16 draft heads into 12-bit lossless fragments, generates MXFP8/NVFP4 draft-head replicas, aligns replicated embeddings, or pre-shards vocab & MTP layer weights at load time.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All speculative decoding targets (`spec_dec`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**30/49** Targets) — **55.6%** of eligible models / **68.2%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Verify/draft `M <= 8` (`TARGET_HEAD_MAX_ROWS=8`, `DHEAD_MX8`, `DRAFT_HEAD_NVFP4`, `DRAFTER_MXFP8`) | `draft_head_reference.py`, `dspark_draft_head.py`, `dspark_draft_head_fp4.py`, `dspark_glue_install.py` |
| `kimi_k31` / `kimi_k3_vl` | `kimi_k31` (7 targets), `kimi_k3_vl` (6 DSpark targets) | All DFlash2 / DSpark verify & draft steps | Pre-sharded `[vocab/TP, H]` draft heads (`rubin_dflash2_worker.py`, `dspark/worker.py`) |
| `glm_moe_dsa` / `glm5_next` | `glm_moe_dsa` (4 targets), `glm5_next` (4 targets) | All MTP-Eagle steps (`draft_len=1..5`) | `glm_mtp_bf16_utils.py`, `mtp_eh_proj_n6144_k3072_bf16.py`, `weights.py` |
