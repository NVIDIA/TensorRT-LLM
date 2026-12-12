<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `dspark_tailfork`, Device-Counter Release, Off-PDL Capture Fork & Dual-Stream Draft FMHA

Overlaps acceptance-independent drafter prep with verification via `aux_stream`, releases drafter `fc` via a device counter instead of a stream join, moves hidden-state capture copies off the target's PDL chain, and splits batch-2 draft FMHA.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Speculative decode targets with multi-layer hidden-state capture or standalone drafter inputs (`spec_dec`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**9/49** Targets) — **11.1%** of eligible models / **20.5%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107` TP) | `dspark_tailfork` + `m3_fc_wait` at `FC_AFTER_HEAD_MAX_ROWS=8` (`tp8`: `DI_FC_FLAG`); `m31_fc_shard` column-shard AG | `dspark_tailfork.py`, `m3_fc_wait.py` (`m3_di_fc_flag`), `m31_fc_shard.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` targets | Decode Eagle3/DSpark capture layers (`capture_layers > 1`) | `m31_capture_fork.py` (isolates `cudaMemcpy2DAsync` from layer PDL graph) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | DSpark batch-2 (`2` requests) draft window decode | `dspark_draft_fmha.py` (2 per-request FMHA calls on 2 streams) |
