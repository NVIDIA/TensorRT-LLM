<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Blackwell 4-Row TMA Gather & Bank-Conflict-Free Staging

Stages sparse KV rows using Blackwell 4-row TMA gathers or bank-conflict-free shared-memory staging buffers before attention tensor-core loops.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Sparse MLA models reading paged latent caches (`mla` + `sparse_idx` on SM100/103/107).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**24/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **2/13** Models (**3/49** Targets) — **40.0%** of eligible models / **12.5%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | `num_heads=96`, `top_k=2048` sparse MLA decode steps | `mla_decode_helpers_gather.py` (4-row TMA gather in PrimTS MLA decode) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context prefill chunks (`num_contexts > 0`) | `csa2_shared_stage.py` (`stage_shared_rows` bank-aligned FP8 staging) |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Context prefill chunks (`num_contexts > 0`) | `csa2_shared_stage.py` (`stage_shared_rows`) |
