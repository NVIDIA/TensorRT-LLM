<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Blackwell 4-Row TMA Gather & Bank-Conflict-Free Staging

Stages sparse KV rows using Blackwell 4-row TMA gathers or bank-conflict-free shared-memory staging buffers before attention tensor-core loops.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Issues 4-row TMA descriptor gathers during `H=96` decode (`top_k=2048`) or stages sparse KV rows bank-conflict-free in SMEM for prefill. (*Tracked dimensions*: `M` (`Decode` vs `Prefill`), `H (Heads)`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin sparse MLA targets (`mla` & `sparse_idx` & `!sm120`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**24/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **2/13** Models (**3/49** Targets) — **40.0%** of eligible models / **12.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 1 (1) | 1 (1) | 1 (1) | 2 (1) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **0/6** | `SM103`: **3/14** | `SM107`: **0/10** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard `FlashMLA` / `TRTLLM-Gen` / `cp.async` paged KV staging (**21**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hardware 4-Row TMA & Bank-Conflict-Free SMEM Staging**: Uses Blackwell 4-row TMA descriptor gathers for `H=96, top_k=2048` decode and bank-aligned SMEM staging (`stage_shared_rows`) in prefill.
- **Limitations, Resource Costs & Prerequisites**:
  - **High SMEM Footprint & Descriptor Setup Cost**: Bank-free staging consumes large SMEM per CTA (reducing occupancy) and assumes Blackwell/Rubin TMA (`!sm120`).
- **Composable With**: `Absorbed MLA Repacking`, `Non-Absorbed Context MHA` (`csa2`), `Ascending Key-Order Remap`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: bank-free SMEM staging (`stage_shared_rows`) and 4-row TMA descriptors increase SMEM per CTA, reducing active warps/CTAs (`!sm120`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | `num_heads=96`, `top_k=2048` sparse MLA decode steps | `mla_decode_helpers_gather.py` (4-row TMA gather in PrimTS MLA decode) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context prefill chunks (`num_contexts > 0`) | `csa2_shared_stage.py` (`stage_shared_rows` bank-aligned FP8 staging) |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Context prefill chunks (`num_contexts > 0`) | `csa2_shared_stage.py` (`stage_shared_rows`) |
