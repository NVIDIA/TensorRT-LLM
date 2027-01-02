<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 12-Bit Draft-Head Coding, Quantized Draft Replicas, Vocab Sharding & MTP Weight Slicing

Packs BF16 draft heads into 12-bit lossless fragments, generates MXFP8/NVFP4 draft-head replicas, aligns replicated embeddings, or pre-shards vocab & MTP layer weights at load time.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Compresses or quantizes draft-head weights (`12-bit`, `MXFP8`, `NVFP4`), pre-shards `[vocab/tp, H]`, and packs MTP `eh_proj` weights once at load (`M`-invariant). (*Tracked dimensions*: `Vocab Width (N)`, `Draft Weight Format` (`M`-invariant load-time))
- **Eligibility Condition**: Speculative decoding targets (`has_spec`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**45/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**30/49** Targets) — **55.6%** of eligible models / **66.7%** of eligible targets

- **Stratified by Architecture**: `SM100`: **8/11** | `SM103`: **10/19** | `SM107`: **18/26** | `SM120`: **0/0**
- **Stratified by Vocab Sharding**: `TP-Sharded Vocab`: **21/30** | `Replicated Vocab (DEP/Helix/TP1)`: **9/15**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard BF16 draft-head loading (`deepseek_v3`, `deepseek_v41`, `mistral_large4`, etc.) (**15**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **25%–50% Draft-Head Bandwidth Cut & Zero Runtime Sharding**: `12-bit`, `MXFP8`, and `NVFP4` draft-head replicas shrink `M <= 8` streaming bandwidth; pre-sharding `[V/TP, H]` and slicing MTP `eh_proj` aligns weights at load.
- **Limitations, Resource Costs & Prerequisites**:
  - **Extra VRAM Weight Copies & Round-Trip Checks**: Storing quantized draft-head replicas duplicates weights in VRAM; `12-bit` coding requires lossless round-trip verification at load.
- **Composable With**: `Vocab-Sharded Verify`, `12-Bit LM Head Coding`, `One-Launch Markov Chain`, `spec_step_fold`, `In-Forward MTP`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same draft-head tensor): `12-bit BF16` vs. `MXFP8` vs. `NVFP4` replicas.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Verify/draft `M <= 8` (`TARGET_HEAD_MAX_ROWS=8`, `DHEAD_MX8`, `DRAFT_HEAD_NVFP4`, `DRAFTER_MXFP8`) | `draft_head_reference.py`, `dspark_draft_head.py`, `dspark_draft_head_fp4.py`, `dspark_glue_install.py` |
| `kimi_k31` / `kimi_k3_vl` | `kimi_k31` (7 targets), `kimi_k3_vl` (6 DSpark targets) | All DFlash2 / DSpark verify & draft steps | Pre-sharded `[vocab/TP, H]` draft heads (`rubin_dflash2_worker.py`, `dspark/worker.py`) |
| `glm_moe_dsa` / `glm5_next` | `glm_moe_dsa` (4 targets), `glm5_next` (4 targets) | All MTP-Eagle steps (`draft_len=1..5`) | `glm_mtp_bf16_utils.py`, `mtp_eh_proj_n6144_k3072_bf16.py`, `weights.py` |
