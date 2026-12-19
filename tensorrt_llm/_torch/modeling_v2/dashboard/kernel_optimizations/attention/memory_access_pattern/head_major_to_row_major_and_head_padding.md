<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Head-Major to Row-Major Casts & Query Head Padding (`64/128`)

Converts head-major BMM outputs (`[H, R, D]`) into contiguous row-major FP8/BF16 views (`[R, H*D]`) and pads per-rank query heads to `32`, `64`, or `128` for tensor-core / TMA alignment.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Pads query heads per rank to `64`/`128` (`H=12` or `16`) for TRTLLM-Gen / DeepGEMM Tensor Core alignment or converts `[H, R, D]` to coalesced row-major `[R, H*D]`. (*Tracked dimensions*: `H (Heads/Rank < 64)`, `M`, `Backend Alignment`)
- **Eligibility Condition**: MLA targets (`mla`) whose heads/rank require alignment or layout conversion.
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**32/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**5/49** Targets) — **42.9%** of eligible models / **15.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 5 (3) | 5 (3) | 5 (3) | 5 (3) | 5 (3) |

- **Stratified by Architecture**: `SM100`: **1/9** | `SM103`: **2/15** | `SM107`: **3/15** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Native head counts `>= 64` or backends supporting unpadded `H` directly (`TRTLLM-Gen` / `FlashMLA`) (**27**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Tensor Core & Coalesced Memory Alignment**: Padding `H < 64` (e.g., `H=12`/`16` -> `64`/`128`) unlocks high-throughput `TRTLLM-Gen` / `DeepGEMM` Tensor Core MMA shapes; `[H, R, D] -> [R, H*D]` ensures coalesced vector stores.
- **Limitations, Resource Costs & Prerequisites**:
  - **Wasted Compute on Padded Heads**: When native `H=12` or `16`, padding to `64` wastes `4×` MMA query lanes unless grouped or multi-token packed.
- **Composable With**: `Non-Absorbed Context MHA`, `TRTLLM-Gen` / `DeepGEMM` sparse attention, `Absorbed MLA Repacking`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: custom variable-head `FlashMLA` / `16-CTA` kernels that handle `H=8/12/16` natively without `64/128` padding.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Sparse MLA decode (`H=16`, `[H, R, 512] -> [R, H*512]`) & context (`d=128`) | `head_major.py` (`[H, R, D] -> [R, H*D]`) + `latent_values.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `helix8` (`96` heads), `tep8` (`12` heads) | Context & decode TRTLLM-Gen sparse MLA calls | `rubin_pad_heads.py` (pads `96 -> 128` heads in Triton), `rubin_mla_ctx_q_fp8.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Context steps with `< 64` query heads per rank (`H=16`) | `csa2_staged_context.py` (E4M3 staging + zero-weight head padding to `32/64`) |
