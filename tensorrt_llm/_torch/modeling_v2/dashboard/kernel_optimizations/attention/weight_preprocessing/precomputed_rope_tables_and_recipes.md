<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Precomputed RoPE Tables, Producer Constants & NVFP4 Recipes

Precomputes sinusoidal RoPE tables, mixed-precision GDN/attention weight layouts, and fused horizontal producer head descriptors once during weight loading.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Materializes FP32 `cos`/`sin` RoPE tables, packed `q_b`/`k_b` producer constants, and scale/recipe tensors once at load (`M`-invariant). (*Tracked dimensions*: `Static Init` (`M`-invariant precomputation))
- **Eligibility Condition**: All targets.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**13/49** Targets) — **23.1%** of eligible models / **26.5%** of eligible targets

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **2/22** | `SM107`: **9/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Dynamic per-step RoPE table indexing inside `catalog/attention` / FlashInfer ops (**36**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Removes Runtime `cos/sin` Math & Scale Setup**: Materializing FP32 RoPE tables and constant descriptors at init skips runtime trigonometric/scale calculations in decode kernels.
- **Limitations, Resource Costs & Prerequisites**:
  - **Static Max-SeqLen & VRAM Overhead**: Precomputed tables tie memory footprint to maximum sequence length and require load-time recipe generation.
- **Composable With**: `Fused QK-Norm+RoPE+Append`, `W4A16/W8A16 GEMV & Marlin`, `Compressed SSM Pools`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: dynamic per-step `cos/sin` lookup inside standard `catalog/attention` ops.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | All DSpark drafter decode steps | `k3_draft_rope.py` (precomputed FP32 `cos`/`sin` RoPE tables) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | All GDN (`M=1..N`) & projection routes | `_nvfp4_recipes.py` + `_gdn_state_q8.py` weight recipes & scales prepared in `weights.py` |
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` & 5 `minimax_m3_*` targets | Decode `M<=48` / `<=8` (`PRODUCER` / `QKV_FRONT`), Context `M>1024` | `m3_producer.py` / `weights.py` pre-packs head slices & scales for horizontal producers |
