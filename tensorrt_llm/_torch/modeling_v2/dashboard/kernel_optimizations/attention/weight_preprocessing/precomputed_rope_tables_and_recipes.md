<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Precomputed RoPE Tables, Producer Constants & NVFP4 Recipes

Precomputes sinusoidal RoPE tables, mixed-precision GDN/attention weight layouts, and fused horizontal producer head descriptors once during weight loading.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | All DSpark drafter decode steps | `k3_draft_rope.py` (precomputed FP32 `cos`/`sin` RoPE tables) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | All GDN (`M=1..N`) & projection routes | `_nvfp4_recipes.py` + `_gdn_state_q8.py` weight recipes & scales prepared in `weights.py` |
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` & 5 `minimax_m3_*` targets | Decode `M<=48` / `<=8` (`PRODUCER` / `QKV_FRONT`), Context `M>1024` | `m3_producer.py` / `weights.py` pre-packs head slices & scales for horizontal producers |
