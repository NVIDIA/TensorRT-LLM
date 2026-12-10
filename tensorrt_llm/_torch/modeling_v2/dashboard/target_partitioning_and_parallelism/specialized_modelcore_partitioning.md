<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Specialized ModelCore Partitioning

## Introduction

Splits a model family in `routing.py` into dedicated ModelCore directories per GPU architecture, parallel layout (TP, TEP, DEP, Helix), quantization format, and disaggregated serving role (`context`, `low_latency`, `high_throughput`), keeping weights, buffers, and kernels tailored to each deployment.

## Adoption Statistics

- **Models**: 10/13 (76.9%)
- **Targets**: 41/49 (83.7%)
- **Score**: 1.606
- **Adopted by**:
  - `beam` (1): `full_model_nvfp4__sm_103__tp4`
  - `deepseek_v41` (3): `flash_nvfp4__sm_103__dep`, `flash_nvfp4__sm_103__dep2`, `flash_nvfp4__sm_103__tep8_moe_tp4_ep2`
  - `glm5_next` (2): `glm_5_3_flash_fp8__sm_10x__tp4`, `glm_5_3_flash_nvfp4__sm_10x__tp4`
  - `glm_moe_dsa` (4): `glm_5_2_nvfp4__sm_103__tep4`, `glm_5_2_nvfp4__sm_103__tp8`, `glm_5_2_nvfp4__sm_107__high_throughput`, `glm_5_2_nvfp4__sm_107__low_latency`
  - `inkling2` (1): `inkling_2_small_nvfp4__sm_103__tep4` (unrouted)
  - `kimi_k31` (5): `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_mxfp4__sm_103__tep`, `kimi_k31_pro_nvfp4__sm_107__dep16`, `kimi_k31_pro_nvfp4__sm_107__helix8`, `kimi_k31_pro_nvfp4__sm_107__tep8`
  - `kimi_k3_vl` (7): `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1`, `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4`, `kimi_k3_nvfp4__sm_107__dep16`, `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1`, `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4`, `kimi_k3_nvfp4__sm_107__tp1`
  - `minimax_m3` (11): `minimax_m3_1_flash_nvfp4__sm_107__dep`, `dep2ctx`, `tp2`, `tp2ctx`, `tp4`, `tp8`, `minimax_m3_nvfp4__sm_103__tp4`, `tp8`, `minimax_m3_nvfp4__sm_107__tp2`, `tp4`, `tp8`
  - `mistral_large4` (6): `mistral_large_4_nvfp4__sm_103__dep`, `tep`, `tp`, `mistral_large_4_nvfp4__sm_107__dep`, `tep`, `tp`
  - `qwen3_5` (1): `qwen3_8_27b_nvfp4__sm_120__tp1`

## Implementation Differences

- **Full deployment specialization**: `kimi_k3_vl` and `minimax_m3` separate disaggregated context servers (`tp1`, `tp2ctx`, `dep2ctx`) from generation servers (`dep16`, `helix8`, `helix16`, `tp2`/`tp4`/`tp8`, `dep`) so each role owns distinct attention, communication, and graph choices.
- **Latency vs. throughput split on identical hardware**: `glm_moe_dsa` routes SM107 checkpoints to `low_latency` or `high_throughput` based on parallelism/KV cache dtype.
- **Hybrid specialized + fallback**: `kimi_k31` and `glm5_next` match specialized ModelCores first in `routing.py` and fall back to sibling `default` targets for general layouts.
