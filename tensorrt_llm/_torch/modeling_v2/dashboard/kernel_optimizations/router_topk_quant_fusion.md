<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Router + TopK + Quant Fusion

## Introduction

Fuses MoE routing logits, Top-K selection/renormalization, and input activation quantization (NVFP4 or MXFP8 with swizzled scale factors) ahead of expert dispatch or all-gather.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 9/49 (18.4%)
- **Score**: 0.491
- **Adopted by**: `deepseek_v41` (`dep`), `glm_moe_dsa` (`high_throughput`, `low_latency`), `kimi_k3_vl` (`sm_100` x2, `dep16`, `helix8` x2, `tp1`—note `helix16` uses separate route/quant), `minimax_m3` (`m3_1/dep2ctx`).

## Implementation Differences

- **Router + slot staging + dual quant** (`deepseek_v41/dep`): `dsv4_route_nvfp4_quant` and `megamoe_stage_inputs` fuse routing scores, Top-K slot mapping, and NVFP4/MXFP8 quantization in one pass.
- **Fused router + quant** (`glm_moe_dsa/sm_107`, `kimi_k3_vl`, `minimax_m3_1/dep2ctx`): `glmMoeFusedRouter`, `glmNoAuxTcFp4Quant`, `k3_route_quant_ag`, and `routeStageOp` eliminate separate quantization launches between norm and MoE dispatch.
