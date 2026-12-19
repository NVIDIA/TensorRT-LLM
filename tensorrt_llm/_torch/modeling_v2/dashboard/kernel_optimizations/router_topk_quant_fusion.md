<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Router + TopK + Quant Fusion

## Introduction

Fuses MoE routing logits, Top-K selection/renormalization, and input activation quantization (NVFP4 or MXFP8 with swizzled scale factors) ahead of expert dispatch or all-gather.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 11/49 (22.4%)
- **Score**: 0.532

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`dsv4_route_nvfp4_quant`, `megamoe_stage_inputs`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`glmNoAuxTcFp4Quant`) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP low-latency server (`glmMoeFusedRouter`) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`k3_route_quant_ag`) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server (`k3_route_quant_ag`) | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`k3_route_quant_ag`) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`k3_route_quant_ag`) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`k3_route_quant_ag`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`k3_route_quant_ag`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`k3_route_quant_ag`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server (`routeStageOp`) | `sm_107`, M3.1, `dep2ctx` |

## Implementation Differences

- **Router + slot staging + dual quant** (`deepseek_v41/dep`): `dsv4_route_nvfp4_quant` and `megamoe_stage_inputs` fuse routing scores, Top-K slot mapping, and NVFP4/MXFP8 quantization in one pass.
- **Fused router + quant** (`glm_moe_dsa/sm_107`, `kimi_k3_vl`, `minimax_m3_1/dep2ctx`): `glmMoeFusedRouter`, `glmNoAuxTcFp4Quant`, `k3_route_quant_ag`, and `routeStageOp` eliminate separate quantization launches between norm and MoE dispatch.
