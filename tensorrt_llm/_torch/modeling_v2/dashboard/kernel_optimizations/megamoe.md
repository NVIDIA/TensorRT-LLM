<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MegaMoE (`MEGAMOE_CUTEDSL`)

## Introduction

Executes the MoE all-to-all dispatch, grouped expert GEMMs/activations, and combine in a single persistent CuTe DSL MegaMoE pass (`MEGAMOE_CUTEDSL` / `TrtllmCutedslMegaMoe`) for large EP/DEP deployments.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 6/49 (12.2%)
- **Score**: 0.507

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`MEGAMOE_CUTEDSL` + optional static EPLB + `EngramAdpExchange`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32, moe_tp=1, moe_ep=world` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 throughput server (NVFP4 KV, fixed expert placement) | `sm_107`, `adp=True, world=tp=moe_ep in (4, 16), moe_tp=1`, NVFP4 KV, `moe_backend='MEGAMOE_CUTEDSL'`, no EPLB |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`w4a8_ep_moe_fused` / MegaMoE path) | `sm_103`, MXFP4, `adp=True, tp=16, moe_tp=1, moe_ep=16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`MEGAMOE_CUTEDSL` in gen/agg, `K31CountFirstAdmission`) | `sm_107`, NVFP4, `(16, 16, 1, False, True, 1, 16)`, `tokens_per_block=64`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 generation server (`K3Dep16KvBalancedAdmission`) | `sm_107`, `adp=True, world=tp=16, cp=1, moe=(1, 16)`, `moe_backend='MEGAMOE_CUTEDSL'` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (MegaMoE + Green Context + deferred Top-K reduce) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `adp=True, world=tp=moe_ep in (4, 8, 16), moe_tp=1` |

## Implementation Differences

- **Paired with static EPLB** (`deepseek_v41/dep`): registers `megamoe_placement.py` to rewrite slot tables when static EPLB is active, while declining EPLB on the TRTLLM-runner MoE path.
- **Paired with deferred Top-K reduce + Green Context** (`minimax_m3/m3_1_dep`): combines MegaMoE with `Deferred Top-K Reduce`, `Co-Run Band`, and an 184/28 SM Green Context split for the parallel shared expert.
- **Standard DEP integration** (`glm_moe_dsa/ht`, `kimi_k31/dep*`, `kimi_k3_vl/dep16`): uses `MEGAMOE_CUTEDSL` primarily as the high-throughput EP backend with `prewarm`/tactic tuning.
