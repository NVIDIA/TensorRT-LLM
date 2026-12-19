<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DP LoadBalance (`kv_balanced_admission_planner`)

## Introduction

Plugs a custom `KvBalancedAdmissionPlanner` into `RuntimeHooks.kv_balanced_admission_planner` to replace the default attention-DP admission policy (`DefaultADPRouter`) when `attention_dp_config.enable_kv_balanced_admission` is enabled, controlling how incoming requests are distributed across DP ranks.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 8/49 (16.3%)
- **Score**: 0.317

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`w4a8_ep_moe_fused`, `K31CountFirstAdmission`) | `sm_103`, MXFP4, `adp=True, tp=16, moe_tp=1, moe_ep=16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server (inherits `K31_RUNTIME_HOOKS` planner) | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server (ADP 2/4/8/16/32 uses `K31CountFirstAdmission`) | `sm_103`/`sm_107`, MXFP4 when SM103 perf targets do not match |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`MEGAMOE_CUTEDSL` gen, `K31CountFirstAdmission`) | `sm_107`, NVFP4, `(16, 16, 1, False, True, 1, 16)`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 disagg gen server (inherits `K31_RUNTIME_HOOKS`) | `sm_107`, NVFP4, `(8, 1, 8, True, False, 2, 4)`, disagg gen, block reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (inherits `K31_RUNTIME_HOOKS`) | `sm_107`, NVFP4, `(8, 8, 1, False, False, 1, 8)`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback (validated DEP16 layouts use `K31CountFirstAdmission`) | `sm_103`/`sm_107` NVFP4 when SM107 specialized targets decline |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 generation server (`MEGAMOE_CUTEDSL`, `K3Dep16KvBalancedAdmission`) | `sm_107`, `adp=True, world=tp=16, cp=1, moe=(1, 16)`, `moe_backend='MEGAMOE_CUTEDSL'` |

## Implementation Differences

- **Count-first admission (`kimi_k31/runtime.py`, `K31CountFirstAdmission`)**: caps each rank's post-admission KV tokens within `1.1x` (`_COUNT_FIRST_KV_SLACK`) of the per-rank mean, then assigns each request to the rank with the **fewest active requests** (breaking ties by least KV), while respecting `candidate_groups` priority and sorting largest-first when `budget >= len(candidates)`. This reflects Kimi K3.1 decode step latency depending more strongly on the busiest rank's request count than KV length.
- **KV-token-balanced admission (`kimi_k3_vl/dep16`, `K3Dep16KvBalancedAdmission`)**: uses a fixed `WINDOW = 32` without `candidate_groups` and delegates directly to `plan_kv_balanced_admission`, balancing **KV token load** across ranks.
