<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# EP LoadBalance (Static / Online EPLB)

## Introduction

Balances routed MoE expert load across EP ranks by allocating replicated expert slots (`num_slots >= num_experts`), registering routed layers with the engine's load balancer, sizing weights by local slots, and remapping router expert IDs to slot IDs before expert execution.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.195

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Adaptive DeepSeek-R1-0528 NVFP4 server supporting `static` and `online` EPLB (with `EplbLayer` & MTP layer `repeat_count`) | `sm_100`/`sm_103`, `shape=(61, 7168, 256, 1536)`, FP8 KV, `pp=cp=1`, layout in `_DEFAULT_LAYOUTS` (with `moe_config.load_balancer` static or online) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 generation server supporting `static` EPLB exclusively on its `MEGAMOE_CUTEDSL` path | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32`, `moe_backend='MEGAMOE_CUTEDSL'` when EPLB is enabled (`TRTLLM` runner MoE declines EPLB in `routing.py`) |

## Implementation Differences

- **Shared `catalog/moe/eplb.py` (`deepseek_v3/r1`)**: declares `@MoeLoadBalancer.supported(when=_static_or_online_eplb)`, registers layers via `EplbLayer.register` (including MTP layers with `repeat_count`), supports shared host-expert binding (`EplbLayer.share_experts` / `bind_slots`) for `online` updates, and wraps expert execution in `EplbLayers.forward_scope()` + `eplb_call`.
- **MegaMoE-specific placement (`deepseek_v41/dep`)**: declares `@MoeLoadBalancer.supported(when=_static_eplb)` only on the `MEGAMOE_CUTEDSL` path (`ops/moe/megamoe_placement.py`), recording routing counts and updating slot tables at step boundaries under warmup placement while declining EPLB in `routing.py` for the TRTLLM-runner MoE path.
