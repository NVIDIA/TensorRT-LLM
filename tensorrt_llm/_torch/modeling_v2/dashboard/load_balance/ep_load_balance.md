<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# EP LoadBalance (Static / Online EPLB)

## Introduction

Balances routed MoE expert load across EP ranks by allocating replicated expert slots (`num_slots >= num_experts`), registering routed layers with the engine's load balancer, sizing weights by local slots, and remapping router expert IDs to slot IDs before expert execution.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.195
- **Adopted by**:
  - `deepseek_v3` (1): `r1_0528_nvfp4__sm_10x__default` (`static` and `online`)
  - `deepseek_v41` (1): `flash_nvfp4__sm_103__dep` (`static` only, MegaMoE path)

## Implementation Differences

- **Shared `catalog/moe/eplb.py` (`deepseek_v3/r1`)**: declares `@MoeLoadBalancer.supported(when=_static_or_online_eplb)`, registers layers via `EplbLayer.register` (including MTP layers with `repeat_count`), supports shared host-expert binding (`EplbLayer.share_experts` / `bind_slots`) for `online` updates, and wraps expert execution in `EplbLayers.forward_scope()` + `eplb_call`.
- **MegaMoE-specific placement (`deepseek_v41/dep`)**: declares `@MoeLoadBalancer.supported(when=_static_eplb)` only on the `MEGAMOE_CUTEDSL` path (`ops/moe/megamoe_placement.py`), recording routing counts and updating slot tables at step boundaries under warmup placement while declining EPLB in `routing.py` for the TRTLLM-runner MoE path.
