<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Overlap

- [aux_stream_shared_expert_and_green_context_sm_split.md](aux_stream_shared_expert_and_green_context_sm_split.md) — `aux_stream` Shared Expert, Green Context SM Split & Co-Run Band
- [die_local_tile_claim_and_expert_cluster_scheduling.md](die_local_tile_claim_and_expert_cluster_scheduling.md) — Die-Local Persistent Tile Claiming & Device-Bound Cluster Scheduling
- [hoisted_router_in_oproj_and_shared_trigger_ctas.md](hoisted_router_in_oproj_and_shared_trigger_ctas.md) — Hoisted Router on `o_proj`, Shared Trigger CTAs & Cross-Layer Prefetch

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [`aux_stream` / Green Context SM Split](aux_stream_shared_expert_and_green_context_sm_split.md) | **24/48** | `M`, `Shared Expert Presence`, `SM Count`, `Arch` | 21 (6) | 20 (5) | 21 (6) | 21 (6) | 17 (6) |
| [Die-Local Tile Claim & Device Cluster Sched](die_local_tile_claim_and_expert_cluster_scheduling.md) | **7/48** | `Arch (SM107 Dual-Die)`, `M`, `E / Active Experts` | 7 (3) | 7 (3) | 6 (3) | 1 (1) | 1 (1) |
| [Hoisted Router on `o_proj` / Shared Trigger CTAs](hoisted_router_in_oproj_and_shared_trigger_ctas.md) | **3/35** | `M`, `Parallelism (TP)`, `Shared/Router Proximity` | 3 (2) | 1 (1) | 0 | 0 | 0 |
