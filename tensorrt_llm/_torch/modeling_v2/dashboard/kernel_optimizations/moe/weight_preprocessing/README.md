<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Weight & Parameter Preprocessing

- [folded_hoist_router_weights_and_placement_tables.md](folded_hoist_router_weights_and_placement_tables.md) — Folded Hoist Router Weights & Static Placement Tables
- [megamoe_and_grouped_expert_weight_packing.md](megamoe_and_grouped_expert_weight_packing.md) — MegaMoE & Grouped-Expert Weight / Scale Packing
- [nvfp4_fc1_global_scale_folding.md](nvfp4_fc1_global_scale_folding.md) — Load-Time NVFP4 FC1 Global Scale Folding

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Hoist Router Folding & EPLB Placement Tables](folded_hoist_router_weights_and_placement_tables.md) | **4/48** | `Parallelism (EP / Hoist)`, `E (Experts)` (`M`-invariant) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [MegaMoE & Grouped-Expert Weight Packing](megamoe_and_grouped_expert_weight_packing.md) | **16/48** | `Backend Layout`, `Arch` (`M`-invariant load-time transform) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [NVFP4 FC1 Global Scale Folding](nvfp4_fc1_global_scale_folding.md) | **13/40** | `Quant Precision (NVFP4)` (`M`-invariant load-time transform) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
