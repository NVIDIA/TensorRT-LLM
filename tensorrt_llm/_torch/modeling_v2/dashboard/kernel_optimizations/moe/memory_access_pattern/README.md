<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Memory Access Pattern Optimization

- [megamoe_bucket_workspaces_and_linear_scale_contract.md](megamoe_bucket_workspaces_and_linear_scale_contract.md) — Bucketed Symmetric Heaps, `moe_fc1_kblock` & Linear Scale Contract
- [rubin_dual_die_expert_sharding_and_placement.md](rubin_dual_die_expert_sharding_and_placement.md) — Rubin SM107 Dual-Die Expert Placement & Split-N Sharding
- [selective_row_zeroing_and_segmented_quant.md](selective_row_zeroing_and_segmented_quant.md) — Selective Output Zeroing & Segmented Prefill Quantization

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Bucketed Symmetric Heaps & `LINEAR` Scale](megamoe_bucket_workspaces_and_linear_scale_contract.md) | **6/48** | `M` Buckets, `Scale Layout (LINEAR vs 128x4)`, `Parallelism (DEP)` | 6 (4) | 5 (3) | 4 (3) | 4 (3) | 2 (2) |
| [Rubin SM107 Dual-Die Expert Sharding](rubin_dual_die_expert_sharding_and_placement.md) | **10/26** | `Arch (SM107 Dual-Die)`, `E / N_expert`, `M` | 10 (3) | 7 (2) | 7 (2) | 1 (1) | 0 |
| [Selective Output Zeroing & Segmented Quant](selective_row_zeroing_and_segmented_quant.md) | **4/48** | `M`, `Parallelism (EP)`, `Arch` | 4 (2) | 4 (2) | 4 (2) | 2 (2) | 1 (1) |
