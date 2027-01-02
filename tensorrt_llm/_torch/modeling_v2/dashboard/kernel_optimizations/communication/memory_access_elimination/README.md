<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Memory Access Elimination

- [allreduce_residual_norm_quant_and_mhc_boundaries.md](allreduce_residual_norm_quant_and_mhc_boundaries.md) — Fused AR + Residual + Norm / mHC / AttnRes + Quantization Boundaries
- [fused_a2a_combine_and_helix_lse_tail.md](fused_a2a_combine_and_helix_lse_tail.md) — Fused A2A Combine, Helix LSE Tail & Paired Peer Gather

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Fused AR + Residual + Norm/mHC/AttnRes (+ Quant)](allreduce_residual_norm_quant_and_mhc_boundaries.md) | **36/47** | `M`, `Parallelism`, `Residual Type` | 35 (9) | 35 (9) | 20 (8) | 13 (7) | 13 (7) |
| [Fused A2A Combine & Helix LSE Tail](fused_a2a_combine_and_helix_lse_tail.md) | **11/22** | `M`, `Parallelism (EP/DEP/Helix)`, `Arch` | 11 (5) | 11 (5) | 7 (5) | 6 (4) | 1 (1) |
