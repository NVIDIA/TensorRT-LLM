<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Weight & Parameter Preprocessing

- [mhc_projection_and_attn_res_group_tables.md](mhc_projection_and_attn_res_group_tables.md) — Packed mHC Mixers, AttnRes Group Tables & Folded Post-Norm Weights

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Packed mHC Mixers & AttnRes Group Tables](mhc_projection_and_attn_res_group_tables.md) | **20/24** | `Residual Mechanism` (`M`-invariant init setup) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
