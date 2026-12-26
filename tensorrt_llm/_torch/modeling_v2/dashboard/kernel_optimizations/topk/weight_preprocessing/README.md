<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Weight & Parameter Preprocessing

- [folded_indexer_projections_and_static_windows.md](folded_indexer_projections_and_static_windows.md) — Folded Indexer Weights, Static SWA Tables & Forced-Window Configs

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Folded Indexer Weights & Static SWA Tables](folded_indexer_projections_and_static_windows.md) | **24/37** | `Static Config / Load-Time` (`M`-invariant) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
