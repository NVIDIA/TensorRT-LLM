<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Memory Access Elimination

- [cross_layer_and_draft_step0_topk_reuse.md](cross_layer_and_draft_step0_topk_reuse.md) — Cross-Rank Prefill Share & Draft Step-0 Top-K Reuse
- [two_level_block_max32_and_fused_kpool_select.md](two_level_block_max32_and_fused_kpool_select.md) — Two-Level `block_max32` Pruning, Fused `kpool_select`, Forced Windows & QSA Expand

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Cross-Rank Share & Draft Step-0 Top-K Reuse](cross_layer_and_draft_step0_topk_reuse.md) | **6/37** | `M`, `Parallelism (ADP)`, `Speculative Step` | 4 (2) | 3 (2) | 2 (1) | 4 (2) | 2 (1) |
| [Two-Level `block_max32` / Fused `kpool_select`](two_level_block_max32_and_fused_kpool_select.md) | **35/37** | `M`, `K_select`, `Boundary Fusion` | 33 (6) | 33 (6) | 32 (6) | 26 (6) | 10 (5) |
