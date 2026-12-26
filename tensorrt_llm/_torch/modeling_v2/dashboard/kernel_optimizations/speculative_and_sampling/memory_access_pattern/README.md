<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Memory Access Pattern Optimization

- [dflash2_ring_helix_draft_pages_and_tailfold_arena.md](dflash2_ring_helix_draft_pages_and_tailfold_arena.md) — DFlash2 Sliding Rings, Helix Draft Pages, Zero-Copy Tail-Fold & Block-Table Decode

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [DFlash2 Rings / Helix Draft Pages / Tail-Fold](dflash2_ring_helix_draft_pages_and_tailfold_arena.md) | **12/28** | `M` (`draft_len <= 7`), `Draft Family`, `Parallelism (Helix)` | 12 (3) | 10 (2) | 7 (1) | 7 (1) | 0 |
