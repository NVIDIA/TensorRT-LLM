<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Overlap

- [async_engram_and_a2a_compute_overlap.md](async_engram_and_a2a_compute_overlap.md) — Async Engram Peer Exchange & MegaMoE / Helix A2A Overlap
- [producer_ar_push_and_pdl_release_policies.md](producer_ar_push_and_pdl_release_policies.md) — Producer `AR_PUSH`, PDL Release Policies & CTA Early-Exit ReduceScatter

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Async Engram & MegaMoE/Helix A2A Overlap](async_engram_and_a2a_compute_overlap.md) | **10/22** | `Parallelism (DEP/EP/Helix)`, `M`, `Stream Overlap` | 10 (5) | 10 (5) | 10 (5) | 6 (4) | 1 (1) |
| [Producer `AR_PUSH` & PDL Release Policies](producer_ar_push_and_pdl_release_policies.md) | **23/37** | `M`, `Parallelism (Attn-TP>1 / Helix)`, `Arch` | 23 (6) | 19 (5) | 10 (2) | 5 (2) | 4 (1) |
