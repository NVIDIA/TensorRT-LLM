<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Overlap

- [pdl_early_trigger_on_attn_boundaries.md](pdl_early_trigger_on_attn_boundaries.md) — PDL Pre-Wait & Early Trigger on Norm / Producer Kernels
- [qkv_and_kda_aux_stream_forks.md](qkv_and_kda_aux_stream_forks.md) — Multi-Stream QKV / Indexer / KDA Forks
- [warp_specialized_kda_and_producer_phases.md](warp_specialized_kda_and_producer_phases.md) — Warp-Specialized KDA, Producer Phases & SM Co-Scheduling

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [PDL Early Trigger on Attn Boundaries](pdl_early_trigger_on_attn_boundaries.md) | **18/49** | `M`, `Arch` | 18 (6) | 16 (5) | 5 (2) | 0 | 0 |
| [Multi-Stream QKV / Indexer / KDA Forks](qkv_and_kda_aux_stream_forks.md) | **27/49** | `M`, `Dual Branch Independence`, `Arch` | 27 (5) | 27 (5) | 26 (4) | 18 (2) | 12 (2) |
| [Warp-Specialized KDA & Producer Phases](warp_specialized_kda_and_producer_phases.md) | **4/44** | `M` (`<= 8..22`), `SM Co-Sharing`, `Arch` | 4 (3) | 2 (2) | 0 | 0 | 0 |
