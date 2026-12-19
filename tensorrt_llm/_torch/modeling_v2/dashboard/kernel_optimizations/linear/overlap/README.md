<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Overlap

- [pdl_gemm_prewait_and_early_release.md](pdl_gemm_prewait_and_early_release.md) — PDL Pre-Wait Weight Streaming & Early Release
- [tma_tmem_persistent_pipelines_and_router_co_schedule.md](tma_tmem_persistent_pipelines_and_router_co_schedule.md) — Persistent TMA/TMEM Pipelines & `o_proj` Router Co-Scheduling
- [ugpu_die_locality_scheduling.md](ugpu_die_locality_scheduling.md) — Rubin VR200 uGPU SM-Domain Locality Scheduling

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M`, `K` (`<=768` / `769..3584` / `>=4096`), and `N` (`<=512` / `513..8192` / `>=12288`) regimes.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` | `K` (`S / M / L`) | `N` (`S / M / W`) |
|---|---|---|---|---|---|---|---|---|---|
| [PDL Pre-Wait Weight Streaming & Early Release](pdl_gemm_prewait_and_early_release.md) | **29/49** | `M`, `K` (Weight Bytes), `Arch` | 29 (8) | 28 (8) | 18 (5) | 1 (1) | 1 (1) | 13 (2) / 28 (7) / 29 (8) | — |
| [Persistent TMA/TMEM Pipelines & `o_proj` Router Co-Scheduling](tma_tmem_persistent_pipelines_and_router_co_schedule.md) | **11/48** | `M`, `K`, `N`, `Arch` | 11 (3) | 11 (3) | 5 (3) | 3 (2) | 3 (2) | 5 (2) / 11 (3) / 10 (2) | 2 (2) / 11 (3) / 5 (1) |
| [Rubin VR200 uGPU SM-Domain Locality Scheduling](ugpu_die_locality_scheduling.md) | **4/26** | `Arch (SM107)`, `M`, `N` | 4 (1) | 4 (1) | 1 (1) | 0 | 0 | — | 0 / 4 (1) / 2 (1) |
