<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Memory Access Pattern Optimization

- [host_resident_fd_shared_tables.md](host_resident_fd_shared_tables.md) — Host-Resident Zero-Copy `memfd` + `SCM_RIGHTS` Tables
- [lossless_12bit_lm_head_packing.md](lossless_12bit_lm_head_packing.md) — Lossless 12-Bit LM Head Packing
- [swapped_ab_and_row_strided_outputs.md](swapped_ab_and_row_strided_outputs.md) — Swapped-AB Tiles & Direct Row-Strided Outputs
- [swizzled_block_scales_r128c4_and_128x4.md](swizzled_block_scales_r128c4_and_128x4.md) — Swizzled `R128c4` UE8M0 & `128x4` NVFP4 Scale Layouts

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M`, `K` (`<=768` / `769..3584` / `>=4096`), and `N` (`<=512` / `513..8192` / `>=12288`) regimes.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` | `K` (`S / M / L`) | `N` (`S / M / W`) |
|---|---|---|---|---|---|---|---|---|---|
| [Host-Resident Zero-Copy `memfd` + `SCM_RIGHTS` Tables](host_resident_fd_shared_tables.md) | **5/47** | `Table N x K Footprint`, `Multi-Rank Topology` | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* | — | — |
| [Lossless 12-Bit LM Head Packing](lossless_12bit_lm_head_packing.md) | **6/44** | `M`, `N` (Vocab Width), `Arch` | 6 (1) | 0 | 0 | 0 | 0 | — | 0 / 0 / 6 (1) |
| [Swapped-AB Tiles & Direct Row-Strided Outputs](swapped_ab_and_row_strided_outputs.md) | **18/48** | `M`, `N`, `Arch` | 18 (3) | 18 (3) | 12 (3) | 6 (1) | 6 (1) | — | 0 / 18 (3) / 13 (2) |
| [Weight Load-Time Block-Scale Swizzle (`128x4` / K-major / `32x4x4` atoms)](swizzled_block_scales_r128c4_and_128x4.md) | **35/47** | `Quant Precision`, `Arch` (`M`-invariant load-time transform) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* | — | — |
| [Runtime Activation Block-Scale Swizzle (`R128c4` UE8M0 / `128x4` NVFP4)](swizzled_block_scales_r128c4_and_128x4.md) | **30/36** | `M`, `Consumer Role (Dense vs MoE)`, `Precision`, `Arch` | 28 (8) | 28 (8) | 25 (8) | 9 (7) | 11 (8) | — | — |
