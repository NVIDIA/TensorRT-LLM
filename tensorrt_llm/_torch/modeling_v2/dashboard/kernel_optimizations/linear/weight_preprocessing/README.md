<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Weight & Table Preprocessing

- [lossless_12bit_coding_and_nvfp4_recipes.md](lossless_12bit_coding_and_nvfp4_recipes.md) — Load-Time 12-Bit Coding, Multi-Layout NVFP4 Recipes & Scale Swizzling
- [mxfp8_exact_bit_recovery_and_head_replicas.md](mxfp8_exact_bit_recovery_and_head_replicas.md) — MXFP8 Exact Bit-Recovery & Quantized Draft-Head Replicas

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M`, `K` (`<=768` / `769..3584` / `>=4096`), and `N` (`<=512` / `513..8192` / `>=12288`) regimes.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` | `K` (`S / M / L`) | `N` (`S / M / W`) |
|---|---|---|---|---|---|---|---|---|---|
| [Lossless 12-Bit `lm_head` Coding](lossless_12bit_coding_and_nvfp4_recipes.md) | **6/44** | `M`, `N` (Vocab Width), `Arch` | 6 (1) | 0 | 0 | 0 | 0 | — | 0 / 0 / 6 (1) |
| [Multi-Layout NVFP4 Weight Recipes & Scale Swizzling / Projection Packing](lossless_12bit_coding_and_nvfp4_recipes.md) | **7/49** | `M`-Ladder Weight Format, `N`-Packing, `Arch` | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* | — | — |
| [MXFP8 Exact Bit-Recovery & Quantized Draft-Head Replicas](mxfp8_exact_bit_recovery_and_head_replicas.md) | **6/49** | `Weight Precision Origin`, `N x K` Weight Bandwidth, `Arch` | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* | — | — |
