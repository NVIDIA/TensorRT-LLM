<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Algorithm & Instruction Selection

- [megamoe_and_relaxed_sys_atomics.md](megamoe_and_relaxed_sys_atomics.md) — MegaMoE (`MEGAMOE_CUTEDSL`) & System-Scope Atomic Synchronization
- [persistent_small_m_moe_and_fc12.md](persistent_small_m_moe_and_fc12.md) — Persistent Small-M MoE & Fused FC12 Kernels
- [precision_tiered_and_splitk4_routers.md](precision_tiered_and_splitk4_routers.md) — Precision-Tiered, Exact-Match & Split-K4 Router GEMMs
- [w4a8_2cta_and_compact_prefill_grouped_gemm.md](w4a8_2cta_and_compact_prefill_grouped_gemm.md) — W4A8 2-CTA (`cta_group::2`) & Compact-M128 Prefill Grouped GEMMs

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [MegaMoE (`MEGAMOE_CUTEDSL` + Sys Atomics)](megamoe_and_relaxed_sys_atomics.md) | **6/15** | `Parallelism (DEP)`, `M`, `Arch` | 6 (5) | 6 (5) | 6 (5) | 5 (4) | 1 (1) |
| [Small-M Persistent MoE & Fused FC12](persistent_small_m_moe_and_fc12.md) | **21/44** | `M`, `Weight Streaming (TP/EP)`, `Arch` | 21 (6) | 12 (5) | 9 (3) | 0 | 0 |
| [Precision-Tiered / Split-K4 Router GEMMs](precision_tiered_and_splitk4_routers.md) | **17/48** | `M`, `E (Num Experts)`, `Arch` | 17 (5) | 17 (5) | 14 (5) | 4 (2) | 1 (1) |
| [W4A8 2-CTA / Compact-M128 Grouped GEMM](w4a8_2cta_and_compact_prefill_grouped_gemm.md) | **8/48** | `M` (Wide Decode/Prefill), `Quant Precision`, `Arch` | 3 (1) | 3 (1) | 3 (1) | 8 (5) | 8 (5) |
