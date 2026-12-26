<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Memory Access Elimination

- [fused_moe_front_and_fc1_act_quant.md](fused_moe_front_and_fc1_act_quant.md) — Fused MoE Front & FC1 Gather + Grouped GEMM + Activation + Quant
- [fused_router_topk_quant_sort.md](fused_router_topk_quant_sort.md) — Single-Launch Router + Top-K + Quant + Sort
- [moe_fc1_l2_prefetch_and_zero_copy_router_handoff.md](moe_fc1_l2_prefetch_and_zero_copy_router_handoff.md) — FC1 Weight L2 Prefetch & Zero-Copy Router / Handoff Buffers
- [moe_tail_finalize_ar_norm_and_deferred_topk.md](moe_tail_finalize_ar_norm_and_deferred_topk.md) — MoE Tail + Shared + AllReduce + Norm Megakernels & Deferred Top-K Reduce

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Fused MoE Front (Latent+Router+Shared)](fused_moe_front_and_fc1_act_quant.md) | **7/14** | `M`, `Latent MoE Architecture`, `Arch` | 7 (2) | 1 (1) | 0 | 0 | 0 |
| [Fused MoE FC1 (`gather+GG+Act+Requant`)](fused_moe_front_and_fc1_act_quant.md) | **10/48** | `M`, `Quant Precision`, `Backend (CUTEDSL vs MegaMoE)` | 9 (3) | 9 (3) | 3 (2) | 1 (1) | 2 (2) |
| [Fused Router + Top-K + Quant + Sort](fused_router_topk_quant_sort.md) | **24/48** | `M`, `E (Num Experts)`, `Top-K`, `Quant Precision` | 23 (6) | 22 (5) | 19 (5) | 8 (4) | 3 (3) |
| [FC1 L2 Prefetch & Zero-Copy Router Handoff](moe_fc1_l2_prefetch_and_zero_copy_router_handoff.md) | **6/48** | `M`, `Expert Weight Bytes / L2`, `Arch` | 4 (2) | 3 (2) | 2 (2) | 1 (1) | 2 (1) |
| [MoE Tail + Shared + AR + Norm / Deferred Top-K](moe_tail_finalize_ar_norm_and_deferred_topk.md) | **23/39** | `M`, `Shared Expert`, `Parallelism (TP vs DEP)` | 23 (5) | 21 (5) | 9 (3) | 4 (3) | 2 (1) |
