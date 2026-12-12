<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Memory Access Elimination

- [fused_router_topk_quant_sort.md](fused_router_topk_quant_sort.md) — Single-Launch Router + Top-K + Quant + Sort
- [fused_moe_front_and_fc1_act_quant.md](fused_moe_front_and_fc1_act_quant.md) — Fused MoE Front & FC1 Gather + Grouped GEMM + Activation + Quant
- [moe_tail_finalize_ar_norm_and_deferred_topk.md](moe_tail_finalize_ar_norm_and_deferred_topk.md) — MoE Tail + Shared + AllReduce + Norm Megakernels & Deferred Top-K Reduce
- [moe_fc1_l2_prefetch_and_zero_copy_router_handoff.md](moe_fc1_l2_prefetch_and_zero_copy_router_handoff.md) — FC1 Weight L2 Prefetch & Zero-Copy Router / Handoff Buffers
