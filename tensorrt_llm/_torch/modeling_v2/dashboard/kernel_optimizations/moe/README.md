<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Kernel Optimizations

Covers routing logits, Top-K/sort, routed grouped GEMMs, MegaMoE, fused FC12, shared experts, MoE finalize tails, and dual-die locality across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/moe/` ops, shared MoE backends, and consolidation candidates
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — Persistent small-M MoE & FC12, W4A8 2-CTA & compact GG2, tiered/split-K4 routers, MegaMoE & relaxed atomics
- [`overlap/`](overlap/README.md) — Aux-stream shared expert & Green Context 184/28 SM split, hoisted router on `o_proj`, die-local tile claims & cluster scheduling
- [`memory_access_pattern/`](memory_access_pattern/README.md) — Rubin dual-die sharding & placement, selective row zeroing & segmented quant, MegaMoE bucket heaps & linear scales
- [`memory_access_elimination/`](memory_access_elimination/README.md) — Router+TopK+Quant+Sort, MoE front & FC1+act+quant, MoE tail+AR+norm & Deferred Top-K Reduce, FC1 L2 prefetch & zero-copy handoff
- [`weight_preprocessing/`](weight_preprocessing/README.md) — NVFP4 FC1 global scale folding, MegaMoE & grouped expert weight packing, folded hoist router weights & placement tables
