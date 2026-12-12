<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Kernel Optimizations

Covers routing logits, Top-K/sort, routed grouped GEMMs, MegaMoE, fused FC12, shared experts, MoE finalize tails, and dual-die locality across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/moe/` ops, shared MoE backends, and consolidation candidates
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — MegaMoE, FC12, W4A8 2-CTA `cta_group::2`, TF32 TC router, split-K4 router, weight-stream vs. persistent MoE
- [overlap.md](overlap.md) — Aux-stream shared expert, Green Context 184/28 SM split, Co-Run Band, die-local tile claim, cross-layer prefetch & router hoist
- [memory_access_pattern.md](memory_access_pattern.md) — Rubin dual-die split-N & alternating placement, `moe_fc1_kblock`, partial zeroing, compact M128 tiles
- [memory_access_elimination.md](memory_access_elimination.md) — Router+TopK+Quant+Sort, FC1+Act+FC2, MoE tail+AR+Norm megakernels, Deferred Top-K Reduce, L2 FC1 prefetch
- [weight_preprocessing.md](weight_preprocessing.md) — Load-time NVFP4 FC1 scale folding, MegaMoE expert/shared packing, `SFA_BULK` scale images, folded hoist router weights
