<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual Kernel Optimizations

Covers 4-stream Manifold Hyper-Connections (mHC) with Sinkhorn normalization, AttnRes layer-group residual attention, and fused residual-add + RMSNorm / Gemma-RMSNorm boundaries across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/norm/` ops and `catalog/residual/` consolidation candidates
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — DeepGEMM mega-boundaries, 7-CTA cluster AttnRes, CUDA-core FP32 FMA mixers, persistent grids
- [overlap.md](overlap.md) — Lagged mHC coefficient split boundaries, side-stream mHC coefficients, PDL triggers
- [memory_access_pattern.md](memory_access_pattern.md) — 4-stream collapse/expand coalescing, 7-CTA 1024-column AttnRes slicing, mailbox hand-offs
- [memory_access_elimination.md](memory_access_elimination.md) — Post-map + Sinkhorn + Pre-map + RMSNorm + Quant + AR boundary fusions
- [weight_preprocessing.md](weight_preprocessing.md) — Load-time mHC / AttnRes parameter layouts and pre-folded mixer weights
