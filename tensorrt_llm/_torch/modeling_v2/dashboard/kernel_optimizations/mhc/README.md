<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual Kernel Optimizations

Covers 4-stream Manifold Hyper-Connections (mHC) with Sinkhorn normalization, AttnRes layer-group residual attention, and fused residual-add + RMSNorm / Gemma-RMSNorm boundaries across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/norm/` ops and `catalog/residual/` consolidation candidates
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — DeepGEMM mega-mHC boundaries, CUDA-core FP32 mixer & 7-CTA cluster / persistent AttnRes
- [`overlap/`](overlap/README.md) — Lagged mHC coefficient split boundaries on `aux_stream`, PDL early triggers on residual/norm boundaries
- [`memory_access_pattern/`](memory_access_pattern/README.md) — 4-stream `[T, 4, H]` layout, 7-CTA 1024-column slicing & Lamport mailbox AttnRes
- [`memory_access_elimination/`](memory_access_elimination/README.md) — Lagged post+Sinkhorn+pre+norm fusion, AttnRes+AR+norm fusion, fused add+norm+quant & token-major norm
- [`weight_preprocessing/`](weight_preprocessing/README.md) — Load-time mHC mixer weight packing, AttnRes snapshot group tables, folded hoist post-norm weights
