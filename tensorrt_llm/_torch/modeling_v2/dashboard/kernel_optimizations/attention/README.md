<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention Kernel Optimizations

Covers MLA, Sparse MLA (DSA, MSA, CSA2, QSA), linear attention (KDA, GDN), RoPE, and FMHA/PrimTS kernels across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/attention/` ops and shared `_torch/` attention kernels
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — PrimTS 2-CTA, 16-CTA cluster LC2, query-union sparse MLA, non-absorbed context MHA, KDA/XQA selection
- [`overlap/`](overlap/README.md) — Multi-stream QKV/KDA forks, PDL early triggers on norms/producers, warp-specialized KDA & producer phases
- [`memory_access_pattern/`](memory_access_pattern/README.md) — 4-row TMA gather, head-major to row-major & head padding, compressed KV/SSM pools, `kpool` & `k2q` CSR
- [`memory_access_elimination/`](memory_access_elimination/README.md) — Fused QK-norm+RoPE+append, fused KDA/GDN conv+recurrence+norm, folded `v_b`/metadata, cross-rank/draft reuse, L2 prefetch
- [`weight_preprocessing/`](weight_preprocessing/README.md) — Absorbed `k_b`/`v_b` stride repacking, folded MLA+indexer projections, precomputed RoPE/NVFP4 recipes
