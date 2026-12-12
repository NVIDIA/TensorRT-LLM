<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention Kernel Optimizations

Covers MLA, Sparse MLA (DSA, MSA, CSA2, QSA), linear attention (KDA, GDN), RoPE, and FMHA/PrimTS kernels across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/attention/` ops and shared `_torch/` attention kernels
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — Algorithm & instruction choices (PrimTS 2-CTA, 16-CTA cluster LC2, absorbed vs. non-absorbed MLA, UMMA/CuTe DSL vs. Triton)
- [overlap.md](overlap.md) — Warp specialization and inter-kernel multi-stream / PDL / event overlap
- [memory_access_pattern.md](memory_access_pattern.md) — Paged layouts, head-major vs. row-major staging, TMA 4-row gather, FP8/NVFP4/Q8KV4/int8 packed pools
- [memory_access_elimination.md](memory_access_elimination.md) — Fused QK-norm+RoPE+append, fused KDA conv+recurrence+norm, query-projection fusion, cross-rank prefill sharing
- [weight_preprocessing.md](weight_preprocessing.md) — Absorbed `k_b`/`v_b` layout transforms, precomputed RoPE tables, and scale pre-packing
