<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Kernel Optimizations Dashboard

Contains the [summary ranking statistics](static.md), the [Consolidated `catalog/` Operator Roadmap & Per-Target Standard Ops Audit](../catalog_roadmap.md), and a fine-grained breakdown organized by operator module, optimization-axis directory, and per-technique Markdown documents (with target adoption and active shape/row ranges).

## Module Breakdown

Each module directory contains:
- `standard_ops.md` — regular, reusable standard ops (`catalog/` / shared `_torch/` ops and clean consolidation candidates)
- `algorithm_and_instruction_selection/` — one `.md` per optimization technique covering algorithm/instruction choices
- `overlap/` — one `.md` per optimization technique covering intra-kernel warp/CTA overlap and inter-kernel stream/SM/PDL overlap
- `memory_access_pattern/` — one `.md` per optimization technique covering HBM/SMEM layouts, swizzling, tiling, and compressed formats
- `memory_access_elimination/` — one `.md` per optimization technique covering fusion, zero-copy paths, and L2 prefetch/reuse
- `weight_preprocessing/` — one `.md` per optimization technique covering load-time transforms, scale folding, recovery, and offline packing

| Module | Directory | Scope |
|---|---|---|
| Attention | [`attention/`](attention/README.md) | MLA, Sparse MLA/DSA/MSA/CSA2/QSA, KDA/GDN linear attention, RoPE, FMHA/PrimTS |
| Linear | [`linear/`](linear/README.md) | Low-M/TGV/Split-K GEMM, MXFP8/NVFP4/FP8 GEMV, LM Head, dense MLP |
| MoE | [`moe/`](moe/README.md) | Router, Top-K/Sort, grouped GEMM, FC12, MegaMoE, shared expert, MoE tail, die locality |
| mHC & Residual | [`mhc/`](mhc/README.md) | 4-stream Sinkhorn mHC, AttnRes, fused add+RMSNorm boundaries |
| Top-K & Indexer | [`topk/`](topk/README.md) | Paged MQA logits, GVR/Radix/Small-K Top-K, candidate block filter, remap/compact |
| Communication | [`communication/`](communication/README.md) | Lamport/Multimem/MNNVL AR+Norm, Pure IPC, `AR_PUSH`, NVLink MoE A2A, Helix A2A, Engram peer exchange |
| Speculative & Sampling | [`speculative_and_sampling/`](speculative_and_sampling/README.md) | Multi-CTA softmax, deterministic top-p, vocab-parallel verify/Gumbel-max, Markov/DFlash2 kernels |
| Unclassified / Borderline | [`unclassified.md`](unclassified.md) | Optimizations outside or spanning the five axes (for follow-up triage) |
