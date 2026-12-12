<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Kernel Optimizations Dashboard

Contains both the [summary ranking statistics](static.md) and a fine-grained breakdown organized by operator module and optimization axis.

## Module Breakdown

Each module directory contains:
- `standard_ops.md`: regular, reusable standard ops (`catalog/` / shared `_torch/` ops and clean consolidation candidates)
- `algorithm_and_instruction_selection.md`: kernel algorithm variants, instruction selection (tcgen05/TMA/PTX/CuTe DSL vs. Triton/cuBLAS)
- `overlap.md`: intra-kernel warp specialization and inter-kernel stream / SM-partition / PDL overlap
- `memory_access_pattern.md`: HBM and SMEM data layouts, swizzling, tiling, and compressed representations
- `memory_access_elimination.md`: kernel fusions removing HBM round-trips, zero-copy paths, and L2 prefetch / reuse
- `weight_preprocessing.md`: load-time weight transforms, scale folding, recovery, and offline packing

| Module | Directory | Scope |
|---|---|---|
| Attention | [`attention/`](attention/README.md) | MLA, Sparse MLA/DSA/MSA/CSA2/QSA, KDA/GDN linear attention, RoPE, FMHA/PrimTS |
| Linear | [`linear/`](linear/README.md) | Low-M/TGV/Split-K GEMM, MXFP8/NVFP4/FP8 GEMV, LM Head, dense MLP |
| MoE | [`moe/`](moe/README.md) | Router, Top-K sort, grouped GEMM, FC12, MegaMoE, shared expert, MoE tail, die locality |
| mHC & Residual | [`mhc/`](mhc/README.md) | 4-stream Sinkhorn mHC, AttnRes, fused add+RMSNorm boundaries |
| Top-K & Indexer | [`topk/`](topk/README.md) | Paged MQA logits, GVR/Radix/Small-K Top-K, candidate block filter, remap/compact |
| AllToAll | [`alltoall/`](alltoall/README.md) | One-sided NVLink MoE A2A, Helix CP A2A, Engram peer exchange, SP/ADP row exchange |
| AllReduce & Comm | [`allreduce_and_comm/`](allreduce_and_comm/README.md) | Lamport/Multimem/MNNVL AR+Norm, Pure IPC (`Tp2ctxIpcWorkspace`), `AR_PUSH`, AllGather+Cast |
| Speculative & Sampling | [`speculative_and_sampling/`](speculative_and_sampling/README.md) | Multi-CTA softmax, deterministic top-p, vocab-parallel verify/Gumbel-max, Markov/DFlash2 kernels |
| Unclassified / Borderline | [`unclassified.md`](unclassified.md) | Optimizations outside or spanning the five axes (for follow-up triage) |
