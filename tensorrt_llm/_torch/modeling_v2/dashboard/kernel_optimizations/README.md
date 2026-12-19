<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Kernel Optimizations Dashboard

Contains the [summary ranking statistics](static.md), the [Consolidated `catalog/` Operator Roadmap & Per-Target Standard Ops Audit](../catalog_roadmap.md), [unclassified / cross-axis items](unclassified.md), and a fine-grained **7-module × 5-axis** breakdown across **95 technique pages (105 tracked statistical items)**.

## How Each Operator Module Is Structured

Every `<module>/` directory (`attention/`, `linear/`, `moe/`, `mhc/`, `topk/`, `communication/`, `speculative_and_sampling/`) follows one consistent layout:

1. **Module Homepage (`<module>/README.md`)**:
   - **Cross-Optimization `M`-Spectrum Adoption Matrix**: `Targets (Models)` observed across token-row regimes (`M = 1..8`, `9..32`, `33..64`, `65..512`, `> 512`, or `*(all M)*` for load-time transforms). (`linear/README.md` also provides a **Principle-Driven `K` & `N` Geometry Sensitivity Matrix**.)
   - **Execution Slots & Composability Map**: groups techniques by execution slot, separating **Mutually Exclusive Alternatives** (pick 1 per op/tensor) from **Composable Modifiers** that stack across slots.
   - **Observed End-to-End Composition Chains**: verified multi-optimization stacks observed in production targets across decode, verify, and prefill regimes.
2. **Standard Op & Roadmap View (`<module>/standard_ops.md`)**:
   - Lists existing `catalog/` / engine ops, proposed standalone `OpWrapper` consolidation candidates (`>= 2–3` families duplicating today), and model/fusion-coupled paths intentionally kept outside `catalog/`.
3. **Five Optimization-Axis Subdirectories (`<axis>/`)**:
   - `algorithm_and_instruction_selection/` — MMA/instruction choices, split-K, Swap-AB, GVR vs. Radix, cluster DSMEM, multi-CTA decode, etc.
   - `overlap/` — warp specialization, `aux_stream` / Green Context SM splits, PDL pre-wait & early triggers, uGPU die locality, SM co-scheduling.
   - `memory_access_pattern/` — `128x4`/`R128c4` vs. `LINEAR` scales, compressed KV/index-K/12-bit packing, `kpool`, dual-die sharding, ping-pong mailboxes.
   - `memory_access_elimination/` — epilogue/prologue pre-quant, `gate|up` activation fusion, `AR_PUSH`, `Sandwich` boundary fusions, L2 prefetch & reuse.
   - `weight_preprocessing/` — load-time scale swizzling, absorbed MLA `k_b`/`v_b` repacking, MXFP8 bit-recovery, multi-layout recipes, static tables.
   - Every `<axis>/README.md` opens with an **Axis Adoption & Dimension Summary** table across `M` (and `K`/`N` in `linear/`).
4. **Per-Technique Pages (`<axis>/<technique>.md`)** — standardized three-section anatomy:
   - **`## Eligibility & Adoption Statistics`**: *Governing Hardware Principle & Dimensions*, architectural *Eligibility Condition*, `Eligible` vs. `Adopted` (`Models/13` & `Targets/49`), `M` (and principle-driven `K`/`N`) regime tables, *Stratified by Architecture* (`SM100`/`103`/`107`/`120`) / *Parallelism* / *Vocab Sharding*, *Observed Alternative Paths* accounting for `Eligible - Adopted`, and *Observed Hardware Constraints & Measured Caveats*.
   - **`## Performance Gain Hypothesis & Resource Trade-offs`**: hardware/bandwidth/launch rationale (`Performance Gain Hypothesis`), resource costs & prerequisites (`Limitations, Resource Costs & Prerequisites`), `Composable With`, and `Slot-Exclusive / Resource-Contention Conflicts`.
   - **`## Target Adoption & Active Shape Ranges`**: target-by-target table of active shape cutoffs and source file paths.

## Module Directory Index

| Module | Directory | Technique Docs (Items) | Scope |
|---|---|---|---|
| Attention | [`attention/`](attention/README.md) | 20 (21) | MLA decode/prefill, Sparse MLA/DSA/MSA/CSA2/QSA, KDA/GDN linear attention, RoPE, FMHA/PrimTS |
| Linear | [`linear/`](linear/README.md) | 20 (25) | Low-M/TGV/Split-K GEMM, MXFP8/NVFP4/FP8 GEMV, Swap-AB, `split_acc`/`nacc`, LM Head, dense MLP |
| MoE | [`moe/`](moe/README.md) | 17 (18) | Router, Top-K/Sort, grouped GEMM, FC12, MegaMoE, shared expert, MoE tail, dual-die locality |
| mHC & Residual | [`mhc/`](mhc/README.md) | 9 (10) | 4-stream Sinkhorn mHC, AttnRes, Gemma norm (`1+w`), fused add+RMSNorm(+quant) boundaries |
| Top-K & Indexer | [`topk/`](topk/README.md) | 11 (11) | Paged MQA logits, GVR/Radix/Small-K Top-K, candidate block filter, remap/compact |
| Communication | [`communication/`](communication/README.md) | 10 (11) | Lamport/Multimem/MNNVL AR+Norm, Pure IPC, `AR_PUSH`, `st.async`, NVLink MoE A2A, Helix, Engram |
| Speculative & Sampling | [`speculative_and_sampling/`](speculative_and_sampling/README.md) | 8 (9) | Multi-CTA softmax, deterministic top-p, vocab-parallel verify/Gumbel-max, Markov/DFlash2 kernels |
| Unclassified / Borderline | [`unclassified.md`](unclassified.md) | — | Optimizations outside or spanning the five axes (AOT/pinned tactics, `StepProgram`, `SLOT`, rounding) |
