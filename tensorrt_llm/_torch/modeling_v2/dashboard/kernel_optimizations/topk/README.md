<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer Kernel Optimizations

Covers paged MQA / indexer logit scoring, Top-K selection (`K=16..2048`), candidate block filtering, key-sharded distributed Top-K, and index remapping/compaction across Modeling V2.

- [standard_ops.md](standard_ops.md) — Shared engine Top-K / DeepGEMM MQA kernels and where unified ops work vs. where fused boundaries differ
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — Self-sampling GVR vs. 4-pass Radix vs. 384-thread Group-Bound Top-16 vs. clustered QSA/FSEL
- [overlap.md](overlap.md) — Parallel `publish_stream` candidate emission, SM co-scheduling with `q_b`, PDL `early_trigger`
- [memory_access_pattern.md](memory_access_pattern.md) — Ascending `topk_order_remap`, 4-token `kpool` grouping, NVFP4 index-K cache, split-row single key pass
- [memory_access_elimination.md](memory_access_elimination.md) — Two-level `block_max32` pruning, fused `kpool_select+expand+compact`, cross-layer/draft Top-K reuse
- [weight_preprocessing.md](weight_preprocessing.md) — Pre-packed head weights (`wq_b` / `wk` / `weights_proj`) and static block/forced-window metadata
