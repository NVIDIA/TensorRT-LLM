<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer Kernel Optimizations

Covers paged MQA / indexer logit scoring, Top-K selection (`K=16..2048`), candidate block filtering, key-sharded distributed Top-K, and index remapping/compaction across Modeling V2.

- [standard_ops.md](standard_ops.md) — Shared engine Top-K / DeepGEMM MQA kernels and where unified ops work vs. where fused boundaries differ
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — Self-sampling GVR vs. Radix, small-K group-bound register select, distributed key-sharded/histogram Top-K, CuTe DSL & UMMA scorers
- [`overlap/`](overlap/README.md) — Async `publish_stream` candidate emission & schedule construction, PDL early trigger & `q_b` SM co-sharing
- [`memory_access_pattern/`](memory_access_pattern/README.md) — Ascending key-order remap & compact rows, split-row shared block tables, NVFP4 index-K & `kpool`
- [`memory_access_elimination/`](memory_access_elimination/README.md) — Two-level `block_max32` pruning & fused `kpool_select`, cross-rank/draft step-0 Top-K reuse
- [`weight_preprocessing/`](weight_preprocessing/README.md) — Folded indexer projections (`kv_a+wk+wp`, `q_b+wq_b`) & static SWA/forced-window tables
