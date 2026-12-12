<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Algorithm & Instruction Selection

- [self_sampling_gvr_vs_radix_topk_large_k.md](self_sampling_gvr_vs_radix_topk_large_k.md) — Large-K (`512/2048`) Self-Sampling GVR vs. Multi-Pass Radix Top-K
- [small_k_group_bound_register_select.md](small_k_group_bound_register_select.md) — Small-K (`K=16`) 384-Thread Group-Bound Register Select
- [distributed_key_sharded_and_histogram_topk.md](distributed_key_sharded_and_histogram_topk.md) — Distributed Key-Sharded & MNNVL Histogram Top-K
- [cute_dsl_and_umma_mqa_scorers.md](cute_dsl_and_umma_mqa_scorers.md) — CuTe DSL, UMMA & Causal-Max Paged Indexer Scorers
