<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Algorithm & Instruction Selection

- [cute_dsl_and_umma_mqa_scorers.md](cute_dsl_and_umma_mqa_scorers.md) — CuTe DSL, UMMA & Causal-Max Paged Indexer Scorers
- [distributed_key_sharded_and_histogram_topk.md](distributed_key_sharded_and_histogram_topk.md) — Distributed Key-Sharded & MNNVL Histogram Top-K
- [self_sampling_gvr_vs_radix_topk_large_k.md](self_sampling_gvr_vs_radix_topk_large_k.md) — Large-K (`512/2048`) Self-Sampling GVR vs. Multi-Pass Radix Top-K
- [small_k_group_bound_register_select.md](small_k_group_bound_register_select.md) — Small-K (`K=16`) 384-Thread Group-Bound Register Select

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [CuTe DSL / UMMA Paged MQA Scorers](cute_dsl_and_umma_mqa_scorers.md) | **27/37** | `M`, `KV Width (C)`, `Score Quant (FP8/FP4)` | 27 (6) | 27 (6) | 27 (6) | 27 (6) | 27 (6) |
| [Distributed Key-Sharded / Histogram Top-K](distributed_key_sharded_and_histogram_topk.md) | **4/28** | `Parallelism (TP/Helix)`, `M` (`<= 8..25`), `K_select=2048` | 4 (2) | 3 (2) | 1 (1) | 0 | 0 |
| [Large-K (`512/2048`) GVR vs Radix Top-K](self_sampling_gvr_vs_radix_topk_large_k.md) | **25/26** | `K_select (512/2048)`, `C (SeqLen Width)`, `M` | 23 (5) | 22 (5) | 22 (5) | 16 (5) | 8 (4) |
| [Small-K (`K=16`) Group-Bound Register Select](small_k_group_bound_register_select.md) | **9/13** | `K_select (= 16)`, `Block Count (129..9216)`, `M` | 7 (1) | 5 (1) | 5 (1) | 2 (1) | 2 (1) |
