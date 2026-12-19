<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer Kernel Optimizations

Covers FP8/FP4 paged MQA scoring, Self-Sampling GVR vs. Radix Top-K, Group-Bound Small-K Select, distributed key-sharded Top-K, and key-order remapping across Modeling V2.

- [standard_ops.md](standard_ops.md) — Existing `catalog/` / engine ops, proposed standalone `OpWrapper` candidates, and model-specific exclusions
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md)
- [`overlap/`](overlap/README.md)
- [`memory_access_pattern/`](memory_access_pattern/README.md)
- [`memory_access_elimination/`](memory_access_elimination/README.md)
- [`weight_preprocessing/`](weight_preprocessing/README.md)

## Cross-Optimization `M`-Spectrum Adoption Matrix

Counts below list **`Targets (Models)`** observed using each technique across token-row (`M`) regimes (out of **49** total Targets / **13** Model families).

| Optimization Technique | Adopted / Eligible | `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|---|---|
| [CuTe DSL / UMMA Paged MQA Scorers](algorithm_and_instruction_selection/cute_dsl_and_umma_mqa_scorers.md) | **27/37** | 27 (6) | 27 (6) | 27 (6) | 27 (6) | 27 (6) |
| [Distributed Key-Sharded / Histogram Top-K](algorithm_and_instruction_selection/distributed_key_sharded_and_histogram_topk.md) | **4/28** | 4 (2) | 3 (2) | 1 (1) | 0 | 0 |
| [Large-K (`512/2048`) GVR vs Radix Top-K](algorithm_and_instruction_selection/self_sampling_gvr_vs_radix_topk_large_k.md) | **25/26** | 23 (5) | 22 (5) | 22 (5) | 16 (5) | 8 (4) |
| [Small-K (`K=16`) Group-Bound Register Select](algorithm_and_instruction_selection/small_k_group_bound_register_select.md) | **9/13** | 7 (1) | 5 (1) | 5 (1) | 2 (1) | 2 (1) |
| [Async `publish_stream` & Schedule Overlap](overlap/async_candidate_publish_and_schedule_overlap.md) | **11/37** | 11 (3) | 11 (3) | 10 (2) | 10 (2) | 5 (2) |
| [PDL `early_trigger` & `q_b` SM Co-Sharing](overlap/pdl_early_trigger_and_qb_sm_cosharing.md) | **7/35** | 7 (2) | 0 | 0 | 0 | 0 |
| [Ascending Key-Order Remap & Compact Rows](memory_access_pattern/ascending_key_order_remap_and_compact_rows.md) | **11/24** | 11 (3) | 10 (3) | 10 (3) | 10 (3) | 3 (2) |
| [Split-Row / `kpool` / NVFP4 Index-K](memory_access_pattern/split_row_shared_block_table_and_nvfp4_indexk.md) | **16/37** | 16 (5) | 16 (5) | 16 (5) | 16 (5) | 16 (5) |
| [Cross-Rank Share & Draft Step-0 Top-K Reuse](memory_access_elimination/cross_layer_and_draft_step0_topk_reuse.md) | **6/37** | 4 (2) | 3 (2) | 2 (1) | 4 (2) | 2 (1) |
| [Two-Level `block_max32` / Fused `kpool_select`](memory_access_elimination/two_level_block_max32_and_fused_kpool_select.md) | **35/37** | 33 (6) | 33 (6) | 32 (6) | 26 (6) | 10 (5) |
| [Folded Indexer Weights & Static SWA Tables](weight_preprocessing/folded_indexer_projections_and_static_windows.md) | **24/37** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |

## Execution Slots & Composability Map

| Execution Slot / Role | Mutually Exclusive Alternatives (Pick 1 per Indexer Step) | Composable Modifiers (Stackable Across Slots) |
|---|---|---|
| **MQA Logit Scorer** | `CuTe DSL / UMMA Paged Scorer` (FP8/FP4) \| `deep_gemm.fp8_paged_mqa_logits` / `fp8_mqa_logits` | `Split-Row Shared Block Tables`, `NVFP4 Index-K`, `4-Token kpool`, `Folded Indexer Weights`, `Async publish_stream` |
| **Top-K Selection Kernel** | `Large-K Self-Sampling GVR` (`C >= 16K`, aligned) \| `4-Pass Radix Top-K` \| `Small-K Group-Bound Register Select` (`K=16`) \| `Distributed Key-Sharded Histogram Top-K` | `Two-Level block_max32 Pruning`, `Fused kpool_select` + `Forced Init/Local Windows`, `Ascending Key-Order Remap`, `PDL early_trigger / q_b SM Co-Sharing` |
| **Cross-Step / Rank Reuse** | `Full Recompute` \| `Draft Step-0 Top-K Reuse` \| `ADP Cross-Rank Prefix Share` | `Shared Cross-Layer Schedule` (`csa2`), `Compact Sparse Rows` |

## Observed End-to-End Composition Chains

| Workload Regime | Representative Target | Composed Top-K Optimization Stack |
|---|---|---|
| **Large-K MLA Decode (`K=2048`)** | `kimi_k31/dep16`, `deepseek_v41/dep` | `Async Schedule Overlap` + `CuTe DSL UMMA Scorer` (`block_max32` / `split_rows`) → `Self-Sampling GVR` (aligned) / `Radix` → `Ascending Key-Order Remap` |
| **Small-K MSA Decode (`K=16`)** | `minimax_m3_1/tp2`, `tp4` | `NVFP4 Index-K` + `CuTe DSL Score` (`T2SC`) → `m3_select_long_dsl` (`Group-Bound Register Select` + `Forced Windows` + `PDL early_trigger`) |
| **Pool-Compressed Indexer (`K=512`)** | `glm5_next/fp8_tp4`, `nvfp4_tp4` | `kpool=4` (`4×` narrower pool) + `Fused kpool_select` (`Radix + Expand + Compact`) |

## `topk/` Dimension Notes

- **`K_select` Granularity (`16` blocks vs. `512` pools vs. `2048` tokens)** splits Group-Bound Register Select from Self-Sampling GVR / Radix Top-K.
- **Key Sharding (`TP/Helix` vs. `ADP/Replicated`)** determines whether distributed threshold/histogram Top-K is needed.
