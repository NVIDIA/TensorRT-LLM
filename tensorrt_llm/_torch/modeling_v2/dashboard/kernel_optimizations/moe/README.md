<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Kernel Optimizations

Covers MoE routing, Top-K+quant+sort, persistent small-M FC12/MoE, grouped GEMMs, MegaMoE, dual-die locality, and finalize/AllReduce tails across Modeling V2.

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
| [Small-M Persistent MoE & Fused FC12](algorithm_and_instruction_selection/persistent_small_m_moe_and_fc12.md) | **21/44** | 21 (6) | 12 (5) | 9 (3) | 0 | 0 |
| [W4A8 2-CTA / Compact-M128 Grouped GEMM](algorithm_and_instruction_selection/w4a8_2cta_and_compact_prefill_grouped_gemm.md) | **8/48** | 3 (1) | 3 (1) | 3 (1) | 8 (5) | 8 (5) |
| [Precision-Tiered / Split-K4 Router GEMMs](algorithm_and_instruction_selection/precision_tiered_and_splitk4_routers.md) | **17/48** | 17 (5) | 17 (5) | 14 (5) | 4 (2) | 1 (1) |
| [MegaMoE (`MEGAMOE_CUTEDSL` + Sys Atomics)](algorithm_and_instruction_selection/megamoe_and_relaxed_sys_atomics.md) | **6/15** | 6 (5) | 6 (5) | 6 (5) | 5 (4) | 1 (1) |
| [`aux_stream` / Green Context SM Split](overlap/aux_stream_shared_expert_and_green_context_sm_split.md) | **24/48** | 21 (6) | 20 (5) | 21 (6) | 21 (6) | 17 (6) |
| [Hoisted Router on `o_proj` / Shared Trigger CTAs](overlap/hoisted_router_in_oproj_and_shared_trigger_ctas.md) | **3/35** | 3 (2) | 1 (1) | 0 | 0 | 0 |
| [Die-Local Tile Claim & Device Cluster Sched](overlap/die_local_tile_claim_and_expert_cluster_scheduling.md) | **7/48** | 7 (3) | 7 (3) | 6 (3) | 1 (1) | 1 (1) |
| [Rubin SM107 Dual-Die Expert Sharding](memory_access_pattern/rubin_dual_die_expert_sharding_and_placement.md) | **10/26** | 10 (3) | 7 (2) | 7 (2) | 1 (1) | 0 |
| [Selective Output Zeroing & Segmented Quant](memory_access_pattern/selective_row_zeroing_and_segmented_quant.md) | **4/48** | 4 (2) | 4 (2) | 4 (2) | 2 (2) | 1 (1) |
| [Bucketed Symmetric Heaps & `LINEAR` Scale](memory_access_pattern/megamoe_bucket_workspaces_and_linear_scale_contract.md) | **6/48** | 6 (4) | 5 (3) | 4 (3) | 4 (3) | 2 (2) |
| [Fused Router + Top-K + Quant + Sort](memory_access_elimination/fused_router_topk_quant_sort.md) | **24/48** | 23 (6) | 22 (5) | 19 (5) | 8 (4) | 3 (3) |
| [Fused MoE Front (Latent+Router+Shared)](memory_access_elimination/fused_moe_front_and_fc1_act_quant.md) | **7/14** | 7 (2) | 1 (1) | 0 | 0 | 0 |
| [Fused MoE FC1 (`gather+GG+Act+Requant`)](memory_access_elimination/fused_moe_front_and_fc1_act_quant.md) | **10/48** | 9 (3) | 9 (3) | 3 (2) | 1 (1) | 2 (2) |
| [MoE Tail + Shared + AR + Norm / Deferred Top-K](memory_access_elimination/moe_tail_finalize_ar_norm_and_deferred_topk.md) | **23/39** | 23 (5) | 21 (5) | 9 (3) | 4 (3) | 2 (1) |
| [FC1 L2 Prefetch & Zero-Copy Router Handoff](memory_access_elimination/moe_fc1_l2_prefetch_and_zero_copy_router_handoff.md) | **6/48** | 4 (2) | 3 (2) | 2 (2) | 1 (1) | 2 (1) |
| [NVFP4 FC1 Global Scale Folding](weight_preprocessing/nvfp4_fc1_global_scale_folding.md) | **13/40** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [MegaMoE & Grouped-Expert Weight Packing](weight_preprocessing/megamoe_and_grouped_expert_weight_packing.md) | **16/48** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Hoist Router Folding & EPLB Placement Tables](weight_preprocessing/folded_hoist_router_weights_and_placement_tables.md) | **4/48** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |

## Execution Slots & Composability Map

| Execution Slot / Role | Mutually Exclusive Alternatives (Pick 1 per MoE Layer) | Composable Modifiers (Stackable Across Slots) |
|---|---|---|
| **Router + Dispatch Front** | `Fused Router+TopK+Quant+Sort` \| `Fused MoE Front` (Latent MoE) \| `Hoisted Router on o_proj` (`tp4c1` `M=8`) \| `Precision-Tiered Router` + separate quant | `Folded Hoist / EPLB Placement Tables`, `LINEAR Activation Scale` (`48/49` routed MoE paths), `NVFP4 FC1 Global Scale Folding` |
| **Routed Expert Compute** | `Persistent Small-M MoE / FC12` (`M <= 8..64`) \| `MEGAMOE_CUTEDSL` (`DEP`) \| `W4A8 2-CTA / Compact Prefill` + `Fused MoE FC1` \| stock `fp4/mxe4m3_moe_runner` | `Rubin Dual-Die Expert Sharding` + `Die-Local Tile Claim` (`SM107`), `Selective Output Zeroing`, `FC1 Weight L2 Prefetch`, `MegaMoE Weight Packing` |
| **Shared Expert & Tail** | `aux_stream / Green Context 184-28 SM Split` \| `Inline MoE Tail + Shared + AR + Norm` \| `Deferred Top-K Reduce` (`DEP`) | `Bucketed Symmetric Heaps`, `st_relaxed_sys_b64` sync, `Async A2A Overlap` |

## Observed End-to-End Composition Chains

| Workload Regime | Representative Target | Composed MoE Optimization Stack |
|---|---|---|
| **Small-`M` TP Decode (`M <= 8..32`)** | `kimi_k31/sm_107__tep8`, `minimax_m3_1/tp4` | `moe_front` (or `Hoisted Router` at `M=8`) + `Persistent Small-M FC12` (`Rubin Dual-Die Sharding` + `Tile Claim`) + `MoE Tail + AR + Norm` |
| **DEP/EP Generation (`M = 1..256`)** | `deepseek_v41/dep`, `glm_moe_dsa/ht`, `kimi_k31/dep16` | `Fused Router+TopK+Quant+Sort` (`LINEAR` scale) → `MEGAMOE_CUTEDSL` (`Bucket Heaps` + `EPLB` + `Dual-Die Sharding` + `Deferred Top-K`) + `aux_stream Shared Expert` |
| **Prefill Grouped MoE (`M >= 65..16384`)** | `glm_moe_dsa/tep4`, `deepseek_v41/dep2`, `qwen4_exp` | `Segmented Quant` / `Selective Row Zeroing` → `Fused MoE FC1` + `Compact M128/256 Grouped GEMM` (`NVFP4 Scale Folding`) + `aux_stream Shared Expert` |

## `moe/` Dimension Notes

- **Parallelism (`DEP` vs `TP/TEP`)** separates `MEGAMOE_CUTEDSL` / `Selective Zero` / `EPLB` from `Small-M Persistent FC12` / `Hoisted Router` / `AllReduce Tail`.
- **Hardware Die Topology (`SM107`)** drives dual-die expert sharding (`rubin_die_locality`, `local_moe`) and warp-level `tile claim`.
