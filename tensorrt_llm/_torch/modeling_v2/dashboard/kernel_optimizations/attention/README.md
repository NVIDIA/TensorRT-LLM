<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention Kernel Optimizations

Covers MLA decode/prefill, Sparse Indexer/DSA, KDA/GDN linear attention, GQA, paged KV/SSM compression, and RoPE/KV-append fusions across Modeling V2.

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
| [KDA Mixed-Prec / Segment Prefill & XQA](algorithm_and_instruction_selection/kda_mixed_precision_and_segment_prefill.md) | **18/27** | 16 (4) | 16 (4) | 16 (4) | 18 (5) | 18 (5) |
| [16-CTA Clustered Sparse / FP4 MLA Decode](algorithm_and_instruction_selection/multi_cta_clustered_sparse_decode.md) | **11/39** | 11 (2) | 11 (2) | 6 (1) | 6 (1) | 0 |
| [Non-Absorbed Context MHA vs Decode MQA](algorithm_and_instruction_selection/non_absorbed_prefill_mha.md) | **12/32** | 0 | 0 | 0 | 12 (3) | 12 (3) |
| [PrimTS 2-CTA & Split-KV MLA Decode](algorithm_and_instruction_selection/primts_splitk_and_2cta_mla.md) | **8/44** | 8 (3) | 8 (3) | 5 (1) | 0 | 0 |
| [Query-Group Union Sparse MLA (MTP/Verify)](algorithm_and_instruction_selection/query_group_union_sparse_mla.md) | **2/23** | 2 (2) | 2 (2) | 1 (1) | 0 | 0 |
| [PDL Early Trigger on Attn Boundaries](overlap/pdl_early_trigger_on_attn_boundaries.md) | **18/49** | 18 (6) | 16 (5) | 5 (2) | 0 | 0 |
| [Multi-Stream QKV / Indexer / KDA Forks](overlap/qkv_and_kda_aux_stream_forks.md) | **27/49** | 27 (5) | 27 (5) | 26 (4) | 18 (2) | 12 (2) |
| [Warp-Specialized KDA & Producer Phases](overlap/warp_specialized_kda_and_producer_phases.md) | **4/44** | 4 (3) | 2 (2) | 0 | 0 | 0 |
| [Compressed KV / Index-K / SSM Pool Layouts](memory_access_pattern/compressed_kv_and_ssm_pool_layouts.md) | **25/49** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Head-Major Cast & Query Head Padding (`64/128`)](memory_access_pattern/head_major_to_row_major_and_head_padding.md) | **5/32** | 5 (3) | 5 (3) | 5 (3) | 5 (3) | 5 (3) |
| [4-Token `kpool` & AOT Reverse `k2q` CSR](memory_access_pattern/kpool_4token_grouping_and_reverse_k2q_csr.md) | **15/37** | 4 (1) | 4 (1) | 4 (1) | 15 (2) | 15 (2) |
| [4-Row TMA Gather & Bank-Free Staging](memory_access_pattern/tma_4row_gather_and_shared_bank_staging.md) | **3/24** | 1 (1) | 1 (1) | 1 (1) | 2 (1) | 2 (1) |
| [Cross-Rank Share & Draft Step-0 Reuse](memory_access_elimination/cross_rank_and_draft_indexer_reuse.md) | **10/37** | 8 (3) | 7 (3) | 6 (2) | 8 (3) | 2 (1) |
| [Folded `v_b` / Decode Metadata & CSA2 Compress](memory_access_elimination/folded_vb_and_step_metadata_ops.md) | **7/32** | 7 (3) | 7 (3) | 6 (2) | 4 (2) | 1 (1) |
| [Fused Conv1d + KDA/GDN Recurrence + Norm](memory_access_elimination/fused_kda_gdn_conv_recurrence_norm.md) | **19/22** | 19 (5) | 19 (5) | 19 (5) | 19 (5) | 19 (5) |
| [Fused QK-Norm + RoPE + Quant + KV Append](memory_access_elimination/fused_qk_norm_rope_quant_kv_append.md) | **40/49** | 40 (9) | 40 (9) | 33 (8) | 33 (8) | 33 (8) |
| [Index-K / KDA L2 Prefetch](memory_access_elimination/l2_prefetch_and_shared_indexer_schedule.md) | **4/44** | 4 (3) | 3 (2) | 0 | 0 | 0 |
| [Shared Cross-Layer Indexer Schedule](memory_access_elimination/l2_prefetch_and_shared_indexer_schedule.md) | **3/37** | 3 (1) | 3 (1) | 3 (1) | 3 (1) | 3 (1) |
| [Absorbed MLA `k_b`/`v_b` Load Repacking](weight_preprocessing/absorbed_mla_kb_vb_repacking.md) | **32/32** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Folded MLA + Indexer Weights](weight_preprocessing/folded_mla_and_indexer_projections.md) | **12/31** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Precomputed RoPE Tables & Recipes](weight_preprocessing/precomputed_rope_tables_and_recipes.md) | **13/49** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |

## Execution Slots & Composability Map

| Execution Slot / Role | Mutually Exclusive Alternatives (Pick 1 per Attention Call) | Composable Modifiers (Stackable Across Slots) |
|---|---|---|
| **MLA / Sparse Core Kernel** | `16-CTA Clustered Sparse Decode` (`M <= 16..128`) \| `PrimTS Split-KV / 2-CTA` \| `Query-Group Union` (MTP verify) \| `Non-Absorbed Context MHA` (`M > 64`) \| `TRTLLM-Gen` / `FlashMLA` | `Absorbed MLA k_b/v_b Repacking` (all decode), `Compressed KV / NVFP4 Index-K / Q8KV4`, `Head Padding (64/128)`, `4-Row TMA / Bank-Free Staging`, `PDL Early Trigger` |
| **Prologue & Metadata Prep** | `Multi-Stream QKV / Indexer Forks` \| `Single-GEMM Folded MLA+Indexer` (`qkva+wk+wp`) \| `Fused QK-Norm+RoPE+Quant+Append` | `Precomputed RoPE Tables`, `Index-K L2 Prefetch`, `Cross-Rank / Draft Step-0 Reuse`, `Shared Cross-Layer Schedule`, `Folded v_b` (`M <= 22`) |
| **Linear Attn (KDA / GDN)** | `Fused Conv1d+KDA/GDN+Norm` \| `Segment-Parallel KDA Prefill` \| `fla.ops.kda` / `SM120 XQA` | `Warp-Specialized KDA`, `Multi-Stream KDA Forks`, `Token-Major Gated RMSNorm`, `Compressed SSM Int8/Int16 State Pool` |

## Observed End-to-End Composition Chains

| Workload Regime | Representative Target | Composed Attention Optimization Stack |
|---|---|---|
| **Sparse MLA Decode (`M <= 16..48`)** | `minimax_m3_1/tp2`, `kimi_k3_vl/helix16` | `Absorbed k_b/v_b` + `Fused QK-Norm+RoPE+Append` + `NVFP4 Index-K` / `FP4 KV` + `16-CTA Clustered Decode` (`st.async` LSE) + `PDL Early Trigger` |
| **MTP Verify Sparse MLA (`M <= 64`)** | `glm_moe_dsa/tep4`, `glm5_next/nvfp4_tp4` | `Folded MLA+Indexer` (or `Multi-Stream MLA Fork`) + `kpool=4` + `Query-Group Union Sparse MLA` + `Draft Step-0 Reuse` |
| **Context Prefill (`M > 512`)** | `mistral_large4`, `deepseek_v41/dep2` | `Fused QK-Norm+RoPE+Append` + `Head Padding (64/128)` + `Bank-Free SMEM Staging` + `Non-Absorbed Context MHA` + `AOT Reverse k2q CSR` |

## `attention/` Dimension Notes

- **Attention Paradigm** (`MLA` [32 targets], `Sparse Indexer` [37 targets], `KDA` [18 targets], `GDN` [3 targets]) governs eligibility before token rows `M` or context length `SeqLen`.
- **Prefill (`> 512`) vs. Decode (`1..64`)** splits Non-Absorbed MHA (`d=128/256`) and KDA segment-parallel chunks from Absorbed MQA / 16-CTA Sparse Decode / Query-Group Union / PrimTS Split-KV.
