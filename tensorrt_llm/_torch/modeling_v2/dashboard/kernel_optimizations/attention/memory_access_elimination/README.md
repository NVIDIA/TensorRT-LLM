<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Memory Access Elimination

- [cross_rank_and_draft_indexer_reuse.md](cross_rank_and_draft_indexer_reuse.md) — Cross-Rank Prefill Share & Draft Step-0 Indexer Reuse
- [folded_vb_and_step_metadata_ops.md](folded_vb_and_step_metadata_ops.md) — Folded `v_b` Projection, Decode Metadata & CSA2 Compress Decode
- [fused_kda_gdn_conv_recurrence_norm.md](fused_kda_gdn_conv_recurrence_norm.md) — Fused Conv1d + KDA/GDN Recurrence + Gated RMSNorm
- [fused_qk_norm_rope_quant_kv_append.md](fused_qk_norm_rope_quant_kv_append.md) — Fused QK-Norm + RoPE + Quant + Cache Append
- [l2_prefetch_and_shared_indexer_schedule.md](l2_prefetch_and_shared_indexer_schedule.md) — Index-K L2 Prefetch & Shared Consumer Schedule

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Cross-Rank Share & Draft Step-0 Reuse](cross_rank_and_draft_indexer_reuse.md) | **10/37** | `SeqLen` (Prefix Share), `Speculative Step`, `Parallelism (ADP)` | 8 (3) | 7 (3) | 6 (2) | 8 (3) | 2 (1) |
| [Folded `v_b` / Decode Metadata & CSA2 Compress](folded_vb_and_step_metadata_ops.md) | **7/32** | `M`, `MLA Absorbed O-Proj` | 7 (3) | 7 (3) | 6 (2) | 4 (2) | 1 (1) |
| [Fused Conv1d + KDA/GDN Recurrence + Norm](fused_kda_gdn_conv_recurrence_norm.md) | **19/22** | `M`, `Linear Attn (KDA vs GDN)` | 19 (5) | 19 (5) | 19 (5) | 19 (5) | 19 (5) |
| [Fused QK-Norm + RoPE + Quant + KV Append](fused_qk_norm_rope_quant_kv_append.md) | **40/49** | `M`, `Attn Family`, `KV Cache Dtype` | 40 (9) | 40 (9) | 33 (8) | 33 (8) | 33 (8) |
| [Index-K / KDA L2 Prefetch](l2_prefetch_and_shared_indexer_schedule.md) | **4/44** | `M` (`<= 16..48`), `L2 Footprint`, `Arch` | 4 (3) | 3 (2) | 0 | 0 | 0 |
| [Shared Cross-Layer Indexer Schedule](l2_prefetch_and_shared_indexer_schedule.md) | **3/37** | `Sparse Indexer`, `Cross-Layer Sharing`, `M` | 3 (1) | 3 (1) | 3 (1) | 3 (1) | 3 (1) |
