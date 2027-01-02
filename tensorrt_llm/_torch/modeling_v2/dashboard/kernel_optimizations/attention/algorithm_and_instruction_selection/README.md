<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Algorithm & Instruction Selection

- [kda_mixed_precision_and_segment_prefill.md](kda_mixed_precision_and_segment_prefill.md) — Mixed-Precision Triangular Inversion, Segment-Parallel KDA & SM120 XQA
- [multi_cta_clustered_sparse_decode.md](multi_cta_clustered_sparse_decode.md) — 16-CTA Clustered Sparse / FP4 MLA Decode
- [non_absorbed_prefill_mha.md](non_absorbed_prefill_mha.md) — Non-Absorbed Context MHA vs. Absorbed Decode MQA
- [primts_splitk_and_2cta_mla.md](primts_splitk_and_2cta_mla.md) — PrimTS 2-CTA & Split-KV MLA Decode
- [query_group_union_sparse_mla.md](query_group_union_sparse_mla.md) — Query-Group Union Sparse MLA (MTP / Verify)

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [KDA Mixed-Prec / Segment Prefill & XQA](kda_mixed_precision_and_segment_prefill.md) | **18/27** | `M` / `SeqLen`, `Attn Family (KDA/GDN/GQA)`, `Heads/Rank`, `Arch` | 16 (4) | 16 (4) | 16 (4) | 18 (5) | 18 (5) |
| [16-CTA Clustered Sparse / FP4 MLA Decode](multi_cta_clustered_sparse_decode.md) | **11/39** | `M` (`<= 16..128`), `KV Heads`, `Cluster Split`, `Arch` | 11 (2) | 11 (2) | 6 (1) | 6 (1) | 0 |
| [Non-Absorbed Context MHA vs Decode MQA](non_absorbed_prefill_mha.md) | **12/32** | `M` (`Prefill > 512`), `MLA Attention`, `Heads/Rank` | 0 | 0 | 0 | 12 (3) | 12 (3) |
| [PrimTS 2-CTA & Split-KV MLA Decode](primts_splitk_and_2cta_mla.md) | **8/44** | `M`, `SeqLen (KV Split)`, `Heads/Rank`, `Arch` | 8 (3) | 8 (3) | 5 (1) | 0 | 0 |
| [Query-Group Union Sparse MLA (MTP/Verify)](query_group_union_sparse_mla.md) | **2/23** | `M` (`Verify DraftLen > 1`), `Sparse Indexer`, `Heads` | 2 (2) | 2 (2) | 1 (1) | 0 | 0 |
