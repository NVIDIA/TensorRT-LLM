<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Memory Access Pattern Optimization

- [compressed_kv_and_ssm_pool_layouts.md](compressed_kv_and_ssm_pool_layouts.md) — Compressed KV, Index-K, SSM Pools & Cold-Page Shards
- [head_major_to_row_major_and_head_padding.md](head_major_to_row_major_and_head_padding.md) — Head-Major to Row-Major Casts & Query Head Padding (`64/128`)
- [kpool_4token_grouping_and_reverse_k2q_csr.md](kpool_4token_grouping_and_reverse_k2q_csr.md) — 4-Token `kpool` Grouping & AOT Reverse `k2q` CSR
- [tma_4row_gather_and_shared_bank_staging.md](tma_4row_gather_and_shared_bank_staging.md) — Blackwell 4-Row TMA Gather & Bank-Conflict-Free Staging

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Compressed KV / Index-K / SSM Pool Layouts](compressed_kv_and_ssm_pool_layouts.md) | **25/49** | `SeqLen`, `KV Dtype (FP4/Q8KV4/NoPE)`, `Cache Bandwidth` | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Head-Major Cast & Query Head Padding (`64/128`)](head_major_to_row_major_and_head_padding.md) | **5/32** | `H (Heads/Rank < 64)`, `M`, `Backend Alignment` | 5 (3) | 5 (3) | 5 (3) | 5 (3) | 5 (3) |
| [4-Token `kpool` & AOT Reverse `k2q` CSR](kpool_4token_grouping_and_reverse_k2q_csr.md) | **15/37** | `M` (`Prefill` vs `Decode`), `Sparse Indexer`, `SeqLen` | 4 (1) | 4 (1) | 4 (1) | 15 (2) | 15 (2) |
| [4-Row TMA Gather & Bank-Free Staging](tma_4row_gather_and_shared_bank_staging.md) | **3/24** | `M` (`Decode` vs `Prefill`), `H (Heads)`, `Arch` | 1 (1) | 1 (1) | 1 (1) | 2 (1) | 2 (1) |
