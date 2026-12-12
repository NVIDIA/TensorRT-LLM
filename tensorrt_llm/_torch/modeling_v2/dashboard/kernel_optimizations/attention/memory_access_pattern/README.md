<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Memory Access Pattern Optimization

- [tma_4row_gather_and_shared_bank_staging.md](tma_4row_gather_and_shared_bank_staging.md) — Blackwell 4-Row TMA Gather & Bank-Conflict-Free Staging
- [head_major_to_row_major_and_head_padding.md](head_major_to_row_major_and_head_padding.md) — Head-Major to Row-Major Casts & Query Head Padding (`64/128`)
- [compressed_kv_and_ssm_pool_layouts.md](compressed_kv_and_ssm_pool_layouts.md) — Compressed KV (`NVFP4 Index-K`, `Q8KV4`, `fp8_ds_mla`, `CSA2`), Cold-Page Shards & `int8` SSM Pools
- [kpool_4token_grouping_and_reverse_k2q_csr.md](kpool_4token_grouping_and_reverse_k2q_csr.md) — 4-Token `kpool` Grouping & AOT Reverse `k2q` CSR
