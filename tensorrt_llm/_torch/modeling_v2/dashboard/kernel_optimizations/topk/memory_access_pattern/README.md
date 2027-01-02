<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Memory Access Pattern Optimization

- [ascending_key_order_remap_and_compact_rows.md](ascending_key_order_remap_and_compact_rows.md) — Ascending Key-Order Remap & Compact Latent-Row Packing
- [split_row_shared_block_table_and_nvfp4_indexk.md](split_row_shared_block_table_and_nvfp4_indexk.md) — Split-Row Shared Block Tables, `kpool`, NVFP4 Index-K & Shard Workspaces

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Ascending Key-Order Remap & Compact Rows](ascending_key_order_remap_and_compact_rows.md) | **11/24** | `M`, `K_select`, `KV Cache Locality` | 11 (3) | 10 (3) | 10 (3) | 10 (3) | 3 (2) |
| [Split-Row / `kpool` / NVFP4 Index-K](split_row_shared_block_table_and_nvfp4_indexk.md) | **16/37** | `Index-K Precision`, `Pooling (kpool=4)`, `M` | 16 (5) | 16 (5) | 16 (5) | 16 (5) | 16 (5) |
