<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Weight & Parameter Preprocessing

- [absorbed_mla_kb_vb_repacking.md](absorbed_mla_kb_vb_repacking.md) — Load-Time Absorbed MLA `k_b` / `v_b` Stride Repacking
- [folded_mla_and_indexer_projections.md](folded_mla_and_indexer_projections.md) — Folded MLA + Indexer Projection Weights
- [precomputed_rope_tables_and_recipes.md](precomputed_rope_tables_and_recipes.md) — Precomputed RoPE Tables, Producer Constants & NVFP4 Recipes

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Absorbed MLA `k_b`/`v_b` Load Repacking](absorbed_mla_kb_vb_repacking.md) | **32/32** | `MLA Architecture` (`M`-invariant load-time transform) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Folded MLA + Indexer Weights](folded_mla_and_indexer_projections.md) | **12/31** | `MLA / Indexer / KDA Packing` (`M`-invariant load-time transform) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
| [Precomputed RoPE Tables & Recipes](precomputed_rope_tables_and_recipes.md) | **13/49** | `Static Init` (`M`-invariant precomputation) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
