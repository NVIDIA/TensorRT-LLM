<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Memory Access Pattern Optimization

- **DFlash2 Sliding-Window Ring & Unified Draft Pool Layout**:
  - `kimi_k31` (`dflash2_ring.py`, `dflash2_draft_pages.py`, `dflash2_window_rows.py`, `draft_context_cache.py` FP8 E4M3 context latents): organizes drafter context latents into fixed sliding-window rings inside unified `KVCacheManagerV2` pages (`UnifiedDraftCacheMixin`).
- **Helix CP Draft Context Sharding**:
  - `kimi_k31/helix8` (`helix_draft_shard.py`, `rubin_dflash2_window_plan.py`) & `kimi_k3_vl` (`helix_paged_latent.py`): maps draft context pages cleanly per CP rank for split-KV window attention (`rubin_dflash2_window_triton.py`) followed by LSE combine.
- **Zero-Copy Tail Residual Staging (`MEMCPY86K` / `dspark_tailfold.py`)**:
  - `minimax_m3_1/tp2` & `tp4`: lays out the drafter's layer-0 residual stream directly inside the target's captured output buffer region, eliminating extra layer-0 copies.
- **Direct Block-Table Decode & Refresh (`dspark_block_tables.py`)**:
  - `minimax_m3` & `kimi_k31` (`decode_draft_block_table.py`): unpacks compact draft block offsets straight into device page tables in place.
