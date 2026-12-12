<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DFlash2 Sliding Rings, Helix Draft Pages, Zero-Copy Tail-Fold & Block-Table Decode

Stores drafter context latents in sliding-window rings inside unified KV manager pools (`UnifiedDraftCacheMixin`), aligns Helix CP draft pages, or aliases the target output buffer directly as the drafter's layer-0 residual stream.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Standalone block-drafter targets managing draft KV pools or zero-copy layer-0 draft buffers (`dflash_dspark`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**28/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (6), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**12/49** Targets) — **60.0%** of eligible models / **42.9%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | DFlash2 decode/context steps (`draft_len <= 7`) | `dflash2_ring.py`, `dflash2_draft_pages.py`, `draft_context_cache.py` (FP8 E4M3), `unified_draft_cache.py`, `helix_draft_shard.py` (`helix8`) |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16` | Helix CP draft generation (`M <= 16`) | `helix_paged_latent.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4` | Batch-1 DSpark decode steps (`MEMCPY86K` / `TAILFOLD`) | `dspark_tailfold.py` (layer-0 draft residual lives in target output buffer), `dspark_block_tables.py` |
| `kimi_k31` | All 7 `kimi_k31` targets | Draft block offset unpacking | `decode_draft_block_table.py` |
