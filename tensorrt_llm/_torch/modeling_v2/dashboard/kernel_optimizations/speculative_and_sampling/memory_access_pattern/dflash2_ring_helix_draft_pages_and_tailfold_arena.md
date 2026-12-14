<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DFlash2 Sliding Rings, Helix Draft Pages, Zero-Copy Tail-Fold & Block-Table Decode

Stores drafter context latents in sliding-window rings inside unified KV manager pools (`UnifiedDraftCacheMixin`), aligns Helix CP draft pages, or aliases the target output buffer directly as the drafter's layer-0 residual stream.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Maintains rotating draft rings (`DFlash2`), speculative Helix KV pages, and zero-copy draft-step arenas (`TAILFOLD` / `MEMCPY86K`) to eliminate host/D2D page prep. (*Tracked dimensions*: `M` (`draft_len <= 7`), `Draft Family`, `Parallelism (Helix)`)
- **Eligibility Condition**: Targets supporting DFlash2/DSpark/Helix speculative state management.
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**28/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (6), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**12/49** Targets) — **60.0%** of eligible models / **42.9%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 12 (3) | 10 (2) | 7 (1) | 7 (1) | 0 |

- **Stratified by Architecture**: `SM100`: **2/4** | `SM103`: **4/10** | `SM107`: **10/18** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard engine `SpecWorker` draft KV page table copies (**16**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero-Copy Draft Arenas & Rotating Draft KV Pages**: Rotating `DFlash2` rings, Helix draft pages, and `TAILFOLD` (`MEMCPY86K`) zero-copy arenas eliminate host/D2D page-table and tensor staging copies.
- **Limitations, Resource Costs & Prerequisites**:
  - **Static Draft Buffer Footprint & Max DraftLen Limits**: Pre-allocates ring/arena memory for max `draft_len <= 7` and assumes fixed speculative step geometries.
- **Composable With**: `DFlash2 Block Verify`, `Helix CP MLA`, `One-Launch Markov Chain`, `spec_step_fold`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: standard engine `SpecWorker` dynamic draft KV page copies.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | DFlash2 decode/context steps (`draft_len <= 7`) | `dflash2_ring.py`, `dflash2_draft_pages.py`, `draft_context_cache.py` (FP8 E4M3), `unified_draft_cache.py`, `helix_draft_shard.py` (`helix8`) |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16` | Helix CP draft generation (`M <= 16`) | `helix_paged_latent.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4` | Batch-1 DSpark decode steps (`MEMCPY86K` / `TAILFOLD`) | `dspark_tailfold.py` (layer-0 draft residual lives in target output buffer), `dspark_block_tables.py` |
| `kimi_k31` | All 7 `kimi_k31` targets | Draft block offset unpacking | `decode_draft_block_table.py` |
