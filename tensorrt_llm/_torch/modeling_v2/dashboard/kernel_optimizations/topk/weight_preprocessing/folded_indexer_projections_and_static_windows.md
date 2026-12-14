<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Folded Indexer Weights, Static SWA Tables & Forced-Window Configs

Pre-folds indexer projections (`wk`/`weights_proj`/`wq_b`) into adjacent MLA matrices, builds static SWA index tables, or precomputes head-scale & forced-window descriptors during setup.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Packs indexer projections alongside MLA/KV weights (`kv_a+wk+wp`), builds static SWA window tables, and precomputes `init/local` forced block masks at load (`M`-invariant). (*Tracked dimensions*: `Static Config / Load-Time` (`M`-invariant))
- **Eligibility Condition**: All sparse-indexer targets (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**24/49** Targets) — **57.1%** of eligible models / **64.9%** of eligible targets

- **Stratified by Architecture**: `SM100`: **2/8** | `SM103`: **11/18** | `SM107`: **15/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Dynamic per-step projection & window index construction (**13**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Runtime Window Masking & Single Activation Read**: Precomputing static SWA / `init_blocks` / `local_blocks` tables and folding `wk/wp` into `kv_a` removes per-step mask setup and redundant projection reads.
- **Limitations, Resource Costs & Prerequisites**:
  - **Static Window Assumption & Load-Time Coupling**: Assumes fixed sliding-window / anchor block policies across steps.
- **Composable With**: `Small-K Group-Bound Select`, `Two-Level block_max32`, `Packed QKV+Indexer Projections`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: dynamic per-step projection weights and runtime sliding-window mask construction.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ll` | `ll` `M <= 8`; `tep4` decode `M <= 64` & prefill | `self_attn_kv_a_proj_ix_fold_bf16.py`, `cute_dsl_q_b_ix_wq_b.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | All SWA + CSA2 steps (`_WINDOW_ROWS=128`) | `swa_tables.py` static window lookup tables |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | `blocks = 129..9216`, `M <= 48` / prefill | Static `init_blocks`, `local_blocks`, and `schedule` tables |
| `kimi_k31` | All 7 `kimi_k31` targets | All DSA indexer calls (`index_rope_dim=0`) | `rubin_idx_weights.py` + `dsa_packed_proj.py` |
