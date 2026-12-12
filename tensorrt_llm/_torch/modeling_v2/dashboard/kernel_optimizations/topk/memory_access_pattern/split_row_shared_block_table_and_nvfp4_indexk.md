<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Split-Row Shared Block Tables, `kpool`, NVFP4 Index-K & Shard Workspaces

Restructures verify/index key layouts to cut indexer HBM reads: sharing one block-table row across a request's `L` verify rows, quantizing index-K to NVFP4, grouping 4 tokens per `kpool`, or pruning shard workspaces.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All sparse-indexer models (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**16/49** Targets) — **71.4%** of eligible models / **43.2%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Verify steps (`rows_per_request = L > 1`, `split_rows=True`) | `csa2_indexer_decode.py` + `csa2_indexer_split_row.py` (reads each request's keys once for `L` queries) |
| `minimax_m3` | All 6 `m3_1_flash_*` targets | Decode & prefill when `indexer_kv_dtype="nvfp4"` | `msa/kernels/nvfp4_index_k.py` (2x smaller index-K cache vs. FP8) |
| `glm5_next` | All 4 `glm5_next` targets | All MLA layers (`glm_kpool_index_state_dim=288`, `kpool=4`) | `kpool_update.py` (4x narrower score table) |
| `kimi_k31` / `glm_moe_dsa` | `kimi_k31` (`sm_103__tep`, `helix8`), `glm_moe_dsa/tp8` | Distributed TP / Helix CP decode (`M <= 8/16/25`) | `dsa_key_shard_prune.py`, `cross_rank_workspace.py`, `cp_workspace.py` |
