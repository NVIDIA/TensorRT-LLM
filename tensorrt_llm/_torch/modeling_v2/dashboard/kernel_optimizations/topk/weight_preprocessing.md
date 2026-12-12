<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Weight & Metadata Preprocessing

- **Pre-Packed Indexer Weights (`wk` / `weights_proj` / `wq_b`)**:
  - `glm_moe_dsa` (`self_attn_kv_a_proj_ix_fold_bf16.py`, `cute_dsl_indexer_pre_proj_split.py`, `cute_dsl_q_b_ix_wq_b.py`): merges indexer key/weight/Q projections into MLA weights at load time.
- **Precomputed SWA / Forced-Window & Candidate Metadata**:
  - `deepseek_v41` (`swa_tables.py`): precomputes static sliding-window index tables shared across all targets.
  - `minimax_m3` (`m3_select_long_dsl.py` / `m3_index_score.py`): pre-configures per-target `init_blocks`, `local_blocks`, and `schedule` plans during engine setup.
- **Indexer Query Weight Pre-Scaling Preparation**:
  - `kimi_k31` (`rubin_idx_weights.py`), `glm_moe_dsa` (`_indexer_prologue.py`): folds static attention/head scale factors with dynamic `q_s` weights cleanly before scoring.
