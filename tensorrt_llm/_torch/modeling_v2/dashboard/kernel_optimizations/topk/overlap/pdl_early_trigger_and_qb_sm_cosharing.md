<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL `early_trigger` & `q_b` SM Co-Sharing

Triggers `griddepcontrol.launch_dependents()` mid-kernel right after reading row scores (`trigger_phase=1`) or restricts Top-K CTA count so it executes on the same SMs concurrently with `q_b`.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Sparse-indexer decode targets on SM100/103/107 (`sparse_idx` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**34/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**7/49** Targets) — **28.6%** of eligible models / **20.6%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107` TP) | `m3_select_long_dsl` `M <= 8` (`SELECT_LONG_TRIGGER_MAX_ROWS=8`, `blocks = 129..9216`); `m3_index_score` `<= 2` reqs (`INDEX_SCORE_EARLY_MAX_REQUESTS=2`) | `m3_select_long_dsl.py` (`early_trigger`, `trigger_phase=1`), `index_score_runtime.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Pure-TP full-context decode `M <= 8` | `_full_context_topk.py` (co-shares SMs with MLA `q_b` projection) |
