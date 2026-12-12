<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CuTe DSL, UMMA & Causal-Max Paged Indexer Scorers

Replaces or supplements DeepGEMM MQA scoring with custom Blackwell CuTe DSL, UMMA, or causal-max block-scoring kernels tailored to model-specific key formats (FP8, FP4, NVFP4, BF16 kpool).

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All sparse-indexer models (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**27/49** Targets) — **85.7%** of eligible models / **73.0%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | Decode/verify rows (`next_n * heads <= 256`) | `cute_dsl_fp8_paged_mqa_logits.py`, `rubin_fp8_paged_mqa_logits.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Decode (`rpr > 1`, `split_rows`) & context (`_TILE_ELEMS_CAP = 1<<28`) | `cute_dsl_fp4_paged_mqa_logits` (`csa2_indexer_decode.py`, `csa2_indexer_split_row.py`) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `B*T <= 256` (`kpool_score`); `nvfp4_tp4`: `T >= 1024` split | `kpool_score.py` (BF16 tensor-core dots), `csrc/kernels/kpool_umma.cu` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `tep4` | `tp8` `M <= 8/16`; `tep4` prefill/decode | `fp8_paged_mqa_logits_rows.py`, `_rowsplit.py`, `_cross_rank.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | Decode `M <= 48` (`INDEX_SCORE`, `T2SC` requests `<= 2`), `tp2ctx`/`dep2ctx` prefill | `m3_index_score.py`, `m3_index_score_t2sc.py`, `idx_scorer.py`, `m3_nvfp4_index_decode.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | Grouped decode `rows >= 8 * rpr` (`_INDEX_SCORES_CUTE_MIN_GROUPS=8`) | `qsa_paged_index_scores` |
