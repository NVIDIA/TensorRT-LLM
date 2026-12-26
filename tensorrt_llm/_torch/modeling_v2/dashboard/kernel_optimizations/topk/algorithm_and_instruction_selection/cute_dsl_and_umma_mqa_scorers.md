<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CuTe DSL, UMMA & Causal-Max Paged Indexer Scorers

Replaces or supplements DeepGEMM MQA scoring with custom Blackwell CuTe DSL, UMMA, or causal-max block-scoring kernels tailored to model-specific key formats (FP8, FP4, NVFP4, BF16 kpool).

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Splits query-row / page scoring across `tcgen05` UMMA tiles and injects causal-max metadata or `split_rows` to saturate SMs across both decode and context. (*Tracked dimensions*: `M`, `KV Width (C)`, `Score Quant (FP8/FP4)`)
- **Eligibility Condition**: Models with a Sparse Indexer (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**27/49** Targets) — **85.7%** of eligible models / **73.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 27 (6) | 27 (6) | 27 (6) | 27 (6) | 27 (6) |

- **Stratified by Architecture**: `SM100`: **6/8** | `SM103`: **15/18** | `SM107`: **16/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `deep_gemm` `fp8_paged_mqa_logits` / `fp8_mqa_logits` (`mistral_large4` [6], `glm5_next` defaults [2], `glm_moe_dsa` SM107 [2]) (**10**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen4_exp`: CuTe scorer kicks in at `rows >= 8 * rpr` (`_INDEX_SCORES_CUTE_MIN_GROUPS=8`); `deepseek_v41`: `_TILE_ELEMS_CAP = 1<<28`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Tensor Core UMMA Scoring Throughput**: Running paged MQA index logits on Blackwell `tcgen05` UMMA tiles (FP8 or FP4) with `split_rows` / causal-max metadata saturates Tensor Cores across both low-M decode (`rpr > 1`) and prefill.
- **Limitations, Resource Costs & Prerequisites**:
  - **High Score-Buffer Footprint & Tile Caps**: Needs scratch space bounded by `_TILE_ELEMS_CAP` (`1<<28`), and tiny batches (`rows < 8 * rpr`) can under-fill UMMA tiles without row splitting.
- **Composable With**: `Two-Level block_max32`, `Split-Row / kpool / NVFP4 Index-K`, `Async Candidate Publish`, `Self-Sampling GVR / Radix Top-K`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same scoring call): `deep_gemm.fp8_paged_mqa_logits` / `fp8_mqa_logits`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | Decode/verify rows (`next_n * heads <= 256`) | `cute_dsl_fp8_paged_mqa_logits.py`, `rubin_fp8_paged_mqa_logits.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Decode (`rpr > 1`, `split_rows`) & context (`_TILE_ELEMS_CAP = 1<<28`) | `cute_dsl_fp4_paged_mqa_logits` (`csa2_indexer_decode.py`, `csa2_indexer_split_row.py`) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `B*T <= 256` (`kpool_score`); `nvfp4_tp4`: `T >= 1024` split | `kpool_score.py` (BF16 tensor-core dots), `csrc/kernels/kpool_umma.cu` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `tep4` | `tp8` `M <= 8/16`; `tep4` prefill/decode | `fp8_paged_mqa_logits_rows.py`, `_rowsplit.py`, `_cross_rank.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | Decode `M <= 48` (`INDEX_SCORE`, `T2SC` requests `<= 2`), `tp2ctx`/`dep2ctx` prefill | `m3_index_score.py`, `m3_index_score_t2sc.py`, `idx_scorer.py`, `m3_nvfp4_index_decode.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | Grouped decode `rows >= 8 * rpr` (`_INDEX_SCORES_CUTE_MIN_GROUPS=8`) | `qsa_paged_index_scores` |
