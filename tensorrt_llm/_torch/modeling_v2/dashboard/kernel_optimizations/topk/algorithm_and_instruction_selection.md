<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Algorithm & Instruction Selection

- **Algorithm Choice Stratified by `K` and Width**:
  - **`K = 2048` (Width up to 262K tokens)**:
    - **Self-Sampling GVR (CuTe DSL)**: `kimi_k31` (`gvr_topk_decode.py` / `_clus` / `_reg` / `_regclus`, `rubin_gvr_topk_decode.py`, `indexer_topk_prefill_gvr.py`), `deepseek_v41` (`csa2_indexer_decode.py`), `glm_moe_dsa/ht` (`gvr_topk.py`), `mistral_large4` (`cute_dsl_gvr_topk_prefill.py`): chooses between register-resident (`gvr_topk_reg`), clustered streaming (`gvr_clus`), and deterministic tie-breaking (`ties -> smaller index`) variants.
    - **Multi-Pass Histogram / Radix Select**: `glm_moe_dsa/sm_103__tep4` (`self_attn_indexer_topk_histogram.py` 512-thread / 2048-bin radix), `mistral_large4` (`_radix_topk_decode.py` 1-CTA/row), `glm5_next` (`indexer_topk.py`).
  - **`K = 512` pools (4 tokens/pool)**: `glm5_next/fp8_tp4` (`kpool_select.py`) runs a single-tile register 4-pass 8-bit radix histogram (`_select_in_registers`) for narrow widths and chunk-streamed radix (`_select_chunked`) for long rows.
  - **`K = 16` blocks (Width <= 9216 blocks)**: `minimax_m3` (`m3_select_long_dsl.py`, `m3_fsel_topk.py`, `fselTopkSm107.cu`, `depVllmTopk.cu`): uses 384-thread CTA (`12` warps, multiple of `16`), takes 16 modulo group maxima to compute the 16th-largest lower bound in registers, compacts `<=1024` candidates into SMEM as `int64 (key << 32 | block)` (with signed bit-flip preserving NaN > +inf), and sorts exact ascending Top-16 in one pass.
  - **Clustered Multi-CTA & Exact Window QSA Top-K**: `qwen4_exp` (`qsa_topk_expand_cluster__decode.py` cluster of CTAs per row, `qsa_topk_rows_cute__prefill.py`, `qsa_topk_select.py`).
- **Distributed Key-Sharded / Histogram Top-K (TP & Helix CP)**:
  - `kimi_k31` (`dsa_key_shard_prune.py`, `rubin_dsa_key_shard.py`, `rubin_topk_decode_cute.py`, `rubin_merge_helix_topk.py`): scores local $1/TP$ or $1/CP$ keys, prunes candidates against cross-rank thresholds, and merges global Top-K.
  - `glm_moe_dsa/sm_103__tp8` (`crossRankTopk.cu`, `crossRankTopkClusterMerge.cu`, `crossRankTopkGlobalEmit.cu`) and `sm_107__low_latency` (`glmDsaHistTopK.cu` MNNVL histogram exchange across key shards).
- **CuTe DSL / UMMA Scorers vs. DeepGEMM**:
  - `kimi_k31` (`cute_dsl_fp8_paged_mqa_logits.py`, `rubin_fp8_paged_mqa_logits.py`), `deepseek_v41` (`cute_dsl_fp4_paged_mqa_logits`), `glm5_next/nvfp4_tp4` (`kpool_umma.cu`), `glm_moe_dsa` (`fp8_paged_mqa_logits_rows.py`, `_rowsplit.py`, `_cp.py`).
