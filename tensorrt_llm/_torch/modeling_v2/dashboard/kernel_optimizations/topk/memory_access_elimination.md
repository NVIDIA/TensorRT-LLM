<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Memory Access Elimination (Fusion & L2 Reuse)

## Fused Scoring / Selection / Expansion / Remap

- **Fused Indexer Q-Side + K-Cache Update (`[q_norm, k_norm, RoPE, quant, weight_scale, scatter]`)**:
  - `kimi_k31` (`dsa_fp8_decode_prologue.py`), `glm_moe_dsa` (`self_attn_indexer_q_side_k_cache_fused.py`, `cute_dsl_indexer_q_side_fused.py`, `indexer_prologue.py`), `mistral_large4` (`cute_dsl_indexer_k_cache_update.py`, `ssmax_indexer_q_side_fused.py`): eliminate intermediate BF16/FP8 global writes between indexer projections and logit scoring.
- **Two-Level Candidate Pruning from Fused `block_max32` (`csa2_indexer_decode.py`)**:
  - `deepseek_v41`: `cute_dsl_fp4_paged_mqa_logits` computes and writes coarse 32-column `block_max32` in the same pass as logits; `csa2_block_select` reads only `block_max32` first (`1/32` bandwidth) to skip non-contributing blocks.
- **Fused Pool Top-K + Expand + Compact (`kpool_select.py`)**:
  - `glm5_next/fp8_tp4`: collapses `indexer_topk` -> `kpool_expand` -> `compact_sparse_rows` (3 launches, 2 intermediate score/index tensors) into 1 Triton launch on decode steps.
  - `qwen4_exp` (`qsa_topk_expand_decode.py`, `qsa_topk_expand_cluster__decode.py`): similarly fuses QSA block Top-K selection directly with token-index expansion.
- **In-Kernel Forced Init/Local Window (`m3_select_long_dsl.py`)**:
  - `minimax_m3`: forces `init_blocks` (`1e30`) and `local_blocks` (`1e29`) inside register loads rather than running a pre-fill mask kernel over `[H_kv, blocks, query]`.
- **Single-Launch Ascending Sort + Global Pool Remap**:
  - `kimi_k31` (`dsa_topk_order_remap.py`) merges sorting with `block_table` global-row translation.

## Cross-Step / Cross-Rank Elimination

- **Speculative Draft-Step-0 Indexer/Top-K Reuse**:
  - `glm_moe_dsa/sm_107__high_throughput` (`ops/attention/indexer.py`), `glm_moe_dsa/sm_107__low_latency` (`_mtp_topk_stash.py`), `qwen4_exp` (`qsa_mtp_reuse_topk.py`): reuse step-0 Top-K selections across draft steps instead of re-scoring full context KV.
- **Cross-Rank Prefix Indexer Sharing (`dsa_prefill_share.py`)**:
  - `kimi_k31`: shares prefill chunk indexer work across attention-DP ranks for common long prefixes.
