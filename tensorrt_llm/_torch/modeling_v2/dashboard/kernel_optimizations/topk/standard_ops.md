<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Standard & Reusable Ops

## Existing Shared Engine Ops (`_torch/` & `deep_gemm`)

| Op | File / Entry | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `selfsampling_topk_run_varlen` | `_torch/kernels/blackwell/top_k.py` | CuTe DSL self-sampling GVR Top-K (`K=2048`, deterministic optional) | `kimi_k31` (`rubin_gvr_topk_decode.py`), `deepseek_v41` (`csa2_indexer_decode.py`), `glm_moe_dsa` (`gvr_topk.py`), `mistral_large4` (`cute_dsl_gvr_topk_prefill.py`) |
| `cute_dsl_indexer_topk_decode` / `prefill` | `torch.ops.trtllm.cute_dsl_indexer_topk_decode` | CuTe DSL 4-pass radix Top-K (`[R, C] -> [R, K]`) | `deepseek_v41`, `kimi_k31` (alignment fallback), `glm5_next` (`indexer_topk.py`), `glm_moe_dsa`, `mistral_large4` (`cute_dsl_radix_topk_decode.py`) |
| `fp8_paged_mqa_logits` / `fp8_mqa_logits` | `deep_gemm` + `_torch/attention/` | Paged / dense FP8 indexer MQA logits + `get_paged_mqa_logits_metadata` | `kimi_k31`, `deepseek_v41`, `glm5_next` (`kpool_score_fp8.py`), `glm_moe_dsa`, `mistral_large4` |

## Why One Monolithic Top-K Op Does Not Fit All Hot Paths

- **Standard 2D `[R, C]` large-K selection ($K \in \{512, 2048\}$)** with clean input/output tensors already reuses `selfsampling_topk_run_varlen` and `cute_dsl_indexer_topk_decode` with zero performance loss.
- **Fused boundary hot paths cannot be split into separate generic ops without regression**:
  - `minimax_m3` ($K=16$ blocks, 3D scores `[H_kv, blocks, query]`): fuses forced `init_blocks`/`local_blocks` boosts, 16-group register-bound pruning, and `early_trigger` PDL (`m3_select_long_dsl.py`).
  - `glm5_next` ($K=512$ pools): fuses 4-pass Radix Top-K + `kpool_expand` + `compact_sparse_rows` into one Triton launch (`kpool_select.py`).
  - `deepseek_v41` ($K=2048$): piggybacks `block_max32` output inside `cute_dsl_fp4_paged_mqa_logits` to feed `csa2_block_select` + `publish_candidates`.
  - `kimi_k31` / `glm_moe_dsa/tp8`: embeds threshold-pruned / MNNVL-histogram distributed Top-K across TP or Helix CP ranks (`dsa_key_shard_prune.py`, `hist_topk.py`, `cross_rank_topk`).
- **Standardization path**: extract pure selection algorithms (`SmallK_GroupBoundTopK`, `RadixTopK`, `SelfSamplingGVR`) as composable device templates (`.cuh` / CuTe DSL helpers) rather than forcing separate Python custom-op boundaries.
