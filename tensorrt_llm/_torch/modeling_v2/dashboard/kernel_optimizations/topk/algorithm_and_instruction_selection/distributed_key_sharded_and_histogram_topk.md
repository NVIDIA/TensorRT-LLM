<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Distributed Key-Sharded & MNNVL Histogram Top-K

Parallelizes Top-2048 indexer selection across TP or Helix CP ranks when context KV is key-sharded, using threshold-pruned candidate exchanges, cluster merges, or MNNVL cross-rank radix histograms.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | Attention-TP key-sharded decode steps (`M <= 25` beside query chain) | `dsa_key_shard.py`, `dsa_key_shard_prune.py` (threshold-pruned exact merge) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | Helix CP8 generation decode (`M <= _DSA_MAX_ATOM_N=256` heads*rows) | `rubin_dsa_key_shard.py`, `rubin_topk_decode_cute.py`, `rubin_merge_helix_topk.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | TP8 key-sharded decode (`_MAX_ROWS=8/16`, `SUPPORTED_INDEX_TOPK=2048`) | `crossRankTopk.cu`, `crossRankTopkClusterMerge.cu`, `crossRankTopkGlobalEmit.cu` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Pure-TP key-sharded decode `M <= 8` (`_TK_BYTES = 8 * 2048 * 4`) | `glmDsaHistTopK.cu` / `hist_topk.py` (exact top-2048 via MNNVL histogram exchange) |
