<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Memory Access Pattern Optimization

- **Ascending Key-Order Remap (`dsa_topk_order_remap.py`)**:
  - `kimi_k31` (`dsa_topk_order_remap.py`, `rubin_dsa_topk_remap.py`) & `glm_moe_dsa` (`self_attn_req_index_to_global.py`): sorts unordered GVR Top-K positions in ascending key order (pushing `-1` slots last) and translates local positions to physical MLA KV pool rows in one launch so downstream attention reads pages monotonically.
- **Split-Row Single Key-Pass & Request-Shared Block Tables**:
  - `deepseek_v41` (`csa2_indexer_decode.py` `split_rows=True`): reshapes verify queries `[B, L, H, 128]` into `[B, L*H//64, 64, 128]` sharing one block-table row per request, reading each request's FP4 index keys once instead of `L` (or 2x DeepGEMM) times.
- **Compact Pool Grouping (`kpool` = 4 tokens/pool)**:
  - `glm5_next` (`kpool_score.py`, `kpool_update.py`, `kpool_select.py`, `compact_sparse_rows.py`): scores 1 summary key per 4 tokens (4x narrower score table), then packs selected latent row IDs starting at column 0 (`-1` padded).
- **NVFP4 Index-K Packing (`nvfp4_index_k.py`) & Packed `[data|scale]` Rows**:
  - `minimax_m3` (`msa/kernels/nvfp4_index_k.py`, `index_k_producer.py`): stores index keys in NVFP4 (cutting index-K HBM reads 2x vs. FP8).
  - `deepseek_v41` (`csa2_pack_rows.py`), `kimi_k31` (`fused_cat_fp8.py`, `indexer_k_cache_scatter_op.py`): packs quantized index keys and scales in contiguous 68-byte/page slots.
- **Threshold-Pruned Sparse Key-Shard Exchange Workspace**:
  - `kimi_k31` (`dsa_key_shard_prune.py`, `rubin_dsa_key_shard.py`) & `glm_moe_dsa` (`cross_rank_workspace.py`, `cp_workspace.py`): compacts only keys surviving local threshold pruning before cross-rank MNNVL/NVLink exchange.
