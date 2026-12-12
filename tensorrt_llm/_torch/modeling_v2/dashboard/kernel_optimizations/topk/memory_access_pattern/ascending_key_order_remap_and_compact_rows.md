<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ascending Key-Order Remap & Compact Latent-Row Packing

Reorders selected Top-K positions into ascending key order (pushing `-1` padding slots to the tail) and translates them into physical KV pool row indices for coalesced downstream attention reads.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | Decode/verify `rows = 1..224`, `topk = 2048`, `kv_len = 1.5K..262K` | `dsa_topk_order_remap.py` (ascending sort + global pool remap), `rubin_dsa_topk_remap.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_107__ll` | All sparse MLA decode/prefill steps (`_GROUP_REMAP=True`) | `self_attn_req_index_to_global.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | Context SP rows (`indexer_topk -> kpool_expand -> compact_sparse_rows`) & decode (`kpool_select`) | `kpool_expand.py`, `compact_sparse_rows.py` (packs expanded row IDs from column 0, `-1` padded) |
