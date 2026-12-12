<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Cross-Rank Prefill Share & Draft Step-0 Indexer Reuse

Eliminates redundant indexer/attention work across identical prefix chunks on attention-DP ranks or across consecutive speculative draft steps.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16` | Long prefill prefix chunks replicated across ADP ranks | `dsa_prefill_share.py` (shares prefill chunk indexer scores across ADP ranks) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Speculative draft verify/extend steps (`step >= 1`) | `ops/attention/indexer.py` (reuses draft-step-0 intermediates while TopK rows remain live) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | MTP verify/draft steps `M <= 8` (`_LEADER_TOPK=(8, 2048)`) | `_mtp_topk_stash.py` (stashes last accepted TopK row of step 0 in Triton) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Draft-extend -> draft-decode steps (`MTP` active) | `qsa_mtp_reuse_topk.py` (QSA MTP IndexShare) |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2`, `tp8`, `minimax_m3_1_flash_*` `tp2`, `tp8` | Decode `M <= 128` (`N1_MAX_ROWS=128`, `SPARSE_DECODE_LC_MERGE_ONCE`) | Reuses previous step's selected KV blocks (`65–68%` hit rate) for N1 L2 prefetch/merge |
