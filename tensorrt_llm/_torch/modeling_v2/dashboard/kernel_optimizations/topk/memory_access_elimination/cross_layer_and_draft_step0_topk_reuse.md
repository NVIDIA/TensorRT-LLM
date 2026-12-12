<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Cross-Rank Prefill Share & Draft Step-0 Top-K Reuse

Reuses Top-K selections across ADP ranks on common long prefill chunks or across speculative decoding draft steps without re-scoring context KV caches.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16` | Long prefix prefill chunks replicated across ADP ranks | `dsa_prefill_share.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput`, `low_latency` | `ll`: `M <= 8` (`_LEADER_TOPK=(8, 2048)`); `ht`: draft extend/decode `step >= 1` | `_mtp_topk_stash.py`, `ops/attention/indexer.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | Draft-extend -> draft-decode steps (`MTP` active) | `qsa_mtp_reuse_topk.py` |
