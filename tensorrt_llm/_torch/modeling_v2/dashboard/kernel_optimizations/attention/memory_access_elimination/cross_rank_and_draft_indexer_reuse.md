<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Cross-Rank Prefill Share & Draft Step-0 Indexer Reuse

Eliminates redundant indexer/attention work across identical prefix chunks on attention-DP ranks or across consecutive speculative draft steps.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Shares identical prefix prefill KV indices across ADP ranks or reuses draft step-0 Top-K page selections on subsequent verify/decode steps. (*Tracked dimensions*: `SeqLen` (Prefix Share), `Speculative Step`, `Parallelism (ADP)`)
- **Eligibility Condition**: Sparse-indexer targets with ADP prefix sharing or speculative verify (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**10/49** Targets) — **57.1%** of eligible models / **27.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 8 (3) | 7 (3) | 6 (2) | 8 (3) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **2/8** | `SM103`: **3/18** | `SM107`: **9/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Recompute full indexer scores independently per rank/step (**27**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Redundant Indexer Compute**: Sharing prefix Top-K pages across identical ADP prefill chunks (`kimi_k31/dep`) and reusing draft step-0 Top-K indices across verify/draft steps skips entire MQA-logit + Top-K passes.
- **Limitations, Resource Costs & Prerequisites**:
  - **Stale Index Approximation & Cross-Rank Sync**: Draft reuse assumes step-0 sparse selections stay accurate for subsequent draft tokens; ADP sharing requires identical prefix chunks and cross-rank metadata exchange.
- **Composable With**: `Cross-Layer Shared Indexer Schedule`, `Two-Level block_max32` (on leader steps), `16-CTA Sparse Decode`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: full per-step / per-rank `MQA Logits + Top-K` recomputation.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16` | Long prefill prefix chunks replicated across ADP ranks | `dsa_prefill_share.py` (shares prefill chunk indexer scores across ADP ranks) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Speculative draft verify/extend steps (`step >= 1`) | `ops/attention/indexer.py` (reuses draft-step-0 intermediates while TopK rows remain live) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | MTP verify/draft steps `M <= 8` (`_LEADER_TOPK=(8, 2048)`) | `_mtp_topk_stash.py` (stashes last accepted TopK row of step 0 in Triton) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Draft-extend -> draft-decode steps (`MTP` active) | `qsa_mtp_reuse_topk.py` (QSA MTP IndexShare) |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2`, `tp8`, `minimax_m3_1_flash_*` `tp2`, `tp8` | Decode `M <= 128` (`N1_MAX_ROWS=128`, `SPARSE_DECODE_LC_MERGE_ONCE`) | Reuses previous step's selected KV blocks (`65–68%` hit rate) for N1 L2 prefetch/merge |
