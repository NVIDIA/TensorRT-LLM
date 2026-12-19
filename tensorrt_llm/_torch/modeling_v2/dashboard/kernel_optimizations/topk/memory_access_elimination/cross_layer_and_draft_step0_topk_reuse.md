<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Cross-Rank Prefill Share & Draft Step-0 Top-K Reuse

Reuses Top-K selections across ADP ranks on common long prefill chunks or across speculative decoding draft steps without re-scoring context KV caches.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Avoids recomputing identical Top-K selections across ADP prefill ranks or across consecutive draft steps. (*Tracked dimensions*: `M`, `Parallelism (ADP)`, `Speculative Step`)
- **Eligibility Condition**: All sparse-indexer targets (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**6/49** Targets) — **42.9%** of eligible models / **16.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (2) | 3 (2) | 2 (1) | 4 (2) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **2/8** | `SM103`: **3/18** | `SM107`: **5/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Independent per-rank and per-step Top-K selection (**31**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Skips Entire Scoring + Top-K Passes**: Reusing draft step-0 Top-K indices or sharing prefix ADP indices removes `[M, C]` MQA logit and Top-K compute completely for follower steps/ranks.
- **Limitations, Resource Costs & Prerequisites**:
  - **Approximation Risk on Divergent Draft Tokens**: Reusing step-0 indices assumes later speculative tokens attend to nearly identical context pages; ADP sharing applies only to identical prefix chunks.
- **Composable With**: `Async Candidate Publish`, `CuTe DSL Scorers` (on leader step/rank), `Draft Step-0 Indexer Reuse`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: full per-step / per-rank MQA scoring + Top-K.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16` | Long prefix prefill chunks replicated across ADP ranks | `dsa_prefill_share.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput`, `low_latency` | `ll`: `M <= 8` (`_LEADER_TOPK=(8, 2048)`); `ht`: draft extend/decode `step >= 1` | `_mtp_topk_stash.py`, `ops/attention/indexer.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | Draft-extend -> draft-decode steps (`MTP` active) | `qsa_mtp_reuse_topk.py` |
