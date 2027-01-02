<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Distributed Key-Sharded & MNNVL Histogram Top-K

Parallelizes Top-2048 indexer selection across TP or Helix CP ranks when context KV is key-sharded, using threshold-pruned candidate exchanges, cluster merges, or MNNVL cross-rank radix histograms.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Shards candidate KV scores across TP/Helix ranks and runs local threshold pruning + MNNVL histogram Top-K without gathering full `[M, C]` scores to every rank. (*Tracked dimensions*: `Parallelism (TP/Helix)`, `M` (`<= 8..25`), `K_select=2048`)
- **Eligibility Condition**: Multi-rank TP or Helix sparse-indexer targets (`sparse_idx` & `(tp_gt1 or helix)`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**28/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (1), `glm5_next` (4), `glm_moe_dsa` (3), `kimi_k31` (5), `minimax_m3` (9), `mistral_large4` (4), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**4/49** Targets) — **28.6%** of eligible models / **14.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (2) | 3 (2) | 1 (1) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/8** | `SM103`: **2/14** | `SM107`: **2/16** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Replicated KV keys across Attention-TP/DEP (allgather queries/scores or local Top-K) (**24**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm_moe_dsa/ll`: `_TK_BYTES = 8 * 2048 * 4` (`M <= 8`); `kimi_k31`: `M <= 25` (`sm_103__tep`) / `_DSA_MAX_ATOM_N=256` (`helix8`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Avoids Full `[M, C]` Score AllGather Across TP/Helix Ranks**: Local threshold pruning + distributed MNNVL histogram Top-K transmits only compact counts/candidates (`M <= 8..25`) instead of entire context scores.
- **Limitations, Resource Costs & Prerequisites**:
  - **Cross-Rank Sync Latency Above Small `M`**: Distributed histogram barriers scale poorly as `M` rises (strictly capped around `M <= 8..25` or `_DSA_MAX_ATOM_N=256`).
- **Composable With**: `Split-Row / TP Key-Shard Workspaces`, `Async Schedule Overlap`, `st.async` cluster/mailbox ops
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same Top-K call): `Single-Node / Replicated-Key GVR / Radix Top-K`, `Small-K Group-Bound Select`. `Resource-Budget Contention`: cross-rank histogram sync limits `M <= 8..25`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | Attention-TP key-sharded decode steps (`M <= 25` beside query chain) | `dsa_key_shard.py`, `dsa_key_shard_prune.py` (threshold-pruned exact merge) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | Helix CP8 generation decode (`M <= _DSA_MAX_ATOM_N=256` heads*rows) | `rubin_dsa_key_shard.py`, `rubin_topk_decode_cute.py`, `rubin_merge_helix_topk.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | TP8 key-sharded decode (`_MAX_ROWS=8/16`, `SUPPORTED_INDEX_TOPK=2048`) | `crossRankTopk.cu`, `crossRankTopkClusterMerge.cu`, `crossRankTopkGlobalEmit.cu` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Pure-TP key-sharded decode `M <= 8` (`_TK_BYTES = 8 * 2048 * 4`) | `glmDsaHistTopK.cu` / `hist_topk.py` (exact top-2048 via MNNVL histogram exchange) |
