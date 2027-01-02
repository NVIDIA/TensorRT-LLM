<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Async `publish_stream` Candidates & Off-Path Schedule Construction

Forks candidate-block publication onto a parallel stream concurrently with Top-K selection, or builds per-SM MQA logit schedules once per step off the critical path.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Moves paged-MQA schedule/metadata building and `block_max32` candidate publication off the critical attention path onto a secondary stream. (*Tracked dimensions*: `M`, `Stream Overlap`, `Arch`)
- **Eligibility Condition**: All sparse-indexer targets (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**11/49** Targets) — **42.9%** of eligible models / **29.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (3) | 11 (3) | 10 (2) | 10 (2) | 5 (2) |

- **Stratified by Architecture**: `SM100`: **2/8** | `SM103`: **8/18** | `SM107`: **5/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Synchronous metadata & Top-K launch on main stream (**26**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Schedule Prep & Candidate Broadcast Off Critical Path**: Running `paged_mqa_schedule` and `block_max32` publication on `publish_stream` overlaps metadata work with scoring/attention.
- **Limitations, Resource Costs & Prerequisites**:
  - **Stream Event Overhead & Extra Scratch**: Needs stream sync events and persistent candidate workspace buffers; minimal benefit if GPU SMs are already saturated.
- **Composable With**: `CuTe DSL / UMMA MQA Scorers`, `Two-Level block_max32`, `Cross-Rank & Draft Reuse`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: adds stream sync overhead when batches are tiny (`<= 1..2` reqs) or SMs are already full.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Source indexer layers (`step.n <= 4096`) when `publish_stream` is provided | `csa2_indexer_decode.py` + `csa2_indexer_candidates.py` (`publish_done` CUDA event) |
| `kimi_k31` | All 7 `kimi_k31` targets | Decode & prefill MQA logits calls | `paged_mqa_schedule.py`, `rubin_mqa_logits_metadata.py` (in-place CuTe DSL schedule) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode `M <= 8/16` cross-rank Top-K | `cross_rank_topk_global_emit/bridge.py` (pipelined behind `rope_kv_append`) |
