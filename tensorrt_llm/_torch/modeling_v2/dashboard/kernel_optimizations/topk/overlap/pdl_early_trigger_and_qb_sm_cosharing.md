<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL `early_trigger` & `q_b` SM Co-Sharing

Triggers `griddepcontrol.launch_dependents()` mid-kernel right after reading row scores (`trigger_phase=1`) or restricts Top-K CTA count so it executes on the same SMs concurrently with `q_b`.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Fires `launch_dependents()` mid-Top-K (`early_trigger`) or queues Top-K alongside `q_b` (`beside_topk`) to fill leftover SMs at `M <= 8`. (*Tracked dimensions*: `M` (`<= 8..48`), `SM Sharing`, `Arch`)
- **Eligibility Condition**: Sparse-indexer targets with decode (`sparse_idx` & `!t.endswith('ctx')`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**35/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**7/49** Targets) — **28.6%** of eligible models / **20.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 7 (2) | 0 | 0 | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/8** | `SM103`: **0/18** | `SM107`: **7/19** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Serialized `Top-K -> MLA` without SM co-sharing or mid-kernel early trigger (**28**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3`: `SELECT_LONG_TRIGGER_MAX_ROWS = 8`; `glm_moe_dsa/ll`: `M <= 8` beside `q_b` (`18 CTAs`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Top-K Tail & Fills Idle SMs at `M <= 8`**: Firing `early_trigger` releases dependent sparse-MLA gather early; co-scheduling Top-K beside `q_b` (`18 CTAs`) fills leftover SMs during tiny decode.
- **Limitations, Resource Costs & Prerequisites**:
  - **SM Contention & Strict `M <= 8` Window**: Only beneficial when `q_b` and Top-K each use a fraction of total SMs (`M <= 8`); causes resource contention at larger `M`.
- **Composable With**: `Small-K Group-Bound Select` (`M <= 8`), `16-CTA Sparse Decode`, `Warp-Specialized Producer Phases`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: SM co-sharing with `q_b` (`18 CTAs`) improves utilization only at `M <= 8` and contends for SMs at higher `M`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107` TP) | `m3_select_long_dsl` `M <= 8` (`SELECT_LONG_TRIGGER_MAX_ROWS=8`, `blocks = 129..9216`); `m3_index_score` `<= 2` reqs (`INDEX_SCORE_EARLY_MAX_REQUESTS=2`) | `m3_select_long_dsl.py` (`early_trigger`, `trigger_phase=1`), `index_score_runtime.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Pure-TP full-context decode `M <= 8` | `_full_context_topk.py` (co-shares SMs with MLA `q_b` projection) |
