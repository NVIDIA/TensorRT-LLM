<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `dspark_tailfork`, Device-Counter Release, Off-PDL Capture Fork & Dual-Stream Draft FMHA

Overlaps acceptance-independent drafter prep with verification via `aux_stream`, releases drafter `fc` via a device counter instead of a stream join, moves hidden-state capture copies off the target's PDL chain, and splits batch-2 draft FMHA.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Overlaps draft-head / tail execution or Eagle3 hidden-state capture copies onto `aux_stream` via device counters (`B <= 2` / `M <= 8`). (*Tracked dimensions*: `M` (`B <= 2`), `Stream Overlap`, `Arch`)
- **Eligibility Condition**: Speculative decoding targets (`has_spec`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**45/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**9/49** Targets) — **11.1%** of eligible models / **20.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 9 (1) | 6 (1) | 6 (1) | 6 (1) | 6 (1) |

- **Stratified by Architecture**: `SM100`: **0/11** | `SM103`: **0/19** | `SM107`: **9/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Single-stream sequential Eagle3 capture & draft step execution (**36**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `dspark_tailfork` applies at `FC_AFTER_HEAD_MAX_ROWS = 8` (`tp8`: `16`), `m31_capture_fork` on all 6 M3.1 targets.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Eagle3 Capture Copies & Draft Tail Latency**: Forking hidden-state capture copies (`cudaMemcpy2DAsync`) and dual-request draft FMHA (`B <= 2`) onto `aux_stream` with device counters masks draft-step overhead inside CUDA graphs.
- **Limitations, Resource Costs & Prerequisites**:
  - **CUDA Graph Stream Synchronization Complexity**: Forking capture copies off PDL critical paths requires careful event/counter guards (`m31_capture_fork`) to prevent stale reads.
- **Composable With**: `One-Launch Markov Chain`, `spec_step_fold`, `Dual-Stream Draft FMHA` (`B <= 2`), `Multi-Stream QKV Forks`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: sequential single-stream Eagle3 capture & draft step execution (`In-Forward MTP` inside C++ `StepProgram`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107` TP) | `dspark_tailfork` + `m3_fc_wait` at `FC_AFTER_HEAD_MAX_ROWS=8` (`tp8`: `DI_FC_FLAG`); `m31_fc_shard` column-shard AG | `dspark_tailfork.py`, `m3_fc_wait.py` (`m3_di_fc_flag`), `m31_fc_shard.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` targets | Decode Eagle3/DSpark capture layers (`capture_layers > 1`) | `m31_capture_fork.py` (isolates `cudaMemcpy2DAsync` from layer PDL graph) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | DSpark batch-2 (`2` requests) draft window decode | `dspark_draft_fmha.py` (2 per-request FMHA calls on 2 streams) |
