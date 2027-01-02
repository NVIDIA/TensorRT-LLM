<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `spec_step_fold` Tail Fusions & In-Forward Verify+Accept+Draft

Eliminates inter-step host/kernel round-trips by folding sampler scatter + next-step gather into `RuntimeHooks.spec_step_fold`, or absorbing verify, accept, and draft loops into `ModelCore.forward`.

## Eligibility & Adoption Statistics

### Item 1: `spec_step_fold` Speculative Tail / Overlap-Fixup Folding

- **Governing Hardware Principle & Dimensions**: Folds speculative step book-keeping (`lm_head` -> verify -> accept -> next draft slice) into a single fused tail epilogue. (*Tracked dimensions*: `M` (`<= 32..48`), `Draft Tail Boundary`)
- **Eligibility Condition**: Speculative decoding targets with fused verify-accept-next-step tails (`has_spec` & `!t.endswith('ctx')`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**43/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**10/49** Targets) — **22.2%** of eligible models / **23.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 10 (2) | 10 (2) | 8 (2) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/11** | `SM103`: **2/19** | `SM107`: **8/24** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard Python `SpecWorker` post-step updates (**33**)

### Item 2: In-Forward Verify+Accept+Draft Loop (`Glm5NextMtpStep` inside C++ `StepProgram`)

- **Governing Hardware Principle & Dimensions**: Moves the entire target verify + accept + MTP draft loop inside one C++ `StepProgram` graph step, removing Python host control between target and draft. (*Tracked dimensions*: `M` (`dt <= 8`), `Host Overhead Elimination`)
- **Eligibility Condition**: Decode speculative targets with lightweight MTP layers (`has_spec` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**41/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**2/49** Targets) — **11.1%** of eligible models / **4.9%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 2 (1) | 0 | 0 | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **2/11** | `SM103`: **1/18** | `SM107`: **0/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard Python/engine `SpecWorker` scheduling between target and draft passes (**39**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Active up to linear `3`-draft MTP (`dt <= 8`) inside `step.cpp`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Host-Python Round-Trips Between Target & Draft**: `spec_step_fold` merges LM-head + verify + accept + draft slice into one tail; `Glm5NextMtpStep` executes the full 3-draft MTP loop inside C++ `StepProgram`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Engine `SpecWorker` Bypass & Draft Topology Lock-In**: Moving draft execution inside `forward` bypasses generic `SpecWorker` hooks and binds C++ control flow to fixed `draft_len` (`<= 3` or `<= 7`).
- **Composable With**: `spec_step_fold` composes with `Vocab-Sharded Verify`, `dspark_tailfork`, `Multi-CTA Top-P`; `In-Forward MTP` composes with C++ `StepProgram` (`gemv_tma`, `mla_ts`, `kda.cu`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `spec_step_fold` vs. `In-Forward MTP` vs. stock Python `SpecWorker` post-step loop.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode/verify steps (`M <= 48` on `tp2`/`tp4`/`m3`, `<= 32` on `tp8`, `dep` DSpark buckets) | `M3SpecStepFold`, `M3DSparkStepFold`, `m31_slot_scatter.py`, `m31_step_gather.py`, `foldTail.cu` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | All ULL Helix decode/verify CUDA graph buckets | `OverlapFixupFold` (`k3_ull_runtime.py`) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4`, `sm_100__default_mtp_fused` | `tp4`: `spec=None` or linear `3`-draft MTP (`dt <= 8`) in C++ `StepProgram`; `default_mtp_fused`: 1-layer MTP in PyTorch `forward` | `csrc/step.cpp` (`mtp_gn.cu`), `Glm5NextMtpStep` (`self.spec_worker = None`) |
