<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-Stream QKV / Indexer / KDA Forks

Runs independent attention/KDA projections, `w_uk` absorption, or batch-2 draft window FMHA concurrently across the main stream and `aux_stream`.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Runs independent attention branches (`QKV` vs. `indexer_q/k`, `in_proj_qkvz` vs. `in_proj_ba`, MLA gate side-stream) in parallel on `aux_stream` when `M` under-fills GPU SMs. (*Tracked dimensions*: `M`, `Dual Branch Independence`, `Arch`)
- **Eligibility Condition**: All targets with parallelizable QKV/indexer or linear-attention gate branches.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**27/49** Targets) — **38.5%** of eligible models / **55.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 27 (5) | 27 (5) | 26 (4) | 18 (2) | 12 (2) |

- **Stratified by Architecture**: `SM100`: **5/12** | `SM103`: **7/22** | `SM107`: **19/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Single-stream serialized projections or packed `qkva+indexer` single-GEMM launch (**22**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `kimi_k3_vl`: `_MULTISTREAM_MAX_ROWS = 128`; `glm5_next/nvfp4_tp4`: `kMlaForkMaxTokens = 64`; `qwen3_5`: `_BA_FORK_MIN_ROWS = 2048` in prefill.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Concurrent Execution of Independent Branches**: Forking `QKV` vs. `indexer_q/k` or `in_proj_qkvz` vs. `in_proj_ba` onto `aux_stream` fills leftover SMs when single-branch `M` is small (`<= 64..128`) or dual-head prefill (`>= 2048`).
- **Limitations, Resource Costs & Prerequisites**:
  - **CUDA Event Fork/Join Tax & SM Contention**: Event recording + stream wait costs ~1–2 us per fork/join, degrading step time when `M` is moderate (`256..1024`) and both branches already saturate all SMs.
- **Composable With**: `Multi-Output / Folded Projections` (when split into 2 independent branches), `KDA Mixed-Precision`, `Dual-Stream Draft FMHA`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `Single-Launch Fused QKV+Indexer GEMM` (`packed_qkv_indexer`, `qkvFrontSm107`). `Resource-Budget Contention`: stream fork/join sync hurts performance when single-stream `M` already saturates SMs (`256..1024`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | KDA decode/prefill `M <= 128` (`_MULTISTREAM_MAX_ROWS=128`) | `maybe_execute_in_parallel` (`qkvg` vs. `beta/g`) |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | KDA `M <= 128` (`_MULTISTREAM_MAX_ROWS=128`) | `maybe_execute_in_parallel` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | KDA `BFA` `M <= 128` (`_KDA_BFA_MULTISTREAM_MAX_ROWS=128`) | `fork_join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | KDA `BFA` `M <= 128` | `fork_join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | KDA `BFA` `M <= 128`, delayed join across projections | `fork` / delayed `join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | KDA `BFA` `M <= 128` | `fork` / delayed `join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | MLA gate side-stream `M <= 128` (`_K3_MLA_GATE_SIDE_MAX_M=128`) | `fork` / `fork_join` |
| `kimi_k31` | All 7 `kimi_k31` targets | Decode & small-M steps (`do_multi_stream()`) | `maybe_execute_in_parallel` (`qkvg` vs. `beta/g`, MLA projections) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Decode `in_proj_qkvz` vs `in_proj_ba`; prefill `M >= 2048` (`_BA_FORK_MIN_ROWS=2048`) | `maybe_execute_in_parallel` in decode; raw CUDA events in prefill |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | DSpark batch-2 (`2` requests) window decode (`dspark_draft_fmha.py`) + ctx QKV/idx forks | Splits batch-2 draft FMHA across 2 streams |
| `minimax_m3` | `tp2ctx`, `dep2ctx`, M3/M3.1 TP targets | Decode/prefill (`q, k, v` vs. `idx_q, idx_k`) | `maybe_execute_in_parallel` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 64` (`kMlaForkMaxTokens=64`) inside C++ `StepProgram` | Dual-stream MLA fork inside `step.cpp` |
