<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CuTe DSL DFlash2 Block Verify/Walk & Batch-1 LL Markov Exchange

Executes DFlash2 candidate tree selection and verification via dedicated CuTe DSL kernels, or folds synchronization flags into the exchanged payload word at batch size 1 for DSpark Markov drafting.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Performs block-parallel verify/acceptance over `draft_len = 3..7` tokens (`DFlash2`) or keeps `B=1` intra-block Markov exchanges in registers/flags (`DSpark`). (*Tracked dimensions*: `M` (`B x draft_len`), `Draft Family (DFlash2 / DSpark)`, `Arch`)
- **Eligibility Condition**: Targets supporting DFlash2 or DSpark block speculative decoding (`kimi_k31`, `kimi_k3_vl`, `minimax_m3_1`, `deepseek_v41`, `mistral_large4`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**28/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (6), `mistral_large4` (6)
- **Adopted (Actually Used)**: **2/13** Models (**9/49** Targets) — **40.0%** of eligible models / **32.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 9 (2) | 7 (1) | 7 (1) | 7 (1) | 0 |

- **Stratified by Architecture**: `SM100`: **2/4** | `SM103`: **4/10** | `SM107`: **7/18** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard Eagle3 / MTP draft & verify or stock `SpecWorker` (`deepseek_v41`, `mistral_large4`, `kimi_k3_vl`, `minimax_m3_1` other 4) (**19**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Block-Parallel Spec Verify & Register-Resident `B=1` Markov**: `DFlash2` verifies `3..7` draft tokens in one fused grid (`M <= 224`); `B=1` LL embeds termination flags inside payload (`0` extra comm round-trips).
- **Limitations, Resource Costs & Prerequisites**:
  - **Draft-Family Specialization**: `DFlash2` and `B=1` LL flags apply strictly to their respective draft architectures and small batch sizes.
- **Composable With**: `DFlash2`: `DFlash2 Sliding Rings`, `DFlash2 Conv Fusions`, `Vocab-Sharded Verify`; `B=1 LL`: `One-Launch Markov Chain`, `12-Bit Draft Head`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (draft method): `Eagle3` / `MTP-Eagle` (`In-Forward MTP`), `Multi-CTA Top-P` (when greedy/verify differs).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | DFlash2 `draft_len = 3..7` verify/draft steps (`M = 1..224`) | `dflash2_block_verify.py`, `dflash2_greedy_verify.py`, `dflash2_top32.py`, `dflash2_global_top32.py`, `dflash2_selector_walk.py`, `dflash2_grouped_conv.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4` | Batch-1 (`B = 1`) CTM DSpark intra-block Markov chain (`draft_len = 3..7`) | `dspark_markov_chain_kernel_b1_ll.py` (flag-in-payload LL exchange), `dspark_markov_grid.py` (`S4B8`) |
