<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CuTe DSL DFlash2 Block Verify/Walk & Batch-1 LL Markov Exchange

Executes DFlash2 candidate tree selection and verification via dedicated CuTe DSL kernels, or folds synchronization flags into the exchanged payload word at batch size 1 for DSpark Markov drafting.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Block-drafter targets running DFlash2 or DSpark Markov chains (`dflash_dspark`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**28/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (6), `mistral_large4` (6)
- **Adopted (Actually Used)**: **2/13** Models (**9/49** Targets) — **40.0%** of eligible models / **32.1%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | DFlash2 `draft_len = 3..7` verify/draft steps (`M = 1..224`) | `dflash2_block_verify.py`, `dflash2_greedy_verify.py`, `dflash2_top32.py`, `dflash2_global_top32.py`, `dflash2_selector_walk.py`, `dflash2_grouped_conv.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4` | Batch-1 (`B = 1`) CTM DSpark intra-block Markov chain (`draft_len = 3..7`) | `dspark_markov_chain_kernel_b1_ll.py` (flag-in-payload LL exchange), `dspark_markov_grid.py` (`S4B8`) |
