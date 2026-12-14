<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Small-K (`K=16`) 384-Thread Group-Bound Register Select

Selects ascending Top-16 block indices using a 384-thread CTA (`12` warps, multiple of `16`): computes 16 modulo group maxima in registers to bound the 16th-largest score, compacts `<=1024` survivors in SMEM as `int64 (key << 32 | block)` (with NaN > +inf bit-flip), and sorts in one pass.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: When `K_select = 16` is tiny and score blocks `<= 9216`, each thread holds 4–24 scores in registers and prunes via 16-group upper bounds in 1 launch (zero Radix passes). (*Tracked dimensions*: `K_select (= 16)`, `Block Count (129..9216)`, `M`)
- **Eligibility Condition**: Small-K (`K=16` block-level) sparse-indexer targets (`minimax_m3`, `qwen4_exp`).
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**13/49** Targets)
  - *Eligible breakdown*: `minimax_m3` (11), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**9/49** Targets) — **50.0%** of eligible models / **69.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 7 (1) | 5 (1) | 5 (1) | 2 (1) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **0/2** | `SM103`: **0/4** | `SM107`: **9/11** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `minimax_m3` SM103 targets & `qwen4_exp` (uses `K=2048` QSA): fallback / large-K Radix Top-K (**4**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Covers `blocks = 129..9216` (`4/11/24` items/thread); `FSEL_MAX_ROWS = 8` (`48` on `tp2`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Global Histogram Passes for `K=16`**: Holding `4–24` block scores per thread in registers across 384 threads prunes `129..9216` blocks via 16-group upper bounds in a single kernel launch.
- **Limitations, Resource Costs & Prerequisites**:
  - **Hard `K_select` & Block-Count Ceiling**: Breaks down if `K_select` grows past ~`16..32` or block count exceeds `9216` (register spill / thread item overflow).
- **Composable With**: `NVFP4 Index-K`, `PDL early_trigger`, `Reverse k2q CSR` (prefill), `Static Forced Windows` (`init_blocks`/`local_blocks`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `Large-K (512/2048) GVR / Radix Top-K`. `Resource-Budget Contention`: `384`-thread register storage limits `K=16` and `blocks <= 9216`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107` TP) | `blocks = 129..9216` (`4/11/24` items/thread classes), decode `M <= 48` (`tp2`/`tp4`) or `M <= 32` (`tp8`) | `m3_select_long_dsl.py` (`384`-thread CTA CuTe DSL) + `m3_select_long.py` (`1024`-thread CTA) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode `FSEL_MAX_ROWS=8` (`48` on `tp2` / `<=8` on `tp4`/`tp8`), prefill `AGG_TSEL >= 224` (`blocks <= 5856`) | `m3_fsel_topk.py`, `fselTopkSm107.cu`, `depVllmTopk.cu` |
