<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Small-K (`K=16`) 384-Thread Group-Bound Register Select

Selects ascending Top-16 block indices using a 384-thread CTA (`12` warps, multiple of `16`): computes 16 modulo group maxima in registers to bound the 16th-largest score, compacts `<=1024` survivors in SMEM as `int64 (key << 32 | block)` (with NaN > +inf bit-flip), and sorts in one pass.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Block-sparse attention models with small block Top-K (`K = 16` blocks: `minimax_m3` & `qwen4_exp`).
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**13/49** Targets)
  - *Eligible breakdown*: `minimax_m3` (11), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**7/49** Targets) — **50.0%** of eligible models / **53.8%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107` TP) | `blocks = 129..9216` (`4/11/24` items/thread classes), decode `M <= 48` (`tp2`/`tp4`) or `M <= 32` (`tp8`) | `m3_select_long_dsl.py` (`384`-thread CTA CuTe DSL) + `m3_select_long.py` (`1024`-thread CTA) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode `FSEL_MAX_ROWS=8` (`48` on `tp2` / `<=8` on `tp4`/`tp8`), prefill `AGG_TSEL >= 224` (`blocks <= 5856`) | `m3_fsel_topk.py`, `fselTopkSm107.cu`, `depVllmTopk.cu` |
