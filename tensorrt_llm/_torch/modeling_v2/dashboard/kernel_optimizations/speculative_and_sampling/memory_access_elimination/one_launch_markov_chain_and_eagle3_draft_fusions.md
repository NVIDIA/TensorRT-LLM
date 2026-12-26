<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# One-Launch Markov Chain, Eagle3 `capture_norm`/`draft_input` & DFlash2 Conv Fusions

Runs multi-step Markov draft loops in a single launch, fuses Eagle3 hidden-state capture + `fc_norm` + embedding + RMSNorms, or fuses DFlash2 block-conv + all-reduce + RMSNorm.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Collapses sequential verify/accept/draft-input or Eagle3 `embed+fc_norm+concat` steps into single launches so small draft tensors stay on chip. (*Tracked dimensions*: `M` (`B x draft_len <= 16`), `Draft Architecture`)
- **Eligibility Condition**: Speculative decoding targets (`has_spec`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**45/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**12/49** Targets) — **33.3%** of eligible models / **26.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (3) | 7 (2) | 0 | 0 | 1 (1) |

- **Stratified by Architecture**: `SM100`: **2/11** | `SM103`: **1/19** | `SM107`: **9/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `embed` / `fc_norm` / `accept` / `draft` Python kernels (**33**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/tp2`: `MARKOV16` runs up to `M <= 16`; `kimi_k3_vl` DSpark Markov runs up to `M <= 16`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Collapses Sequential Draft Sub-Kernels into 1 Launch**: Fusing `embed+fc_norm+concat` (`draft_input`) or multi-step Markov verify+accept+draft keeps small `[B * draft_len, H]` tensors in registers/SMEM (`M <= 8..16`).
- **Limitations, Resource Costs & Prerequisites**:
  - **Strict `M <= 16` SMEM Cap**: Markov chain fusion runs out of SMEM/registers as `B * draft_len` exceeds `8..16`.
- **Composable With**: `B=1 LL Markov`, `dspark_tailfork`, `12-Bit / Quantized Draft Head`, `DFlash2 Rings`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: separate `embed+fc_norm+draft` Python launches or `In-Forward MTP`. `Resource-Budget Contention`: SMEM/register capacity caps Markov chain at `M <= 8..16`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`, `dep2ctx`) | Markov `M <= 8`/`16` (`MARKOV16` on `tp2`); `capture_norm`/`chunk_norm`/`draft_input` `M <= 8` (`tp2`/`tp8`) or `<= 48`; `dspark_prefill_store` 1 call/chunk | `dspark_markov_chain.py`, `m31_markov_epilogue.py`, `m31_capture_norm.py`, `m31_chunk_norm.py`, `m31_draft_input.py`, `dflash_merge.py`, `dspark_prefill_store.py`, `tailGlueSm107.cu`, `s1bFoldSm107.cu` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4`, `sm_107` DSpark targets | DSpark Markov loop & `k3_spec_accept` (`M <= 16`), `k3_ctx_kv` | `k3_dspark_markov_chain.py`, `k3_markov.py`, `k3_spec_accept.py`, `k3_ctx_kv.py` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | DFlash2 draft sublayers (`draft_len <= 7`) | `dflash2_ar_conv_add_rmsnorm.py`, `dflash2_conv_add_rmsnorm.py`, `dflash2_gen_prepare.py` |
