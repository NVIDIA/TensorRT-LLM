<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load-Time Absorbed MLA `k_b` / `v_b` Stride Repacking

Splits and transposes `kv_b_proj` weights at `load_weights` / `post_load_weights` into per-head `k_b` and `v_b` views matching absorbed MQA decode (`d=512`) and BMM strides.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Splits, transposes, and aligns `kv_b_proj` into contiguous `k_b` (`W_UK`) and `v_b` (`W_UV`) slices once at load so decode runs MQA without runtime transposes (`M`-invariant). (*Tracked dimensions*: `MLA Architecture` (`M`-invariant load-time transform))
- **Eligibility Condition**: All MLA model targets (`mla`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**32/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **7/13** Models (**32/49** Targets) — **100.0%** of eligible models / **100.0%** of eligible targets

- **Stratified by Architecture**: `SM100`: **9/9** | `SM103`: **15/15** | `SM107`: **15/15** | `SM120`: **0/0**

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Unlocks Zero-Copy MQA Decode**: Pre-splitting and transposing `kv_b_proj` into contiguous `k_b`/`v_b` buffers lets decode absorb `W_UK`/`W_UV` into `q`/`o` projections without runtime tensor transposes.
- **Limitations, Resource Costs & Prerequisites**:
  - **Load-Time Memory Alignment Padding**: Storing separate transposed `k_b`/`v_b` views slightly increases load-time alignment padding and assumes absorbed decode semantics.
- **Composable With**: All MLA decode kernels (`16-CTA`, `PrimTS`, `Query-Group Union`, `TRTLLM-Gen`, `FlashMLA`, `Folded v_b`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (phase): `Non-Absorbed Context MHA` (prefill expands `k_nope` + `v` rather than absorbing `k_b`/`v_b`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | All MLA decode/verify tokens | Pre-split `k_b` / `v_b` in `modeling.py` / `weights.py` |
| `deepseek_v41` | All 3 `deepseek_v41` targets (`dep`, `dep2`, `tep8`) | All CSA2 decode/context steps | `weights.py` splits & aligns `k_b`/`v_b` / `o_a`/`o_b` |
| `glm_moe_dsa` | All 4 `glm_moe_dsa` targets | All MLA decode steps (`H=16/8/4`, `d_v=512`) | `weights.py` / `cute_dsl_absorbed_bmm.py` |
| `glm5_next` | All 4 `glm5_next` targets | All sparse MLA decode steps (`H=16`, `d=512`) | `weights.py` / `layers/mla.py` |
| `kimi_k31` | All 7 `kimi_k31` targets | All DSA MLA decode steps (`H=96/12/6`) | `weights.py` pre-transposes `k_b` for `W_UK` absorption |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | All MLA decode steps (`M <= 16` fused `k3_mla_q_fused` & general) | `mla.py` / `weights.py` |
| `mistral_large4` | All 6 `mistral_large4` targets | All MLA decode steps | `weights.py` |
