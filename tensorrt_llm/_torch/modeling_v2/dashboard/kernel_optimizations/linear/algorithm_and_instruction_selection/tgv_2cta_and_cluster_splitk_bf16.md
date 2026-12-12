<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# TGV 2-CTA Teardown & Cluster Split-K BF16 GEMMs

Replaces cuBLAS at small decode/verify row counts with Blackwell CuTe DSL TGV (pair-synchronized 2-CTA teardown) or in-kernel cluster split-K BF16 GEMMs.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Blackwell/Rubin targets with BF16 decode/verify linear projections (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**22/49** Targets) — **50.0%** of eligible models / **45.8%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep` | `M = 1..32` (`tep32`/`tep16`/`tep8` measured `low_m_plans.py`), `M = 1..224` (`dep16` measured tables per `(N, K)`) | `low_m_gemm.py` (`direct`, `splitk`, `splitkc`, `tgv`, `tgvchunk`) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | `M = 1..32` (`_CHOICES` direct `M<=12` and split-K `M<=32` across KDA/MLA/LM-head shapes) | `ops/gemm/low_m_bf16_gemm.py` |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm103`/`sm107`) | Target BF16 low-M (`M<=48` on `sm_103`); Drafter BF16 (`DRAFT_LOWM_MAX_ROWS=4`, `tp8` `drafter_down_splitk` 7 draft rows) | `m3_lowm_splitk.py`, `m3_draft_lowm.py`, `drafter_down_splitk.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_107__ht`, `sm_107__ll` | `M <= 64` (`WIDE_MAX_M=64`, `BMM_MAX_M=64`) | `tgv_gemm_dsl.py`, `splitk.py`, `_low_m_splitk.py`, `low_m_gemm.py` |
| `kimi_k3_vl` | `sm_100` (2 targets) & `sm_107` (5 targets) | `B <= 32` (`splitk_tmem`) & `B = 64` (`splitk_tmem64`), `M <= 8` (`k3_decode_gemv`) | `low_m_bf16_splitk.py`, `ull/splitk.py`, `k3_decode_gemv_kernel.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | `M <= 4` (`bf16_gemv_pdl`) & decode shapes via `(M, N, K)` dispatch | `bf16_gemv_pdl.py`, `low_m_bf16_mm.py` |
