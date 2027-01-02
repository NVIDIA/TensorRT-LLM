<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 4-Token `kpool` Grouping & AOT Reverse `k2q` CSR

Organizes sparse indexer keys into 4-token pooled states (`kpool`) or ahead-of-time `q2k -> k2q` reverse CSR tables for coalesced block-sparse scoring.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Groups 4 consecutive KV tokens under 1 shared index-K representative (`kpool=4`, 4x smaller index pool) or builds reverse `k2q` CSR in context sparse attention. (*Tracked dimensions*: `M` (`Prefill` vs `Decode`), `Sparse Indexer`, `SeqLen`)
- **Eligibility Condition**: Sparse-MLA/indexer targets (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**15/49** Targets) — **28.6%** of eligible models / **40.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (1) | 4 (1) | 4 (1) | 15 (2) | 15 (2) |

- **Stratified by Architecture**: `SM100`: **4/8** | `SM103`: **4/18** | `SM107`: **9/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: 1-token index granularity (`deepseek_v41`, `glm_moe_dsa`, `kimi_k31`, `mistral_large4`, `qwen4_exp`) (**22**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **4× Smaller Index Pool (`kpool=4`) & Coalesced Context (`k2q` CSR)**: Grouping 4 KV tokens per index vector cuts indexer scoring compute & bandwidth by 4×; AOT reverse `k2q` CSR converts scattered sparse KV gathers into sequential page reads.
- **Limitations, Resource Costs & Prerequisites**:
  - **Coarser Selection Granularity & AOT CSR Build Cost**: `kpool=4` forces 4-token selection blocks (slight sparsity loss if attention is spiky); `k2q` CSR adds host/GPU pre-pass cost suited to prefill (`M >= 65`).
- **Composable With**: `kpool=4` composes with `Fused kpool_select` & `Query-Group Union Sparse MLA`; `k2q CSR` composes with `Small-K Group-Bound Select` (`M >= 65` prefill)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `kpool=4` is exclusive with `1-token` Top-K (`K=2048` DSA/CSA2); `k2q CSR` prefill is exclusive with `16-CTA` decode (`M <= 128`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4`, `sm_100__default*` | All MLA tokens (`glm_kpool_index_state_dim=288`, `kpool=4`) | `kpool_update.py` + `kpool_umma.cu` (pools 4 keys per summary entry) |
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` & 5 `minimax_m3_*` targets | Context prefill sparse MSA attention | `csrc/msa_aot/build_k2q_extension.py` (`build_k2q_csr.cu`) |
