<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Query-Group Union Sparse MLA (MTP / Verify)

Computes sparse MLA decode across the union of Top-K selections of a request's verification query rows (`1 + draft_len`), amortizing KV page loads across speculative verify tokens.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Takes the union of selected KV pages across MTP verify tokens of the same request so 1 KV read feeds all `1 + draft_len` query tokens in one Tensor Core tile. (*Tracked dimensions*: `M` (`Verify DraftLen > 1`), `Sparse Indexer`, `Heads`)
- **Eligibility Condition**: Sparse-MLA targets supporting speculative MTP verify (`mla` & `sparse_idx` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**23/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **2/13** Models (**2/49** Targets) — **40.0%** of eligible models / **8.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 2 (2) | 2 (2) | 1 (1) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **1/6** | `SM103`: **2/13** | `SM107`: **0/10** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Per-token independent sparse MLA gather (`TRTLLM-Gen` / `FlashMLA` / `csa2`) (**21**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm_moe_dsa/tep4`: `M <= 64` for `MTP 1..6` (`H=16, topk=2048`); `glm5_next/nvfp4_tp4`: `dt <= 8`, cluster decode `T <= 12`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Amortizes KV Page Reads Across MTP Verify Tokens**: Taking the union of selected pages across `1 + draft_len` tokens of the same sequence reads shared KV blocks once per Tensor Core Q-tile instead of `1 + draft_len` separate times.
- **Limitations, Resource Costs & Prerequisites**:
  - **Union Page Bloat if Drafts Diverge**: If speculative tokens attend to disjoint pages, the union size grows toward `(1 + draft_len) * top_k`, diluting sparse compute savings.
- **Composable With**: `Absorbed MLA Repacking`, `kpool` / `Ascending Key-Order Remap`, `Fused QK-Norm + RoPE + Append`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same MTP verify attention call): `Per-Token Sparse MLA` (`16-CTA`, `FlashMLA`, `TRTLLM-Gen`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Verify steps `M <= 64` with `MTP 1/2/3/4/5/6` (`H=16, topk=2048`) | `self_attn_fmha_sparse_mla_union_h16_qk576_v512_topk2048_fp8_bf16.py` / `cute_dsl_sparse_mla_decode_union.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | Verify steps `dt <= 8`, cluster decode `T <= 12` (`kAttnClusterMaxTokens=12`), tiled decode `B * ceil(dt/qt) >= 64` (`ATTN_TILED_MIN=64`) | `csrc/kernels/fmla_union.cu` + `sparse_mla_fmla.cu` + `sparse_mla_umma.cu` |
