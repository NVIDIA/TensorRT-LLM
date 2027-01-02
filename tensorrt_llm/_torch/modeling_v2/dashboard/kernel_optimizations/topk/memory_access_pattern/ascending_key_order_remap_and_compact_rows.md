<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ascending Key-Order Remap & Compact Latent-Row Packing

Reorders selected Top-K positions into ascending key order (pushing `-1` padding slots to the tail) and translates them into physical KV pool row indices for coalesced downstream attention reads.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Sorts selected physical KV page IDs ascending for coalesced HBM bursts (`dsa_topk_order_remap`) or packs `kpool` tokens into contiguous sparse buffers. (*Tracked dimensions*: `M`, `K_select`, `KV Cache Locality`)
- **Eligibility Condition**: Large-K (`512/2048`) MLA sparse-indexer targets (`mla` & `sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**24/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**11/49** Targets) — **60.0%** of eligible models / **45.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (3) | 10 (3) | 10 (3) | 10 (3) | 3 (2) |

- **Stratified by Architecture**: `SM100`: **4/6** | `SM103`: **7/14** | `SM107`: **6/10** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Direct unsorted Top-K page table indices (`deepseek_v41`, `mistral_large4`, `glm_moe_dsa/tp8+ht`) (**13**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Coalesces Scattered KV Cache Gathers**: Sorting selected KV page IDs in ascending physical order turns random HBM page reads into cache-friendly ascending bursts; compact row packing drops unselected `kpool` rows.
- **Limitations, Resource Costs & Prerequisites**:
  - **Sorting/Remap Pass Overhead**: Adds an extra sort/scatter step on `K=512/2048` indices, worthwhile only when downstream KV gather savings exceed sort cost.
- **Composable With**: `Large-K GVR / Radix Top-K`, `Fused kpool_select`, `TMA 4-Row KV Gather`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: direct unsorted Top-K page indices (when downstream FMHA handles scattered pages in parallel).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | Decode/verify `rows = 1..224`, `topk = 2048`, `kv_len = 1.5K..262K` | `dsa_topk_order_remap.py` (ascending sort + global pool remap), `rubin_dsa_topk_remap.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_107__ll` | All sparse MLA decode/prefill steps (`_GROUP_REMAP=True`) | `self_attn_req_index_to_global.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | Context SP rows (`indexer_topk -> kpool_expand -> compact_sparse_rows`) & decode (`kpool_select`) | `kpool_expand.py`, `compact_sparse_rows.py` (packs expanded row IDs from column 0, `-1` padded) |
