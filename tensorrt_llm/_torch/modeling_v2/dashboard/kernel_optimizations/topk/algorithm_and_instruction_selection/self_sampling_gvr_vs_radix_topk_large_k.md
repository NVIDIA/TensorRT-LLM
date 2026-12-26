<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Large-K (`512/2048`) Self-Sampling GVR vs. Multi-Pass Radix Top-K

Routes `K=2048` / `K=512` Top-K across self-sampling GVR (deterministic or heuristic), multi-CTA/register-resident radix histogram select, or exact radix fallback based on row width, stride alignment, and ties.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: When `C` is large and row stride is 16B-aligned, single-pass Self-Sampling GVR avoids 4-pass Radix global histogram traffic; mis-aligned or shorter widths stay on 4-pass Radix. (*Tracked dimensions*: `K_select (512/2048)`, `C (SeqLen Width)`, `M`)
- **Eligibility Condition**: Large-K (`512/2048`) sparse-indexer targets (`sparse_idx` & `f != minimax_m3`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**26/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**25/49** Targets) — **100.0%** of eligible models / **96.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 23 (5) | 22 (5) | 22 (5) | 16 (5) | 8 (4) |

- **Stratified by Architecture**: `SM100`: **8/8** | `SM103`: **16/16** | `SM107`: **11/12** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `glm_moe_dsa/ll` (`glmDsaHistTopK`): distributed TP histogram Top-K; `minimax_m3` uses `K=16` group-bound register select (**1**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm_moe_dsa/tep4`: GVR activates above `_DEC_TOPK_GVR_ABOVE = 16384` (single-block `<= 8192`); `qwen4_exp` splits prefill at `M >= 256`/`1024`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Single-Pass GVR Eliminates 4-Pass Radix Traffic**: On long, 16B-aligned rows (`C >= 16K`), Self-Sampling GVR picks `K=2048` thresholds in 1–2 streaming reads rather than 4 global Radix histogram passes.
- **Limitations, Resource Costs & Prerequisites**:
  - **Alignment/Tie Fallback & Short-Width Overhead**: Non-16B-aligned strides, short widths (`<= 8192`), or deterministic tie constraints still force fallback to 4-pass Radix.
- **Composable With**: `CuTe DSL / UMMA MQA Scorers`, `Ascending Key-Order Remap`, `Two-Level block_max32 / kpool_select`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same selection call): `Distributed Key-Sharded Histogram Top-K` (`glm_moe_dsa/ll`), `Small-K Group-Bound Register Select` (`K=16`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | `top_k=2048`, `kv_len <= 262144`, `B*next_n=16..96` (when stride%4 & 16B aligned -> GVR; else CUDA radix) | `rubin_gvr_topk_decode.py`, `gvr_topk_decode.py` / `_clus` / `_reg` / `_regclus`, `indexer_topk_decode.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | `top_k=2048`, `step.n <= 4096` (GVR if aligned & `heuristic`, else `cute_dsl_indexer_topk_decode`) | `csa2_indexer_decode.py` (`selfsampling_topk_run_varlen` + fallback radix) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `select_k=512` pools (`2048` tokens), `width <= 32800` pools, `B*T <= 256` decode / SP prefill | `indexer_topk.py` (`cute_dsl_indexer_topk_decode`), `kpool_select.py` (register & chunked radix) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ht` | `top_k=2048`; `tep4` GVR above `_DEC_TOPK_GVR_ABOVE=16384`, single-block `<= 8188`, split-work `<= 3020`, `512`-thread / `2048`-bin histogram | `self_attn_indexer_topk_histogram.py`, `cute_dsl_indexer_topk_decode.py`, `gvr_topk.py` |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_103`/`107`) | `top_k=2048`, `4096 <= width <= 1048584`, `rows <= 64` (verify `4, 8, 16` up to `1M` cols) | `cute_dsl_radix_topk_decode.py` (`_MIN_COLUMNS_PER_BLOCK=2048, _MAX_BLOCKS_PER_ROW=10`), `cute_dsl_gvr_topk_prefill.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | Prefill `M >= 256` (`_TOPK_ROWS_MIN_ROWS=256`, split `>= 1024`), clustered decode QSA Top-K | `qsa_topk_expand_cluster__decode.py`, `qsa_topk_rows_cute__prefill.py`, `qsa_topk_select.py` |
