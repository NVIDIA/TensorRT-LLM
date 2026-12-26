<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Two-Level `block_max32` Pruning, Fused `kpool_select`, Forced Windows & QSA Expand

Eliminates full-score-matrix scans or multi-kernel Top-K -> expand -> compact launches by fusing pre/post-steps into the scoring or Top-K kernel.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Fuses score reduction (`block_max32`), Radix/Group-Bound Top-K, forced SWA/init windows, `kpool` expansion, and key-table remapping to avoid writing `[M, C]` intermediates. (*Tracked dimensions*: `M`, `K_select`, `Boundary Fusion`)
- **Eligibility Condition**: All sparse-indexer targets (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **7/13** Models (**35/49** Targets) — **100.0%** of eligible models / **94.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 33 (6) | 33 (6) | 32 (6) | 26 (6) | 10 (5) |

- **Stratified by Architecture**: `SM100`: **8/8** | `SM103`: **18/18** | `SM107`: **19/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard standalone `cute_dsl_indexer_topk_decode` without fused expand/remap (`glm_moe_dsa` SM107) (**2**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates `[M, C]` Score Materialization**: Two-level `block_max32` prunes 32-token blocks before fine scoring; fusing `Top-K + kpool_expand + compact + forced_windows` keeps intermediate indices in SMEM/registers.
- **Limitations, Resource Costs & Prerequisites**:
  - **Tight Kernel Coupling & Width Limits**: Fused `kpool_select` ties scoring/window policy/compaction into one Triton/CuTe kernel capped at `width <= 32800` pools.
- **Composable With**: `CuTe DSL / UMMA Scorers`, `Self-Sampling GVR / Radix Top-K`, `Ascending Key-Order Remap`, `kpool=4`, `Static Forced Windows`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: standalone decoupled `cute_dsl_indexer_topk_decode` without fused expand/window/remap.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Decode/verify steps matching `block_select_rows(n, width, topk, publish_k)` | `csa2_indexer_decode.py` (upstream logits writes `block_max32` `[n, ceil(width/256)*8]`; `csa2_block_select` reads `1/32` data first) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | Decode/verify `MTP-3` (`requests = 1..64, tokens = 1..4, width <= 32800`) | `kpool_select.py` (fuses pool Radix Top-K + `kpool_expand` + `compact_sparse_rows` into 1 launch) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | Decode `M >= 256` (`_TOPK_ROWS_MIN_ROWS=256`, split `>= 1024`) | `qsa_topk_expand_decode.py`, `qsa_topk_expand_cluster__decode.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` TP targets | Decode `M <= 48` (`blocks = 129..9216`), `FSEL <= 8` | `m3_select_long_dsl.py` (forces `init_blocks`/`local_blocks` inside register loads, avoiding a mask launch) |
| `kimi_k31` | All 7 `kimi_k31` targets | `rows = 1..224`, `topk = 2048` | `dsa_topk_order_remap.py` (merges ascending sort with physical `block_table` remap in 1 launch) |
| `glm_moe_dsa` | `sm_103__tep4`, `tp8`, `mistral_large4` (all 6) | Decode `M <= 64` / `16` | `cute_dsl_indexer_q_side_k_cache.py`, `cute_dsl_indexer_k_cache_update.py` |
