<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swapped-AB Tiles & Direct Row-Strided Outputs

*(See [Swap-AB GEMM & MegaMoE](../algorithm_and_instruction_selection/swap_ab_gemm.md) for the full 6-model / 33-target adoption breakdown of Swap-AB MMA orientation across `deepseek_v41`, `glm_moe_dsa`, `kimi_k31`, `kimi_k3_vl`, `minimax_m3`, and `mistral_large4`.)*

Orients A/B operands in persistent MMA loops for higher tensor-core utilization at low `M` (avoiding output transposes), or writes outputs directly into row-strided target slices without staging buffers.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Column-major epilogue emits row-major `[M, N]` directly under Swap-AB or writes directly to strided slices without staging copies. (*Tracked dimensions*: `M`, `N`, `Arch`)
- **Eligibility Condition**: All Blackwell/Rubin targets executing low-M dense or block-scaled projections (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**18/49** Targets) — **25.0%** of eligible models / **37.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 18 (3) | 18 (3) | 12 (3) | 6 (1) | 6 (1) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 0 | 18 (3) | 13 (2) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **6/22** | `SM107`: **12/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Remaining targets (30): write standard contiguous `[M, N]` outputs or slice/concatenate in Python (**30**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Transpose & Staging Copies**: Writing column-major Swap-AB outputs directly in row-major `[M, N]` or into strided slice destinations removes extra transpose launches and staging HBM round-trips.
- **Limitations, Resource Costs & Prerequisites**:
  - **Non-Coalesced Narrow Stride Risk & Epilogue Register Pressure**: Strided/transposed stores require wider epilogue SMEM staging or careful vector alignment when `N` or slice stride is misaligned.
- **Composable With**: `Swap-AB GEMM`, `Persistent TMA Pipelines`, `PDL Pre-Wait`, `Vocab-Sharded / Draft Head` (`m3_draft_head_gemm`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same epilogue store): `AR_PUSH` multicast stores (writes to peer Lamport slot instead of strided local slice), standard contiguous `[M, N]` staging.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode dense & TGV projections `M <= 64` | `_swapped_dense_gemm_persistent.py`, `_swapped_tgv_gemm.py` |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_103`/`107` x `tp`/`tep`/`dep`) | Pre-quantized FP8 128x128 linear layers | `fp8_prequantized_swap_ab_gemm.py` (single DeepGEMM swapped-AB launch) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` | Draft head GEMMs (`M <= 48`) | `m3_draft_head_gemm.py` (writes FlashInfer MXFP8 GEMM straight to row-strided slice) |
