<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swap-AB (`B @ A^T` MMA Orientation for Low-M Decode & MoE)

Swaps MMA operands A and B (`C^T = B @ A^T`) so the tiny runtime activation dimension `M` maps onto the tensor-core MMA N-tile (`16`/`32`/`64` instead of fixed `128`/`256` M-tile) while weights stay in the 128-row MMA M-tile. This slashes tile padding waste at small `M`, boosts cold-L2 decode GEMM throughput on GB300/Rubin, and lets column-major epilogues emit row-major `[M, N]` outputs without a transpose.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Maps small activation `M` onto flexible MMA N-tile (`16..256`) and large weight `N` onto `128`-row M-tile (`!sm120`), slashing tile padding and cold-L2 decode latency. (*Tracked dimensions*: `M`, `N`, `Arch`)
- **Eligibility Condition**: SM100/SM103/SM107 Blackwell/Rubin targets running `tcgen05` / CuTe DSL / DeepGEMM tensor-core GEMMs or grouped MegaMoE kernels (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**33/49** Targets) — **50.0%** of eligible models / **68.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 33 (6) | 33 (6) | 28 (6) | 21 (6) | 11 (4) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 14 (3) | 33 (6) | 17 (4) |

- **Stratified by Architecture**: `SM100`: **3/12** | `SM103`: **10/22** | `SM107`: **22/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Direct BF16 Split-K / TGV 2-CTA (`kimi_k31/sm_103`, `glm5_next`) (**7**); W4A16/W8A16 GEMV + `mid_rows_mm` (`qwen4_exp` uses Swap-AB internally in `mid_rows_mm` 17..256) / `modules/linear.Linear` (**8**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `deepseek_v41/csa2_mxfp8_linear.py`: engine autotuner selects non-swap CuTe DSL GEMM in warm L2, whereas under cold-L2 decode streaming `cutedsl_swap_ab` is fastest up to `_SWAP_AB_MAX_ROWS = 256` on GB300.
  - `minimax_m3_1/tp2` `dspark_draft_head_fp4.py`: FlashInfer SM103/SM107 FP4 Swap-AB rejects `m % 8 != 0` (`M=7` or `14`), falling back to `swap_ab=False` or MXFP8 Swap-AB (`tile_n=16`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates M-Tile Padding Waste**: Swapping `C^T = B @ A^T` puts small `M` (`16..256`) on the flexible N-tile (`16/32/64`) and large `N` on the 128-row M-tile, avoiding 128/256-row padding.
  - **Cold-L2 Streaming Advantage & Zero Transpose**: Outperforms standard autotuned CuTe DSL tactics under cold-L2 decode (`M <= 256` in `csa2_mxfp8_linear.py`) and emits row-major `[M, N]` directly from column-major epilogues.
- **Limitations, Resource Costs & Prerequisites**:
  - **Alignment & Tiny-M Floor**: SM103/SM107 FP4 Swap-AB kernels reject `m % 8 != 0` (`M=7`/`14` in `dspark_draft_head_fp4.py`), and below `M <= 8..16` custom `tcgen05`/CUDA-core GEMVs still win.
  - **Warm-vs-Cold Autotuner Mismatch**: Standard warm-L2 autotuning mis-picks non-swapped tactics (`deepseek_v41`), requiring explicit cold-L2 row cutoffs (`_SWAP_AB_MAX_ROWS=256`).
- **Composable With**: `Direct Row-Strided Outputs`, `PDL Pre-Wait` (prewait operand A), `Runtime Activation Swizzle` (`R128c4`/`128x4`), `Epilogue Pre-Quant`, `AR_PUSH` (`lamport_push_gemm` / `bf16_ar_push_gemm`), `Persistent TMA Pipelines` (`_swapped_dense_gemm_persistent`), `st.async` (`mid_rows_mm`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same GEMM call): `CUDA-Core / tcgen05 Weight-as-A GEMV` (below `M <= 8..16`), `Non-Swapped Persistent / cuBLASLt` (`M >= 128..1024`), `W4A16 Marlin`. `Resource-Budget Contention`: FP4 Swap-AB on SM103/107 rejects unaligned `m % 8 != 0` (`M=7`/`14`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | MXFP8 decode/verify `M <= 256` (`_SWAP_AB_MAX_ROWS=256`, cold-L2 profiled); FP8 shared expert `> low_m_max` | `csa2_mxfp8_linear.py` (`cutedsl_swap_ab`), `shared_expert_fp8.py` (`fp8_swap_ab_gemm`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64` & persistent dense/TGV projections | `_swapped_tgv_gemm.py`, `_swapped_dense_gemm_persistent.py` (`orientation="swapped"`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | DEP4/DEP16 MegaMoE generation buckets (`64/128/192`+) | `block_scaled_swap_ab_mega_moe_kernel_gen_specialized.py` (Swap-AB MegaMoE) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8`, `nvfp4_default` | Rubin MXFP8 dense projections (`_get_cute_dsl_swap_ab_candidates`) | `rubin_dense_blockscaled_gemm.py` (`swap_ab=True` tactics) |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets (`sm_100` x2, `sm_107` x5) | `sm_100`/`103` `fp8_swap_ab_gemm(disable_ue8m0_cast=True)` & `sm_107` MXFP8 CuTe `swap_ab` tactics | `sm107_linear.py`, `k3_fp8w_lowm_gemm.py`, `_mxfp8_gemm.py`, `_mxfp8_gemm_ull.py` |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | `dep` `> 32` rows (`128x64` `swap_ab=True`); draft head `M = 7` (`tile_n=16`); `lamport_push_gemm` (`M <= 48`) | `gemm_provider.py`, `dspark_draft_head.py`, `m3_draft_head_gemm.py`, `lamport_push_gemm.py`, `mxfp8_cute_pinned_tactics.py` |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_103`/`107` x `tp`/`tep`/`dep`) | Pre-quantized FP8 128x128 dense linear layers (all `M`) | `fp8_prequantized_swap_ab_gemm.py` (`fp8_gemm_nt` DeepGEMM Swap-AB) |
