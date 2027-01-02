<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `tcgen05` Block-Scaled Decode GEMVs & Swapped-AB GEMMs

Executes low-M MXFP8/FP8/NVFP4 linear projections on Blackwell `tcgen05` UMMA tensor cores, using swapped A/B tiles when `M` is smaller than the native MMA M-tile.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Weight-as-A `128`-row tile streaming + narrow `M` (`N=8..48` MMA B-tile) + `K`-split / ring buffer depth (`K <= 768` unsplit vs. `Long-K` split) + weight-byte cache threshold (`<= 16 MiB` low-M). (*Tracked dimensions*: `M`, `K`, `N`, `Arch`)
- **Eligibility Condition**: SM100/103/107 targets with MXFP8/FP8 block-scaled dense projections (`mxfp8_lin` or `fp8_lin` on SM100/103/107).
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**46/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**25/49** Targets) — **60.0%** of eligible models / **54.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 25 (6) | 25 (6) | 21 (6) | 12 (5) | 11 (3) |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 9 (2) | 25 (6) | 25 (6) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 4 (2) | 25 (6) | 15 (4) |

- **Stratified by Architecture**: `SM100`: **1/11** | `SM103`: **10/20** | `SM107`: **16/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `kimi_k3_vl` (7): uses `k3_fp8w_lowm_gemm` / `_mxfp8_gemm` + `fp8_swap_ab_gemm` custom ops (**7**); `glm5_next` (4), `gpt_oss` (1), `inkling2` (1), `qwen4_exp/fp8` (1), `kimi_k31/sm_103+defaults` (4), `glm_moe_dsa` others (3): run `1x128` DeepGEMM FP8, BF16 dense, or `modules/linear.Linear` (**14**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/tp2` `mx_gemv/op.py`: `split=8` shared `gate_up` at `17..32` rows improved standalone microbench (`8.76 -> 7.58 us`) but regressed full-step latency by `+228 us` at `M=32` due to SM contention with concurrent routed MoE.
  - `deepseek_v41/csa2_mxfp8_linear.py`: `M <= 16` (`SMALL_M_ROWS`) uses low-M FP8-weight kernel only under CUDA-graph decode and when `weight_bytes <= 16 MiB`; eager/prefill steps take quantized MXFP8 GEMM.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Weight-as-A `128`-Row Streaming on `tcgen05`**: Maps weights onto the 128-row MMA A-operand and `M <= 8..48` tokens onto the narrow B-operand (`N=8..48`), reading `128x4`/`R128c4` scales straight into TMEM with zero runtime transpose.
  - **Low-M Cache & Launch Efficiency**: Avoids GEMM prologue padding waste and hides weight TMA latency behind PDL waits (`a_tmem` frees SMEM stages).
- **Limitations, Resource Costs & Prerequisites**:
  - **TMEM & Register Capacity Ceiling**: `tmem_cols <= 512` caps concurrent `M`, `ring`, `nacc`, and `a_tmem` depth; long `K` requires cluster `split-K` + mailbox merge.
  - **Upstream Format & Contention Sensitivity**: Requires pre-quantized MXFP8/FP8/NVFP4 inputs (or kernel-prologue quant) and can regress full-step latency via SM contention with concurrent MoE (`split=8` at `M=32` regressed `+228 us` in `m3_1/tp2`).
- **Composable With**: `TMEM nacc`, `st.async` cluster split-K, `PDL Pre-Wait`, `Runtime Activation Swizzle` (`128x4`/`R128c4`), `m3_prequant.SLOT` handoff, `AR_PUSH` (`split <= 4`), `uGPU Locality`, `MXFP8 Bit-Recovery`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same linear call): `BF16 Split-K/TGV`, `W4A16/W8A16 GEMV & Marlin`, `Dense Persistent / cuBLASLt`. `Resource-Budget Contention`: `a_tmem` + `nacc` + `ring` + larger `M` share the `512`-col TMEM ceiling; `split=8` GEMV contends for SMs with concurrent MoE at `M=32`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | `M <= 8` (`m3_mx_gemv`), `M = 1..48` (`MX_GEMV48` / `LINEAR_CUBLASLT_GEMM`), agg prefill `>= 8192` | `m3_mx_gemv_kernel.py`, `m3_mx_gemv_bf16.py`, `m31_rubin_mxfp8.py`, `m31_agg_prefill_cublaslt.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Decode small-M (`<=32` GEMV provider) & `>32` pinned CuTe DSL MXFP8 GEMMs (`proj_pin`) | `gemm_provider.py`, `proj_pin.py`, `mxfp8_cute_pinned_tactics.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `M <= 64` (`self_attn_decode_projections_mxf8.py`, swapped-AB `tgv`/`persistent`) | `_projection_tcgen05_mxf8_template.py`, `_swapped_tgv_gemm.py`, `_swapped_dense_gemm_persistent.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Decode/verify rows (`M <= 32` / `224`) | `rubin_mxfp8_gemm.py`, `rubin_dense_blockscaled_gemm.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | `1..16` (`fp8_gemv`), `17..256` (`mid_rows_mm` on `tcgen05`, head `<= 128`), `>= 2/512` FP8 GEMM | `mid_rows_mm.py` (`tcgen05`), `fp8_per_tensor_mm.py` |
| `mistral_large4` | All 6 `mistral_large4` targets | Pre-quantized FP8 swapped-AB (`fp8_prequantized_swap_ab_gemm`) & SM107 low-M FP8 block-scale | `fp8_prequantized_swap_ab_gemm.py`, `cute_dsl_fp8_block_scale_linear.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | CSA2 MXFP8 linear layers (`q/kv/o`) across decode & context | `csa2_mxfp8_linear.py` |
