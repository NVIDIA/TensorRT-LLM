<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Weight-Bandwidth-Bound W4A16/W8A16 GEMV & Marlin Ladder

Uses custom CUDA-core or Marlin W4A16/W8A16 kernels at tiny `M` where activation quantization and tensor-core GEMMs are slower than streaming low-bit weights directly.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Avoids activation quantization tax & 64/128-row MMA padding at small `M`; uses CUDA-core/split GEMV when `N` is too narrow to fill SMs (`N=96` or `in_proj`/`sh_dn`), transitioning to Marlin and W4A4 as `M` rises. (*Tracked dimensions*: `M`, `N`, `Arch`)
- **Eligibility Condition**: Targets with weight-bandwidth-bound FP4/FP8 quantized linear projections (`nvfp4_lin` or `fp8_lin`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**38/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**10/49** Targets) — **37.5%** of eligible models / **26.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 10 (3) | 3 (2) | 1 (1) | 0 | 0 |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 10 (3) | 10 (3) | 3 (2) |

- **Stratified by Architecture**: `SM100`: **4/8** | `SM103`: **2/14** | `SM107`: **7/21** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `minimax_m3` (11), `deepseek_v41` (3), `glm_moe_dsa` (4), `mistral_large4` (6), `glm5_next` (4): quantize activations into `tcgen05` MXFP8/FP8/NVFP4 GEMV or run BF16 dense at low `M` (**28**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen3_5`: dispatch breakpoints measured on 188-SM SM120 (`_small_n_gemv` for `N=96, K=5120`, `nvfp4_w4a16_gemv` `M <= 2..3`, `marlin_nvfp4_w4a16` `<= 32/64` with `fp32_reduce` at `>= 17`, `W4A4` past `32/64` and `LM_HEAD >= 56`).
  - `qwen4_exp`: `nvfp4_gemv` up to `M <= 8`, `fp8_gemv` up to `M <= 16` (`sh_dn` `1..8`), transitioning to `mid_rows_mm` (`17..256`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Activation Quantization Tax**: Streams BF16 activations directly without launching `fp4_quantize` / `mxfp8_quantize` or padding `M` to 64/128-row block-scaled Tensor Core tiles.
  - **Bandwidth-Matched Low-Bit Decompression**: Online register unpacking of 4-bit/8-bit weights (`nvfp4_w4a16`, `marlin`) cuts HBM weight traffic 2×–4× while keeping latency minimal at `M <= 3..64`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Compute Ceiling at Larger `M`**: CUDA-core FMAs and Marlin dequantize instructions quickly become ALU-bound once `M` reaches ~`17..65`, where `W4A4` / `MXFP8` Tensor Cores take over.
  - **Extra Weight Layout Replicas**: Running CUDA-core GEMV, Marlin, and W4A4 across `M` tiers requires storing multiple packed weight formats at load (`_nvfp4_recipes.py`), increasing GPU memory footprint.
- **Composable With**: `PDL Pre-Wait`, `Multi-Layout NVFP4 Weight Recipes` (`_nvfp4_recipes.py` prepares GEMV/Marlin/W4A4 replicas), `Weight Scale Swizzle` (`128x4`), `AR_PUSH` (`k3_fp8w_lowm_gemm_push`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same call/activation regime): `Epilogue Pre-Quant` / `Runtime Activation Swizzle` (`W4A16`/`W8A16` deliberately skips activation quantization at `M <= 3..64`), `W4A4 / MXFP8 MMA` (`M >= 41/65`), `BF16 Split-K/TGV`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M <= 2` (`qkv`) or `<= 3` (`qkvz`, `out`, `o`): CUDA-core W4A16 GEMV; `M <= 32`/`64`: Marlin (`fp32_reduce >= 17`); `> 32`/`64` & LM head `>= 56`: W4A4 | `nvfp4_w4a16_gemv.py`, `marlin_nvfp4_w4a16.py`, `nvfp4_gemm_sm120.py`, `_small_n_gemv.py` (`N=96`) |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 `in_proj` / narrow GEMV `M <= 8` (`_INPROJ_NVFP4_MAX_ROWS=8`, `_GEMV_NARROW_N=8`); FP8 GEMV `1..16` (`sh_dn 1..8`, head `<= 16`) | `nvfp4_gemv.py`, `fp8_gemv.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | W8A16 decode projections (`M <= 16` / low-M buckets) | `fp8_gemv.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__*`, `kimi_k3_nvfp4__sm_107__*` | Weight-bandwidth-bound decode projections `M <= 8` | `k3_fp8w_lowm_gemm.py`, `k3_head_gemv_kernel.py` |
