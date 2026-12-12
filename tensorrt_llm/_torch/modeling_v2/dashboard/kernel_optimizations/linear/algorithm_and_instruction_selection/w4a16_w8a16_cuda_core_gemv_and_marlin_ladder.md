<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Weight-Bandwidth-Bound W4A16/W8A16 GEMV & Marlin Ladder

Uses custom CUDA-core or Marlin W4A16/W8A16 kernels at tiny `M` where activation quantization and tensor-core GEMMs are slower than streaming low-bit weights directly.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M <= 2` (`qkv`) or `<= 3` (`qkvz`, `out`, `o`): CUDA-core W4A16 GEMV; `M <= 32`/`64`: Marlin (`fp32_reduce >= 17`); `> 32`/`64` & LM head `>= 56`: W4A4 | `nvfp4_w4a16_gemv.py`, `marlin_nvfp4_w4a16.py`, `nvfp4_gemm_sm120.py`, `_small_n_gemv.py` (`N=96`) |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 `in_proj` / narrow GEMV `M <= 8` (`_INPROJ_NVFP4_MAX_ROWS=8`, `_GEMV_NARROW_N=8`); FP8 GEMV `1..16` (`sh_dn 1..8`, head `<= 16`) | `nvfp4_gemv.py`, `fp8_gemv.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | W8A16 decode projections (`M <= 16` / low-M buckets) | `fp8_gemv.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__*`, `kimi_k3_nvfp4__sm_107__*` | Weight-bandwidth-bound decode projections `M <= 8` | `k3_fp8w_lowm_gemm.py`, `k3_head_gemv_kernel.py` |
