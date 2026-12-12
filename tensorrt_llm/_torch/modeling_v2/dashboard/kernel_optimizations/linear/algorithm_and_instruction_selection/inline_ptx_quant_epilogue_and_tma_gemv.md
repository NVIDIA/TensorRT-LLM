<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Inline PTX Quantization Epilogues, TMA GEMV & CUDA-Core FMA Mixers

Applies instruction-level optimizations inside linear kernels: inline PTX NVFP4/MXFP8 packing, custom C++ TMA/pipelined GEMVs, FP32 CUDA-core FMA for narrow mixers, and C++ SwiGLU-OAI launches.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Decode/verify rows (`M <= 32`/`224`) | `rubin_fp8w_lowm_mxfp8.py`, `rubin_latent_fp8_gemm.py` (inline PTX FP8/NVFP4 conversion) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__*`, `kimi_k3_mxfp4__sm_100__*` | Decode `M <= 16` | `k3_latent_fp8_gemm.py` (inline PTX NVFP4 epilogue) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `gemv_stream` `M <= 4`; `gemv_tma` `o_proj` `M <= 4`; `gemv_pipe` `M = 5..8` (`MmtpEhTma <= 8`, `vc_head <= 7`) | `csrc/kernels/gemv_tma.cu`, `gemv_pre.cu`, `fp4_umma.cuh`, `nvfp4_gemm.cu` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | All mHC mixer steps (`[T, 4]` inner dims) | `mhc_gemm_sqrsum.py` (FP32 CUDA-core FMA + sum-of-squares) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Dense SwiGLU-OAI `M = 17..32` (`SWQ_CPP_ROWS` / `M <= 16` in `tp8`), router half-row TF32 | `m31_dense_swiglu.py`, `native_swiglu.py`, `router_half_pin.py` |
