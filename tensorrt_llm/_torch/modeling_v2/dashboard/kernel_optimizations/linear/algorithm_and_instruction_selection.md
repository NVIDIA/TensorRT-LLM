<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Algorithm & Instruction Selection

- **FlashInfer TGV 2-CTA Teardown & Cluster Split-K**:
  - `kimi_k31` (`tgv_gemm.py`, `chunked_tgv_gemm.py`, `splitk_chunked.py`): 2-CTA pair-synchronized teardown (`tgv`) and front-heavy K-chunked cluster split-K for decode BF16 projections.
  - `minimax_m3` (`m3_lowm_splitk.py`, `drafter_down_splitk.py`), `glm_moe_dsa` (`tgv_gemm_dsl.py`, `_low_m_splitk.py`), `kimi_k3_vl` (`low_m_bf16_splitk.py`): in-kernel cluster split-K reductions avoiding separate reduction launches at small M.
- **`tcgen05` Block-Scaled MXFP8 / NVFP4 Decode GEMVs & Swapped-AB GEMMs**:
  - `minimax_m3` (`m3_mx_gemv_kernel.py` `M<=8`), `glm_moe_dsa/sm_103__tep4` (`_projection_tcgen05_mxf8_template.py` `M<=64`), `kimi_k31` (`rubin_dense_blockscaled_gemm.py`), `qwen4_exp` (`mid_rows_mm.py` `17..256` rows on `tcgen05`): use Blackwell `tcgen05` / UMMA tensor cores directly.
  - `glm_moe_dsa` (`_swapped_tgv_gemm.py`, `_swapped_dense_gemm_persistent.py`), `mistral_large4` (`fp8_prequantized_swap_ab_gemm.py`), `qwen4_exp` (`mid_rows_mm.py`): swap A/B operands so small M maps onto the N/M tile dimension of persistent tensor-core mainloops.
- **Weight-Bandwidth-Bound W4A16 / W8A16 CUDA-Core GEMV & Marlin Ladder**:
  - `qwen3_5/sm_120__tp1`: selects `nvfp4_w4a16_gemv.py` (CUDA-core GEMV at `M<=4`) -> `marlin_nvfp4_w4a16.py` (`5..64`) -> tuned `nvfp4_gemm_sm120.py` (`>64` W4A4), plus `_small_n_gemv.py` (Triton CUDA-core GEMV for `in_proj_ba` `N=96`).
  - `qwen4_exp`: uses `bf16_gemv_pdl.py`, `fp8_gemv.py` (W8A16 CUDA-core decode), and `nvfp4_gemv.py` (W4A16).
  - `kimi_k3_vl` (`k3_fp8w_lowm_gemm.py`, `k3_head_gemv_kernel.py`): weight-streaming CUDA-core/CTM GEMVs for `M<=8`.
- **Inline PTX Quantization Epilogues & C++ TMA GEMV**:
  - `kimi_k31` (`rubin_fp8w_lowm_mxfp8.py`, `rubin_latent_fp8_gemm.py`) & `kimi_k3_vl` (`k3_latent_fp8_gemm.py`): emit PTX FP8/NVFP4 conversion instructions directly inside GEMM epilogues.
  - `glm5_next/nvfp4_tp4` (`csrc/kernels/gemv_tma.cu`, `gemv_pre.cu`, `fp4_umma.cuh`): custom C++ TMA GEMVs and FP4 UMMA kernels.
  - `glm5_next/fp8_tp4` (`mhc_gemm_sqrsum.py`): uses CUDA-core FP32 FMA for tall-skinny mHC mixer GEMMs + row sum-of-squares.
- **Native SwiGLU-OAI & TF32 Router / Narrow Projections**:
  - `minimax_m3` (`m31_dense_swiglu.py`, `native_swiglu.py`, `router_half_pin.py`), `kimi_k31/rubin_linear.py` (optional TF32 tensor cores for unquantized projections).
