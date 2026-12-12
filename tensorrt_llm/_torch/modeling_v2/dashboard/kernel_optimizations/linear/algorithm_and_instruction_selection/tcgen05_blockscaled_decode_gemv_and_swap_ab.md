<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `tcgen05` Block-Scaled Decode GEMVs & Swapped-AB GEMMs

Executes low-M MXFP8/FP8/NVFP4 linear projections on Blackwell `tcgen05` UMMA tensor cores, using swapped A/B tiles when `M` is smaller than the native MMA M-tile.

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
