<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Standard & Reusable Ops

## Existing `catalog/` Standard Ops

| Op | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `bmm_out` | `catalog/gemm/bmm_out.py` | Batched matmul writing into caller-owned output (`trtllm::bmm_out`) | `deepseek_v3`, `deepseek_v41`, `glm_moe_dsa`, `kimi_k31` |
| `cublas_mm` | `catalog/gemm/cublas_mm.py` | General GEMM with optional fused bias (`trtllm::cublas_mm`) | `deepseek_v3`, `deepseek_v41`, `kimi_k31`, `mistral_large4`, `gpt_oss` |
| `nvfp4_gemm` | `catalog/gemm/nvfp4_gemm.py` | Block-scaled NVFP4 W4A4 GEMM (`trtllm::nvfp4_gemm`) | `deepseek_v3`, `glm_moe_dsa`, `qwen4_exp` |
| `flashinfer_silu_and_mul` | `catalog/activation/flashinfer_silu_and_mul.py` | Gated SiLU activation (`[gate\|up] -> out`) via FlashInfer | `deepseek_v3`, `kimi_k31`, `glm5_next`, `mistral_large4` |
| `fp4_quantize` | `catalog/quantization/fp4_quantize.py` | NVFP4 quantization (packed e2m1 + e4m3 per 16 elements) | `deepseek_v41`, `kimi_k31`, `minimax_m3`, `glm_moe_dsa` |
| `mxfp8_quantize` | `catalog/quantization/mxfp8_quantize.py` | MXFP8 quantization (e4m3 + UE8M0 per 32 elements) | `kimi_k31`, `deepseek_v41`, `minimax_m3` |

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **Low-M BF16 Split-K & FlashInfer TGV CuTe DSL GEMMs**: independently wrapped in `kimi_k31` (`low_m_gemm.py`, `chunked_tgv_gemm.py`, `tgv_gemm.py`), `minimax_m3` (`m3_lowm_splitk.py`, `m3_draft_lowm.py`), `glm5_next/fp8_tp4` (`low_m_bf16_gemm.py`), `glm_moe_dsa` (`tgv_gemm_dsl.py`, `splitk.py`, `low_m_gemm.py`), `kimi_k3_vl` (`low_m_bf16_splitk.py`), and `qwen4_exp` (`low_m_bf16_mm.py`).
- **SM10x/SM107 Block-Scaled (MXFP8 / FP8_BLOCK) Decode GEMVs & Pinned GEMMs**: `minimax_m3` (`m3_mx_gemv_kernel.py`, `m31_rubin_mxfp8.py`, `mxfp8_cute_pinned_tactics.py`), `kimi_k31` (`rubin_mxfp8_gemm.py`, `rubin_dense_blockscaled_gemm.py`), `mistral_large4` (`cute_dsl_fp8_block_scale_linear.py`, `fp8_prequantized_swap_ab_gemm.py`), `glm_moe_dsa` (`_projection_tcgen05_mxf8_template.py`), and `qwen4_exp` (`fp8_gemv.py`, `nvfp4_gemv.py`).
- **Dynamic 1x128 FP8 Quantization**: `glm5_next` (`fp8_quantize_1x128.py`), `qwen4_exp` (`fp8_quantize_1x128.py`), `mistral_large4` (`fp8_quantize_1x128_packed_ue8m0.py`).
- **L2 Weight Prefetch & uGPU Locality Helpers**: `kimi_k31/rubin_l2_prefetch.py`, `kimi_k3_vl/k3r_common/ull/prefetch.py`, `minimax_m3/ops/gemm/locality.py`.
