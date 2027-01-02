<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Standard Ops & Consolidation Candidates

Uses the [Linear Dashboard](README.md) (`Adopted / Eligible` and `(M, K, N)` matrices) to separate `linear/` optimizations into:
1. Existing `catalog/` standard ops;
2. High-ROI **Standalone `OpWrapper`** candidates to promote into `catalog/`;
3. Model-specific / fusion-coupled paths kept outside `catalog/` (leaving device-side fusion boundaries to model/Agent design).

## 1. Existing `catalog/` Standard Ops

| Op | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `bmm_out` | `catalog/gemm/bmm_out.py` | Batched matmul writing into caller-owned output (`trtllm::bmm_out`) | `deepseek_v3`, `deepseek_v41`, `glm_moe_dsa`, `kimi_k31` |
| `cublas_mm` | `catalog/gemm/cublas_mm.py` | General GEMM with optional fused bias (`trtllm::cublas_mm`) | `deepseek_v3`, `deepseek_v41`, `kimi_k31`, `mistral_large4`, `gpt_oss` |
| `nvfp4_gemm` | `catalog/gemm/nvfp4_gemm.py` | Block-scaled NVFP4 W4A4 GEMM (`trtllm::nvfp4_gemm`) | `deepseek_v3`, `glm_moe_dsa`, `qwen4_exp` |
| `flashinfer_silu_and_mul` | `catalog/activation/flashinfer_silu_and_mul.py` | Gated SiLU activation (`[gate\|up] -> out`) via FlashInfer | `deepseek_v3`, `kimi_k31`, `glm5_next`, `mistral_large4` |
| `fp4_quantize` | `catalog/quantization/fp4_quantize.py` | NVFP4 quantization (packed e2m1 + e4m3 per 16 elements) | `deepseek_v41`, `kimi_k31`, `minimax_m3`, `glm_moe_dsa`, `beam`, `qwen4_exp` |
| `mxfp8_quantize` | `catalog/quantization/mxfp8_quantize.py` | MXFP8 quantization (e4m3 + UE8M0 per 32 elements) | `kimi_k31`, `kimi_k3_vl`, `gpt_oss`, `inkling2` |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

Standard tensor-to-tensor operations currently duplicated across `>= 3` model families and covering `(M, K, N)` / precision gaps in `catalog/`:

| Proposed `catalog/` Op | Target Spectrum (`M, K, N`, Precision) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/gemm/low_m_bf16_gemm` | `M = 1..64` BF16; `Narrow/Std-N`, `Mid/Long-K` (cluster Split-K + TGV 2-CTA pair-teardown) | **22/48** Targets (**6** Models) | `kimi_k31` (`low_m_gemm`, `tgv_gemm`, `chunked_tgv_gemm`), `glm5_next` (`low_m_bf16_gemm`), `minimax_m3` (`m3_lowm_splitk`), `glm_moe_dsa` (`tgv_gemm_dsl`, `splitk`), `kimi_k3_vl` (`low_m_bf16_splitk`), `qwen4_exp` (`low_m_bf16_mm`) |
| `catalog/gemm/mxfp8_decode_gemv` | `M <= 48` MXFP8 `tcgen05` Weight-as-A GEMV (`split`, `ring`, `nacc`, `a_tmem`, `st_async`, `use_pdl`) | **25/46** Targets (**6** Models) | `minimax_m3` (`m3_mx_gemv_kernel`, `mxfp8_core`), `kimi_k31` (`rubin_mxfp8_gemm`), `kimi_k3_vl` (`_mxfp8_gemm`, `k3_fp8w_lowm_gemm`), `glm_moe_dsa` (`_projection_tcgen05_mxf8_template`) |
| `catalog/gemm/mxfp8_swap_ab_gemm` | `M = 1..512+` MXFP8 (`B @ A^T` orientation for cold-L2 decode & `Narrow/Std/Wide-N`) | **33/48** Targets (**6** Models) | `deepseek_v41` (`csa2_mxfp8_linear` `cutedsl_swap_ab`), `kimi_k31` (`rubin_dense_blockscaled_gemm`), `kimi_k3_vl` (`_mxfp8_gemm`), `glm_moe_dsa` (`_swapped_dense_gemm_persistent`), `minimax_m3` (`mxfp8_cute_pinned_tactics`, `gemm_provider`) |
| `catalog/quantization/fp8_quantize_1x128` | Dynamic `1x128` Block-FP8 quantization (`FP32` transposed scale or packed `UE8M0` scale) | Fills `1x128` gap beside `1x16` & `1x32` | `glm5_next` (`fp8_quantize_1x128`), `qwen4_exp` (`fp8_quantize_1x128`), `mistral_large4`, `deepseek_v41`, `kimi_k3_vl` (`fp8_quantize_1x128_packed_ue8m0`) |
| `catalog/quantization/silu_and_mul_fp8_quantize_1x128` | Fused `silu_and_mul + 1x128` packed `UE8M0` FP8 quantization (`torch.ops.trtllm`) | Already compiled in engine (2 families) | `deepseek_v41` (3), `mistral_large4` (6) |
| `catalog/activation/gelu_and_mul` | `flashinfer_gelu_tanh_and_mul` & `moe_gelu` (`torch.ops.trtllm`) | Complements `flashinfer_silu_and_mul` | `mistral_large4` (6), `qwen4_exp` (2) |
| `catalog/gemm/mxfp8_gemm` & `cublas_scaled_mm` | `mxfp8_mxfp8_gemm_autotuned`, `flashinfer_mm_mxfp8`, `cublas_scaled_mm` | Already compiled in engine (4 families) | `deepseek_v41`, `kimi_k31`, `minimax_m3`, `qwen3_5` |
| `catalog/gemm/fp8_blockwise_gemm` | `1x128` Block-FP8 GEMM & `fp8_swap_ab_gemm` across `M = 1..>512` | Shared by all Block-FP8 models | `mistral_large4` (`fp8_prequantized_swap_ab_gemm`, `cute_dsl_fp8_block_scale_linear`), `glm5_next` (`fp8_blockwise_gemm`), `kimi_k3_vl` (`sm107_linear`), `deepseek_v41` (`shared_expert_fp8`), `qwen4_exp` (`fp8_gemv`, `mid_rows_mm`) |
| `catalog/gemm/w4a16_gemv_and_marlin` | `M = 1..64` W4A16/W8A16 weight-streaming GEMV + Marlin (skips activation quantization) | **10/38** Targets (**3** Models) | `qwen3_5` (`nvfp4_w4a16_gemv`, `marlin_nvfp4_w4a16`, `_small_n_gemv`), `qwen4_exp` (`nvfp4_gemv`, `fp8_gemv`), `kimi_k3_vl` (`k3_head_gemv_kernel`) |
| `catalog/gemm/dense_persistent_gemm` | Mid/Large-`M` & `Wide-N >= 12288` Persistent CuTe DSL & deterministic pinned `cublaslt_mm` | Complements `cublas_mm` at high `M` / `Wide-N` | `glm_moe_dsa` (`dense_gemm_persistent`, `dense_blockscaled_gemm_persistent`), `deepseek_v41` (`_dense`), `minimax_m3` (`m31_mxfp8_cublaslt`, `m31_agg_prefill_cublaslt`) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

Tracked in the dashboard for cross-model visibility, while leaving epilogue/fusion design decisions to each model/Agent:

- **Prologue/Epilogue & Cross-Op Fusions**: `Epilogue Pre-Quant` (`SLOT` / Norm+Quant), `AR_PUSH` GEMM epilogue, `gate|up + SwiGLU/SiTU`, `split_acc` (3/13), `qkvFrontSm107` / `k3_sandwich` (11–19/44), `o_proj` router co-scheduling (`TP4WC_HOIST_ROWS=8`).
- **Checkpoint / Hardware-Specific Formats**: `m31_mxfp8_recover` (6/49), `lossless_12bit_lm_head` (6/44), `ugpu_die_locality` (4/26, SM107 dual-100-SM domains), `host_resident_fd_shared_tables` (5/47, Engram/PLE host-memory `memfd` sharing).
