<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Memory Access Pattern Optimization

- **Swizzled Block-Scale Layouts (`R128c4` UE8M0 & NVFP4 128x4)**:
  - `kimi_k31` (`rubin_mxfp8_epilogue.py`), `qwen3_5` (`_nvfp4_triton.py`, `_gemma_add_rmsnorm_nvfp4.py`), `minimax_m3` (`m3_mx_gemv_kernel.py`), `glm_moe_dsa` (`cute_dsl_projection_mxf8.py`), `mistral_large4` (`fp8_quantize_1x128_packed_ue8m0.py`, `cute_dsl_fp8_block_scale_linear.py` replicated K32 UE8M0 scales): emit scales directly in tensor-core MMA swizzled layout (`128x4` / `R128c4`) or transposed `1x128` FP32 scales (`qwen4_exp/fp8_quantize_1x128.py`).
- **Row-Strided & In-Place Output Formats**:
  - `minimax_m3/kernels/m3_draft_head_gemm.py`: writes FlashInfer CuTe DSL MXFP8 GEMM outputs directly to a row-strided slice without an extra copy.
- **Swapped-Operand & K-Block Layouts**:
  - `glm_moe_dsa` (`_swapped_dense_gemm_persistent.py`, `_swapped_tgv_gemm.py`) & `mistral_large4` (`fp8_prequantized_swap_ab_gemm.py`): orient activation/weight tiles to maximize tensor-core tile fill at low M.
- **Lossless 12-Bit LM Head Packing**:
  - `minimax_m3/ops/gemm/m3_target_head.py` & `ops/spec/draft_head_reference.py`: packs BF16 `lm_head` / draft-head weights into a lossless 12-bit encoding (`1.5 bytes/elem` vs `2 bytes/elem`) to cut weight bandwidth during `M<=8` verify GEMVs.
- **Host-Resident Large Embedding Tables**:
  - `qwen4_exp` (`chunk_broker.py`, `_host_resident_empty`): keeps massive lookup tables in pinned shared host memory (`memfd` + `SCM_RIGHTS`) for zero-copy reads.
