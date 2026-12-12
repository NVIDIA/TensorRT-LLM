<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Algorithm & Instruction Selection

- **DeepGEMM Megakernel mHC (`sm100_mega_mhc_impl`)**:
  - `deepseek_v41` (`hc_mega_boundary.py`): executes post-mapping, Sinkhorn iterations, pre-mapping collapse, and RMSNorm inside a single DeepGEMM mega-kernel (pre-compiled per K bucket via `prime()`).
- **CUDA-Core FP32 FMA Tall-Skinny Mixer + CuTe/CUDA Boundary**:
  - `glm5_next/fp8_tp4` (`mhc_gemm_sqrsum.py`, `mhc_big_fuse.py`, `mhcArBoundary.cu`): computes the 4-stream mixer product and row sum-of-squares on FP32 CUDA-core FMAs rather than tensor cores due to `[T, 4]`/small inner dims, then runs fused Sinkhorn + collapse + norm.
- **7-CTA Cluster Persistent AttnRes**:
  - `kimi_k3_vl/helix16` (`k3r_attn_res/ull/kernel.py`): uses 7-CTA clusters per token (1024 hidden columns per CTA) so AttnRes scales cleanly across cluster memory.
  - `kimi_k31` (`rubin_attn_res_persistent_x.py`) & `kimi_k3_vl` (`k3AttnResPersistent.cu`): persistent grid AttnRes with fused epilogues.
- **Single-CTA-Per-Row Gemma Add+RMSNorm**:
  - `qwen3_5/sm_120__tp1` (`_gemma_add_rmsnorm_1row.py`): adapts FlashInfer CuTe DSL Gemma add+RMSNorm to one-row-per-CTA geometry for SM120 decode shapes.
