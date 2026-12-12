<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Memory Access Elimination (Fusion & L2 Reuse)

- **Lagged Cross-Sublayer Boundary Fusion (`Post-Map + Sinkhorn + Pre-Map + RMSNorm`)**:
  - `deepseek_v41` (`hc_mega_boundary.py`, `hc_boundary.py`, `hc_allreduce_post_collapse_norm.py`) and `glm5_next` (`mhc_fused_hc.py`, `mhc_big_fuse.py`, `mhc_ar_boundary.py`): lag the post-mapping of sublayer *i-1* into the pre-mapping of sublayer *i*, eliminating multiple full `[tokens, 4, hidden]` HBM passes per layer.
  - `qwen4_exp` (`hcAllreduceInjectNorm.cu`, `hc_up_gate_mean_fp4__moe.py`): merges TP all-reduce, hyper-connection injection, grouped norm, and FP4 quantization.
- **AttnRes + Residual + AllReduce + Epilogue Fusion**:
  - `kimi_k31` (`rubin_attn_res_lamport_add_rmsnorm.py`, `rubin_attn_res_moe_add_rmsnorm.py`, `oproj_push_attn_res_add_rmsnorm.py`, `rubin_attn_res_add_rmsnorm_persistent_x.py`): combines softmax attention-residual selection over historical snapshots with MNNVL all-reduce / deferred MoE sum + RMSNorm + optional MXFP8 quantization.
  - `kimi_k3_vl` (`mnnvlAllreduceAttnRes.cu`, `k3_attn_res.py`).
- **Residual Add + RMSNorm + Quantization Fusion**:
  - `minimax_m3` (`spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu`), `qwen3_5` (`gemma_add_rmsnorm_nvfp4.py`), `glm_moe_dsa/low_latency` (`pre_moe_fp4_linear.py`): produce both normalized BF16 and quantized MXFP8/NVFP4 in one pass.
- **Token-Major Gated RMSNorm eliminating Transpose**:
  - `kimi_k31` (`rms_norm_gated_token_major.py`), `glm5_next/fp8_tp4` (`rms_norm_gated_token_major.py`), `qwen3_5`/`qwen4_exp` (`gdn_decode_*_gated_norm`): consume `[tokens, heads, N]` directly without transposing head/token axes.
