<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Memory Access Elimination (Fusion & L2 Reuse)

## Fused Quantization, Activation & Communication Boundaries

- **Producer Epilogue Pre-Quantization (eliminates standalone quantize kernel + BF16 round-trip)**:
  - `minimax_m3` (`m3_prequant.SLOT` + `m31_mxfp8_gemm.py`, `norm_mxfp8.py`, `shared_mxfp8.py`, `merge_mxfp8.py`, `m3_shared_swiglu_mxfp8.py`, `swigluOaiMxfp8Sm103/Sm107.cu`): upstream norms, attention merges, and SwiGLU emit MXFP8 directly into `m3_prequant.SLOT`; downstream GEMMs consume it without re-quantizing.
  - `kimi_k31` (`rubin_situ_and_mul_mxfp8.py`, `rubin_mxfp8_epilogue.py`, `rubin_latent_fp8_gemm.py`), `kimi_k3_vl` (`k3_latent_fp8_gemm.py` `EPI_NVFP4`, `mxfp8_fp8_out_gemm.py`), `mistral_large4` (`cute_dsl_fused_fp8_block_scale_linear.py`, `_fused_fp8_quant_gemv.py`), `qwen4_exp` (`hc_up_gate_mean_fp4`), `qwen3_5` (`nvfp4_gate_up_swiglu_nvfp4.py`, `gemma_add_rmsnorm_nvfp4.py`): fuse activation/norm + quantization + GEMM epilogue.
  - `deepseek_v41` (`nvfp4_fp8_quantize.py`): produces both NVFP4 and MXFP8 quantized representations in a single read pass over BF16 inputs.
- **Dense / Shared Gate+Up + SwiGLU / SiTU Fusion**:
  - `kimi_k3_vl` (`ull/splitk_situ.py`, `ull/splitk_situ64.py`, `k3_ctm_gemv_swiglu.py`), `glm_moe_dsa` (`mlp_prefill_dense_up_swiglu_mxf8.py`, `mlp_shared_experts_gate_up_swiglu_mxf8.py`, `cute_dsl_shared_gate_up_swiglu.py`), `qwen3_5` (`nvfp4_gate_up_swiglu_nvfp4.py`), `minimax_m3` (`dspark_draft_mlp.py` 14-row fused gate_up + SwiGLU).
- **GEMM + Direct Collective Push (`AR_PUSH`) & Embedding + FirstNorm**:
  - `kimi_k31` (`bf16_ar_push_gemm.py`, `rubin_draft_gemm_push.py`, `oproj_allreduce_push.py`), `kimi_k3_vl` (`k3_fp8w_lowm_gemm.py` `ar_push`), `minimax_m3` (`lamport_push_gemm.py`, `arPrepushedSm107.cu`), `glm_moe_dsa` (`o_proj_publish.py`): write partial products straight into peer all-reduce/Lamport workspaces.
  - `minimax_m3` (`m3_embedding_firstnorm_kernel.py`) & `glm_moe_dsa/low_latency` (`glmFusedEmbeddingLookup`): fuse layer-0 embedding gather with first RMSNorm.
- **Multi-Output Projection Packing (`qkv_a + indexer`, `q_b + wq_b`)**:
  - `glm_moe_dsa` (`cute_dsl_qkva_ix_fold.py`, `cute_dsl_q_b_ix_wq_b.py`, `cute_dsl_indexer_pre_proj_split.py`): read input hidden state once for MLA and indexer projections.

## L2 Cache Hit-Rate Tricks

- **Explicit Weight-Byte L2 Prefetch**:
  - `kimi_k31` (`rubin_l2_prefetch.py`), `kimi_k3_vl` (`k3r_common/ull/prefetch.py` warp-table address/byte prefetcher, `k3_l2_prefetch.py`), `glm_moe_dsa` (`self_attn_kv_a_proj_with_mqa_m64_n2624_k6144_bf16_l2prefetch.py`, `attention_output_tail/prefetch.py`).
