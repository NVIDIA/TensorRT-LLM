<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Algorithm & Instruction Selection

- **PrimTS 2-CTA & Split-KV MLA Decode**:
  - `kimi_k31/sm_103__tep` (`mla_decode_2cta_kernel.py`): Blackwell 2-CTA (`cta_group::2`) CuTe DSL PrimTS decode with static tile scheduler (`mla_decode_2cta_scheduler.py`).
  - `minimax_m3` (`m3_fullctx_decode.py`, `ops/attention/fullctx.py`): PrimTS split-K dense decode attention on SM103/SM107.
  - `glm5_next/nvfp4_tp4` (`csrc/kernels/mla_ts.cu`, `fmla_union.cu`): C++ TS split-K and union FMHA kernels.
- **Multi-CTA Clustered Long-Context Sparse Decode**:
  - `minimax_m3` (`m3_attn_lc.py`, `m3_attn_lc8.py`, `sparseDecodeOwnT.cu`): 16-CTA cluster LC2 sparse decode over selected KV blocks; plus `triton_sparse_decode.py` & `_mq.py` (multi-query verify).
  - `kimi_k3_vl` (`k3_mla_attn_kernel.py`, `fp4_mla_mufu16.py`): 16-CTA cluster CTM MLA decode and packed FP4 decode on SM107.
- **Query-Group Union Sparse MLA (MTP/Verify)**:
  - `glm_moe_dsa/sm_103__tep4` (`self_attn_fmha_sparse_mla_union_*.py`) and `glm5_next/nvfp4_tp4` (`sparse_mla_fmla.cu`): score the union of Top-K selections across a request's verify rows in one pass.
- **Absorbed vs. Non-Absorbed Attention Split**:
  - `glm_moe_dsa/sm_103__tep4` (`self_attn_prefill_mha_varlen_h16_d256_bf16.py`) & `kimi_k3_vl/sm_107` (`k3_context_fmha.py`): run non-absorbed `d=256` BF16/FP8 MHA in context (avoiding `k_b`/`v_b` expansion overhead in decode) and absorbed MQA in decode.
- **Mixed FP32/BF16 Triangular Inversion & Segment-Parallel KDA**:
  - `kimi_k3_vl/kda/akk_inverse.py`: 64x64 lower-triangular inversion using mixed FP32/BF16 arithmetic.
  - `kimi_k31/sm_103__tep/kda_prefill_segments.py`: segment-parallel KDA prefill chain for single long sequences over few heads.
  - `qwen3_5/sm_120__tp1`: SM120 XQA decode (`csrc/xqaDecodeSm120.cu`) + FlashInfer chunked GDN.
- **Position-Free Indexer & SSMax**:
  - `kimi_k31` enforces `index_rope_dim=0` (`dsa_config`), skipping RoPE in the indexer path; `mistral_large4` uses `ssmax_scaling_fused_q.py` (scalable-softmax log-position scaling).
