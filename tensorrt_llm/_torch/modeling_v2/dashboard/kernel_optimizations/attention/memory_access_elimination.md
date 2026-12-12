<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Memory Access Elimination (Fusion & L2 Reuse)

## Kernel Fusion Eliminating Intermediate HBM Round-Trips

- **Fused QK-Norm + RoPE + Quant + Cache Append**:
  - `minimax_m3` (`m31_qk_norm_rope_fp8.py`, `m31_qkv_insert.py`, `nvfp4QkvIndexerProducer`): reads packed `[Q|K|V|idxQ|idxK]`, runs per-head Gemma RMSNorm + partial NeoX RoPE, quantizes to FP8/NVFP4, and writes paged caches in one launch.
  - `glm_moe_dsa` (`self_attn_indexer_q_side_k_cache_fused.py`, `mla_kv_half_append.py`, `q_b_fp8_rope.py`, `shared_indexer_cute.py`): fuses `q_b` / `wq_b` / `q_a` norm / `k_b` absorption / RoPE / FP8 cast / cache write.
  - `kimi_k3_vl` (`k3_mla_q_fused.py`, `k3_ctx_kv_kernel.py`, `k3_kda_attn_kernel.py`): single kernel for `q_a` norm + `q_b` + `W_UK` absorption + RoPE + FP8/FP4 output, and fused KDA decode projection + recurrence.
  - `mistral_large4` (`cute_dsl_indexer_k_cache_update.py`, `ssmax_indexer_q_side_fused.py`, `ssmax_scaling_fused_q.py`).
  - `qwen3_5` (`qkv_gemma_rmsnorm_rope_gate.py`, `gdn_decode_t1_gated_norm.py`, `nvfp4_w4a16_gemv_conv.py` fusing conv1d into GEMV epilogue) and `qwen4_exp` (`gdn_decode_gated_norm_pdl.py`, `gdn_prefill_conv_post.py`).
  - `kimi_k31` (`rubin_fused_prefill_conv.py`, `rubin_kda_mtp_decode_v2.py` fusing KDA verify + gated RMSNorm).
- **Fused Attention + `v_b` Projection / Metadata**:
  - `glm_moe_dsa/sm_107__low_latency` (`sparse_mla_flash_decode.py`): folds `v_b` BMM into sparse MLA decode.
  - `kimi_k31` (`fused_dsa_decode_metadata.py`, `rubin_fused_dsa_helix_decode_metadata.py`): computes request index, slot mapping, and schedule in one launch.
  - `deepseek_v41` (`csa2_compress_decode.py`, `csa2_store_rows.py`, `csa2_swa_slots.py`): fuses compressor state update + pair pooling + RMSNorm + index-K projection + row store.

## L2 Hit Rate & Cross-Step / Cross-Rank Reuse

- **Cross-rank / cross-draft indexer sharing**: `kimi_k31/dsa_prefill_share.py` shares long-prefix chunk indexer computation across attention-DP ranks; `glm_moe_dsa/sm_107__high_throughput` (`ops/attention/indexer.py`) and `qwen4_exp` (`qsa_mtp_reuse_topk.py`) / `glm_moe_dsa/sm_107__low_latency` (`_mtp_topk_stash.py`) reuse step-0 indexer intermediates across speculative draft steps.
- **L2 prefetch & shared schedule**: `minimax_m3_1/dep/idx_pdl.py` prefetches 6 index-K pages into L2 before PDL wait; `deepseek_v41/csa2_consumer_schedule.py` builds one DeepGEMM schedule shared by all consumer layers; `glm_moe_dsa/tp8` (`attention_output_tail/prefetch.py`) prefetches output-tail weights.
