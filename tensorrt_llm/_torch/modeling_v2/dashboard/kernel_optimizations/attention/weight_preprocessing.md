<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Weight & Table Preprocessing

- **Absorbed MLA `k_b` / `v_b` & `k_b^T` Layout Pre-Transformation**:
  - Performed at `load_weights` / `post_load_weights` across `deepseek_v3`, `deepseek_v41`, `glm_moe_dsa`, `glm5_next`, `kimi_k31`, `kimi_k3_vl`, and `mistral_large4` (reshaping/transposing `kv_b_proj` into per-head `k_b` / `v_b` tensors in the exact stride order expected by absorbed MQA / BMM kernels).
- **Load-Time Indexer Projection Folding & Scale Pre-Alignment**:
  - `glm_moe_dsa` (`self_attn_kv_a_proj_ix_fold_bf16.py`, `fused_kv_indexer_projection/`, `self_attn_q_b_ix_wq_b_bf16.py`): concatenates/packs `kv_a_proj_with_mqa` weights with indexer `wk`/`weights_proj` weights, and `q_b_proj` with `wq_b` weights at load time so decode executes both in a single GEMM.
  - `kimi_k31/ops/attention/dsa_packed_proj.py`: packs attention projections into contiguous weight slices for low-M GEMMs.
- **Precomputed RoPE / SSM / Quantization Tables**:
  - `kimi_k3_vl` (`k3_draft_rope.py`): precomputes FP32 `cos`/`sin` RoPE tables for drafter kernels.
  - `qwen3_5` (`_nvfp4_recipes.py`, `_gdn_state_q8.py`): prepares mixed-precision weight recipes and scale tensors at load time.
  - `minimax_m3` (`m31_switches.py` / `weights.py` / `m3_producer.py`): pre-packs constant weight/scale layouts (`indexer` and `QKV` head slices) for the fused horizontal producer.
