<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention Preprocessing Fusion (QKNorm + RoPE + KV / Index-K Append)

## Introduction

Combines Q/K RMSNorm, NeoX or interleaved RoPE, SSMax scaling, and paged KV or sparse indexer-K cache writes (with optional FP8/NVFP4 quantization) before attention or indexer scoring.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 42/49 (85.7%)
- **Score**: 1.703
- **Adopted by**: all models except `beam` (`beam_neox_rope` handles RoPE only) and `inkling2`.

## Implementation Differences

- **Catalog shared fusions** (`deepseek_v3`, `gpt_oss`): `fused_qk_norm_rope` and `mla_rope_append_paged_kv_assign_q`.
- **Full-projection-to-cache fusions**: `minimax_m3` (`m31_qk_norm_rope_fp8`, `m31_qkv_insert`), `glm_moe_dsa/tp8` (`indexerLayerRopeKvAppend`, `ropeKvAppend`), `mistral_large4` (`ssmax_indexer_q_side_fused` and `cute_dsl_indexer_k_cache_update`), `qwen3_5` (`qkv_gemma_rmsnorm_rope_gate`), and `qwen4_exp` (`qwen4_exp_qk_norm_rope`, `qsa_prefill_compress`).
