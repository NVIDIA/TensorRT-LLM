<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Standard & Reusable Ops

## Existing `catalog/attention/` Standard Ops

| Op | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `fused_qk_norm_rope` | `catalog/attention/fused_qk_norm_rope.py` | Per-head QK RMSNorm + RoPE in place on packed QKV buffer | `gpt_oss`, `minimax_m3` (baseline dense/GQA layers) |
| `load_paged_kv_cache_for_mla` | `catalog/attention/load_paged_kv_cache_for_mla.py` | Gather context rows from paged MLA latent cache via `trtllm` op | `deepseek_v3` |
| `mla_rope_append_paged_kv_assign_q` | `catalog/attention/mla_rope_append_paged_kv_assign_q.py` | Context RoPE + append MLA latents into paged KV pool | `deepseek_v3`, `kimi_k31`, `glm_moe_dsa` |
| `mla_rope_generation` | `catalog/attention/mla_rope_generation.py` | Decode MLA RoPE + latent append + FMHA scheduler-buffer fill | `deepseek_v3`, `kimi_k31`, `glm_moe_dsa` |
| `thop_attention` | `catalog/attention/thop_attention.py` | Explicit-state paged KV append + masked FMHA (`trtllm::thop_attention`) | `deepseek_v3`, `gpt_oss`, `kimi_k31`, `glm_moe_dsa` |

## Reusable Shared Engine Attention Kernels (`_torch/`)

- **TRTLLM-Gen / FlashInfer MLA decode & prefill**: wrapped across `kimi_k31`, `kimi_k3_vl`, `glm5_next`, `glm_moe_dsa`, and `minimax_m3` (`m3_dense_decode` / `sparse_mla_decode`).
- **FlashMLA SM100f sparse decode/prefill (`flash_mla_sparse_decode`, `flash_mla_sparse_prefill`)**: reused directly by `mistral_large4` (`fp8_ds_mla`).
- **FLA KDA / GDN building blocks (`fla.ops.kda`, `trtllm::kda_decode`, `causal_conv1d_update`)**: reused by `glm5_next/sm_100`, `kimi_k3_vl/sm_100`, `kimi_k31` (prefill BT16 chunks), and `qwen3_5`.
- **Consolidation candidates currently duplicated in models**:
  - CuTe DSL `mla_rope_append_prefill` / `mla_rope_generation` (`glm_moe_dsa`, `kimi_k31`, `mistral_large4/ds_mla_rope_append`)
  - CuTe DSL `ds_mla_sparse_decode` / `sparse_mla` (`glm_moe_dsa`, `mistral_large4`)
  - KDA speculative verify + fused gated RMSNorm (`kimi_k31`, `kimi_k3_vl`, `glm5_next`)
