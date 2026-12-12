<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Non-Absorbed Context MHA vs. Absorbed Decode MQA

Executes context/prefill attention in non-absorbed multi-head form (`d=256` or expanded K/V) while keeping decode in absorbed latent MQA (`d=512+64`), avoiding unnecessary `k_b`/`v_b` expansion during generation.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Prefill / context chunks (`num_contexts > 0`, varlen causal `d=256`) | `self_attn_prefill_mha_varlen_h16_d256_bf16.py` + `self_attn_prefill_mha_kv_gather_mxf8.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | Context prefill chunks (`_PREFILL_CHUNK=64`, FP8 split-K context) | `k3_context_fmha.py` + `k3_context_fmha_op.py` + `mla_kv_fp8.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | Context chunks (`num_contexts > 0`) | `k3_context_fmha_op.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | Context chunks (`num_contexts > 0`) | `k3_context_fmha_op.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | Context chunks (`num_contexts > 0`) | `k3_context_fmha_op.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Context chunks (`num_contexts > 0`) | `k3_context_fmha_op.py` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | Context chunks (`num_contexts > 0`, BF16 latent workspace) | `flash_mla_sparse_prefill.py` vs. `flash_mla_sparse_decode.py` (`1 query row/seq`) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | Context chunks | `flash_mla_sparse_prefill.py` vs. `flash_mla_sparse_decode.py` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | Context chunks | `flash_mla_sparse_prefill.py` vs. `flash_mla_sparse_decode.py` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | Context chunks | `flash_mla_sparse_prefill.py` vs. `flash_mla_sparse_decode.py` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | Context chunks | `flash_mla_sparse_prefill.py` vs. `flash_mla_sparse_decode.py` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | Context chunks | `flash_mla_sparse_prefill.py` vs. `flash_mla_sparse_decode.py` |
