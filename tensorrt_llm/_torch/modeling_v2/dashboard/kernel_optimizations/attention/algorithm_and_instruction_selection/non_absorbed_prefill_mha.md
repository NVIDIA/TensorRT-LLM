<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Non-Absorbed Context MHA vs. Absorbed Decode MQA

Executes context/prefill attention in non-absorbed multi-head form (`d=256` or expanded K/V) while keeping decode in absorbed latent MQA (`d=512+64`), avoiding unnecessary `k_b`/`v_b` expansion during generation.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Projects full `[k_nope; k_rope]` / `[v]` during compute-bound context prefill (`d=128/256` Tensor Core MHA) while staying weight-absorbed in memory-bound decode. (*Tracked dimensions*: `M` (`Prefill > 512`), `MLA Attention`, `Heads/Rank`)
- **Eligibility Condition**: MLA model targets with context prefill (`mla`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**32/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**12/49** Targets) — **42.9%** of eligible models / **37.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 0 | 0 | 0 | 12 (3) | 12 (3) |

- **Stratified by Architecture**: `SM100`: **0/9** | `SM103`: **4/15** | `SM107`: **8/15** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Engine TRTLLM-Gen / FlashInfer / FlashMLA context MHA backends (`deepseek_v3`, `deepseek_v41`, `glm5_next`, `kimi_k31`, etc.) (**20**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Tensor Core Efficiency on Compute-Bound Prefill**: Expanding `k_nope` + `v` into standard MHA (`d=128/256`) leverages dense Tensor Core GEMM/FMHA throughput when `M` is large, instead of repeating absorbed MQA projections.
- **Limitations, Resource Costs & Prerequisites**:
  - **Extra KV Workspace Allocation**: Materializing uncompressed `[M, H, d]` keys/values inflates intermediate HBM workspace in context chunks (unviable for decode where memory bandwidth dominates).
- **Composable With**: `Fused QK-Norm + RoPE + KV Append`, `Head-Major Cast & Head Padding`, `Bank-Free SMEM Staging`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same attention call): `Absorbed MQA Decode` (`M <= 64`, weight-absorbed `k_b`/`v_b`).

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
