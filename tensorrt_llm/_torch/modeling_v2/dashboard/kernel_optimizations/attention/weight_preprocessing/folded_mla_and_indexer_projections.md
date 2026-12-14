<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Folded MLA + Indexer Projection Weights

Concatenates separate checkpoint projection weights (`kv_a_proj_with_mqa + wk + weights_proj`, `q_b_proj + wq_b`, or KDA `[q|k|v|g]`) at load time into unified contiguous weight matrices.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Concatenates co-located attention/indexer/KDA weights (`kv_a + wk + wp`, `q_b + wq_b`, `[q,k,v,g]`) or folds `q_a` norm `gamma` into `q_b` once at load (`M`-invariant). (*Tracked dimensions*: `MLA / Indexer / KDA Packing` (`M`-invariant load-time transform))
- **Eligibility Condition**: Models combining MLA+Indexer or KDA packed input projections (`deepseek_v41`, `glm5_next`, `glm_moe_dsa`, `kimi_k31`, `kimi_k3_vl`, `mistral_large4`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**31/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**12/49** Targets) — **50.0%** of eligible models / **38.7%** of eligible targets

- **Stratified by Architecture**: `SM100`: **2/8** | `SM103`: **4/14** | `SM107`: **6/15** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate attention and indexer projection tensors (`deepseek_v41`, `glm5_next`, `mistral_large4`, `kimi_k31` Rubin, etc.) (**19**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Single GEMM Input Read Across Attention + Indexer + KDA**: Concatenating weights (`kv_a+wk+wp`, `q_b+wq_b`, `[q,k,v,g]`) reads `[M, H]` once and cuts launch count; folding `gamma` into `q_b` skips a norm multiply.
- **Limitations, Resource Costs & Prerequisites**:
  - **Coupled Quantization Scales & Reduced Flexibility**: Packed projections must share activation quantization format/scales and prevent running separate per-branch tactics.
- **Composable With**: `Packed QKV+Indexer Linear Projections`, `L2 Weight Prefetch`, `Fused KDA Recurrence`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `Multi-Stream QKV / Indexer Forks` (cannot run separate streams when `qkva + indexer` or `q_b + wq_b` weights are concatenated into one GEMM).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode (`M<=64`) & prefill (`M<=PREFILL_MAX_ROWS`) | `cute_dsl_qkva_ix_fold.py`, `cute_dsl_q_b_ix_wq_b.py`, `cute_dsl_indexer_pre_proj_split.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `glm_5_2_nvfp4__sm_107__low_latency` | Decode (`NATIVE_MAX_TOKENS=8` in `low_latency`) | `fused_kv_indexer_projection/`, `fused_a_gemm.py` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `tep` | All decode & prefill tokens (`2272+12288/tp x 7168`) | `dsa_packed_proj.py` + `low_m_plans.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__*`, `kimi_k3_nvfp4__sm_107__*` | KDA `M <= 128` / decode `T <= 8` (`[3208, 7168]`) | `k3_kda_attn_kernel.py` packed KDA `qkvg` weight |
