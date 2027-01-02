<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-Output Projection Packing & Weight-Byte L2 Prefetch

Reads input activations once for multiple projections (`qkva + wk + wp`, `q_b + wq_b`) and issues explicit L2 weight prefetches to raise cache hit rates on decode linear weights.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Amortizes `[M, K]` activation read across concatenated `N_packed` projections and streams weights into L2 (`N x K <= L2` footprint) ahead of low-`M` decode reads. (*Tracked dimensions*: `M`, `N` (`N_packed = sum N_i`), `K` (Weight Bytes in L2))
- **Eligibility Condition**: All models with dense decode weight projections / co-located attention+indexer linears.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**12/49** Targets) — **30.8%** of eligible models / **24.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (3) | 11 (4) | 4 (3) | 2 (1) | 0 |

**Observed Adoption by `K` (Weight Bytes in L2) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 3 (1) | 12 (4) | 9 (3) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 6 (2) | 12 (4) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **5/22** | `SM107`: **7/26** | `SM120`: **0/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate linear launches per projection or relying on `EVICT_FIRST`/PDL weight streaming inside GEMV (`minimax_m3` uses QKV+index packing in `m3_mx_gemv` as well) (**37**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm5_next/nvfp4_tp4` (`csrc/step.cpp`): KDA L2 prefetch enabled specifically inside `13 <= T <= 32` (`kL2pfKdaMinTokens=13..32`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Single `[M, K]` Activation Read & Higher Weight L2 Hit Rate**: Concatenating co-located projections (`qkva+wk+wp`, `q_b+wq_b`) reads `x` once and cuts launch count; explicit L2 prefetches warm decode weights ahead of MMA use.
- **Limitations, Resource Costs & Prerequisites**:
  - **Weight Layout Coupling & L2 Cache Eviction Risk**: Requires loading concatenated weights (limiting per-projection independent quantization/tactics); prefetching weights larger than L2 capacity or outside sweet-spot `M` (`13 <= T <= 32`) can thrash L2.
- **Composable With**: `BF16 Split-K/TGV`, `tcgen05 Decode GEMV`, `PDL Pre-Wait`, `Folded MLA+Indexer Weights`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: aggressive L2 weight prefetch competes with active KV/activation cache lines if weight bytes exceed L2 or `M > 32..64`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64`, large-decode `m64_n2624_k6144` L2 prefetch | `cute_dsl_qkva_ix_fold.py`, `cute_dsl_q_b_ix_wq_b.py`, `self_attn_kv_a_proj_with_mqa_*_l2prefetch.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `sm_107__low_latency` | Decode `NATIVE_MAX_TOKENS=8` (`low_latency`), `tp8` `M <= 16` | `fused_a_gemm.py`, `fused_kv_indexer_projection/`, `attention_output_tail/prefetch.py` |
| `kimi_k31` | `dep16`, `tep8`, `helix8`, `sm_103__dep`, `tep` | `M <= 32` (`low_m_plans`), `KDA` prefetch `<= _KDA_PREFETCH_ROWS` | `rubin_l2_prefetch.py`, `dsa_packed_proj.py` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16` | `M <= 16` (`_KDA_L2_PREFETCH_MAX_ROWS=16`) & persistent warp-table prefetcher | `k3_l2_prefetch.py`, `k3r_common/ull/prefetch.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | KDA L2 prefetch `13 <= T <= 32` (`kL2pfKdaMinTokens=13..32`) | `csrc/step.cpp` L2 prefetch schedule |
