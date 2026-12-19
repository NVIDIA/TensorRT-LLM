<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 16-CTA Clustered Sparse / FP4 MLA Decode

Uses 16-CTA clusters (LC2 / CTM / packed FP4 CuTe DSL) to parallelize KV block reduction across SMs for long-context sparse decode and packed FP4 attention.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Binds a 16-CTA cluster across `kv_len` blocks with cluster DSMEM partial LSE merge so tiny `M` with `kv_heads=1` still saturates SMs. (*Tracked dimensions*: `M` (`<= 16..128`), `KV Heads`, `Cluster Split`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin sparse attention decode targets (`has_decode` & `(mla or sparse_idx)` & `!sm120`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**39/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**11/49** Targets) — **25.0%** of eligible models / **28.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (2) | 11 (2) | 6 (1) | 6 (1) | 0 |

- **Stratified by Architecture**: `SM100`: **2/11** | `SM103`: **0/16** | `SM107`: **9/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard TRTLLM-Gen / FlashMLA / PrimTS split-K decode (**28**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3`: `N1_MAX_ROWS=128`, `blocks <= 9216`; `kimi_k3_vl`: `_Q_FUSED_MAX_TOKENS=16`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Saturates SMs at `M <= 16..128` & `kv_heads = 1`**: Spreading selected KV pages across a 16-CTA cluster with DSMEM LSE reduction multiplies SM concurrency by 16× on tiny-batch MLA decode.
- **Limitations, Resource Costs & Prerequisites**:
  - **Cluster LSE Merge Overhead & Block Ceiling**: Cluster reduction adds DSMEM/sync latency as `M` grows (`N1_MAX_ROWS = 128`, `blocks <= 9216`, `_Q_FUSED_MAX_TOKENS = 16`) and requires `!sm120` cluster support.
- **Composable With**: `Compressed KV / NVFP4 Index-K`, `st.async` cluster LSE merge (`m3_attn_lc`, `k3_mla_attn`), `PDL Early Trigger`, `Absorbed MLA Repacking`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same sparse MLA decode call): `PrimTS Split-KV` (`m3_fullctx_decode`), `Query-Group Union Sparse MLA`, `TRTLLM-Gen` / `FlashMLA` decode. `Resource-Budget Contention`: 16-CTA cluster requires `!sm120` and caps `M <= 16..128`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | Sparse decode `M <= 128` (`N1_MAX_ROWS=128`), MQ verify `17..48`, `blocks <= 9216` | `m3_attn_lc.py` (16-CTA cluster LC2) + `triton_sparse_decode.py` / `_mq.py` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | Sparse decode `M <= 128` at `KV_heads=1`, `Q_heads=8` | `m3_attn_lc8.py` (16-CTA LC8) + `triton_sparse_decode.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | Sparse decode `M <= 128` (`N1_MAX_ROWS`), MQ verify `>= 17` (`<= 48`) | `m3_attn_lc.py` / `m3_sparse_decode_lc.py` + `triton_sparse_decode.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | Sparse decode `M <= 128` (`N1_MAX_ROWS`), MQ verify `>= 17` (`<= 32`), `kv_heads=1` | `m3_attn_lc8.py` / `m3_sparse_decode_lc8.py` + `triton_sparse_decode.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Generation decode `M <= 128` at attention-DP geometry | `csrc/sparseDecodeOwnT.cu` / `lc2_decode.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | Decode `M <= 16` (`q_fused` / CTM MLA) | `k3_mla_attn_kernel.py` (16-CTA CTM MLA decode) |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | Decode `M <= 16` | `k3_mla_attn_kernel.py` (16-CTA CTM MLA decode) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | Packed FP4 decode `M <= 16` (`_Q_FUSED_MAX_TOKENS=16`) | `fp4_mla_mufu16.py` + `fp4_mla_packed_reduce.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | Packed FP4 decode `M <= 16` | `fp4_mla_mufu16.py` + `fp4_mla_packed_reduce.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Packed FP4 decode `M <= 16` (`_Q_FUSED_MAX_TOKENS=16`) | `fp4_mla_mufu16.py` + `cute_dsl_mla.py` |
