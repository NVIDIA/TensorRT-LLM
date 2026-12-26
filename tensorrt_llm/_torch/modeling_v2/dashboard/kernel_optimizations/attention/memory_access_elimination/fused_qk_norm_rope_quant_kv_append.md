<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused QK-Norm + RoPE + Quant + Cache Append

Eliminates intermediate HBM reads/writes between QKV projection, per-head QK RMSNorm, RoPE, FP8/NVFP4 quantization, and paged KV/index-K cache writes.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Eliminates `[M, H, D]` intermediate HBM writes between QKV projection and attention by chaining QK-RMSNorm, RoPE, FP8/NVFP4 quantization, and paged KV store. (*Tracked dimensions*: `M`, `Attn Family`, `KV Cache Dtype`)
- **Eligibility Condition**: All attention targets.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **9/13** Models (**40/49** Targets) — **69.2%** of eligible models / **81.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 40 (9) | 40 (9) | 33 (8) | 33 (8) | 33 (8) |

- **Stratified by Architecture**: `SM100`: **8/12** | `SM103`: **15/22** | `SM107`: **26/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Target-custom MLA/CSA2 or `glm5_next` (`beam`, `inkling2`, `deepseek_v41`, `glm5_next`) (**9**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates `[M, H, D]` Pre-Attention HBM Traffic**: Chaining QK-Norm, RoPE, KV/Q quantization, and paged cache append avoids 2–3 full-sequence HBM writes/reads per layer.
- **Limitations, Resource Costs & Prerequisites**:
  - **Per-Head SMEM/Warp Coupling**: Mixing RoPE pair rotations (`2p, 2p+1`), per-head RMS reductions, and paged KV indirection raises kernel complexity and requires exact cache layout contracts.
- **Composable With**: `Compressed KV / SSM Pools`, `Precomputed RoPE Tables`, `PDL Early Trigger`, `Epilogue Pre-Quant`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: separate `catalog/attention/fused_qk_norm_rope` + `mla_rope_generation`; `Resource-Budget Contention`: `qkvFrontSm107` / `PR_ON` sandwich caps `M <= 8`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `tp2`, `tp4`, `tp8`, `dep`, `tp2ctx`, `dep2ctx` (M3 & M3.1) | Decode `M=1..8` (`tp8`/`qkv_front`), `1..32` (`GEMV_WIDE`), `1..48` (`PRODUCER`); Context `M > 1024` (`_CTX_QKV_FUSED_MIN_ROWS`) | `m31_qk_norm_rope_fp8.py`, `m31_qkv_insert.py`, `qkv_front.py`, `nvfp4QkvIndexerProducer.cu`, `qkvIndexerProducerRowsSm103.cu` |
| `glm_moe_dsa` | `sm_103__tep4`, `sm_103__tp8`, `sm_107__high_throughput`, `sm_107__low_latency` | Decode `M<=64` (`tep4`), `<=8`/`16` (`tp8`), all tokens within `2^31/(16*576)` (`mla_rope_append`) | `self_attn_indexer_q_side_k_cache_fused.py`, `cute_dsl_mla_rope_generation.py`, `mla_kv_half_append.py`, `shared_indexer_cute.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__*`, `kimi_k3_nvfp4__sm_107__*` | Decode `M <= 16` (`_Q_FUSED_MAX_TOKENS=16`) | `k3_mla_q_fused.py` / `_ull.py` (`q_a` norm + `q_b` + `W_UK` + RoPE + FP8/FP4), `k3_ctx_kv_kernel.py` |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_103`/`107` x `tp`/`tep`/`dep`) | All decode & prefill steps | `cute_dsl_indexer_k_cache_update.py`, `ssmax_indexer_q_side_fused.py`, `ds_mla_rope_append.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | All full-attention tokens | `qkv_gemma_rmsnorm_rope_gate.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Decode prologue `num_tokens <= _PROLOGUE_SCORE_ROWS` (`64`), prefill `qsa` compress | `qwen4_exp_attn_decode_prologue__decode.py`, `qsa_prefill_compress` |
| `deepseek_v3` / `gpt_oss` / `kimi_k31` | Standard MLA/GQA targets | All decode & prefill tokens | Catalog `fused_qk_norm_rope`, `mla_rope_append_paged_kv_assign_q`, `mla_rope_generation` |
