<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Compressed KV, Index-K, SSM Pools & Cold-Page Shards

Repacks KV, index-K, or recurrent state pools into low-bitwidth or cross-layer shared layouts (`NVFP4`, `Q8KV4`, `fp8_ds_mla`, `CSA2`, `int8` SSM, cold-page shards) to cut HBM footprint and bandwidth.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Stores KV/Index-K/GDN states in FP4, `Q8KV4`, or `int16`-in-`int8` pools and shards cold pages across TP ranks, slashing attention HBM read bandwidth by 2x–4x across all `M` and `SeqLen`. (*Tracked dimensions*: `SeqLen`, `KV Dtype (FP4/Q8KV4/NoPE)`, `Cache Bandwidth`)
- **Eligibility Condition**: All model targets maintaining paged KV caches or recurrent SSM/GDN state pools.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**25/49** Targets) — **46.2%** of eligible models / **51.0%** of eligible targets

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **9/22** | `SM107`: **15/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard FP8/BF16 KV & SSM pools (`beam`, `deepseek_v3`, `glm5_next`, `glm_moe_dsa`, `gpt_oss`, `inkling2`, `qwen4_exp`, etc.) (**24**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `deepseek_v41`: `_WINDOW_ROWS = 128`, `_PAGED_MAX_ROWS = 4096`; `mistral_large4`: NoPE layers `>= 35`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **2×–4× KV/State HBM Bandwidth Reduction**: Compressing KV/Index-K/GDN pools (`NVFP4`, `Q8KV4`, `int16`-in-`int8`) directly accelerates bandwidth-bound decode and raises max batch/context capacity; cold-page sharding balances TP reads.
- **Limitations, Resource Costs & Prerequisites**:
  - **Dequantization ALU Overhead & Quantization Accuracy**: Unpacking 4-bit/8-bit KV cache in-kernel adds bit/scale ops and requires careful per-head/block calibration to protect long-context accuracy.
- **Composable With**: `16-CTA Sparse Decode`, `PrimTS Split-KV`, `Fused QK-Norm+RoPE+Quant+Append`, `NVFP4 Index-K`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same KV cache format): standard `BF16` / `FP8` paged KV pool.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` targets | All layers & sequence lengths when `indexer_kv_dtype="nvfp4"`, `MSA_V1` decode (`Q8KV4` opt-in) | `msa/kernels/nvfp4_index_k.py` + `msa_v1_decode.py` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16_moetp16ep1` | All context & decode tokens (`fp4` MLA KV pool) | `_fp4_mla_cache_update.py` + `_k3_fp4_mla_v_repack.py` (repacked V for decode) |
| `deepseek_v41` | All 3 `deepseek_v41` targets (`dep`, `dep2`, `tep8`) | All context (`_WINDOW_ROWS=128`) & decode (`_PAGED_MAX_ROWS=4096`) steps | `csa2_pack_rows.py` + `csa2_compress.py` (ratio-2 FP4 compressed rows + FP8 SWA + FP8 index) |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_103`/`107` x `tp`/`tep`/`dep`) | All tokens across NoPE layers `>= 35` | `MistralLarge4CacheManager` 656B `fp8_ds_mla` + cross-layer pointer sharing |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | All GDN sequences (`M >= 1`) | `_gdn_state_q8.py` (`int16` codes + `fp32` scales inside `int8` pool) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | Cold KV pages across replicated attention-TP ranks | `shard_cold_page_codec.py` + `match_page_ids.py` + `page_checksums.py` |
