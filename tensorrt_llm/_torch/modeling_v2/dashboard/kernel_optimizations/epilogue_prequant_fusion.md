<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Epilogue Pre-Quantization Fusion

## Introduction

Emits FP8 or NVFP4 quantized activations (with swizzled block scale factors) directly from upstream norm, activation, GEMM, or KV-append kernels, eliminating standalone quantization kernel launches.

## Adoption Statistics

- **Models**: 9/13 (69.2%)
- **Targets**: 40/49 (81.6%)
- **Score**: 1.509
- **Adopted by**: `deepseek_v41` (3), `glm5_next` (1: `fp8_tp4`), `glm_moe_dsa` (3: `tep4`, `high_throughput`, `low_latency`), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (1: `nvfp4`).

## Implementation Differences

- **Global tensor-keyed slot hand-off** (`minimax_m3` `m3_prequant.SLOT`): upstream fused norms write both BF16 and MXFP8 and register the slot under the BF16 tensor; downstream `_linear` pops and consumes it transparently.
- **Explicit `(quant, scale)` return tuples** (`qwen4_exp` `hc_up_gate_mean_fp4`, `deepseek_v41` `csa2_rms_norm_mxfp8`, `qwen3_5` `gemma_add_rmsnorm_nvfp4` / `nvfp4GateUpSwigluSm120`): ops return quantized operands directly.
- **Configurable GEMM epilogue** (`kimi_k3_vl` `k3_latent_fp8_gemm` `EPI_NVFP4`, `mistral_large4/sm_107__tp` `cute_dsl_fused_fp8_block_scale_linear`): toggles BF16 vs. quantized output via epilogue arguments.
- **Inline cache quantization** (`mistral_large4` `cute_dsl_indexer_k_cache_update`, `qwen4_exp` `qsa_paged_kv_store_nvfp4`): quantizes during paged cache insertion.
