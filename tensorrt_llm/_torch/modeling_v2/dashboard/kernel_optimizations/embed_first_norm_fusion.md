<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Embedding + First RMSNorm Fusion

## Introduction

Fuses layer-0 token embedding lookup with the first transformer block's RMSNorm (`embedding` + `norm`) to avoid materializing and re-reading an unnormalized `[tokens, hidden]` BF16 buffer.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 9/49 (18.4%)
- **Score**: 0.338
- **Adopted by**:
  - `minimax_m3` (8): `m3_1` `tp2`, `tp4`, `tp8`; `m3` `sm_103__tp4`/`tp8`, `sm_107__tp2`/`tp4`/`tp8` (`m3_embedding_firstnorm_kernel`)
  - `glm_moe_dsa` (1): `glm_5_2_nvfp4__sm_107__low_latency` (`glmFusedEmbeddingLookup`)

## Implementation Differences

- **`minimax_m3` (`m3_embedding_firstnorm_kernel`)**: Triton kernel gated by `FAST_PATHS` row ranges, optionally writing quantized MXFP8 prequant slots alongside the normalized hidden states.
- **`glm_moe_dsa/low_latency` (`glmFusedEmbeddingLookup`)**: native CUDA kernel built in target `csrc/` (`glmFusedEmbeddingLookup.cu`) tailored to TP-sharded low-latency decode graphs.
