<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Embedding + First RMSNorm Fusion

## Introduction

Fuses layer-0 token embedding lookup with the first transformer block's RMSNorm (`embedding` + `norm`) to avoid materializing and re-reading an unnormalized `[tokens, hidden]` BF16 buffer.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 9/49 (18.4%)
- **Score**: 0.338

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP low-latency server (`glmFusedEmbeddingLookup`) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`m3_embedding_firstnorm_kernel`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server (`m3_embedding_firstnorm_kernel`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`m3_embedding_firstnorm_kernel`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server (`m3_embedding_firstnorm_kernel`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server (`m3_embedding_firstnorm_kernel`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`m3_embedding_firstnorm_kernel`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server (`m3_embedding_firstnorm_kernel`) | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server (`m3_embedding_firstnorm_kernel`) | `sm_107`, M3.1, `tp=8` |

## Implementation Differences

- **`minimax_m3` (`m3_embedding_firstnorm_kernel`)**: Triton kernel gated by `FAST_PATHS` row ranges, optionally writing quantized MXFP8 prequant slots alongside the normalized hidden states.
- **`glm_moe_dsa/low_latency` (`glmFusedEmbeddingLookup`)**: native CUDA kernel built in target `csrc/` (`glmFusedEmbeddingLookup.cu`) tailored to TP-sharded low-latency decode graphs.
