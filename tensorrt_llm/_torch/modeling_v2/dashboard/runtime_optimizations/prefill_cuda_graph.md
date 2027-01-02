<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Breakable / Piecewise Prefill CUDA Graph

## Introduction

Captures prefill execution using either `BreakableCUDAGraph` (`eager_on_graph` splitting capturable regions around eager breaks) or `piecewise` (`torch.compile`) graphs, reducing CPU launch overhead during context processing.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 20/49 (40.8%)
- **Score**: 0.793

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server (dual-pass `PassGraphPool` `breakable` prefill CG, decode uncompiled) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`PrefillCudaGraph` all backends) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`breakable` prefill CG, decode uncompiled) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP server (`PrefillCudaGraph` all backends) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`breakable` prefill CG) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server (`breakable` prefill CG) | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`breakable` prefill CG) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`breakable` prefill CG) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`breakable` prefill CG) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`breakable` prefill CG) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`piecewise` only, `use_fx_for_pcg_fallback=False`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`breakable` with `fuse_qkv_index_projection`, or `piecewise`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server (`piecewise` only, `use_fx_for_pcg_fallback=False`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server (`piecewise` only, `use_fx_for_pcg_fallback=False`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`breakable` with `fuse_qkv_index_projection`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash TP2 context server (`breakable` & `piecewise`) | `sm_107`, M3.1, `tp2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server (`breakable` & `piecewise`) | `sm_107`, M3.1, `dep2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`breakable` & `piecewise`, `use_fx_for_pcg_fallback=False`) | `sm_107`, M3.1, `dep` (4/8/16) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server (`breakable` under attn TP, decode uncompiled) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server (`breakable` under attn TP, decode uncompiled) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Breakable (`eager_on_graph`) only**: `qwen4_exp` (4 break points + `begin_step` to lift host prep out of capture), `kimi_k3_vl` (6 targets), `glm_moe_dsa/ht`, and `minimax_m3_1/tp2`.
- **Dual-pass `PassGraphPool`**: `deepseek_v41/dep2` (`prefill_graphs.py`) captures encoder and decoder replay passes into one shared pool from largest bucket to smallest.
- **Piecewise (`torch.compile`) & hybrid**: `minimax_m3` (`sm103_tp4`, `sm107_tp4`/`tp8`) supports `piecewise` only with `use_fx_for_pcg_fallback=False` to keep decode uncompiled; `m3_1` (`tp2ctx`/`dep2ctx`/`dep`) and `m3_sm107_tp2` support both `breakable` and `piecewise`; `glm_5_2_sm103__tp8` and `sm_107__low_latency` accept all backends.
