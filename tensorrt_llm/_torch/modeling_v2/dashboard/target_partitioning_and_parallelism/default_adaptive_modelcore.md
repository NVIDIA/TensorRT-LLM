<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `default` Adaptive ModelCore

## Introduction

Uses a single ModelCore implementation whose weight shapes, head slices, expert windows, and collective choices (TP all-reduce vs. attention-DP all-gather/reduce-scatter) are derived dynamically from `ModelConfig.mapping` at build time.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 8/49 (16.3%)
- **Score**: 0.548

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Adaptive DeepSeek-R1-0528 NVFP4 server supporting TP/TEP/DEP, one-model MTP-Eagle, and static/online EPLB | `sm_100`/`sm_103`, `shape=(61, 7168, 256, 1536)`, FP8 KV, `pp=cp=1`, and layout in `_DEFAULT_LAYOUTS` (2/4/8/16 ranks) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default` | General NVFP4 split-worker fallback server (supports DWDP, suffix-automaton/vanilla MTP, and guided decoding) | `sm_100`, NVFP4, `pp=cp=1`, when `tp4` and `default_mtp_fused` decline and `_split_refused` is clear |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused` | General NVFP4 server with in-forward Python MTP-Eagle verify+accept+draft loop | `sm_100`, NVFP4, `pp=cp=1`, when `tp4` declines, linear MTP-Eagle `spec_config` is set, and `_fused_refused` is clear (no guided decoding, DWDP, or split LM head) |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | Adaptive GPT-OSS-120B server (MXFP4 MoE, custom sink attention) | `sm_100`/`sm_103`, `shape=(36, 2880, 128)`, `spec=None`, full attn TP, no split LM head, measured TP/TEP/DEP layouts (2/4/8 ranks) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server (TP 1..32, ADP 2..32, Helix CP 2..32, BF16-latent `auto` KV, DFlash2) | `sm_103`/`sm_107` MXFP4 when SM103 `dep` / `tep` perf targets do not apply (or `bf16_latents` is used) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General ModelOpt-NVFP4 adaptive fallback (`CUTEDSL` MoE, DFlash2 `1..7`) | `sm_103`/`sm_107` NVFP4 when SM107 specialized targets decline and `_nvfp4_default_mismatch` passes |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 adaptive Qwen3.8-Flash-Next server (with `chunk_broker`, `SpecStepMetadataPrologue`, breakable prefill CG) | `sm_10x` in `archs.SERVED`, `FP8_BLOCK_SCALES`, single-node `_LAYOUTS` or multi-node `dep8`, MTP-Eagle or `None` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 adaptive Qwen3.8-Flash-Next server (with `chunk_broker`, `moe_fold` on TP1, breakable prefill CG) | `sm_10x` in `archs.SERVED`, NVFP4, single-node `_LAYOUTS` or multi-node `dep8`, MTP-Eagle or `None` |

## Implementation Differences

- **Pure catalog/op composition** (`deepseek_v3`, `gpt_oss`): wires TP, MNNVL TP, and ADP layouts cleanly at `__init__` via `catalog/` operators.
- **One-rank fast-path specialization inside `default`** (`qwen4_exp`): checks `mapping.world_size == 1` (`one_rank`) at construction to swap in TP1-only projections, `moe_fold`, and CuteDSL expert paths without duplicating the whole ModelCore.
- **Fallback behind specialized siblings** (`kimi_k31`, `glm5_next`): `routing.py` prioritizes tuned TP/DEP/Helix or fused-MTP ModelCores and routes general deployments to `default`.
