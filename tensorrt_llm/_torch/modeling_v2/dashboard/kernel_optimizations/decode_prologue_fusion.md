<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decode Prologue Fusion

## Introduction

Merges step-input preparation, vocabulary/embedding gather, speculative head selection, or attention metadata setup into a single fused prologue kernel (`RuntimeHooks.decode_prologue` or dedicated decode prologue ops) at the start of decode steps.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 8/49 (16.3%)
- **Score**: 0.471

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`RuntimeHooks.decode_prologue = DecodePrologueHook`) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`dsa_fp8_decode_prologue`) | `sm_103`, MXFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server (`dsa_fp8_decode_prologue`) | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server (`dsa_fp8_decode_prologue`) | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback (`dsa_fp8_decode_prologue`) | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`RuntimeHooks.decode_prologue = spec_decode_head`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2, cuda_graph_config` set |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server (`RuntimeHooks.decode_prologue = SpecStepMetadataPrologue`) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server (`qwen4_exp_attn_decode_prologue`) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Hook-registered step prologue**: `glm_moe_dsa/tp8` fuses metadata scatter + embedding gather; `kimi_k3_vl/helix16` fuses the speculative step head via `RuntimeHooks.decode_prologue=spec_decode_head`; `qwen4_exp/fp8` registers `SpecStepMetadataPrologue` for single-launch verify step metadata setup.
- **Attention-level decode prologue**: `kimi_k31` (`dsa_fp8_decode_prologue`) and `qwen4_exp/nvfp4` (`qwen4_exp_attn_decode_prologue`) fuse MLA/QSA decode attention preprocessing directly inside the layer op.
