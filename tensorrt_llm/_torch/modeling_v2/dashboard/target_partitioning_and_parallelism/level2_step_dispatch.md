<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Level-2 Step Dispatch (`PrefillTarget` / `DecodeTarget`)

## Introduction

Separates per-step execution paths on the same loaded ModelCore weights: `PrefillTarget` runs context/mixed steps while `DecodeTarget` runs pure generation steps, keeping CUDA-graph capture paths free of context branching.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 36/49 (73.5%)
- **Score**: 1.581
- **Note**: 6 additional targets (`kimi_k3_vl` SM107 targets and `glm5_next/sm_100__default_mtp_fused`) dispatch inline via `attn_metadata.num_contexts == 0` without separate `PrefillTarget` / `DecodeTarget` classes.

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `beam` | `full_model_nvfp4__sm_103__tp4` | Eager-only NVFP4 TP4 52-layer causal LM | `sm_103`, `tp=moe_tp=4, moe_ep=1, adp=False`, BF16 KV, `spec=None`, `checkpoint_format='beam_nvfp4'` |
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Adaptive DeepSeek-R1-0528 NVFP4 server (TP/TEP/DEP, MTP-Eagle, EPLB) | `sm_100`/`sm_103`, FP8 KV, `pp=cp=1`, layout in `_DEFAULT_LAYOUTS` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 generation server (MegaMoE, DSpark, static EPLB, Engram) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server (dual-pass `PassGraphPool` prefill graphs) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 generation server (`moe_tp=4, moe_ep=2`, optional DSpark) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe_tp=4, moe_ep=2` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (SP prefill / TP decode) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4, `_fp8_refused` clear |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 C++ `StepProgram` server (0 or 3 MTP drafts) | `sm_100`/`sm_103`, NVFP4, TP4/TEP4, BF16 KV, `tokens_per_block=64`, `_tp4_refused` clear |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server (unquantized dense/shared MLPs, owning indexer) | `sm_103`, `tep4`, FP8 KV, linear MTP-Eagle `draft_len in (1,3,5)` or `None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`post_attention_hop`, `post_moe_hop`, `host_page_retention`) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, linear MTP-Eagle `draft_len=5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 MegaMoE server (NVFP4 KV) | `sm_107`, `adp=True, world=tp=moe_ep in (4, 16)`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP4/8/16 low-latency server (`glmMegakernel`) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, linear MTP-Eagle or `None` |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | Adaptive GPT-OSS-120B server (MXFP4 MoE, custom sink attention) | `sm_100`/`sm_103`, `shape=(36,2880,128)`, `spec=None`, measured TP/TEP/DEP layouts |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`w4a8_ep_moe_fused`) | `sm_103`, MXFP4, `(True, 16, 1, 16)`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server (TP/ADP/Helix/BF16-KV fallback) | `sm_103`/`sm_107`, MXFP4 when SM103 perf targets do not apply |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`MEGAMOE_CUTEDSL`, DFlash2 `3..7`) | `sm_107`, NVFP4, `(16, 16, 1, False, True, 1, 16)`, FP8 KV, `tokens_per_block=64` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 disagg gen server (`CUTEDSL_FC12`) | `sm_107`, NVFP4, `(8, 1, 8, True, False, 2, 4)`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`CUTEDSL_FC12` gen) | `sm_107`, NVFP4, `(8, 8, 1, False, False, 1, 8)`, FP8 KV, `tokens_per_block=64` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 adaptive fallback (`CUTEDSL` MoE) | `sm_103`/`sm_107`, NVFP4 when SM107 specialized targets do not apply |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 NVFP4 TP4 server (Eagle3 or `None`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4`, FP8/NVFP4 KV |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 NVFP4 TP8 two-tray server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8`, FP8/NVFP4 KV |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 NVFP4 TP2 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=2`, FP8/NVFP4 KV |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 NVFP4 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4`, FP8/NVFP4 KV |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 NVFP4 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8`, FP8/NVFP4 KV |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`Tp2ctxIpcWorkspace`, DSpark) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `tp=2`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8`, DSpark or `None` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 multimodal+text server | `sm_103`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=False` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 multimodal+text server | `sm_103`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=True` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 multimodal+text server | `sm_103`, `world_size in (4, 8)`, `tp=moe_tp=world_size, moe_ep=1, adp=False` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 multimodal+text server | `sm_107`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=False` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 multimodal+text server | `sm_107`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=True` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 multimodal+text server | `sm_107`, `world_size in (4, 8)`, `tp=moe_tp=world_size, moe_ep=1, adp=False` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Single-GPU SM120 Qwen3.8-27B text-only dense GDN+attn server | `compute_capability == (12, 0)`, `world_size=1`, `spec=None` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 adaptive Qwen3.8-Flash-Next server (TP/TEP/DEP, MTP-Eagle) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8`, MTP-Eagle or `None` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 adaptive Qwen3.8-Flash-Next server (`moe_fold` on TP1) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8`, MTP-Eagle or `None` |

## Implementation Differences

- **Feature-annotated `step_targets`**: families supporting `PrefillCudaGraph` / `MoeLoadBalancer` list `step_targets = (PrefillTarget, DecodeTarget)` on the outer causal LM class (`deepseek_v41`, `glm_moe_dsa`, `qwen4_exp`, `minimax_m3` SM107 TP2) so `_features.py` evaluates features per phase.
- **Parallelism shift per phase**: `glm5_next/glm_5_3_flash_fp8__sm_10x__tp4` runs **sequence parallelism** in `PrefillTarget` (splitting mHC and MLA rows across ranks) while `DecodeTarget` runs full-row TP with fused one-shot all-reduce.
- **Inline phase branching vs. single path**: `kimi_k3_vl` SM107 targets branch inside layers on `num_contexts == 0`, while context-only targets (`kimi_k3_vl/tp1`, `minimax_m3/tp2ctx`, `dep2ctx`) and `inkling2` use a single forward path.
