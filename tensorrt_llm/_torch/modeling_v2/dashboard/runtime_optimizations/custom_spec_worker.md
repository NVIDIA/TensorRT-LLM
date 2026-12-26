<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom `SpecWorker` / Worker-Side Draft Pipeline

## Introduction

Keeps the target `ModelCore.forward` separate from drafting while subclassing `SpecWorker` (or hooking custom draft-step glue around the worker) to optimize verification sampling, KV rewind, draft-loop capture, or vocab-parallel draft selection.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 33/49 (67.3%)
- **Score**: 1.058

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server (`GlmMtpWorker` one-model MTP-Eagle) | `sm_103`, `tep4`, FP8 KV, linear MTP-Eagle `1/3/5` or `None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`draftLiveRowHop`, `draftTail` custom MTP ops) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`glmMtpDraftSampleGlue`, `glmMtpHeadGather`) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP server (`glmDraftSampleGlue`, `glmVerifyHeadAccept`) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (DFlash2 worker + `UnifiedDraftCacheMixin`) | `sm_103`, MXFP4, `dep16`, FP8 KV, DFlash2 `<=7` or `None` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server (DFlash2 worker) | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 server (DFlash2 worker) | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`rubin_dflash2_worker`) | `sm_107`, NVFP4, `dep16`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server (`rubin_dflash2_worker` + Helix rejection) | `sm_107`, NVFP4, `helix8`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`rubin_dflash2_worker`) | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback (`rubin_dflash2_worker`) | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server (`spec_worker.py` DSpark) | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`dspark/worker.py` ctx-KV-only drafter) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`dspark/worker.py`) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`dspark/worker.py`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`dspark/worker.py`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (inline DSpark worker, `OverlapFixupFold`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`M3Eagle3Worker`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4`, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server (`M3Eagle3Worker`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=8`, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`M3Eagle3Worker`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2`, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server (`M3Eagle3Worker`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=4`, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server (`M3Eagle3Worker`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=8`, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`dspark.py` + `M3DSparkStepFold`) | `sm_107`, M3.1, `tp=2`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server (`dspark.py` + `M3DSparkStepFold`) | `sm_107`, M3.1, `tp=4`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server (`dspark.py` + `M3DSparkStepFold`) | `sm_107`, M3.1, `tp=8`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server (`dspark_prefill_store`) | `sm_107`, M3.1, `dep2ctx`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`dspark_glue` + `M3DSparkStepFold`) | `sm_107`, M3.1, `dep` (4/8/16), DSpark or `None` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server (`MistralLarge4DSparkWorker`) | `sm_103`, `world=4/8, tep`, embedded BF16 DSpark or `None` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 server (`MistralLarge4DSparkWorker`) | `sm_103`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server (`MistralLarge4DSparkWorker`) | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server (`MistralLarge4DSparkWorker`) | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 server (`MistralLarge4DSparkWorker`) | `sm_107`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server (`MistralLarge4DSparkWorker`) | `sm_107`, `world=4/8, tp` |

## Implementation Differences

- **DSpark / DFlash2 standalone drafter workers**: `kimi_k3_vl` (`dspark/worker.py`, `helix16` inline worker) implements vocab-parallel target/draft token selection and fused KV rewind; `kimi_k31` (`rubin_dflash2_worker.py`) adds `UnifiedDraftCacheMixin` and Helix rejection sampling; `mistral_large4` (`MistralLarge4DSparkWorker`) uses independently paged BF16 draft KV.
- **Eagle3 / MTP workers with tail folding**: `minimax_m3` (`M3Eagle3Worker`, `dspark.py`) pairs worker-side fused draft loops with `M3SpecStepFold`; `glm_moe_dsa` uses `GlmMtpWorker` (`sm_103__tep4`) and custom C++ draft kernels (`sm_107__low_latency`, `high_throughput`).
