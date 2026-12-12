<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `RuntimeHooks` Step-Loop Adoption

## Introduction

Declares model-specific `RuntimeHooks` (`tensorrt_llm/_torch/pyexecutor/runtime_hooks.py`) to customize the shared `PyExecutor` step loop—covering `loop_on_execution_stream`, side-stream sampler D2H/timing, cross-rank tactic merging, ADP routing, and cache/memory overrides—without forking shared executor code.

## Adoption Statistics

- **Models**: 9/13 (69.2%)
- **Targets**: 37/49 (75.5%)
- **Score**: 1.447
- **Excluded**: `beam` (1), `deepseek_v3` (1), `glm5_next` (4), `glm_moe_dsa` (`tep4`, `high_throughput`, `low_latency` = 3), `gpt_oss` (1), `kimi_k3_vl/sm_100` (2).

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`loop_on_execution_stream`, `prompts_to_owners`, `prioritize_decode_graphs`, `skip_adp_count_gather`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server (`step_hooks.py`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 gen server (`step_hooks.py`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe=(4,2)` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`loop_on_execution_stream`, `decode_prologue`, `executor_events`) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `inkling2` | `inkling_2_small_nvfp4__sm_103__tep4` | Eager component ModelCore (`kv_cache_manager_cls=Inkling2KVCacheManager`) | Unrouted in `routing.py` (component-only family) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`K31PerfDSABackend`, `K31CountFirstAdmission`, `torch_mem_safety_margin`) | `sm_103`, MXFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server (`K31_RUNTIME_HOOKS`) | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server (`K31DSABackend`, `K31_RUNTIME_HOOKS`) | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`rubin_runtime_hooks`) | `sm_107`, NVFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server (`rubin_runtime_hooks`) | `sm_107`, NVFP4, `helix8`, disagg gen |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`rubin_runtime_hooks`) | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback (`K31DSABackend`, `K31_RUNTIME_HOOKS`) | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`torch_mem_safety_margin`, `exact_context_demotion`, `KimiK3Sm107Tp1CacheManager`) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`torch_mem_safety_margin`, `K3Dep16KvBalancedAdmission`, `KimiK3Sm107CacheManager`) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`torch_mem_safety_margin`, `KimiK3Sm107Helix8CacheManager`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`torch_mem_safety_margin`, `KimiK3Sm107Helix8CacheManager`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`InputCommitPack`, `OverlapFixupFold`, `StepShellEvents`, `decode_prologue`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`loop_on_execution_stream`, `pack_step_inputs`, `spec_step_fold`, `merge_tuned_tactics`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (+ `sampler_d2h_side_stream`, `pack_in_graph`, `first_content_emit_iters`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (+ `persist_flashinfer_mxfp8_tactics`, `disagg_draft_kv`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash TP2 context server (`late_compile_detect`, `msa`, `disagg_draft_kv`) | `sm_107`, M3.1, `tp2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server | `sm_107`, M3.1, `dep2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (+ `defer_gen_reuse_commit`) | `sm_107`, M3.1, `dep` (4/8/16) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server (`kv_cache_manager_cls=MistralLarge4CacheManager`) | `sm_103`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 server | `sm_103`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 server | `sm_107`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server | `sm_107`, `world=4/8, tp` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | SM120 single-GPU server (`kv_cache_manager_cls`) | `sm_120, world=1, spec=None` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server (`loop_on_execution_stream`, `SpecStepMetadataPrologue`) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server (`loop_on_execution_stream=True`) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Full zero-bubble step profile** (`minimax_m3`): sets `loop_on_execution_stream=True` (15/49 total across `deepseek_v41`, `glm_moe_dsa/tp8`, `minimax_m3`, `qwen4_exp`), `sampler_d2h_side_stream`, `iteration_timing_one_event`, `merge_tuned_tactics_across_ranks`, `late_compile_detect`, `skip_greedy_rng_upload`, `first_content_emit_iters`, and `runtime_hooks_compat.build(...)` for backward-compatible degradation.
- **ADP overhead reduction** (`deepseek_v41` `step_hooks.py`): enables `loop_on_execution_stream`, `prompts_to_owners`, `prioritize_decode_graphs`, `skip_adp_count_gather`, and `skip_verify_row_gather`.
- **Memory & admission profile** (`kimi_k31`, `kimi_k3_vl` SM107): focuses on `kv_cache_manager_cls`, `torch_mem_safety_margin`, `kv_balanced_admission_planner`, `dflash_policy`, and `exact_context_demotion`.
- **Minimal manager-only override** (`mistral_large4`, `inkling2`, `qwen3_5`): only sets `kv_cache_manager_cls`.
