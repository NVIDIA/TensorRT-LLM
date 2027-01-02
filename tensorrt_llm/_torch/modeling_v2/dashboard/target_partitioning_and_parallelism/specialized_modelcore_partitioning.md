<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Specialized ModelCore Partitioning

## Introduction

Splits a model family in `routing.py` into dedicated ModelCore directories per GPU architecture, parallel layout (TP, TEP, DEP, Helix), quantization format, and disaggregated serving role (`context`, `low_latency`, `high_throughput`), keeping weights, buffers, and kernels tailored to each deployment.

## Adoption Statistics

- **Models**: 10/13 (76.9%)
- **Targets**: 41/49 (83.7%)
- **Score**: 1.606

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `beam` | `full_model_nvfp4__sm_103__tp4` | Eager-only NVFP4 52-layer TP4 causal LM using `BeamNvfp4CheckpointLoader` | `sm_103`, `world_size=tp=moe_tp=4`, `moe_ep=1`, `adp=False`, NVFP4, BF16 KV, `spec=None`, `checkpoint_format='beam_nvfp4'` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 generation server with MegaMoE, DSpark, static EPLB, and `EngramAdpExchange` | `sm_103`, NVFP4 experts, `fp8` KV, `csa2`, `adp=True`, `world_size=tp=moe_ep in (8, 32)`, `moe_tp=1`, `dep_refused` clear |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Disaggregated DEP2 context server with dual-pass `PassGraphPool` prefill graphs | `sm_103`, NVFP4 experts, `fp8` KV, `csa2`, `adp=True`, `world_size=tp=moe_ep=2`, `moe_tp=1`, `dep2_refused` clear |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 generation server (`moe_tp=4, moe_ep=2`) with optional DSpark | `sm_103`, NVFP4 experts, `fp8` KV, `csa2`, `world_size=tp=8`, `adp=False`, `moe_tp=4, moe_ep=2`, `tep8_refused` clear |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (SP in prefill, TP + fused Lamport AR/mHC in decode) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4, `_fp8_refused` clear |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 server executing full layer loop + 3-draft MTP in C++ `StepProgram` | `sm_100`/`sm_103`, NVFP4, `world_size=tp=4`, `adp=False`, BF16 latent KV, `tokens_per_block=64`, `spec=None` or linear 3-draft MTP-Eagle (`_tp4_refused` clear) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server with owning indexer schedule and unquantized dense/shared MLPs | `sm_103`, `tep4` (`world_size=tp=moe_ep=4, moe_tp=1, adp=False`), `fp8` KV, linear MTP-Eagle (`draft_len in (1,3,5)`) or `spec=None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`post_attention_hop`, `post_moe_hop`, `host_page_retention`) | `sm_103`, `tp8` (`world_size=tp=moe_tp=8, moe_ep=1, adp=False`), `_TP8_PATTERN`, BF16 MTP layer, `fp8` KV, linear MTP-Eagle `draft_len=5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 throughput server (`MEGAMOE_CUTEDSL` + NVFP4 KV) | `sm_107`, `adp=True`, `world_size=tp=moe_ep in (4, 16)`, `moe_tp=1`, `nvfp4` KV, `moe_backend='MEGAMOE_CUTEDSL'`, no EPLB |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 latency-tuned pure-TP server (`glmMegakernel` + C++ decode/draft kernels) | `sm_107`, `pure_tp` (`world_size=tp=moe_tp in (4, 8, 16)`, `moe_ep=1, adp=False`), `fp8` KV, linear MTP-Eagle or `spec=None` |
| `inkling2` | `inkling_2_small_nvfp4__sm_103__tep4` | Eager component ModelCore (48 layers, TP4 + MoE EP4, short-conv KV) | Unrouted in `routing.py` (component-only family) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`w4a8_ep_moe_fused`, `K31PerfDSABackend`) | `sm_103`, MXFP4, `adp=True, tp=16, moe_tp=1, moe_ep=16`, FP8 KV, `_dep_perf_mismatch` clear |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `adp=False`, layout in `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`MEGAMOE_CUTEDSL` gen, `K31CountFirstAdmission`) | `sm_107`, ModelOpt NVFP4, `(16, 16, 1, False, True, 1, 16)`, `tokens_per_block=64`, FP8 KV, DFlash2 `draft_len in 3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 disaggregated generation server (`CUTEDSL_FC12`) | `sm_107`, ModelOpt NVFP4, `(8, 1, 8, True, False, 2, 4)`, disagg gen (`cache_transceiver_config`), block reuse off, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`CUTEDSL_FC12` gen, `CUTEDSL` ctx) | `sm_107`, ModelOpt NVFP4, `(8, 8, 1, False, False, 1, 8)`, `tokens_per_block=64`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 text-only MXFP4 TP16 MoE TP16 server (`spec=None`) | `sm_100`, `W4A16_MXFP4`, `world=tp=16`, `moe=(16, 1)`, `adp=False`, `spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 text-only MXFP4 TP16 MoE TP4xEP4 server (optional DSpark) | `sm_100`, `W4A16_MXFP4`, `world=tp=16`, `moe=(4, 4)`, `adp=False` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 1-GPU DWDP context server (midchunk KDA snapshots, no CUDA graphs) | `sm_107`, `world=1, cp=1, moe=(1, 1)`, `moe_backend='CUTEDSL'`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 generation server (`MEGAMOE_CUTEDSL`, `K3Dep16KvBalancedAdmission`) | `sm_107`, `adp=True, world=tp=16, cp=1, moe=(1, 16)`, `moe_backend='MEGAMOE_CUTEDSL'` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 MoE EP8 generation server (`CUTEDSL_FC12`) | `sm_107`, `helix, cp=8, tp=1, adp=False, moe=(1, 8)`, `CUTEDSL_FC12`, `use_nccl_for_alltoall=False` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 MoE TP2xEP4 generation server (`CUTEDSL_FC12`) | `sm_107`, `helix, cp=8, tp=1, adp=False, moe=(2, 4)`, `CUTEDSL_FC12`, `use_nccl_for_alltoall=False` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ultra-low-latency Helix CP16 MoE TP16 generation server (DSpark draft 7) | `sm_107`, `helix, cp=16, tp=1, adp=False, moe=(16, 1)`, `use_nccl_for_alltoall=False`, `fifo_version==2`, `cuda_graph_config` set |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 NVFP4 TP4 server (optional one-model Eagle3) | `sm_103`, M3 `MIXED_PRECISION`, `tp=moe_tp=4, moe_ep=1, adp=False`, FP8/NVFP4 KV, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 NVFP4 TP8 two-tray server | `sm_103`, M3 `MIXED_PRECISION`, `tp=moe_tp=8, moe_ep=1, adp=False`, FP8/NVFP4 KV, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 NVFP4 TP2 server (breakable/piecewise prefill CG) | `sm_107`, M3 `MIXED_PRECISION`, `tp=moe_tp=2, moe_ep=1, adp=False`, FP8/NVFP4 KV, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 NVFP4 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=moe_tp=4, moe_ep=1, adp=False`, FP8/NVFP4 KV, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 NVFP4 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=moe_tp=8, moe_ep=1, adp=False`, FP8/NVFP4 KV, Eagle3 or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`Tp2ctxIpcWorkspace`, standalone DSpark) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `tp=moe_tp=2, moe_ep=1`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=moe_tp=4, moe_ep=1`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=moe_tp=8, moe_ep=1`, DSpark or `None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash disaggregated TP2 context server (IPC SP, eager) | `sm_107`, M3.1, `world=tp=2, moe_tp=1, moe_ep=2, adp=False`, context role |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash disaggregated DEP2 context server (ADP, eager) | `sm_107`, M3.1, `world=tp=2, moe_tp=1, moe_ep=2, adp=True`, context role |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 generation server (MegaMoE, Green Context) | `sm_107`, M3.1, `adp=True, world=tp=moe_ep in (4, 8, 16), moe_tp=1` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 multimodal+text server (TP attn, EP MoE) | `sm_103`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=False`, embedded BF16 DSpark or `None` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 multimodal+text server (ADP, full LM head, EP MoE) | `sm_103`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=True`, no split LM head |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 multimodal+text server (TP attn & experts) | `sm_103`, `world_size in (4, 8)`, `tp=moe_tp=world_size, moe_ep=1, adp=False` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 multimodal+text server | `sm_107`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=False` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 multimodal+text server | `sm_107`, `world_size in (4, 8)`, `tp=moe_ep=world_size, moe_tp=1, adp=True`, no split LM head |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 multimodal+text server | `sm_107`, `world_size in (4, 8)`, `tp=moe_tp=world_size, moe_ep=1, adp=False` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Single-GPU SM120 Qwen3.8-27B text-only dense GDN+attention server | `compute_capability == (12, 0)`, `world_size=1`, `spec=None`, Qwen3.8-27B text shape & NVFP4 recipe |

## Implementation Differences

- **Full deployment specialization**: `kimi_k3_vl` and `minimax_m3` separate disaggregated context servers (`tp1`, `tp2ctx`, `dep2ctx`) from generation servers (`dep16`, `helix8`, `helix16`, `tp2`/`tp4`/`tp8`, `dep`) so each role owns distinct attention, communication, and graph choices.
- **Latency vs. throughput split on identical hardware**: `glm_moe_dsa` routes SM107 checkpoints to `low_latency` or `high_throughput` based on parallelism/KV cache dtype.
- **Hybrid specialized + fallback**: `kimi_k31` and `glm5_next` match specialized ModelCores first in `routing.py` and fall back to sibling `default` targets for general layouts.
