<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Producer Direct Write to Comm Workspace (`AR_PUSH`)

## Introduction

Allows producer GEMMs and MoE finalize kernels to write outputs directly into peer all-reduce / exchange workspaces instead of local intermediate buffers, eliminating an extra global copy before collective reduction.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 17/49 (34.7%)
- **Score**: 0.655

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`post_moe_hop` direct push into hop workspace) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server (`ar_push`) | `sm_107`, NVFP4, `helix8`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`ar_push`) | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`k3_latent_reduce` direct push) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server (`k3_latent_reduce`) | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`k3_fp8w_lowm_gemm` `ar_push`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`ar_push`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`ar_push` + `k3_attn_res_lamport_ull`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (shared/GEMV output pushed to AR workspace) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |

## Implementation Differences

- **One-shot / two-shot Lamport push in GEMV** (`kimi_k3_vl/sm_107` `k3_fp8w_lowm_gemm`, `minimax_m3` `m3_lowm_splitk`): accepts peer workspace pointers and broadcasts epilogue tiles directly to peer slots.
- **MoE shared/routed push** (`minimax_m3` `tp4`/`tp8` shared expert push, `glm_moe_dsa` `post_moe_hop`): writes partial sums directly into collective workspaces ahead of the boundary reduction.
