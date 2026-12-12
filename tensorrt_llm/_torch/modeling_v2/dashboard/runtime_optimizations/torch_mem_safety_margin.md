<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `torch_mem_safety_margin`

## Introduction

Reserves explicit device memory outside PyTorch's caching allocator cap (`RuntimeHooks.torch_mem_safety_margin`) so post-setup CUDA driver allocations, IPC handles, and KV transfer buffers do not cause out-of-memory failures at runtime.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 11/49 (22.4%)
- **Score**: 0.378

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (4 GiB safety margin) | `sm_103`, MXFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server | `sm_107`, NVFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server | `sm_107`, NVFP4, `helix8`, disagg gen |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (4 GiB margin for DWDP/NIXL buffers) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (4 GiB margin) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`HELIX8_CONSTANTS.torch_mem_safety_margin`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`HELIX8_CONSTANTS.torch_mem_safety_margin`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |

## Implementation Differences

- Both families configure a fixed 4 GiB margin (`4 * 1024**3`) inside `RuntimeHooks` (via `K31_RUNTIME_HOOKS` or `KimiK3Sm107*` `runtime_hooks`), ensuring headroom for MNNVL/Helix IPC allocations and disaggregated KV transfer workspaces after KV cache sizing completes.
