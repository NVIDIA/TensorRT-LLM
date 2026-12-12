<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Helix Context Parallelism

## Introduction

Shards long-context KV cache pages across CP ranks (`mapping.has_cp_helix()`) during generation, swaps attention mappings for KV-owned vs. replicated computations, merges partial attention outputs and indexer Top-K selections across ranks, and handles zero-KV masks.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 6/49 (12.2%)
- **Score**: 0.276

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 disaggregated generation server (`CUTEDSL_FC12` MoE, DFlash2 `3..7`) | `sm_107`, ModelOpt NVFP4, `(world=8, tp=1, cp=8, helix=True, adp=False, moe_tp=2, moe_ep=4)`, `cache_transceiver_config` set, block reuse off, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback supporting Helix CP8 generation (`CUTEDSL` EP8 MoE, DFlash2) | `sm_103`/`sm_107` NVFP4 when specialized `helix8` declines and `_nvfp4_default_mismatch` passes (validated cell `(10, 3)` `("helix8", "generation")`, block reuse off) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive target supporting Helix CP 2/4/8/16/32 (functional support) | `sm_103`/`sm_107` MXFP4 when SM103 perf targets do not match, `tp=1, adp=False, cp in (2,4,8,16,32)`, `enable_block_reuse` not forced True |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 MoE EP8 generation server (`CUTEDSL_FC12`, `HelixAllToAllNative`) | `sm_107`, `helix, cp=8, tp=1, adp=False, moe=(1, 8)`, `moe_backend='CUTEDSL_FC12'`, `use_nccl_for_alltoall=False` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 MoE TP2xEP4 generation server (`CUTEDSL_FC12`, `HelixAllToAllNative`) | `sm_107`, `helix, cp=8, tp=1, adp=False, moe=(2, 4)`, `moe_backend='CUTEDSL_FC12'`, `use_nccl_for_alltoall=False` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ultra-low-latency Helix CP16 MoE TP16 generation server (DSpark draft 7) | `sm_107`, `helix, cp=16, tp=1, adp=False, moe=(16, 1)`, `use_nccl_for_alltoall=False`, `fifo_version==2`, `cuda_graph_config` set |

## Implementation Differences

- **Dedicated Helix targets with native all-to-all** (`kimi_k3_vl`): isolates CP8 (`helix8_moeep8`, `helix8_moetp2ep4`) and CP16 ULL (`helix16_moetp16ep1`) into dedicated ModelCores using `HelixAllToAllNative` and DSpark drafting (`dspark/`).
- **Shared Helix module across specialized and `default` targets** (`kimi_k31`): centralizes `setup_helix_mappings`, `HelixDSAMetadataMixin`, `rubin_merge_helix_topk`, and `HelixDraftShard` in `ops/attention/helix.py`, enabling Helix with DFlash2 rejection sampling (`supports_helix_rejection_sampling=True`) on both `helix8` and `default` targets (with KV cache block reuse disabled under Helix).
