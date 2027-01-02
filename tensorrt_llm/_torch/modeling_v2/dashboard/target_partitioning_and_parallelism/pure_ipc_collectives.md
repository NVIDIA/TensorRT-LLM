<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pure IPC Collectives Without `torch.distributed`

## Introduction

Replaces NCCL collectives on two-rank MPI workers lacking a `torch.distributed` process group by allocating TensorRT-LLM `IpcMemory` peer workspaces (`Tp2ctxIpcWorkspace`) synchronized with a single-CTA device-flag barrier.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.118

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 MiniMax-M3.1-Flash TP2 server (uses `Tp2ctxIpcWorkspace` for sequence-parallel eager prefill & router buffers, standalone DSpark) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `world=tp=moe_tp=2, moe_ep=1, adp=False`, DSpark or `spec=None` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 MiniMax-M3.1-Flash disaggregated TP2 context server (pure-IPC sequence parallelism & zero-copy pre-MoE routing) | `sm_107`, M3.1, `world=tp=2, moe_tp=1, moe_ep=2, adp=False`, disaggregated context role |

## Implementation Differences

- In `minimax_m3/ops/comm/tp2ctx_ipc.py`, `Tp2ctxIpcWorkspace` aligns row ownership boundaries to 128-row MXFP8 scale-factor tiles so each rank computes contiguous swizzled scale slices (`own_sf_slice`), performs an IPC peer reduce-scatter add on owned rows, and pushes quantized MXFP8/NVFP4/Top-K outputs directly to the peer view (`push_owned`) with two barriers per boundary for single-buffered slot safety.
- Runs in eager prefill (`TP2CTX_SP`, kill switch `TRTLLM_M31_DISABLE_TP2CTX_SP=1`) and pre-MoE zero-copy router buffers (`TP2CTX_ROUTER_ZC`).
