<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pure IPC Collectives Without `torch.distributed`

## Introduction

Replaces NCCL collectives on two-rank MPI workers lacking a `torch.distributed` process group by allocating TensorRT-LLM `IpcMemory` peer workspaces (`Tp2ctxIpcWorkspace`) synchronized with a single-CTA device-flag barrier.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.118
- **Adopted by**:
  - `minimax_m3` (2): `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx`

## Implementation Differences

- In `minimax_m3/ops/comm/tp2ctx_ipc.py`, `Tp2ctxIpcWorkspace` aligns row ownership boundaries to 128-row MXFP8 scale-factor tiles so each rank computes contiguous swizzled scale slices (`own_sf_slice`), performs an IPC peer reduce-scatter add on owned rows, and pushes quantized MXFP8/NVFP4/Top-K outputs directly to the peer view (`push_owned`) with two barriers per boundary for single-buffered slot safety.
- Runs in eager prefill (`TP2CTX_SP`, kill switch `TRTLLM_M31_DISABLE_TP2CTX_SP=1`) and pre-MoE zero-copy router buffers (`TP2CTX_ROUTER_ZC`).
