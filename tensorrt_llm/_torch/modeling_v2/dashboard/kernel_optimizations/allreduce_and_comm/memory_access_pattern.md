<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication — Memory Access Pattern Optimization

- **128-Row IPC Slice Alignment for MXFP8 Scales (`tp2ctx_ipc.py`)**:
  - `minimax_m3_1` (`tp2ctx` / `dep2ctx`): partitions sequence-parallel prefill tokens into `128`-row aligned slices between the 2 context ranks so MXFP8 block scales never split across IPC boundaries.
- **In-Place Lamport Mailbox Staging & Copy/Reset**:
  - `kimi_k31/sm_103__tep` (`moe_tail_lamport_copy.py`), `glm_moe_dsa/sm_103__tep4` (`_lamport.py`), `minimax_m3_1/tp4` (`tp4c1/allreduce_push_workspace.py`): rotate ping-pong / multi-slot Lamport buffers and reset mailbox slots during reduction epilogues to avoid extra zeroing launches.
- **Fused Vocab-Dim AllGather + Concat + FP32 Cast**:
  - `minimax_m3` (`allgather_cast_kernel.py`) & `kimi_k31` (`lamport_vocab_gather.py`): gather sharded `[M, V/TP]` BF16 logits directly into coalesced `[M, V]` FP32 buffers via multicast NVLink loads without an intermediate `[TP, M, V/TP]` buffer.
- **Dense Last-Dim Multicast AllGather (`lamport_allgather.py`, `lamport_allgather__index_split.py`)**:
  - `kimi_k31` & `qwen4_exp`: gathers small dense feature/index tensors directly along the last dimension without transpose/pack passes.
