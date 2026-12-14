<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Memory Access Pattern Optimization

- [fused_vocab_allgather_cast_and_lastdim_gather.md](fused_vocab_allgather_cast_and_lastdim_gather.md) — Fused Vocab AllGather+Cast (`bf16 -> fp32`) & Last-Dim Gathers
- [ipc_128row_scale_alignment_and_mailboxes.md](ipc_128row_scale_alignment_and_mailboxes.md) — 128-Row IPC Scale Alignment, Ping-Pong Mailboxes & Paired Buffers

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Fused Vocab AllGather+Cast (`bf16->fp32`)](fused_vocab_allgather_cast_and_lastdim_gather.md) | **14/47** | `M`, `N (Vocab Width)`, `Parallelism (TP/ADP)` | 14 (4) | 14 (4) | 7 (3) | 0 | 0 |
| [128-Row SP IPC Scale Alignment](ipc_128row_scale_alignment_and_mailboxes.md) | **3/28** | `M` (`SP Prefill >= 4096`), `MXFP8 Scale Alignment` | 0 | 0 | 0 | 0 | 3 (1) |
| [Ping-Pong Lamport & Paired Mailboxes](ipc_128row_scale_alignment_and_mailboxes.md) | **8/47** | `M` (Bucket Sizing), `Parallelism` | 8 (3) | 8 (3) | 4 (2) | 3 (2) | 1 (1) |
