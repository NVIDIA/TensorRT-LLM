<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Algorithm & Instruction Selection

- [adaptive_oneshot_twoshot_lamport_and_multimem.md](adaptive_oneshot_twoshot_lamport_and_multimem.md) — Adaptive One-Shot/Two-Shot Lamport & NVLink Multimem Collectives
- [cluster_st_async_dsmem_exchange.md](cluster_st_async_dsmem_exchange.md) — Intra-Cluster `st.async.shared::cluster` + `mapa.shared::cluster` DSMEM Mailbox Exchange
- [pure_ipc_and_one_sided_nvlink_exchange.md](pure_ipc_and_one_sided_nvlink_exchange.md) — Pure IPC (`Tp2ctxIpcWorkspace`) & One-Sided NVLink / Helix A2A

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Adaptive One/Two-Shot Lamport & Multimem](adaptive_oneshot_twoshot_lamport_and_multimem.md) | **24/37** | `M` (Payload Bytes = `M * H`), `Parallelism (TP / Helix)`, `Arch` | 23 (6) | 23 (6) | 13 (4) | 7 (3) | 7 (4) |
| [Intra-Cluster `st.async` DSMEM Mailbox](cluster_st_async_dsmem_exchange.md) | **13/48** | `M` (SMEM Capacity), `Cluster Split`, `Arch` | 12 (3) | 11 (3) | 6 (2) | 1 (1) | 0 |
| [Pure IPC & One-Sided NVLink / Helix A2A](pure_ipc_and_one_sided_nvlink_exchange.md) | **11/47** | `Parallelism (EP/CP/SP-2Rank)`, `M`, `Payload Size` | 9 (4) | 9 (4) | 8 (3) | 4 (2) | 4 (2) |
