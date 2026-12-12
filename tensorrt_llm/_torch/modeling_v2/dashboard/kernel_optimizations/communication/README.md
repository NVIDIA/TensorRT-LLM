<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication Kernel Optimizations

Unifies AllReduce, AllGather, ReduceScatter, Pure IPC collectives, Sequence-Parallel exchanges, MoE AllToAll, Helix CP AllToAll, and Engram peer-memory exchanges across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/comm/` & `_torch/` collective ops and consolidation candidates
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — Adaptive one-shot/two-shot Lamport & Multimem, pure IPC (`Tp2ctxIpcWorkspace`) & one-sided NVLink / Helix A2A, intra-cluster `st.async` DSMEM exchange
- [`overlap/`](overlap/README.md) — Producer `AR_PUSH` & custom PDL release policies, async Engram peer exchange & MegaMoE A2A/compute overlap
- [`memory_access_pattern/`](memory_access_pattern/README.md) — 128-row IPC scale alignment & Lamport mailboxes, fused vocab AllGather+Cast & last-dim gathers
- [`memory_access_elimination/`](memory_access_elimination/README.md) — Fused AR+Residual+Norm/mHC/AttnRes+Quant, fused A2A combine & Helix LSE tail
- [`weight_preprocessing/`](weight_preprocessing/README.md) — Static IPC/multicast comm arenas, Engram prime-hash tables, and expert/rank placement slot maps
