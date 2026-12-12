<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange Kernel Optimizations

Covers NVLink symmetric/one-sided MoE A2A dispatch/combine, Helix Context-Parallel (CP) A2A and LSE combine, Engram ADP peer-memory exchange, and ADP/TP row exchanges across Modeling V2.

- [standard_ops.md](standard_ops.md) — Shared engine `NVLinkOneSided` / `HelixAllToAllNative` / `EngramAdpExchange` and consolidation candidates
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — One-sided peer NVLink writes vs. MNNVL Lamport vs. NCCL send/recv
- [overlap.md](overlap.md) — Side-stream Engram peer exchange, async A2A vs. shared-expert overlap, persistent group-exchange CTAs
- [memory_access_pattern.md](memory_access_pattern.md) — Symmetric heap buckets, rank-grouped vs. token-major layouts, sparse CP empty-row masking
- [memory_access_elimination.md](memory_access_elimination.md) — FC2-combine fusion, fused Helix A2A+LSE combine+V-proj, paired dual-shard exchange
- [weight_preprocessing.md](weight_preprocessing.md) — Load-time Engram prime-hash tables, symmetric provider buffer binding, expert placement slots
