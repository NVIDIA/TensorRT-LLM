<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication Kernel Optimizations

Covers MNNVL/NVLink Lamport and Multimem AllReduce+Norm boundaries, pure-IPC collectives without `torch.distributed`, Sequence-Parallel AllGather/ReduceScatter, and producer `AR_PUSH` paths across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/comm/` ops and Lamport/Multimem consolidation candidates
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — One-shot vs. two-shot Lamport, Multimem multicast, CTA-specialized ReduceScatter early exit, pure IPC
- [overlap.md](overlap.md) — Producer-pushed overlap, PDL release policies (`entry` vs. `output_safe`), async comm staging
- [memory_access_pattern.md](memory_access_pattern.md) — 128-row IPC slice alignment, symmetric multicast mailboxes, double/triple Lamport buffers
- [memory_access_elimination.md](memory_access_elimination.md) — `AR_PUSH` direct peer writes, AR+Residual+Norm+Quant fusion, SP->TP hop removal
- [weight_preprocessing.md](weight_preprocessing.md) — Static IPC handle registration, multicast workspace arenas, pre-folded boundary norms
