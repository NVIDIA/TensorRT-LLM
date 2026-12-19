<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Weight & Parameter Preprocessing

- [draft_head_12bit_coding_quant_replicas_and_vocab_sharding.md](draft_head_12bit_coding_quant_replicas_and_vocab_sharding.md) — 12-Bit Draft-Head Coding, Quantized Draft Replicas, Vocab Sharding & MTP Weight Slicing

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Draft-Head Coding / Quant Replicas & Vocab Shard](draft_head_12bit_coding_quant_replicas_and_vocab_sharding.md) | **30/45** | `Vocab Width (N)`, `Draft Weight Format` (`M`-invariant load-time) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
