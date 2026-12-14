<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Algorithm & Instruction Selection

- [dflash2_verify_and_b1_ll_markov_exchange.md](dflash2_verify_and_b1_ll_markov_exchange.md) — CuTe DSL DFlash2 Block Verify/Walk & Batch-1 LL Markov Exchange
- [multi_cta_softmax_and_deterministic_top_p.md](multi_cta_softmax_and_deterministic_top_p.md) — Multi-CTA Softmax, Deterministic Top-P & Chain Rejection Sampling
- [vocab_sharded_verify_and_gumbel_max_one_draw.md](vocab_sharded_verify_and_gumbel_max_one_draw.md) — Vocab-Sharded Two-Phase Verify & One-Draw Gumbel-Max Sampling

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [DFlash2 Block Verify & B1 LL Markov](dflash2_verify_and_b1_ll_markov_exchange.md) | **9/28** | `M` (`B x draft_len`), `Draft Family (DFlash2 / DSpark)`, `Arch` | 9 (2) | 7 (1) | 7 (1) | 7 (1) | 0 |
| [Multi-CTA Softmax & Deterministic Top-P](multi_cta_softmax_and_deterministic_top_p.md) | **9/44** | `M` (`Verify Rows`), `Vocab Size`, `Arch` | 9 (2) | 9 (2) | 7 (2) | 3 (2) | 0 |
| [Vocab-Sharded Verify & Gumbel-Max Sampling](vocab_sharded_verify_and_gumbel_max_one_draw.md) | **17/44** | `M`, `Vocab Sharding (TP-Sharded vs Full)` | 17 (4) | 16 (3) | 8 (3) | 0 | 0 |
