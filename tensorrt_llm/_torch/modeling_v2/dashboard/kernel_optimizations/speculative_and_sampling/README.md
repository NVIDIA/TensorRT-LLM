<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling Kernel Optimizations

Covers MTP/Eagle3/DFlash2/DSpark draft loops, strict/sampled verify, vocab-sharded argmax/Gumbel-max, and multi-CTA deterministic Top-P sampling across Modeling V2.

- [standard_ops.md](standard_ops.md) — Existing `catalog/` / engine ops, proposed standalone `OpWrapper` candidates, and model-specific exclusions
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md)
- [`overlap/`](overlap/README.md)
- [`memory_access_pattern/`](memory_access_pattern/README.md)
- [`memory_access_elimination/`](memory_access_elimination/README.md)
- [`weight_preprocessing/`](weight_preprocessing/README.md)

## Cross-Optimization `M`-Spectrum Adoption Matrix

Counts below list **`Targets (Models)`** observed using each technique across token-row (`M`) regimes (out of **49** total Targets / **13** Model families).

| Optimization Technique | Adopted / Eligible | `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|---|---|
| [DFlash2 Block Verify & B1 LL Markov](algorithm_and_instruction_selection/dflash2_verify_and_b1_ll_markov_exchange.md) | **9/28** | 9 (2) | 7 (1) | 7 (1) | 7 (1) | 0 |
| [Multi-CTA Softmax & Deterministic Top-P](algorithm_and_instruction_selection/multi_cta_softmax_and_deterministic_top_p.md) | **9/44** | 9 (2) | 9 (2) | 7 (2) | 3 (2) | 0 |
| [Vocab-Sharded Verify & Gumbel-Max Sampling](algorithm_and_instruction_selection/vocab_sharded_verify_and_gumbel_max_one_draw.md) | **17/44** | 17 (4) | 16 (3) | 8 (3) | 0 | 0 |
| [`dspark_tailfork` & Off-PDL Capture Fork](overlap/tail_fork_device_counter_and_capture_fork.md) | **9/45** | 9 (1) | 6 (1) | 6 (1) | 6 (1) | 6 (1) |
| [DFlash2 Rings / Helix Draft Pages / Tail-Fold](memory_access_pattern/dflash2_ring_helix_draft_pages_and_tailfold_arena.md) | **12/28** | 12 (3) | 10 (2) | 7 (1) | 7 (1) | 0 |
| [One-Launch Markov / Eagle3 / DFlash2 Fusions](memory_access_elimination/one_launch_markov_chain_and_eagle3_draft_fusions.md) | **12/45** | 11 (3) | 7 (2) | 0 | 0 | 1 (1) |
| [`spec_step_fold` Tail / Overlap-Fixup Fold](memory_access_elimination/spec_step_fold_and_in_forward_mtp.md) | **10/43** | 10 (2) | 10 (2) | 8 (2) | 0 | 0 |
| [In-Forward Verify+Accept+Draft (`StepProgram`)](memory_access_elimination/spec_step_fold_and_in_forward_mtp.md) | **2/41** | 2 (1) | 0 | 0 | 0 | 0 |
| [Draft-Head Coding / Quant Replicas & Vocab Shard](weight_preprocessing/draft_head_12bit_coding_quant_replicas_and_vocab_sharding.md) | **30/45** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |

## `speculative_and_sampling/` Dimension Notes

- **Verify/Draft Token Count (`M = B * (1 + draft_len)`)** stays largely `<= 48..96`, keeping `Vocab-Sharded Verify`, `Markov Loop`, and `spec_step_fold` strictly in low-M.
- **Vocab Sharding (`TP-Sharded` vs `Replicated`)** dictates whether `[M, V/TP]` two-phase reductions skip full-vocab AllGather.
