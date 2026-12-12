<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling Kernel Optimizations

Covers multi-CTA softmax/top-p sampling, vocab-parallel verify & argmax, Gumbel-max sampling, DFlash2/DSpark Markov chain draft kernels, and speculative step/tail fusions across Modeling V2.

- [standard_ops.md](standard_ops.md) — Shared FlashInfer/engine sampling & speculative ops and high-ROI consolidation candidates
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — Multi-CTA Softmax/Top-P/Rejection, Gumbel-max one-draw, Vocab-parallel argmax, DFlash2 dynamic conv/walk
- [overlap.md](overlap.md) — `dspark_tailfork`, `m3_fc_wait` counter release, `m31_capture_fork`, dual-stream batch-2 draft FMHA
- [memory_access_pattern.md](memory_access_pattern.md) — Flag-in-payload batch-1 LL Markov exchange, ring draft buffers, DFlash2 FP8 context latents
- [memory_access_elimination.md](memory_access_elimination.md) — Markov chain one-launch draft, `dspark_prefill_store` & `dflash_merge`, `capture_norm` folds, in-kernel sampling
- [weight_preprocessing.md](weight_preprocessing.md) — 12-bit lossless draft head coding, quantized draft-head copies, pre-sharded vocab tables
