<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling Kernel Optimizations

Covers multi-CTA softmax/top-p sampling, vocab-parallel verify & argmax, Gumbel-max sampling, DFlash2/DSpark Markov chain draft kernels, and speculative step/tail fusions across Modeling V2.

- [standard_ops.md](standard_ops.md) — Shared FlashInfer/engine sampling & speculative ops and high-ROI consolidation candidates
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — Multi-CTA softmax & deterministic top-p, vocab-sharded verify & Gumbel-max, DFlash2 verify & batch-1 LL Markov exchange
- [`overlap/`](overlap/README.md) — `dspark_tailfork` + device-counter release, off-PDL capture fork, dual-stream batch-2 draft FMHA
- [`memory_access_pattern/`](memory_access_pattern/README.md) — DFlash2 ring & Helix draft context pages, zero-copy tail-fold arenas, direct block-table decode
- [`memory_access_elimination/`](memory_access_elimination/README.md) — One-launch Markov chains & Eagle3 draft fusions, `spec_step_fold` & in-forward MTP
- [`weight_preprocessing/`](weight_preprocessing/README.md) — 12-bit lossless draft-head coding, MXFP8/NVFP4 draft-head replicas, pre-sharded vocab tables & MTP weight slicing
