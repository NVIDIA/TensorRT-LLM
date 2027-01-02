<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Memory Access Elimination

- [one_launch_markov_chain_and_eagle3_draft_fusions.md](one_launch_markov_chain_and_eagle3_draft_fusions.md) — One-Launch Markov Chain, Eagle3 `capture_norm`/`draft_input` & DFlash2 Conv Fusions
- [spec_step_fold_and_in_forward_mtp.md](spec_step_fold_and_in_forward_mtp.md) — `spec_step_fold` Tail Fusions & In-Forward Verify+Accept+Draft

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [One-Launch Markov / Eagle3 / DFlash2 Fusions](one_launch_markov_chain_and_eagle3_draft_fusions.md) | **12/45** | `M` (`B x draft_len <= 16`), `Draft Architecture` | 11 (3) | 7 (2) | 0 | 0 | 1 (1) |
| [`spec_step_fold` Tail / Overlap-Fixup Fold](spec_step_fold_and_in_forward_mtp.md) | **10/43** | `M` (`<= 32..48`), `Draft Tail Boundary` | 10 (2) | 10 (2) | 8 (2) | 0 | 0 |
| [In-Forward Verify+Accept+Draft (`StepProgram`)](spec_step_fold_and_in_forward_mtp.md) | **2/41** | `M` (`dt <= 8`), `Host Overhead Elimination` | 2 (1) | 0 | 0 | 0 | 0 |
