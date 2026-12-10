<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spec Step Fold

## Introduction

Folds speculative-decoding sampler store updates and next-step token/KV metadata preparation into a single kernel at the tail of `forward` (`RuntimeHooks.spec_step_fold`), replacing separate sampler-scatter and prepare launches between steps.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 10/49 (20.4%)
- **Score**: 0.358
- **Adopted by**:
  - `minimax_m3` (9): `m3_1` `dep`, `tp2`, `tp4`, `tp8`; `m3` `sm_103__tp4`/`tp8`, `sm_107__tp2`/`tp4`/`tp8`
  - `kimi_k3_vl` (1): `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1`

## Implementation Differences

- **`minimax_m3` (`M3SpecStepFold` / `M3DSparkStepFold`)**: combines `new_tokens`, `next_new_tokens`, `new_tokens_lens`, and `next_draft_tokens` into the sampler store and rewinds/updates draft state in one tail kernel (with PDL ordering guards in `spec_step_fold.py`).
- **`kimi_k3_vl/helix16` (`OverlapFixupFold`)**: pairs `spec_step_fold` directly with its `InputCommitPack` arena (`k3_ull_runtime.py`) so overlap fixups commit cleanly in a single decode-step tail.
