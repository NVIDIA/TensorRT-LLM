<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spec Step Fold

## Introduction

Folds speculative-decoding sampler store updates and next-step token/KV metadata preparation into a single kernel at the tail of `forward` (`RuntimeHooks.spec_step_fold`), replacing separate sampler-scatter and prepare launches between steps.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 10/49 (20.4%)
- **Score**: 0.358

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`OverlapFixupFold` paired with `InputCommitPack`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2, cuda_graph_config` set |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`M3SpecStepFold`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server (`M3SpecStepFold`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`M3SpecStepFold`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server (`M3SpecStepFold`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server (`M3SpecStepFold`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`M3DSparkStepFold`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server (`M3DSparkStepFold`) | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server (`M3DSparkStepFold`) | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`M3DSparkStepFold`) | `sm_107`, M3.1, `dep` (4/8/16) |

## Implementation Differences

- **`minimax_m3` (`M3SpecStepFold` / `M3DSparkStepFold`)**: combines `new_tokens`, `next_new_tokens`, `new_tokens_lens`, and `next_draft_tokens` into the sampler store and rewinds/updates draft state in one tail kernel (with PDL ordering guards in `spec_step_fold.py`).
- **`kimi_k3_vl/helix16` (`OverlapFixupFold`)**: pairs `spec_step_fold` directly with its `InputCommitPack` arena (`k3_ull_runtime.py`) so overlap fixups commit cleanly in a single decode-step tail.
