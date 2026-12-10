<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom `SpecWorker` / Worker-Side Draft Pipeline

## Introduction

Keeps the target `ModelCore.forward` separate from drafting while subclassing `SpecWorker` to optimize verification sampling, KV rewind, draft-loop capture, or vocab-parallel draft token selection.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 31/49 (63.3%)
- **Score**: 1.017
- **Adopted by**: `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (5 SM107 + `sm_100__tp16_moetp4ep4` via DSpark/DFlash workers), `minimax_m3` (11), `mistral_large4` (6).

## Implementation Differences

- **DSpark / DFlash2 standalone drafter workers**: `kimi_k3_vl` (`dspark/worker.py`, `helix16` inline worker) implements vocab-parallel target/draft token selection and fused KV rewind; `kimi_k31` (`rubin_dflash2_worker.py`) adds `UnifiedDraftCacheMixin` and Helix rejection sampling; `mistral_large4` (`MistralLarge4DSparkWorker`) uses independently paged BF16 draft KV.
- **Eagle3 / MTP workers with tail folding**: `minimax_m3` (`M3Eagle3Worker`, `dspark.py`) pairs worker-side fused draft loops with `M3SpecStepFold`; `glm_moe_dsa` uses `GlmMtpWorker` (`sm_103__tep4`) and custom C++ draft kernels (`sm_107__low_latency`, `high_throughput`).
