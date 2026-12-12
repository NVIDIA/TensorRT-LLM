<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `spec_step_fold` Tail Fusions & In-Forward Verify+Accept+Draft

Eliminates inter-step host/kernel round-trips by folding sampler scatter + next-step gather into `RuntimeHooks.spec_step_fold`, or absorbing verify, accept, and draft loops into `ModelCore.forward`.

## Eligibility & Adoption Statistics

### Item 1: `spec_step_fold` Tail Fusion (Inside `SpecWorker`)

- **Eligibility Condition**: Speculative decode targets using an external `SpecWorker` with CUDA graph capture (`spec_dec` & `has_decode` & non-fused).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**38/49** Targets)
- **Adopted (Actually Used)**: **2/13** Models (**10/49** Targets) — **22.2%** of eligible models / **26.3%** of eligible targets (`minimax_m3` 9 + `kimi_k3_vl/helix16` 1)

### Item 2: Fused In-Forward Speculative Decoding (`spec_worker = None`)

- **Eligibility Condition**: One-model speculative decode targets whose draft head/layers can execute inside `ModelCore.forward` (`spec_dec` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**40/49** Targets)
- **Adopted (Actually Used)**: **1/13** Models (**2/49** Targets) — **11.1%** of eligible models / **5.0%** of eligible targets (`glm5_next` `nvfp4_tp4` & `default_mtp_fused`)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode/verify steps (`M <= 48` on `tp2`/`tp4`/`m3`, `<= 32` on `tp8`, `dep` DSpark buckets) | `M3SpecStepFold`, `M3DSparkStepFold`, `m31_slot_scatter.py`, `m31_step_gather.py`, `foldTail.cu` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | All ULL Helix decode/verify CUDA graph buckets | `OverlapFixupFold` (`k3_ull_runtime.py`) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4`, `sm_100__default_mtp_fused` | `tp4`: `spec=None` or linear `3`-draft MTP (`dt <= 8`) in C++ `StepProgram`; `default_mtp_fused`: 1-layer MTP in PyTorch `forward` | `csrc/step.cpp` (`mtp_gn.cu`), `Glm5NextMtpStep` (`self.spec_worker = None`) |
