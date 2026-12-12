<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `spec_step_fold` Tail Fusions & In-Forward Verify+Accept+Draft

Eliminates inter-step host/kernel round-trips by folding sampler scatter + next-step gather into `RuntimeHooks.spec_step_fold`, or absorbing verify, accept, and draft loops into `ModelCore.forward`.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Speculative decode targets supporting CUDA-graphed step tail folding or in-forward MTP (`spec_dec` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **9/13** Models (**40/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (5), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**12/49** Targets) — **33.3%** of eligible models / **30.0%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode/verify steps (`M <= 48` on `tp2`/`tp4`/`m3`, `<= 32` on `tp8`, `dep` DSpark buckets) | `M3SpecStepFold`, `M3DSparkStepFold`, `m31_slot_scatter.py`, `m31_step_gather.py`, `foldTail.cu` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | All ULL Helix decode/verify CUDA graph buckets | `OverlapFixupFold` (`k3_ull_runtime.py`) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4`, `sm_100__default_mtp_fused` | `tp4`: `spec=None` or linear `3`-draft MTP (`dt <= 8`) in C++ `StepProgram`; `default_mtp_fused`: 1-layer MTP in PyTorch `forward` | `csrc/step.cpp` (`mtp_gn.cu`), `Glm5NextMtpStep` (`self.spec_worker = None`) |
