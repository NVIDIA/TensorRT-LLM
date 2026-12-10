<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Speculative Decoding (`spec_worker = None`)

## Introduction

Disables external `SpecWorker` orchestration (`self.spec_worker = None`) and executes target verification, token sampling/acceptance, recurrent state commits, and the draft loop inside `ModelCore.forward`, capturing the entire speculative decode step in one CUDA graph.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.118
- **Adopted by**:
  - `glm5_next` (2): `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused`, `glm_5_3_flash_nvfp4__sm_10x__tp4`

## Implementation Differences

- **In-forward PyTorch (`glm_5_3_flash_nvfp4__sm_100__default_mtp_fused`)**: orchestrates verify, `strict_accept`, KDA `update_mamba_states`, `prepare_for_spec_dec`/`restore_from_spec_dec` (in `try ... finally`), and the 1-layer MTP draft loop via `Glm5NextMtpStep`.
- **In-forward C++ `StepProgram` (`glm_5_3_flash_nvfp4__sm_10x__tp4`)**: runs verify, in-kernel greedy/Gumbel-max sampling, KDA replay updates, and the 3-token MTP draft chain in C++ (`spec_step`), returning empty `logits` while rejecting logits post-processors in `validate_request` and guided decoding in `set_guided_decoder`.
- `glm5_next/routing.py` selects fused targets first and falls back to split siblings (`glm_5_3_flash_nvfp4__sm_100__default`) for dynamic trees, `draft_len_schedule`, guided decoding, or DWDP.
