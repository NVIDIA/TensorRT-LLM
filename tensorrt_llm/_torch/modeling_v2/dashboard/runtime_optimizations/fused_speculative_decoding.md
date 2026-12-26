<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Speculative Decoding (`spec_worker = None`)

## Introduction

Disables external `SpecWorker` orchestration (`self.spec_worker = None`) and executes target verification, token sampling/acceptance, recurrent state commits, and the draft loop inside `ModelCore.forward`, capturing the entire speculative decode step in one CUDA graph.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.118

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 C++ `StepProgram` server running verify, Gumbel-max sampling, and 3-token MTP-Eagle chain in C++ | `sm_100`/`sm_103`, NVFP4, `world=tp=4, adp=False`, BF16 KV, `tokens_per_block=64`, `spec=None` or linear 3-draft MTP-Eagle without guided decoding (`_tp4_refused` clear) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused` | NVFP4 server running verify, `strict_accept`, KDA commit, and 1-layer MTP-Eagle loop in PyTorch `forward` | `sm_100`, NVFP4, `pp=cp=1`, when `tp4` declines, linear MTP-Eagle `spec_config` is set, and `_fused_refused` is clear (no guided decoding, DWDP, or split LM head) |

## Implementation Differences

- **In-forward PyTorch (`glm_5_3_flash_nvfp4__sm_100__default_mtp_fused`)**: orchestrates verify, `strict_accept`, KDA `update_mamba_states`, `prepare_for_spec_dec`/`restore_from_spec_dec` (in `try ... finally`), and the 1-layer MTP draft loop via `Glm5NextMtpStep`.
- **In-forward C++ `StepProgram` (`glm_5_3_flash_nvfp4__sm_10x__tp4`)**: runs verify, in-kernel greedy/Gumbel-max sampling, KDA replay updates, and the 3-token MTP draft chain in C++ (`spec_step`), returning empty `logits` while rejecting logits post-processors in `validate_request` and guided decoding in `set_guided_decoder`.
- `glm5_next/routing.py` selects fused targets first and falls back to split siblings (`glm_5_3_flash_nvfp4__sm_100__default`) for dynamic trees, `draft_len_schedule`, guided decoding, or DWDP.
