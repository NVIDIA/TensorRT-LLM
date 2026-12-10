<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decode Prologue Fusion

## Introduction

Merges step-input preparation, vocabulary/embedding gather, or speculative metadata setup into a single fused prologue kernel (`RuntimeHooks.decode_prologue` or dedicated decode prologue ops) at the start of decode steps.

## Adoption Statistics

- **Models**: 3/13 (23.1%)
- **Targets**: 6/49 (12.2%)
- **Score**: 0.353
- **Adopted by** (`RuntimeHooks.decode_prologue` + dedicated decode-prologue ops):
  - `glm_moe_dsa` (1): `glm_5_2_nvfp4__sm_103__tp8` (`DecodePrologueHook`)
  - `kimi_k3_vl` (1): `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` (`spec_decode_head`)
  - `qwen4_exp` (2): `qwen3_8_flash_next_fp8__sm_10x__default` (`SpecStepMetadataPrologue`), `nvfp4` (`qwen4_exp_attn_decode_prologue`)
  - (`kimi_k31` also uses `dsa_fp8_decode_prologue` as an attention-level decode prologue kernel.)

## Implementation Differences

- **Hook-registered step prologue**: `glm_moe_dsa/tp8` fuses metadata scatter + embedding gather; `kimi_k3_vl/helix16` fuses the speculative step head via `RuntimeHooks.decode_prologue=spec_decode_head`; `qwen4_exp/fp8` registers `SpecStepMetadataPrologue` for single-launch verify step metadata setup.
- **Attention-level decode prologue**: `kimi_k31` (`dsa_fp8_decode_prologue`) and `qwen4_exp/nvfp4` (`qwen4_exp_attn_decode_prologue`) fuse MLA/QSA decode attention preprocessing directly inside the layer op.
