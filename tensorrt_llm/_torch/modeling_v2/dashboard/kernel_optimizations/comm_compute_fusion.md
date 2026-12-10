<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication-Compute Fusion

## Introduction

Fuses TP/SP all-reduce or all-gather collectives (Lamport, Multimem, MNNVL, or IPC) directly with residual add, RMSNorm, Sinkhorn/mHC boundaries, or attention-residual updates.

## Adoption Statistics

- **Models**: 10/13 (76.9%)
- **Targets**: 33/49 (67.3%)
- **Score**: 1.443
- **Adopted by**: `deepseek_v3` (1), `deepseek_v41` (2: `dep`, `tep8`), `glm5_next` (2: `tp4` targets), `glm_moe_dsa` (4), `gpt_oss` (1), `kimi_k31` (1: `sm_103__tep`), `kimi_k3_vl` (7), `minimax_m3` (10: all except `dep`), `mistral_large4` (4: `tp`/`tep`), `qwen4_exp` (1: `fp8`).

## Implementation Differences

- **Catalog `RESIDUAL_RMS_NORM` / `MNNVLAllReduce`**: used by `deepseek_v3`, `gpt_oss`, and `kimi_k31/tep`.
- **Custom Lamport / Multimem + complex boundary kernels**: `glm5_next/tp4` fuses Lamport all-reduce + mHC Sinkhorn + RMSNorm (`mhc_ar_boundary`); `mistral_large4` fuses one/two-shot Lamport AR + residual + RMSNorm + optional FP8 quant (`cute_dsl_allreduce_add_rmsnorm`); `kimi_k3_vl` fuses MNNVL all-reduce + AttnRes (`mnnvlAllreduceAttnRes`, `k3_attn_res_lamport`); `minimax_m3` fuses AR + residual + RMSNorm + MXFP8 prequant (`m3_mc_allreduce_norm`, `m31_tp2ctx_ipc`).
