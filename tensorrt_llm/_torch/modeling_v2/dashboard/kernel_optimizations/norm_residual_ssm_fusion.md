<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Norm / Residual / SSM / AttnRes Fusion

## Introduction

Fuses residual addition, Sinkhorn/mHC or AttnRes block mixing, GDN recurrence epilogues, and RMSNorm into single kernels to cut global memory round-trips across layer boundaries.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 43/49 (87.8%)
- **Score**: 1.724
- **Adopted by**: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (2: `tp4` targets; `sm_100__default*` also call stock `mHC.fused_hc`), `glm_moe_dsa` (4), `gpt_oss` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (4: `tp`/`tep`), `qwen3_5` (1), `qwen4_exp` (2).

## Implementation Differences

- **Standard Add + RMSNorm** (`deepseek_v3`, `gpt_oss`): calls `catalog/norm/flashinfer_fused_add_rmsnorm`.
- **mHC / AttnRes boundary fusion**: `deepseek_v41` merges post-mapping + Sinkhorn + pre-mapping + RMSNorm into one DeepGEMM kernel (`hc_mega_boundary`); `qwen4_exp` uses `hc_inject_norm`; `kimi_k3_vl` and `kimi_k31` fuse Attention Residual mixture and RMSNorm/SiLU (`k3_attn_res`, `rubin_attn_res`).
- **SSM gated-norm epilogue**: `qwen3_5` (`gdn_decode_t1_gated_norm`) and `qwen4_exp` (`gdn_decode_gated_norm_pdl`) compute gated RMSNorm inside the single-token GDN recurrence kernel.
