<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Standard Ops & Consolidation Candidates

Uses the [mHC & Residual Dashboard](README.md) to identify candidates for the currently empty `catalog/residual/` and `catalog/norm/` directories.

## 1. Existing `catalog/norm/` & `catalog/residual/` Standard Ops

| Op | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `flashinfer_rmsnorm` | `catalog/norm/flashinfer_rmsnorm.py` | Standard RMSNorm via FlashInfer (`trtllm` / `flashinfer`) | `deepseek_v3`, `deepseek_v41`, `glm5_next`, `kimi_k31`, `minimax_m3` |
| `flashinfer_fused_add_rmsnorm` | `catalog/norm/flashinfer_fused_add_rmsnorm.py` | In-place residual add + RMSNorm via FlashInfer | `deepseek_v3`, `glm_moe_dsa`, `gpt_oss`, `kimi_k31`, `minimax_m3` |
| `catalog/residual/` | `catalog/residual/` | **Currently empty (`[]`)** | Candidate home for mHC & AttnRes |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

| Proposed `catalog/` Op | Target Spectrum (`Residual Family`, `M`, `Arch`) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/residual/mhc_sinkhorn_boundary` | `4-stream mHC` (`post_map + Sinkhorn + pre_map + RMSNorm`), `M = 1..>512` | **7/9** mHC Targets (**3** Models) | `deepseek_v41` (`hc_mega_boundary`, `hc_boundary`, `hc_post_collapse_norm`), `glm5_next` (`mhc_big_fuse`, `mhc_fused_hc`, `mhc_gemm_sqrsum`), `qwen4_exp` (`hc_inject_norm`) |
| `catalog/residual/attn_res_mix_norm` | Layer-group softmax attention residual + RMSNorm (`M = 1..16384`) | **14/14** AttnRes Targets (**2** Models) | `kimi_k31` (`attn_res`, `rubin_attn_res`, `rubin_attn_res_persistent_x`), `kimi_k3_vl` (`k3AttnResDecode/Fwd/Persistent.cu`) |
| `catalog/norm/gemma_add_rmsnorm` | Gemma-style `1 + w` RMSNorm (+ residual add) | **3/3** Gemma-Norm Families | `qwen3_5` (`gemma_add_rmsnorm`), `qwen4_exp` (`flashinfer_gemma_rmsnorm`), `minimax_m3` (`m31_qk_norm_rope_fp8` Gemma path) |
| `catalog/norm/token_major_gated_rmsnorm` | Direct `[tokens, heads, D]` KDA/GDN gated RMSNorm (no transpose) | **11/21** Linear-Attn Targets (**4** Models) | `kimi_k31` (`rms_norm_gated_token_major`), `glm5_next/fp8_tp4`, `qwen3_5` & `qwen4_exp` (`gdn_decode_*_gated_norm`) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

- `hc_mega_boundary` DeepGEMM K-bucketed compile, `hc_lagged_coefficients` on `aux_stream`, `k3r_attn_res/ull` 7-CTA Lamport mailbox fusion, `mhc_ar_boundary` / `mnnvlAllreduceAttnRes` AR-coupled tails, and `spAddNormq` / `gemma_add_rmsnorm_nvfp4` quantization-coupled tails.
