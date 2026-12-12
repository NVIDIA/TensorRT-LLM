<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Standard & Reusable Ops

## Existing `catalog/norm/` Standard Ops

| Op | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `flashinfer_rmsnorm` | `catalog/norm/flashinfer_rmsnorm.py` | Standard RMSNorm via FlashInfer (`trtllm` / `flashinfer`) | `deepseek_v3`, `deepseek_v41`, `glm5_next`, `kimi_k31`, `minimax_m3` |
| `flashinfer_fused_add_rmsnorm` | `catalog/norm/flashinfer_fused_add_rmsnorm.py` | In-place residual add + RMSNorm via FlashInfer | `deepseek_v3`, `glm_moe_dsa`, `gpt_oss`, `kimi_k31`, `minimax_m3` |
| `catalog/residual/` | `catalog/residual/` | **Currently empty (`[]`)** — mHC and AttnRes kernels live in model families today | Candidate home for mHC / AttnRes |

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **4-Stream Sinkhorn mHC Boundaries (`post_mapping` + Sinkhorn + `pre_mapping` + RMSNorm)**:
  - `deepseek_v41` (`hc_mega_boundary.py`, `hc_boundary.py`, `hc_post_collapse_norm.py`, `hc_pre_mapping.py`, `hc_post_mapping.py`, `hc_collapse.py`), `glm5_next` (`mhc_big_fuse.py`, `mhc_fused_hc.py`, `mhc_gemm_sqrsum.py`, `mhc_post_mapping.py`, `mhc_ar_boundary.py`), and `qwen4_exp` (`hc_inject_norm`, `qwen4_exp_hc_up_gate_mean_fp4`). Both `deepseek_v41` and `glm5_next` implement identical Sinkhorn hyper-connection residual math independently.
- **AttnRes (Attention Residual Layer-Group Mixing + RMSNorm)**:
  - `kimi_k3_vl` (`k3AttnResDecode.cu`, `k3AttnResFwd.cu`, `k3AttnResPersistent.cu`, `mnnvlAllreduceAttnRes.cu`, `ull/kernel.py`) and `kimi_k31` (`attn_res.py`, `rubin_attn_res.py`, `rubin_attn_res_persistent_x.py`) share the same attention-residual selection + RMSNorm core across two model families.
- **Gemma-Style RMSNorm (`1 + w`) + Fused Add + NVFP4 Epilogue**:
  - `qwen4_exp` (`flashinfer_gemma_rmsnorm.py`), `qwen3_5` (`gemma_add_rmsnorm.py`, `gemma_add_rmsnorm_nvfp4.py`), and `minimax_m3` (`m31_qk_norm_rope_fp8.py` Gemma norm path).
- **Token-Major Gated RMSNorm (for KDA / GDN)**:
  - `kimi_k31` (`rms_norm_gated_token_major.py`, `rubin_rms_norm_gated.py`), `glm5_next/fp8_tp4` (`rms_norm_gated_token_major.py`), and `qwen3_5`/`qwen4_exp` (`gdn_decode_*_gated_norm`).
