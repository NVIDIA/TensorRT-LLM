<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual Kernel Optimizations

Covers 4-stream Sinkhorn hyper-connections (mHC), Attention Residuals (AttnRes), Gemma RMSNorm (`1+w`), and residual+norm+quant boundaries across Modeling V2.

- [standard_ops.md](standard_ops.md) — Existing `catalog/` / engine ops, proposed standalone `OpWrapper` candidates, and model-specific exclusions
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md)
- [`overlap/`](overlap/README.md)
- [`memory_access_pattern/`](memory_access_pattern/README.md)
- [`memory_access_elimination/`](memory_access_elimination/README.md)
- [`weight_preprocessing/`](weight_preprocessing/README.md)

## Cross-Optimization `M`-Spectrum Adoption Matrix

Counts below list **`Targets (Models)`** observed using each technique across token-row (`M`) regimes (out of **49** total Targets / **13** Model families).

| Optimization Technique | Adopted / Eligible | `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|---|---|
| [DeepGEMM Mega-mHC Boundary](algorithm_and_instruction_selection/deepgemm_mega_mhc_boundary.md) | **3/9** | 3 (1) | 3 (1) | 3 (1) | 3 (1) | 3 (1) |
| [CUDA-Core FP32 Mixer & Persistent AttnRes](algorithm_and_instruction_selection/cuda_core_fp32_mixer_and_7cta_attn_res.md) | **14/30** | 14 (5) | 11 (5) | 8 (5) | 7 (5) | 7 (5) |
| [Lagged mHC Coeffs on `aux_stream`](overlap/lagged_mhc_coefficients_and_aux_stream.md) | **4/9** | 4 (2) | 4 (2) | 2 (1) | 0 | 0 |
| [PDL Early Trigger on Residual/AttnRes](overlap/pdl_early_trigger_on_residual_norm.md) | **17/49** | 16 (6) | 15 (5) | 7 (4) | 3 (2) | 1 (1) |
| [4-Stream `[T,4,H]` / 7-CTA Mailbox AttnRes](memory_access_pattern/four_stream_hc_layout_and_mailbox_attn_res.md) | **11/23** | 11 (5) | 10 (4) | 9 (3) | 9 (3) | 8 (3) |
| [Lagged Post + Sinkhorn + Pre + Norm Fusion](memory_access_elimination/lagged_post_sinkhorn_pre_norm_fusion.md) | **7/9** | 7 (3) | 7 (3) | 7 (3) | 7 (3) | 6 (3) |
| [AttnRes + Residual + AR + RMSNorm Fusion](memory_access_elimination/attn_res_residual_ar_norm_fusion.md) | **14/14** | 14 (2) | 14 (2) | 14 (2) | 14 (2) | 14 (2) |
| [Fused Add + RMSNorm + Quant (`MXFP8`/`NVFP4`)](memory_access_elimination/fused_add_rmsnorm_quant_and_token_major_norm.md) | **7/36** | 5 (2) | 5 (2) | 3 (3) | 2 (2) | 3 (3) |
| [Token-Major Gated RMSNorm (No Transpose)](memory_access_elimination/fused_add_rmsnorm_quant_and_token_major_norm.md) | **11/21** | 11 (4) | 11 (4) | 11 (4) | 11 (4) | 11 (4) |
| [Packed mHC Mixers & AttnRes Group Tables](weight_preprocessing/mhc_projection_and_attn_res_group_tables.md) | **20/24** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |

## Execution Slots & Composability Map

| Execution Slot / Role | Mutually Exclusive Alternatives (Pick 1 per Sublayer Boundary) | Composable Modifiers (Stackable Across Slots) |
|---|---|---|
| **mHC Residual Path (4-Stream)** | `DeepGEMM Mega-mHC Boundary` (`SM100/103`) \| `Lagged Post+Sinkhorn+Pre+Norm` (CuTe/CUDA) \| `CUDA-Core FP32 Mixer` (`mhc_gemm_sqrsum`) | `4-Stream [T, 4, H] Layout`, `Lagged Coeffs on aux_stream` (`M <= 64`), `Packed mHC Mixers`, `PDL Early Trigger` |
| **AttnRes Path** | `7-CTA Cluster AttnRes` (`M <= 32`, `H=7168`) \| `Persistent AttnRes` (`M=33..16384`) \| `Sandwich AttnRes` (`k3_sandwich`, `M <= 8`) | `Mailbox AttnRes` (direct Lamport read), `AttnRes+AR+RMSNorm Fusion`, `AttnRes Group Tables`, `PDL Early Trigger` |
| **Norm + Quant Boundary** | `Fused Add+RMSNorm+Quant` (`MXFP8`/`NVFP4`) \| `Token-Major Gated RMSNorm` (KDA/GDN) \| `Gemma Add+RMSNorm` (`1+w`) \| stock `catalog/norm` | `Epilogue Pre-Quant` (`128x4` / `R128c4` / `LINEAR`), `PDL Early Trigger` |

## Observed End-to-End Composition Chains

| Workload Regime | Representative Target | Composed mHC / Residual Stack |
|---|---|---|
| **4-Stream mHC Decode (`M <= 64`)** | `deepseek_v41/dep`, `glm5_next/fp8_tp4` | `Packed mHC Mixers` + `[T, 4, H]` Layout + `Lagged Coeffs on aux_stream` + `Lagged Post+Sinkhorn+Pre+Norm` (or `DeepGEMM Mega-mHC`) |
| **AttnRes Decode (`M <= 32..4096`)** | `kimi_k31/tep8`, `kimi_k3_vl/helix16` | `AttnRes Group Tables` + `Mailbox AttnRes` + `AttnRes+AR+RMSNorm+MXFP8` (`<= 32`, `7-CTA`) transitioning to `Persistent AttnRes` (`33..4096`) |

## `mhc/` Dimension Notes

- **Residual Family** (`mHC` 4-stream Sinkhorn [9 targets] vs `AttnRes` layer groups [14 targets] vs `Gemma 1+w` [14 targets]) strictly partitions architectural eligibility.
