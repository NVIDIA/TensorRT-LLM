<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 4-Stream `[T, 4, H]` HC Layout, 7-CTA Slicing & Mailbox AttnRes

Aligns 4-stream hyper-connection buffers for vectorized collapse/expand, partitions 7168-dim AttnRes across 7 CTAs × 1024 columns, or consumes Lamport mailboxes directly in AttnRes.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Contiguous `[T, 4, H]` vectorization for mHC streams, `7 x 1024` CTA slicing (`H=7168`), and direct Lamport mailbox consumption in AttnRes. (*Tracked dimensions*: `M`, `Stream Count (4 / Snapshots)`, `H`)
- **Eligibility Condition**: Models with multi-stream residual mixing (`mhc` or `attn_res`).
- **Eligible (Architecture / Config Conditions)**: **5/13** Models (**23/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**11/49** Targets) — **100.0%** of eligible models / **47.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (5) | 10 (4) | 9 (3) | 9 (3) | 8 (3) |

- **Stratified by Architecture**: `SM100`: **6/10** | `SM103`: **8/11** | `SM107`: **3/12** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Remaining `kimi_k31` & `kimi_k3_vl` targets: use standard snapshot list / HBM AttnRes buffers (**12**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Coalesced 4-Stream Vectorization & Direct Mailbox Reads**: `[T, 4, H]` layout vectorizes 4 residual streams in 1 pass; reading Lamport mailboxes directly into AttnRes avoids an intermediate HBM AR output copy.
- **Limitations, Resource Costs & Prerequisites**:
  - **4× Residual Memory Footprint (`[T, 4, H]`)**: 4-stream hyper-connections multiply residual activation memory and bandwidth by 4× vs. standard 1-stream residuals.
- **Composable With**: `DeepGEMM Mega-mHC`, `Lagged Post+Sinkhorn+Pre+Norm`, `AttnRes+AR+RMSNorm`, `One-Shot Lamport Mailboxes`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: standard single-stream residual buffer (`[T, H]`) or separate HBM AR output copy.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | All tokens (`hc=4` streams; decode `<= 16` uniform pre-mix cache) | `hc_collapse.py`, `hc_post_collapse_norm.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4`, `sm_100__default*` | All tokens (`hc=4` streams; `nvfp4_tp4` `T <= 256` fused HC) | `layers/mhc.py`, `mhc_post_mapping.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8`, `nvfp4` (`_default`) | All tokens (`[T, hc, H]`, `hc_cols`) | `hcAllreduceInjectNorm.cu`, `qwen4_exp_hc_*` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Generation decode steps (`7` CTAs x `1024` cols = `7168`) | `k3r_attn_res/ull/kernel.py` + `ull/prepared.py` (direct Lamport mailbox reads) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | Fused MoE-tail decode (`M <= 32`) | `attn_res_mailbox_add_rmsnorm.py` (reads directly from MoE tail mailbox) |
