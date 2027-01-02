<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Conv1d + KDA/GDN Recurrence + Gated RMSNorm

Fuses causal short convolution (`width=4`), SiLU, gated delta recurrence state updates, and output gated RMSNorm into single kernels without staging intermediate `[tokens, heads, D]` tensors in HBM.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Fuses causal conv1d state update, KDA/GDN delta-rule state recurrence, and gated RMSNorm into 1 launch so tiny state `[B, H, D, D]` stays in registers/SMEM. (*Tracked dimensions*: `M`, `Linear Attn (KDA vs GDN)`)
- **Eligibility Condition**: Hybrid linear-attention models (`kda` or `gdn` or `inkling2`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**22/49** Targets)
  - *Eligible breakdown*: `glm5_next` (4), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**19/49** Targets) — **83.3%** of eligible models / **86.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 19 (5) | 19 (5) | 19 (5) | 19 (5) | 19 (5) |

- **Stratified by Architecture**: `SM100`: **8/10** | `SM103`: **8/9** | `SM107`: **12/12** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `inkling2` (1) & `glm5_next` defaults (2): separate `causal_conv1d_update` + FLA KDA + `RMSNormGated` (**3**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen3_5`: `_GDN_CONV_FUSED_MAX_ROWS = 3`; `qwen4_exp`: fused `in_proj+conv` verify `rows <= 16` (NVFP4) / `<= 8` (FP8).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Recurrent State HBM Round-Trips**: Keeps `[B, H, D, D]` KDA/GDN state updates and causal conv1d buffers on-chip across conv, delta-rule recurrence, and gated RMSNorm in one launch.
- **Limitations, Resource Costs & Prerequisites**:
  - **High Register/SMEM State Pressure**: Holding `D x D` recurrent state in registers/SMEM constrains thread-block size and caps `in_proj+conv` fusion at `M <= 3..16`.
- **Composable With**: `KDA Mixed-Precision`, `Token-Major Gated RMSNorm`, `Folded KDA Weights`, `PDL Early Trigger`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: separate `causal_conv1d_update` + `fla.ops.kda` + `RMSNormGated` launches. `Resource-Budget Contention`: `[B, H, D, D]` state in registers/SMEM caps fused `in_proj+conv` at `M <= 3..16`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets (`mxfp4`/`nvfp4` `dep`/`tep`/`helix8`/`default`) | Prefill conv (`num_contexts > 0`); decode/verify (`M=1..224`) | `rubin_fused_prefill_conv.py`, `rubin_kda_mtp_decode_v2.py` (packed verify + fused gated RMSNorm) |
| `kimi_k3_vl` | `sm_100` (2 targets) & `sm_107` (5 targets) | Prefill; decode `B<=8` & verify `q>1`; `k3_kda_qkvg` `T<=8` | `kda/ull/head.py`, `head_verify.py`, `kda_mtp_decode_v2.py`, `k3_kda_decode_kernel.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | Prefill conv; decode `B` reqs (`kda_decode.py` / `kda.cu`) & MTP verify | `kda_prefill_conv.py`, `kda_decode.py`, `kda_mtp_decode.py`, `csrc/kernels/kda.cu` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Conv+GEMV `rows <= 3` (`_GDN_CONV_FUSED_MAX_ROWS=3`); fused GDN+norm `M=1` & `5 <= M <= 32` | `nvfp4_w4a16_gemv_conv.py`, `gdn_decode_t1_gated_norm.py`, `gdn_prefill_onepass.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Fused `in_proj+conv` verify `rows <= 16` (NVFP4) / `<= 8` (FP8) / `<= 24` reqs (FP8); decode `rows <= _GDN_DECODE_FUSED_MAX_ROWS` | `gdn_decode_gated_norm_pdl.py`, `gdn_in_proj_conv__verify.py`, `gdn_prefill_conv_post.py`, `gdn_inforward_tail.py` |
