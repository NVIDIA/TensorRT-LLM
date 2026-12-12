<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# TMEM Multi-Accumulator Chains (`split_acc` & `nacc`)

Allocates multiple independent FP32 accumulator slices in Blackwell/Rubin Tensor Memory (`TMEM`) during narrow `tcgen05` decode GEMVs (`M <= 8..48`): `split_acc` opens 2 accumulators so pre-GEMV RMSNorm or split-2 even/odd K-reductions run without pre-GEMV barriers, while `nacc` opens `N` accumulators (`j % nacc`, e.g., `NACC = 4`) to break serial `M128 x N8` MMA dependency chains.

## Eligibility & Adoption Statistics

### Item 1: `split_acc` (2 Independent TMEM Accumulators for Pre-GEMV RMSNorm / Dual-Source / Exact Split-2)

- **Eligibility Condition**: Blackwell/Rubin `tcgen05` decode GEMV targets with raw+normed dual-source inputs (`[RMSNorm(latent) | act]`, `latent_moe` & `!sm120` & `has_decode`) or split-2 even/odd K-accumulation ordering.
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**13/49** Targets) — Latent MoE decode targets (`kimi_k31` [7], `kimi_k3_vl` [6 decode targets])
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **50.0%** of eligible models / **23.1%** of eligible targets (`kimi_k3_vl` `sm_100` x2 + `sm_107__helix16`)

### Item 2: `nacc` (Multi-Accumulator `j % nacc` Chains Breaking Serial `M128xN8` MMA Dependency)

- **Eligibility Condition**: SM100/103/107 `tcgen05` decode GEMV targets accumulating long-K narrow MMAs in TMEM (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
- **Adopted (Actually Used)**: **1/13** Models (**8/49** Targets) — **8.3%** of eligible models / **18.2%** of eligible targets (`minimax_m3` 8 TP decode targets implement `nacc` in `m3_mx_gemv_kernel.py` / `qkvFrontSm107.cu`, with `NACC=4` in split-4 `qkvFrontSm107` reference and `NACC=1` pinned in served `mx_gemv` configs)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1`, `tp16_moetp4ep4` | Decode `M <= 8` (`k3_decode_gemv`, `k3_ctm_gemv` `TAIL`/`SWIGLU`, `k3_sandwich_tail`) | `k3_decode_gemv_kernel.py` (`split_acc`), `k3_ctm_gemv_kernel.py`, `k3_sandwich_kernel.py` (`acc0 * rsqrt(rms) + acc1`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Decode `M <= 8` (`k3_sandwich_tail`) | `k3_sandwich_kernel.py` (`split_acc = x_tiles < k_tiles`) |
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | Decode `M <= 8..48` (`M128 x N8/16/32/48`, `mxfp8_core` caps `tmem_cols <= 512`) | `m3_mx_gemv_kernel.py` (`acc_cols(nacc)` `j % nacc`), `qkvFrontSm107.cu` (`template <int CL, int NACC, int ROWS>`, split-4 `NACC=4` reference) |
