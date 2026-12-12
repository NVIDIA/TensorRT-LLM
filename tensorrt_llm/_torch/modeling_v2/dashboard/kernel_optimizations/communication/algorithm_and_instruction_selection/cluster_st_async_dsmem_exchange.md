<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Intra-Cluster `st.async.shared::cluster` + `mapa.shared::cluster` DSMEM Mailbox Exchange

Uses inline PTX `mapa.shared::cluster.u32` and `st.async.shared::cluster.mbarrier::complete_tx::bytes` to push split-K partial sums, packed head rows, attention LSE/O tiles, router top-k vectors, or RMS statistics directly into peer CTAs' shared-memory mailboxes inside a CTA cluster—bypassing HBM round-trips and avoiding full `barrier.cluster` stalls.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: SM100/103/107 Blackwell/Rubin targets executing multi-CTA cluster kernels (split-K GEMV/attention, multi-CTA router/HC/AttnRes reductions) (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
- **Adopted (Actually Used)**: **4/13** Models (**13/49** Targets) — **33.3%** of eligible models / **27.1%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | Decode GEMV `M <= 48` (`_ST_ASYNC=True`), `qkv_front` `M <= 8`, MC AR (`M <= 48`), LC2 sparse decode (`tp2`/`tp8`) | `m3_mx_gemv_kernel.py` (`_st_async_v4`), `qkvFrontSm107.cu`, `sm107McAllreduceNorm.cu`, `sm107Tp2SparseDecodeLc2.cu` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4`, `sm_107__helix16` | Decode `M <= 8` (`k3_ctm_gemv` split-K, `k3_sandwich` snapshot stats/sum/squares) | `k3_ctm_gemv_kernel.py`, `k3_sandwich_kernel.py` (`mbarrier.test_wait` polling without cluster barrier) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `nvfp4__sm_107__tep8` | Exact FP32 router `M <= 16` (`rubin_router_exact`), `runner_sort` | `rubin_router_exact.py` (`_st_async_v4_f32`), `runner_sort.py` (`_st_async_b32`) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Mid-row GEMM (`mid_rows_mm`), HC decode TC (`qwen4_exp_hc_decode_rows_tc`) | `mid_rows_mm.py` (`_st_async_v4f`), `qwen4_exp_hc_decode_rows_tc.py` (`_st_async_v4`, `_st_async_f32`) |
