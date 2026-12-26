<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Intra-Cluster `st.async.shared::cluster` + `mapa.shared::cluster` DSMEM Mailbox Exchange

Uses inline PTX `mapa.shared::cluster.u32` and `st.async.shared::cluster.mbarrier::complete_tx::bytes` to push split-K partial sums, packed head rows, attention LSE/O tiles, router top-k vectors, or RMS statistics directly into peer CTAs' shared-memory mailboxes inside a CTA cluster—bypassing HBM round-trips and avoiding full `barrier.cluster` stalls.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Pushes split-K / attention / router / RMS partials directly into cluster peer SMEM via `st.async` + `mbarrier.complete_tx` without HBM round-trips or `barrier.cluster` stalls. (*Tracked dimensions*: `M` (SMEM Capacity), `Cluster Split`, `Arch`)
- **Eligibility Condition**: SM100/103/107 Blackwell/Rubin targets executing multi-CTA cluster kernels (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**13/49** Targets) — **33.3%** of eligible models / **27.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 12 (3) | 11 (3) | 6 (2) | 1 (1) | 0 |

- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **4/22** | `SM107`: **9/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard DSMEM store + `barrier.cluster` or HBM split-K reduction (**35**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Consumers must use `mbarrier.test_wait` polling (acquire at cluster scope) rather than `try_wait`, which can wake late on remote `st.async` completion.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero HBM Transit & No Full-Cluster Barrier**: `st.async.shared::cluster` + `mbarrier.complete_tx` transfers SMEM partials directly between cluster CTAs while producer warps continue immediately without `barrier.cluster` stalls.
- **Limitations, Resource Costs & Prerequisites**:
  - **Cluster Scope Ordering & SMEM Mailbox Footprint**: Requires `mapa.shared::cluster`, cluster-scope `mbarrier.test_wait` polling (never `try_wait`), and SMEM mailbox reservations that reduce max `M` per CTA (`!sm120`).
- **Composable With**: `tcgen05 Decode GEMV` (`m3_mx_gemv`, `k3_ctm_gemv`), `Sandwich GEMV` (`k3_sandwich`, `qkvFrontSm107`), `16-CTA Sparse Decode`, `Exact FP32 Router` (`rubin_router_exact`), `mid_rows_mm`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `SM120` (no cluster DSMEM), standard `barrier.cluster` or HBM split-K reduction. `Resource-Budget Contention`: SMEM mailbox size shrinks available `M` per CTA.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | Decode GEMV `M <= 48` (`_ST_ASYNC=True`), `qkv_front` `M <= 8`, MC AR (`M <= 48`), LC2 sparse decode (`tp2`/`tp8`) | `m3_mx_gemv_kernel.py` (`_st_async_v4`), `qkvFrontSm107.cu`, `sm107McAllreduceNorm.cu`, `sm107Tp2SparseDecodeLc2.cu` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4`, `sm_107__helix16` | Decode `M <= 8` (`k3_ctm_gemv` split-K, `k3_sandwich` snapshot stats/sum/squares) | `k3_ctm_gemv_kernel.py`, `k3_sandwich_kernel.py` (`mbarrier.test_wait` polling without cluster barrier) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `nvfp4__sm_107__tep8` | Exact FP32 router `M <= 16` (`rubin_router_exact`), `runner_sort` | `rubin_router_exact.py` (`_st_async_v4_f32`), `runner_sort.py` (`_st_async_b32`) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Mid-row GEMM (`mid_rows_mm`), HC decode TC (`qwen4_exp_hc_decode_rows_tc`) | `mid_rows_mm.py` (`_st_async_v4f`), `qwen4_exp_hc_decode_rows_tc.py` (`_st_async_v4`, `_st_async_f32`) |
