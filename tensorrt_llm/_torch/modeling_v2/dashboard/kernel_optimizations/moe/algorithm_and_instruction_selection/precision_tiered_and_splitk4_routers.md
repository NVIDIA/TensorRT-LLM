<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Precision-Tiered, Exact-Match & Split-K4 Router GEMMs

Dispatches MoE routing GEMMs across precision and parallelism tiers (`M=1` FP32 CUDA-core GEMV, SIMT, TF32 tensor-core, split-K4 FP32 partials, or kernel-internal sigmoid) matched to batch size `M`.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Adapts router precision & parallelism to `M` and `E`: FP32 CUDA-core GEMV (`M=1..16`), TF32 TC (`M=2..48`), and Split-K4 FP32 partials (`M=65..8192`). (*Tracked dimensions*: `M`, `E (Num Experts)`, `Arch`)
- **Eligibility Condition**: All MoE models (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**17/49** Targets) — **41.7%** of eligible models / **35.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 17 (5) | 17 (5) | 14 (5) | 4 (2) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **5/22** | `SM107`: **12/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **2/17** | `TP/TEP`: **10/26** | `Helix/Ctx`: **5/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard `F.linear` / `cublas_mm` BF16 router or folded inside `moe_front` / `tp4c1` hoisted `o_proj` (**31**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `kimi_k31` (`_MOE_ROUTER_EXACT_MAX_M=16`): uses bit-exact FP32 router after KDA layers at `M <= 16` before switching to `router_first` (`<= 64` / `97..256`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Precision & Parallelism Matched to `(M, E)`**: Tiny `E <= 512` routers at `M <= 16` avoid MMA padding via FP32 CUDA-core GEMVs (preserving bit-exact tie-breaking), TF32 TC accelerates `M=17..48`, and Split-K4 saturates SMs in `65..8192`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Bucket Maintenance & Strict Alignment**: Requires explicit `M` thresholds per `(N=E, K=H)` and Split-K reduction buffers; exact FP32 CUDA-core paths lose throughput once `M > 16..32`.
- **Composable With**: `st.async` (`rubin_router_exact`), `Persistent Small-M MoE`, `Selective Output Zeroing`, `aux_stream Shared Expert` (`corun_band` `33..64`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same routing step): `Fused Router+TopK+Quant+Sort`, `Hoisted Router on o_proj` (`tp4c1`), `Fused MoE Front` (`moe_front`), stock `cublas_mm` + `noaux_tc_op`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (`sm_103` `tp4`/`tp8`) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | `M = 1` (`ROUTER_GEMV` FP32), `M = 9..16` (or `9..48` when `ROUTER48`, `ROUTER_TC_GEN` TF32), `M >= 1` (`router_bf16_split`) | `m3_router_gemv.py`, `m3_router_tc.py` / `m31_router_tc.py`, `router_bf16_split.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `M <= 5` (`SIMT_MAX_ROWS=5`), `M = 1..64` (TC router), `M = 65..8192` (`split-K4` FP32 partials) | `cute_dsl_moe_router.py`, `moe_decode_router_partials.py`, `moe_prefill_router_partials.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | `M <= 32` (`router_gemm.py`), `M <= 24` (`FUSED_ROUTER_MAX_TOKENS`) | `router_gemm.py`, `glmMoeFusedRouter` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | `M <= 16` (`_MOE_ROUTER_EXACT_MAX_M=16` after KDA; bit-exact FP32), `M <= 64` / `97..256` (`router_first`) | `rubin_router_exact.py`, `rubin_router_logits.py` |
| `kimi_k3_vl` | `sm_107` (`tp1`, `dep16`, `helix8*`, `helix16`) | `M <= 16` (`k3_router_exact`) & `M <= 64` (`_K3_ROUTER_FIRST_MAX_M=64`) | `k3_router_exact.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4` all `M` (kernel-internal sigmoid+bias+top-8); `nvfp4_tp4` `T <= 32` (`kMoeRouteInMaxTokens`) / `17..64` (`moe_hist`) | `fp8_block_scale_moe_runner.py`, `csrc/kernels/moe_route.cuh` |
