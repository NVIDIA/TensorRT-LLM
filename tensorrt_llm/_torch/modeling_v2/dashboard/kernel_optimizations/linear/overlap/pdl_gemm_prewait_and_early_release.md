<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL Pre-Wait Weight Streaming & Early Release

Launches dependent linear GEMMs/GEMVs ahead of upstream norm/quant completion (`use_pdl=True`), streaming weights into registers/SMEM before `griddepcontrol.wait()`, or fires `launch_dependents()` early.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Hides `N x K` weight TMA latency behind upstream kernels via `griddepcontrol.wait()` when weight load dominates (small `M`), or releases TMEM permit early at mid `M` (`17..256`). (*Tracked dimensions*: `M`, `K` (Weight Bytes), `Arch`)
- **Eligibility Condition**: All targets on PDL-capable GPUs (`sm_100`/`103`/`107`/`120`).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **8/13** Models (**29/49** Targets) — **61.5%** of eligible models / **59.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 29 (8) | 28 (8) | 18 (5) | 1 (1) | 1 (1) |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 13 (2) | 28 (7) | 29 (8) |

- **Stratified by Architecture**: `SM100`: **6/12** | `SM103`: **8/22** | `SM107`: **20/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Remaining targets (20): delegate linear ops to stock `cuBLASLt` / `modules/linear.Linear` without custom PDL wrappers or run non-PDL context paths (**20**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen4_exp/mid_rows_mm.py` (`17..256`): releases TMEM allocation permit immediately after allocation so two CTAs of consecutive GEMMs co-reside on an SM and overlap weight prefetch.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Cold Weight Load Latency**: Launching weights via TMA (`EVICT_FIRST`) prior to `griddepcontrol.wait()` overlaps static weight fetches with the tail of the upstream norm/quant kernel.
  - **Co-Resident SM Overlap (`mid_rows_mm`)**: Releasing TMEM allocation permits early lets two consecutive GEMM CTAs co-reside on an SM and overlap weight prefetch.
- **Limitations, Resource Costs & Prerequisites**:
  - **L2 / Memory Port Contention**: Pre-waiting weights too aggressively (`M` too large or `split` high) can evict active upstream working sets from L2 or starve concurrent kernels.
  - **Strict PDL Release Ordering Risks**: Early `launch_dependents()` before `"output_safe"` (especially with collectives/Lamport) risks reading stale buffers or cross-rank deadlocks.
- **Composable With**: All low/mid-`M` `GEMV`, `Marlin`, `BF16 Split-K/TGV`, `Swap-AB`, `mid_rows_mm`, `L2 Weight Prefetch`, and `Epilogue Pre-Quant` chains
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: Aggressive weight pre-wait at larger `M` can evict active upstream L2 lines; with `AR_PUSH`/Lamport, releasing at `"entry"` conflicts with collective safety (`"output_safe"` required).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Decode/low-M GEMVs (`M <= 4` BF16, `M <= 8` NVFP4, `M <= 16` FP8) when `TRTLLM_ENABLE_PDL` is on | `bf16_gemv_pdl.py`, `fp8_gemv.py`, `nvfp4_gemv.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `W4A4` (`M > 32`/`64`, `LM_HEAD >= 56`) & `marlin` (`M <= 32`/`64`) when `TRTLLM_ENABLE_PDL` is on | `nvfp4_gemm_sm120.py`, `marlin_nvfp4_w4a16.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64` (`cute_dsl_projection_mxf8_decode`, `_swapped_dense_gemm_pdl_chain`) | Swapped dense & MXF8 decode projections |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | Decode `_CHOICES` (`M <= 32`) in `fp8_tp4`; `T <= 4` early trigger (`step.cpp`) in `nvfp4_tp4` | `low_m_bf16_gemm.py` + `csrc/kernels/pdl.cuh` |
| `kimi_k31` | `dep16`, `tep8`, `helix8`, `sm_103__tep` | `M <= pdl_max_m` (`32`) & low-M decode plans | `rubin_mxfp8_gemm.py`, `low_m_gemm.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (5) targets | Decode `M <= 64` / `_Q_FUSED_MAX_TOKENS=16` | `k3_fp8w_lowm_gemm.py`, `ull/splitk.py` (`USE_PDL=True`) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | Decode `M <= 64` (`_fused_fp8_quant_gemv`) | CuTe DSL fused quant+GEMV with PDL |
| `minimax_m3` | All 6 `m3_1_flash_*` & 5 `m3_*` targets | Decode `M <= 48` / `<= 32` (`m31_dense_swiglu` early release) | `m31_dense_swiglu.py`, `m3_mx_gemv_kernel.py` |
