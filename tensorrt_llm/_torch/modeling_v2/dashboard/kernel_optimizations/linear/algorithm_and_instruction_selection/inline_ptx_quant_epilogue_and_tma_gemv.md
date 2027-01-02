<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Inline PTX Quantization Epilogues, TMA GEMV & CUDA-Core FMA Mixers

Applies instruction-level optimizations inside linear kernels: inline PTX NVFP4/MXFP8 packing, custom C++ TMA/pipelined GEMVs, FP32 CUDA-core FMA for narrow mixers, and C++ SwiGLU-OAI launches.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Inline PTX bit-packing (`E2M1`/`E4M3`), custom C++ TMA/pipelined GEMV at `M <= 8`, and CUDA-core FP32 FMAs when inner/output `N=4` (`mhc_gemm_sqrsum`) is far narrower than tensor-core tiles. (*Tracked dimensions*: `M`, `N`, `Arch`)
- **Eligibility Condition**: SM100/103/107 Blackwell/Rubin targets with low-M decode linear/quantized projections (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**16/49** Targets) — **33.3%** of eligible models / **33.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 16 (4) | 15 (4) | 2 (2) | 2 (2) | 1 (1) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 9 (3) | 15 (4) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **4/12** | `SM103`: **2/22** | `SM107`: **12/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Remaining Blackwell/Rubin targets (32): use Triton/CuTe DSL or `catalog/quantization` instead of hand-written inline PTX / C++ TMA GEMV (**32**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm5_next/nvfp4_tp4`: `gemv_tma` `o_proj` active only `<= 4` (`kOprojTmaMaxTokens=4`), `gemv_pipe` `5..8`, `vc_head <= 7`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Exact PTX Instruction Efficiency & FMA Narrow-N Fit**: Inline PTX (`cvt.rn.satfinite`, `rcp.approx.ftz`, `ex2.approx`) removes compiler fast-math/conversion overhead, while FP32 CUDA-core FMAs match `N=4` mixers (`mhc_gemm_sqrsum`) far better than padded Tensor Core tiles.
  - **C++ TMA Pipeline Dispatch**: Custom `.cu` TMA GEMVs cut Python/Triton launch jitter at `M <= 8`.
- **Limitations, Resource Costs & Prerequisites**:
  - **High Maintenance & Arch Coupling**: Hand-tuned inline PTX and `.cu` kernels tie tightly to specific SASS/PTX semantics (`sm_100`/`103`/`107`) and exact row limits (`kOprojTmaMaxTokens=4`, `vc_head <= 7`).
  - **N-Tile & Precision Boundaries**: Narrow-N CUDA-core paths saturate only tiny `N`, and inline PTX quantization requires matching upstream rounding conventions bit-for-bit.
- **Composable With**: `Epilogue Pre-Quant` (`_nvfp4_triton`, `rubin_mxfp8_epilogue`), `Runtime Activation Swizzle` (`128x4`/`R128c4`), `AR_PUSH` (`gemv_tma.cu`), `PDL Pre-Wait`, `mHC Sinkhorn` (`mhc_gemm_sqrsum`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `W4A16/W8A16` (skips quant), standard `catalog/quantization` post-pass, `cuBLASLt` fallback above `M > 8..32`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Decode/verify rows (`M <= 32`/`224`) | `rubin_fp8w_lowm_mxfp8.py`, `rubin_latent_fp8_gemm.py` (inline PTX FP8/NVFP4 conversion) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__*`, `kimi_k3_mxfp4__sm_100__*` | Decode `M <= 16` | `k3_latent_fp8_gemm.py` (inline PTX NVFP4 epilogue) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `gemv_stream` `M <= 4`; `gemv_tma` `o_proj` `M <= 4`; `gemv_pipe` `M = 5..8` (`MmtpEhTma <= 8`, `vc_head <= 7`) | `csrc/kernels/gemv_tma.cu`, `gemv_pre.cu`, `fp4_umma.cuh`, `nvfp4_gemm.cu` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | All mHC mixer steps (`[T, 4]` inner dims) | `mhc_gemm_sqrsum.py` (FP32 CUDA-core FMA + sum-of-squares) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Dense SwiGLU-OAI `M = 17..32` (`SWQ_CPP_ROWS` / `M <= 16` in `tp8`), router half-row TF32 | `m31_dense_swiglu.py`, `native_swiglu.py`, `router_half_pin.py` |
