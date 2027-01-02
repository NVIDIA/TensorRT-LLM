<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# TMEM Multi-Accumulator Chains (`split_acc` & `nacc`)

Allocates multiple independent FP32 accumulator slices in Blackwell/Rubin Tensor Memory (`TMEM`) during narrow `tcgen05` decode GEMVs (`M <= 8..48`): `split_acc` opens 2 accumulators so pre-GEMV RMSNorm or split-2 even/odd K-reductions run without pre-GEMV barriers, while `nacc` opens `N` accumulators (`j % nacc`, e.g., `NACC = 4`) to break serial `M128 x N8` MMA dependency chains.

## Eligibility & Adoption Statistics

### Item 1: `split_acc` (2 TMEM Accumulators for Pre-GEMV RMSNorm / Dual-Source / Exact Split-2)

- **Governing Hardware Principle & Dimensions**: Splits `[RMSNorm(x1) | x2]` across 2 TMEM accumulators so `K`-tiles execute without waiting on RMS reduction (`rstd` applied in epilogue), requiring BF16 linear input and fitting TMEM at small `M <= 8`. (*Tracked dimensions*: `M`, `K`, `Input Structure`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin `tcgen05` decode GEMV targets with raw+normed dual-source inputs (`[RMSNorm(latent) | act]`, `latent_moe` & `!sm120` & `has_decode`) or split-2 even/odd K-accumulation ordering.
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**13/49** Targets)
  - *Eligible breakdown*: `kimi_k31` (7), `kimi_k3_vl` (6)
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **50.0%** of eligible models / **23.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 3 (1) | 0 | 0 | 0 | 0 |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 3 (1) | 2 (1) | 0 |

- **Stratified by Architecture**: `SM100`: **2/4** | `SM103`: **0/4** | `SM107`: **1/9** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `kimi_k31` (7) & `kimi_k3_vl` remaining decode targets (3): run separate pre-GEMV `RMSNorm` / `AttnRes` kernel + `rubin_latent_ar_norm` / `rubin_ull_cp_tail` (**10**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Observed only with BF16 linear inputs (norm weight `gamma` folded into `W` at load; scalar `rstd` applied to `acc0` in epilogue); not used after block-scaled activation quantization.

### Item 2: `nacc` (Multi-Accumulator `j % nacc` Chains Breaking Serial `M128xN8` MMA Dependency)

- **Governing Hardware Principle & Dimensions**: Breaks long `K`-loop serial RAW dependencies across narrow `M128xN8` MMAs (`j % nacc` in TMEM <= 512 cols) — relevant when `K` spans many `K32` MMA steps. (*Tracked dimensions*: `M`, `K`, `Arch`)
- **Eligibility Condition**: SM100/103/107 `tcgen05` decode GEMV targets accumulating long-K narrow MMAs in TMEM (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**8/49** Targets) — **8.3%** of eligible models / **18.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 8 (1) | 8 (1) | 5 (1) | 0 | 0 |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 6 (1) | 8 (1) | 8 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **2/21** | `SM107`: **6/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: All other SM100/103/107 decode targets (36): use single TMEM accumulator (`nacc=1`) in `k3_decode_gemv`, `low_m_gemm`, `tgv_gemm`, or `cuBLASLt` (**36**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3/ops/gemm/mxfp8_core.py`: enforces `tmem_cols(ring, nacc, a_tmem, ...) <= 512`; served `mx_gemv/op.py` pins `_NACC = 1` while `qkvFrontSm107.cu` implements `NACC = 4` (`1536` K/CTA) for split-4 reference.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero-Barrier Pre-GEMV Norm (`split_acc`)**: Overlapping raw `acc0` accumulation with parallel `RMSNorm` reduction eliminates a standalone RMSNorm kernel and pre-GEMV barrier, deferring `rstd` multiplication to epilogue.
  - **Instruction-Level Parallelism (`nacc`)**: Cycling `j % nacc` independent TMEM accumulator columns breaks serial RAW dependency chains on long-K `M128xN8` MMAs.
- **Limitations, Resource Costs & Prerequisites**:
  - **Strict TMEM Column Budget (`<= 512` cols)**: Opening 2× (`split_acc`) or 4× (`nacc=4`) FP32 accumulators directly shrinks available `ring` stages, `a_tmem` weight residency, and maximum `M` per pass.
  - **Algebraic & Format Restrictions**: `split_acc` requires BF16 linear homogeneity (cannot follow block-scaled quantization) plus load-time `gamma * W` folding; `nacc > 1` epilogue merge adds final add overhead when `K` is short (`mx_gemv/op.py` pins `_NACC=1`).
- **Composable With**: `split_acc`: `tcgen05 Decode GEMV`, `Sandwich Forward/Backward`, `k3_ctm_gemv` (`M <= 8`, BF16); `nacc`: `m3_mx_gemv_kernel`, `qkvFrontSm107`, `st.async`, `PDL Pre-Wait`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `split_acc` requires BF16 linear homogeneity -> incompatible with upstream block-scaled `Epilogue Pre-Quant` (`MXFP8`/`NVFP4`). `Resource-Budget Contention`: `nacc > 1` and `split_acc` multiply TMEM accumulator columns inside the `512`-col cap, competing directly with `a_tmem`, `ring` stages, and higher `M`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1`, `tp16_moetp4ep4` | Decode `M <= 8` (`k3_decode_gemv`, `k3_ctm_gemv` `TAIL`/`SWIGLU`, `k3_sandwich_tail`) | `k3_decode_gemv_kernel.py` (`split_acc`), `k3_ctm_gemv_kernel.py`, `k3_sandwich_kernel.py` (`acc0 * rsqrt(rms) + acc1`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Decode `M <= 8` (`k3_sandwich_tail`) | `k3_sandwich_kernel.py` (`split_acc = x_tiles < k_tiles`) |
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | Decode `M <= 8..48` (`M128 x N8/16/32/48`, `mxfp8_core` caps `tmem_cols <= 512`) | `m3_mx_gemv_kernel.py` (`acc_cols(nacc)` `j % nacc`), `qkvFrontSm107.cu` (`template <int CL, int NACC, int ROWS>`, split-4 `NACC=4` reference) |
