<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# TGV 2-CTA Teardown & Cluster Split-K BF16 GEMMs

Replaces cuBLAS at small decode/verify row counts with Blackwell CuTe DSL TGV (pair-synchronized 2-CTA teardown) or in-kernel cluster split-K BF16 GEMMs.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Low arithmetic intensity at small `M` + CTA starvation at narrow/standard `N` + cluster `K`-split parallel reduction (`cta_group::2` DSMEM operand sharing). (*Tracked dimensions*: `M`, `N`, `K`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin targets with BF16 decode/verify linear projections (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**22/49** Targets) — **50.0%** of eligible models / **45.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 22 (6) | 16 (6) | 13 (4) | 1 (1) | 0 |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 8 (2) | 22 (6) | 21 (6) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 12 (4) | 22 (6) | 10 (3) |

- **Stratified by Architecture**: `SM100`: **4/12** | `SM103`: **7/22** | `SM107`: **14/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Dense projections quantized to MXFP8 / Block-FP8 / NVFP4 (`tcgen05` GEMV / Swap-AB / `W4A16`) (**18**); Stock `cuBLAS` / `_torch/modules/linear` BF16 path (`beam`, `deepseek_v3`, `gpt_oss`, `glm5_next` defaults, etc.) (**8**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `kimi_k31/low_m_plans.py`: non-monotonic switching observed on GB300 (`WQ_B` uses TGV 2-CTA at `M<=8`, cuBLAS at `M=16`, TGV 2-CTA again at `M=32`); `7168x384` TEP16 runs faster standalone in TGV but slower behind a PDL producer than cuBLAS.
  - `kimi_k31/tgv_gemm.py`: 2-CTA `tcgen05.dealloc.cta_group::2` requires pair cluster-barrier synchronization before and after dealloc to avoid `cluster target block not present` SM CGA faults.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Higher SM Occupancy & HBM Bandwidth Parallelism**: Splitting `K` across a CTA cluster multiplies active CTAs when small `M` and narrow/standard `N` otherwise under-fill Blackwell/Rubin SMs.
  - **2-CTA DSMEM Operand Sharing (`cta_group::2`)**: Halves per-CTA weight/SMEM pressure across paired CTAs and raises TMA efficiency; `chunked_tgv` fixes accumulator reduction order for exact split-K parity.
- **Limitations, Resource Costs & Prerequisites**:
  - **Cluster Reduction & Teardown Overhead**: `split_k > 1` adds DSMEM/mailbox reduction latency and requires pre/post `tcgen05.dealloc.cta_group::2` pair-barrier sync (`tgv_gemm.py`), slowing down once `M` exceeds ~`32..64`.
  - **Hardware & Non-Monotonic Constraints**: Blackwell/Rubin SM100/103/107 only (`!sm120`); cold-L2 + producer PDL interactions cause non-monotonic `(M, N, K)` crossovers vs. `cuBLAS` (`low_m_plans.py`).
- **Composable With**: `PDL Pre-Wait`, `Multi-Proj Packing & Weight L2 Prefetch`, `Direct Peer AR_PUSH` (rank-0 DSMEM reduce), `st.async` DSMEM partial push, `gate|up + SiTU` epilogue (`splitk_situ`), `TMEM Weight Staging` (`splitk_tmem`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same BF16 GEMM call): `tcgen05 Block-Scaled GEMV` / `Swap-AB MXFP8`, `W4A16/W8A16 GEMV & Marlin`, `Dense Persistent CuTe DSL / cuBLASLt`. `Resource-Budget Contention`: `split_k > 1` + `AR_PUSH` (`split <= 4` limit in `mx_gemv`; rank-0 DSMEM reduce in `bf16_ar_push_gemm`), `2-CTA` teardown vs. narrow `M` concurrency.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep` | `M = 1..32` (`tep32`/`tep16`/`tep8` measured `low_m_plans.py`), `M = 1..224` (`dep16` measured tables per `(N, K)`) | `low_m_gemm.py` (`direct`, `splitk`, `splitkc`, `tgv`, `tgvchunk`) |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | `M = 1..32` (`_CHOICES` direct `M<=12` and split-K `M<=32` across KDA/MLA/LM-head shapes) | `ops/gemm/low_m_bf16_gemm.py` |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm103`/`sm107`) | Target BF16 low-M (`M<=48` on `sm_103`); Drafter BF16 (`DRAFT_LOWM_MAX_ROWS=4`, `tp8` `drafter_down_splitk` 7 draft rows) | `m3_lowm_splitk.py`, `m3_draft_lowm.py`, `drafter_down_splitk.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_107__ht`, `sm_107__ll` | `M <= 64` (`WIDE_MAX_M=64`, `BMM_MAX_M=64`) | `tgv_gemm_dsl.py`, `splitk.py`, `_low_m_splitk.py`, `low_m_gemm.py` |
| `kimi_k3_vl` | `sm_100` (2 targets) & `sm_107` (5 targets) | `B <= 32` (`splitk_tmem`) & `B = 64` (`splitk_tmem64`), `M <= 8` (`k3_decode_gemv`) | `low_m_bf16_splitk.py`, `ull/splitk.py`, `k3_decode_gemv_kernel.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | `M <= 4` (`bf16_gemv_pdl`) & decode shapes via `(M, N, K)` dispatch | `bf16_gemv_pdl.py`, `low_m_bf16_mm.py` |
