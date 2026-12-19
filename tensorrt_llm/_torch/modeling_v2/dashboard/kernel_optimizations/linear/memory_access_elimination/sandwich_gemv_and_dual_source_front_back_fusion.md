<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Sandwich & Front/Back Boundary-Eating GEMVs (`RMSNorm`/`x+x2`/`SLOT` -> GEMV -> `RoPE+Quant`/`Lamport`/`x_slab`)

Absorbs upstream and downstream memory-bound stages directly into low-M `tcgen05` decode GEMVs: eating pre-GEMV `RMSNorm`, dual-source inputs (`x + x2` or `[tma_x | tma_x2]`), or `m3_prequant.SLOT` at the front, and eating `QK-RMSNorm + RoPE + FP8/NVFP4 KV store`, multicast `Lamport` `AR_PUSH`, 3-buffer `x_slab` ring publication, or `AttnRes` collective updates at the back.

## Eligibility & Adoption Statistics

### Item 1: Forward Boundary Eating (Pre-GEMV `RMSNorm` / Dual-Source `x + x2` / `tma_x + tma_x2` / `SLOT`)

- **Governing Hardware Principle & Dimensions**: Holds small-`M` `[M, K]` raw/dual-source activations in SMEM/SLOT across `RMSNorm` + GEMV (`Short-K <= 768` fits resident SMEM; `Long-K` splits across cluster / Lamport slots). (*Tracked dimensions*: `M`, `K`, `Input Precision`, `Arch`)
- **Eligibility Condition**: SM100/103/107 decode targets with residual+norm or dual-source boundaries feeding narrow projections (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**11/49** Targets) — **16.7%** of eligible models / **25.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (2) | 8 (1) | 5 (1) | 0 | 0 |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 9 (2) | 10 (2) | 8 (1) |

- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **2/21** | `SM107`: **7/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate upstream Norm/Quant kernel + standard GEMV (`glm_moe_dsa/ll` also folds `q_a RMSNorm` in `q_b_fp8_rope.py`) (**33**)

### Item 2: Backward Boundary Eating (`RoPE+Quant` Producer / `Lamport` / `x_slab` / `AttnRes` Sandwich)

- **Governing Hardware Principle & Dimensions**: Eats downstream `RoPE+Quant+KV` or multicast `AllReduce+AttnRes/RMSNorm` (`O(M * TP)` push + SMEM state) directly in GEMV epilogue at `M <= 8..32`. (*Tracked dimensions*: `M`, `K`, `Topology (Attn-TP>1 / Helix)`, `Arch`)
- **Eligibility Condition**: Multi-rank decode targets where QKV/o_proj/tail GEMVs feed KV cache writes or collective all-reduce/residual updates (`has_decode` & `multi_rank` & `!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**19/49** Targets) — **41.7%** of eligible models / **43.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 19 (5) | 10 (3) | 5 (1) | 0 | 0 |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 12 (3) | 13 (4) | 8 (1) |

- **Stratified by Architecture**: `SM100`: **3/12** | `SM103`: **5/21** | `SM107`: **12/23** | `SM120`: **0/0**
- **Stratified by Topology**: `Attn-TP>1`: **15/32** | `Attn-DP/DEP`: **0/8** | `Helix/Other`: **4/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `GEMV/GEMM` + trailing `Producer / AllReduce+Norm` launch (**25**)
- **Observed Hardware Constraints & Measured Caveats**:
  - All observed end-to-end sandwich kernels (`k3_sandwich`, `qkvFrontSm107`, `PR_ON`) cap at `M <= 8` (`SANDWICH_MAX_TOKENS=8` / `split=8`) so activation rows fit SMEM alongside producer state.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Multi-Stage Kernel Consolidation**: Collapses 2–5 sequential memory-bound kernels (`AR+Norm+Quant` + `GEMV` + `RoPE+KV`/`Lamport`/`x_slab`) into a single CTA lifetime, keeping tiny `[M, K]` activations inside SMEM/TMEM.
- **Limitations, Resource Costs & Prerequisites**:
  - **Severe SMEM/Register Cap & Rigid Model Coupling**: Activation + producer/Lamport state in SMEM limits batch size strictly (`M <= 8..32`), lowers occupancy, and tightly binds kernel code to specific Attention head layouts, `x_slab` rings, or dual-source structures.
- **Composable With**: `TMEM split_acc` (`k3_sandwich_tail`), `st.async` (`k3_sandwich`, `qkvFrontSm107`), `nacc`, `AR_PUSH` (`PR_ON` / `x_slab`), `m3_prequant.SLOT`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same pipeline slice): standalone `Add+RMSNorm+Quant`, `Two-Shot AllReduce`, `Large-M Persistent / Swap-AB GEMM`. `Resource-Budget Contention`: holding norm/Lamport/producer state in SMEM/TMEM strictly caps `M <= 8..32`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `sm_100` (`moetp16ep1`, `moetp4ep4`), `sm_107__helix16` | Decode `M <= 8` (`SANDWICH_MAX_TOKENS=8`, `k3_decode_gemv`/`ctm_gemv` `<= 8`) | `k3_sandwich_kernel.py` (`k3_sandwich_oproj`, `k3_sandwich_tail`, `k3_sandwich_plain`, 3-buf `x_slab` Lamport slab), `k3_decode_gemv_kernel.py`, `k3_ctm_gemv_kernel.py` |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_103`/`107` TP) | `qkv_front` / `PR_ON` `M <= 8` (`split=8`); `ar_mode=2` `M <= 8..32`; `x2` boundary `M <= 48` | `qkvFrontSm107.cu`, `m3_mx_gemv_kernel.py` (`PR_ON`, `PO_EARLY_PARITY \| PO_VEC16`), `m3_mc_allreduce_norm.py` (`x + x2`), `m3_prequant.SLOT` |
| `kimi_k31` | `sm_103__tep`, `sm_107__tep8`, `helix8` | Decode `M <= 32` (`pdl_max_m`) | `bf16_ar_push_gemm.py`, `oproj_allreduce_push.py` (GEMM -> Lamport + AttnRes) |
| `glm_moe_dsa` / `glm5_next` | `glm_moe_dsa` (`sm_103__tp8`, `sm_107__ll`), `glm5_next` (`nvfp4_tp4`) | `tp8` (`<=16`), `ll` (`<=8`), `nvfp4_tp4` (`T <= 4`) | `o_proj_publish.py`, `csrc/kernels/gemv_tma.cu` (`kArPushLevel=2`) |
