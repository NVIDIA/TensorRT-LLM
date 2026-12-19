<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Tail + Shared + AllReduce + Norm Megakernels & Deferred Top-K Reduce

Folds routed expert Top-K finalize, shared expert addition, TP/EP collective reduction, and next-layer residual + RMSNorm (+ MXFP8 pre-quantization) into single tail megakernels—or defers Top-K combine into the next norm.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Fuses routed Top-K finalize, shared expert addition, collective reduction (`TP` AllReduce / `DEP` deferred reduce), and next-layer RMSNorm (+ pre-quant) into one tail boundary. (*Tracked dimensions*: `M`, `Shared Expert`, `Parallelism (TP vs DEP)`)
- **Eligibility Condition**: MoE models with shared-expert add + collective/norm tail (`moe` & `shared_exp`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**39/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**23/49** Targets) — **62.5%** of eligible models / **59.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 23 (5) | 21 (5) | 9 (3) | 4 (3) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **4/11** | `SM103`: **6/16** | `SM107`: **17/23** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **5/14** | `TP/TEP`: **14/20** | `Helix/Ctx`: **4/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate MoE finalize + `catalog/comm/allreduce` + `RMSNorm` / `mHC` boundary (`deepseek_v3`, `deepseek_v41`, `glm5_next`, `glm_moe_dsa/tep4`, context targets) (**16**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/dep` & `glm_moe_dsa/ht`: defer Top-K sum into the next layer's `fused_add_rmsnorm`; `kimi_k31` ULL tail caps at `M <= 32`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Removes `[M, H]` Post-MoE HBM Passes**: Merging Top-K finalize, shared-expert add, TP AllReduce (or DEP deferred Top-K sum), and next-layer RMSNorm eliminates 2–3 `[M, H]` global passes and launches.
- **Limitations, Resource Costs & Prerequisites**:
  - **Numerical Rounding Sensitivity & Cross-Layer Coupling**: Changing summation order (`(prefix + routed) + shared`) can break bitwise parity unless exact BF16/FP32 ordering is enforced (`rubin_moe_residual`); deferred Top-K couples MoE tail to the next layer's norm.
- **Composable With**: `Persistent Small-M MoE`, `MEGAMOE_CUTEDSL` (`Deferred Top-K`), `Lamport AR`, `Epilogue Pre-Quant` (`spAddNormq`), `AttnRes+AR+Norm`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (post-MoE tail): `aux_stream Shared Expert` (when shared expert runs asynchronously instead of being folded into the tail) and standalone `catalog/comm/allreduce` + `catalog/norm`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (`sm_103` `tp4`/`tp8`, `sm_107` `tp2`/`tp4`/`tp8`), `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | `M = 1..48` (`MC_FINALIZE`, `tp2` `49+` Triton finalize), `tp4` `M <= 8` (`tailGlueOp`) | `m3_mc_finalize_allreduce_norm.py`, `tailGlueSm107.cu`, `s2MoeTailSm107.cu`, `m31_moe_finalize_out.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Generation DEP buckets (`M = 1..128`+) | `megamoe_topk_reduce_tail.py` (defers Top-K reduce into next layer's `fused_add_rmsnorm`) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8`, `sm_103__tep` | `tep8` `M <= 32` (`_ULL_TAIL_MAX_ROWS=32`), `dep16`/`helix8` `M <= pdl_max_m` (`32`), `sm_103__tep` `M <= 8..32` | `rubin_latent_ar_norm.py`, `rubin_attn_res_moe_add_rmsnorm.py`, `latent_moe_tail.py`, `rubin_ull_cp_tail.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `M <= 8` (`k3_moe_tail1`), `M <= 32` (`_LATE_TAIL_MAX_TOKENS=32`) | `k3_latent_reduce.py`, `k3_moe_tail1.py`, `ull/tail.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `sm_107__ht`, `sm_107__ll` | `tp8`: `M <= 16`; `ht`: deferred buckets `(64, 128, 192)`; `ll`: `M <= 8` | `post_moe_hop`, `topk_reduce_add_rmsnorm.py`, `intra_node_moe_finalize.py`, `mnnvl_moe_finalize_hop.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Decode/MTP MoE combine (`<= _MTP_MOE_MAX_ROWS=8192`) | `fused_sigmoid_gate_mul_add.py`, `mtp_moe_combine_inject__decode.py` |
