<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Single-Launch Router + Top-K + Quant + Sort

Eliminates intermediate router-logit and quantized-activation round-trips by combining router/top-k selection, `moe_sort`, and NVFP4/MXFP8 input quantization into one launch (writing directly into MoE/MegaMoE dispatch buckets).

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Eliminates intermediate `[M, E]` logit and `[M, H]` quantized activation HBM writes by fusing sigmoid/bias/top-k, `moe_sort`, and NVFP4/MXFP8 quantization in one launch. (*Tracked dimensions*: `M`, `E (Num Experts)`, `Top-K`, `Quant Precision`)
- **Eligibility Condition**: All MoE models (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**24/49** Targets) — **50.0%** of eligible models / **50.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 23 (6) | 22 (5) | 19 (5) | 8 (4) | 3 (3) |

- **Stratified by Architecture**: `SM100`: **5/12** | `SM103`: **8/22** | `SM107`: **17/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **9/17** | `TP/TEP`: **10/26** | `Helix/Ctx`: **5/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `router_gemm` + `noaux_tc_op` + `fp4_quantize` / `mxfp8_quantize` (`beam`, `deepseek_v3`, `gpt_oss`, `inkling2`, `mistral_large4`, `glm_moe_dsa/tep4+tp8`, `glm5_next`, etc.) (**24**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/dep`: skips router fusion to use zero-copy `router_operand` directly; `glm_moe_dsa/ht`: direct staging runs `M <= 64`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Collapses 4 Memory-Bound Prologue Ops into 1 Kernel**: Eliminates `[M, E]` router logit and `[M, H]` quantized activation HBM writes by computing sigmoid/bias, Top-K, `moe_sort`, and NVFP4/MXFP8 quant in registers/SMEM.
- **Limitations, Resource Costs & Prerequisites**:
  - **SMEM/Register Pressure & Fixed `E` / `Top-K` Templates**: Register-resident sorting ties the kernel to specific `(E, top_k)` shapes (e.g. `256/8` or `896/16`) and can spill once `M` grows large.
- **Composable With**: `Persistent Small-M MoE`, `MEGAMOE_CUTEDSL`, `LINEAR` Activation Scale Contract, `NVFP4 Global Scale Folding`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same routing+quant boundary): `Fused MoE Front` (`moe_front`), `Hoisted Router on o_proj`, `Precision-Tiered Router` + separate `fp4_quantize`/`mxfp8_quantize`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `sm_10x__default` (`mxfp4`/`nvfp4`), `dep16`, `tep8`, `helix8`, `sm_103__dep`, `tep` | `noaux_tc_mxfp8_quant` `M <= 64`; `rubin_route_tail` `1 <= M <= 256` (`_MOE_ROUTE_TAIL_MAX_M=256`); `dep16` `M <= _MOE_ROUTE_MAX_M` | `moe_prologue.py`, `rubin_route_tail.py`, `rubin_route_topk_out.py`, `noaux_tc_mxfp8_quant.py` |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | `k3_route_quant`: decode/small-M (`<= _K3_ROUTE_TAIL_MAX_M=2048` on `tp1`, `M<=16/64` on `sm_107`) | `k3_route_quant_kernel.py`, `k3_route_tail.py`, `k3_route_quant_ag.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Generation DEP `M <= _MOE_MAX_T=8192` | `dsv4_route_nvfp4_quant.py` + `megamoe_stage_inputs.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput`, `low_latency` | `ht`: `M <= 64` direct stage; `ll`: `M <= 24` (`FUSED_ROUTER_MAX_TOKENS`) | `glmNoAuxTcFp4Quant`, `glmMoeFusedRouter` |
| `minimax_m3` | `m3_*` (`sm_103`), `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep2ctx`) | `dep2ctx`: prefill/context; `tp2`: `ROUTE_IDS16` `9..48` (`m31_s1b_fold` `<=448`); `m3_router_gemv_fp4` `M=1`, `m3_router_tc` `9..16`/`48` | `routeStageOp.cpp`, `m31_route_ids16.py`, `m3_router_tc.py`, `m3_router_gemv_fp4.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode `M <= 8` (`_MOE_FRONT_MAX_ROWS=8`) | `moe_front_router_quant__decode.py` (router BF16 logits + `1x128` e4m3 quant) |
