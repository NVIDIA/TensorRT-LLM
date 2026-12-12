<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Standard & Reusable Ops

## Existing `catalog/moe/` & Engine Standard Ops

| Op / Backend | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `fp4_block_scale_moe_runner` | `catalog/moe/fp4_block_scale_moe_runner.py` | NVFP4-weight / NVFP4-activation MoE runner | `deepseek_v3`, `deepseek_v41`, `glm_moe_dsa`, `minimax_m3`, `qwen4_exp` |
| `mxe4m3_mxe2m1_block_scale_moe_runner` | `catalog/moe/mxe4m3_mxe2m1_block_scale_moe_runner.py` | MXFP4-weight / MXFP8-activation MoE runner | `kimi_k31` (`sm_103`), `kimi_k3_vl` (`sm_100`) |
| `noaux_tc_op` | `catalog/moe/noaux_tc_op.py` | Grouped top-k biased sigmoid expert routing | `kimi_k31`, `glm_moe_dsa` |
| `eplb` | `catalog/moe/eplb.py` | Expert-parallel load-balancer registration & placement | `deepseek_v3` |
| `MEGAMOE_CUTEDSL` | `_torch/moe/` (`TrtllmCutedslMegaMoe`) | Single-pass A2A + FC1 + activation + FC2 + combine | `deepseek_v41/dep`, `kimi_k31` (`mxfp4_dep`, `dep16`), `kimi_k3_vl/dep16`, `glm_moe_dsa/ht`, `minimax_m3_1/dep` |
| `CUTEDSL` grouped MoE | `_torch/moe/` (`gather_grouped_gemm_act_fusion` + `grouped_gemm_finalize`) | Separate CuTe DSL FC1-act and FC2-finalize kernels | `deepseek_v41/dep2`, `kimi_k31`, `kimi_k3_vl`, `glm_moe_dsa`, `qwen4_exp` |

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **Fused Router + Top-K + Quantization (+ `moe_sort`)**: `kimi_k31` (`moe_prologue.py`, `rubin_route_tail.py`, `noaux_tc_mxfp8_quant.py`), `kimi_k3_vl` (`k3_route_quant_ag.py`), `deepseek_v41` (`dsv4_route_nvfp4_quant.py`), `glm_moe_dsa` (`glmNoAuxTcFp4Quant`, `glmMoeFusedRouter`), `minimax_m3` (`m3_router_gemv_fp4.py`, `m3_router_tc.py`), `qwen4_exp` (`moe_front_router_quant__decode.py`).
- **Small-M Persistent Single-Launch MoE (`FC1 + Act + FC2` or Router+Experts)**: `kimi_k31` (`rubin_fc12.py`), `kimi_k3_vl` (`fc12_kernel.py`, `k3_moe_kernel.py`), `minimax_m3` (`m3_moe_engine.py`, `m3_moe16_engine.py`, `local_moe/`), `glm5_next` (`decode_moe.py`), `glm_moe_dsa` (`routed_moe/kernel.py`).
- **Rubin SM107 Dual-Die / uGPU Locality & Tile Claim**: `kimi_k31` (`rubin_die_locality.py`, `rubin_fc12_claim.py`), `kimi_k3_vl` (`die_locality.py`, `fc12.py`), `minimax_m3` (`local_moe/local_plan.py`, `tp4c1/.../expert_shards.py`).
- **Sparse/Selective Output Zeroing before `scatter_add`**: `kimi_k31` (`rubin_moe_zero_rows.py`, `rubin_moe_output_memset.py`), `glm_moe_dsa` (`moe_frontend_zero.py`, `cute_dsl_moe_zero.py`).
