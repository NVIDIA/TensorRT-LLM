<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Standard Ops & Consolidation Candidates

Uses the [MoE Dashboard](README.md) to separate `moe/` optimizations into existing `catalog/` / engine ops, high-ROI **Standalone `OpWrapper`** candidates, and model/topology-coupled paths kept outside `catalog/`.

## 1. Existing `catalog/moe/` & Engine Standard Ops

| Op / Backend | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `fp4_block_scale_moe_runner` | `catalog/moe/fp4_block_scale_moe_runner.py` | NVFP4-weight / NVFP4-activation MoE runner | `deepseek_v3`, `deepseek_v41`, `glm_moe_dsa`, `minimax_m3`, `qwen4_exp` |
| `mxe4m3_mxe2m1_block_scale_moe_runner` | `catalog/moe/mxe4m3_mxe2m1_block_scale_moe_runner.py` | MXFP4-weight / MXFP8-activation MoE runner | `kimi_k31` (`sm_103`), `kimi_k3_vl` (`sm_100`) |
| `noaux_tc_op` | `catalog/moe/noaux_tc_op.py` | Grouped top-k biased sigmoid expert routing | `kimi_k31`, `glm_moe_dsa` |
| `eplb` | `catalog/moe/eplb.py` | Expert-parallel load-balancer registration & placement | `deepseek_v3` |
| `MEGAMOE_CUTEDSL` | `_torch/moe/` (`TrtllmCutedslMegaMoe`) | Single-pass A2A + FC1 + activation + FC2 + combine | `deepseek_v41/dep`, `kimi_k31` (`mxfp4_dep`, `dep16`), `kimi_k3_vl/dep16`, `glm_moe_dsa/ht`, `minimax_m3_1/dep` |
| `CUTEDSL` grouped MoE | `_torch/moe/` (`gather_grouped_gemm_act_fusion` + `grouped_gemm_finalize`) | Separate CuTe DSL FC1-act and FC2-finalize kernels | `deepseek_v41/dep2`, `kimi_k31`, `kimi_k3_vl`, `glm_moe_dsa`, `qwen4_exp` |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

| Proposed `catalog/` Op | Target Spectrum (`M`, `Parallelism`, `Arch`) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/moe/fp8_block_scale_moe_runner` | `M = 1..>512`, `torch.ops.trtllm.fp8_block_scale_moe_runner` (already compiled in engine) | `glm5_next`, `qwen4_exp` | `glm5_next` (`fp8_tp4`), `qwen4_exp` (`fp8`/`nvfp4`) |
| `catalog/moe/moe_routing` | `M = 1..>512`, `renorm_moe_routing_op` & `default_moe_routing_op` | `mistral_large4`, `qwen4_exp` | `mistral_large4` (6), `qwen4_exp` (2) |
| `catalog/moe/fused_router_topk_quant` | `M = 1..256+`, NVFP4/MXFP8/FP8 (`sigmoid+bias+top-k+sort+quant`) | **23/48** Targets (**6** Models) | `kimi_k31` (`moe_prologue`, `rubin_route_tail`, `noaux_tc_mxfp8_quant`), `kimi_k3_vl` (`k3_route_quant`), `deepseek_v41` (`dsv4_route_nvfp4_quant`), `glm_moe_dsa` (`glmNoAuxTcFp4Quant`), `minimax_m3` (`m3_router_tc`/`gemv_fp4`), `qwen4_exp` (`moe_front_router_quant`) |
| `catalog/moe/small_m_persistent_fc12_moe` | `M <= 8..64`, SM100/103/107 persistent single-launch `FC1+Act+FC2` | **24/44** Targets (**6** Models) | `kimi_k31` (`rubin_fc12`), `kimi_k3_vl` (`fc12_kernel`, `k3_moe_kernel`), `minimax_m3` (`m3_moe_engine`, `m3_moe16_engine`), `glm5_next` (`decode_moe`), `glm_moe_dsa` (`routed_moe`), `qwen4_exp` (`moe_tpb_decode`) |
| `catalog/moe/rubin_dual_die_expert_sharding` | `SM107` dual-die alternating/split-N placement & tile claim | **9/25** SM107 Targets (**3** Models) | `kimi_k31` (`rubin_die_locality`, `rubin_fc12_claim`), `kimi_k3_vl` (`die_locality`, `fc12`), `minimax_m3` (`local_moe`, `tp4c1/expert_shards`) |
| `catalog/moe/selective_moe_zero_rows` | Active-row zeroing prior to `scatter_add` (`M = 1..8192`) | **4/48** Targets (**2** Models) | `kimi_k31` (`rubin_moe_zero_rows`, `rubin_moe_output_memset`), `glm_moe_dsa` (`moe_frontend_zero`, `cute_dsl_moe_zero`) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

- **Architecture / Topology-Bound Fusions**: `moe_front` (8/14 Latent MoE targets), `tp4c1` `o_proj`-hoisted router (`TP4WC_HOIST_ROWS=8`), `Green Context 184/28 SM` split (`minimax_m3_1/dep` `65..128` rows), `Deferred Top-K Reduce`, `pad_mask` CUDA graph padding skip, `megamoe_shared_expert` tile packing, and static MegaMoE EPLB slot rewrites.
