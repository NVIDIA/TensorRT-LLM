<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Overlap

## Inter-Kernel & SM-Resource Overlap

- **Routed vs. Shared Expert Stream Overlap (`aux_stream`)**:
  - `deepseek_v3`, `deepseek_v41`, `glm5_next` (`sm_100__default*`), `glm_moe_dsa`, `kimi_k31`, `kimi_k3_vl` (`fork_join`), `mistral_large4` (`dep`, `sm_107__tp`), `minimax_m3`: run shared expert MLP concurrently with routed expert dispatch/GEMMs on `aux_stream`.
- **Green Context 184 / 28 SM Hard Partition + Co-Run Band**:
  - `minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep` (`ops/green_partition.py`, `se_side.py`, `corun_band.py`): on 212-SM Rubin GPUs, reserves 184 SMs for persistent MegaMoE and 28 SMs for the side-stream shared expert (65–128-row band), while serializing the 33–64-row band so router+quant overlaps instead.
- **Persistent Few-SM Shared Expert Co-Scheduling**:
  - `kimi_k3_vl` (`k3_shared_persist.py`): runs shared expert (`M<=8`) on a small dedicated set of SMs alongside routed experts without an extra wave.
- **Cross-Layer Speculative Expert & Shared-Expert Prefetch**:
  - `glm_moe_dsa/sm_103__tp8` (`cross_layer_expert_prefetch/`, `shared_expert_prefetch/`): schedules speculative routed-expert L2 prefetches and shared-expert stages across layer boundaries.
- **PDL Producer/Consumer Overlap**:
  - `kimi_k3_vl` (`k3_route_quant_kernel.py`), `kimi_k31` (`rubin_route_tail.py`), `minimax_m3` (`m31_dense_swiglu.py`, `tp4c1` stage PDL), `glm_moe_dsa` (`moe_gather_grouped_gemm_act_fusion.py`): launch MoE GEMMs early with PDL to overlap weight loading behind routing/quantization.

## Intra-Kernel Warp & CTA Overlap

- **Router Hoist in `o_proj` + Shared Trigger CTAs**:
  - `minimax_m3/m3_1_tp4` (`hoist/tp4c1`): router CTAs execute on the `o_proj` GEMV grid (`fused_o_proj`), push routes through `router_exchange`, and inside `sht-x4` dedicated shared-expert CTAs trigger downstream consumers ahead of routed completion.
- **Die-Local Persistent Tile Claiming & TMA/MMA Pipelining**:
  - `kimi_k31` (`rubin_fc12_claim.py`) & `kimi_k3_vl` (`fc12.py`): scheduler warp executes die-local tile claims while TMA producer warps and `tcgen05` MMA warps run concurrently (`ull/experts.py`).
- **Expert-Cluster Scheduling (`kernel_xc.py`)**:
  - `glm_moe_dsa/sm_103__tp8` (`routed_moe/kernel_xc.py`, `device_bound_scheduler.py`): device-bound persistent tile scheduler balancing active experts across clusters.
