<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Memory Access Elimination (Fusion & L2 Reuse)

## Fused Pipelines Eliminating HBM Intermediate Round-Trips

- **Router + Top-K (+ `moe_sort`) + Quantize Fusion**:
  - `deepseek_v41` (`dsv4_route_nvfp4_quant.py`, `megamoe_stage_inputs.py`), `kimi_k31` (`moe_prologue.py`, `rubin_route_tail.py`, `noaux_tc_mxfp8_quant.py`, `rubin_megamoe_quantize.py`), `kimi_k3_vl` (`k3_route_quant_kernel.py`, `k3_route_quant_ag.py`), `glm_moe_dsa` (`glmNoAuxTcFp4Quant`, `glmMoeFusedRouter`), `minimax_m3` (`m3_router_gemv_fp4.py`, `m3_router_tc.py`, `dep2ctx/routeStageOp.cpp`), `qwen4_exp` (`moe_front_router_quant__decode.py`): eliminate BF16->quantize round-trips and write quantized tokens directly into MoE/MegaMoE buckets.
- **MoE Front Fusion (Latent / Router + Down + Shared Gate_Up)**:
  - `kimi_k31` (`moe_front.py`, `rubin_ull_front.py`) & `kimi_k3_vl` (`k3_moe_front.py`, `ull/front.py`): fuse `[router; latent_down]` GEMM, all-gather, Top-K, MXFP8 quant, and shared gate_up + SiTU.
- **FC1 Gather + Grouped GEMM + Clamped SwiGLU/SiTU + Requantize (+ FC2)**:
  - `kimi_k31` (`rubin_cutedsl_fc1.py`, `rubin_fc12.py`), `kimi_k3_vl` (`fc12_kernel.py`, `ull/experts.py`), `glm_moe_dsa` (`moe_gather_grouped_gemm_act_fusion.py`), `qwen4_exp` (`cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py`): keep `[gate|up]` and activation intermediates in registers/SMEM.
  - `qwen4_exp/nvfp4` (`moe_fold` on TP1), `minimax_m3` (`m3_moe_engine.py`), `glm5_next/fp8_tp4` (`decodeMoe.cu`): keep even intermediate FC1->FC2 activations inside one kernel.
- **FC2 Combine + Shared Expert + AllReduce + RMSNorm (+ Deferred Top-K Reduce)**:
  - `kimi_k31/dep` & `deepseek_v41/dep` (`ep_moe_fused.py`, MegaMoE): fold EP combine into FC2 epilogue.
  - `minimax_m3` (`m3_mc_finalize_allreduce_norm.py`, `tailGlueOp`, `s2MoeTailSm107.cu`, `m31_moe_finalize_out.py`), `minimax_m3_1/dep` (`megamoe_topk_reduce_tail.py` deferring Top-K weighted combine into next layer's `fused_add_rmsnorm`), `kimi_k31` (`rubin_latent_ar_norm.py`, `rubin_attn_res_moe_add_rmsnorm.py`, `moe_residual_add.py`), `kimi_k3_vl` (`k3_latent_reduce.py`, `k3_moe_tail1.py`, `ull/tail.py`), `glm_moe_dsa` (`post_moe_hop`, `intra_node_moe_finalize.py`, `mnnvl_moe_finalize_hop.py`, `topk_reduce_add_rmsnorm.py`), `qwen4_exp` (`fused_sigmoid_gate_mul_add.py`, `mtp_moe_combine_inject__decode.py`): fold MoE finalize, shared expert, collective reduction, and next-layer norm/quant.
- **Non-Replicated Router Input & Zero-Copy Handoffs**:
  - `minimax_m3` (`router_split.py`, `router_operand.py`): reads router weights directly from post-attention residual without materializing extra replicated copies; `tp4c1/post_nvfp4_handoff.py` writes NVFP4 activation directly into the engine's `x4_bufs`.

## L2 Cache Hit Rate

- `glm_moe_dsa` (`cute_dsl_moe_l2_prefetch.py`, `moe_decode_l2_prefetch.py`, `cross_layer_expert_prefetch/`): issues explicit L2 prefetches of routed-expert FC1 weights ahead of grouped GEMM execution.
