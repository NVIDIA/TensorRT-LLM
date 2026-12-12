<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Algorithm & Instruction Selection

- **Single-Kernel Persistent Small-M MoE (Router + Routed + Shared + Combine)**:
  - `minimax_m3` (`m3_moe_engine.py` `1..8` tokens, `m3_moe16_engine.py` `9..16` tokens, `tp4c1/sht4-n48`, `sht-x4`): group-phased weight-streaming CuTe DSL kernel executing NVFP4 routed experts + MXFP8 shared expert + combine in one launch.
  - `kimi_k3_vl` (`k3_moe_m1_kernel.py` `M<=2`, `k3_moe_kernel.py` `M<=8..64`, `ull/experts_rubin.py`): weight-streaming persistent CuTe DSL kernels.
  - `glm5_next/fp8_tp4` (`decodeMoe.cu` `M<=4`), `glm_moe_dsa/tp8` (`routed_moe/kernel.py`), `qwen4_exp` (`moe_tpb_decode__decode.py` 4/8-CTA cluster over 128-row blocks).
- **2-CTA (`cta_group::2`) W4A8 & Compact-M128 Prefill Grouped GEMMs**:
  - `kimi_k31` (`w4a8_moe_gemm2.py`): W4A8 (`MXFP4 x MXFP8`) grouped GEMMs on `tcgen05` `cta_group::2`.
  - `glm_moe_dsa/sm_103__tep4` (`moe_prefill_nvfp4_gg2.py`): compact-M128 prefill NVFP4 GG2 grouped GEMM.
- **Fused FC12 (`FC1 + Act + FC2` without HBM round-trip)**:
  - `kimi_k31` (`rubin_fc12.py`), `kimi_k3_vl` (`fc12_kernel.py`, `helix8` targets): persistent SM107 grouped FC1+SiTU+FC2 kernel.
- **Precision-Tiered & Split-K4 Router GEMMs**:
  - `minimax_m3` (`m3_router_gemv.py` `M=1` FP32 CUDA-core GEMV; `m3_router_tc.py` `2..48` tokens TF32 tensor-core GEMM; `router_bf16_split.py` cuBLAS BF16).
  - `glm_moe_dsa` (`moe_decode_router_partials.py` split-K4 FP32 router `T=1..256`; `moe_frontend_router_tc.py` tensor-core router `T=1..64`).
- **Inline PTX Relaxed System-Scope Atomics & CuTe DSL MegaMoE**:
  - `glm_moe_dsa/sm_107__high_throughput` (`kernels/moe/ptx.py`): `st_relaxed_sys_b64` system-scope stores for cross-GPU NVLink MegaMoE token synchronization.
  - `qwen4_exp` (`fp8_block_scale_moe_runner.py` / `fp8BlockMoeTpb.cu`) & `glm5_next/fp8_tp4` (`fp8_block_scale_moe_runner.py`): kernel-internal sigmoid + bias + top-8 + norm routing avoiding separate Python routing calls.
