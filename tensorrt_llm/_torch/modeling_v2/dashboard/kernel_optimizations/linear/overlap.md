<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Overlap

## Inter-Kernel Overlap (PDL & Stream Forks)

- **PDL Pre-Wait Weight Streaming & Early Release**:
  - `qwen4_exp` (`bf16_gemv_pdl.py`, `fp8_gemv.py`, `nvfp4_gemv.py`), `qwen3_5` (`nvfp4_gemm_sm120.py`), `glm5_next/fp8_tp4` (`low_m_bf16_gemm.py`), `glm_moe_dsa` (`_swapped_dense_gemm_pdl_chain.py`, `cute_dsl_projection_mxf8_decode.py`), `kimi_k31` (`rubin_mxfp8_gemm.py`), `kimi_k3_vl` (`k3_fp8w_lowm_gemm.py`, `ull/splitk.py`): launch dependent GEMMs/GEMVs ahead of upstream norm completion so weight loads overlap producer execution before `griddepcontrol.wait()`.
- **uGPU Die-Domain Locality Scheduling (Rubin VR200)**:
  - `minimax_m3/ops/gemm/locality.py`: accounts for two 100-SM uGPU domains (+ 12 remainder SMs) on Rubin GPUs to steer tile scheduling and avoid cross-die cache traffic.
- **Multi-Stream Concurrent Projections**:
  - `kimi_k31`, `kimi_k3_vl`, `minimax_m3`, `glm_moe_dsa`, `qwen3_5` overlap independent projections (e.g., dense shared gate/up vs. routed prep, `q` vs. `kv_a`, `in_proj_qkvz` vs. `in_proj_ba`) across main stream and `aux_stream`.

## Intra-Kernel Overlap (Warp Specialization & Co-Scheduled CTAs)

- **Persistent TMA Producer / MMA / Epilogue Warp Pipelines**:
  - `kimi_k3_vl/kernels/k3r_gemm/ull/splitk_tmem.py` & `splitk_tmem64.py` (`weights staged in tensor memory`), `glm_moe_dsa/sm_103__tep4` (`dense_gemm_persistent.py`, `dense_blockscaled_gemm_persistent.py`), `minimax_m3/kernels/qkv_fusion/plain_gemm.py` (persistent CLC mainloop): overlap asynchronous TMA weight/operand loads with `tcgen05` MMA and epilogue stores.
- **Router CTAs Co-Scheduled on `o_proj` GEMV Grid**:
  - `minimax_m3` (`minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/kernels/moe/router/fused_o_proj/`): dedicated CTAs compute MoE router logits and push via `router_exchange` inside the `o_proj` MXFP8 GEMV grid itself.
