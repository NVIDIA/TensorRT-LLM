<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication — Memory Access Elimination

- **AllReduce + Residual Add + RMSNorm (+ Optional Quant) Fusion**:
  - `deepseek_v3` / `gpt_oss` / `kimi_k31`: `RESIDUAL_RMS_NORM` (`catalog/comm/allreduce.py`, `mnnvl_allreduce.py`).
  - `glm5_next` (`mhc_ar_boundary.py`, `allreduce.cu`), `deepseek_v41` (`hc_allreduce_post_collapse_norm.py`), `qwen4_exp` (`hcAllreduceInjectNorm.cu`): merge TP AR with 4-stream mHC collapse + RMSNorm + quant.
  - `kimi_k3_vl` (`mnnvlAllreduceAttnRes.cu`, `k3_attn_res_lamport`) & `kimi_k31` (`rubin_attn_res_lamport_add_rmsnorm.py`, `oproj_push_attn_res_add_rmsnorm.py`): merge MNNVL AR with AttnRes selection + RMSNorm.
  - `minimax_m3` (`m3_mc_allreduce_norm.py`, `spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu`) & `mistral_large4` (`cute_dsl_allreduce_add_rmsnorm.py`) & `glm_moe_dsa` (`cute_dsl_allreduce_add_rmsnorm_quant_nvfp4.py`, `post_attention_hop`, `post_moe_hop`): emit quantized MXFP8/NVFP4 or routed inputs directly out of the collective boundary.
- **Producer Direct Write (`AR_PUSH`) Eliminating Local Write + Copy**:
  - `kimi_k31`, `kimi_k3_vl`, `minimax_m3`, `glm_moe_dsa`: producer GEMMs (`o_proj`, `latent_up`, `shared_down`, `fc2`) write straight into peer Lamport/hop buffers (17/49 targets).
- **TP-to-SP / SP-to-TP Collective Boundary Removal (`tp2ctx_ipc.py`)**:
  - `minimax_m3_1` (`tp2ctx`): keeps context boundary transitions in one fused prefill ring kernel rather than separate `ReduceScatter`/`AllGather` + `Norm` + `Quant` launches.
