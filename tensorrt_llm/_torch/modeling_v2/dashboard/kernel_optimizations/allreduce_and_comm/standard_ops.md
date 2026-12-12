<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication — Standard & Reusable Ops

## Existing `catalog/comm/` Standard Ops

| Op | File | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `allreduce` | `catalog/comm/allreduce.py` | TP sum + optional fused residual add + RMSNorm (`trtllm::allreduce`) | `deepseek_v3`, `gpt_oss`, `glm_moe_dsa`, `kimi_k31`, `minimax_m3` |
| `mnnvl_allreduce` | `catalog/comm/mnnvl_allreduce.py` | Multi-node NVLink allreduce + residual + RMSNorm | `deepseek_v3`, `kimi_k31`, `qwen4_exp` |
| `allgather` | `catalog/comm/allgather.py` | Rank row allgather (`trtllm::allgather`) | `deepseek_v41`, `glm5_next`, `kimi_k31` |
| `reducescatter` | `catalog/comm/reducescatter.py` | TP sum + rank slice scatter (`trtllm::reducescatter`) | `deepseek_v41`, `glm5_next`, `kimi_k31` |

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **CuTe DSL / CUDA One-Shot & Two-Shot Lamport AllReduce (+ Residual + RMSNorm + Quant)**:
  - `kimi_k31` (`lamport_ar.py`, `rubin_lamport_ar.py`, `rubin_lamport_push.py`, `rubin_latent_ar_norm.py`), `kimi_k3_vl` (`k3_lamport_ar.py`, `k3MnnvlAllreduce.cu`), `minimax_m3` (`m3_mc_allreduce.py`, `sm107McAllreduceNorm.cu`), `mistral_large4` (`cute_dsl_allreduce_add_rmsnorm.py`), `glm_moe_dsa` (`cute_dsl_allreduce_add_rmsnorm.py`, `tp4_allreduce_fused_rms.py`, `glmIntraNodeLamport.cuh`), `glm5_next` (`lamport.cuh`, `allreduce.cu`).
- **MNNVL / Multicast Last-Dim AllGather & Vocab-Logit Gather+Cast (`bf16 -> fp32`)**:
  - `kimi_k31` (`lamport_allgather.py`, `lamport_vocab_gather.py`), `minimax_m3` (`allgather_cast_kernel.py`, `allgather_bf16_kernel.py`), `glm_moe_dsa` (`tp4_allgather_lamport.py`), `qwen4_exp` (`lamport_allgather__index_split.py`).
- **MNNVL Sequence-Parallel Prefill Collectives**:
  - `kimi_k31` (`seq_parallel_rows_mnnvl.py`), `glm5_next/nvfp4_tp4` (`sp_comm.cu`).
