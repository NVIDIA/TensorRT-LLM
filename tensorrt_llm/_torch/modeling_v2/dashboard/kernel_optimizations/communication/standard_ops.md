<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Standard & Reusable Ops

## Existing `catalog/comm/` & Engine Collective Ops

| Op / Module | Location | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `allreduce` | `catalog/comm/allreduce.py` | TP sum + optional fused residual add + RMSNorm (`trtllm::allreduce`) | `deepseek_v3`, `gpt_oss`, `glm_moe_dsa`, `kimi_k31`, `minimax_m3` |
| `mnnvl_allreduce` | `catalog/comm/mnnvl_allreduce.py` | Multi-node NVLink allreduce + residual + RMSNorm | `deepseek_v3`, `kimi_k31`, `qwen4_exp` |
| `allgather` | `catalog/comm/allgather.py` | Rank row allgather (`trtllm::allgather`) | `deepseek_v41`, `glm5_next`, `kimi_k31` |
| `reducescatter` | `catalog/comm/reducescatter.py` | TP sum + rank slice scatter (`trtllm::reducescatter`) | `deepseek_v41`, `glm5_next`, `kimi_k31` |
| `NVLinkOneSided` MoE A2A | `_torch/distributed/` (`moe_comm`) | One-sided NVLink symmetric-memory MoE dispatch & combine | `deepseek_v41/dep`, `kimi_k31`, `qwen4_exp` |
| `HelixAllToAllNative` | `_torch/attention/` (`helix`) | Context-parallel KV partial exchange + LSE merge | `kimi_k3_vl` (`helix8`, `helix16`), `kimi_k31/helix8` |
| `EngramAdpExchange` | `_torch/modules/engram/` | Peer-memory one-sided Engram row exchange under ADP | `deepseek_v41/dep` |

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **CuTe DSL / CUDA One-Shot & Two-Shot Lamport AllReduce (+ Residual + RMSNorm + Quant)**: independently implemented in `kimi_k31`, `kimi_k3_vl`, `minimax_m3`, `mistral_large4`, `glm_moe_dsa`, and `glm5_next`.
- **MNNVL / Multicast Last-Dim AllGather & Vocab-Logit Gather+Cast (`bf16 -> fp32`)**: duplicated across `kimi_k31` (`lamport_allgather.py`, `lamport_vocab_gather.py`), `minimax_m3` (`allgather_cast_kernel.py`, `allgather_bf16_kernel.py`), `glm_moe_dsa` (`tp4_allgather_lamport.py`), and `qwen4_exp` (`lamport_allgather__index_split.py`).
- **One-Sided NVLink Group A2A / Peer Exchange (`group_exchange.py`) & Helix Tail Combine**: duplicated between `kimi_k31`, `kimi_k3_vl`, and `deepseek_v41`.
