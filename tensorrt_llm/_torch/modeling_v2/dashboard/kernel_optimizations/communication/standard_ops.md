<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Standard Ops & Consolidation Candidates

Uses the [Communication Dashboard](README.md) to separate `communication/` optimizations into existing `catalog/comm/` / engine ops, proposed **Standalone `OpWrapper`** candidates, and fusion/topology-coupled paths kept outside `catalog/`.

## 1. Existing `catalog/comm/` & Engine Collective Ops

| Op / Module | Location | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `allreduce` | `catalog/comm/allreduce.py` | TP sum + optional fused residual add + RMSNorm (`trtllm::allreduce`) | `deepseek_v3`, `gpt_oss`, `glm_moe_dsa`, `kimi_k31`, `minimax_m3` |
| `mnnvl_allreduce` | `catalog/comm/mnnvl_allreduce.py` | Multi-node NVLink allreduce + residual + RMSNorm | `deepseek_v3`, `kimi_k31`, `qwen4_exp` |
| `allgather` | `catalog/comm/allgather.py` | Rank row allgather (`trtllm::allgather`) | `deepseek_v41`, `glm5_next`, `kimi_k31` |
| `reducescatter` | `catalog/comm/reducescatter.py` | TP sum + rank slice scatter (`trtllm::reducescatter`) | `deepseek_v41`, `glm5_next`, `kimi_k31` |
| `NVLinkOneSided` MoE A2A | `_torch/distributed/` (`moe_comm`) | One-sided NVLink symmetric-memory MoE dispatch & combine | `deepseek_v41/dep`, `kimi_k31`, `qwen4_exp` |
| `HelixAllToAllNative` | `_torch/attention/` (`helix`) | Context-parallel KV partial exchange + LSE merge | `kimi_k3_vl` (`helix8`, `helix16`), `kimi_k31/helix8` |
| `EngramAdpExchange` | `_torch/modules/engram/` | Peer-memory one-sided Engram row exchange under ADP | `deepseek_v41/dep` |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

| Proposed `catalog/` Op | Target Spectrum (`M`, `Parallelism`, `Arch`) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/comm/lamport_allreduce_add_rmsnorm` | Adaptive One-Shot (`M <= 32..3072`) / Two-Shot Lamport AR + Residual + RMSNorm | **25/37** TP/CP Targets (**6** Models) | `kimi_k31`, `kimi_k3_vl`, `minimax_m3` (`m3_mc_allreduce_norm`), `mistral_large4` (`cute_dsl_allreduce_add_rmsnorm`), `glm_moe_dsa` (`tp4_allreduce_fused_rms`), `glm5_next` |
| `catalog/comm/mnnvl_vocab_allgather_cast` | `M = 1..64`, multicast `[M, V/TP] bf16 -> [M, V] fp32` & last-dim gathers | **14/48** Multi-Rank Targets (**4** Models) | `kimi_k31` (`lamport_vocab_gather`, `lamport_allgather`), `minimax_m3` (`allgather_cast_kernel`), `glm_moe_dsa` (`tp4_allgather_lamport`), `qwen4_exp` (`lamport_allgather__index_split`) |
| `catalog/comm/one_sided_nvlink_group_exchange` | One-sided NVLink symmetric-memory row/group exchange (`DEP` / `Helix`) | **12/23** EP/Helix Targets (**4** Models) | `kimi_k31` (`group_exchange`, `lamport_group_exchange`, `adp_rows_exchange`), `deepseek_v41` (`engram_adp_exchange`), `kimi_k3_vl` (`k3_helix_tail`) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

- `Tp2ctxIpcWorkspace` pure-IPC SP prefill rings (`128`-row MXFP8 alignment for `minimax_m3_1`), `AR_PUSH` GEMM/MoE-coupled producer tails, `st.async` cluster DSMEM mailboxes, `engram_ll_allgather_pair`, and `k3_helix_tail` fused V-proj + A2A + LSE merge.
