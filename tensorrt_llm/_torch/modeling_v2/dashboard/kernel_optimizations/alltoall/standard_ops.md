<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange — Standard & Reusable Ops

## Existing Engine Ops (`_torch/`)

| Op / Module | Engine Path | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `NVLinkOneSided` MoE A2A | `_torch/distributed/` (`moe_comm`) | One-sided NVLink symmetric-memory MoE dispatch & combine | `deepseek_v41/dep`, `kimi_k31` (`ep_dispatch_combine.py`, `rubin_moe_a2a.py`), `qwen4_exp` (`moe_a2a__dp_dispatch_combine.py`) |
| `HelixAllToAllNative` | `_torch/attention/` (`helix`) | Context-parallel KV partial exchange + LSE merge | `kimi_k3_vl` (`helix8`, `helix16`), `kimi_k31/helix8` |
| `EngramAdpExchange` | `_torch/modules/engram/` | Peer-memory one-sided Engram row exchange under ADP | `deepseek_v41/dep` |

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **CuTe DSL NVLink Peer-Mapped Group A2A / AllGather (`group_exchange.py`)**:
  - `kimi_k31` (`sm_103__dep/moe_a2a.py`, `group_exchange.py`, `lamport_group_exchange.py`, `adp_rows_exchange.py`, `rows_alltoall.py`) and `deepseek_v41` (`engram_ll_allgather.py`, `engram_ll_allgather_pair.py`) implement standalone persistent one-sided/Lamport peer exchanges without NCCL.
- **Fused Helix Split-KV Partial Exchange + V-Up-Projection + LSE Combine**:
  - `kimi_k3_vl` (`helix_a2a_fused.py`, `k3_helix_tail.py`, `k3_helix_tail_ull.py`) and `kimi_k31/helix8` (`helix.py`, `rubin_dflash2_helix_combine.py`) share the same Helix CP combine math.
