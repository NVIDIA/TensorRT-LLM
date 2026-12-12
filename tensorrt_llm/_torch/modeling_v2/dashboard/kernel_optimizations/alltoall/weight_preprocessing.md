<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange — Weight & Table Preprocessing

- **Build-Time Symmetric Memory Provider & Peer IPC Setup**:
  - `deepseek_v41/dep` (`megamoe_workspace.py`), `glm_moe_dsa/ht` (`ops/moe/megamoe.py`), `kimi_k31` (`rubin_comm.py`, `ep_dispatch_combine.py`): allocate symmetric NVLink/MNNVL workspaces and exchange peer IPC handles once at build/init time rather than per step.
- **Engram Prime-Bucket N-Gram Hash & Sharded Table Setup**:
  - `deepseek_v41` (`engram_hash.py`, `ops/engram/engram_table/`): precomputes compressed vocabulary maps, prime bucket sizes, and host-resident/sharded MXFP8/MXFP4 Engram tables during model initialization so ADP peer exchange only transfers active looked-up rows.
- **Static Expert Placement Tables for A2A Routing**:
  - `kimi_k31/sm_103__dep` (`expert_placement.py`), `deepseek_v41/dep` (`megamoe_expert_slots.py`): precompute expert-to-rank mapping tables used directly by NVLink A2A dispatch.
