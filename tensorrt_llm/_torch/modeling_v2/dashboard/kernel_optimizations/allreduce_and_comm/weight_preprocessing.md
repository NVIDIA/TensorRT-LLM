<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication — Weight & Workspace Preprocessing

- **Build-Time IPC & Multicast Comm Arena Allocation**:
  - `minimax_m3` (`mc_workspace.py`, `tp2ctx_ipc.py`, `tp4c1/runtime/comm.py` single `cudaMalloc` + IPC allgather once per rank), `glm5_next/nvfp4_tp4` (`comm.py`), `kimi_k31` (`rubin_comm.py`, `rubin_push_allreduce.py`), `glm_moe_dsa` (`post_moe_hop/workspace.py`, `_lamport.py`), `mistral_large4` (`_lamport.py`): allocate symmetric/multicast workspaces and exchange IPC handles once during engine initialization so forward steps perform zero allocation or handle discovery.
- **Pre-Bound Layer Norm Weights Inside Collective Boundary Objects**:
  - `glm5_next/fp8_tp4` (`mhc_ar_boundary.py`), `kimi_k31` (`rubin_attn_res_lamport_add_rmsnorm.py`), `minimax_m3` (`m3_mc_allreduce_norm.py`): bind RMSNorm/mHC weights at layer construction into the collective boundary wrapper.
