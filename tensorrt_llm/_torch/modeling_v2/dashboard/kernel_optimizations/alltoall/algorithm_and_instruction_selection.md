<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange — Algorithm & Instruction Selection

- **One-Sided NVLink Peer Memory & Lamport Mailboxes (Zero `torch.distributed` / NCCL Overhead)**:
  - `kimi_k31/sm_103__dep` (`moe_a2a.py`, `ep_moe_fused.py`, `lamport_group_exchange.py`, `adp_rows_exchange.py`): CuTe DSL persistent peer-mapping kernels bypassing NCCL collective launch overhead.
  - `deepseek_v41/tep8` (`engram_ll_allgather.py`, `engram_ll_allgather_pair.py`): one-launch peer-memory row exchange along the last dimension without NCCL.
  - `kimi_k3_vl/helix16` (`use_nccl_for_alltoall=False`): enforces native `HelixAllToAllNative` symmetric exchange for ULL Helix CP16.
- **Token-Sparse Helix Combine Masking**:
  - `kimi_k31/helix8` (`rubin_helix_zero_or_empty_rows.py`) & `kimi_k3_vl` (`common/helix_kv_mask.py`): avoids unnecessary CP partial communication/reduction for tokens with zero local KV pages.
- **Persistent System-Scope Memory Synchronization in MegaMoE A2A**:
  - `glm_moe_dsa/ht` (`kernels/moe/ptx.py` relaxed system-scope stores, `token_comm_gen_specialized.py`), `kimi_k31/dep16` (`rubin_megamoe.py`), `deepseek_v41/dep` (`cute_dsl_megamoe_nvfp4.py`), `minimax_m3_1/dep`: exchange routed tokens directly inside persistent symmetric-memory MegaMoE kernels.
