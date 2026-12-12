<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange — Overlap

- **Concurrent Engram Peer Exchange on `aux_stream`**:
  - `deepseek_v41` (`engram_adp_exchange.py`, `engram_ll_allgather_pair.py`): runs one-sided Engram peer exchange concurrently on `aux_stream` alongside attention/mHC coefficient setup.
- **In-Kernel Dispatch/Compute/Combine Pipelining (`MEGAMOE_CUTEDSL`)**:
  - `deepseek_v41/dep`, `kimi_k31/dep16`, `kimi_k3_vl/dep16`, `glm_moe_dsa/ht`, `minimax_m3_1/dep`: overlap NVLink token dispatch and combine traffic with routed-expert MMA waves inside one persistent kernel.
- **Shared Expert Concurrently During A2A Dispatch/Combine**:
  - `kimi_k31` (`ep_dispatch_combine.py`), `deepseek_v41/dep` (`a2a_experts.py`), `qwen4_exp` (`moe_a2a__dp_dispatch_combine.py`): schedule shared expert MLP on `aux_stream` while routed experts exchange over NVLink.
- **Helix CP Partial Exchange Pipelined Ahead of LSE Merge**:
  - `kimi_k3_vl` (`k3_helix_tail.py`, `k3_helix_tail_ull.py`): pipelines split-KV partial transfers across CP ranks before `v_proj` / final reduction.
