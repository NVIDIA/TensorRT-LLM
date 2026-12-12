<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication — Algorithm & Instruction Selection

- **Row-Count Adaptive One-Shot vs. Two-Shot Lamport Protocol**:
  - `mistral_large4` (`cute_dsl_allreduce_add_rmsnorm.py`): one-shot Lamport up to `<=3072` tokens, two-shot Lamport for `3073..32768`, and stock `allreduce` above.
  - `kimi_k31/sm_103__tep` (`moe_tail_collective.py`, `moe_tail_twoshot_collective.py`): combines CTA-specialized ReduceScatter early exit with two-shot Lamport for wide latent MoE tails.
  - `glm5_next/nvfp4_tp4` (`allreduce.cu`, `lamport.cuh`): custom C++ Lamport all-reduce gated by `AR_MAX_TOKENS`.
- **NVLink Multicast (Multimem) Boundaries**:
  - `minimax_m3` (`m3_mc_allreduce.py`, `mcAllreduceNorm.cu`): uses hardware multicast reduction instructions over mapped NVLink peers for `M<=8` decode steps.
  - `kimi_k3_vl` (`mnnvlAllreduceAttnRes.cu`, `k3MnnvlAllreduce.cu`) & `glm_moe_dsa/low_latency` (`intra_node_moe_finalize.py` rank-order BF16 IPC sum).
- **Pure IPC Without `torch.distributed` Process Groups (`Tp2ctxIpcWorkspace`)**:
  - `minimax_m3_1` (`tp2ctx_ipc.py` on `tp2ctx` & `dep2ctx`): exchanges NVLink peer pointers over MPI/custom `IpcMemory` IPC directly for prefill boundary collectives without touching `torch.distributed`.
- **Tagged-Word Boundary Synchronization**:
  - `minimax_m3_1/tp4` (`tp4c1/allreduce_norm_quant_ext.cu`) & `glm_moe_dsa/tp8` (`post_moe_hop` / `post_attention_hop`): use tagged-word/flag-in-payload peer polling instead of separate device-wide barriers.
