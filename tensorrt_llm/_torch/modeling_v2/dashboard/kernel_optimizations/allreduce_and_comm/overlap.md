<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllReduce & Communication — Overlap

- **Producer-to-Workspace Overlap (`AR_PUSH`) + Consumer PDL Wait**:
  - `kimi_k31` (`oproj_allreduce_push.py`, `rubin_lamport_push.py`, `bf16_ar_push_gemm.py`), `kimi_k3_vl` (`k3_fp8w_lowm_gemm.py`, `k3_lamport_ar.py`), `minimax_m3` (`arPrepushedSm107.cu`, `lamport_push_gemm.py`), `glm_moe_dsa` (`o_proj_publish.py`): producer GEMM epilogue pushes tiles directly into peer Lamport mailboxes while the consumer collective/norm waits via PDL or per-tile flags.
- **Deadlock-Safe Custom PDL Release Policies**:
  - `mistral_large4` (`kernels/_lamport.py`): enforces explicit `"output_safe"` vs. `"entry"` PDL release points on Lamport all-reduce kernels so cross-GPU symmetric waits never deadlock with preceding/subsequent PDL launches.
- **CTA-Specialized Early-Exit ReduceScatter**:
  - `kimi_k31/sm_103__tep` (`moe_tail_collective.py`): lets subsets of CTAs finish ReduceScatter early and release downstream norm/GEMM consumers.
- **Non-Blocking Router Exchange Concurrent with `o_proj` Communication**:
  - `minimax_m3_1/tp4` (`tp4c1/router_exchange.py`): transfers hoisted router logits alongside `o_proj` all-reduce traffic.
