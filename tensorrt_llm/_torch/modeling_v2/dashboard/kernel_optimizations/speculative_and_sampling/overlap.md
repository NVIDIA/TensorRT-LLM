<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Overlap

- **Forking Acceptance-Independent Drafter Work (`dspark_tailfork.py` & `_m3_fc_fork`)**:
  - `minimax_m3` (`tp2/dspark_tailfork.py`, `tp4/dspark_tailfork.py`, `m3_fc_wait.py`): forks acceptance-independent drafter input preparation (`fc` / hidden-state capture / norms) onto `aux_stream` while verification runs, and in `m3_fc_wait.py` releases the first draft input via a **device-side counter** instead of a heavy CUDA stream join.
- **Off-PDL Hidden-State Capture Fork (`m31_capture_fork.py`)**:
  - `minimax_m3`: moves Eagle3 hidden-state capture off the decode layer's PDL chain onto an auxiliary stream so capture copies never stall the target layer's PDL dependency graph.
- **Dual-Stream Batch-2 Draft Window Attention (`dspark_draft_fmha.py`)**:
  - `minimax_m3_1/tp2`: splits batch-2 DSpark draft window decode into two per-request FMHA launches across two streams.
- **Draft-Head Column Shard AllGather Overlap (`m31_fc_shard.py`)**:
  - `minimax_m3`: computes drafter `fc` on TP column shards concurrently before fast all-gather.
