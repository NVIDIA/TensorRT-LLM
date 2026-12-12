<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 128-Row IPC Scale Alignment, Ping-Pong Mailboxes & Paired Buffers

Aligns sequence-parallel IPC slices to 128-row MXFP8 scale boundaries, rotates ping-pong Lamport mailboxes to eliminate zeroing passes, and packs paired exchange tensors contiguously.

## Eligibility & Adoption Statistics

### Item 1: 128-Row MXFP8 Scale Alignment Across Sequence-Parallel IPC Rings (`SP_SF_TILE_ROWS=128`)

- **Eligibility Condition**: Multi-rank sequence-parallel prefill targets producing MXFP8 swizzled block scales (`multi_rank` & `mxfp8_lin` & `has_prefill`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**25/49** Targets)
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **14.3%** of eligible models / **12.0%** of eligible targets (`minimax_m3_1` `tp2ctx`, `dep2ctx`, `tp2`)

### Item 2: Ping-Pong Lamport / Symmetric Bucket & Paired Peer-Memory Mailboxes

- **Eligibility Condition**: Multi-rank collective targets (`multi_rank`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
- **Adopted (Actually Used)**: **3/13** Models (**8/49** Targets) — `kimi_k31` (3), `deepseek_v41` (2), `glm_moe_dsa` (3)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx`, `dep2ctx`, `tp2` | Sequence-parallel prefill `M = 4097..16384` (`SP_SF_TILE_ROWS=128`) | `ops/comm/tp2ctx_ipc.py` (128-row scale alignment across 2 context ranks) |
| `kimi_k31` | `sm_103__tep`, `tep8`, `helix8` | `M <= 32` Lamport tails; `helix8` draft context windows | `moe_tail_lamport_copy.py`, `rubin_dflash2_window_plan.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2`, `dep` | `tep8` small `[rows, width]` pairs; `dep` `M <= 8192` bucket heaps | `engram_ll_allgather_pair.py` (dual-shard payload), `megamoe_workspace.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ht` | `tep4` `1..64`; `ht` `(64, 128, 192)` buckets | `ops/comm/_lamport.py`, `kernels/moe/constants.py` |
