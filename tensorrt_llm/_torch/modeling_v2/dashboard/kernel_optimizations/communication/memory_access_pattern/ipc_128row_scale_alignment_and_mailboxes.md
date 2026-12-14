<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 128-Row IPC Scale Alignment, Ping-Pong Mailboxes & Paired Buffers

Aligns sequence-parallel IPC slices to 128-row MXFP8 scale boundaries, rotates ping-pong Lamport mailboxes to eliminate zeroing passes, and packs paired exchange tensors contiguously.

## Eligibility & Adoption Statistics

### Item 1: 128-Row MXFP8 Scale Alignment Across Sequence-Parallel IPC Rings (`SP_SF_TILE_ROWS=128`)

- **Governing Hardware Principle & Dimensions**: Aligns SP IPC chunk boundaries to `128` rows so MXFP8 `128x4` swizzled scale blocks pass across ranks without re-quantizing. (*Tracked dimensions*: `M` (`SP Prefill >= 4096`), `MXFP8 Scale Alignment`)
- **Eligibility Condition**: Multi-rank sequence-parallel prefill targets producing MXFP8 swizzled block scales (`multi_rank` & `mxfp8_lin` & `has_prefill`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**28/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (2), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (4), `kimi_k3_vl` (2), `minimax_m3` (10), `mistral_large4` (4)
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **12.5%** of eligible models / **10.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 3 (1) |

- **Stratified by Architecture**: `SM100`: **0/5** | `SM103`: **0/13** | `SM107`: **3/15** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Non-SP prefill or standard BF16/FP8 `allgather`/`reducescatter` (**25**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Active in sequence-parallel prefill (`M = 4097..16384`).

### Item 2: Ping-Pong Lamport / Symmetric Bucket & Paired Peer-Memory Mailboxes

- **Governing Hardware Principle & Dimensions**: Rotates alternating parity buffers (eliminating barrier-bound zeroing passes) and packs dual peer payloads contiguously. (*Tracked dimensions*: `M` (Bucket Sizing), `Parallelism`)
- **Eligibility Condition**: Multi-rank collective targets (`multi_rank`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**8/49** Targets) — **25.0%** of eligible models / **17.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 8 (3) | 8 (3) | 4 (2) | 3 (2) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **5/22** | `SM107`: **3/25** | `SM120`: **0/0**
- **Stratified by Parallelism**: `Attn-TP>1`: **5/33** | `DEP/ADP`: **2/10** | `Helix-CP`: **1/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Single-workspace / stock `catalog/comm` collectives (note `minimax_m3` & `kimi_k3_vl` also rotate Lamport halves inside their AR/sandwich ops) (**39**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Re-Quant Across SP IPC (`128`-Row) & Zero-Clear Ping-Pong**: Aligning SP IPC chunks to 128 rows keeps `128x4` swizzled scales intact across ranks; ping-pong parity slots remove barrier-bound buffer zeroing.
- **Limitations, Resource Costs & Prerequisites**:
  - **2× Workspace Memory & Padding Overhead**: Ping-pong double-buffering doubles workspace memory; 128-row SP alignment pads non-multiple chunk sizes.
- **Composable With**: `128-Row SP IPC`: `Pure IPC Ring` (`Tp2ctxIpcWorkspace`) + `ctxBoundaryNormQuant` (`M=4097..16384`); `Ping-Pong Mailboxes`: `One-Shot Lamport AR` + `MEGAMOE_CUTEDSL` + `AR_PUSH`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: single-buffer barriered zeroing; `Resource-Budget Contention`: double-buffering doubles workspace memory footprint.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx`, `dep2ctx`, `tp2` | Sequence-parallel prefill `M = 4097..16384` (`SP_SF_TILE_ROWS=128`) | `ops/comm/tp2ctx_ipc.py` (128-row scale alignment across 2 context ranks) |
| `kimi_k31` | `sm_103__tep`, `tep8`, `helix8` | `M <= 32` Lamport tails; `helix8` draft context windows | `moe_tail_lamport_copy.py`, `rubin_dflash2_window_plan.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2`, `dep` | `tep8` small `[rows, width]` pairs; `dep` `M <= 8192` bucket heaps | `engram_ll_allgather_pair.py` (dual-shard payload), `megamoe_workspace.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ht` | `tep4` `1..64`; `ht` `(64, 128, 192)` buckets | `ops/comm/_lamport.py`, `kernels/moe/constants.py` |
