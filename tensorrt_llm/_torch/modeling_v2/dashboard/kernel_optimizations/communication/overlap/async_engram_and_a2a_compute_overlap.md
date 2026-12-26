<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Async Engram Peer Exchange & MegaMoE / Helix A2A Overlap

Runs Engram peer-memory exchanges or shared-expert MLPs concurrently on `aux_stream` while A2A transfers execute, or pipelines NVLink token dispatch/combine inside persistent MegaMoE and Helix tail kernels.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Overlaps peer-memory communication with shared-expert compute (`aux_stream`) or pipelines NVLink A2A inside persistent MegaMoE / Helix tails. (*Tracked dimensions*: `Parallelism (DEP/EP/Helix)`, `M`, `Stream Overlap`)
- **Eligibility Condition**: Multi-rank EP/DEP, Helix CP, or Engram exchange targets (`dep` or `helix` or `f == deepseek_v41`).
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**22/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (1), `glm_moe_dsa` (1), `gpt_oss` (1), `kimi_k31` (5), `kimi_k3_vl` (4), `minimax_m3` (2), `mistral_large4` (2), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**10/49** Targets) — **50.0%** of eligible models / **45.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 10 (5) | 10 (5) | 10 (5) | 6 (4) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **0/7** | `SM103`: **3/11** | `SM107`: **7/14** | `SM120`: **0/0**
- **Stratified by Parallelism**: `Attn-TP>1`: **1/8** | `DEP/ADP`: **6/10** | `Helix-CP`: **3/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Synchronous `NVLinkOneSided` / NCCL EP dispatch-combine (`deepseek_v3`, `gpt_oss`, `qwen4_exp`, `mistral_large4/dep`, defaults) (**12**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Peer-Memory Latency Behind Local Compute**: Overlapping Engram peer exchange on `aux_stream` with shared-expert compute (or pipelining A2A inside MegaMoE/Helix) masks inter-rank transfer latency.
- **Limitations, Resource Costs & Prerequisites**:
  - **Multi-Stream Sync & Heap Sizing**: Adds stream synchronization events and pre-sized symmetric staging buffers; minimal gain if local compute is tiny relative to A2A payload.
- **Composable With**: `MEGAMOE_CUTEDSL`, `Fused A2A Combine & Helix Tail`, `Host-Resident memfd Tables`, `Lagged mHC on aux_stream`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: synchronous `NVLinkOneSided` dispatch/combine or non-overlapped `HelixAllToAllNative`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | `dep` Engram exchange `0 < M <= 2048` (`_ENGRAM_EXCHANGE_MAX_ROWS`); `tep8` side programs (`ENGRAM_SIDE_MAX_PROGRAMS`) | `engram_adp_exchange.py`, `engram_ll_allgather_pair.py` on `aux_stream` |
| `deepseek_v41` / `kimi_k31` / `kimi_k3_vl` / `glm_moe_dsa` / `minimax_m3` | 6 `MEGAMOE_CUTEDSL` DEP targets | Generation DEP buckets (`M = 1..8192`) | Persistent dispatch + expert MMA + combine pipeline inside `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16` | Generation Helix CP steps | `k3_helix_tail.py`, `k3_helix_tail_ull.py` (pipelines split-KV partial exchange ahead of combine) |
