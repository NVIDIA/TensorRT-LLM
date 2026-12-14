<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Host-Resident Zero-Copy `memfd` + `SCM_RIGHTS` Tables

Keeps giant read-only lookup/embedding tables in pinned host memory (`_host_resident_empty`) and shares a single physical `memfd` across same-node ranks via `AF_UNIX` `SCM_RIGHTS` (verified by `SO_PEERCRED`), preventing host RAM replication while serving zero-copy GPU reads.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Oversized lookup tables (`N x K` exceeding GPU VRAM) stay pinned in host memory and share one physical `memfd` across same-node processes via `SCM_RIGHTS` (independent of `M`). (*Tracked dimensions*: `Table N x K Footprint`, `Multi-Rank Topology`)
- **Eligibility Condition**: Multi-rank models with oversized embedding/lookup tables exceeding practical per-rank GPU/host duplication.
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**5/49** Targets) — **16.7%** of eligible models / **10.6%** of eligible targets

- **Stratified by Table Footprint**: `Multi-Billion Lookup Table (Engram / PLE)`: **5/5** | `Standard GPU Vocab Table`: **0/42**
- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **5/22** | `SM107`: **2/25** | `SM120`: **0/0**
- **Stratified by Topology**: `Attn-TP>1`: **3/33** | `Attn-DP/DEP`: **2/10** | `Helix/Other`: **0/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: All other multi-rank targets (42): standard transformer models with GPU-resident vocabulary/embedding tables (**42**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Applies specifically to multi-billion-entry lookup tables (Engram / chunk PLE tables) shared across same-node ranks via `SO_PEERCRED`-verified `AF_UNIX` `SCM_RIGHTS`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Prevents Multi-Rank Host RAM Exhaustion**: Sharing one physical `memfd` pinned host buffer across same-node ranks via `SCM_RIGHTS` cuts host memory replication by `TP/EP_local`× while keeping zero-copy GPU lookup access.
- **Limitations, Resource Costs & Prerequisites**:
  - **PCIe/NVLink-C2C Read Latency & Same-Node Scope**: Lookup throughput is bounded by host-to-device interconnect rather than HBM bandwidth, and sharing works only across ranks on the same OS host.
- **Composable With**: `Async Engram Peer Exchange`, `Lagged mHC on aux_stream`, `MXFP8/MXFP4 Table Dequant` (`engram_lookup.py`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (table placement): `GPU-Resident Embedding` (`Standard Vocab` / `Embed+FirstNorm`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | All tokens reading large chunk tables across single-node or multi-node `dep8` | `chunk_broker.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | All tokens reading large chunk tables | `chunk_broker.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Host-resident Engram table lookups (`engram_table/`), decode `<= 2048` / context `132 CTAs` | `ops/engram/engram_table/table.py` (`ShardedFp8MultiHeadEmbedding`) |
