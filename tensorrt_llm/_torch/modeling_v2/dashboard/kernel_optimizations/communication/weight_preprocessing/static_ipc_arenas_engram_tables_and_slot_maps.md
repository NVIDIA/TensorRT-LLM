<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Static IPC/Multicast Arenas, Engram Prime-Hash Tables & Slot Maps

Pre-allocates symmetric NVLink/multicast arenas and exchanges IPC handles once at build/init time, precomputes Engram compressed prime-hash lookup tables, and binds norm weights into collective objects.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Exchanges IPC/MNNVL handles, binds norm weights, and builds Engram prime-hash buckets once at init (`M`-invariant). (*Tracked dimensions*: `Multi-Rank Setup`, `Static Init` (`M`-invariant))
- **Eligibility Condition**: Multi-rank collective targets (`multi_rank`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**27/49** Targets) — **50.0%** of eligible models / **57.4%** of eligible targets

- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **13/22** | `SM107`: **14/25** | `SM120`: **0/0**
- **Stratified by Parallelism**: `Attn-TP>1`: **20/33** | `DEP/ADP`: **6/10** | `Helix-CP`: **1/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Runtime-managed `MnnvlWorkspace` / `torch.distributed` handles (**20**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Zero Per-Step IPC Handle/Hash Overhead**: Exchanging IPC/multicast handles and building Engram prime-hash tables once at init removes runtime handle lookups and dynamic allocations.
- **Limitations, Resource Costs & Prerequisites**:
  - **Static Memory Reservation**: Pre-carves fixed-capacity IPC arenas at startup regardless of runtime batch size.
- **Composable With**: `Pure IPC Ring`, `Lamport AR`, `Async Engram Peer Exchange`, `Folded Hoist Router` (`tp4c1`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: dynamic per-step workspace allocation or runtime-only handle resolution.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `tp2ctx`, `dep2ctx`) | Build time for `M <= 48` MC AR & `M <= 16384` SP IPC rings | `mc_workspace.py`, `tp2ctx_ipc.py`, `tp4c1/runtime/comm.py` (single `cudaMalloc` + IPC exchange once) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Engram `dep <= 2048` / context `132 CTAs`; MegaMoE `M <= 8192` | `engram_hash.py` + `engram_table/table.py` (prime buckets & sharded MXFP8/MXFP4), `megamoe_workspace.py`, `megamoe_expert_slots.py` |
| `kimi_k31` | `sm_103__dep`, `tep`, `sm_107__dep16`, `tep8`, `helix8` | All decode & A2A steps | `rubin_comm.py`, `rubin_push_allreduce.py`, `expert_placement.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4`, `fp8_tp4` | Build time (`AR_MAX_TOKENS=1024`) | `comm.py`, `mhc_ar_boundary.py` (pre-bound norm/mHC weights) |
| `glm_moe_dsa` | `sm_103__tep4`, `tp8`, `sm_107__ht` | Build time for collective workspaces | `_lamport.py`, `post_moe_hop/workspace.py`, `ops/moe/megamoe.py` |
| `mistral_large4` | `tp` & `tep` (`sm_103`, `sm_107`) | Build time (`1 <= M <= 32768`) | `kernels/_lamport.py` |
