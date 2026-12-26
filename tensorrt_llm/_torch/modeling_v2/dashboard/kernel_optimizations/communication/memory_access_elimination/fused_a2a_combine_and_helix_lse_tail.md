<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused A2A Combine, Helix LSE Tail & Paired Peer Gather

Eliminates separate dispatch/combine barriers or attention reduction passes by folding EP combine into MoE FC2 epilogues, fusing Helix split-KV fold + V-proj + A2A + LSE merge, or pairing dual-shard peer gathers.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Folds EP combine into MoE FC2 epilogues or fuses Helix KV-fold + V-proj + A2A + LSE merge to eliminate intermediate HBM buffers and barriers. (*Tracked dimensions*: `M`, `Parallelism (EP/DEP/Helix)`, `Arch`)
- **Eligibility Condition**: EP/DEP, Helix CP, or Engram peer-exchange collective targets (`dep` or `helix` or `f == deepseek_v41`).
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**22/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (1), `glm_moe_dsa` (1), `gpt_oss` (1), `kimi_k31` (5), `kimi_k3_vl` (4), `minimax_m3` (2), `mistral_large4` (2), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**11/49** Targets) — **50.0%** of eligible models / **50.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (5) | 11 (5) | 7 (5) | 6 (4) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **0/7** | `SM103`: **3/11** | `SM107`: **8/14** | `SM120`: **0/0**
- **Stratified by Parallelism**: `Attn-TP>1`: **1/8** | `DEP/ADP`: **6/10** | `Helix-CP`: **4/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `NVLinkOneSided` A2A + `CUTEDSL` MoE / standard `HelixAllToAllNative` (**11**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Removes Intermediate A2A Combine & Helix Staging**: Fusing EP combine into FC2 or merging Helix KV-fold + V-proj + A2A + LSE merge eliminates extra launches and `[M, H]` staging buffers.
- **Limitations, Resource Costs & Prerequisites**:
  - **Topology & Buffer Coupling**: Binds MoE/Attention kernels directly to symmetric EP/Helix workspaces, making standalone fallback paths harder to swap.
- **Composable With**: `MEGAMOE_CUTEDSL`, `Async A2A Overlap`, `DFlash2 / Helix Draft Pages`, `16-CTA Sparse Decode` (`helix8/16`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: separate `NVLinkOneSided` A2A + `CUTEDSL` FC2, or standard `HelixAllToAllNative`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16`, `helix8` | `dep`: `M <= 256`; `helix8`: all CP generation tokens | `ep_moe_fused.py`, `w4a8_ep_moe_fused.py`, `rubin_dflash2_helix_combine.py` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16`, `dep16` | Helix CP generation steps; `dep16` MegaMoE steps | `helix_a2a_fused.py`, `k3_helix_tail.py`, `k3_helix_tail_ull.py`, `MEGAMOE_CUTEDSL` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | `dep`: `M <= 8192` MegaMoE combine; `tep8`: dual-shard Engram gather | `cute_dsl_megamoe_nvfp4.py`, `engram_ll_allgather_pair.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | MegaMoE DEP4/DEP16 generation (`M <= 192`+ buckets) | `MEGAMOE_CUTEDSL` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | MegaMoE DEP4/8/16 generation (`M <= _SM107_GENPHASE_MAX_TOKENS_PER_RANK`) | `RubinInferenceGenphaseMegaMoE` |
