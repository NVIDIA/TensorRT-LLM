<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Index-K L2 Prefetch & Shared Consumer Schedule

Boosts L2 cache hit rate on paged KV / index-K reads and computes DeepGEMM/sparse metadata schedules once per step across consumer layers.

## Eligibility & Adoption Statistics

### Item 1: Index-K / KDA Weight L2 Prefetch (`idx_pdl.py` / `k3_l2_prefetch`)

- **Governing Hardware Principle & Dimensions**: Prefetches sparse index-K pages or KDA weights into L2 ahead of PDL wait at low `M`. (*Tracked dimensions*: `M` (`<= 16..48`), `L2 Footprint`, `Arch`)
- **Eligibility Condition**: SM100/103/107 decode targets (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**4/49** Targets) — **25.0%** of eligible models / **9.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (3) | 3 (2) | 0 | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **1/21** | `SM107`: **3/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard on-demand cache/weight fetches (**40**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `kimi_k3_vl`: `_KDA_L2_PREFETCH_MAX_ROWS = 16`.

### Item 2: Shared Cross-Layer Sparse Indexer Schedule (`csa2_consumer_schedule`)

- **Governing Hardware Principle & Dimensions**: Computes sparse index-K consumer metadata once per layer group and broadcasts to all sharing layers. (*Tracked dimensions*: `Sparse Indexer`, `Cross-Layer Sharing`, `M`)
- **Eligibility Condition**: Sparse-indexer targets supporting cross-layer KV/index sharing (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **14.3%** of eligible models / **8.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 3 (1) | 3 (1) | 3 (1) | 3 (1) | 3 (1) |

- **Stratified by Architecture**: `SM100`: **0/8** | `SM103`: **3/18** | `SM107`: **0/21** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Per-layer independent indexer schedule (**34**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Warms Sparse Pages in L2 & Deduplicates Schedule Metadata**: Index-K/KDA L2 prefetch hides initial pointer-chasing latency; broadcasting one `csa2_consumer_schedule` eliminates redundant metadata passes across sharing layers.
- **Limitations, Resource Costs & Prerequisites**:
  - **L2 Eviction & Cross-Layer Coupling**: Prefetching beyond ~`16..32` rows crowds out active cache lines; shared schedules assume uniform page sharing across the layer group.
- **Composable With**: `PDL Early Trigger`, `Cross-Rank & Draft Indexer Reuse`, `Compressed KV / NVFP4 Index-K`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: index-K/KDA L2 prefetch helps only at `M <= 16..32` before competing for L2 lines.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Decode generation steps | `idx_pdl.py` (L2-prefetches 6 index-K pages before PDL wait) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Decode/context steps (`step.n <= _PAGED_MAX_ROWS=4096`) | `csa2_consumer_schedule.py` + `csa2_logits_schedule.py` (computes schedule once per step across all consumer layers) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode attention-output tail steps | `attention_output_tail/prefetch.py` (off-path L2 weight prefetch) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `helix8_moetp2ep4` | KDA low-M steps `M <= 16` (`_KDA_L2_PREFETCH_MAX_ROWS=16`) | `k3_l2_prefetch.py` / `ull/prefetch.py` |
