<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Vocab AllGather+Cast (`bf16 -> fp32`) & Last-Dim Gathers

Gathers sharded `[M, V/TP]` BF16 logits directly into coalesced `[M, V]` FP32 full-vocabulary buffers over multicast NVLink workspaces, or gathers dense feature/index rows along the last dimension.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Gathers `[M, V/TP]` BF16 logits directly into coalesced `[M, V]` FP32 buffers over multicast NVLink, avoiding an intermediate BF16 gather buffer + separate cast. (*Tracked dimensions*: `M`, `N (Vocab Width)`, `Parallelism (TP/ADP)`)
- **Eligibility Condition**: Multi-rank TP or ADP collective targets (`multi_rank`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**14/49** Targets) — **33.3%** of eligible models / **29.8%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 14 (4) | 14 (4) | 7 (3) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **6/22** | `SM107`: **9/25** | `SM120`: **0/0**
- **Stratified by Parallelism**: `Attn-TP>1`: **12/33** | `DEP/ADP`: **1/10** | `Helix-CP`: **1/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard `catalog/comm/allgather` + `logits.float()`, or vocab-sharded argmax/sample skipping gather (**33**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Intermediate `[M, V]` BF16 Gather Buffer**: Gathering `[M, V/TP]` BF16 shards directly into `[M, V]` FP32 buffers via multicast NVLink cuts 1 `[M, V]` HBM write+read and 1 cast launch.
- **Limitations, Resource Costs & Prerequisites**:
  - **`4×` FP32 Network/Write Scaling at High `M`**: Writing FP32 directly over large `V` saturates bandwidth once `M` grows past `~32..64`, where vocab-sharded sampling (`argmax`/Gumbel) avoids gathering `[M, V]` entirely.
- **Composable With**: `Multi-CTA Softmax & Deterministic Top-P`, `One-Shot Lamport / Multicast`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same sampling step): `Vocab-Sharded Verify & Gumbel-Max Sampling` (`M <= 48`, skips `[M, V]` AllGather completely).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (`sm_103`/`107` TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | Vocab-sharded verify/sampling steps (`M <= 48`) | `allgather_cast_kernel.py` (`bf16 -> fp32` multicast gather+cast), `allgather_bf16_kernel.py` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep`, `nvfp4` (`tep8`, `helix8`) | `M <= 32` / ADP vocab-parallel LM heads (`lamport_allgather` / `vocab_gather`) | `lamport_vocab_gather.py`, `lamport_allgather.py`, `adp_vocab_parallel_head.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Small-M TP4 last-dim gathers (`M <= 64`) | `tp4_allgather_lamport.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode QSA split index gather `1 <= M <= _INDEX_SPLIT_LAMPORT_ROWS` (`requests >= _INDEX_SPLIT_MIN_REQUESTS`) | `lamport_allgather__index_split.py` |
