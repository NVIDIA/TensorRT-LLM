<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Async Engram Peer Exchange & MegaMoE / Helix A2A Overlap

Runs Engram peer-memory exchanges or shared-expert MLPs concurrently on `aux_stream` while A2A transfers execute, or pipelines NVLink token dispatch/combine inside persistent MegaMoE and Helix tail kernels.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Multi-rank EP/DEP, Helix CP, or Engram exchange targets (`dep` or `helix` or `f == deepseek_v41`).
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**22/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (1), `glm_moe_dsa` (1), `gpt_oss` (1), `kimi_k31` (5), `kimi_k3_vl` (4), `minimax_m3` (2), `mistral_large4` (2), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**10/49** Targets) — **50.0%** of eligible models / **45.5%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | `dep` Engram exchange `0 < M <= 2048` (`_ENGRAM_EXCHANGE_MAX_ROWS`); `tep8` side programs (`ENGRAM_SIDE_MAX_PROGRAMS`) | `engram_adp_exchange.py`, `engram_ll_allgather_pair.py` on `aux_stream` |
| `deepseek_v41` / `kimi_k31` / `kimi_k3_vl` / `glm_moe_dsa` / `minimax_m3` | 6 `MEGAMOE_CUTEDSL` DEP targets | Generation DEP buckets (`M = 1..8192`) | Persistent dispatch + expert MMA + combine pipeline inside `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16` | Generation Helix CP steps | `k3_helix_tail.py`, `k3_helix_tail_ull.py` (pipelines split-KV partial exchange ahead of combine) |
