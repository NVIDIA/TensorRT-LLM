<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pure IPC (`Tp2ctxIpcWorkspace`) & One-Sided NVLink / Helix A2A

Eliminates `torch.distributed` / NCCL collective overhead via direct MPI/custom `IpcMemory` peer mappings, one-sided NVLink symmetric memory exchanges, and token-sparse Helix CP masking.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Multi-rank targets supporting pure IPC rings, NVLink one-sided EP A2A, Helix CP, or peer-memory exchange (`multi_rank`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**11/49** Targets) — **33.3%** of eligible models / **23.4%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx`, `dep2ctx`, `tp2` | Prefill sequence-parallel ring `M = 4097..16384` (`tp2` `SP_MIN=4097`, `tp2ctx` `5462..16384`) | `ops/comm/tp2ctx_ipc.py` (`Tp2ctxIpcWorkspace` without `torch.distributed`) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | `dep` Engram exchange `0 < M <= 2048` (`_ENGRAM_EXCHANGE_MAX_ROWS=2048`); `tep8` small `[rows, width]` shards | `engram_adp_exchange.py`, `engram_ll_allgather.py`, `engram_ll_allgather_pair.py` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16`, `helix8` | `dep`: EP A2A & ADP vocab-head exchange (`M <= 256`); `helix8`: CP8 partial exchange | `moe_a2a.py`, `group_exchange.py`, `lamport_group_exchange.py`, `adp_rows_exchange.py`, `rubin_helix_zero_or_empty_rows.py` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16_moetp16ep1` | All Helix CP generation tokens (`use_nccl_for_alltoall=False` on `helix16`) | `HelixAllToAllNative` + `common/helix_kv_mask.py` |
