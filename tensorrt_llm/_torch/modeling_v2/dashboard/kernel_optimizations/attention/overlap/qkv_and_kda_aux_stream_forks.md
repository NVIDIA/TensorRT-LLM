<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-Stream QKV / Indexer / KDA Forks

Runs independent attention/KDA projections, `w_uk` absorption, or batch-2 draft window FMHA concurrently across the main stream and `aux_stream`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | KDA decode/prefill `M <= 128` (`_MULTISTREAM_MAX_ROWS=128`) | `maybe_execute_in_parallel` (`qkvg` vs. `beta/g`) |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | KDA `M <= 128` (`_MULTISTREAM_MAX_ROWS=128`) | `maybe_execute_in_parallel` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | KDA `BFA` `M <= 128` (`_KDA_BFA_MULTISTREAM_MAX_ROWS=128`) | `fork_join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | KDA `BFA` `M <= 128` | `fork_join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | KDA `BFA` `M <= 128`, delayed join across projections | `fork` / delayed `join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | KDA `BFA` `M <= 128` | `fork` / delayed `join` (`sm107_streams.py`) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | MLA gate side-stream `M <= 128` (`_K3_MLA_GATE_SIDE_MAX_M=128`) | `fork` / `fork_join` |
| `kimi_k31` | All 7 `kimi_k31` targets | Decode & small-M steps (`do_multi_stream()`) | `maybe_execute_in_parallel` (`qkvg` vs. `beta/g`, MLA projections) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Decode `in_proj_qkvz` vs `in_proj_ba`; prefill `M >= 2048` (`_BA_FORK_MIN_ROWS=2048`) | `maybe_execute_in_parallel` in decode; raw CUDA events in prefill |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | DSpark batch-2 (`2` requests) window decode (`dspark_draft_fmha.py`) + ctx QKV/idx forks | Splits batch-2 draft FMHA across 2 streams |
| `minimax_m3` | `tp2ctx`, `dep2ctx`, M3/M3.1 TP targets | Decode/prefill (`q, k, v` vs. `idx_q, idx_k`) | `maybe_execute_in_parallel` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 64` (`kMlaForkMaxTokens=64`) inside C++ `StepProgram` | Dual-stream MLA fork inside `step.cpp` |
