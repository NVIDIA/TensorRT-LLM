<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom H2D — Legacy `StepInputPack` / `stage_decode_inputs`

## Introduction

Batches per-step metadata H2D/D2D transfers between decode CUDA graph replays using the legacy `RuntimeHooks.pack_step_inputs`, `skip_unchanged_h2d`, or `stage_decode_inputs` interfaces (predating `CopyPlan`).

## Adoption Statistics

- **Models**: 3/13 (23.1%)
- **Targets**: 13/49 (26.5%)
- **Score**: 0.496

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`stage_decode_inputs=True`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server (`stage_decode_inputs=True`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 gen server (`stage_decode_inputs=True`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe=(4,2)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`step_input_pack_factory=InputCommitPack`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2, cuda_graph_config` set |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`pack_step_inputs`, `skip_unchanged_h2d`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server (`pack_step_inputs`, `skip_unchanged_h2d`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`pack_step_inputs`, `skip_unchanged_h2d`, `pack_in_graph`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (+ `h2d_changed_span`, `pack_step_epoch`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server | `sm_107`, M3.1, `dep` (4/8/16) |

## Implementation Differences

- **Lightweight staged decode inputs** (`deepseek_v41`): sets `RuntimeHooks.stage_decode_inputs=True` in `step_hooks.py`.
- **Full `StepInputPack` + unchanged skip** (`minimax_m3`): pairs `pack_step_inputs=True` with `skip_unchanged_h2d=True` and `h2d_changed_span` (and `InGraph` prologue scatter on SM107 targets).
- **Custom `InputCommitPack` factory** (`kimi_k3_vl/helix16`): replaces the default pack via `step_input_pack_factory` (`k3_ull_runtime.py`) to commit inputs in one arena kernel.
- **Migration note**: `AGENTS.md` designates these hooks legacy; new ModelCores should declare [`CopyPlan`](copy_plan.md).
