<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Warmup / Build-Time Kernel Prewarming

## Introduction

Compiles and tunes shape- or split-K-parameterized kernels (`prime` / `prewarm` / `_prime_ladder`) during `post_load_weights` or model warmup, preventing first-request JIT stalls, CUDA graph capture failures, and rank skew under attention DP.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 11/49 (22.4%)
- **Score**: 0.532

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`hc_mega_boundary.prime` + DeepGEMM/MegaMoE prewarm) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server (`hc_mega_boundary.prime`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 gen server (`hc_mega_boundary.prime`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe=(4,2)` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (MegaMoE/DeepGEMM warmup priming) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (MegaMoE bucket prewarm) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (bucket prewarm + `late_compile_detect`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server (bucket prewarm + `late_compile_detect`) | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server (bucket prewarm + `late_compile_detect`) | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash TP2 context server (bucket prewarm + `late_compile_detect`) | `sm_107`, M3.1, `tp2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server (bucket prewarm + `late_compile_detect`) | `sm_107`, M3.1, `dep2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (bucket prewarm + `late_compile_detect`) | `sm_107`, M3.1, `dep` (4/8/16) |

## Implementation Differences

- **DeepGEMM / split-K kernel priming** (`deepseek_v41` `hc_mega_boundary.py`, `glm_moe_dsa/ht`): triggers compilation across row buckets and split-K factors at load/warmup time.
- **Prewarm + late-compile guard** (`minimax_m3_1`): combines bucket prewarming with `RuntimeHooks.late_compile_detect` to surface any unprimed kernel compiled after warmup.
- **MegaMoE warmup** (`kimi_k3_vl/dep16`): prewarms bucketed CuTe DSL MegaMoE kernels before serving traffic.
