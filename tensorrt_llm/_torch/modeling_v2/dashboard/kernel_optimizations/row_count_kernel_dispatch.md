<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Row-Count / Token-Bucket Kernel Dispatch

## Introduction

Selects specialized kernels, precision paths, or collective protocols based on dynamic step token/row counts (`M`), rather than running one cuBLAS/all-reduce implementation across all batch sizes.

## Adoption Statistics

- **Models**: 9/13 (69.2%)
- **Targets**: 41/49 (83.7%)
- **Score**: 1.529
- **Adopted by**: `deepseek_v41` (3), `glm5_next` (2: `tp4` targets), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (4: `tp`/`tep`), `qwen3_5` (1), `qwen4_exp` (2).

## Implementation Differences

- **Declarative range registry + guardrails** (`minimax_m3`): registers `[min_rows, max_rows]` bounds in `FAST_PATHS` and raises `FastPathUnavailable` under `modeling_v2="require"` if prerequisites are missing.
- **Multi-tier kernel/precision ladders**: `qwen3_5` switches W4A16 CUDA-core GEMV (`<=4`) -> Marlin (`<=32/64`) -> W4A4; `qwen4_exp` switches GEMV (`<=4`) -> `low_m` -> `mid_rows` -> cuBLAS; `glm5_next/fp8_tp4` uses `(N, K, M)` lookup `_CHOICES`; `mistral_large4` switches one-shot (`<=3072`) vs. two-shot (`3073..32768`) Lamport AR.
- **In-C++ dispatch** (`glm5_next/nvfp4_tp4`): evaluates `AR_MAX_TOKENS`, `IDX_SPLIT_MIN_T`, and `ATTN_TILED_MIN` directly inside `StepProgram`.
