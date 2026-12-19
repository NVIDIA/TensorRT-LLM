<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom H2D — `CopyPlan` (`device_copy.py`)

## Introduction

Replaces legacy `StepInputPack` and `skip_unchanged_h2d` hooks with a declarative `CopyPlan` (`tensorrt_llm/_torch/pyexecutor/device_copy.py`) that merges per-step H2D/D2D transfers into pinned staging buffers, skips unchanged uploads via `DeviceCopyBuffer`, and optionally executes the final scatter from the decode CUDA graph's own prologue (`InGraph`).

## Adoption Statistics

- **Models**: 0/13 (0.0%)
- **Targets**: 0/49 (0.0%)
- **Score**: 0.000

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| — | — | Not yet adopted by any `modeling_v2/models/` target (shared infrastructure ready in `pyexecutor/device_copy.py`, `DecoderRunner`, and `modules/dwdp/`) | Future / migrated ModelCores declaring `copy_plan = CopyPlan(...)` |

## Implementation Differences

- **Shared runtime vs. ModelCores**: `CopyPlan` is implemented and active in `tensorrt_llm/_torch/pyexecutor/device_copy.py`, `DecoderRunner`, and `tensorrt_llm/_torch/modules/dwdp/`, while existing `modeling_v2` targets remain on legacy `StepInputPack` / `stage_decode_inputs` hooks (`minimax_m3`, `deepseek_v41`, `kimi_k3_vl/helix16`).
- Per `AGENTS.md` and `docs/source/developer-guide/device-copy-plan.md`, new ModelCores must declare `copy_plan` rather than adding new `RuntimeHooks.pack_*` or `skip_unchanged_h2d` users (`check_one_copy_path` rejects mixing both).
