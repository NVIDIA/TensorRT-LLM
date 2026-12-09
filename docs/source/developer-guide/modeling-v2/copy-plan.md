<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Copy Plan (H2D / D2D Optimization)

## Introduction

Eliminates per-step host-to-device and device-to-device launch chains between decode CUDA graph replays by staging copies into a single pack (`CopyPlan`), skipping unchanged buffers (`DeviceCopyBuffer`), and optionally issuing the final scatter from the replayed graph's own prologue (`InGraph`). See also [Per-Step Device Copies: the Copy Plan](../device-copy-plan.md).

## Usage in Modeling V2

```python
from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopyPlan,
    CopySite,
    CopySiteEnum,
    DeviceCopyBuffer,
    Direction,
    InGraph,
)

# 1. Name model-specific copy sites and declare CopyPlan on the causal LM class
class MySite(CopySiteEnum):
    KV_TABLE = ("my.kv_table", Direction.H2D)

class MyModelingV2ForCausalLM(DecoderModelForCausalLM):
    copy_plan = CopyPlan(
        merge=frozenset({CopySite.INPUT_POSITION_IDS, CopySite.ATTN_KV_LENS, MySite.KV_TABLE}),
        flush_after=frozenset(),                    # add sites read eagerly before graph replay
        changed_span=frozenset({MySite.KV_TABLE}),  # stage only modified column spans per row
        parallel_scatter=True,
        final_flush=InGraph(early_copy=True),       # side copy stream + in-graph prologue scatter
    )

# 2. Skip unchanged uploads on the buffer owner side
kv_table_buf = DeviceCopyBuffer(dev_kv_table, site=MySite.KV_TABLE, pin_memory=True)
kv_table_buf.update(host_kv_table, changed_span=True)
```

## Reference

- **Decode CUDA graph replays & DWDP (`tensorrt_llm/_torch/pyexecutor/device_copy.py`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py`, `tensorrt_llm/_torch/modules/dwdp/`)**: `CopyPlan` is implemented in the shared decoder runner for per-step decode graph inputs (position IDs, KV/prompt lengths, graph static buffers, speculative Philox RNG seeds/offsets) and in DWDP weight prefetch plans.
- **Current Modeling V2 targets (`minimax_m3`, `deepseek_v41`, `glm_moe_dsa`)**: were authored before `CopyPlan` landed and still use the legacy `RuntimeHooks` switches (`pack_step_inputs`, `skip_unchanged_h2d`). No target under `modeling_v2/models/` declares `copy_plan` yet; new ModelCores should adopt `CopyPlan` directly instead of adding legacy users.

## Pitfalls & Notes

- Do not combine `copy_plan` with legacy `RuntimeHooks.pack_step_inputs` or `RuntimeHooks.skip_unchanged_h2d`; `check_one_copy_path` raises an error if both are enabled.
- Any merged site read by eager device work before graph replay must be listed in `flush_after` so the pack flushes in time (asserted by `device_copy.expect_landed` in check mode).
- Run tests with `TLLM_DEVICE_COPY_CHECK=1` to verify at runtime that no destination is touched before its flush and every `unchanged=True` skip matches device contents.
