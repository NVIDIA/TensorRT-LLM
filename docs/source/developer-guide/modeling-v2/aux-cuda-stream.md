<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Aux CUDA Stream

## Introduction

Uses the engine-provided `aux_stream` and CUDA events to run independent work concurrently during CUDA graph capture, or to move stream-blocking copies off the main compute stream, while guarding tensor lifetimes with `record_stream` outside graph capture.

## Usage in Modeling V2

```python
import torch

from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.utils import AuxStreamType

aux_stream = self.aux_stream_dict.get(AuxStreamType.Attention)
event0, event1 = torch.cuda.Event(), torch.cuda.Event()

if do_multi_stream() and aux_stream is not None:
    event0.record()
    res0 = fn0()
    with torch.cuda.stream(aux_stream):
        event0.wait()
        res1 = fn1()
        event1.record()
    event1.wait()
    if not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        res1.record_stream(torch.cuda.current_stream())
else:
    res0, res1 = fn0(), fn1()
```

## Reference

- **Decode & Prefill CUDA graph capture (`do_multi_stream()`)**:
  - **Shared vs. routed MoE**: `glm5_next` (`sm_100__default`, `sm_100__default_mtp_fused`), `glm_moe_dsa` (`sm_107__low_latency`), `kimi_k31`, `kimi_k3_vl`, `minimax_m3`, and `mistral_large4` (`sm_107__tp`) run shared experts concurrently with routed MoE via `maybe_execute_in_parallel` / `fork_join` (`kimi_k31/ops/common/multi_stream.py`, `kimi_k3_vl/ops/common/sm107_streams.py`).
  - **Projections, RoPE & cache updates**: `kimi_k31` and `kimi_k3_vl` overlap KDA `qkvg` vs. `(beta, g)`, MLA `w_uk` vs. RoPE/cache update, and `q` vs. `compressed_kv`; `qwen3_5` (`qwen3_8_27b_nvfp4__sm_120__tp1`) overlaps `in_proj_qkvz` vs. `in_proj_ba` in both Decode (`maybe_execute_in_parallel`) and Prefill above `_BA_FORK_MIN_ROWS` (explicit CUDA events); `minimax_m3` overlaps Q/K/V vs. indexer projections and speculative draft forks (`_m3_fc_fork`).
- **Decode MegaMoE SM isolation** (`minimax_m3/ops/green_partition.py`, `minimax_m3_1_flash_nvfp4__sm_107__dep/se_side.py`): uses CUDA Green Contexts on 212-SM devices (184 main / 28 side SM split) for 65–128-row decode buckets so side-stream shared experts cannot contend with persistent main-stream grids.
- **Decode Eagle3 capture fork** (`minimax_m3/m31_capture_fork.py`): forks `cudaMemcpy2DAsync` hidden-state capture copies onto a side stream during decode layers and joins after the decoder stack so main-stream kernels retain their PDL edges.

## Pitfalls & Notes

- `do_multi_stream()` is only enabled by the engine around CUDA graph capture; eager steps and piecewise captures serialize both callables on the current stream.
- Outside graph capture and `torch.compile`, every CUDA tensor returned by `fn1` must call `record_stream(torch.cuda.current_stream())` so the allocator does not recycle its memory before the main stream consumes it. Ignore `ptr not found in ptr_info` errors when `cudaMallocAsync` wraps external allocations.
- Inside `BreakableCUDAGraph` (`catalog/graph/eager_on_graph.py`), having the capturing stream wait on a non-capturing stream is dropped by CUDA with a warning.
