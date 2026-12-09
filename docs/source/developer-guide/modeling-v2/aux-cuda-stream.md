<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Aux CUDA Stream

## Overview

Uses the engine-provided `aux_stream` and CUDA events to run independent work concurrently during CUDA graph capture, or to move stream-blocking copies off the main compute stream, while guarding tensor lifetimes with `record_stream` outside graph capture.

## Core Pattern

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

## Usage in Modeling V2

- **Operator concurrency** (`kimi_k31/ops/common/multi_stream.py`, `kimi_k3_vl/ops/common/sm107_streams.py`): `maybe_execute_in_parallel` / `fork_join` overlap MLA `bmm` with RoPE, KDA projections, and shared vs. routed MoE branches across `kimi_k31`, `kimi_k3_vl`, `deepseek_v41`, and `minimax_m3`.
- **SM partitioning via Green Contexts** (`minimax_m3/ops/green_partition.py`, `minimax_m3_1_flash_nvfp4__sm_107__dep/se_side.py`): splits device SMs (e.g. 184 main / 28 side) into disjoint streams so side-stream work cannot contend for SMs with persistent main-stream grids.
- **PDL-preserving copy forks** (`minimax_m3/m31_capture_fork.py`): forks `cudaMemcpy2DAsync` hidden-state capture copies onto a side stream and joins after the decoder stack so main-stream kernels keep their PDL edges.

## Pitfalls & Notes

- `do_multi_stream()` is only enabled by the engine around CUDA graph capture; eager steps and piecewise captures serialize both callables on the current stream.
- Outside graph capture and `torch.compile`, every CUDA tensor returned by `fn1` must call `record_stream(torch.cuda.current_stream())` so the allocator does not recycle its memory before the main stream consumes it. Ignore `ptr not found in ptr_info` errors when `cudaMallocAsync` wraps external allocations.
- Inside `BreakableCUDAGraph` (`catalog/graph/eager_on_graph.py`), having the capturing stream wait on a non-capturing stream is dropped by CUDA with a warning.
