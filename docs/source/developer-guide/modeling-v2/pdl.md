<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Programmatic Dependent Launch (PDL)

## Overview

Allows a consumer kernel to launch early—preloading static weights or issuing non-binding L2 prefetches before `griddepcontrol.wait()`—and synchronize on `griddepcontrol.launch_dependents()` from the producer only when reading dynamic producer outputs.

## Core Pattern

```python
# 1. Target constant + routing check (kimi_k3_vl/ops/common/sm107_launch.py)
USE_PDL: Final[bool] = True  # routing.py declines target if TRTLLM_ENABLE_PDL != "1"

# 2. CuTe DSL kernel structure (qwen4_exp/ops/gemm/bf16_gemv_pdl.py)
@cute.kernel
def kernel(self, mA, mW, mOut, ...):
    # Safe before wait(): load static weights / issue non-binding L2 prefetch
    cute.copy(load_w, w_tile, w_reg)
    if const_expr(self.pdl):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
    # Read dynamic activation written by producer and store result
    cute.copy(load_a, a_tile, a_reg)
    ...

self.kernel(...).launch(grid=..., block=..., stream=stream, use_pdl=self.pdl)
```

## Usage in Modeling V2

- **Constant gating at route time** (`kimi_k3_vl/ops/common/sm107_launch.py`): SM107 targets hardcode `USE_PDL = True` and `routing.py` declines deployments that disable `TRTLLM_ENABLE_PDL`, avoiding per-layer env checks.
- **Static weight & index preloading** (`qwen4_exp`, `mistral_large4`): decode GEMVs, fused all-reduce + RMSNorm, and sparse indexer kernels load static weights or page indices ahead of `griddepcontrol_wait()`.
- **Early trigger + pre-wait prefetch** (`minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/idx_pdl.py`): fires `launch_dependents` immediately after the producer's own `griddepcontrol.wait()` instead of at kernel exit, while the reader L2-prefetches pages prior to waiting.

## Pitfalls & Notes

- Never read dynamic producer outputs (activations, updated KV cache) before `griddepcontrol.wait()`.
- Inside CUDA graphs, `memcpy` nodes (e.g. `cudaMemcpy2DAsync`) and external `wait_event` nodes strip the PDL edge from the next kernel; move such nodes off the chain (`m31_capture_fork.py`) or guard launch ordering (`spec_step_fold.py` `STORE_WAIT_BEFORE`).
- Treat PDL as a target constant checked once in `routing.py` rather than polling environment variables during `forward`.
