# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark speculation and LM head items of the sm_103 DEP target.

* `install(model, limits)`: the step tail on this model's spec worker, drafter and heads (`tail.py`): the node
  vocab-parallel decode head and the fused head for the target verify head and the drafter head, the greedy verify and
  draft argmax, the drafter's MXFP8 projections, the fused Markov chain, and the one-launch verify / post /
  drafter glue.
* `reserve(device, limits)`: compiles the tail's Triton kernels outside graph capture.
* `msa_kv_update_op()`: the `RuntimeHooks.msa.kv_update` callable of the step prologue.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch

from ..limits import DepLimits

__all__ = ["install", "msa_kv_update_op", "reserve"]


def install(model, limits: DepLimits) -> Dict[str, str]:
    """Install the tail on `model` (after its weights load); the engagement of each item."""
    from . import tail

    return tail.install(model, limits)


def reserve(device: torch.device, limits: DepLimits) -> int:
    """Compile the tail's kernels on `device` outside graph capture. The vocab-parallel head allocates its buffers
    in its collective setup, in the first CUDA-graph warmup forward; nothing is allocated here. Returns 0 bytes."""
    del limits
    from . import tail_kernels

    if device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
        tail_kernels.warm_up(device)
    return 0


def msa_kv_update_op() -> Optional[Callable[..., bool]]:
    """The one-launch MSA KV-length correction for `RuntimeHooks.msa.kv_update`, or None without its op."""
    from . import prologue

    return prologue.msa_kv_update if prologue.available() else None
