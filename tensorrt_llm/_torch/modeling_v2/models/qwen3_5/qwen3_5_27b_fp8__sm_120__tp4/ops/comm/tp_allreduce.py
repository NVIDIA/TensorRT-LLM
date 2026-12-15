# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP4 sum all-reduce (optionally fused with residual add + RMSNorm) on the catalog's trtllm allreduce op.

The catalog entry is certified on SM100/103; this subclass re-certifies the same op for the variant's deployment:
SM120 PCIe, TP4 in one node, hidden 5120 bf16 (``rms_norm_eps`` 1e-6). On PCIe the AUTO strategy resolves to NCCL
plus a separate norm kernel (there is no IPC one-shot path across PCIe-only peers); the call surface is unchanged.

Call signature (communicator arguments built once with ``allreduce_group_args(mapping)`` in the model's
``__init__`` and splatted at every call)::

    tp_allreduce(input, residual, norm_weight, scale, bias, op=..., eps=..., trigger_completion_at_end=False,
                 **allreduce_group_args(mapping)) -> (norm_out, residual_out)   # op = RESIDUAL_RMS_NORM
                                                  -> summed                      # op = NONE

Returns fresh tensors; ``input`` and ``residual`` are left untouched. ``norm_weight`` is applied as plain ``w`` (the
catalog RMSNorm), so a Gemma-style ``1 + w`` norm folds the 1 into the weight at load or uses the separate
``gemma_add_rmsnorm`` op after an ``op=NONE`` reduction.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import (  # noqa: F401
    AUTO,
    RESIDUAL_RMS_NORM,
    Allreduce,
    allreduce_group_args,
)
from tensorrt_llm.functional import AllReduceFusionOp

NONE = int(AllReduceFusionOp.NONE)

_CKPT = dict(hidden=5120, dtype=torch.bfloat16, eps=1e-6, strategy=AUTO)


class TpAllreduce(Allreduce):
    """``sum(input over the TP4 group)``; with ``op=RESIDUAL_RMS_NORM`` also ``residual_out = sum + residual``,
    ``norm_out = rmsnorm(residual_out) * norm_weight``. See the module docstring."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode, one token, fused residual+norm",
            spec=dict(world=4, rows=1, op=RESIDUAL_RMS_NORM, **_CKPT),
        ),
        Cell(
            why="decode batch of 16, fused",
            spec=dict(world=4, rows=16, op=RESIDUAL_RMS_NORM, **_CKPT),
        ),
        Cell(
            why="decode batch of 64, fused",
            spec=dict(world=4, rows=64, op=RESIDUAL_RMS_NORM, **_CKPT),
        ),
        Cell(
            why="prefill chunk of 2048, fused",
            spec=dict(world=4, rows=2048, op=RESIDUAL_RMS_NORM, **_CKPT),
        ),
        Cell(
            why="plain sum, 8 rows (embedding / unfused sites)",
            spec=dict(world=4, rows=8, op=NONE, **_CKPT),
        ),
    )


tp_allreduce = TpAllreduce()
allreduce = tp_allreduce
