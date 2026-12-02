# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TF32 router's BF16 -> FP32 input cast of this target, with its kernel choice by rows and execution mode."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.utils import is_torch_compiling

__all__ = ["MIN_ROWS", "m31_dep2ctx_router_input_fp32"]

#: DEP2CTX_ROUTER_CAST: from this many rows (the 1160-row tail chunk included) the family's vectorized cast runs.
MIN_ROWS = 1024

# Resolved once at import; a build without it declines the target at import (modeling._NativeOps, NoTarget).
_CAST = getattr(family_ops(), "minimax_m31_bf16_to_fp32", None)


class M31Dep2ctxRouterInputFp32(OpWrapper):
    """``x.to(torch.float32)`` of the TF32 router's BF16 rows, by rows and execution mode: the family's one-pass
    vectorized cast (``minimax_m31_bf16_to_fp32``) for at least ``MIN_ROWS`` contiguous BF16 rows of an eager or
    breakable-capture call; aten's dtype-converting copy for fewer rows, another layout or dtype, a compiled trace or
    another capture. BF16 -> FP32 is exact, so both kernels write the same bits."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="below the cast op's floor (1023 rows): aten's copy", spec=dict(rows=1023)),
        Cell(why="the cast op's first row count (1024)", spec=dict(rows=1024)),
        Cell(
            why="the prefill tail chunk (1160 rows), not a multiple of the cast's vector",
            spec=dict(rows=1160),
        ),
        Cell(why="a full prefill chunk (16384 rows)", spec=dict(rows=16384)),
    )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.dtype != torch.bfloat16
            or x.shape[0] < MIN_ROWS
            or not x.is_contiguous()
            or is_torch_compiling()
            or torch.compiler.is_compiling()
            or (torch.cuda.is_current_stream_capturing() and not is_in_breakable_cuda_graph())
        ):
            return x.to(torch.float32)
        return _CAST(x)

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        return x.float()


m31_dep2ctx_router_input_fp32 = M31Dep2ctxRouterInputFp32()
