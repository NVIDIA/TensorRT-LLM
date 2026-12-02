# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router's float32 input: the MoE layer's BF16 rows widened to float32, with the kernel choice by rows."""

from __future__ import annotations

from typing import Callable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.utils import is_torch_compiling

__all__ = ["ROWS_MIN_TOKENS", "m31_tp2ctx_router_input_fp32"]

#: TP2CTX_ROUTER_CAST / GATE_CAST: from this many rows an eager step widens the rows with one vectorized pass (the
#: family's native ``minimax_m31_bf16_to_fp32``) instead of aten's dtype-converting copy; it covers a 1160-row tail
#: chunk.
ROWS_MIN_TOKENS = 1024


def _triton_cast() -> Callable[[torch.Tensor], torch.Tensor]:
    """The Triton prototype of the vectorized cast, for a family build without the native op."""
    import triton
    import triton.language as tl

    @triton.jit
    def _bf16_to_fp32_kernel(x_ptr, y_ptr, numel, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask).to(tl.float32), mask=mask)

    def cast(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        numel = x.numel()
        _bf16_to_fp32_kernel[(triton.cdiv(numel, 8192),)](x, out, numel, BLOCK=8192, num_warps=8)
        return out

    return cast


def _vector_cast() -> Callable[[torch.Tensor], torch.Tensor]:
    """The vectorized cast of ``ROWS_MIN_TOKENS`` rows and more: the family's native op when the build has it, else
    the Triton prototype. Decided once, at import."""
    native = getattr(family_ops(), "minimax_m31_bf16_to_fp32", None)
    return native if native is not None else _triton_cast()


_VECTOR_CAST = _vector_cast()


class M31Tp2ctxRouterInputFp32(OpWrapper):
    """``x.to(torch.float32)``: the MoE router's input rows (the normed BF16 rows of the pre-MoE boundary, hidden 6144)
    widened to float32 for the router GEMM, which runs in fp32.

    Kernel by rows and execution mode: an eager step (no stream capture other than a breakable prefill graph, no
    compiled trace) of at least ``ROWS_MIN_TOKENS`` contiguous BF16 rows runs one vectorized pass (the native
    ``minimax_m31_bf16_to_fp32``, or its Triton prototype on a build without it, decided at import); every other call
    runs aten's dtype-converting copy. BF16 -> FP32 is exact, so both write the same bits.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one decode row (aten's copy)", spec=dict(rows=1, hidden=6144)),
        Cell(
            why="64 DSpark verifies of 8 rows: the widest decode step (aten's copy)",
            spec=dict(rows=512, hidden=6144),
        ),
        Cell(why="the vectorized pass's first row count", spec=dict(rows=1024, hidden=6144)),
        Cell(
            why="a prefill chunk of 8192 rows (vectorized pass)", spec=dict(rows=8192, hidden=6144)
        ),
    )

    note = """
    A widening cast performs no rounding: the contract is bit identity with `x.float()`, NaN payloads and signed
    zeros included.
    """

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.dtype != torch.bfloat16
            or x.shape[0] < ROWS_MIN_TOKENS
            or not x.is_contiguous()
            or is_torch_compiling()
            or torch.compiler.is_compiling()
            or (torch.cuda.is_current_stream_capturing() and not is_in_breakable_cuda_graph())
        ):
            return x.to(torch.float32)
        return _VECTOR_CAST(x)

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        return x.float()


m31_tp2ctx_router_input_fp32 = M31Tp2ctxRouterInputFp32()
