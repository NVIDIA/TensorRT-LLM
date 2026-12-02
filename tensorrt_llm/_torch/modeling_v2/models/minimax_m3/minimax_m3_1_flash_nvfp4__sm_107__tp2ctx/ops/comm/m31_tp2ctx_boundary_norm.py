# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP2 layer boundary: the all-reduce of the partial rows, the residual add and the RMSNorm, with the kernel
choice by rows (the fused all-reduce + norm, or the plain all-reduce and the NORMQ kernel that also writes the next
GEMM's MXFP8 input).

Not an entry of the family boundary op (``ops/comm/m3_boundary_allreduce_norm``): that op chooses between a multicast
all-reduce + RMSNorm kernel and the built-in fused all-reduce; this one has no multicast kernel and chooses between the
built-in fused all-reduce and the plain all-reduce followed by the family's NORMQ kernel, which also writes the MXFP8
(and FP32 / NVFP4) copies of the normed rows. Different kernels, so a separate op."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from tensorrt_llm._torch.distributed import AllReduce, AllReduceFusionOp, AllReduceParams
from tensorrt_llm._torch.modeling_v2._native import NoTarget
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m31_allreduce import m3_allreduce
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.utils import is_torch_compiling

__all__ = ["NORMQ_MIN_ROWS", "NormqCopies", "m31_tp2ctx_boundary_norm"]

#: TP2CTX_NORMQ (#20629 NORM_MXFP8, N1): the smallest boundary (rows) the NORMQ form takes.
NORMQ_MIN_ROWS = 1024


def _native(name: str):
    op = getattr(family_ops(), name, None)
    if op is None:
        raise NoTarget(f"MiniMax-M3.1-Flash tp2ctx: this build carries the target without {name}")
    return op


#: The family's NORMQ kernels, resolved once at import: residual add + RMSNorm + the MXFP8 copy of the normed rows
#: (CTXNORM_LB2: two CTAs per SM where hidden / 8 <= 768, the same bytes), and the form that also writes the normed
#: rows as float32 (and, given the experts' input scale, their NVFP4 copy).
_NORMQ = _native("minimax_m31_ctx_residual_rmsnorm_mxfp8")
_NORMQ_F32 = _native("minimax_m31_ctx_residual_rmsnorm_mxfp8_f32")


class NormqCopies(NamedTuple):
    """What the NORMQ form writes beside the normed rows."""

    #: The normed rows' MXFP8 copy (E4M3 + 128x4-swizzled UE8M0 scales): bit for bit ``mxfp8_quantize(normed, True)``.
    xq: torch.Tensor
    xsf: torch.Tensor
    #: The normed rows as float32 (``router_f32``): bit for bit ``normed.float()``.
    router_f32: Optional[torch.Tensor]
    #: Their NVFP4 copy at ``fp4_scale`` (unswizzled scales): bit for bit ``fp4_quantize(normed, fp4_scale, 16, False,
    #: False)``, the routed experts' own quantize_input.
    fp4: Optional[torch.Tensor]
    fp4_sf: Optional[torch.Tensor]


def _eager() -> bool:
    """An eager step or a breakable prefill graph (the Python hand-offs of the copies run with it); not a compiled
    trace, not another stream capture."""
    return not (
        is_torch_compiling()
        or torch.compiler.is_compiling()
        or (torch.cuda.is_current_stream_capturing() and not is_in_breakable_cuda_graph())
    )


class M31Tp2ctxBoundaryNorm(OpWrapper):
    """A TP2 layer boundary: ``updated = residual + sum_ranks(partial)``, ``normed = rmsnorm(updated) * norm_weight``;
    returns ``(normed, updated, copies)``.

    Collective (the TP group of ``comm``). Kernel by rows and execution mode: below ``NORMQ_MIN_ROWS`` rows, or in a
    compiled trace or a stream capture other than a breakable prefill graph, the built-in all-reduce fused with the
    residual add and the RMSNorm (``m3_allreduce`` with RESIDUAL_RMS_NORM, one kernel; ``copies`` None). From
    ``NORMQ_MIN_ROWS`` eager rows the plain all-reduce (``m3_allreduce``), then the family's NORMQ kernel, which adds
    the residual into the reduced rows in place (``updated`` is that buffer) and writes the normed rows' MXFP8 copy;
    with ``router_f32`` (a pre-MoE boundary) its form that also writes the normed rows as float32 and, given
    ``fp4_scale``, their NVFP4 copy (``copies``).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a 64-row generation step: the fused all-reduce + add + RMSNorm",
            spec=dict(world=2, m=64, hidden=6144, router_f32=False, fp4=False),
        ),
        Cell(
            why="NORMQ's first rows at a pre-attention boundary: the MXFP8 copy",
            spec=dict(world=2, m=1024, hidden=6144, router_f32=False, fp4=False),
        ),
        Cell(
            why="a 4096-row prefill chunk at a pre-MoE boundary: + the router's FP32 rows",
            spec=dict(world=2, m=4096, hidden=6144, router_f32=True, fp4=False),
        ),
        Cell(
            why="a pre-MoE boundary whose experts take NVFP4 (TRTLLM-gen MoE): + the NVFP4 copy",
            spec=dict(world=2, m=2048, hidden=6144, router_f32=True, fp4=True),
        ),
    )

    note = """
    The reduction order across ranks is the strategy's; `reference` sums the ranks' rows in fp32 in rank order, adds
    the residual (one bf16 rounding) and normalizes the rounded sum (one more). The copies are a function of the op's
    own normed rows (their contract is bit identity with the quantize of those rows); the test checks them against the
    quantize ops applied to the op's normed output.
    """

    def __call__(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        comm: AllReduce,
        router_f32: bool,
        fp4_scale: Optional[torch.Tensor],
    ):
        if (
            partial.dim() != 2
            or partial.shape[0] < NORMQ_MIN_ROWS
            or partial.dtype != torch.bfloat16
            or not _eager()
        ):
            normed, updated = m3_allreduce(
                partial,
                comm,
                AllReduceParams(
                    fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                    residual=residual,
                    norm_weight=norm_weight,
                    eps=eps,
                    trigger_completion_at_end=False,
                ),
            )
            return normed, updated, None
        reduced = m3_allreduce(partial, comm, AllReduceParams(fusion_op=AllReduceFusionOp.NONE))
        if router_f32:
            outs = _NORMQ_F32(reduced, residual.contiguous(), norm_weight, eps, fp4_scale, lb2=True)
            f32 = outs[5]
        else:
            outs = _NORMQ(reduced, residual.contiguous(), norm_weight, eps, True, lb2=True)
            f32 = None
        fp4, fp4_sf = (outs[3], outs[4]) if fp4_scale is not None else (None, None)
        return outs[0], reduced, NormqCopies(outs[1], outs[2], f32, fp4, fp4_sf)

    def reference(
        self,
        partial,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        comm: AllReduce,
        router_f32: bool,
        fp4_scale: Optional[torch.Tensor],
    ):
        """``partial``: every rank's partial in rank order (a collective's reference takes the group's inputs).
        Returns (normed, updated); ``comm``, ``router_f32`` and ``fp4_scale`` do not change them (see ``note`` for the
        copies)."""
        total = torch.stack([x.float() for x in partial]).sum(0)
        updated = (residual.float() + total).to(residual.dtype)
        h = updated.float()
        normed = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * norm_weight.float()
        return normed.to(residual.dtype), updated

    def is_valid(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        comm: AllReduce,
        router_f32: bool,
        fp4_scale: Optional[torch.Tensor],
    ) -> None:
        assert residual.shape == partial.shape, (
            "the residual must be the partial's full rows (gather it first)"
        )
        assert fp4_scale is None or router_f32, (
            "the NVFP4 copy comes with the pre-MoE (FP32) form only"
        )


m31_tp2ctx_boundary_norm = M31Tp2ctxBoundaryNorm()
