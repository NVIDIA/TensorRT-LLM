# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL MNNVL fused all-reduce + residual + RMSNorm (+ FP8 quant / MoE fold)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.distributed.mnnvl_fused_allreduce import (
    SLOT_MAX_ROWS,
    TWO_SHOT_ROWS,
    MnnvlAllReduceNorm,
    _LamportTable,
)

from .._op import Arch, Cell, OpWrapper


def build_mnnvl_fused_allreduce(
    mapping,
    hidden_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> MnnvlAllReduceNorm:
    """Create a collective ``MnnvlAllReduceNorm`` runner for ``mapping`` (must be called in the
    same order by every rank of the TP group, outside CUDA-graph capture)."""
    from tensorrt_llm._torch.distributed.ops import get_or_scale_allreduce_mnnvl_workspace

    ws = get_or_scale_allreduce_mnnvl_workspace(mapping, dtype)
    table = _LamportTable(mapping, dtype)
    return MnnvlAllReduceNorm(mapping, ws["comm"], hidden_size, table)


class MnnvlFusedAllreduce(OpWrapper):
    """CuTe DSL MNNVL all-reduce + residual add + RMSNorm (+ optional FP8 quantization / MoE fold).

    Calls up to ``SLOT_MAX_ROWS`` (128) run the one-shot slot transport on its own multicast
    workspace; calls above ``SLOT_MAX_ROWS`` run the two-shot Lamport kernel on the engine's
    MNNVL triple-buffer workspace and ``buffer_flags``. From ``TWO_SHOT_ROWS`` (64) onward,
    the reduction and RMSNorm replay the two-shot kernel's arithmetic.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode M=1 one-shot slot transport, BF16 output",
            spec=dict(world=4, rows=1, hidden=4096, eps=1e-5, fp8=False),
        ),
        Cell(
            why="decode M=32 one-shot slot transport with FP8 quantized + BF16 norm output",
            spec=dict(world=4, rows=32, hidden=4096, eps=1e-5, fp8=True),
        ),
        Cell(
            why="mid-batch M=96 slot transport using two-shot reduction arithmetic",
            spec=dict(world=4, rows=96, hidden=4096, eps=1e-5, fp8=False),
        ),
        Cell(
            why="prefill M=256 two-shot Lamport kernel over shared MNNVL workspace",
            spec=dict(world=4, rows=256, hidden=4096, eps=1e-5, fp8=True),
        ),
    )

    note = f"""
    Wraps ``MnnvlAllReduceNorm`` (``kernels/blackwell/mnnvl_slot_allreduce_norm.py`` for
    ``rows <= {SLOT_MAX_ROWS}``, ``kernels/blackwell/mnnvl_allreduce_norm.py`` above; two-shot
    arithmetic starting at ``rows >= {TWO_SHOT_ROWS}``). Requires BF16 contiguous inputs,
    hidden size supported by ``MnnvlAllReduceNorm.is_supported``, and caller-built collective
    ``runner`` from :func:`build_mnnvl_fused_allreduce`.
    """

    def __call__(
        self,
        runner: MnnvlAllReduceNorm,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        x: Optional[torch.Tensor] = None,
        moe_fold: Optional[Tuple] = None,
        scale: Optional[torch.Tensor] = None,
        norm_out: bool = True,
        l2_prefetch: Optional[torch.Tensor] = None,
        fc2_lamport: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        return runner(
            residual=residual,
            norm_weight=norm_weight,
            eps=eps,
            x=x,
            moe_fold=moe_fold,
            scale=scale,
            norm_out=norm_out,
            l2_prefetch=l2_prefetch,
            fc2_lamport=fc2_lamport,
        )

    def reference(
        self,
        inputs_in_rank_order: Sequence[torch.Tensor],
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        scale: Optional[torch.Tensor] = None,
        norm_out: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """Collective exception: takes every rank's ``x`` in rank order."""
        total = torch.zeros_like(inputs_in_rank_order[0], dtype=torch.float32)
        for rank_x in inputs_in_rank_order:
            total = total + rank_x.float()
        res_out = (total.bfloat16().float() + residual.float()).bfloat16()
        r_f = res_out.float()
        rstd = torch.rsqrt(r_f.square().mean(dim=-1, keepdim=True) + eps)
        norm = (r_f * rstd * norm_weight.float()).bfloat16()
        if scale is None:
            return norm, res_out
        inv = 1.0 / scale.float()
        quant = (norm.float() * inv).to(torch.float8_e4m3fn)
        if norm_out:
            return norm, quant, res_out
        return quant, res_out

    def is_valid(
        self,
        runner: MnnvlAllReduceNorm,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        x: Optional[torch.Tensor] = None,
        moe_fold: Optional[Tuple] = None,
        scale: Optional[torch.Tensor] = None,
        norm_out: bool = True,
        l2_prefetch: Optional[torch.Tensor] = None,
        fc2_lamport: bool = False,
    ) -> None:
        del eps, l2_prefetch
        assert residual.dim() == 2 and residual.dtype == torch.bfloat16
        assert residual.is_cuda and residual.is_contiguous()
        m, hidden = residual.shape
        assert hidden == runner.hidden, f"expected hidden={runner.hidden}, got {hidden}"
        assert runner.supports_rows(m), f"MnnvlAllReduceNorm does not support rows={m}"
        assert (x is not None) ^ (moe_fold is not None), "specify exactly one of x or moe_fold"
        if x is not None:
            assert x.shape == residual.shape and x.dtype == torch.bfloat16 and x.is_cuda
        assert norm_weight.reshape(-1).shape == (hidden,)
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_cuda
        if scale is not None:
            assert scale.dtype == torch.float32 and scale.numel() == 1 and scale.is_cuda
        assert norm_out or scale is not None, "norm_out=False requires scale for FP8 output"
        if fc2_lamport:
            assert moe_fold is not None and not isinstance(moe_fold[0], torch.Tensor)


mnnvl_fused_allreduce = MnnvlFusedAllreduce()
