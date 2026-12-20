# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP2 large-message peer-memory all-reduce + residual + RMSNorm (+ FP8 quant)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.distributed.tp2_allreduce import Tp2AllReduceNorm
from tensorrt_llm.functional import AllReduceFusionOp

from .._op import Arch, Cell, OpWrapper

RESIDUAL_RMS_NORM = int(AllReduceFusionOp.RESIDUAL_RMS_NORM)
RESIDUAL_RMS_NORM_QUANT_FP8 = int(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8)
RESIDUAL_RMS_NORM_OUT_QUANT_FP8 = int(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8)


def build_tp2_allreduce_norm(mapping, hidden: int, max_tokens: int) -> Tp2AllReduceNorm:
    """Collectively allocate a ``Tp2AllReduceNorm`` peer-memory workspace for TP2 ``mapping``."""
    return Tp2AllReduceNorm(mapping, hidden, max_tokens)


class Tp2AllreduceNorm(OpWrapper):
    """2-rank peer-memory large-message all-reduce + residual add + RMSNorm (+ optional FP8 quant).

    Uses two landing buffers per rank (no multicast object needed; IPC inside one node,
    unicast MNNVL across nodes) and epoch-tagged flags so nothing needs clearing between calls.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP2 lower token boundary M=2048, BF16 output",
            spec=dict(world=2, rows=2048, hidden=4096, eps=1e-5, fusion_op=RESIDUAL_RMS_NORM),
        ),
        Cell(
            why="TP2 unaligned prefill M=3001 with FP8 output only",
            spec=dict(
                world=2,
                rows=3001,
                hidden=2048,
                eps=1e-5,
                fusion_op=RESIDUAL_RMS_NORM_QUANT_FP8,
            ),
        ),
        Cell(
            why="TP2 max_tokens prefill chunk M=4096 with both BF16 norm and FP8 output",
            spec=dict(
                world=2,
                rows=4096,
                hidden=4096,
                eps=1e-5,
                fusion_op=RESIDUAL_RMS_NORM_OUT_QUANT_FP8,
            ),
        ),
    )

    note = f"""
    Wraps ``Tp2AllReduceNorm`` (``kernels/blackwell/tp2_allreduce_norm.py``). Requires MPI,
    ``tp_size == 2``, contiguous CUDA BF16 tensors with ``{Tp2AllReduceNorm.MIN_TOKENS} <= rows
    <= max_tokens``, and ``hidden`` supported by ``Tp2WarpAllReduceNormKernel.supports_hidden``.
    """

    def __call__(
        self,
        runner: Tp2AllReduceNorm,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        fusion_op: AllReduceFusionOp | int = RESIDUAL_RMS_NORM,
        scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        return runner(x, residual, norm_weight, eps, AllReduceFusionOp(int(fusion_op)), scale)

    def reference(
        self,
        inputs_in_rank_order: Sequence[torch.Tensor],
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        fusion_op: AllReduceFusionOp | int = RESIDUAL_RMS_NORM,
        scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Collective exception: takes both TP2 ranks' ``x`` tensors in rank order."""
        total = (inputs_in_rank_order[0].float() + inputs_in_rank_order[1].float()).bfloat16()
        res_out = (total.float() + residual.float()).bfloat16()
        r_f = res_out.float()
        rstd = torch.rsqrt(r_f.square().mean(dim=-1, keepdim=True) + eps)
        norm = (r_f * rstd * norm_weight.float()).bfloat16()
        op = int(fusion_op)
        if op == RESIDUAL_RMS_NORM:
            return norm, res_out
        assert scale is not None
        quant = (norm.float() / scale.float()).to(torch.float8_e4m3fn)
        if op == RESIDUAL_RMS_NORM_OUT_QUANT_FP8:
            return norm, quant, res_out
        return quant, res_out

    def is_valid(
        self,
        runner: Tp2AllReduceNorm,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        fusion_op: AllReduceFusionOp | int = RESIDUAL_RMS_NORM,
        scale: Optional[torch.Tensor] = None,
    ) -> None:
        del eps
        op = AllReduceFusionOp(int(fusion_op))
        assert runner.supports(x, op, residual, norm_weight), (
            f"Tp2AllReduceNorm rejected shape={tuple(x.shape)} dtype={x.dtype} op={op}"
        )
        if int(fusion_op) != RESIDUAL_RMS_NORM:
            assert scale is not None and scale.dtype == torch.float32 and scale.numel() >= 1


tp2_allreduce_norm = Tp2AllreduceNorm()
