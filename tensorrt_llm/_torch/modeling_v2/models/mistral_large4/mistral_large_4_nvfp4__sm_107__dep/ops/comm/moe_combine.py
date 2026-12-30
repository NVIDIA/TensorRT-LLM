# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified SM107 DEP MoE combine op selecting Lamport, MNNVL AlltoAll, or NCCL by row count."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.a2a_moe_combine import (
    a2a_moe_combine,
)

from ..norm.fused_add_rmsnorm_quantize import add2_rmsnorm_fp8_quantize
from ._moe_workspace import MoeCommHandle, use_one_shot
from .lamport_moe_combine import lamport_moe_combine


def moe_combine_epilogue(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    emit_fp8: bool = False,
    use_pdl: bool = True,
):
    """Fused post-combine epilogue: ``residual += bf16(routed + shared)`` + RMSNorm (+ optional R128c4 FP8)."""
    o_bf16, fp8_codes, fp8_scale, _ = add2_rmsnorm_fp8_quantize(
        routed, shared, residual, norm_weight, eps, emit_fp8=emit_fp8, use_pdl=use_pdl
    )
    if emit_fp8:
        return o_bf16, fp8_codes, fp8_scale
    return o_bf16


_ML4_DEP4 = dict(world_size=4, hidden=6144, eps=1e-5, one_shot_max_rows=512)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, eps=1e-5, one_shot_max_rows=512)


class MoeCombine(OpWrapper):
    """Combine expert partials across attention-DP ranks, add ``shared``, and optionally update
    ``residual`` in place and apply RMSNorm.

    Main path (``max(counts) <= comm.one_shot_max_rows``): single-launch fused
    :data:`lamport_moe_combine`. Large-step fallback (``max(counts) > comm.one_shot_max_rows``):
    :data:`a2a_moe_combine` (when ``comm.a2a is not None``) or :data:`reducescatter`, followed by
    ``+ shared`` and optional in-place ``residual.add_`` + :data:`flashinfer_rmsnorm`.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 one-shot Lamport combine with fused residual + RMSNorm (counts <= 512)",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, norm=True, backend="lamport"),
        ),
        Cell(
            why="dep4 large-step MNNVL AlltoAll combine without norm (prefill, counts > 512)",
            spec=dict(_ML4_DEP4, counts=(1024,) * 4, norm=False, backend="a2a"),
        ),
        Cell(
            why="dep4 large-step NCCL reducescatter combine with residual + RMSNorm (counts > 512)",
            spec=dict(_ML4_DEP4, counts=(600, 513, 128, 16), norm=True, backend="nccl"),
        ),
        Cell(
            why="dep8 two-node large-step NCCL combine with residual + RMSNorm (counts > 512)",
            spec=dict(
                _ML4_DEP8, counts=(600, 16, 64, 513, 1, 32, 128, 8), norm=True, backend="nccl"
            ),
        ),
    )

    def __call__(
        self,
        partial: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        comm: MoeCommHandle,
        *,
        sparse_ids: Optional[torch.Tensor] = None,
        local_experts: int = 0,
    ) -> torch.Tensor:
        if use_one_shot(counts, comm):
            return lamport_moe_combine(
                partial,
                shared,
                residual,
                norm_weight,
                eps,
                counts,
                comm.lamport,
                sparse_ids=sparse_ids,
                local_experts=local_experts,
            )
        if comm.a2a is not None:
            routed = a2a_moe_combine(partial, comm.a2a)
        else:
            sizes = None if len(set(counts)) == 1 else list(counts)
            routed = reducescatter(partial, sizes, comm.dp_group, comm.dp_pg)
        routed.add_(shared)
        mlp = routed
        if residual is None:
            return mlp
        residual.add_(mlp)
        return flashinfer_rmsnorm(residual, norm_weight, eps)

    def reference(
        self,
        partials: Sequence[torch.Tensor],
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        comm: MoeCommHandle,
        hits: Optional[Sequence[torch.Tensor]] = None,
        *,
        sparse_ids: Optional[torch.Tensor] = None,
        local_experts: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if use_one_shot(counts, comm):
            return lamport_moe_combine.reference(
                partials,
                shared,
                residual,
                norm_weight,
                eps,
                counts,
                comm.lamport,
                sparse_ids=sparse_ids,
                local_experts=local_experts,
            )
        if comm.a2a is not None:
            assert hits is not None
            routed = a2a_moe_combine.reference(partials, hits)
        else:
            lo = sum(counts[: comm.lamport.rank])
            hi = lo + counts[comm.lamport.rank]
            acc = torch.zeros(shared.shape, dtype=torch.float32, device=shared.device)
            for part in partials:
                acc += part[lo:hi].float()
            routed = acc.to(torch.bfloat16)
        mlp = (routed.float() + shared.float()).to(torch.bfloat16)
        if residual is None:
            return mlp, None
        new_residual = (residual.float() + mlp.float()).to(torch.bfloat16)
        x = new_residual.double()
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return (x * inv * norm_weight.double()).to(torch.bfloat16), new_residual

    def is_valid(
        self,
        partial: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        comm: MoeCommHandle,
        *,
        sparse_ids: Optional[torch.Tensor] = None,
        local_experts: int = 0,
    ) -> None:
        if use_one_shot(counts, comm):
            lamport_moe_combine.is_valid(
                partial,
                shared,
                residual,
                norm_weight,
                eps,
                counts,
                comm.lamport,
                sparse_ids=sparse_ids,
                local_experts=local_experts,
            )
            return
        del sparse_ids, local_experts
        assert (residual is None) == (norm_weight is None), "residual and norm_weight go together"
        if comm.a2a is not None:
            a2a_moe_combine.is_valid(partial, comm.a2a)
        else:
            assert partial.shape == (sum(counts), comm.hidden) and partial.dtype == torch.bfloat16
        assert shared.shape == (counts[comm.lamport.rank], comm.hidden)
        if residual is not None:
            assert residual.shape == shared.shape and residual.is_contiguous()


moe_combine = MoeCombine()
