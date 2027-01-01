# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified SM103 DEP MoE combine op selecting Lamport, MNNVL AlltoAll, or NCCL by row count."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

from ..norm.fused_add_rmsnorm_quantize import add2_rmsnorm_fp8_quantize
from ._moe_workspace import MoeCommHandle, get_a2a, use_one_shot
from .a2a_moe_combine import a2a_moe_combine
from .lamport_moe_combine import lamport_moe_combine

_ML4_DEP4 = dict(world_size=4, hidden=6144, eps=1e-5, one_shot_max_rows=1024)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, eps=1e-5, one_shot_max_rows=1024)


def moe_combine_epilogue(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    eps: float,
    *,
    emit_fp8: bool = False,
    use_pdl: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse ``routed + shared`` with optional in-place residual add, RMSNorm, and FP8 quant."""
    if residual is None:
        routed.add_(shared)
        if emit_fp8:
            fp8_codes, fp8_scale = fp8_quantize_1x128_packed_ue8m0(routed)
            return routed, fp8_codes, fp8_scale
        return routed
    if routed.is_cuda and routed.shape[1] % 128 == 0:
        out, fp8_codes, fp8_scale, _ = add2_rmsnorm_fp8_quantize(
            routed, shared, residual, norm_weight, eps, emit_fp8=emit_fp8, use_pdl=use_pdl
        )
        if emit_fp8:
            assert fp8_codes is not None and fp8_scale is not None
            return out, fp8_codes, fp8_scale
        return out
    routed.add_(shared)
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    out, _ = flashinfer_fused_add_rmsnorm(routed, residual, norm_weight, eps, use_pdl=pdl)
    if emit_fp8:
        fp8_codes, fp8_scale = fp8_quantize_1x128_packed_ue8m0(out)
        return out, fp8_codes, fp8_scale
    return out


class MoeCombine(OpWrapper):
    """Combine expert partials across attention-DP ranks, add ``shared``, and optionally update
    ``residual`` in place and apply RMSNorm.

    Main path (``use_one_shot(counts, comm)``): single-launch fused
    :data:`lamport_moe_combine`. Large-step fallback: :data:`a2a_moe_combine` (when
    ``comm.a2a is not None``) or :data:`reducescatter`, followed by ``+ shared`` and optional
    in-place :data:`flashinfer_fused_add_rmsnorm`.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 one-shot Lamport combine with fused residual + RMSNorm (ragged <= 1024)",
            spec=dict(_ML4_DEP4, counts=(1024, 36, 36, 36), norm=True, backend="lamport"),
        ),
        Cell(
            why="dep4 large-step MNNVL AlltoAll combine with fused add + RMSNorm",
            spec=dict(_ML4_DEP4, counts=(1024,) * 4, norm=True, backend="a2a"),
        ),
        Cell(
            why="dep4 large-step NCCL reducescatter combine with fused add + RMSNorm (counts > 1024)",
            spec=dict(_ML4_DEP4, counts=(1025, 600, 128, 16), norm=True, backend="nccl"),
        ),
        Cell(
            why="dep8 two-node large-step MNNVL AlltoAll combine with fused add + RMSNorm",
            spec=dict(_ML4_DEP8, counts=(2048,) * 8, norm=True, backend="a2a"),
        ),
        Cell(
            why="dep8 two-node large-step NCCL combine with fused add + RMSNorm (counts > 1024)",
            spec=dict(
                _ML4_DEP8, counts=(1025, 16, 64, 513, 1, 32, 128, 8), norm=True, backend="nccl"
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
        emit_fp8: bool = False,
        use_pdl: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_one_shot(counts, comm):
            out = lamport_moe_combine(
                partial, shared, residual, norm_weight, eps, counts, comm.lamport
            )
            if emit_fp8:
                fp8_codes, fp8_scale = fp8_quantize_1x128_packed_ue8m0(out)
                return out, fp8_codes, fp8_scale
            return out
        # MV2-EXCEPTION(op): shape-boundary fallback past one-shot crossover uses
        # a2a_moe_combine/reducescatter + fused add2_rmsnorm_fp8_quantize (or in-place add).
        a2a = get_a2a(comm)
        if a2a is not None:
            routed = a2a_moe_combine(partial, a2a)
        else:
            sizes = None if len(set(counts)) == 1 else list(counts)
            routed = reducescatter(partial, sizes, comm.dp_group, comm.dp_pg)
        return moe_combine_epilogue(
            routed, shared, residual, norm_weight, eps, emit_fp8=emit_fp8, use_pdl=use_pdl
        )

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
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if use_one_shot(counts, comm):
            return lamport_moe_combine.reference(
                partials, shared, residual, norm_weight, eps, counts, comm.lamport
            )
        if get_a2a(comm) is not None:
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
        emit_fp8: bool = False,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        if use_one_shot(counts, comm):
            lamport_moe_combine.is_valid(
                partial, shared, residual, norm_weight, eps, counts, comm.lamport
            )
            return
        assert (residual is None) == (norm_weight is None), "residual and norm_weight go together"
        if emit_fp8:
            assert shared.shape[1] % 128 == 0, (
                f"emit_fp8 requires hidden % 128 == 0, got {shared.shape[1]}"
            )
        a2a = get_a2a(comm)
        if a2a is not None:
            a2a_moe_combine.is_valid(partial, a2a)
        else:
            assert partial.shape == (sum(counts), comm.hidden) and partial.dtype == torch.bfloat16
        assert shared.shape == (counts[comm.lamport.rank], comm.hidden)
        if residual is not None:
            assert residual.shape == shared.shape and residual.is_contiguous()


moe_combine = MoeCombine()
