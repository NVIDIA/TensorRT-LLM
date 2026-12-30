# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduce-scatter the attention-DP expert partials in one-shot Lamport stores, adding the
shared expert and, on request, the residual and the next layer's RMSNorm."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm import _moe_lamport_kernel as _k
from ._moe_workspace import MoeCommWorkspace

#: The most ranks the kernel's row counts address.
_MAX_WORLD = 8

_ML4_DEP4 = dict(world_size=4, hidden=6144, eps=1e-5, max_rows=512)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, eps=1e-5, max_rows=512)
_MOE_LAYERS = 71


class LamportMoeCombine(OpWrapper):
    """This rank's rows of the sum over ranks of ``partial``, plus ``shared``; with ``residual``,
    also the residual add and the RMSNorm the next layer reads.

    ``partial`` is bf16 ``[sum(counts), hidden]``, this rank's expert window's output over every
    rank's rows in rank order; ``shared`` bf16 ``[counts[rank], hidden]``. The sum over ranks is
    fp32 in rank order, rounded once to bf16 (``routed``), and ``mlp = bf16(routed + shared)``.
    Without ``residual`` (and ``norm_weight``) returns ``mlp``. With them, ``residual`` becomes
    ``bf16(residual + mlp)`` in place and the return is ``rmsnorm(residual) * norm_weight``, fp32
    arithmetic rounded once.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 decode graph at 1 row/rank with fused residual and RMSNorm, 71 sites",
            spec=dict(_ML4_DEP4, counts=(1,) * 4, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep4 decode graph at 128 rows/rank with fused residual and RMSNorm, 71 sites",
            spec=dict(_ML4_DEP4, counts=(128,) * 4, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep4 eager ragged counts without norm (prefill form)",
            spec=dict(_ML4_DEP4, counts=(512, 1, 16, 257), norm=False),
        ),
        Cell(
            why="dep4 bf16 bit patterns including -0.0 and infinities",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, norm=False, payload="bits"),
        ),
        Cell(
            why="dep8 two-node decode graph at 16 rows/rank with fused residual and RMSNorm",
            spec=dict(_ML4_DEP8, counts=(16,) * 8, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep8 two-node eager ragged counts with fused residual and RMSNorm",
            spec=dict(_ML4_DEP8, counts=(512, 1, 16, 257, 1, 40, 300, 3), norm=True),
        ),
        Cell(
            why="dep4 sparse combine skipping zero-hit peer rows (local_experts=32, topk=4)",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, norm=True, local_experts=32, topk=4),
        ),
        Cell(
            why="dep8 two-node sparse combine skipping zero-hit peer rows (local_experts=16, topk=4)",
            spec=dict(_ML4_DEP8, counts=(32,) * 8, norm=True, local_experts=16, topk=4),
        ),
        Cell(
            why="dep4 multi-round tiled combine past workspace.max_rows=512 with trailing ack sync",
            spec=dict(_ML4_DEP4, counts=(600, 16, 128, 513), norm=False),
        ),
    )

    note = """
    Transport: ``_moe_lamport_kernel.combine_kernel`` over the ``MoeCommWorkspace`` shared with
    ``lamport_moe_dispatch``. Each rank stores every peer's rows of its partial into that peer's
    slot region over NVLink and reduces its own rows in strict ascending rank order in fp32
    (4-peer parallel poll waves), rounding once to bf16 before adding ``shared`` and optional
    residual + RMSNorm.

    Preconditions match ``lamport_moe_dispatch``: collective, matching ``counts`` on all ranks,
    ``max(counts) <= workspace.max_rows``, contiguous inputs, and ``residual`` must not alias
    other read operands.
    """

    def __call__(
        self,
        partial: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
        *,
        sparse_ids: Optional[torch.Tensor] = None,
        local_experts: int = 0,
    ) -> torch.Tensor:
        hidden = partial.shape[1]
        norm = residual is not None
        out = torch.empty_like(shared)
        padded = [int(c) for c in counts] + [0] * (_MAX_WORLD - len(counts))
        widest = max(counts)
        tile_rows = workspace.max_rows
        multi_round = widest > tile_rows
        sync_ack = multi_round or min(counts) == 0
        region = workspace.region_words
        ack_off = workspace.ack_off
        use_sparse = sparse_ids is not None and local_experts > 0
        eff_local = int(local_experts) if use_sparse else 0
        eff_topk = int(sparse_ids.shape[1]) if use_sparse else 0
        buf_i16 = workspace.buffer.view(torch.int16)
        block = triton.next_power_of_2(hidden)
        for row_off in range(0, max(widest, 1), tile_rows):
            round_widest = max(0, min(tile_rows, widest - row_off))
            programs = min(max(workspace.world * round_widest, 1), workspace.programs)
            _k.combine_kernel[(programs,)](
                partial,
                shared,
                residual if norm else shared,
                residual if norm else out,
                norm_weight if norm else shared,
                out,
                buf_i16,
                workspace.peers,
                workspace.state,
                workspace.rank,
                *padded,
                region,
                eps,
                sparse_ids if use_sparse else workspace.state,
                row_off,
                tile_rows,
                ack_off,
                H=hidden,
                WORLD=workspace.world,
                BLOCK=block,
                NORM=norm,
                LOCAL_EXPERTS=eff_local,
                TOPK=eff_topk,
                SYNC_ACK=sync_ack,
                num_warps=8,
            )
        return out

    def reference(
        self,
        partials: Sequence[torch.Tensor],
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
        *,
        sparse_ids: Optional[torch.Tensor] = None,
        local_experts: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``(out, new_residual)``: ``new_residual`` None without ``residual``, which is not
        modified.

        ``partials`` is every rank's partial in rank order (the collective exception to mirroring
        ``__call__``). The sum is fp32 in rank order over this rank's rows, every -0.0 a peer
        sends taken as +0.0; when ``sparse_ids`` and ``local_experts > 0`` are provided, a peer's
        contribution is included only for rows routing at least one expert into that peer's
        ``[p * local_experts, (p + 1) * local_experts)`` window. The norm is fp64 and rounds once."""
        lo = sum(counts[: workspace.rank])
        hi = lo + counts[workspace.rank]
        use_sparse = sparse_ids is not None and local_experts > 0
        own_ids = sparse_ids[lo:hi] if use_sparse else None
        acc = torch.zeros(shared.shape, dtype=torch.float32, device=shared.device)
        for p, part in enumerate(partials):
            block = part[lo:hi].float()
            if p != workspace.rank:
                block = torch.where(block == 0, torch.zeros_like(block), block)
            if use_sparse:
                lo_e = p * local_experts
                hi_e = lo_e + local_experts
                hit = ((own_ids >= lo_e) & (own_ids < hi_e)).any(dim=-1, keepdim=True)
                block = torch.where(hit, block, torch.zeros_like(block))
            acc += block
        mlp = (acc.to(torch.bfloat16).float() + shared.float()).to(torch.bfloat16)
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
        workspace: MoeCommWorkspace,
        *,
        sparse_ids: Optional[torch.Tensor] = None,
        local_experts: int = 0,
    ) -> None:
        assert len(counts) == workspace.world <= _MAX_WORLD, (len(counts), workspace.world)
        assert max(counts) > 0, "at least one rank must combine a row"
        assert partial.shape == (sum(counts), workspace.hidden), (
            f"partial {tuple(partial.shape)} must be every rank's rows, "
            f"({sum(counts)}, {workspace.hidden})"
        )
        assert shared.shape == (counts[workspace.rank], workspace.hidden), (
            "shared must be this rank's rows"
        )
        assert workspace.max_rows > 0 and min(counts) >= 0, (workspace.max_rows, counts)
        if max(counts) > workspace.max_rows or min(counts) == 0:
            assert workspace.region_words > workspace.ack_off, (
                f"tiled/zero-row Lamport combine needs trailing ack words "
                f"(region={workspace.region_words}, ack_off={workspace.ack_off})"
            )
        assert local_experts >= 0, f"local_experts must be non-negative, got {local_experts}"
        if sparse_ids is not None or local_experts > 0:
            assert sparse_ids is not None and local_experts > 0, (
                "sparse_ids and positive local_experts must be passed together"
            )
            assert (
                sparse_ids.dim() == 2
                and sparse_ids.shape[0] == sum(counts)
                and sparse_ids.shape[1] > 0
                and sparse_ids.dtype == torch.int32
                and sparse_ids.device == partial.device
                and sparse_ids.is_contiguous()
            ), (
                f"sparse_ids must be contiguous int32 [{sum(counts)}, topk] on {partial.device}, "
                f"got {sparse_ids.dtype} {tuple(sparse_ids.shape)} on {sparse_ids.device}"
            )
        assert (residual is None) == (norm_weight is None), "residual and norm_weight go together"
        if residual is not None:
            assert residual.shape == shared.shape and residual.is_contiguous()
        for t in (partial, shared):
            assert t.dtype == torch.bfloat16 and t.is_contiguous()


lamport_moe_combine = LamportMoeCombine()
