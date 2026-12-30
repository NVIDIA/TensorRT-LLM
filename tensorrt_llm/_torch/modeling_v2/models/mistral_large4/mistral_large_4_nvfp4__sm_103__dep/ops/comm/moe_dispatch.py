# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same dispatch routing as
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/comm/moe_dispatch.py; kept per-target because it
# imports target-local ._moe_workspace (lazy A2A + SM103 crossover) and .lamport_moe_dispatch.
"""Unified SM103 DEP MoE dispatch op selecting Lamport, MNNVL AlltoAll, or NCCL by row count."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.a2a_moe_dispatch import (
    a2a_moe_dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.allgather_list import (
    allgather_list,
)

from ._moe_workspace import MoeCommHandle, get_a2a, use_one_shot
from ._moe_workspace import build_moe_comm_handle as build_moe_comm_handle
from ._moe_workspace import moe_combine_payload as moe_combine_payload
from .lamport_moe_dispatch import lamport_moe_dispatch

_ML4_DEP4 = dict(world_size=4, hidden=6144, num_experts=128, top_k=4, one_shot_max_rows=1024)
_ML4_DEP8 = dict(
    world_size=8, nodes=2, hidden=6144, num_experts=128, top_k=4, one_shot_max_rows=1024
)


class MoeDispatch(OpWrapper):
    """Dispatch routed-expert inputs ``(codes, scales, ids, weights)`` across attention-DP ranks.

    Selects the transport by the load-fixed ``comm.one_shot_max_rows`` boundary and load-time
    large-step backend:
    - ``max(counts) <= comm.one_shot_max_rows`` -> :data:`lamport_moe_dispatch`;
    - ``max(counts) > comm.one_shot_max_rows`` and ``comm.a2a is not None`` ->
      :data:`a2a_moe_dispatch`;
    - otherwise -> per-tensor :data:`allgather` when ``comm.dp_pg`` is set with ragged ``counts``
      (because ``allgather_list_pg`` returns before ragged broadcasts land), or
      :data:`allgather_list` otherwise.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 one-shot Lamport dispatch for ragged counts up to 1024",
            spec=dict(_ML4_DEP4, counts=(1024, 36, 36, 36), backend="lamport"),
        ),
        Cell(
            why="dep4 large-step MNNVL AlltoAll dispatch above total-row crossover",
            spec=dict(_ML4_DEP4, counts=(1024,) * 4, backend="a2a"),
        ),
        Cell(
            why="dep4 large-step NCCL allgather_list dispatch (a2a=None, counts > 1024)",
            spec=dict(_ML4_DEP4, counts=(1025, 600, 128, 16), backend="nccl"),
        ),
        Cell(
            why="dep8 two-node large-step MNNVL AlltoAll dispatch above one-shot threshold",
            spec=dict(_ML4_DEP8, counts=(2048,) * 8, backend="a2a"),
        ),
        Cell(
            why="dep8 two-node large-step NCCL dispatch (counts > 1024)",
            spec=dict(_ML4_DEP8, counts=(1025, 16, 64, 513, 1, 32, 128, 8), backend="nccl"),
        ),
    )

    def __call__(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        comm: MoeCommHandle,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_one_shot(counts, comm):
            return lamport_moe_dispatch(
                codes,
                scales,
                ids,
                weights,
                counts,
                comm.lamport,
                local_experts=getattr(comm, "local_experts", 0),
            )
        scales_2d = scales.view(codes.shape[0], codes.shape[1] // 8)
        a2a = get_a2a(comm)
        if a2a is not None:
            out_codes, out_scales, out_ids, out_weights = a2a_moe_dispatch(
                codes, scales_2d, ids, weights, counts, a2a
            )
            return out_codes, out_scales.view(-1), out_ids, out_weights
        sizes = None if len(set(counts)) == 1 else list(counts)
        if comm.dp_pg is not None and sizes is not None:
            out_codes, out_scales, out_ids, out_weights = (
                allgather(t, sizes, comm.dp_group, comm.dp_pg)
                for t in (codes, scales_2d, ids, weights)
            )
        else:
            out_codes, out_scales, out_ids, out_weights = allgather_list(
                [codes, scales_2d, ids, weights], sizes, comm.dp_group, comm.dp_pg
            )
        return out_codes, out_scales.view(-1), out_ids, out_weights

    def reference(
        self,
        per_rank_inputs: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        counts: Sequence[int],
        comm: MoeCommHandle,
    ):
        if use_one_shot(counts, comm):
            return lamport_moe_dispatch.reference(
                per_rank_inputs,
                counts,
                comm.lamport,
                local_experts=getattr(comm, "local_experts", 0),
            )
        a2a = get_a2a(comm)
        if a2a is not None:
            per_rank_2d = [
                (c, s.view(c.shape[0], c.shape[1] // 8), i, w) for c, s, i, w in per_rank_inputs
            ]
            return a2a_moe_dispatch.reference(per_rank_2d, a2a.ep_rank, a2a.num_experts)
        per_rank_2d = [
            (c, s.view(c.shape[0], c.shape[1] // 8), i, w) for c, s, i, w in per_rank_inputs
        ]
        out_codes, out_scales, out_ids, out_weights = allgather_list.reference(
            per_rank_2d, None if len(set(counts)) == 1 else list(counts), comm.dp_group
        )
        return out_codes, out_scales.view(-1), out_ids, out_weights

    def is_valid(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        comm: MoeCommHandle,
    ) -> None:
        if use_one_shot(counts, comm):
            lamport_moe_dispatch.is_valid(codes, scales, ids, weights, counts, comm.lamport)
            return
        scales_2d = scales.view(codes.shape[0], codes.shape[1] // 8)
        a2a = get_a2a(comm)
        if a2a is not None:
            a2a_moe_dispatch.is_valid(codes, scales_2d, ids, weights, counts, a2a)
            return
        sizes = None if len(set(counts)) == 1 else list(counts)
        if comm.dp_pg is not None and sizes is not None:
            for t in (codes, scales_2d, ids, weights):
                allgather.is_valid(t, sizes, comm.dp_group, comm.dp_pg)
        else:
            allgather_list.is_valid(
                [codes, scales_2d, ids, weights], sizes, comm.dp_group, comm.dp_pg
            )


moe_dispatch = MoeDispatch()
