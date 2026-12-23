# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assign a replicated expert to its owner or its clockwise neighbor for this step."""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify_launch import QUERY_ROWS

if TYPE_CHECKING:
    from ...kernels.replica_router import BalancedSlotPlan, ReplicaRouterPlan

MAX_REPLICA_ROWS = 36
BALANCED_ROWS = range(5 * QUERY_ROWS, 10 * QUERY_ROWS + 1, QUERY_ROWS)


def replica_slots_reference(
    ids: torch.Tensor, rank: int, ranks: int, *, first_fit: bool = False
) -> torch.Tensor:
    """Compute flows from the excess over every contiguous ring segment ending at each owner."""
    counts = torch.bincount(ids.flatten().cpu().long(), minlength=256).tolist()
    tile = 16 if first_fit and ids.shape[0] > 64 else 8
    tiles = [(n + tile - 1) // tile for n in counts]
    local = 256 // ranks
    load = [sum(tiles[local * r : local * (r + 1)]) for r in range(ranks)]
    low = max((sum(load) + ranks - 1) // ranks, max(tiles))
    high = max(load)
    for i in range(8):
        cap = min(high, low + (i if i < 4 else 4 + max(high - low - 4, 0) * (i - 3) // 4))
        flow = [
            max(
                [0]
                + [sum(load[(r - j) % ranks] - cap for j in range(n)) for n in range(1, ranks + 1)]
            )
            for r in range(ranks)
        ]
        if all(f <= n for f, n in zip(flow, load)):
            break
    moved = [False] * 256
    after = load.copy()
    for owner, room in enumerate(flow):
        for e in reversed(range(local * owner, local * (owner + 1))):
            if tiles[e] > room:
                if first_fit:
                    continue
                break
            if tiles[e]:
                moved[e] = True
                room -= tiles[e]
                after[owner] -= tiles[e]
                after[(owner + 1) % ranks] += tiles[e]
    if first_fit and max(after) >= high:
        moved = [False] * 256
    slots = [
        e % local + local * move if (e // local + move) % ranks == rank else 255
        for e, move in enumerate(moved)
    ]
    return torch.tensor(slots, dtype=torch.int32, device=ids.device)[ids.long()]


class ErgoReplicaRouter(OpWrapper):
    """Select top-8 experts and assign each route to an owner or adjacent replica."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="bias sends the last owner's tiles to rank zero",
            spec=dict(tokens=9, ranks=16, rank=0, pdl=True),
        ),
        Cell(why="one token with tied scores", spec=dict(tokens=1, ranks=16, rank=0, pdl=False)),
        Cell(why="last single-row warp", spec=dict(tokens=23, ranks=8, rank=2, pdl=True)),
        Cell(
            why="interleaved warp with a partial pair",
            spec=dict(tokens=25, ranks=16, rank=4, pdl=True),
        ),
        Cell(why="full paired verification", spec=dict(tokens=36, ranks=8, rank=0, pdl=False)),
    )
    note = """Scores and weights use FP32. Ties prefer the lower ID. Assignment is integer
    arithmetic over top-8 route counts. Compare slots exactly and check weights against
    the high precision router, with the same rounding limit as the unfused path."""

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        plan: "ReplicaRouterPlan",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return plan.run(logits, bias, scale, rank)

    def is_valid(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        plan: "ReplicaRouterPlan",
    ) -> None:
        assert logits.is_cuda and logits.device == bias.device
        assert logits.dtype == bias.dtype == torch.float32
        assert logits.ndim == 2 and logits.shape[1] == 256 and bias.shape == (256,)
        assert 0 < logits.shape[0] <= MAX_REPLICA_ROWS
        assert logits.is_contiguous() and bias.is_contiguous()
        assert logits.data_ptr() % 16 == bias.data_ptr() % 16 == 0
        assert plan.ranks in (8, 16) and 0 <= rank < plan.ranks

    def reference(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        plan: "ReplicaRouterPlan",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .ergo_router import ergo_router

        ids, weights = ergo_router.reference(logits, bias, 8, scale)
        return replica_slots_reference(ids, rank, plan.ranks), weights


ergo_replica_router = ErgoReplicaRouter()


class ErgoBalancedSlots(OpWrapper):
    """Assign top-8 routes to rank-local slots, reserving 255 for remote experts.

    All ranks start from the same global expert IDs. A rank can move a whole
    expert to its right neighbor only if the peak tile count decreases.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="wrap from rank seven to rank zero", spec=dict(tokens=45)),
        Cell(why="a large expert does not fit the budget", spec=dict(tokens=63)),
        Cell(why="discard moves that would leave the peak unchanged", spec=dict(tokens=72)),
        Cell(why="full verification batch", spec=dict(tokens=90)),
    )

    def __call__(self, ids: torch.Tensor, rank: int, plan: "BalancedSlotPlan") -> torch.Tensor:
        return plan.run(ids, rank)

    def is_valid(self, ids: torch.Tensor, rank: int, plan: "BalancedSlotPlan") -> None:
        assert ids.is_cuda and ids.dtype == torch.int32 and ids.is_contiguous()
        assert ids.ndim == 2 and ids.shape[0] in BALANCED_ROWS and ids.shape[1] == 8
        assert 0 <= rank < 8

    def reference(self, ids: torch.Tensor, rank: int, plan: "BalancedSlotPlan") -> torch.Tensor:
        return replica_slots_reference(ids, rank, 8, first_fit=True)


ergo_balanced_slots = ErgoBalancedSlots()
