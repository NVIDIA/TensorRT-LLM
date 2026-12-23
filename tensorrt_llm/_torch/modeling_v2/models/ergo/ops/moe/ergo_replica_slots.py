# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assign a replicated expert to its owner or its clockwise neighbor for this step."""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

if TYPE_CHECKING:
    from ...kernels.replica_router import ReplicaRouterPlan

MAX_REPLICA_ROWS = 36


def replica_slots_reference(ids: torch.Tensor, rank: int, ranks: int) -> torch.Tensor:
    """Compute flows from the excess over every contiguous ring segment ending at each owner."""
    counts = torch.bincount(ids.flatten().cpu().long(), minlength=256).tolist()
    tiles = [(n + 7) // 8 for n in counts]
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
    slots = [255] * 256
    for owner in range(ranks):
        suffix = 0
        for e in reversed(range(local * owner, local * (owner + 1))):
            suffix += tiles[e]
            moved = tiles[e] > 0 and suffix <= flow[owner]
            if (owner + moved) % ranks == rank:
                slots[e] = e % local + local * moved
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
