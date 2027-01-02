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
BALANCED_ROWS = range(5 * QUERY_ROWS, 16 * QUERY_ROWS + 1, QUERY_ROWS)


def replica_slots_reference(
    ids: torch.Tensor,
    rank: int,
    ranks: int,
    *,
    first_fit: bool = False,
    table: torch.Tensor | None = None,
    tile: int | None = None,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute flows from the excess over every ring segment ending at each owner; a `table`
    lets only its replicated experts move, and `stats` adds the step's tiles and peak loads."""
    counts = torch.bincount(ids.flatten().cpu().long(), minlength=256).tolist()
    if tile is None:
        tile = 16 if first_fit else 8
    tiles = [(n + tile - 1) // tile for n in counts]
    local = 256 // ranks
    replica = [e % local + local for e in range(256)] if table is None else table.cpu().tolist()
    movable = [r >= 0 for r in replica]
    movable_tiles = [t if m else 0 for t, m in zip(tiles, movable)]
    load = [sum(tiles[local * r : local * (r + 1)]) for r in range(ranks)]
    spare = [sum(movable_tiles[local * r : local * (r + 1)]) for r in range(ranks)]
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
        if all(f <= n for f, n in zip(flow, spare)):
            break
    moved = [False] * 256
    after = load.copy()
    for owner, room in enumerate(flow):
        for e in reversed(range(local * owner, local * (owner + 1))):
            if not movable[e]:
                continue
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
        after = load
    if stats is not None:
        from ...kernels.replica_router import (
            STATS_PEAK_AFTER,
            STATS_PEAK_BEFORE,
            STATS_STEPS,
            STATS_TILES,
        )

        row = stats.cpu()
        row[:256] += torch.tensor(tiles, dtype=row.dtype)
        row[STATS_PEAK_BEFORE] += high
        row[STATS_PEAK_AFTER] += max(after)
        row[STATS_TILES] += sum(load)
        row[STATS_STEPS] += 1
        stats.copy_(row)
    slots = [
        (replica[e] if move else e % local) if (e // local + move) % ranks == rank else 255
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
        Cell(
            why="online replicas of half of each window",
            spec=dict(tokens=9, ranks=8, rank=1, pdl=True, replicas=16),
        ),
        Cell(
            why="online replicas with four paired verification blocks",
            spec=dict(tokens=36, ranks=8, rank=7, pdl=True, replicas=16),
        ),
        Cell(
            why="online replicas of half of each TP16 window",
            spec=dict(tokens=9, ranks=16, rank=0, pdl=True, replicas=8),
        ),
        Cell(
            why="online replicas with four TP16 verification blocks",
            spec=dict(tokens=36, ranks=16, rank=5, pdl=True, replicas=8),
        ),
    )
    note = """Scores and weights use FP32. Ties prefer the lower ID. Assignment is integer
    arithmetic over top-8 route counts. Compare slots exactly and check weights against
    the high precision router, with the same rounding limit as the unfused path.
    A dynamic plan's statistics row is compared exactly with the reference's."""

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        plan: "ReplicaRouterPlan",
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return plan.run(logits, bias, scale, rank, table, stats)

    def is_valid(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        plan: "ReplicaRouterPlan",
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
    ) -> None:
        assert logits.is_cuda and logits.device == bias.device
        assert logits.dtype == bias.dtype == torch.float32
        assert logits.ndim == 2 and logits.shape[1] == 256 and bias.shape == (256,)
        assert 0 < logits.shape[0] <= MAX_REPLICA_ROWS
        assert logits.is_contiguous() and bias.is_contiguous()
        assert logits.data_ptr() % 16 == bias.data_ptr() % 16 == 0
        assert plan.ranks in (8, 16) and 0 <= rank < plan.ranks
        assert (table is not None) == plan.dynamic == (stats is not None)

    def reference(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        plan: "ReplicaRouterPlan",
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .ergo_router import ergo_router

        ids, weights = ergo_router.reference(logits, bias, 8, scale)
        slots = replica_slots_reference(ids, rank, plan.ranks, table=table, stats=stats)
        return slots, weights


ergo_replica_router = ErgoReplicaRouter()


class ErgoBalancedSlots(OpWrapper):
    """Assign top-8 routes to rank-local slots, reserving 255 for remote experts.

    All ranks start from the same global expert IDs. A rank can move a whole
    expert to its right neighbor only if the peak tile count decreases. With `ready`
    (`SharedProjectionPlan.route_ready`), the assignment starts once the routing CTAs
    that wrote `ids` have counted themselves, before their launch ends.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="wrap from rank seven to rank zero", spec=dict(tokens=45)),
        Cell(why="a large expert does not fit the budget", spec=dict(tokens=63)),
        Cell(why="discard moves that would leave the peak unchanged", spec=dict(tokens=72)),
        Cell(why="full verification batch", spec=dict(tokens=90)),
        Cell(why="online replicas at capacity", spec=dict(tokens=90, replicas=16)),
        Cell(why="routes past one per thread", spec=dict(tokens=108)),
        Cell(why="online replicas of sixteen blocks", spec=dict(tokens=144, replicas=16)),
        Cell(
            why="online replicas of one block on eight-row tiles",
            spec=dict(tokens=9, replicas=16),
        ),
        Cell(
            why="online replicas of two blocks on eight-row tiles",
            spec=dict(tokens=18, replicas=16),
        ),
        Cell(
            why="online replicas of four blocks on eight-row tiles",
            spec=dict(tokens=36, replicas=8),
        ),
    )

    def __call__(
        self,
        ids: torch.Tensor,
        rank: int,
        plan: "BalancedSlotPlan",
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
        tile: int = 16,
        ready: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        return plan.run(ids, rank, table, stats, tile, ready)

    def is_valid(
        self,
        ids: torch.Tensor,
        rank: int,
        plan: "BalancedSlotPlan",
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
        tile: int = 16,
        ready: tuple[torch.Tensor, int] | None = None,
    ) -> None:
        assert ids.is_cuda and ids.dtype == torch.int32 and ids.is_contiguous()
        assert ids.ndim == 2 and ids.shape[1] == 8
        assert 0 <= rank < 8
        assert (table is not None) == plan.dynamic == (stats is not None)
        if plan.dynamic:
            assert tile in (8, 16) and 0 < ids.shape[0] <= BALANCED_ROWS[-1]
        else:
            assert tile == 16 and ids.shape[0] in BALANCED_ROWS
        if ready is not None:
            assert ready[1] > 0
            assert ready[0].dtype == torch.int32 and ready[0].device == ids.device

    def reference(
        self,
        ids: torch.Tensor,
        rank: int,
        plan: "BalancedSlotPlan",
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
        tile: int = 16,
        ready: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        return replica_slots_reference(
            ids, rank, 8, first_fit=True, table=table, tile=tile, stats=stats
        )


ergo_balanced_slots = ErgoBalancedSlots()
