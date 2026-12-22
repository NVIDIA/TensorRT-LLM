# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assign a replicated expert to its owner or its clockwise neighbor for this step."""

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

if TYPE_CHECKING:
    from ...kernels.replica_router import ReplicaRouterPlan

MAX_REPLICA_ROWS = 36


@triton.jit
def _ring_slots(
    ids,
    slots,
    num_routes,
    rank,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    LOCAL: tl.constexpr = EXPERTS // RANKS
    offsets = tl.arange(0, BLOCK)
    live = offsets < num_routes
    ids_in = tl.load(ids + offsets, mask=live, other=0)
    units = tl.cdiv(tl.histogram(ids_in, EXPERTS, mask=live), ROWS_PER_TILE)
    by_rank = tl.reshape(units, [RANKS, LOCAL])
    load = tl.sum(by_rank, 1)
    low = tl.maximum(tl.cdiv(tl.sum(load, 0), RANKS), tl.max(units, 0))
    high = tl.max(load, 0)
    i = tl.arange(0, 8)
    cap = tl.minimum(
        high, low + tl.where(i < 4, i, 4 + tl.maximum(high - low - 4, 0) * (i - 3) // 4)
    )
    left = (tl.arange(0, RANKS) + RANKS - 1) % RANKS
    neighbors = tl.broadcast_to(left[None, :], [8, RANKS])
    flow = tl.full([8, RANKS], 0, tl.int32)
    for _ in tl.static_range(RANKS):
        flow = tl.maximum(0, load[None, :] + tl.gather(flow, neighbors, 1) - cap[:, None])
    # A rank can hand off its own tiles, never the tiles it receives from its other neighbor.
    feasible = tl.max((flow > load[None, :]).to(tl.int32), 1) == 0
    chosen = tl.min(tl.where(feasible, i, 8), 0)
    budget = tl.sum(tl.where((i == chosen)[:, None], flow, 0), 0)
    suffix = load[:, None] - tl.cumsum(by_rank, 1) + by_rank
    moved = tl.reshape((by_rank > 0) & (suffix <= budget[:, None]), [EXPERTS])
    e = tl.arange(0, EXPERTS)
    owner = e // LOCAL
    local_slot = tl.where((owner == rank) & ~moved, e % LOCAL, EXPERTS - 1)
    local_slot = tl.where(
        (owner == (rank + RANKS - 1) % RANKS) & moved, LOCAL + e % LOCAL, local_slot
    )
    tl.store(slots + offsets, tl.gather(local_slot, ids_in, 0), mask=live)


class ErgoReplicaSlots(OpWrapper):
    """Map global top-8 expert IDs to this rank's owner and replica slots, or 255 for a remote route."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="a TP16 verification block crossing from rank fifteen to rank zero",
            spec=dict(tokens=9, skew=True, ranks=16),
        ),
        Cell(
            why="one speculative verification block with the last owner's routes crossing to rank zero",
            spec=dict(tokens=9, skew=True),
        ),
        Cell(
            why="four verification blocks over an evenly populated ring",
            spec=dict(tokens=36, skew=False),
        ),
    )
    note = """Each expert's tiles stay on one of its two ranks for this step. All ranks see
    the same router IDs. A slot on another rank is excluded by the local expert kernel."""

    def __call__(self, ids: torch.Tensor, rank: int, ranks: int = 8) -> torch.Tensor:
        out = torch.empty_like(ids)
        _ring_slots[(1,)](
            ids,
            out,
            ids.numel(),
            rank,
            EXPERTS=256,
            RANKS=ranks,
            ROWS_PER_TILE=8,
            BLOCK=triton.next_power_of_2(ids.numel()),
            num_warps=1,
        )
        return out

    def is_valid(self, ids: torch.Tensor, rank: int, ranks: int = 8) -> None:
        assert ids.dtype == torch.int32 and ids.is_cuda and ids.is_contiguous()
        assert ids.ndim == 2 and ids.shape[1] == 8 and 0 < ids.shape[0] <= MAX_REPLICA_ROWS
        assert ranks in (8, 16) and 0 <= rank < ranks

    def reference(self, ids: torch.Tensor, rank: int, ranks: int = 8) -> torch.Tensor:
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
                    + [
                        sum(load[(r - j) % ranks] - cap for j in range(n))
                        for n in range(1, ranks + 1)
                    ]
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


ergo_replica_slots = ErgoReplicaSlots()


class ErgoReplicaRouter(OpWrapper):
    """Select top-8 experts and assign each route to an owner or adjacent replica."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="one TP16 verification block", spec=dict(tokens=9, ranks=16, rank=15, pdl=True)),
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
        return ergo_replica_slots.reference(ids, rank, plan.ranks), weights


ergo_replica_router = ErgoReplicaRouter()
