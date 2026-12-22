# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assign a replicated expert to its owner or its clockwise neighbor for this step."""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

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
    """Map global top-8 expert IDs to this rank's 64 slots, or 255 for a remote route."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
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

    def __call__(self, ids: torch.Tensor, rank: int) -> torch.Tensor:
        out = torch.empty_like(ids)
        _ring_slots[(1,)](
            ids,
            out,
            ids.numel(),
            rank,
            EXPERTS=256,
            RANKS=8,
            ROWS_PER_TILE=8,
            BLOCK=triton.next_power_of_2(ids.numel()),
            num_warps=1,
        )
        return out

    def is_valid(self, ids: torch.Tensor, rank: int) -> None:
        assert ids.dtype == torch.int32 and ids.is_cuda and ids.is_contiguous()
        assert ids.ndim == 2 and ids.shape[1] == 8 and 0 < ids.shape[0] <= MAX_REPLICA_ROWS
        assert 0 <= rank < 8

    def reference(self, ids: torch.Tensor, rank: int) -> torch.Tensor:
        """Compute flows from the excess over every contiguous ring segment ending at each owner."""
        counts = torch.bincount(ids.flatten().cpu().long(), minlength=256).tolist()
        tiles = [(n + 7) // 8 for n in counts]
        load = [sum(tiles[32 * r : 32 * r + 32]) for r in range(8)]
        low = max((sum(load) + 7) // 8, max(tiles))
        high = max(load)
        for i in range(8):
            cap = min(high, low + (i if i < 4 else 4 + max(high - low - 4, 0) * (i - 3) // 4))
            flow = [
                max([0] + [sum(load[(r - j) % 8] - cap for j in range(n)) for n in range(1, 9)])
                for r in range(8)
            ]
            if all(f <= n for f, n in zip(flow, load)):
                break
        slots = [255] * 256
        for owner in range(8):
            suffix = 0
            for e in reversed(range(32 * owner, 32 * (owner + 1))):
                suffix += tiles[e]
                moved = tiles[e] > 0 and suffix <= flow[owner]
                if (owner + moved) % 8 == rank:
                    slots[e] = e % 32 + 32 * moved
        return torch.tensor(slots, dtype=torch.int32, device=ids.device)[ids.long()]


ergo_replica_slots = ErgoReplicaSlots()
