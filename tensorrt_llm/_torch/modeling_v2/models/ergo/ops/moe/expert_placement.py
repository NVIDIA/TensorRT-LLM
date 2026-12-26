# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-following placement of routed experts over the eight ranks of the DEP8 native exchange.

Each layer swaps experts off its busiest rank every `_INTERVAL` steps; routed sums stay bit-exact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from ..comm.ergo_collective_join import ExpertShard
    from .context_experts import ContextExperts

_EXPERTS = 256
_RANKS = 8
_PER_RANK = _EXPERTS // _RANKS
# Exchange steps between rebalances; a rebalance synchronizes all ranks and moves weights.
_INTERVAL = 64
# Swaps per layer and rebalance; this bounds the weights one rebalance moves.
_MAX_SWAPS = 16
# A swap must lower the busiest rank by this share of the mean rank load; smaller gains chase noise.
_MIN_GAIN = 0.03
# Weight of the earlier counts at each rebalance, so the placement follows changes in traffic.
_DECAY = 0.5


def plan_swaps(
    load: np.ndarray, expert_at: np.ndarray, min_gain: float, ranks: int, max_swaps: int
) -> None:
    """Greedily swap slots of `expert_at` (slot -> expert, `ranks` equal windows) to lower the
    busiest rank's summed `load`, at most `max_swaps` times."""
    per_rank = len(expert_at) // ranks
    rank_of = np.arange(len(expert_at)) // per_rank
    for _ in range(max_swaps):
        slot_load = load[expert_at]
        per = np.bincount(rank_of, weights=slot_load, minlength=ranks)
        hi = int(np.argmax(per))
        best = None
        for lo in np.argsort(per, kind="stable"):
            if lo == hi or per[hi] - per[lo] <= min_gain:
                continue
            a = slot_load[hi * per_rank : (hi + 1) * per_rank]
            b = slot_load[lo * per_rank : (lo + 1) * per_rank]
            moved = a[:, None] - b[None, :]
            peak = np.maximum(per[hi] - moved, per[lo] + moved)
            i, j = np.unravel_index(int(np.argmin(peak)), peak.shape)
            if peak[i, j] < per[hi] - min_gain:
                best = (hi * per_rank + int(i), int(lo) * per_rank + int(j))
                break
        if best is None:
            return
        sa, sb = best
        expert_at[sa], expert_at[sb] = expert_at[sb], expert_at[sa]


class ExpertPlacement:
    """Expert-to-slot tables of the routed layers and the rebalancing that updates them."""

    def __init__(
        self, plan: ContextExperts, experts: dict[int, ExpertShard], max_rows: int
    ) -> None:
        """`experts` holds this rank's expert weights of each routed decoder layer, and `max_rows`
        bounds this rank's rows in one exchange step."""
        self._plan = plan
        self._rank = plan.ep_rank
        self._row = {layer: j for j, layer in enumerate(experts)}
        self._experts = list(experts.values())
        n = len(self._experts)
        device = self._experts[0].norm.device
        self._expert_at = np.tile(np.arange(_EXPERTS), (n, 1))
        self.slot_of = torch.arange(_EXPERTS, dtype=torch.int32, device=device).repeat(n, 1)
        self._counts = torch.zeros(n, _EXPERTS, dtype=torch.int64, device=device)
        self._ones = torch.ones(max_rows * 8, dtype=torch.int64, device=device)
        self._history = np.zeros((n, _EXPERTS))
        self._steps = 0
        self.moved = 0
        # Stage in the first half of the space after the inputs: the routed-token rings, which
        # only this rank's kernel writes. Peers write their combine rows at the end.
        local = plan.peer_buffers[self._rank]
        inputs_end = plan.weights.data_ptr() + plan.weights.nbytes - local.data_ptr()
        self._stage = (inputs_end + 4095) // 4096 * 4096
        self._expert_bytes = sum(t[0].nbytes for t in self._experts[0])
        self._stage_slots = (local.numel() - self._stage) // 2 // self._expert_bytes
        # A swap changes at most one slot of a rank.
        if self._stage_slots < _MAX_SWAPS:
            raise RuntimeError("The native expert workspace cannot stage one layer's swaps")

    def route(self, layer: int, ids: torch.Tensor, count: bool) -> torch.Tensor:
        """Slots of the int32 expert IDs `ids` of decoder layer `layer`. `count` records the
        routes for the next rebalance."""
        j = self._row[layer]
        flat = ids.view(-1)
        if count:
            self._counts[j].index_add_(0, flat, self._ones[: flat.numel()])
        return self.slot_of[j].index_select(0, flat).view(ids.shape)

    def step(self) -> None:
        """One exchange step; every rank calls this at the same step, before its layers."""
        self._steps += 1
        if self._steps % _INTERVAL == 0:
            self.rebalance()

    def rebalance(self) -> None:
        """Place the experts by the routes all ranks counted and move the swapped weights."""
        counts = sum(self._plan.group_comm.allgather(self._counts.cpu().numpy()))
        self._counts.zero_()
        self._history = _DECAY * self._history + counts
        before = self._expert_at.copy()
        for load, expert_at in zip(self._history, self._expert_at):
            plan_swaps(load, expert_at, _MIN_GAIN * load.sum() / _RANKS, _RANKS, _MAX_SWAPS)
        self._move(before)

    def _move(self, before: np.ndarray) -> None:
        """Move every slot whose expert differs from `before` (identical on all ranks)."""
        rounds, current, load = [], [], np.zeros(_RANKS, dtype=np.int64)
        for j in range(len(self._experts)):
            changed = np.nonzero(self._expert_at[j] != before[j])[0]
            if changed.size == 0:
                continue
            old_slot = np.argsort(before[j], kind="stable")
            transfers = [(j, int(old_slot[self._expert_at[j][s]]), int(s)) for s in changed]
            need = np.bincount(changed // _PER_RANK, minlength=_RANKS)
            # A layer's permutation moves in one round so no slot is overwritten before it is staged.
            if current and (load + need > self._stage_slots).any():
                rounds.append(current)
                current, load = [], np.zeros(_RANKS, dtype=np.int64)
            current += transfers
            load += need
        if current:
            rounds.append(current)
        for transfers in rounds:
            self._move_round(transfers)
            self.moved += len(transfers)
        if rounds:
            torch.cuda.current_stream().synchronize()
            inverse = np.argsort(self._expert_at, axis=1, kind="stable")
            self.slot_of.copy_(torch.from_numpy(inverse).to(torch.int32))
            logger.debug(f"Ergo expert placement: {self.moved} experts moved in total")

    def _parts(self, j: int, slot: int) -> list[torch.Tensor]:
        return [t[slot % _PER_RANK].reshape(-1).view(torch.uint8) for t in self._experts[j]]

    def _move_round(self, transfers: list[tuple[int, int, int]]) -> None:
        staged, count = {}, np.zeros(_RANKS, dtype=np.int64)
        for j, _, dst in transfers:
            rank = dst // _PER_RANK
            staged[(j, dst)] = int(count[rank])
            count[rank] += 1
        # No routed-expert kernel of a previous step may still use a ring or the weights.
        torch.cuda.current_stream().synchronize()
        self._plan.group_comm.barrier()
        for j, src, dst in transfers:
            if src // _PER_RANK == self._rank:
                peer = self._plan.peer_buffers[dst // _PER_RANK]
                offset = self._stage + staged[(j, dst)] * self._expert_bytes
                for part in self._parts(j, src):
                    peer[offset : offset + part.numel()].copy_(part)
                    offset += part.numel()
        torch.cuda.current_stream().synchronize()
        self._plan.group_comm.barrier()
        local = self._plan.peer_buffers[self._rank]
        for j, _, dst in transfers:
            if dst // _PER_RANK == self._rank:
                offset = self._stage + staged[(j, dst)] * self._expert_bytes
                for part in self._parts(j, dst):
                    part.copy_(local[offset : offset + part.numel()])
                    offset += part.numel()
