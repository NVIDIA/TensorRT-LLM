# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-following placement of routed experts over the ranks of the DEP16 or DEP32 generation
worker. Rank `r` holds the experts of slots `[n r, n r + n)`, `n = 256 / ranks`; routed sums stay
bit-exact on the fused expert path."""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING

import numpy as np
import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from .expert_placement import plan_swaps

if TYPE_CHECKING:
    from ..comm.ergo_collective_join import ExpertShard
    from .context_experts import DecodeExperts

_EXPERTS = 256
# Executor iterations between two folds of the route counts into the history.
_INTERVAL = 64
# Folds between two rebalances; a rebalance synchronizes all ranks and moves weights.
_REBALANCE = 4
# Weight of the earlier history at each fold, so the placement follows changes in traffic.
_DECAY = 0.95
# Swaps per layer and rebalance, at most the experts one staging round holds.
_MAX_SWAPS = 8
# A swap must lower the busiest rank by this share of the mean rank load; smaller gains chase noise.
_MIN_GAIN = 0.03


class DecodePlacement:
    """The expert-to-slot table and route counts of each routed layer, and the executor events
    that move experts between steps."""

    def __init__(self, plan: DecodeExperts, experts: dict[int, ExpertShard]) -> None:
        """`experts` holds this rank's expert weights of each routed decoder layer."""
        self._plan = plan
        self._rank = plan.ep_rank
        self._ranks = plan.ep_size
        self._per_rank = _EXPERTS // self._ranks
        self._experts = list(experts.values())
        n = len(self._experts)
        device = self._experts[0].norm.device
        self._expert_at = np.tile(np.arange(_EXPERTS), (n, 1))
        self._slot_of = torch.arange(_EXPERTS, dtype=torch.int32, device=device).repeat(n, 1)
        self._counts = torch.zeros((n, _EXPERTS), dtype=torch.int32, device=device)
        self._rows = {layer: (self._slot_of[j], self._counts[j]) for j, layer in enumerate(experts)}
        self._history = np.zeros((n, _EXPERTS))
        # Routes since the last rebalance and the run's busiest-rank ratios, for the log.
        self._window = np.zeros((n, _EXPERTS))
        self._ratios = np.zeros(3)
        self._snapshot = torch.zeros((n, _EXPERTS), dtype=torch.int32, pin_memory=prefer_pinned())
        self._event: torch.cuda.Event | None = None
        self._last: np.ndarray | None = None
        self._iterations = 0
        self.moved = 0
        self._stalled_ms = 0.0
        # Weights move through the workspace's per-launch region: after the route inputs,
        # before the paired shared expert's rows.
        local = plan.peer_buffers[self._rank]
        inputs_end = plan.weights.data_ptr() + plan.weights.nbytes - local.data_ptr()
        self._stage = (inputs_end + 4095) // 4096 * 4096
        stage_end = plan.pair.rows.data_ptr() - local.data_ptr()
        self._expert_bytes = sum(t[0].nbytes for t in self._experts[0])
        self._stage_slots = (stage_end - self._stage) // self._expert_bytes
        if self._stage_slots < 1:
            raise RuntimeError("The decode expert workspace cannot stage one expert")
        # A swap brings each of its two ranks one expert, so one layer's swaps stage in one round.
        self._max_swaps = min(_MAX_SWAPS, self._stage_slots)

    def rows(self, layer: int, count: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The slot table and, with `count`, the route counts of decoder layer `layer`."""
        slot_of, counts = self._rows[layer]
        return slot_of, counts if count else None

    # ExecutorEvents
    def after_warmup(self) -> None:
        """Statistics and the rebalance schedule count from the first served step."""
        torch.cuda.synchronize()
        self._last = self._counts.cpu().numpy().astype(np.int64) & 0xFFFFFFFF
        self._event = None
        self._iterations = 0
        self._history[:] = 0
        self._window[:] = 0
        self._ratios[:] = 0

    def before_overlap_loop(self) -> None:
        """Nothing to prepare: the first fold comes `_INTERVAL` iterations into the loop."""

    def at_shutdown(self) -> None:
        owners, placed, votes = self._ratios
        if self._rank == 0 and votes:
            logger.info(
                f"Ergo DEP{self._ranks} placement, whole run: busiest rank routes {owners / votes:.3f}x "
                f"the mean with static owners, {placed / votes:.3f}x placed; "
                f"{self.moved} experts moved, {self._stalled_ms:.0f} ms of moves"
            )

    def on_iteration(self, iteration: int) -> None:
        """Fold every `_INTERVAL` iterations; every `_REBALANCE` folds, vote and move experts."""
        self._iterations += 1
        if self._iterations % _INTERVAL:
            return
        self._fold()
        # Every rank reaches the vote at the same iterations, whatever happened locally.
        if self._iterations % (_INTERVAL * _REBALANCE) == 0:
            self._rebalance()
        self._take_snapshot()

    def _take_snapshot(self) -> None:
        with torch.inference_mode():
            self._snapshot.copy_(self._counts, non_blocking=True)
        self._event = torch.cuda.Event()
        self._event.record()

    def _fold(self) -> None:
        if self._event is None:
            return
        self._event.synchronize()
        now = self._snapshot.numpy().astype(np.int64) & 0xFFFFFFFF
        if self._last is not None:
            delta = (now - self._last) & 0xFFFFFFFF
            self._history = _DECAY * self._history + delta
            self._window += delta
        self._last = now

    def _rebalance(self) -> None:
        """Plan the same swaps on every rank from the summed histories and move their weights."""
        comm = self._plan.group_comm
        gathered = comm.allgather((self._history, self._window))
        # Summed in rank order on every rank: the same plan everywhere.
        total = sum(history for history, _ in gathered)
        self._record(sum(window for _, window in gathered))
        self._window[:] = 0
        after = self._expert_at.copy()
        for load, expert_at in zip(total, after):
            min_gain = _MIN_GAIN * load.sum() / self._ranks
            plan_swaps(load, expert_at, min_gain, self._ranks, self._max_swaps)
        digest = hashlib.sha256(after.tobytes()).hexdigest()
        if any(vote != digest for vote in comm.allgather(digest)):
            logger.warning(f"Ergo DEP{self._ranks} placement: ranks disagree on the plan; skipping")
            return
        if not np.array_equal(after, self._expert_at):
            self._move(after)

    def _record(self, window: np.ndarray) -> None:
        """Add the busiest rank's routes over the mean in `window`, with static owners and with
        this placement, to the run's ratios."""
        routes = window.sum(axis=1)
        live = routes > 0
        if not live.any():
            return
        mean = routes[live, None] / self._ranks
        # Slot s, on rank s // n, holds expert `_expert_at[s]`.
        slot_routes = np.take_along_axis(window, self._expert_at, axis=1)
        owners, placed = (
            (load[live].reshape(-1, self._ranks, self._per_rank).sum(axis=2) / mean)
            .max(axis=1)
            .mean()
            for load in (window, slot_routes)
        )
        self._ratios += (owners, placed, 1)
        if self._rank == 0:
            logger.debug(
                f"Ergo DEP{self._ranks} placement: busiest rank routes {owners:.3f}x the mean with static "
                f"owners, {placed:.3f}x placed; {self.moved} experts moved"
            )

    def _parts(self, j: int, slot: int) -> list[torch.Tensor]:
        return [t[slot % self._per_rank].reshape(-1).view(torch.uint8) for t in self._experts[j]]

    def _move(self, after: np.ndarray) -> None:
        """Move every slot whose expert differs between the current tables and `after`."""
        start = time.perf_counter()
        before = self._expert_at
        rounds, current, load = [], [], np.zeros(self._ranks, dtype=np.int64)
        for j in range(len(self._experts)):
            changed = np.nonzero(after[j] != before[j])[0]
            if changed.size == 0:
                continue
            old_slot = np.argsort(before[j], kind="stable")
            transfers = [(j, int(old_slot[after[j][s]]), int(s)) for s in changed]
            need = np.bincount(changed // self._per_rank, minlength=self._ranks)
            # A layer's permutation moves in one round so no slot is overwritten before it is staged.
            if current and (load + need > self._stage_slots).any():
                rounds.append(current)
                current, load = [], np.zeros(self._ranks, dtype=np.int64)
            current += transfers
            load += need
        if current:
            rounds.append(current)
        # No step may still read a slot or the workspace.
        torch.cuda.synchronize()
        with torch.inference_mode():
            for transfers in rounds:
                self._move_round(transfers)
            self._expert_at = after
            inverse = np.argsort(after, axis=1, kind="stable").astype(np.int32)
            self._slot_of.copy_(torch.from_numpy(inverse).to(self._slot_of.device))
        torch.cuda.synchronize()
        self._plan.group_comm.Barrier()
        self.moved += sum(map(len, rounds))
        self._stalled_ms += (time.perf_counter() - start) * 1000.0

    def _move_round(self, transfers: list[tuple[int, int, int]]) -> None:
        """Owners write each `(j, src, dst)` expert into the staging of slot `dst`'s rank, which
        copies it into the slot. Peers write their expert outputs into the same region, so every
        rank finishes its copies before any rank runs a step."""
        staged, count = {}, np.zeros(self._ranks, dtype=np.int64)
        for j, _, dst in transfers:
            rank = dst // self._per_rank
            staged[(j, dst)] = int(count[rank])
            count[rank] += 1
        comm, stream = self._plan.group_comm, torch.cuda.current_stream()
        comm.Barrier()
        for j, src, dst in transfers:
            if src // self._per_rank == self._rank:
                peer = self._plan.peer_buffers[dst // self._per_rank]
                offset = self._stage + staged[(j, dst)] * self._expert_bytes
                for part in self._parts(j, src):
                    peer[offset : offset + part.numel()].copy_(part)
                    offset += part.numel()
        stream.synchronize()
        comm.Barrier()
        local = self._plan.peer_buffers[self._rank]
        for j, _, dst in transfers:
            if dst // self._per_rank == self._rank:
                offset = self._stage + staged[(j, dst)] * self._expert_bytes
                for part in self._parts(j, dst):
                    part.copy_(local[offset : offset + part.numel()])
                    offset += part.numel()
        stream.synchronize()
        comm.Barrier()
