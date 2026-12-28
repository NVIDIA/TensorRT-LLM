# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-following placement of routed experts over the ranks of the DEP16 or DEP32 generation
worker. Rank `r` holds the experts of slots `[n r, n r + n)`, `n = 256 / ranks`; routed sums stay
bit-exact on the fused expert path.

With replica slots, each rank also holds copies of hot experts that other ranks own, after its
own experts, and the router splits an expert's rows over its copies.
"""

from __future__ import annotations

import hashlib
import heapq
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
# Copies of one expert, its primary included: the router's copy table holds this many slots.
_MAX_COPIES = 4
# Primaries moved and copies made per rebalance with replica slots; leaving static owners takes
# about four rebalances.
_MAX_MOVES = 4096


def _cycles(current: np.ndarray, target: np.ndarray, ranks: int) -> list[list[int]]:
    """The experts that move from rank `current[e]` to `target[e]`, as cycles that visit a rank at
    most once, exchanges between two ranks first."""
    leaving = [[] for _ in range(ranks)]
    for e in np.flatnonzero(current != target):
        leaving[current[e]].append(int(e))
    cycles = []
    for a in range(ranks):
        for b in range(a + 1, ranks):
            ab = [e for e in leaving[a] if target[e] == b]
            ba = [e for e in leaving[b] if target[e] == a]
            for x, y in zip(ab, ba):
                cycles.append([x, y])
                leaving[a].remove(x)
                leaving[b].remove(y)
    # Every rank sends as many experts as it receives, so a walk from `a` ends back at `a`; it is
    # cut into a cycle whenever it returns to a rank it has left.
    for a in range(ranks):
        while leaving[a]:
            path, at, r = [], {a: 0}, a
            while True:
                path.append(leaving[r].pop(0))
                r = int(target[path[-1]])
                if r not in at:
                    at[r] = len(path)
                    continue
                p = at[r]
                cycles.append(path[p:])
                for e in path[p + 1 :]:
                    del at[int(current[e])]
                del path[p:]
                if not path:
                    break
    return cycles


def _move_to(expert_at: np.ndarray, current: np.ndarray, target: np.ndarray, ranks: int) -> None:
    """Rewrite `expert_at` so each expert sits on rank `target[e]`: an arrival takes the slot its
    cycle vacates."""
    slot = np.argsort(expert_at, kind="stable")
    out = expert_at.copy()
    for cycle in _cycles(current, target, ranks):
        for i, e in enumerate(cycle):
            out[slot[cycle[(i + 1) % len(cycle)]]] = e
    expert_at[:] = out


def _rank_loads(
    load: np.ndarray, rank_of: np.ndarray, replica_at: np.ndarray, ranks: int, replicas: int
) -> np.ndarray:
    """Each rank's expected routes when an expert's routes split evenly over its primary
    (`rank_of[e]`) and its copies in `replica_at` (replica slot -> expert or -1, `replicas` a rank)."""
    held = replica_at[replica_at >= 0]
    copies = 1 + np.bincount(held, minlength=len(load))
    share = load / copies
    out = np.bincount(rank_of, weights=share, minlength=ranks)
    out += np.bincount(
        np.flatnonzero(replica_at >= 0) // replicas, weights=share[held], minlength=ranks
    )
    return out


def plan_replicas(
    load: np.ndarray,
    expert_at: np.ndarray,
    replica_at: np.ndarray,
    ranks: int,
    max_moves: int,
    min_gain: float,
) -> int:
    """Pack the primaries of `expert_at` (slot -> expert) and copies of hot experts in `replica_at`
    (replica slot -> expert or -1) by `load`. Returns the primaries moved plus the copies made: 0
    when the busiest rank would drop by less than `min_gain`, -1 above `max_moves`."""
    per_rank = len(expert_at) // ranks
    replicas = len(replica_at) // ranks
    # Copies go to the experts with the most routes per copy.
    copies = np.ones(len(load), dtype=np.int64)
    for _ in range(len(replica_at)):
        free = np.flatnonzero(copies < _MAX_COPIES)
        e = free[np.argmax(load[free] / copies[free])]
        copies[e] += 1
    share = load / copies
    heap = [(0.0, b) for b in range(ranks)]
    primaries, spare = [0] * ranks, [replicas] * ranks
    holds = [set() for _ in range(ranks)]
    bins = np.empty(len(load), dtype=np.int64)
    units = []
    for e in np.lexsort((np.arange(len(load)), -share)):
        units += [(int(e), k) for k in range(copies[e])]
    # Heaviest first, a primary before its copies: the lightest rank with a free slot of the
    # unit's kind that does not hold the expert yet.
    for e, k in units:
        # The heap orders the bins by load; skip those without room for this copy.
        skipped, b = [], None
        while heap:
            total, candidate = heapq.heappop(heap)
            if e not in holds[candidate] and (
                primaries[candidate] < per_rank if k == 0 else spare[candidate] > 0
            ):
                b = candidate
                break
            skipped.append((total, candidate))
        for item in skipped:
            heapq.heappush(heap, item)
        if b is None:
            continue
        holds[b].add(e)
        if k == 0:
            bins[e] = b
            primaries[b] += 1
        else:
            spare[b] -= 1
        heapq.heappush(heap, (total + float(share[e]), b))
    n = ranks * per_rank
    current = np.empty(n, dtype=np.int64)
    current[expert_at] = np.arange(n) // per_rank
    # Each bin lands on the rank that already holds most of its primaries.
    overlap = np.zeros((ranks, ranks), dtype=np.int64)
    np.add.at(overlap, (bins, current), 1)
    label, used = np.full(ranks, -1), np.zeros(ranks, dtype=bool)
    for flat in np.argsort(-overlap, axis=None, kind="stable"):
        b, r = divmod(int(flat), ranks)
        if label[b] < 0 and not used[r]:
            label[b], used[r] = r, True
    target = label[bins]
    after = np.full_like(replica_at, -1)
    for b in range(ranks):
        r = label[b]
        new = sorted(holds[b] - {int(e) for e in np.flatnonzero(bins == b)})
        # A copy that stays on its rank keeps its slot.
        keep = [e if e in new else -1 for e in replica_at[r * replicas : (r + 1) * replicas]]
        rest = [e for e in new if e not in keep]
        after[r * replicas : (r + 1) * replicas] = [
            e if e >= 0 else (rest.pop(0) if rest else -1) for e in keep
        ]
    busiest = _rank_loads(load, current, replica_at, ranks, replicas).max()
    if _rank_loads(load, target, after, ranks, replicas).max() > busiest - min_gain:
        return 0
    moved = int((current != target).sum()) + int(((after != replica_at) & (after >= 0)).sum())
    if moved > max_moves:
        return -1
    _move_to(expert_at, current, target, ranks)
    replica_at[:] = after
    return moved


class DecodePlacement:
    """The expert-to-slot table and route counts of each routed layer, and the executor events
    that move experts between steps."""

    def __init__(self, plan: DecodeExperts, experts: dict[int, ExpertShard]) -> None:
        """`experts` holds this rank's expert slots of each routed decoder layer: its own experts,
        then `plan.replicas` replica slots."""
        self._plan = plan
        self._rank = plan.ep_rank
        self._ranks = plan.ep_size
        self._per_rank = _EXPERTS // self._ranks
        self._replicas = plan.replicas
        self._experts = list(experts.values())
        if any(
            t.shape[0] != self._per_rank + self._replicas for shard in self._experts for t in shard
        ):
            raise ValueError("Every routed layer needs this rank's experts and replica slots")
        n = len(self._experts)
        device = self._experts[0].norm.device
        self._expert_at = np.tile(np.arange(_EXPERTS), (n, 1))
        # Replica slot k, on rank k // replicas, holds a copy of expert `_replica_at[j, k]`, or none.
        self._replica_at = np.full((n, self._ranks * self._replicas), -1)
        self._slot_of = torch.arange(_EXPERTS, dtype=torch.int32, device=device).repeat(n, 1)
        self._counts = torch.zeros((n, _EXPERTS), dtype=torch.int32, device=device)
        self._rows = {layer: (self._slot_of[j], self._counts[j]) for j, layer in enumerate(experts)}
        # The expert launch's routes name the slots of the copy table with replica slots.
        self._copies = torch.from_numpy(self._copy_table()).to(device) if self._replicas else None
        self._launch_rows = {
            layer: (self._slot_of[j] if self._copies is None else self._copies[j], self._counts[j])
            for j, layer in enumerate(experts)
        }
        # Each layer's busiest rank over the mean on the history of its last packing.
        self._planned = np.zeros(n)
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

    def launch_rows(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The fused expert launch's slot table of decoder layer `layer` (the copy table with
        replica slots) and its route counts."""
        return self._launch_rows[layer]

    def _copy_table(self) -> np.ndarray:
        """Per layer and expert `[copies, slot, ...]` in the launch's slots: rank r's primaries
        at `[r s, r s + n)`, its replica slots after them, `s = n + replicas`."""
        per_rank, replicas = self._per_rank, self._replicas
        slots = per_rank + replicas
        table = np.zeros((len(self._experts), _EXPERTS, 1 + _MAX_COPIES), dtype=np.int32)
        owner = np.argsort(self._expert_at, axis=1, kind="stable")
        table[:, :, 0] = 1
        table[:, :, 1] = owner // per_rank * slots + owner % per_rank
        for j, k in zip(*np.nonzero(self._replica_at >= 0)):
            e = self._replica_at[j, k]
            held = table[j, e, 0]
            table[j, e, 1 + held] = k // replicas * slots + per_rank + k % replicas
            table[j, e, 0] = held + 1
        return table

    def _rank_of(self, slot: int) -> int:
        """The rank of a move's slot: the primaries' slots first, then every rank's replica slots."""
        base = self._ranks * self._per_rank
        return slot // self._per_rank if slot < base else (slot - base) // self._replicas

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
        """Plan the same moves on every rank from the summed histories and move their weights."""
        comm = self._plan.group_comm
        gathered = comm.allgather((self._history, self._window))
        # Summed in rank order on every rank: the same plan everywhere.
        total = sum(history for history, _ in gathered)
        self._record(sum(window for _, window in gathered))
        self._window[:] = 0
        after, replica_at, planned = self._plan_moves(total)
        digest = hashlib.sha256(after.tobytes() + replica_at.tobytes()).hexdigest()
        if any(vote != digest for vote in comm.allgather(digest)):
            logger.warning(f"Ergo DEP{self._ranks} placement: ranks disagree on the plan; skipping")
            return
        if not np.array_equal(after, self._expert_at) or not np.array_equal(
            replica_at, self._replica_at
        ):
            self._move(after, replica_at)
        self._planned = planned

    def _plan_moves(self, total: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The slot and replica tables of every layer after this rebalance, and each layer's
        busiest-rank ratio of its last packing."""
        after, replica_at = self._expert_at.copy(), self._replica_at.copy()
        planned = self._planned.copy()
        if not self._replicas:
            for load, expert_at in zip(total, after):
                min_gain = _MIN_GAIN * load.sum() / self._ranks
                plan_swaps(load, expert_at, min_gain, self._ranks, self._max_swaps)
            return after, replica_at, planned
        budget = _MAX_MOVES
        skews = self._skews(total, after, replica_at)
        # Layers with the hottest expert first: copies help them most.
        for j in np.argsort(-total.max(axis=1), kind="stable"):
            # A packing costs host time and moves many experts: repack a layer once its busiest rank
            # has drifted twice the minimum gain since its last packing.
            if not total[j].any() or skews[j] < planned[j] + 2 * _MIN_GAIN:
                continue
            min_gain = _MIN_GAIN * total[j].sum() / self._ranks
            moved = plan_replicas(total[j], after[j], replica_at[j], self._ranks, budget, min_gain)
            if moved < 0:
                # Over this rebalance's budget: the layer is planned again at the next one.
                continue
            budget -= moved
            planned[j] = self._skews(total[j : j + 1], after[j : j + 1], replica_at[j : j + 1])[0]
        return after, replica_at, planned

    def _skews(
        self, counts: np.ndarray, expert_at: np.ndarray, replica_at: np.ndarray
    ) -> np.ndarray:
        """Each layer's busiest rank's `counts` over the mean rank's under `expert_at`, an expert's
        routes split evenly over its copies in `replica_at`."""
        if (replica_at < 0).all():
            # Slot s, on rank s // n, holds expert `expert_at[s]`.
            ranks = (
                np.take_along_axis(counts, expert_at, axis=1)
                .reshape(len(counts), self._ranks, self._per_rank)
                .sum(axis=2)
            )
        else:
            rank_of = np.argsort(expert_at, axis=1, kind="stable") // self._per_rank
            ranks = np.stack(
                [
                    _rank_loads(c, r, k, self._ranks, self._replicas)
                    for c, r, k in zip(counts, rank_of, replica_at)
                ]
            )
        mean = ranks.mean(axis=1)
        return np.where(mean > 0, ranks.max(axis=1) / np.maximum(mean, 1e-30), 1.0)

    def _record(self, window: np.ndarray) -> None:
        """Add the busiest rank's routes over the mean in `window`, with static owners and with
        this placement, to the run's ratios."""
        live = window.sum(axis=1) > 0
        if not live.any():
            return
        static = np.tile(np.arange(_EXPERTS), (len(window), 1))
        owners = self._skews(window, static, np.full_like(self._replica_at, -1))[live].mean()
        placed = self._skews(window, self._expert_at, self._replica_at)[live].mean()
        self._ratios += (owners, placed, 1)
        if self._rank == 0:
            logger.debug(
                f"Ergo DEP{self._ranks} placement: busiest rank routes {owners:.3f}x the mean with static "
                f"owners, {placed:.3f}x placed; {self.moved} experts moved"
            )

    def _parts(self, j: int, slot: int) -> list[torch.Tensor]:
        base = self._ranks * self._per_rank
        row = (
            slot % self._per_rank
            if slot < base
            else self._per_rank + (slot - base) % self._replicas
        )
        return [t[row].reshape(-1).view(torch.uint8) for t in self._experts[j]]

    def _move(self, after: np.ndarray, replica_at: np.ndarray) -> None:
        """Move every primary whose slot differs between the current tables and `after`, then copy
        each new copy of `replica_at` from its primary."""
        start = time.perf_counter()
        before = self._expert_at
        rounds, current, load = [], [], np.zeros(self._ranks, dtype=np.int64)

        def add(transfers: list[tuple[int, int, int]], need: np.ndarray) -> None:
            nonlocal current, load
            if current and (load + need > self._stage_slots).any():
                rounds.append(current)
                current, load = [], np.zeros(self._ranks, dtype=np.int64)
            current += transfers
            load += need

        for j in range(len(self._experts)):
            old_slot = np.argsort(before[j], kind="stable")
            source = {
                int(s): int(old_slot[after[j][s]]) for s in np.flatnonzero(after[j] != before[j])
            }
            while source:
                # A slot cycle moves in one round, so no slot is overwritten before it is staged.
                cycle, s = [], next(iter(source))
                while s in source:
                    cycle.append(s)
                    s = source.pop(s)
                add(
                    [(j, src, dst) for dst, src in zip(cycle, cycle[1:] + cycle[:1])],
                    np.bincount(np.array(cycle) // self._per_rank, minlength=self._ranks),
                )
        if current:
            rounds.append(current)
            current, load = [], np.zeros(self._ranks, dtype=np.int64)
        # A copy reads its primary where the moves above left it.
        base = self._ranks * self._per_rank
        for j, k in zip(*np.nonzero((replica_at != self._replica_at) & (replica_at >= 0))):
            primary = int(np.flatnonzero(after[j] == replica_at[j, k])[0])
            add(
                [(int(j), primary, base + int(k))],
                np.bincount([int(k) // self._replicas], minlength=self._ranks),
            )
        if current:
            rounds.append(current)
        # No step may still read a slot or the workspace.
        torch.cuda.synchronize()
        with torch.inference_mode():
            for transfers in rounds:
                self._move_round(transfers)
            self._expert_at, self._replica_at = after, replica_at
            inverse = np.argsort(after, axis=1, kind="stable").astype(np.int32)
            self._slot_of.copy_(torch.from_numpy(inverse).to(self._slot_of.device))
            if self._copies is not None:
                self._copies.copy_(torch.from_numpy(self._copy_table()).to(self._copies.device))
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
            rank = self._rank_of(dst)
            staged[(j, dst)] = int(count[rank])
            count[rank] += 1
        assert count.max() <= self._stage_slots
        comm, stream = self._plan.group_comm, torch.cuda.current_stream()
        comm.Barrier()
        for j, src, dst in transfers:
            if self._rank_of(src) == self._rank:
                peer = self._plan.peer_buffers[self._rank_of(dst)]
                offset = self._stage + staged[(j, dst)] * self._expert_bytes
                for part in self._parts(j, src):
                    peer[offset : offset + part.numel()].copy_(part)
                    offset += part.numel()
        stream.synchronize()
        comm.Barrier()
        local = self._plan.peer_buffers[self._rank]
        for j, _, dst in transfers:
            if self._rank_of(dst) == self._rank:
                offset = self._stage + staged[(j, dst)] * self._expert_bytes
                for part in self._parts(j, dst):
                    part.copy_(local[offset : offset + part.numel()])
                    offset += part.numel()
        stream.synchronize()
        comm.Barrier()
