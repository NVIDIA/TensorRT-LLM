# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Online replicas of hot TEP8 and TEP16 decode experts: each rank holds `count` copies of experts
of its left neighbor, chosen from the routed tiles that all ranks count alike."""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING

import numpy as np
import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

    from ...core import LayerWeights

_EXPERTS = 256
# Executor iterations between two folds of the statistics into the history.
_INTERVAL = 64
# Folds between two rebalances; a rebalance synchronizes all ranks and moves weights.
_REBALANCE = 4
# Weight of the earlier history at each fold, so the replicas follow changes in traffic.
_DECAY = 0.95
# A replica is replaced only by an expert this much hotter, so near-ties do not move weights.
_MARGIN = 0.25
# Experts copied per staging round and rank: 14 x 35.7 MB fits one 512 MiB multicast granule.
_STAGE_EXPERTS = 14
# Replacements per source rank and rebalance; this bounds the copies of one rebalance.
_MAX_MOVES = 4 * _STAGE_EXPERTS


def initial_replicas(count: int, ranks: int) -> np.ndarray:
    """`[owner, k]`: the expert in replica slot `local + k` of rank `owner + 1` before any traffic."""
    local = _EXPERTS // ranks
    return np.array(
        [[owner * local + local - count + k for k in range(count)] for owner in range(ranks)]
    )


def plan_replicas(
    history: np.ndarray, held: np.ndarray, margin: float, max_moves: int
) -> list[tuple[int, int, int, int]]:
    """`(layer, owner, k, expert)` replacements that bring each window's hottest experts (by
    `history[layer]`) into slots `held[layer, owner]`, hottest first, at most `max_moves` per owner."""
    layers, ranks, count = held.shape
    local = history.shape[1] // ranks
    rows = np.arange(layers)[:, None, None]
    # Each window's `count` hottest experts, ties to the lower id.
    order = np.argsort(-history.reshape(layers, ranks, local), axis=-1, kind="stable")
    hot = np.arange(0, ranks * local, local)[None, :, None] + order[..., :count]
    is_held = np.zeros(history.shape, dtype=bool)
    is_held[rows, held] = True
    is_hot = np.zeros(history.shape, dtype=bool)
    is_hot[rows, hot] = True
    # Unheld hot experts, hottest first, pair with unwanted replicas, coldest first.
    incoming = np.take_along_axis(hot, np.argsort(is_held[rows, hot], axis=-1, kind="stable"), -1)
    outgoing = np.lexsort((held, history[rows, held], is_hot[rows, held]), axis=-1)
    old = np.take_along_axis(held, outgoing, -1)
    fresh = np.arange(count) < (~is_held[rows, hot]).sum(-1, keepdims=True)
    gain = history[rows, incoming] > (1.0 + margin) * history[rows, old] + 1e-9
    # A window stops at its first pair without enough gain.
    layer, owner, i = np.nonzero(np.logical_and.accumulate(fresh & gain, axis=-1))
    k, expert = outgoing[layer, owner, i], incoming[layer, owner, i]
    order = np.lexsort((expert, k, owner, layer, -history[layer, expert]))
    layer, owner, k, expert = layer[order], owner[order], k[order], expert[order]
    by_owner = np.argsort(owner, kind="stable")
    nth = np.empty_like(by_owner)
    nth[by_owner] = np.arange(len(by_owner)) - np.searchsorted(owner[by_owner], owner[by_owner])
    keep = nth < max_moves
    return list(zip(*(a[keep].tolist() for a in (layer, owner, k, expert))))


class OnlineReplicas:
    """A TEP8 or TEP16 decode target's replica tables and statistics, and the executor events
    that move the replicas between steps."""

    def __init__(
        self,
        layers: list[LayerWeights],
        mapping: Mapping,
        count: int,
        device: torch.device,
    ) -> None:
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            use_mnnvl_fabric_handle,
        )

        from ...kernels.replica_router import (
            STATS_PEAK_AFTER,
            STATS_PEAK_BEFORE,
            STATS_STEPS,
            STATS_TILES,
            STATS_WORDS,
        )

        self._rank = mapping.moe_ep_rank
        self._ranks = mapping.moe_ep_size
        self._local = _EXPERTS // self._ranks
        self._count = count
        self._layers = layers
        self._moe = [i for i, layer in enumerate(layers) if layer.router is not None]
        self._index = {layer: j for j, layer in enumerate(self._moe)}
        n = len(self._moe)
        self._held = np.stack([initial_replicas(count, self._ranks) for _ in range(n)])
        self._table = torch.full((n, _EXPERTS), -1, dtype=torch.int32, device=device)
        self._write_table()
        self._stats = torch.zeros((n, STATS_WORDS), dtype=torch.int32, device=device)
        self._summary_words = [STATS_PEAK_BEFORE, STATS_PEAK_AFTER, STATS_TILES, STATS_STEPS]
        self._history = np.zeros((n, _EXPERTS))
        self._snapshot = torch.zeros(
            (n, STATS_WORDS), dtype=torch.int32, pin_memory=prefer_pinned()
        )
        self._event: torch.cuda.Event | None = None
        self._last: np.ndarray | None = None
        self._iterations = 0
        self._folds = 0
        self._window = np.zeros(4)
        self._total = np.zeros(4)
        self._moved = 0
        self._stalled_ms = 0.0
        first = layers[self._moe[0]].slots
        assert first is not None
        self._expert_bytes = sum(t[0].numel() * t.element_size() for t in first)
        self._comm = _get_mnnvl_workspace_comm(mapping)
        size = _STAGE_EXPERTS * self._expert_bytes
        self._buffer = _make_mnnvl_mcast_buffer(
            self._comm, size, mapping, use_mnnvl_fabric_handle(mapping)
        )
        self._stage = self._buffer.get_uc_buffer(self._rank, (size,), torch.uint8, 0)
        self._left_stage = self._buffer.get_uc_buffer(
            (self._rank - 1) % self._ranks, (size,), torch.uint8, 0
        )

    def rows(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The replica table and statistics row of decoder layer `layer`."""
        j = self._index[layer]
        return self._table[j], self._stats[j]

    def _write_table(self) -> None:
        table = np.full((len(self._moe), _EXPERTS), -1, dtype=np.int32)
        rows = np.arange(len(self._moe))[:, None, None]
        table[rows, self._held] = self._local + np.arange(self._count)
        with torch.inference_mode():
            self._table.copy_(torch.from_numpy(table).to(self._table.device), non_blocking=False)

    # ExecutorEvents
    def after_warmup(self) -> None:
        """Statistics and the rebalance schedule count from the first served step."""
        torch.cuda.synchronize()
        self._last = self._stats.cpu().numpy().astype(np.int64) & 0xFFFFFFFF
        self._event = None
        self._iterations = self._folds = 0
        self._history[:] = 0
        self._window[:] = 0
        self._total[:] = 0

    def before_overlap_loop(self) -> None:
        """Nothing to prepare: the first fold comes `_INTERVAL` iterations into the loop."""

    def at_shutdown(self) -> None:
        if self._rank == 0 and self._folds:
            logger.info(f"Ergo online replicas, whole run: {self._summary(self._total)}")

    def on_iteration(self, iteration: int) -> None:
        """Fold every `_INTERVAL` iterations; every `_REBALANCE` folds, vote and move replicas."""
        self._iterations += 1
        if self._iterations % _INTERVAL:
            return
        # Every rank reaches the plan vote at the same iterations, whatever happened locally.
        vote = self._iterations % (_INTERVAL * _REBALANCE) == 0
        chosen, digest = None, None
        try:
            self._fold()
            if vote and self._folds:
                chosen = plan_replicas(self._history, self._held, _MARGIN, _MAX_MOVES)
                digest = hashlib.sha256(repr(chosen).encode()).hexdigest()
        except Exception as error:  # noqa: BLE001 - a rank that cannot plan votes None, so no rank moves
            logger.warning(
                f"Ergo online replicas: planning failed ({error!r}); keeping the current replicas"
            )
        if vote:
            votes = self._comm.allgather(digest)
            if digest is not None and all(v == digest for v in votes):
                if self._rank == 0:
                    logger.debug(
                        f"Ergo online replicas: {self._summary()}; {len(chosen)} replacements"
                    )
                self._window[:] = 0
                if chosen:
                    # A failed move leaves the ranks' replicas apart, so its error ends serving.
                    self._move(chosen)
            elif any(v is not None for v in votes):
                logger.warning("Ergo online replicas: ranks disagree on the plan; skipping")
        try:
            self._take_snapshot()
        except Exception as error:  # noqa: BLE001 - a missing snapshot only skips the next fold
            logger.warning(f"Ergo online replicas: statistics snapshot failed ({error!r})")

    def _take_snapshot(self) -> None:
        # A snapshot that fails part way leaves no event, so the next fold skips it.
        self._event = None
        with torch.inference_mode():
            self._snapshot.copy_(self._stats, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._event = event

    def _fold(self) -> None:
        if self._event is None:
            return
        self._event.synchronize()
        now = self._snapshot.numpy().astype(np.int64) & 0xFFFFFFFF
        if self._last is not None:
            delta = (now - self._last) & 0xFFFFFFFF
            self._history = _DECAY * self._history + delta[:, :_EXPERTS]
            window = delta[:, self._summary_words].sum(0)
            self._window += window
            self._total += window
            self._folds += 1
        self._last = now

    def _summary(self, counts: np.ndarray | None = None) -> str:
        before, after, tiles, steps = self._window if counts is None else counts
        if not steps:
            return "no balanced steps"
        mean = tiles / steps / self._ranks
        return (
            f"{int(steps)} layer-steps, peak rank tiles {before / steps:.3f} owners only -> "
            f"{after / steps:.3f} with replicas (rank mean {mean:.3f}), "
            f"{self._moved} experts moved, {self._stalled_ms:.0f} ms of moves"
        )

    def _parts(self, j: int, slot: int) -> list[torch.Tensor]:
        shard = self._layers[self._moe[j]].slots
        assert shard is not None
        return [t[slot].reshape(-1).view(torch.uint8) for t in shard]

    def _move(self, moves: list[tuple[int, int, int, int]]) -> None:
        """Copy each `(j, owner, k, expert)` from its owner into slot `local + k` of the owner's
        right neighbor."""
        start = time.perf_counter()
        by_owner = [[m for m in moves if m[1] == owner] for owner in range(self._ranks)]
        longest = max(len(m) for m in by_owner)
        # No step may still read a slot or the staging buffer.
        torch.cuda.synchronize()
        with torch.inference_mode():
            for begin in range(0, longest, _STAGE_EXPERTS):
                staged = by_owner[self._rank][begin : begin + _STAGE_EXPERTS]
                received = by_owner[(self._rank - 1) % self._ranks][begin : begin + _STAGE_EXPERTS]
                for slot, (j, _, _, expert) in enumerate(staged):
                    offset = slot * self._expert_bytes
                    for part in self._parts(j, expert % self._local):
                        self._stage[offset : offset + part.numel()].copy_(part)
                        offset += part.numel()
                torch.cuda.current_stream().synchronize()
                self._comm.Barrier()
                for slot, (j, _, k, _) in enumerate(received):
                    offset = slot * self._expert_bytes
                    for part in self._parts(j, self._local + k):
                        part.copy_(self._left_stage[offset : offset + part.numel()])
                        offset += part.numel()
                torch.cuda.current_stream().synchronize()
                self._comm.Barrier()
        for j, owner, k, expert in moves:
            self._held[j, owner, k] = expert
        self._write_table()
        torch.cuda.synchronize()
        self._moved += len(moves)
        self._stalled_ms += (time.perf_counter() - start) * 1000.0
