# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in online expert replicas for TEP8 decode (``MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS=1``).

Static EPLB (a placement or replica table fitted offline and
frozen) is not used; this path replaces the ring buddy (``replicated_experts``: every rank
holds its ring predecessor's 32 experts, a fixed table) with replicas chosen while the server runs,
from this run's own routing counts only:

* **Stacks.** Every NVFP4 MoE layer gets ``[own 32 | R replica slots]`` (``R`` = ``Config.replicas``);
  the built-in parameters become views of the own block, which never moves (the built-in order:
  rank ``r`` owns ``[32 r, 32 r + 32)``). The two BF16 layers keep their owner-only window.
* **Per step.** On calls of ``min_rows..max_rows`` rows the routing method's call also runs
  ``ops/moe/online_replica_assign``: from the step's ids and the layer's table (device memory, the
  same on every rank) it places every selected expert on its owner or its replica's holder so the
  busiest rank runs as few experts as the table allows (exactly), rewrites the ids into this rank's
  stack id space, writes the prerouted op's tables (``MUSESPARK_OPEN_TEP8_PREROUTED``) and counts the
  selected experts. The expert call runs over the ``32 + R`` window (``ring_buddy._nvfp4_call``).
  Calls outside the band keep the path below (the owner-only window, or the built-in call).
* **Updates, between steps.** ``PyTorchModelEngine.forward`` calls ``Controller.before_forward`` on
  every rank before each forward (TP ranks run the same forwards, so "the n-th forward" is the same
  point everywhere). Every ``period`` serving forwards from ``first`` on: the device counts come to the
  host, rank 0 folds them into a decaying window and plans (each owner's ``R`` most selected experts
  get replicas, a current replica stays while its expert is in its owner's top ``R + hyst``, the slots
  of a holder split over the other ranks in fixed quotas), the plan is broadcast, the changed slots
  are filled and the new table is written. Two transports:

  - ``transport=1`` (opt-in; needs NVLink fabric memory on every rank): the stacks live in one fabric
    allocation per rank, mapped on every rank, so a holder fills a slot by a copy-engine pull of the
    owner's own row (own rows never change), on a side stream, off the forward stream. The switch is
    two-phase: at the update's forward the table first drops the slots about to change (stream-ordered,
    so every later step leaves them alone), the side stream waits for that and pulls, and
    ``switch_delay`` forwards later (the same forward on every rank) the forward stream waits for the
    pulls on the device and writes the new table. At most ``max_moves`` occupied slots change per
    update (the largest window-count gains); empty slots always fill.
  - ``transport=0`` (default): every rank packs the expert it sends, one TP-group all-gather per round, on
    the forward stream between two forwards, then the new table (one phase). (Transport 1 measured 5-8 %
    slower at b1 / b2 in gen-only runs for a reason not yet found.)

  No step ever reads a slot that is being written or a half-written table. Before the first update
  the table is empty (every expert on its owner).

Numerics: expert selection and every expert row are unchanged; only which rank runs an expert
changes, which regroups the finalize all-reduce's per-rank BF16 partials (the ring buddy's numerics
class). Self-check (``MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS_CHECK=1``): after every update the ranks'
tables are equal and every replica slot holds its expert's bytes (checksums agreed at install).

Knobs: ``MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS_CONF`` = comma-separated ``field=value`` of ``Config``.
Unset ``MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS``: nothing here is imported or installed.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ... import dispatch as _tp_agreement
from ...ops.moe import online_replica_assign as _assign
from ...ops.moe import prerouted_experts as _prerouted
from ...ops.moe import ring_buddy_assign as _ring_buddy_assign
from ...sm107_defaults import env as _sm107_env
from . import ring_buddy as _ring_buddy

ENV = "MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS"
CONF_ENV = "MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS_CONF"
CHECK_ENV = "MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS_CHECK"
TAG = "[musespark_open] online_replicas"

EXPERTS = _assign.EXPERTS
RANKS = _assign.RANKS
BLOCK = _assign.BLOCK
STACKED = _ring_buddy.STACKED["nvfp4"]


@dataclasses.dataclass(frozen=True)
class Config:
    replicas: int = 8  # replica slots per rank and NVFP4 layer
    period: int = 128  # serving forwards between two updates
    first: int = 128  # serving forwards before the first update
    decay_shift: int = 2  # the window keeps 1 - 2**-decay_shift of its counts at every update
    hyst: int = 4  # a current replica stays while its expert is in its owner's top replicas + hyst
    min_rows: int = 1  # the band of calls placed over the replicas (every decode step by default)
    max_rows: int = 256
    pin_tile: int = 0  # 8: the prerouted calls of at most 64 rows run 8-token tiles (the runner's default config)
    persistent: int = 1  # with persistent_experts planned: calls the persistent kernel serves (<= 8 / 16 rows) run it
    persistent_rows: int = (
        0  # 17..32: also the calls up to this many rows on the persistent kernel's batch builds
    )
    cost_rows: int = 0  # > 0: prerouted calls of at least this many rows also price experts by tiles (ring's costs)
    transport: int = 0  # 0: all-gather rounds; 1: fabric stacks, copy-engine pulls on a side stream, two-phase switch
    max_moves: int = (
        128  # occupied replica slots one update may change (largest gains first); 0: no cap
    )
    switch_delay: int = (
        16  # transport 1: forwards from an update's unmapping to its new table (< period)
    )
    select: int = 0  # 0: each owner's top R in the fixed quota layout; 1: the layer's 8R hottest experts, spread


def enabled(environ=os.environ) -> bool:
    return (environ.get(ENV) or "").strip() == "1"


def config(environ=os.environ) -> Config:
    text = (environ.get(CONF_ENV) or "").strip()
    if not text:
        return Config()
    changes = {}
    names = {f.name for f in dataclasses.fields(Config)}
    for item in text.split(","):
        key, _, value = item.partition("=")
        key = key.strip()
        if key == "R":
            key = "replicas"
        if key not in names:
            raise ValueError(f"{TAG}: {CONF_ENV} names {key!r}, not one of {sorted(names)}")
        changes[key] = int(value)
    conf = dataclasses.replace(Config(), **changes)
    if not 1 <= conf.replicas <= _assign.MAX_REPLICAS:
        raise ValueError(f"{TAG}: replicas={conf.replicas}: 1..{_assign.MAX_REPLICAS}")
    if not 1 <= conf.min_rows <= conf.max_rows <= 256:
        raise ValueError(f"{TAG}: rows {conf.min_rows}..{conf.max_rows}: within 1..256")
    if conf.transport and not 0 < conf.switch_delay < conf.period:
        raise ValueError(
            f"{TAG}: switch_delay={conf.switch_delay}: within 1..period-1 ({conf.period - 1})"
        )
    if conf.max_moves < 0:
        raise ValueError(f"{TAG}: max_moves={conf.max_moves}: 0 (no cap) or more")
    if conf.select not in (0, 1):
        raise ValueError(f"{TAG}: select={conf.select}: 0 (per owner) or 1 (global heat)")
    return conf


def quota_slots(replicas: int) -> List[List[Tuple[int, int]]]:
    """For each owner ``g``, its replica slots ``(holder, slot)`` in order: the ``k``-th goes to holder
    ``g + 1 + (k mod 7)`` (every owner spreads over the 7 other ranks; every holder gets ``replicas``
    slots), each holder's slots handed out in owner order. Fixed and data independent."""
    nxt = [0] * RANKS
    out: List[List[Tuple[int, int]]] = []
    for g in range(RANKS):
        mine = []
        for k in range(replicas):
            h = (g + 1 + k % (RANKS - 1)) % RANKS
            mine.append((h, nxt[h]))
            nxt[h] += 1
        out.append(mine)
    assert all(n == replicas for n in nxt)
    return out


class Planner:
    """The replica plan (host, integers only, deterministic). ``slot_expert[layer, holder, slot]`` is the
    expert a slot holds (-1: none); ``table()`` the device table it implies."""

    def __init__(self, layers: int, conf: Config):
        self.conf = conf
        self.quota = quota_slots(conf.replicas)
        self.window = np.zeros((layers, EXPERTS), dtype=np.int64)
        self.slot_expert = np.full((layers, RANKS, conf.replicas), -1, dtype=np.int64)

    def fold(self, counts: np.ndarray) -> None:
        self.window = self.window - (self.window >> self.conf.decay_shift) + counts.astype(np.int64)

    def plan(self) -> np.ndarray:
        """The next ``slot_expert`` (a new array) from the current window (vectorized ``plan_reference``)."""
        if self.conf.select == 1:
            return self.plan_global()
        r, hyst = self.conf.replicas, self.conf.hyst
        layers = self.window.shape[0]
        qh = np.array([[h for h, _ in q] for q in self.quota])  # [owner, r]
        qk = np.array([[k for _, k in q] for q in self.quota])
        w = self.window.reshape(layers, RANKS, BLOCK)
        order = np.argsort(-w, axis=2, kind="stable")  # hottest first, ties by id
        rank_of = np.empty_like(order)
        np.put_along_axis(
            rank_of,
            order,
            np.arange(BLOCK)[None, None, :].repeat(layers, 0).repeat(RANKS, 1),
            axis=2,
        )
        cur = self.slot_expert[:, qh, qk]  # [layer, owner, r]
        local = cur - (np.arange(RANKS) * BLOCK)[None, :, None]
        valid = cur >= 0
        cur_rank = np.where(
            valid, np.take_along_axis(rank_of, np.clip(local, 0, BLOCK - 1), axis=2), BLOCK
        )
        kept = valid & (cur_rank < r + hyst)
        # kept experts by local id, then the top r not kept, in hotness order
        kept_local = np.zeros((layers, RANKS, BLOCK), dtype=bool)
        li_, g_, r_ = np.nonzero(kept)
        kept_local[li_, g_, local[li_, g_, r_]] = True
        top = order[:, :, :r]
        want = ~np.take_along_axis(kept_local, top, axis=2)
        want_pos = np.argsort(~want, axis=2, kind="stable")  # wanted first, in hotness order
        want_sorted = np.take_along_axis(top, want_pos, axis=2)
        free_pos = np.argsort(kept, axis=2, kind="stable")  # free slots first, in quota order
        n_free = (~kept).sum(axis=2)
        new_cur = np.where(kept, cur, -1)
        idx = np.arange(r)[None, None, :]
        fill = idx < n_free[:, :, None]
        slot_r = np.take_along_axis(np.broadcast_to(np.arange(r), new_cur.shape), free_pos, axis=2)
        experts = want_sorted + (np.arange(RANKS) * BLOCK)[None, :, None]
        li_, g_, j_ = np.nonzero(fill)
        new_cur[li_, g_, slot_r[li_, g_, j_]] = experts[li_, g_, j_]
        new = np.full_like(self.slot_expert, -1)
        new[:, qh, qk] = new_cur
        return self.cap(new)

    def cap(self, new: np.ndarray) -> np.ndarray:
        """At most ``max_moves`` occupied slots change: those with the largest window-count gain (the new expert's
        count minus the one it replaces; ties by layer, holder, slot); the others keep their expert. Empty slots
        always fill. A replaced expert is outside its owner's top ``replicas + hyst``, so it holds no other slot."""
        m = self.conf.max_moves
        old = self.slot_expert
        idx = np.argwhere((old >= 0) & (new != old))
        if m <= 0 or len(idx) <= m:
            return new
        li, h, k = idx[:, 0], idx[:, 1], idx[:, 2]
        ne, oe = new[li, h, k], old[li, h, k]
        gain = np.where(ne >= 0, self.window[li, np.clip(ne, 0, None)], 0) - self.window[li, oe]
        order = np.lexsort((k, h, li, -gain))
        drop = order[m:]
        out = new.copy()
        out[li[drop], h[drop], k[drop]] = oe[drop]
        return out

    def plan_global(self) -> np.ndarray:
        """``select=1``: per layer the ``8 R`` hottest experts (ties by id) get the replicas, whatever their owners. A
        current replica stays (same slot) while its expert is among the ``8 (R + hyst)`` hottest; each other wanted
        expert, hottest first, takes the lowest free slot of the holder (not its owner) with the fewest replicas of
        its owner, then the most free slots, then the lowest index; slots left free take the next hottest experts no
        slot holds yet. Then ``cap``."""
        r, hyst = self.conf.replicas, self.conf.hyst
        n = RANKS * r
        ids = np.arange(EXPERTS)
        new = np.full_like(self.slot_expert, -1)
        for li in range(self.window.shape[0]):
            order = np.lexsort((ids, -self.window[li]))
            keep = np.zeros(EXPERTS, dtype=bool)
            keep[order[: n + RANKS * hyst]] = True
            cur = self.slot_expert[li]
            held = np.zeros(EXPERTS, dtype=bool)
            held[cur[cur >= 0]] = True
            kept = (cur >= 0) & keep[np.clip(cur, 0, None)]
            new[li][kept] = cur[kept]
            placed = np.zeros(EXPERTS, dtype=bool)
            placed[cur[kept]] = True
            free = ~kept
            nfree = free.sum(axis=1)
            spread = np.zeros((RANKS, RANKS), dtype=np.int64)  # [holder, owner]
            np.add.at(spread, (np.nonzero(kept)[0], cur[kept] // BLOCK), 1)

            def put(e: int) -> None:
                g = e // BLOCK
                best = None
                for h in range(RANKS):
                    if h == g or nfree[h] == 0:
                        continue
                    key = (spread[h, g], -nfree[h], h)
                    if best is None or key < best:
                        best = key
                if best is None:
                    return
                h = best[2]
                k = int(np.argmax(free[h]))
                new[li, h, k] = e
                free[h, k] = False
                nfree[h] -= 1
                spread[h, g] += 1
                placed[e] = True

            for e in order[:n]:
                if not placed[e]:
                    put(int(e))
            if nfree.sum() > 0:
                for e in order[n:]:
                    if nfree.sum() == 0:
                        break
                    if not placed[e] and not held[e]:
                        put(int(e))
        return self.cap(new)

    def plan_reference(self) -> np.ndarray:
        """The next ``slot_expert`` (a new array) from the current window."""
        if self.conf.select == 1:
            return self.plan_global()
        r, hyst = self.conf.replicas, self.conf.hyst
        new = np.full_like(self.slot_expert, -1)
        for li in range(self.window.shape[0]):
            w = self.window[li]
            for g in range(RANKS):
                own = np.arange(g * BLOCK, (g + 1) * BLOCK)
                order = own[np.lexsort((own, -w[own]))]
                top = [int(e) for e in order[:r]]
                keep = set(int(e) for e in order[: r + hyst])
                kept = set()
                free = []
                for h, k in self.quota[g]:
                    e = int(self.slot_expert[li, h, k])
                    if e >= 0 and e in keep and e not in kept:
                        new[li, h, k] = e
                        kept.add(e)
                    else:
                        free.append((h, k))
                want = [e for e in top if e not in kept]
                for (h, k), e in zip(free, want):
                    new[li, h, k] = e
        return self.cap(new)

    @staticmethod
    def table_of(slot_expert: np.ndarray) -> np.ndarray:
        layers = slot_expert.shape[0]
        table = np.full((layers, EXPERTS), -1, dtype=np.int32)
        for li, h, k in zip(*np.nonzero(slot_expert >= 0)):
            table[li, slot_expert[li, h, k]] = (int(h) << 8) | int(k)
        return table


def fabric_supported(mapping: Mapping) -> bool:
    """Every rank of the TP group can map NVLink fabric memory (collective)."""
    from tensorrt_llm._mnnvl_utils import MnnvlMemory
    from tensorrt_llm._torch.distributed.communicator import Distributed

    try:
        ok = bool(MnnvlMemory.supports_mnnvl())
    except Exception:  # noqa: BLE001 - any failure means no
        ok = False
    return all(Distributed.get(mapping).tp_allgather(ok))


_FABRIC_ALIGN = 4096


class FabricStacks:
    """Every layer's ``[own 32 | R]`` stacks carved out of one NVLink-fabric allocation per rank, mapped on every
    rank of the TP group (collective). ``specs[layer][name] = (one expert's shape, dtype)``. ``stacks`` are this
    rank's tensors; ``src(owner, layer, name, row)`` / ``dst(layer, name, slot)`` are the byte views a pull copies
    between (a peer's own row through the fabric mapping, this rank's replica slot)."""

    def __init__(
        self,
        mapping: Mapping,
        specs: Sequence[Dict[str, Tuple[Tuple[int, ...], torch.dtype]]],
        replicas: int,
    ):
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        class _ReplicaFabricMemory(MnnvlMemory):
            force_fabric_handle = True

            @classmethod
            def comm_split_color_key(cls, m: Mapping) -> Tuple[int, int]:
                return m.pp_rank * m.cp_size + m.cp_rank, m.tp_rank

        self.rank = mapping.tp_rank
        self.replicas = replicas
        self.layout: List[Dict[str, Tuple[int, int]]] = []
        total = 0
        for spec in specs:
            lay = {}
            for name, (shape, dtype) in spec.items():
                row = (
                    int(np.prod(shape, dtype=np.int64))
                    * torch.empty((), dtype=dtype).element_size()
                )
                lay[name] = (total, row)
                total += -(-(BLOCK + replicas) * row // _FABRIC_ALIGN) * _FABRIC_ALIGN
            self.layout.append(lay)
        self.total = total
        MnnvlMemory.initialize()
        self._memory = _ReplicaFabricMemory(mapping, total)
        record = type(self._memory).allocated_map[self._memory.ptr]
        if record.comm_size != RANKS or record.comm_rank != self.rank:
            raise RuntimeError(f"{TAG}: the fabric allocation does not match the TP group")
        # Every rank's segment as bytes; kept for the allocation's lifetime (the DLPack record lives in it).
        self.segments = self._memory.as_torch_strided_tensor(torch.uint8)
        local = self.segments[self.rank]
        self.stacks: List[Dict[str, torch.Tensor]] = []
        for spec, lay in zip(specs, self.layout):
            st = {}
            for name, (shape, dtype) in spec.items():
                off, row = lay[name]
                st[name] = (
                    local[off : off + (BLOCK + replicas) * row]
                    .view(dtype)
                    .view(BLOCK + replicas, *shape)
                )
            self.stacks.append(st)

    def src(self, owner: int, li: int, name: str, index: int) -> torch.Tensor:
        off, row = self.layout[li][name]
        return self.segments[owner][off + index * row : off + (index + 1) * row]

    def dst(self, li: int, name: str, slot: int) -> torch.Tensor:
        off, row = self.layout[li][name]
        return self.segments[self.rank][off + (BLOCK + slot) * row : off + (BLOCK + slot + 1) * row]


class ReplicaStore:
    """The layers' ``[own 32 | R]`` stacks and the moves that fill their replica slots: all-gather rounds
    (``move``, collective) or, on fabric stacks, copy-engine pulls (``pull``, local)."""

    def __init__(
        self,
        stacks: List[Dict[str, torch.Tensor]],
        mapping: Mapping,
        replicas: int,
        fabric: Optional[FabricStacks] = None,
    ):
        self.stacks = stacks
        self.mapping = mapping
        self.rank = mapping.tp_rank
        self.replicas = replicas
        self.fabric = fabric
        first = stacks[0]
        self.names = list(first.keys())
        self.row_bytes = [first[n][0].numel() * first[n].element_size() for n in self.names]
        self.offsets = []
        total = 0
        for nb in self.row_bytes:
            self.offsets.append(total)
            total += (nb + 255) // 256 * 256
        self.expert_bytes = total
        device = first[self.names[0]].device
        self.device = device
        # The all-gather rounds' staging row (transport 0 only).
        self.stage = torch.zeros(total if fabric is None else 0, dtype=torch.uint8, device=device)
        self.rounds = 0
        self.pulled = 0

    def _rows(self, li: int, index: int):
        for name, off, nb in zip(self.names, self.offsets, self.row_bytes):
            row = self.stacks[li][name][index]
            yield (
                row.view(-1).view(torch.uint8) if row.dtype != torch.uint8 else row.view(-1),
                off,
                nb,
            )

    def move(self, moves: Sequence[Tuple[int, int, int, int]]) -> int:
        """Fill every ``(layer, holder, slot, expert)``: rounds in which every rank sends at most one expert
        (its next in plan order), one all-gather each; holders unpack what is theirs. Same list on every
        rank. Returns the rounds."""
        from tensorrt_llm._torch.distributed import allgather

        outgoing: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(RANKS)]
        for mv in moves:
            outgoing[mv[3] // BLOCK].append(mv)
        rounds = max((len(o) for o in outgoing), default=0)
        for k in range(rounds):
            mine = outgoing[self.rank][k] if k < len(outgoing[self.rank]) else None
            if mine is not None:
                li, _, _, e = mine
                for row, off, nb in self._rows(li, e - BLOCK * self.rank):
                    self.stage[off : off + nb].copy_(row)
            got = allgather(self.stage, self.mapping, dim=0)
            for src in range(RANKS):
                if k >= len(outgoing[src]):
                    continue
                li, h, slot, e = outgoing[src][k]
                if h != self.rank:
                    continue
                part = got[src * self.expert_bytes : (src + 1) * self.expert_bytes]
                for row, off, nb in self._rows(li, BLOCK + slot):
                    row.copy_(part[off : off + nb])
            del got
        self.rounds += rounds
        return rounds

    def pull(self, moves: Sequence[Tuple[int, int, int, int]]) -> int:
        """Fabric stacks: fill this rank's slots among ``(layer, holder, slot, expert)`` by copies from the owners'
        own rows, on the current stream (copy engines: same-device byte copies through the fabric mapping).
        Returns the slots filled here."""
        if self.fabric is None:
            raise RuntimeError(f"{TAG}: pull needs fabric stacks")
        n = 0
        for li, h, slot, e in moves:
            if h != self.rank:
                continue
            owner, index = e // BLOCK, e % BLOCK
            for name in self.names:
                self.fabric.dst(li, name, slot).copy_(
                    self.fabric.src(owner, li, name, index), non_blocking=True
                )
            n += 1
        self.pulled += n
        return n

    def checksums_local(self) -> np.ndarray:
        """``[layers, 32 + R, tensors]`` int64 sums of every stack row read as bytes."""
        out = np.zeros((len(self.stacks), BLOCK + self.replicas, len(self.names)), dtype=np.int64)
        for li, st in enumerate(self.stacks):
            for k, name in enumerate(self.names):
                t = st[name]
                b = t.reshape(t.shape[0], -1).view(torch.uint8)
                out[li, :, k] = b.sum(dim=1, dtype=torch.int64).cpu().numpy()
        return out


class _Layer:
    def __init__(self, index: int, moe, li: int):
        self.index = index
        self.moe = moe
        self.li = li
        self.call = None
        self.placement = None
        # (intermediate, act type, routing method type): the stock tactic's key besides device, window and rows
        self.tactic_key = None
        self.route_tail_slot: Optional[int] = (
            None  # the route tail's control block (wide band), if installed
        )

    def meta_tile(self, rows: int, window: int, device_index: int) -> int:
        """The token tile of the prerouted tables: the tile of the tactic the stock call runs for this call
        (ring_buddy._stock_tactic's cached choice, known after the call's first eager run), else the op's
        fallback tile nextPowerOfTwo(rows * top_k / window), at least 8 and at most 64. A call whose tactic has
        another tile than its tables keeps the stock call (_tep8_prerouted_call)."""
        if self.tactic_key is not None:
            key = (device_index, window, rows, *self.tactic_key)
            cached = _ring_buddy._prerouted_state.get(("tactic", key))
            if cached is not None and cached[0] in (8, 16, 32, 64):
                return int(cached[0])
        avg = -(-rows * _assign.TOP_K // window)
        return min(64, max(8, 1 << max(avg - 1, 0).bit_length()))


class Controller:
    """The switch the hooks read, the tables and counts, and the updates."""

    def __init__(
        self, layers: List[_Layer], store: ReplicaStore, mapping: Mapping, conf: Config, check: bool
    ):
        self.layers = layers
        self.store = store
        self.mapping = mapping
        self.rank = mapping.tp_rank
        self.conf = conf
        self.check = check
        self.window = BLOCK + conf.replicas
        device = store.device
        self.tables = torch.full((len(layers), EXPERTS), -1, dtype=torch.int32, device=device)
        self.counts = torch.zeros((len(layers), EXPERTS), dtype=torch.int32, device=device)
        self.planner = Planner(len(layers), conf)
        self.active = True
        self.serving = False
        self.forwards = 0
        self.next_update = conf.first
        self.updates = 0
        self.moved = 0
        self.reference: Optional[np.ndarray] = None
        # Counts come to the host asynchronously (pinned, one update behind: still only past steps); tables go up from
        # pinned buffers, each reused only after its own copy (two updates ago) finished.
        self.host_counts = torch.zeros(
            self.counts.shape, dtype=torch.int32, pin_memory=prefer_pinned()
        )
        self.counts_event: Optional[torch.cuda.Event] = None
        self.host_tables = [
            torch.zeros(self.tables.shape, dtype=torch.int32, pin_memory=prefer_pinned())
            for _ in range(4)
        ]
        self.table_events: List[Optional[torch.cuda.Event]] = [None] * 4
        self.table_writes = 0
        # Transport 1: the side stream of the pulls, and the update waiting for its new table
        # (forward index, plan, the pulls' completion event).
        self.side = torch.cuda.Stream(device=device) if store.fabric is not None else None
        self.pending: Optional[Tuple[int, np.ndarray, torch.cuda.Event, int]] = None
        self.stalls = 0
        self.pdl = _sm107_env("MUSESPARK_OPEN_TEP8_RB_PDL", "0") == "1"
        self.trigger = _sm107_env("MUSESPARK_OPEN_TEP8_PREROUTED_TRIGGER", "") == "1"

    def takes(self, rows: int) -> bool:
        return self.active and self.conf.min_rows <= rows <= self.conf.max_rows

    # ---------------------------------------------------------------- per forward

    def before_forward(self, engine: Any) -> None:
        if getattr(engine, "is_warmup", False) or torch.cuda.is_current_stream_capturing():
            return
        if not self.serving:
            # Warm-up and capture forwards ran on dummy rows: their counts are dropped.
            self.serving = True
            self.counts.zero_()
            logger.info(f"{TAG}: first serving forward; counting starts (rank {self.rank})")
            return
        self.forwards += 1
        if self.pending is not None and self.forwards >= self.pending[0]:
            self._switch()
        if self.forwards >= self.next_update:
            self.next_update = self.forwards + self.conf.period
            self.update()

    def _write_table(self, table: np.ndarray) -> None:
        """The device table from a pinned buffer, on the forward stream (each buffer reused after its own copy)."""
        slot = self.table_writes % len(self.host_tables)
        if self.table_events[slot] is not None:
            self.table_events[slot].synchronize()
        self.host_tables[slot].copy_(torch.from_numpy(table))
        self.tables.copy_(self.host_tables[slot], non_blocking=True)
        self.table_events[slot] = torch.cuda.Event()
        self.table_events[slot].record()
        self.table_writes += 1

    def _switch(self) -> None:
        """Transport 1, ``switch_delay`` forwards after an update (the same forward on every rank): the forward stream
        waits on the device for this rank's pulls, then takes the new table."""
        _, plan, done, _ = self.pending
        self.pending = None
        if not done.query():
            self.stalls += (
                1  # the forward stream waits for the pulls (device side; the host does not block)
            )
        torch.cuda.current_stream().wait_event(done)
        table = Planner.table_of(plan)
        self._write_table(table)
        if self.check:
            torch.cuda.synchronize()
            self._self_check(table)

    def update(self) -> None:
        """Between two forwards, stream-ordered on the forward stream: the moves run after the step in flight and
        before the next one, the new table is written after the moves. The host never waits for the device: the
        plan uses the counts the previous update copied (complete since)."""
        from tensorrt_llm._torch.distributed.communicator import Distributed

        start = time.perf_counter()
        counts = None
        if self.counts_event is not None:
            self.counts_event.synchronize()  # recorded one period ago
            counts = self.host_counts.numpy().copy()
        self.host_counts.copy_(self.counts, non_blocking=True)
        self.counts.zero_()
        self.counts_event = torch.cuda.Event()
        self.counts_event.record()
        if counts is None:
            return  # the first update starts the counts' pipeline (every rank alike)
        dist = Distributed.get(self.mapping)
        plan = None
        if self.rank == 0:
            self.planner.fold(counts)
            plan = self.planner.plan()
        plan = dist.tp_broadcast(plan, root=0)
        if self.rank != 0:
            self.planner.fold(counts)  # every rank keeps the same window (rank 0 plans)
        old = self.planner.slot_expert
        changed = np.argwhere((plan != old) & (plan >= 0))
        moves = [(int(li), int(h), int(k), int(plan[li, h, k])) for li, h, k in changed]
        planned = time.perf_counter()
        self.planner.slot_expert = plan
        self.updates += 1
        self.moved += len(moves)
        if self.side is not None:
            # Phase 1: the table without the slots about to change (or to empty), on the forward stream: every later
            # step leaves them alone, and the pulls start after every earlier step finished.
            unmapped = old.copy()
            unmapped[plan != old] = -1
            self._write_table(Planner.table_of(unmapped))
            unmap_done = torch.cuda.Event()
            unmap_done.record()
            # Phase 2: the pulls on the side stream (copy engines), off the forward stream.
            self.side.wait_event(unmap_done)
            with torch.cuda.stream(self.side):
                here = self.store.pull(moves)
                done = torch.cuda.Event()
                done.record()
            # Phase 3 at forward + switch_delay (_switch).
            self.pending = (self.forwards + self.conf.switch_delay, plan, done, here)
            how = f"{here} pulled here on the side stream, table switch at serving forward {self.pending[0]}"
        else:
            rounds = self.store.move(moves)
            table = Planner.table_of(plan)
            self._write_table(table)
            if self.check:
                torch.cuda.synchronize()
                self._self_check(table)
            how = f"{rounds} all-gather rounds"
        if self.rank == 0:
            per_rank = (
                np.bincount([m[1] for m in moves], minlength=RANKS)
                if moves
                else np.zeros(RANKS, int)
            )
            logger.info(
                f"{TAG} update {self.updates} at serving forward {self.forwards}: {int(counts.sum())} selected "
                f"experts counted in the window copied an update ago; {len(moves)} slots filled (busiest holder "
                f"{int(per_rank.max())}), {how}; {self.moved} so far, {self.stalls} switch stalls; plan "
                f"{1e3 * (planned - start):.1f} ms, host total {1e3 * (time.perf_counter() - start):.1f} ms"
            )

    def _self_check(self, table: np.ndarray) -> None:
        from tensorrt_llm._torch.distributed.communicator import Distributed

        dist = Distributed.get(self.mapping)
        tables = dist.tp_allgather(table.tobytes())
        if any(t != tables[0] for t in tables):
            raise RuntimeError(f"{TAG} self-check: the ranks' tables differ")
        device = self.tables.cpu().numpy()
        if not np.array_equal(device, table):
            raise RuntimeError(f"{TAG} self-check: the device table is stale")
        now = self.store.checksums_local()
        bad = []
        for li, h, k in zip(*np.nonzero(self.planner.slot_expert >= 0)):
            if h != self.rank:
                continue
            e = int(self.planner.slot_expert[li, h, k])
            if not np.array_equal(now[li, BLOCK + k], self.reference[li, e]):
                bad.append((int(li), int(k), e))
        bad = dist.tp_allgather(bad)
        bad = [b for part in bad for b in part]
        if bad:
            raise RuntimeError(
                f"{TAG} self-check: {len(bad)} replica slots hold other bytes, e.g. {bad[:4]}"
            )
        if self.rank == 0:
            logger.info(
                f"{TAG} self-check PASS after update {self.updates}: tables equal, every replica slot "
                "holds its expert's bytes"
            )

    def agree_reference(self) -> None:
        """Every expert's checksums (``[layers, 256, tensors]``), from its owner (collective)."""
        from tensorrt_llm._torch.distributed.communicator import Distributed

        own = self.store.checksums_local()[:, :BLOCK]
        parts = Distributed.get(self.mapping).tp_allgather(own)
        self.reference = np.concatenate(parts, axis=1)


# ------------------------------------------------------------------------------------------------
# hooks
# ------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _place_online_headers():
    """``place_online.cuh`` (ops/moe/_online_replicas, the source assignKernel builds) for the route tail's NVRTC
    build."""
    return (("place_online.cuh", (_assign.SOURCE_DIR / "place_online.cuh").read_text()),)


class _OnlinePlacement:
    """``route_tail.Placement`` of an online-replica layer (``MUSESPARK_OPEN_TEP8_ROUTE_TAIL`` with ``wide``): the
    129..256-row decode calls route and place in the route tail (``route_tail_cuda`` PLACE_MODE 1 runs
    ``place_online.cuh`` over this layer's table and adds the step's experts to its counts), window 32 + R."""

    kind = "online"

    def __init__(self, layer: _Layer, ctrl: "Controller", stacks: Dict[str, torch.Tensor]):
        self.layer = layer
        self.ctrl = ctrl
        self.stacks = stacks
        self.window = ctrl.window
        self.rank = ctrl.rank
        self._tiles: Dict[int, int] = {}

    def tile(self, rows: int) -> Optional[int]:
        # the stock expert call's tactic tile over the 32 + R window, the ring placement's rule
        if rows not in self._tiles:
            tile = _ring_buddy._route_tail_tile(self.layer.moe, self.stacks, self.window, rows)
            if tile is None:
                return None
            self._tiles[rows] = tile
        return self._tiles[rows]

    def place(self, selected: torch.Tensor, weights: torch.Tensor, tile: int):
        return _assign.online_replica_assign(
            selected,
            weights,
            self.ctrl.tables[self.layer.li],
            self.rank,
            self.window,
            counts=self.ctrl.counts[self.layer.li],
            meta_tile=tile,
        )

    def cuda_args(self):
        return (
            self.ctrl.tables[self.layer.li].data_ptr(),
            self.ctrl.counts[self.layer.li].data_ptr(),
            _place_online_headers(),
        )

    def commit(self, logits, version, local_ids, weights_bf16, stats, meta) -> None:
        self.layer.placement = (logits, version, local_ids, weights_bf16, stats, meta)
        _ring_buddy._route_tail_logged(
            "wide_cuda (online)" if _ring_buddy._route_tail.wide_cuda() else "wide (online)",
            logits.shape[0],
            types.SimpleNamespace(rank=self.rank),
        )


def _route_tail_wide(
    placement: _OnlinePlacement, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float
):
    """The router GEMM hook's call for an online-replica layer: the FP32 router logits of a 129..256-row call from
    ``route_tail.wide_logits`` with this layer's online placement committed, or None (the built-in router)."""
    if not placement.ctrl.takes(hidden_states.shape[0]):
        return None
    return _ring_buddy._route_tail.wide_logits(
        placement.layer.moe.experts.routing_method,
        placement,
        hidden_states,
        weight,
        scale,
        placement.layer.route_tail_slot,
    )


def _install_route_tail(layer: _Layer, ctrl: "Controller", stacks: Dict[str, torch.Tensor]) -> bool:
    """With the route tail's wide band on, the layer's router GEMM hook routes and places its 129..256-row calls
    in the route tail (online placement mode). Returns whether it installed."""
    rt = _ring_buddy._route_tail
    if rt is None or not rt.wide_enabled():
        return False
    layer.route_tail_slot = len(_ring_buddy._ROUTE_TAIL_SLOTS)
    _ring_buddy._ROUTE_TAIL_SLOTS.append(layer.route_tail_slot)
    if rt.wide_cuda():
        from ...ops.moe import route_tail_cuda as _route_tail_cuda

        # the layer's control block, zero, created before any capture
        _route_tail_cuda.control(stacks["w3_w1_weight"].device, layer.route_tail_slot)
    routing = layer.moe.experts.routing_method
    routing._route_tail_wide = functools.partial(
        _route_tail_wide, _OnlinePlacement(layer, ctrl, stacks)
    )
    return True


def _patch_routing(layer: _Layer, ctrl: Controller) -> None:
    routing = layer.moe.experts.routing_method
    builtin_apply = routing.apply
    builtin_clear = routing.clear_routing_memo
    rows_prerouted = _ring_buddy._TEP8_PREROUTED_ROWS
    prerouted_on = _ring_buddy._TEP8_PREROUTED and _prerouted.available()

    def apply(self, router_logits, input_ids=None):
        selected, weights = builtin_apply(router_logits, input_ids)
        rows = router_logits.shape[0]
        if (
            ctrl.takes(rows)
            and (
                layer.placement is None
                or layer.placement[0] is not router_logits
                or layer.placement[1] != _ring_buddy._version(router_logits)
            )
            and router_logits.is_cuda
            and selected.dtype == torch.int32
            and weights.dtype == torch.float32
            and selected.is_contiguous()
            and weights.is_contiguous()
            and not torch.compiler.is_compiling()
        ):
            meta_tile = (
                layer.meta_tile(rows, ctrl.window, router_logits.device.index)
                if prerouted_on and rows in rows_prerouted
                else None
            )
            cost = (
                _ring_buddy_assign._TILE_COST
                if ctrl.conf.cost_rows and meta_tile is not None and rows >= ctrl.conf.cost_rows
                else None
            )
            out = _assign.online_replica_assign(
                selected,
                weights,
                ctrl.tables[layer.li],
                ctrl.rank,
                ctrl.window,
                counts=ctrl.counts[layer.li],
                meta_tile=meta_tile,
                cost=cost,
                pdl=ctrl.pdl and meta_tile is not None,
                trigger=ctrl.trigger and meta_tile is not None,
            )
            meta = out[3] if len(out) > 3 else None
            layer.placement = (
                router_logits,
                _ring_buddy._version(router_logits),
                out[0],
                out[1],
                out[2],
                meta,
            )
        return selected, weights

    def clear_routing_memo(self):
        layer.placement = None
        builtin_clear()

    routing.apply = types.MethodType(apply, routing)
    routing.clear_routing_memo = types.MethodType(clear_routing_memo, routing)


def _patch_experts(layer: _Layer, ctrl: Controller, stacks: Dict[str, torch.Tensor]) -> None:
    experts = layer.moe.experts
    previous_forward = experts.forward
    routing = experts.routing_method

    def forward(self, x, router_logits, *args, do_finalize=True, **kwargs):
        if ctrl.takes(x.shape[0]) and not do_finalize and not args:
            if ctrl.conf.pin_tile and x.shape[0] <= 64 and layer.tactic_key is not None:
                _pin_tile(layer, ctrl, x)
            routing.apply(router_logits)
            placement = layer.placement
            if (
                placement is not None
                and placement[0] is router_logits
                and placement[1] == _ring_buddy._version(router_logits)
            ):
                outputs = layer.call(stacks, x, placement[2], placement[3], meta=placement[5])
                if outputs is not None:
                    return outputs
        return previous_forward(x, router_logits, *args, do_finalize=do_finalize, **kwargs)

    experts.forward = types.MethodType(forward, experts)


def _pin_tile(layer: _Layer, ctrl: Controller, x) -> None:
    """Seed the stock-tactic cache of this call with (pin_tile, the runner's default config at that tile), once per
    row count, so the prerouted tables and the prerouted call agree on it from the next call on."""
    from tensorrt_llm._torch.utils import Fp4QuantizedTensor

    if not isinstance(x, Fp4QuantizedTensor):
        return
    rows = x.fp4_tensor.shape[0]
    key = (x.fp4_tensor.device.index, ctrl.window, rows, *layer.tactic_key)
    if ("tactic", key) in _ring_buddy._prerouted_state:
        return
    ext = _ring_buddy._prerouted_ext("moe3")
    if ext is None:
        return
    tile = int(ctrl.conf.pin_tile)
    hidden = 2 * x.fp4_tensor.shape[1]
    intermediate, act_type, _ = layer.tactic_key
    config = int(
        ext.default_config(tile, _assign.TOP_K, hidden, intermediate, ctrl.window, rows, act_type)
    )
    _ring_buddy._prerouted_state[("tactic", key)] = (tile, config)


# ------------------------------------------------------------------------------------------------
# install
# ------------------------------------------------------------------------------------------------


def _controller_of(model: Any, depth: int = 0) -> Optional[Controller]:
    if model is None or depth > 3:
        return None
    ctrl = getattr(model, "_online_replicas", None)
    if isinstance(ctrl, Controller):
        return ctrl
    for name in ("llm", "model", "_orig_mod", "module"):
        child = getattr(model, name, None)
        if child is not None and child is not model:
            found = _controller_of(child, depth + 1)
            if found is not None:
                return found
    return None


def _install_engine_hook() -> None:
    from tensorrt_llm._torch.pyexecutor import model_engine as _me

    cls = _me.PyTorchModelEngine
    if getattr(cls.forward, "_online_replicas", False):
        return
    original = cls.forward

    def forward(self, *args, **kwargs):
        ctrl = self.__dict__.get("_online_replicas_ctrl", False)
        if ctrl is False:
            ctrl = _controller_of(getattr(self, "model", None))
            self.__dict__["_online_replicas_ctrl"] = ctrl
        if ctrl is not None:
            ctrl.before_forward(self)
        return original(self, *args, **kwargs)

    forward._online_replicas = True
    cls.forward = forward


def install(text_model, mapping: Mapping, plan=None) -> Optional[Controller]:
    """Stack the replica slots on every eligible NVFP4 layer and hook them (collective over the TP group).

    After the expert installs (the owner-only window, if any), before any forward. Refused alike on
    every rank when the ring buddy is installed, at another TP size, or when no layer is eligible.
    """
    existing = getattr(text_model, "_online_replicas", None)
    if existing is not None:
        logger.warning(
            f"{TAG}: already installed; a weight reload does not refresh the replica slots"
        )
        return existing
    conf = config()
    refusal = None
    if plan is not None and plan.enabled("replicated_experts"):
        refusal = (
            "the ring buddy (replicated_experts) is planned; set MUSESPARK_OPEN_LEVER_REPLICATED_EXPERTS=off "
            "to serve online replicas instead"
        )
    elif getattr(mapping, "tp_size", None) != RANKS:
        refusal = f"written for TEP8 (tp 8), not tp {getattr(mapping, 'tp_size', None)}"
    moes = []
    if refusal is None:
        for index, decoder_layer in enumerate(text_model.layers):
            moe = decoder_layer.feed_forward
            if (
                _ring_buddy.eligible(moe, mapping) is None
                and _ring_buddy.expert_format(moe) == "nvfp4"
            ):
                state = getattr(moe, "_replicated_experts", None)
                if state is not None and state.windows != 1:
                    refusal = f"layer {index} holds {state.windows} ring windows"
                    break
                moes.append((index, moe))
        if refusal is None and not moes:
            refusal = "no eligible NVFP4 layer"
    refusal = _tp_agreement.agreed_refusal(mapping, refusal)
    if refusal is not None:
        raise ValueError(f"{TAG}: {refusal}")

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_before = torch.cuda.mem_get_info()[0]
    stacks_all: List[Dict[str, torch.Tensor]] = []
    layers: List[_Layer] = []
    failed = None
    specs = []
    with torch.inference_mode(False), torch.no_grad():
        for index, moe in moes:
            backend = _ring_buddy._backend(moe)
            backend.quant_method.transform_weights(backend)
            specs.append(
                {
                    name: (tuple(getattr(backend, name).shape[1:]), getattr(backend, name).dtype)
                    for name in STACKED
                }
            )
    fabric = None
    if conf.transport == 1 and fabric_supported(mapping):
        fabric = FabricStacks(mapping, specs, conf.replicas)
    with torch.inference_mode(False), torch.no_grad():
        for li, (index, moe) in enumerate(moes):
            backend = _ring_buddy._backend(moe)
            owner_state = getattr(moe, "_replicated_experts", None)
            stacks = {}
            for name in STACKED:
                param = getattr(backend, name)
                own = param.data
                if fabric is not None:
                    stack = fabric.stacks[li][name]
                    stack[BLOCK:].zero_()
                else:
                    stack = torch.zeros(
                        (BLOCK + conf.replicas, *own.shape[1:]), dtype=own.dtype, device=own.device
                    )
                stack[:BLOCK].copy_(own)
                param.data = stack[:BLOCK]
                if owner_state is not None and name in owner_state.stacks:
                    owner_state.stacks[name] = stack[:BLOCK]
                stacks[name] = stack
                del own
            if owner_state is not None:
                # The owner-only window keeps the calls below the band.
                owner_state.max_rows = min(owner_state.max_rows, conf.min_rows - 1)
            torch.cuda.empty_cache()
            stacks_all.append(stacks)
            layer = _Layer(index, moe, li)
            persistent_call = (
                conf.persistent
                and plan is not None
                and plan.enabled("persistent_experts")
                and _ring_buddy.persistent_eligible(backend)
            )
            try:
                layer.tactic_key = (
                    backend.w3_w1_weight.shape[-2] // 2,
                    _ring_buddy._act_type(backend),
                    moe.experts.routing_method.routing_method_type,
                )
                if persistent_call:
                    # The persistent kernel on the 32 + R window for the calls it serves (<= 8 rows, <= 16 with
                    # wide_persistent_experts); larger calls take the prerouted / stock TRTLLM-gen call.
                    from ...ops.moe import persistent_experts as _persistent

                    _persistent.EXTRA_WINDOWS.add(BLOCK + conf.replicas)
                    rows_p = (
                        _persistent.WIDE_MAX_ROWS
                        if plan.enabled("wide_persistent_experts")
                        else _persistent.MAX_ROWS
                    )
                    batch = (
                        _persistent.MAX_ROWS < conf.persistent_rows <= _persistent.BATCH_MAX_ROWS
                    )
                    layer.call = _ring_buddy._nvfp4_call(
                        backend,
                        moe.experts.routing_method,
                        persistent=True,
                        stacks={BLOCK + conf.replicas: stacks},
                        persistent_rows=conf.persistent_rows if batch else rows_p,
                        persistent_batch=batch,
                    )
                else:
                    layer.call = _ring_buddy._nvfp4_call(backend, moe.experts.routing_method)
            except Exception as error:  # noqa: BLE001 - every failure must reach the agreement
                failed = f"layer {index}: {error!r}"
            layers.append(layer)
    failed = _tp_agreement.agreed_refusal(mapping, failed)
    if failed is not None:
        raise ValueError(f"{TAG} could not install: {failed}")

    def build():
        _assign.load_library()

    _tp_agreement.agreed_install(mapping, build, (ValueError, RuntimeError, OSError))
    store = ReplicaStore(stacks_all, mapping, conf.replicas, fabric=fabric)
    check = (os.environ.get(CHECK_ENV) or "").strip() == "1"
    ctrl = Controller(layers, store, mapping, conf, check)
    if fabric is None:
        # The all-gather's communicator and connections now, before the KV cache is sized.
        from tensorrt_llm._torch.distributed import allgather

        got = allgather(store.stage, mapping, dim=0)
        del got
    torch.cuda.synchronize()
    from tensorrt_llm._torch.distributed.communicator import Distributed

    Distributed.get(mapping).tp_allgather(
        True
    )  # every rank's stacks are filled before any pull reads them
    if check:
        ctrl.agree_reference()
    tailed = 0
    for layer, stacks in zip(layers, stacks_all):
        _patch_routing(layer, ctrl)
        tailed += int(_install_route_tail(layer, ctrl, stacks))
        _patch_experts(layer, ctrl, stacks)
    _ring_buddy._EXTRA_PREROUTED_WINDOWS.add(ctrl.window)
    text_model._online_replicas = ctrl
    _install_engine_hook()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    added = free_before - torch.cuda.mem_get_info()[0]
    logger.info(
        f"{TAG}: {conf.replicas} replica slots per rank on {len(layers)} NVFP4 MoE layers "
        f"({ctrl.window}-expert window for {conf.min_rows}..{conf.max_rows}-row calls; first update after "
        f"{conf.first} serving forwards, then every {conf.period}; window decay 2^-{conf.decay_shift}, "
        f"hysteresis {conf.hyst}; "
        + (
            f"fabric stacks, copy-engine pulls on a side stream, table switch {conf.switch_delay} forwards later"
            if fabric is not None
            else "all-gather rounds on the forward stream"
        )
        + f", at most {conf.max_moves or 'any'} occupied slots changed per update"
        + (f"; route tail (online placement) on {tailed} layers" if tailed else "")
        + "; self-check "
        f"{'on' if check else 'off'}); per rank +{added / 2**30:.2f} GiB "
        f"of device memory ({store.expert_bytes / 2**20:.2f} MiB per expert), "
        f"{torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free"
    )
    return ctrl
