# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data model: runs (immutable key extents of the chain trie), copies of FA blocks, window snapshots, and the
orders the directory hands out (moves, drops)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


class Run:
    """A contiguous piece of a chain: keys for chain positions [pos0, end). Branches attach anywhere inside their
    parent (a child's pos0 is the position after the parent block it follows), so runs never split and the per-key
    index (key -> run) never has to be rewritten. Invariant: a run's keys are exactly its blocks that have a main copy
    (prefix-closed residency), so `end` is also the end of residency."""
    __slots__ = ("rid", "pos0", "keys", "parent", "children", "ext", "snaps", "snap_q", "last_use", "locs",
                 "secondary_at", "long_idle", "n_secondary_snaps", "cold", "cls", "mt", "turns", "single")

    def __init__(self, pos0, keys, parent, now, rid):
        self.rid = rid  # given by the directory (its own sequence of run and move ids)
        self.pos0 = pos0
        self.keys = keys  # list
        self.parent = parent
        self.children = []
        self.ext = []  # Copy objects (main copy and non-main) of blocks of this run
        self.snaps = {}  # q -> Snap
        self.snap_q = []  # sorted q's
        self.last_use = now
        self.locs = {}  # LocState -> number of blocks whose main copy is there
        self.secondary_at = {}  # LocState -> number of secondary blocks there
        self.long_idle = 0  # reuses of this lineage observed at capped idle gaps (age ladder)
        self.n_secondary_snaps = 0  # secondary (speculative) snapshots among snaps
        self.cold = False  # created by a cold request and not resumed through since (a reuse-predictor feature)
        self.cls = None  # system-prompt class of the chain (reuse predictor; the caller's meta, else the first key)
        self.mt = 0  # max_tokens of the request that last ended on this run (0: unknown)
        self.turns = 0  # requests that resumed through this run while it was a lineage root
        self.single = False  # evict_hint: no request but the one that created it has matched into it

    @property
    def end(self):
        return self.pos0 + len(self.keys)

    def __repr__(self):
        return f"Run#{self.rid}[{self.pos0},{self.end})"


class Copy:
    """Blocks [a, b) of a run resident at one location. `main` marks the copy that survives at rest; other copies
    exist only while pinned (a request's working pages), leased (being read) or moving -- or, with secondary copies
    on, as an idle *secondary* copy: not counted as capacity, dropped the moment an allocation needs its bytes.
    `offered`: the location's process may drop this copy on its own at any moment (``Directory.offer``, gen GPUs) and
    reports what it dropped (``Directory.drop_local``); a read of it starts only once the process confirmed it still
    holds the pages (``Lease.secure``, ``Directory.secured``). `staged`: a copy a staging move made in the host memory
    of the generation node a request is bound to (prefix streaming, ``core/staging.py``): never a main copy, held by its
    request's grant, and no longer staged once the grant lets it go (a secondary copy where ``copies`` keeps one, else
    dropped)."""
    __slots__ = ("a", "b", "loc", "main", "pins", "leases", "moving", "slots", "secondary", "offered", "staged")

    def __init__(self, a, b, loc, main, pins=0, leases=0, moving=0, slots=None, secondary=False, offered=False,
                 staged=False):
        self.a, self.b, self.loc, self.main = a, b, loc, main
        self.pins, self.leases, self.moving, self.slots = pins, leases, moving, slots
        self.secondary = secondary
        self.offered = offered
        self.staged = staged

    def busy(self):
        return self.pins or self.leases or self.moving

    def same_state(self, o):
        # copies whose engine slots are known only on one side are not merged (the merged list would lose them)
        return (self.loc is o.loc and self.main == o.main and self.pins == o.pins and self.leases == o.leases
                and self.moving == o.moving and self.secondary == o.secondary and self.offered == o.offered
                and self.staged == o.staged and (self.slots is None) == (o.slots is None))

    def __repr__(self):
        return (f"Copy[{self.a},{self.b})@{self.loc.loc.name}{'' if self.main else ('^' if self.secondary else '~')}"
                f"{'!' if self.offered else ''}{'*' if self.staged else ''}p{self.pins}l{self.leases}m{self.moving}")


class Snap:
    """Window snapshot at resume position q (blocks) of the chain through `run` (block q-1 is in `run`). One copy at
    rest; `pred` / `succ` link it to the nearest snapshots before / after it on the same chain. `rb`: its rewind tail
    (blocks); `kind`: "end" (published at a request end), "fork" (at a fork point); `secondary`: a speculative
    candidate living only in free space (a secondary copy; not linked into pred / succ, not counted as capacity);
    `offered`: its process may drop it on its own (core/snapoffer.py)."""
    __slots__ = ("run", "q", "loc", "nbytes", "total", "last_use", "leases", "moving", "pred", "succ", "slots", "rb",
                 "kind", "secondary", "fork_uses", "last_fork_use", "offered")

    def __init__(self, run, q, loc, nbytes, now, slots=None, rb=0, kind="end", secondary=False):
        self.run, self.q, self.loc, self.nbytes = run, q, loc, nbytes
        self.total = sum(nbytes.values())
        self.last_use = now
        self.leases = self.moving = 0
        self.pred = None
        self.succ = []
        self.slots = slots
        self.rb = rb
        self.kind = kind
        self.secondary = secondary
        self.fork_uses = 0
        self.last_fork_use = now
        self.offered = False

    def busy(self):
        return self.leases or self.moving

    def __repr__(self):
        return f"Snap(r{self.run.rid},q{self.q}{'^' if self.secondary else ''})@{self.loc.loc.name}"


@dataclass(eq=False)
class Plan:
    keys: object
    resume_blocks: int
    fa_sources: list  # [(Location, a, b)]
    snapshot_source: Optional[tuple]  # (Location, q) or None
    est_cost: float  # ms to compute the rest of the prompt
    matched_blocks: int  # FA blocks present (>= resume_blocks)
    age: float  # seconds since the matched prefix was last used (nan if no match)
    version: int = 0
    _segs: list = field(default_factory=list, repr=False)  # [(run, a, b, LocState)]
    _snap: object = None
    exclude_roles: tuple = ()  # GPU roles the plan does not read (acquire re-plans with the same exclusion)
    at: object = None  # the request's own location: its main copies there are used in place (ctx_resident)
    # fork points: chain positions the request should snapshot during its own prefill (fork point at the end of its
    # match), and the rewind tail (blocks) its snapshots carry (the configured one)
    snap_at: list = field(default_factory=list)
    snap_rb: object = None  # the rewind tail (blocks) of the request's snapshots (lookup always sets it)
    # in-flight dedupe: a registered request is computing the next `pending_blocks` blocks of this chain right now
    # (it resumed at the end of this plan's match); waiting for its prefill to publish them saves their recompute
    pending_ref: object = None
    pending_blocks: int = 0


@dataclass(eq=False)
class Move:
    src: object  # Location
    dst: object
    kind: str  # "fa" | "snap"
    nbytes: int
    reason: str  # "load" | "demote" | "spill" | "stage" (a copy into a generation node's host: the main copy stays)
    run: object = None
    a: int = 0
    b: int = 0
    snap: object = None
    id: int = 0  # given by the directory that plans the move (its own sequence of run and move ids)
    done: bool = False
    after: object = None  # a load that reads the destination of this in-flight move once it has landed
    followers: list = field(default_factory=list, repr=False)  # (lease, run, a, b) loads waiting for this move
    t_done: float = 0.0  # set by the mover (simulator) when it schedules the move
    t0: float = 0.0  # when the directory planned it (a move out: its bytes count as free there until move_stale_s)
    stale: bool = False  # older than move_stale_s and not reported: its bytes no longer count as free at its source


@dataclass(eq=False)
class Drop:
    loc: object  # Location
    kind: str  # "fa" | "snap"
    nbytes: int
    reason: str  # "capacity" | "redundant" | "handoff" | "moved" | "finish" | "lost" | "local" | "reclaim" | ...
    a: int = 0
    b: int = 0
    q: int = 0
    slots: object = None
    run: object = None  # the Run of the dropped blocks (a, b are its chain positions) or of the snapshot


@dataclass(eq=False)
class Lease:
    id: int
    req: object
    ranges: list  # [(run, a, b, LocState)] leased source ranges
    snap: object  # leased Snap or None
    loads: list  # [Move] the mover must execute (src -> request's location)
    t: float
    released: bool = False
    drops: list = field(default_factory=list)  # secondary copies reclaimed to make room for the working copy
    # local reclaim: {gen Location: (slots, runs)} of offered main copies on its resumed prefix: the read waits until
    # their process confirmed them
    secure: dict = field(default_factory=dict)
    # an offered snapshot it reads (core/snapoffer.py): the read waits until its process confirmed it
    secure_snap: object = None
    # a gen-landing grant's lease (core/staging.py): it holds a request's copies for its generation server, not a plan's
    # sources for its own location
    grant: bool = False
