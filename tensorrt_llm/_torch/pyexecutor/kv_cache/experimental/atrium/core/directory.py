# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The directory: where every FA block and window snapshot lives, leases, main copies, and the policy's reactions.

Structure:
- a trie of immutable key runs (`Run`); a per-key dict maps key -> run (positions come from the caller's key
  sequence, so the dict holds no offsets). Prefix chaining of keys makes the indexed set prefix-closed, so the
  longest present prefix is a binary search over the request's keys (O(log n) probes).
- per run, a short list of copies (`Copy`, intervals of blocks at one location) and a sorted list of snapshots.
- per call the work is O(runs on the path + copies touched); the only per-block work is the key index itself
  (bulk insert of new keys at publish, bulk delete at drop).
"""
from __future__ import annotations

import bisect
import collections
from collections import OrderedDict
from itertools import count, repeat

from ..metrics import core_hooks as _metrics_hooks
from .capacity import LocState
from .config import ABLATE, GEN, GPU, HOST, CTX, require_priors
from .contextspill import ContextSpill
from .enginecopies import EngineCopies
from .evicthint import EvictHint
from .introspection import Introspection
from .leasemoves import LeaseMoves
from .paths import cost, rate
from .reusestats import ForkStats, ReusePredictor, ReuseStats
from .resume import below, best_snap, pred_snap
from .snapoffer import SnapOffers
from .staging import Staging
from .types import Copy, Drop, Lease, Move, Plan, Run, Snap


class Req:
    __slots__ = ("ref", "keys", "loc", "pins", "snap_res", "lease", "cold", "first", "later", "cls", "mt", "snap_at",
                 "rb", "rest", "planned")
    def __init__(self, ref, keys, loc):
        self.ref, self.keys, self.loc = ref, keys, loc
        self.cold = False  # resumed less than cold_frac of its prompt (marks its new runs cold)
        self.first = None  # key of its first block to compute while it is in the in-flight index (in-flight dedupe)
        self.later = None  # that key while it does not compute yet (acquired with dedupe_source=False): dedupe_source
        self.cls = None  # system-prompt class (caller's meta), else the chain's first key
        self.mt = 0  # max_tokens (caller's meta)
        self.snap_at = ()  # fork points it snapshots during its prefill (its plan's), and their rewind tail (blocks)
        self.rb = 0
        self.pins = []  # [(run, a, b, LocState)]
        self.snap_res = []  # [(LocState, bytes by lifecycle)] snapshot working copies
        self.lease = None
        self.rest = []  # ctx_resident: chain positions [(a, b)] whose main copy rested at its location before it
        self.planned = None  # planned_apart: {pool: bytes} its landing's working copies hold in its location's used


class Unit:
    """A victim candidate: a tail of a run (FA [a, end) plus the snapshots that die with it), a standalone
    snapshot, or (for demotion) the at-rest copies of a run at one location (with move_leased, `leased`: its main
    copies there that only readers hold, moved under them)."""
    __slots__ = ("kind", "run", "a", "snaps", "snap", "copies", "nbytes", "v", "age", "src", "leased")
    def __init__(self, kind, v, age, nbytes, run=None, a=0, snaps=(), snap=None, copies=()):
        self.kind, self.v, self.age, self.nbytes = kind, v, age, nbytes
        self.run, self.a, self.snaps, self.snap, self.copies = run, a, snaps, snap, copies
        self.src = -1  # (metrics) where the candidate came from: a CAND_* below (oldest-first scan / random sample)
        self.leased = False


# Unit.src: 0 the pool's oldest-first lists, 1 its random sample, 2 the location's oldest-first lists, 3 its sample
CAND_SCAN, CAND_SAMPLE, CAND_LOCAL, CAND_LOCAL_SAMPLE = 0, 1, 2, 3
# (ctx_hold) most drop candidates of a target `Directory._losses` examines for what freeing bytes there loses
LOSS_SCAN = 256


def _slice(slots, i, j):
    return None if slots is None else slots[i:j]


def _concat(x, y):
    return None if x is None or y is None else x + y


def _slots_at(src, x, y):
    """Blocks [x, y) of (first position, per-block slots), or None when not known (or out of range)."""
    if src is None:
        return None
    p0, s = src
    if x < p0 or y - p0 > len(s):
        return None
    return s[x - p0:y - p0]


class Directory(ContextSpill, EngineCopies, LeaseMoves, EvictHint, Introspection, Staging, SnapOffers):
    #: spills planned for main copies left at rest on an unreadable location before they are dropped
    RESPILL_TRIES = 3
    def __init__(self, cfg, locations, node_roles=None):
        """`node_roles`: {node: role} of nodes with no GPU location here (a generation node whose GPUs run without
        atrium while atrium.hostd keeps its host memory in the pool); a node's role is otherwise its GPUs'. It decides
        how that node's host memory is read (PathConfig.host_read_via_nic)."""
        self.cfg = cfg
        self.pc = cfg.policy
        bad = set(self.pc.ablate) - set(ABLATE)
        if bad:
            raise ValueError(f"ablate: unknown rule(s) {sorted(bad)}; known: {ABLATE}")
        if self.pc.handoff_main not in ("gen", "ctx"):
            raise ValueError(f"handoff_main {self.pc.handoff_main!r}: 'gen' or 'ctx' ('keep' was removed)")
        if self.pc.green != "watermark":
            raise ValueError(f"green {self.pc.green!r}: 'watermark' (the forecast green line was removed)")
        if self.pc.ctx_private_copies and self.pc.copies and CTX in self.pc.copies_at:
            raise ValueError("ctx_private_copies: a ctx GPU's secondary copies are what its engine reports (note_copy): "
                             "keep 'ctx' out of copies_at")
        if self.pc.ctx_resident and not self.pc.ctx_private_copies:
            raise ValueError("ctx_resident: a resident session is a ctx engine's private copy made the main one; it "
                             "needs ctx_private_copies")
        if self.pc.ctx_resident and (self.pc.ctx_finish_spill or self.pc.ctx_spill_retry):
            raise ValueError("ctx_resident: incompatible with ctx_finish_spill or ctx_spill_retry")
        if self.pc.ctx_spill_retry and self.pc.ctx_spill_max_tries < 1:
            raise ValueError("ctx_spill_max_tries: must be at least 1 when ctx_spill_retry is enabled")
        if self.pc.reuse_model not in ("survival", "predict"):
            raise ValueError(f"reuse_model {self.pc.reuse_model!r}: 'survival' or 'predict' ('hazard' was deleted)")
        self.states = []
        self.ls = {}
        for i, loc in enumerate(locations):
            loc.id = i
            st = LocState(loc, cfg)
            self.states.append(st)
            self.ls[loc] = st
        self.node_role = {}
        self.host_of = {}
        self._gpu_roles = {}  # node -> the roles of its GPU locations (host_ctx)
        for st in self.states:
            l = st.loc
            if l.kind == GPU:
                self.node_role.setdefault(l.node, l.role)
                self._gpu_roles.setdefault(l.node, set()).add(l.role)
            else:
                self.host_of[l.node] = st
        for node, role in (node_roles or {}).items():
            self.node_role.setdefault(node, role)
        self._targets = {st: self._target_list(st) for st in self.states}
        # flip-only targets (PolicyConfig.flip_targets): GPU locations of those roles, for every other location
        self._flip_to = ({st: [t for t in self.states if t.loc.kind == GPU and t.loc.role in self.pc.flip_targets
                               and t is not st and t not in self._targets[st]] for st in self.states}
                         if self.pc.flip_targets else {})
        self._cost_cache = {}
        self._rate_cache = {}
        pc = self.pc
        # secondary copies: locations whose occupancy grew since the last settle (secondary copies there may have to
        # be reclaimed)
        self._grew = set()
        if pc.copies:
            for st in self.states:
                st.sink = self._grew
        if pc.ctx_pool:
            for st in self.states:
                if st.loc.kind == GPU and st.loc.role == CTX:
                    st.accept_reserve = pc.ctx_pool_reserve
                    st.pool_cap = pc.ctx_pool_cap
                    st.room_by_pool = pc.ctx_pool_room and len(st.cap) > 1  # (until its rank says otherwise)
        for st in self.states:
            self._targets[st].sort(key=lambda t, st=st: self.path_cost(st, t))
            st.planned_on = bool(pc.planned_apart and st.working is None)
        # largest rewind tail any snapshot carries: the configured one
        self.rb_max = cfg.rewind_blocks
        #: no window lifecycle (full attention or MLA only): every block whose FA is resident is a resume point, so a
        #: request resumes at its longest resident prefix; with window lifecycles only where a snapshot serves it
        self.block_resume = not cfg.win
        self.fork = ForkStats(require_priors(pc))  # (a feature on without its workload priors stops here)
        self.price = 0.0  # fork-point space price: value per byte of the cheapest units dropped for capacity (EWMA)
        self.index = {}
        self.lru_runs = OrderedDict()
        self.lru_snaps = OrderedDict()
        # superseded snapshots (a newer snapshot exists further along the chain), in the order they were superseded;
        # fork points (used while superseded) are not in it: they are valued by their hazard, not as superseded
        self.sup_snaps = OrderedDict()
        self._init_hint()  # (evict_hint; capacity drops by idle time)
        self.reqs = {}
        self.leases = {}
        self.moves = {}
        # (run, LocState) -> spills planned so far, for main copies left at rest on an unreadable location (a spill
        # that failed, or found no room, when their request ended there): tick plans them again or drops them
        self._respill = {}
        self.moves_by_run = {}  # run -> in-flight FA moves of its blocks
        #: in-flight dedupe (PolicyConfig.dedupe): key of the first block a registered request computes -> requests
        self.inflight = {}
        self.stats = ReuseStats(self.pc)
        self.pr = ReusePredictor(self.pc, cfg.tokens_per_block) if self.pc.reuse_model == "predict" else None
        self.version = 0
        self.n_snap = 0
        self.calls = collections.Counter()
        self.counters = collections.Counter()
        self._lease_ids = 0
        # ids of runs and moves, one sequence per directory: no state shared between directories (a service, the
        # simulator, a test's worlds), and the same ids a directory gave as the only one of its process
        self._ids = count(1)
        self.now = 0.0
        #: (age s, bytes) of units dropped for capacity, when the owner sets a list here (the simulator does; a
        #: long-running service does not, so it does not grow without bound)
        self.drop_ages = None
        self._mx = _metrics_hooks.attach(self)  # metrics hooks (ATRIUM_METRICS >= 1); None when off
        #: policy kind "oracle" (simulator only, an upper bound, never deployable): the simulator's knowledge of the
        #: future. next_use(run, pos, end, now) -> (seconds to the next request that resumes through block pos of
        #: run, first position in [pos, end) it no longer covers); snap_use(snap, now) -> seconds to the next request
        #: this snapshot serves; inf when nothing ever will.
        self.next_use = None
        self._ctx_spills = {} if self.pc.ctx_spill_retry else None
        self._oracle_alive = self.pc.kind == "oracle" and self.pc.oracle_level == "alive"
        self.snap_use = None
        self._osample = None  # oracle: cached candidate lists to sample from (refreshed every few scans)
        self._init_staging()  # (prefix streaming: staging moves and gen-landing grants, none until a stage)
    # ================================================================== public API
    def lookup(self, keys, now=None, _observe=True, exclude_roles=None, at=None):
        """Longest usable resume point for `keys`, where its FA blocks and window snapshot are, and the cost of the
        rest. A resume point is a position a window snapshot serves; without window lifecycles every resident FA
        block is one (`block_resume`). Pure except for what it learns (the reuse-age statistic, the age ladder's
        `Run.long_idle`, the reuse predictor's labels) and its counters. `exclude_roles` (e.g. ("gen",)): GPU
        locations of these roles, and any Location object in it, are not read; the plan stops before the first block
        whose only main copy is there, unless that copy is the source of a move in flight (the load then reads the
        move's destination once it lands). With `gen_reads_rest_only` it also stops before the first block whose main
        copy is a running request's on a gen GPU and that no copy at rest covers (`_rest_cut`). `at`: the location the
        request will run on, whose own main copies it uses in place whatever its role (ctx_resident)."""
        if not exclude_roles and not self.pc.gen_reads_rest_only:
            return self._lookup(keys, now, _observe)
        exclude_roles = tuple(exclude_roles or ())
        p = self._lookup(keys, now, _observe)
        cut = self._excluded_cut(p, exclude_roles, at)
        if cut is None:
            p.exclude_roles, p.at = exclude_roles, at
            return p
        while cut is not None:
            self.counters["lookup_cut_excluded"] += 1
            p = self._lookup(keys[:cut], now, False)
            cut = self._excluded_cut(p, exclude_roles, at)
        # the plan is for the whole chain (acquire registers all of it); only its resume point was cut
        p.keys = keys
        p.est_cost = self.cfg.cost_ms(p.resume_blocks, len(keys) - p.resume_blocks)
        p.exclude_roles, p.at = exclude_roles, at
        return p
    def _lookup(self, keys, now, _observe):
        """`lookup` that reads every location."""
        self.calls["lookup"] += 1
        if now is not None:
            self.now = now
        cfg = self.cfg
        n = len(keys)
        m = self._match(keys, n)
        if m == 0:
            p = Plan(keys, 0, [], None, cfg.cost_ms(0, n), 0, float("nan"), self.version, snap_rb=cfg.rewind_blocks)
            if self.pc.dedupe and n:
                self._pending(p, keys, 0, n)
            return p
        r0 = self.index[keys[m - 1]]
        segs = self._path(r0, m)
        # (block_resume: the index is prefix-closed and every indexed block has one main copy, so [0, m) is resident)
        q, snap = (m, None) if self.block_resume else best_snap(segs, self.rb_max)
        srcs, psegs = [], []
        for r, lo, hi in reversed(segs):
            hi2 = min(hi, q)
            if lo >= hi2:
                break
            for c in sorted((c for c in r.ext if c.main and c.a < hi2 and c.b > lo), key=lambda c: c.a):
                a, b = max(c.a, lo), min(c.b, hi2)
                psegs.append((r, a, b, c.loc))
                if srcs and srcs[-1][0] is c.loc.loc and srcs[-1][2] == a:
                    srcs[-1] = (c.loc.loc, srcs[-1][1], b)
                else:
                    srcs.append((c.loc.loc, a, b))
        age = self.now - r0.last_use
        if q > 0 and _observe:
            self.stats.observe(age)
            if (self.pc.ladder or self._hint) and age >= self.pc.cap_seen_frac * self.pc.max_idle_s:
                r0.long_idle += 1
        snap_src = (snap.loc.loc, snap.q) if snap is not None else None
        p = Plan(keys, q, srcs, snap_src, cfg.cost_ms(q, n - q), m, age, self.version, psegs, snap)
        pc = self.pc
        rb = cfg.rewind_blocks
        p.snap_rb = rb
        if pc.dedupe and m < n:
            self._pending(p, keys, m, n)
        if self.pr is not None and m < n:
            self.pr.used(keys[m], self.now)  # (a sampled run that was dropped and is wanted again)
        if pc.fork_snapshots and q + pc.fork_min_blocks <= m < n:
            # fork on its first resume: the request recomputes [q, m) and snapshots the window at m on its way
            nb = sum(cfg.snapshot_bytes(m, rb).values())
            if self.fork.value(1, 0.0) * cfg.cost_ms(q, m - q) / max(nb, 1) >= self.price:
                p.snap_at = [m]
            else:
                self.counters["fork_below_price"] += 1
        return p
    def _pending(self, p, keys, m, n):
        """In-flight dedupe: a registered request whose first block to compute is this chain's block m is computing it;
        `pending_blocks`: the blocks past m a wait for its prefill end lets this chain resume from (dedupe_reach)."""
        lst = self.inflight.get(keys[m])
        if not lst:
            return
        # (block_resume: every block rq publishes is a resume point, up to where this chain leaves rq's)
        own = self.pc.dedupe_reach != "snap" and not self.block_resume
        best, bn = None, 0
        for rq in lst:
            k = rq.keys
            hi = min(n, len(k))
            lo = m  # keys equal at m; the last equal position below hi
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if k[mid] == keys[mid]:
                    lo = mid
                else:
                    hi = mid
            d = lo + 1  # this chain leaves rq's at block d
            if own:
                # a resume point is a snapshot: rq's end snapshot covers [end - rb, end] (its rewind tail), a fork
                # point q in (m, d] is one itself; beyond the tail the wait gains nothing (on hardware such waits
                # parked requests and timed out)
                r = m
                for q in rq.snap_at + (len(k),):
                    if m < q <= d:
                        r = max(r, q)
                    elif q > d and q - rq.rb <= d:
                        r = d
                d = r
            if d - m > bn:
                best, bn = rq, d - m
        if best is not None:
            p.pending_ref, p.pending_blocks = best.ref, bn

    def _excluded_cut(self, plan, roles, at=None):
        """First chain position of `plan` whose FA main copy is a GPU of an excluded role and not the source of a move
        in flight (with `gen_reads_rest_only`, or a running request's on a gen GPU that no copy at rest covers), or
        None."""
        if not plan.resume_blocks:
            return None
        rest = self.pc.gen_reads_rest_only
        for r, a, b, st in plan._segs:
            cut = None
            if self._excluded(st, roles) and st.loc is not at:
                x = a
                for mv in sorted(self.moves_by_run.get(r, ()), key=lambda m: m.a):
                    if mv.src is st.loc and mv.a <= x < mv.b:
                        x = mv.b
                if x < b:
                    cut = x
            if rest and st.loc.kind == GPU and st.loc.role == GEN:
                x = self._rest_cut(r, a, b if cut is None else cut, st)
                if x is not None:
                    self.counters["lookup_cut_gen_running"] += 1
                    return x
            if cut is not None:
                return cut
        return None

    @staticmethod
    def _excluded(st, roles):
        """Location st is one a plan excluding `roles` (roles, and Location objects) does not read."""
        return st.loc.kind == GPU and st.loc.role in roles or any(x is st.loc for x in roles)

    def _rest_cut(self, r, a, b, st):
        """gen_reads_rest_only: the first position of [a, b) of run r whose main copy at gen GPU st is a running
        request's (its engine may free those pages before a reader reads them) and that no copy at rest covers
        (`_at_rest`: `_pick_sources` reads that one instead), or None."""
        for c in sorted((c for c in r.ext if c.loc is st and c.main and c.pins and c.a < b and c.b > a),
                        key=lambda c: c.a):
            x, y = max(a, c.a), min(b, c.b)
            for o in sorted((o for o in r.ext if o.a < y and o.b > x and self._at_rest(o)), key=lambda o: o.a):
                if o.a > x:
                    break
                x = max(x, o.b)
            if x < y:
                return x
        return None

    @staticmethod
    def _at_rest(c):
        """gen_reads_rest_only: a copy no engine frees on its own, which a read may take in place of a running
        request's pages: not a main copy, not pinned, not offered, readable and not on a ctx GPU (a secondary copy,
        or one that only readers hold)."""
        return not c.main and not c.pins and not c.offered and c.loc.loc.readable and c.loc.loc.role != CTX

    def acquire(self, plan, dst, req_ref, now=None, keys=None, meta=None, dedupe_source=True):
        """Lease the plan's sources and register request `req_ref` with its working copy at `dst`. Returns a Lease
        whose `loads` are the moves (source -> dst) the mover must perform; release the lease when they landed.
        `keys`: the request's whole chain when the plan was looked up on a prefix of it (later calls -- publish,
        hand-off, finish -- then cover the whole chain). `dedupe_source` False: the request does not compute yet (an
        engine's queued request whose landing starts early); in-flight dedupe makes no lookup wait for it until
        dedupe_source(req_ref)."""
        self.calls["acquire"] += 1
        if now is not None:
            self.now = now
        if plan.version != self.version:
            plan = self.lookup(plan.keys, _observe=False, exclude_roles=plan.exclude_roles, at=plan.at)
        if req_ref in self.reqs:
            raise KeyError(f"request {req_ref!r} already registered")
        st = self.ls[dst]
        rq = Req(req_ref, plan.keys if keys is None else keys, st)
        rq.cold = plan.resume_blocks < self.pc.cold_frac * len(rq.keys)
        if meta:  # engine-visible request facts for the reuse predictor: max_tokens, system-prompt class
            rq.mt = int(meta.get("max_tokens", 0) or 0)
            rq.cls = meta.get("cls")
        if self.pc.dedupe and plan.matched_blocks < len(rq.keys):
            rq.first = rq.keys[plan.matched_blocks]
            rq.snap_at = tuple(plan.snap_at or ())
            rq.rb = plan.snap_rb
            if dedupe_source:
                self.inflight.setdefault(rq.first, []).append(rq)
            else:
                rq.later, rq.first = rq.first, None
        loads, ranges = [], []
        pick = self.pc.copies or self.pc.gen_reads_rest_only
        pl = {} if st.planned_on else None  # (planned_apart: what the loads' working copies add to used here)
        for r, a, b, src in plan._segs:
            if src is st:
                self._range_add(r, a, b, st, "pins", 1)
                rq.pins.append((r, a, b, st))
                if self.pc.ctx_resident:
                    rq.rest.append((a, b))
            else:
                for x, y, s in (self._pick_sources(r, a, b, src, st) if pick else ((a, b, src),)):
                    if s is st:  # a secondary copy right here: zero load
                        self._ensure_copy(r, x, y, st, main=False, pin=1)
                        self.counters["load_local_bytes"] += st.fa_bytes(y - x)
                    else:
                        self._range_add(r, x, y, s, "leases", 1)
                        ranges.append((r, x, y, s))
                        u0 = dict(st.used) if pl is not None else None
                        self._ensure_copy(r, x, y, st, main=False, pin=1)
                        for p in u0 or ():
                            pl[p] = pl.get(p, 0.0) + st.used[p] - u0[p]
                        loads += self._loads(r, x, y, s, dst, plan.exclude_roles)
                        if s is not src:
                            self.counters["load_from_secondary_bytes"] += st.fa_bytes(y - x)
                    rq.pins.append((r, x, y, st))
            self._merge(r)
        sn = plan._snap
        if sn is not None:
            if sn.secondary:
                self._snap_promote(sn)  # a speculative candidate proved useful: a fork snapshot from now on
            elif self.pc.fork_snapshots and (sn.kind == "fork" or sn.succ):
                # a resume at a fork point (a snapshot with a continuation beyond it): its hazard learns
                if sn.fork_uses == 0:
                    sn.kind = "fork"
                    sn.fork_uses = 1
                    self.fork.on_create()
                    self.sup_snaps.pop(sn, None)
                else:
                    self.fork.on_use(sn.fork_uses, self.now - sn.last_fork_use)
                    sn.fork_uses += 1
                sn.last_fork_use = self.now
                self.counters["fork_hits"] += 1
            sn.leases += 1
            if self.pc.ctx_spill_retry:
                self._ctx_touch(sn.run, sn.loc, sn)
            self.stats.observe_snapshot(bool(sn.succ) and sn.kind != "fork")
            self._touch_snap(sn)
            if sn.loc is not st:
                st.add_bytes(sn.nbytes)
                rq.snap_res.append((st, sn.nbytes))
                for lc, n in (sn.nbytes.items() if pl is not None else ()):
                    pl[st.lc_pool[lc]] = pl.get(st.lc_pool[lc], 0.0) + n
                loads.append(Move(sn.loc.loc, dst, "snap", sn.total, "load", snap=sn, id=next(self._ids)))
        if plan.matched_blocks:
            r = self.index[plan.keys[plan.matched_blocks - 1]]
            self._touch_path(r)
            if self._hint:
                self._hint_matched(r)
            if self.pr is not None:
                x = r
                while x is not None:
                    self.pr.used(x.keys[0], self.now)
                    if x.parent is None or x.parent.pos0 == 0:
                        x.turns += 1  # (the lineage root: one more request resumed through the session)
                    x = x.parent
            if plan.resume_blocks:
                while r is not None:  # resumed through: no longer a cold one-shot chain
                    r.cold = False
                    r = r.parent
        if pl:
            rq.planned = pl
            st.add_planned(pl)
        self._lease_ids += 1
        lease = Lease(self._lease_ids, rq, ranges, sn, loads, self.now, secure=self._to_secure(plan._segs))
        self._snap_secure(lease)  # (an offered snapshot: its process confirms it first, snapoffer.py)
        for mv in loads:
            if mv.after is not None:
                mv.after.followers.append((lease, mv.run, mv.a, mv.b))
        self.leases[lease.id] = lease
        rq.lease = lease
        self.reqs[req_ref] = rq
        if self._mx is not None:
            self._mx.acquire(plan, st, req_ref, lease)
        self.version += 1
        lease.drops = self._settle([])
        return lease

    def _pick_sources(self, r, a, b, src, dst):
        """Secondary copies: per piece of [a, b) (main copy at src), the copy nearest to dst among the main copy and
        secondary copies: [(x, y, LocState)]. With `gen_reads_rest_only`, every copy at rest is a candidate and a
        running request's main copy on a gen is none (`_excluded_cut` made sure copies at rest cover it)."""
        rest, private = self.pc.gen_reads_rest_only, self.pc.ctx_private_copies
        cands = [c for c in r.ext if c.a < b and c.b > a
                 and ((c.secondary and not c.offered and not (private and c.loc.loc.role == CTX))
                      or (rest and self._at_rest(c))
                      or (c.main and c.loc is src and not (rest and c.pins and src.loc.role == GEN)))]
        if all(c.main for c in cands):
            return ((a, b, src),)
        pts = sorted({a, b} | {x for c in cands for x in (c.a, c.b) if a < x < b})
        out = []
        for x0, x1 in zip(pts, pts[1:]):
            best, bk = src, None
            for c in cands:
                if c.a <= x0 and c.b >= x1:
                    k = (self._rate(c.loc, dst), c.main)
                    if bk is None or k > bk:
                        best, bk = c.loc, k
            if out and out[-1][2] is best and out[-1][1] == x0:
                out[-1] = (out[-1][0], x1, best)
            else:
                out.append((x0, x1, best))
        return out

    def _loads(self, r, a, b, src, dst, roles=()):
        """Load moves for blocks [a, b) of r from src: parts whose source copy is the source of an in-flight move
        read that move's destination after it lands. With `load_moving_source`, a gen GPU source the plan may read
        (not of the excluded `roles`) is read at once: its lease keeps the copy until the read ends, and the move
        completes under it."""
        out = []
        x = a
        moving = self.moves_by_run.get(r, ())
        if moving and self.pc.load_moving_source and src.loc.role == GEN and not self._excluded(src, roles):
            moving = ()  # (the plan reads the gen's copy itself)
        for mv in sorted(moving, key=lambda m: m.a):
            if mv.src is not src.loc or mv.b <= x or mv.a >= b:
                continue
            lo, hi = max(x, mv.a), min(b, mv.b)
            if lo > x:
                out.append(Move(src.loc, dst, "fa", src.fa_bytes(lo - x), "load", run=r, a=x, b=lo, id=next(self._ids)))
            out.append(Move(mv.dst, dst, "fa", src.fa_bytes(hi - lo), "load", run=r, a=lo, b=hi, after=mv,
                            id=next(self._ids)))
            x = hi
        if x < b:
            out.append(Move(src.loc, dst, "fa", src.fa_bytes(b - x), "load", run=r, a=x, b=b, id=next(self._ids)))
            if src.loc.role == GEN:
                busy = any(c.pins for c in r.ext if c.loc is src and c.a < b and c.b > x)
                self.counters["load_from_gen_inflight_bytes" if busy else "load_from_gen_rest_bytes"] += \
                    src.fa_bytes(b - x)
        return out

    def release(self, lease):
        """The lease's reads are over: sources may be moved or dropped again."""
        self.calls["release"] += 1
        drops = []
        if lease.released:
            return drops
        lease.released = True
        self.leases.pop(lease.id, None)
        self._unplan(lease.req)
        for r, a, b, s in lease.ranges:
            self._range_add(r, a, b, s, "leases", -1)
            self._reap(r, a, b, drops, "read_done")
            self._merge(r)
        if lease.snap is not None:
            lease.snap.leases -= 1
            if self.pc.ctx_spill_retry:
                self._ctx_touch(lease.snap.run, lease.snap.loc, lease.snap)
        if self._mx is not None and not lease.grant:
            self._mx.release(lease)
        self.version += 1
        return self._settle(drops)

    def publish_fa(self, keys, a, b, location, slots=None, req=None, now=None):
        """Blocks [a, b) of `keys` are resident at `location` (bytes written). New blocks get their main copy there;
        blocks that already have a main copy become a working copy of `req` (or, without a request, are redundant and
        come back as a drop order). Blocks beyond a gap in residency are not recorded."""
        self.calls["publish_fa"] += 1
        if now is not None:
            self.now = now
        drops = []
        st = self.ls[location]
        rq = self.reqs.get(req) if req is not None else None
        b = min(b, len(keys))
        if a >= b:
            return drops
        m = self._match(keys, b)
        if m < a:
            self.counters["publish_gap"] += 1
            return drops
        if m < b:
            newkeys = keys[m:b]
            newkeys = newkeys if isinstance(newkeys, list) else list(newkeys)
            parent = self.index[keys[m - 1]] if m else None
            ghost = self.ghosts.pop(newkeys[0], None) if self._hint else None
            if parent is not None and parent.end == m and not any(c.pos0 == m for c in parent.children):
                run = parent
                run.keys.extend(newkeys)
                self._touch(run)
            else:
                run = Run(m, newkeys, parent, self.now, next(self._ids))
                if parent is not None:
                    parent.children.append(run)
                self.lru_runs[run] = None
                if rq is not None and rq.cold:
                    run.cold = True
                if rq is not None:
                    run.cls = rq.cls if rq.cls is not None else rq.keys[0]
                if self._hint:
                    run.single, run.long_idle = ghost is None, parent.long_idle if parent is not None else 0
            if ghost is not None:
                self._hint_back(run, ghost)
            if rq is not None:
                run.mt = rq.mt
            self.index.update(zip(newkeys, repeat(run)))
            self._new_copy(run, m, b, st, True, pins=1 if rq else 0, slots=_slice(slots, m - a, None))
            if rq:
                rq.pins.append((run, m, b, st))
            self._merge(run)
        if a < m:
            for r, lo, hi in self._path(self.index[keys[m - 1]], m):
                x, y = max(lo, a), min(hi, m)
                if x >= y:
                    continue
                if rq:
                    self._ensure_copy(r, x, y, st, main=False, pin=1, slots=None if slots is None else (a, slots))
                    rq.pins.append((r, x, y, st))
                    self._merge(r)
                else:
                    for c in r.ext:
                        if c.main and c.loc is not st and c.a < y and c.b > x:
                            nb = st.fa_bytes(min(c.b, y) - max(c.a, x))
                            drops.append(Drop(location, "fa", nb, "redundant", max(c.a, x), min(c.b, y), run=r))
                            self.counters["drop_redundant_bytes"] += nb
        if rq is not None and rq.first is not None:
            self._uninflight(rq)
        if rq is not None:
            rq.later = None
        if self._mx is not None and rq is not None:
            self._mx.publish_fa(req, st)
        self.version += 1
        return self._settle(drops)

    def publish_snapshot(self, keys, q, location, slots=None, req=None, now=None, rb=None, kind="end", secondary=False):
        """A window snapshot for resume position q (blocks) is resident at `location`. `rb`: its rewind tail in blocks
        (None: the configured one, as the plan's `Plan.snap_rb`); `kind`: "end" or "fork"
        (a fork point snapshotted on its first resume, `Plan.snap_at`); `secondary`: a speculative candidate that lives
        only in free space (a secondary copy) until a resume uses it."""
        self.calls["publish_snapshot"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        if self.block_resume:
            self.counters["snapshot_without_window"] += 1  # (no window lifecycle: nothing to snapshot, no use)
            return []
        if q <= 0 or q > len(keys) or keys[q - 1] not in self.index:
            self.counters["snapshot_rejected"] += 1
            return []
        if rb is None:
            rb = self.cfg.rewind_blocks
        if secondary and not self.pc.copies:
            self.counters["spec_ignored"] += 1  # speculative snapshots exist only as secondary copies
            return []
        run = self.index[keys[q - 1]]
        ex = run.snaps.get(q)
        if ex is not None:
            if ex.secondary and not secondary:
                if ex.loc is st and ex.rb >= rb:
                    self._snap_promote(ex, kind)
                    self.version += 1
                    return self._settle([])
                drops = []
                self._drop_snap(ex, "replaced", drops)
                return self._settle(drops + self.publish_snapshot(keys, q, location, slots, req, now, rb, kind))
            if ex.loc is st:
                return []
            nb = sum(self.cfg.snapshot_bytes(q, rb).values())
            self.counters["drop_redundant_bytes"] += nb
            return [Drop(location, "snap", nb, "redundant", q=q, slots=slots, run=run)]
        sn = Snap(run, q, st, self.cfg.snapshot_bytes(q, rb), self.now, slots, rb=rb, kind=kind, secondary=secondary)
        bisect.insort(run.snap_q, q)
        run.snaps[q] = sn
        if secondary:
            st.add_secondary_bytes(sn.nbytes)
            st.secondary_snaps[sn] = None
            run.n_secondary_snaps += 1
            self.counters["spec_snaps"] += 1
            self.version += 1
            return self._settle([])
        st.add_bytes(sn.nbytes)
        st.snap_bytes += sn.total
        st.snaps[sn] = None
        self.lru_snaps[sn] = None
        self.n_snap += 1
        self._link_snap(sn)
        if kind == "fork":
            sn.fork_uses = 1
            self.fork.on_create()
            self.counters["fork_snaps"] += 1
        self.version += 1
        return self._settle([])

    def _link_snap(self, sn):
        run, q = sn.run, sn.q
        pred = pred_snap(run, q)
        if pred is not None:
            for t in list(pred.succ):
                if below(t, run, q):
                    self._remove_succ(pred, t)
                    self._add_succ(sn, t)
            self._add_succ(pred, sn)

    def _snap_promote(self, sn, kind="fork"):
        """A speculative (secondary) snapshot is used or published for real: it counts as capacity from now on."""
        st = sn.loc
        st.add_secondary_bytes(sn.nbytes, -1)
        st.secondary_snaps.pop(sn, None)
        sn.run.n_secondary_snaps -= 1
        sn.secondary = False
        st.add_bytes(sn.nbytes)
        st.snap_bytes += sn.total
        st.snaps[sn] = None
        self.lru_snaps[sn] = None
        self.n_snap += 1
        sn.kind = kind
        sn.last_use = sn.last_fork_use = self.now
        if kind == "fork":
            sn.fork_uses = 1
            self.fork.on_create()
        self._link_snap(sn)
        self.counters["spec_promoted"] += 1

    def transfer_main(self, req_ref, to_location, now=None, slots=None):
        """The request's working copy of its whole prefix now exists at `to_location` (e.g. ctx -> gen hand-off):
        that copy becomes the main copy of the FA blocks; the request's other working copies are released. Returns drop
        orders for copies that are now redundant. `slots`: the engine's slot of each block (chain positions 0..) at
        `to_location`, kept on the copies made there."""
        self.calls["transfer_main"] += 1
        if now is not None:
            self.now = now
        rq = self.reqs[req_ref]
        st = self.ls[to_location]
        drops = []
        keys = rq.keys
        m = self._match(keys, len(keys))
        new = []
        stay = self.pc.handoff_main == "ctx"  # (no block moves: the gen's copy is a working copy, then a secondary)
        sl = None if slots is None else (0, slots)
        if m:
            for r, lo, hi in self._path(self.index[keys[m - 1]], m):
                # copies here offered for local drops may be gone already: the request's own pages replace them
                if st.offer_runs or st.secondary_runs:
                    self._unoffer(r, lo, hi, st, drops)
                have = sum(min(c.b, hi) - max(c.a, lo) for c in r.ext if c.loc is st and c.a < hi and c.b > lo)
                if have:
                    self.counters["handoff_skip_bytes"] += st.fa_bytes(have)
                if stay:
                    self._ensure_copy(r, lo, hi, st, main=False, pin=1, slots=sl)
                elif rq.rest:  # (ctx_resident: what rested on the request's location before it stays its main copy)
                    self._ensure_copy(r, lo, hi, st, main=False, pin=1, slots=sl)
                    for a, b in self._minus(lo, hi, rq.rest):
                        self._set_main(r, a, b, st, 0, drops, "handoff", slots=sl)
                else:
                    self._set_main(r, lo, hi, st, 1, drops, "handoff", slots=sl)
                new.append((r, lo, hi, st))
        old, rq.pins = rq.pins, new
        for r, a, b, s in old:
            self._range_add(r, a, b, s, "pins", -1)
            self._reap(r, a, b, drops, "handoff")
            self._merge(r)
        for r, lo, hi, s in new:
            self._merge(r)
        for s, nb in rq.snap_res:
            s.add_bytes(nb, -1)
        rq.snap_res = []
        self._unplan(rq)
        rq.loc = st
        if self._mx is not None:
            self._mx.transfer_main(req_ref, st)
        self.version += 1
        return self._settle(drops)

    def dedupe_source(self, req_ref) -> bool:
        """In-flight dedupe: request `req_ref`, acquired with dedupe_source=False, computes now: lookups whose next
        block to compute is its first may wait for its prefill (as for a request acquired computing). False when
        there is nothing to register (unknown or ended, already registered, or its plan covered its chain)."""
        rq = self.reqs.get(req_ref)
        if rq is None or rq.later is None:
            return False
        rq.first, rq.later = rq.later, None
        self.inflight.setdefault(rq.first, []).append(rq)
        self.version += 1
        return True

    def _uninflight(self, rq):
        lst = self.inflight.get(rq.first)
        if lst is not None:
            if rq in lst:
                lst.remove(rq)
            if not lst:
                del self.inflight[rq.first]
        rq.first = None

    def rename_request(self, old_ref, new_ref):
        """Request `old_ref` is known as `new_ref` from now on (the service's orphans: a request the engine admitted
        again on another rank keeps its earlier registration under a new id until that rank frees it)."""
        if new_ref in self.reqs:
            raise KeyError(f"request {new_ref!r} already registered")
        rq = self.reqs.pop(old_ref)
        rq.ref = new_ref
        self.reqs[new_ref] = rq

    def finish(self, req_ref, now=None):
        """The request ended: its working copy becomes at rest (or is spilled, per policy). Returns orders."""
        self.calls["finish"] += 1
        if now is not None:
            self.now = now
        out = []
        rq = self._end_request(req_ref, out, "finish")
        keys = rq.keys
        m = self._match(keys, len(keys))
        if m:
            r0 = self.index[keys[m - 1]]
            self._touch_path(r0)
            if self._hint:
                self._hint_finished(r0)
            if rq.loc.loc.role == CTX and self.pc.ctx_finish_spill:
                out += self._finish_ctx_spill(r0, m, rq.loc)
            elif rq.loc.loc.role == GEN and (self.pc.gen_finish == "spill" or not rq.loc.loc.readable):
                if self.pc.gen_finish != "spill":
                    self.counters["finish_spill_unreadable"] += 1  # (gen_finish "stay", forced off here)
                out += self._spill(r0, m, rq.loc)
                if not rq.loc.loc.readable:  # (what found no room stays at rest where nobody reads it: tick retries)
                    for r, lo, hi in self._path(r0, m):
                        self._queue_respill(r, rq.loc)
            elif self.pc.flip_at_finish and self.pc.copies and rq.loc.loc.role == GEN:
                for r, lo, hi in self._path(r0, m):  # (its prefix goes back onto copies at its gen's targets, no bytes)
                    if r.secondary_at or self.pc.flip_leased:
                        self._flip(r, rq.loc, out, lo, hi)
        if self._gen_capped(rq.loc):
            out += self._rest_cap(rq.loc)  # (its prompt is at rest now)
        if self._mx is not None:
            self._mx.finish(req_ref, rq)
        self.version += 1
        return self._settle(out)

    def keep_lease(self, req_ref):
        """The request's lease outlives it: its end (finish) leaves the lease open, and the caller releases it
        (release) once its readers are done (several processes that read one plan, some still reading). Returns the
        lease (None: the request has no open lease)."""
        rq = self.reqs.get(req_ref)
        lease = rq.lease if rq is not None else None
        if lease is None or lease.released:
            return None
        rq.lease = None
        return lease

    def _unplan(self, rq):
        """planned_apart: the request's landing is reported (its lease released), or the request ended or moved: its
        working copies count in used from now on, wholly."""
        if rq is not None and rq.planned:
            rq.loc.add_planned(rq.planned, -1)
            rq.planned = None

    def _end_request(self, ref, out, reason):
        """Unregister request `ref`: its lease is released, its pins and snapshot reservations go (drops of what is
        then unheld, with `reason`, appended to `out`). Returns the request."""
        rq = self.reqs.pop(ref)
        self._unplan(rq)
        if rq.first is not None:
            self._uninflight(rq)
        if rq.lease is not None and not rq.lease.released:
            out += self.release(rq.lease)
        # (its lease points back at it: an ended request kept in that cycle, with its key list, would live until the
        # next full collection, and a full collection walks the whole directory)
        rq.lease = None
        for r, a, b, s in rq.pins:
            self._range_add(r, a, b, s, "pins", -1)
            self._reap(r, a, b, out, reason)
            self._merge(r)
        for s, nb in rq.snap_res:
            s.add_bytes(nb, -1)
        return rq

    def complete(self, move, now=None, slots=None):
        """The mover finished `move` (bytes at the destination are complete). Loads need no completion. `slots`: the
        destination's slots (FA: one per block of [move.a, move.b); snapshot: the snapshot's), kept on the new copy."""
        self.calls["complete"] += 1
        if now is not None:
            self.now = now
        drops = []
        if move.reason == "load" or move.done:
            return drops
        if move.reason == "stage":
            return self._stage_complete(move, slots)
        move.done = True
        self.moves.pop(move.id, None)
        src, dst = self.ls[move.src], self.ls[move.dst]
        self._end_outgoing(src, move)
        if move.kind == "fa":
            r, a, b = move.run, move.a, move.b
            self._unregister(move)
            dst.landed_fa(b - a)
            self._range_add(r, a, b, src, "moving", -1)
            # the main copy moves where the source copy is still the idle main copy; a follower's lease keeps it from
            # being idle, so the main copy moves under it and the follower is handed over to the new copy below
            ok = [c for c in r.ext if c.loc is src and c.main and c.a >= a and c.b <= b and not c.pins
                  and not c.moving]
            moved = 0
            for c in ok:
                n = c.b - c.a
                self._set_main(r, c.a, c.b, dst, 0, drops, "moved", slots=None if slots is None else (a, slots))
                moved += n
            if moved < b - a:
                self.counters["move_stale_blocks"] += (b - a) - moved
            if moved and src.working is not None:
                src.left_fa(src.fa_bytes(moved))
            for lease, _, fa_, fb in move.followers:
                if lease.released:
                    continue
                for c in [c for c in r.ext if c.loc is dst and c.main and c.a < min(fb, b) and c.b > max(fa_, a)]:
                    x, y = max(c.a, fa_, a), min(c.b, fb, b)
                    self._range_add(r, x, y, dst, "leases", 1)
                    lease.ranges.append((r, x, y, dst))
            move.followers = []
            self._reap(r, a, b, drops, "moved")
            self._merge(r)
        else:
            sn = move.snap
            dst.add_bytes(sn.nbytes, -1)
            sn.moving -= 1
            if sn.run.snaps.get(sn.q) is sn and sn.loc is src and not sn.leases:
                old = sn.slots
                self._snap_relocate(sn, dst)
                sn.slots = slots
                drops.append(Drop(src.loc, "snap", sn.total, "moved", q=sn.q, slots=old, run=sn.run))
            else:
                self.counters["move_stale_snaps"] += 1
        self.version += 1
        return self._settle(drops)

    def abort(self, move):
        """The mover gave up on `move`: the source stays the main copy."""
        self.calls["abort"] += 1
        drops = []
        if move.reason == "load" or move.done:
            return drops
        self._give_up_move(move, drops, "abort")
        if move.kind == "fa" and not move.src.readable:
            self._queue_respill(move.run, self.ls[move.src])  # (nobody can read them there: tick spills them again)
        self.version += 1
        return self._settle(drops)

    def _queue_respill(self, run, st):
        if any(c.loc is st and c.main and not c.busy() for c in run.ext):
            self._respill.setdefault((run, st), 0)

    def _respill_unreadable(self):
        """Main copies left at rest on an unreadable location (a spill that failed, or found no room, when their
        request ended there) cannot be read by anyone, so they must leave: plan their spill again, at most
        RESPILL_TRIES times per run; when no target takes them, or the tries are used up, drop them with everything that
        follows them in the chain (which no lookup can reach past them). Counters: respill_unreadable,
        dead_main_dropped (+ _blocks), dead_main_blocked (a request still uses a later block: retried next tick)."""
        out = []
        for (r, st), tries in list(self._respill.items()):
            copies = [c for c in r.ext if c.loc is st and c.main and not c.busy()] if r in self.lru_runs else []
            if not copies:
                del self._respill[(r, st)]  # (moved, in use again, or gone)
                continue
            if tries < self.RESPILL_TRIES:
                u = Unit("copies", 0.0, 0.0, st.fa_bytes(sum(c.b - c.a for c in copies)), run=r, copies=copies)
                t = self._choose_target(st, u.nbytes, u)
                ts = self._targets_for(st, u)
                if t is None and ts:
                    t0 = min(ts, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
                    need, p0 = self._room_need(t0, u)
                    out += self._make_room(t0, need, 1, {p0})
                    t = self._choose_target(st, u.nbytes, u) if self._valid(u, st) else None
                if t is not None:
                    self._respill[(r, st)] = tries + 1
                    self.counters["respill_unreadable"] += 1
                    out += self._plan_moves(u, st, t, "spill")
                    continue
            x = min(c.a for c in copies)
            if self._busy_after(r, x):
                self.counters["dead_main_blocked"] += 1
                continue
            n0 = self.counters["fa_blocks_dropped"]
            self._drop_after(r, x, "dead_main", out)
            del self._respill[(r, st)]
            self.counters["dead_main_dropped"] += 1
            self.counters["dead_main_dropped_blocks"] += self.counters["fa_blocks_dropped"] - n0
        return out

    def _busy_after(self, run, x):
        """Whether anything from chain position x of `run` on (its copies, its snapshots, the branches after x) is in
        use."""
        if any(c.b > x and c.busy() for c in run.ext) or any(q > x and run.snaps[q].busy() for q in run.snap_q):
            return True
        return any(self._busy_after(ch, ch.pos0) for ch in run.children if ch.pos0 > x)

    def _drop_after(self, run, x, reason, drops):
        """Drop `run` from chain position x on, with every branch that leaves it after x (branches first)."""
        for ch in [ch for ch in run.children if ch.pos0 > x]:
            self._drop_after(ch, ch.pos0, reason, drops)
        self._drop_tail(run, x, reason, drops)

    # ------------------------------------------------------------------ failures
    def drop_location(self, location, lost=None, now=None, runs=None, reason="lost", hand_over=None):
        """The bytes at `location` are gone: the process that held them died.

        `lost`: None = everything at `location` (a GPU; it then takes no unit until restore_location); else a
        function of a Copy or a Snap there: True (all of it), False / None (none of it) or a bool per block of a copy
        (a host location that lost one process's arena of several).

        - Requests registered at a wholly lost location end there (lease released, no spill).
        - With `lost_main_handover` (or `hand_over` "secondary": secondary copies only, notify_evicted), a lost main
          copy first passes to a copy of its blocks that survives (`_hand_over_lost`).
        - A chain whose main copy of a block is lost is cut before that block, with every branch that leaves the chain
          after it (residency stays prefix-closed: nothing after a lost block can be resumed from), and its snapshots
          past the cut. Lost non-main copies and lost snapshots go.
        - Pins and lease ranges on what is dropped are cut from their holders; a dropped snapshot leaves its lease.
          Moves that read or write dropped bytes, or that touch a wholly lost location, are settled now as given up
          and no longer tracked: a later complete / abort of one does nothing (the caller frees its destination).

        `runs`: the runs whose copies at `location` may be lost (None: every run); `reason`: of the drops.

        Returns (orders, refs of the requests ended, moves settled). The drops of copies at the lost location are among
        the orders: the caller must not send them to a dead process."""
        self.calls["drop_location"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        whole = lost is None
        out, ended = [], []
        if whole:
            for ref in [r for r, rq in self.reqs.items() if rq.loc is st]:
                self._end_request(ref, out, "lost")
                ended.append(ref)
        # what is lost here: block ranges per run (and the first lost main block, where its chain is cut)
        gone, cut = collections.defaultdict(list), {}
        mains = {} if hand_over or self.pc.lost_main_handover else None  # (lost main ranges, to hand over)
        for r in list(self.lru_runs if runs is None else runs):
            for c in r.ext:
                if c.loc is not st:
                    continue
                for a, b in self._lost_ranges(c, lost):
                    gone[r].append((a, b))
                    if c.main:
                        cut[r] = min(cut.get(r, a), a)
                        if mains is not None:
                            mains.setdefault(r, []).append((a, b))
        if mains:
            cut = self._hand_over_lost(st, mains, out, reason, hand_over == "secondary")
        frm = {}  # run -> first chain position dropped (its pos0: the whole run)
        stack = list(cut.items())
        while stack:
            r, x = stack.pop()
            if r in frm and frm[r] <= x:
                continue
            frm[r] = x
            stack += [(ch, ch.pos0) for ch in r.children if ch.pos0 > x]
        snaps = {sn for sn in list(st.snaps) + list(st.secondary_snaps) if self._lost_ranges(sn, lost)}
        for r, x in frm.items():
            snaps.update(r.snaps[q] for q in r.snap_q if q > x)

        def keep(r, a, b, s):
            x = frm.get(r)
            pieces = [(a, min(b, x) if x is not None else b)]
            if s is st:
                for ga, gb in gone.get(r, ()):
                    pieces = [p for pa, pb in pieces for p in ((pa, min(pb, ga)), (max(pa, gb), pb))]
            return [(pa, pb) for pa, pb in pieces if pa < pb]

        for rq in self.reqs.values():
            rq.pins = [(r, x, y, s) for r, a, b, s in rq.pins for x, y in keep(r, a, b, s)]
        for lease in self.leases.values():
            lease.ranges = [(r, x, y, s) for r, a, b, s in lease.ranges for x, y in keep(r, a, b, s)]
            if lease.snap is not None and lease.snap in snaps:
                lease.snap.leases -= 1
                lease.snap = None
        settled = []
        for mv in list(self.moves.values()):
            hit = whole and (mv.src is location or mv.dst is location)
            if mv.kind == "fa":
                x = frm.get(mv.run)
                hit = hit or (x is not None and mv.b > x) or (
                    mv.src is location and any(a < mv.b and b > mv.a for a, b in gone.get(mv.run, ())))
            else:
                hit = hit or mv.snap in snaps
            if hit:
                self._give_up_move(mv, out, "lost")
                settled.append(mv)
        for r, pieces in gone.items():
            for a, b in pieces:
                self._split(r, a)
                self._split(r, b)
                for c in [c for c in r.ext if c.loc is st and not c.main and c.a >= a and c.b <= b]:
                    self._remove_copy(r, c, out, reason)
            self._merge(r)
        for sn in sorted(snaps, key=lambda s: (s.run.rid, s.q)):
            if sn.run.snaps.get(sn.q) is sn:
                self._drop_snap(sn, reason, out)
        for r, x in sorted(frm.items(), key=lambda kv: (-kv[0].pos0, kv[0].rid)):  # branches before their parents
            self._drop_tail(r, x, reason, out)
        if whole:
            st.lost = True
            st.external = {k: 0.0 for k in st.external}
            self._retarget()
        self.counters["locations_lost" if whole else "location_parts_lost" if reason == "lost" else
                      f"location_parts_{reason}"] += 1
        self.version += 1
        return self._settle(out), ended, settled

    @staticmethod
    def _lost_ranges(c, lost):
        """Lost block ranges of copy c (a snapshot: [(0, 1)] when any of it is lost, else [])."""
        m = True if lost is None else lost(c)
        if not hasattr(c, "main"):
            return [(0, 1)] if m is True or (m not in (None, False) and any(m)) else []
        if m is True:
            return [(c.a, c.b)]
        if m is None or m is False:
            return []
        out, x = [], None
        for i, v in enumerate(m):
            if v and x is None:
                x = i
            elif not v and x is not None:
                out.append((c.a + x, c.a + i))
                x = None
        if x is not None:
            out.append((c.a + x, c.b))
        return out

    def _give_up_move(self, mv, drops, reason):
        """`mv` is given up (abort; its bytes are lost): the source stays the main copy, the destination's reservation
        goes; a later complete / abort of it does nothing. `reason`: of the drops the reap emits."""
        if mv.reason == "stage":
            return self._stage_given_up(mv, drops, reason)
        mv.done = True
        self.moves.pop(mv.id, None)
        src, dst = self.ls[mv.src], self.ls[mv.dst]
        self._end_outgoing(src, mv)
        self._ctx_retry_move(mv)
        if mv.kind == "fa":
            self._unregister(mv)
            mv.followers = []
            dst.reserve_fa(mv.b - mv.a, -1)
            self._range_add(mv.run, mv.a, mv.b, src, "moving", -1)
            self._reap(mv.run, mv.a, mv.b, drops, reason)
            self._merge(mv.run)
        else:
            dst.add_bytes(mv.snap.nbytes, -1)
            mv.snap.moving -= 1
            if self.pc.ctx_spill_retry:
                self._ctx_touch(mv.snap.run, mv.snap.loc, mv.snap)

    # ------------------------------------------------------------------ local reclaim (gen GPUs, ctx-pool GPUs)
    def offer(self, location, now=None, runs=False):
        """Units a generation GPU's process may drop on its own, the moment its engine lacks pages, without asking:
        every secondary copy there, then at-rest main copies -- tails of runs: units idle beyond H first, then
        lowest value (LRU: oldest) -- until PolicyConfig.gen_offer bytes (default gen_rest_reserve) are offered. Loads do not pick an offered secondary copy; moves from an offered copy go to its own node's
        host only (its process executes them). An offered copy stays offered until it is gone (dropped here, moved away,
        or dropped by the process: `drop_local`) or a request reads it: `acquire` lists it in the lease's `secure`, and
        the read may start only once the process confirmed it still holds the pages and will not drop them (`secured`,
        which ends the offer). A main tail is offered only when dropping it touches nothing in use: every block of it
        has its main copy there, idle, and no other copy but idle secondary copies, no branch leaves the run inside it,
        no snapshot beyond its start is in use.
        With ctx_hold, a ctx GPU of the ctx pool (whose engine asks for pages before it lacks them: the caller knows)
        offers every such tail that no demotion target has room for and that is worth less than what its cheapest
        demotion target would drop to take it (dropping it there is the smaller loss: a demotion into a full target
        loses that target's units instead); without it, nothing.
        Returns [(kind, Copy list)] in drop order: kind "secondary" first, then "main" (one entry per run), each list
        in block order (a process short of a few pages drops only a unit's last pages: `drop_local` cuts the chain at
        the first of them); with `runs`, [(kind, Copy list, run)]."""
        self.calls["offer"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        if st.lost or st.loc.kind != GPU:
            return []
        hold = False
        if st.loc.role == GEN:
            target = self.pc.gen_offer or self.pc.gen_rest_reserve
        elif st.loc.role == CTX and self.pc.ctx_pool and self.pc.ctx_hold:
            hold = True
            target = float("inf")
        else:
            return []
        if target <= 0:
            return []
        out = []
        # (every unit's copies in block order: its process may drop only the last pages of a unit)
        for run in st.secondary_runs:
            cs = sorted((c for c in run.ext if c.loc is st and c.secondary), key=lambda c: c.a)
            for c in cs:
                c.offered = True
            out.append(("secondary", cs, run))
        mains, nbytes = [], 0.0
        for run in list(st.offer_runs):
            cs = sorted((c for c in run.ext if c.loc is st and c.offered and c.main), key=lambda c: c.a)
            if not cs:
                del st.offer_runs[run]
                continue
            nbytes += st.fa_bytes(sum(c.b - c.a for c in cs))
            if not any(c.busy() for c in cs):  # (a unit being read or moved is not droppable now)
                mains.append((run, cs))
        if nbytes < target:
            H = self._dead_age() if self.pc.ladder else self.stats.H
            cands, units = [], {}
            for run in st.runs:
                if run in st.offer_runs:
                    continue
                a = self._offer_tail(run, st)
                if a is None:
                    continue
                if hold:
                    u = self._tail_unit(run, self.now)
                    if u is None or self._choose_target(st, u.nbytes, u) is not None:
                        continue  # (a target has room for it: a demotion keeps it)
                    units[run] = u
                age = self.now - run.last_use
                nb = st.fa_bytes(run.end - a)
                v = run.last_use if self.pc.kind == "lru" else \
                    self._p(age, run) * self.cfg.cost_ms(a, run.end - a) / max(nb, 1)
                cands.append((age <= H, v, -age, run.rid, run, a, nb))
            if units:
                # (a tail worth more than what the target would lose for it is not offered: demoted when room is due)
                losses = self._hold_losses(st, max(u.nbytes for u in units.values()))
                less = {r for r, u in units.items() if losses is not None and self._worth_less(u, u.nbytes, losses)}
                cands = [x for x in cands if x[4] in less]
            cands.sort(key=lambda x: x[:4])
            for *_k, run, a, nb in cands:
                if nbytes >= target:
                    break
                self._split(run, a)
                cs = sorted((c for c in run.ext if c.loc is st and c.a >= a), key=lambda c: c.a)
                for c in cs:
                    c.offered = True
                st.offer_runs[run] = None
                mains.append((run, cs))
                nbytes += nb
                self.counters["offered_bytes"] += nb
        out += [("main", cs, run) for run, cs in mains]
        return out if runs else [(k, cs) for k, cs, _ in out]

    def _hold_losses(self, st, need):
        """ctx_hold: what st's cheapest demotion target would lose to take up to `need` bytes from st (`_losses`); None
        when it has nothing to drop or st has no target."""
        ts = self._targets.get(st) or ()
        if not ts:
            return None
        t0 = min(ts, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
        losses = self._losses(t0, self.now, need)
        return losses if losses[0] else None

    def offered_bytes(self, location):
        """FA bytes of the main copies offered at `location` (its process may drop them on its own)."""
        st = self.ls[location]
        n = 0
        for run in st.offer_runs:
            n += sum(c.b - c.a for c in run.ext if c.loc is st and c.offered and c.main)
        return st.fa_bytes(n)

    def ctx_reclaims(self, location, on: bool) -> None:
        """Whether the rank of ctx GPU `location` gives its pages back ahead of a prefill (its FREE reports carry its
        demand, it drops offered units on its own: HELLO reclaim). ctx_pool_room checks a host's unit per pool only
        there; elsewhere the tightest pool answers, as without the switch."""
        st = self.ls[location]
        st.room_by_pool = bool(on and st.accept_reserve and self.pc.ctx_pool_room and len(st.cap) > 1)

    def _to_secure(self, segs):
        """{gen Location: (slots, runs)} of offered main copies on a plan's resumed prefix (its main-copy segments,
        whichever copy the plan reads them from: dropping one cuts the chain there). Before any read starts, each one's
        process must confirm it still holds those pages and takes their units out of its offer (`secured`)."""
        out = {}
        for r, a, b, s in segs:
            if not s.offer_runs or r not in s.offer_runs:
                continue
            for c in r.ext:
                if c.offered and c.main and c.loc is s and c.a < b and c.b > a:
                    sl, runs = out.setdefault(s.loc, ([], []))
                    if c.slots is not None:
                        sl.extend(int(v) for v in c.slots)
                    if r not in runs:
                        runs.append(r)
        return out

    def secured(self, lease, location, ok):
        """The process at `location` answered for the lease's offered copies there: ok = it still held every page and
        took their units out of its offer: they are ordinary copies again (readable; offered anew only as a fresh idle
        tail). Not ok = it had dropped some (its drop_local came first and cut the plan): the caller fails the read. A
        lease released meanwhile changes nothing (an offer sent after the question may have offered the units again)."""
        self.calls["secured"] += 1
        self._snap_secured(lease, location, ok)
        got = lease.secure.pop(location, None)
        if not ok:
            self.counters["secure_failed"] += 1
            return
        if got is None or lease.released:
            return
        st = self.ls[location]
        for r in got[1]:
            for c in r.ext:
                if c.loc is st and c.offered and c.main:
                    c.offered = False
            st.offer_runs.pop(r, None)
            self._merge(r)

    def _offer_tail(self, run, st):
        """Start of the longest tail [a, end) of `run` that `offer` may offer at st, or None."""
        end = run.end
        cut = run.pos0
        for ch in run.children:
            cut = max(cut, ch.pos0)
        for c in run.ext:
            if c.b <= cut:
                continue
            if c.loc is st:
                if not c.main or c.offered or c.busy():
                    cut = c.b
            elif not c.secondary:  # (a main copy elsewhere, or a copy in use; idle secondary copies go with it)
                cut = c.b
        for q in run.snap_q:
            if q > cut and run.snaps[q].busy():
                cut = q
        return cut if cut < end else None

    def drop_local(self, location, slots, now=None):
        """The process at `location` dropped these slots of offered copies on its own (its engine needed the pages):
        the directory forgets them, as a lost part of the location (`drop_location`): an offered main copy cuts its
        chain there. Slots of copies that are not offered are ignored. Returns the orders: what dies with a cut, here
        and elsewhere, incl. its snapshots; the reported slots are left out of every drop here."""
        lost = {int(x) for x in slots}
        out = []
        for o in self.drop_offered(location, lambda c: [int(v) in lost for v in c.slots] if c.slots is not None
                                   else False, now):
            if o.loc is location and o.kind == "fa" and o.slots is not None:
                keep = [int(v) for v in o.slots if int(v) not in lost]
                if not keep:
                    continue
                if len(keep) < len(o.slots):  # (a cut copy: the pages the process still holds go back to it)
                    o = Drop(o.loc, "fa", self.ls[location].fa_bytes(len(keep)), o.reason, o.a, o.b, slots=keep,
                             run=o.run)
            out.append(o)
        return out

    def drop_offered(self, location, which, now=None):
        """`drop_local` by copy: `which(copy)` -> True, False or a bool per block of an offered copy at `location`."""
        self.calls["drop_local"] += 1
        st = self.ls[location]
        runs = list(st.offer_runs) + [r for r in st.secondary_runs if r not in st.offer_runs]

        def lost(c):
            if not hasattr(c, "main") or not c.offered:
                return False
            m = which(c)
            if m is True or m is False or m is None:
                return bool(m)
            return m if any(m) else False

        nb0 = st.held_rest()
        if self._mx is not None:
            for r in runs:
                for c in r.ext:
                    m = lost(c) if c.loc is st else False
                    if m is False:
                        continue
                    a = c.a if m is True else c.a + m.index(True)
                    n = (c.b - c.a) if m is True else sum(1 for v in m if v)
                    self._mx.drop_local(st, r, a, n, self.now - r.last_use)
        orders, _, _ = self.drop_location(location, lost, now, runs=runs, reason="local")
        self.counters["local_drop_bytes"] += max(0.0, nb0 - st.held_rest())
        return orders

    def _unoffer(self, run, a, b, st, drops):
        """Offered copies at st in [a, b) are dropped (a request's own pages there replace them; its process may
        have dropped them already). Returns the block ranges that were main copies."""
        if not any(c.offered and c.loc is st and c.a < b and c.b > a for c in run.ext):
            return ()
        self._split(run, a)
        self._split(run, b)
        mains = []
        for c in [c for c in run.ext if c.offered and c.loc is st and c.a >= a and c.b <= b]:
            if c.main:
                mains.append((c.a, c.b))
            self._remove_copy(run, c, drops, "unoffered")
        return mains

    def _rest_cap(self, st):
        """Rest cap: st (a gen GPU) holds for the pool alone at most (1 - low watermark) x FA capacity -
        gen_rest_reserve (a ctx GPU with a residency cap: ctx_pool_cap); beyond it secondary copies go (oldest first),
        then the location makes room (demotes or drops) for the rest. Moves out of st count as gone."""
        limit = st.pool_cap or ((1.0 - st.low) * st.fa_cap() - self.pc.gen_rest_reserve)
        over = st.held_rest() - st.outgoing - limit
        if over <= 0:
            return []
        self.counters["rest_cap_over"] += 1
        out = []
        while over > 0 and st.secondary_runs:
            over = self._drop_oldest_secondary_run(st, over, out, "rest_cap")
        if over > 0:
            out += self._make_room(st, over, pools={p for p, _ in st.fa_pools})
        return out

    def _gen_capped(self, st):
        return self.pc.gen_rest_reserve > 0 and st.loc.kind == GPU and st.loc.role == GEN and not st.lost

    def restore_location(self, location):
        """A wholly lost location is back (its process restarted, empty): it takes units again."""
        st = self.ls[location]
        if st.lost:
            st.lost = False
            self._retarget()

    def set_capacity(self, location, capacity):
        """`location`'s capacity changes (a host whose node lost or regained a process's arena): {pool: bytes}. A
        location over its new capacity makes room at the next tick."""
        st = self.ls[location]
        for k, v in capacity.items():
            st.cap[k] = float(v)
        self.version += 1

    def _retarget(self):
        self._targets = {s: [t for t in self._target_list(s) if not t.lost] for s in self.states}
        if self._flip_to:
            self._flip_to = {s: [t for t in ts if not t.lost] for s, ts in self._flip_to.items()}

    def report_free(self, location, free_bytes, shortfall=0.0, now=None):
        """Engine report of free bytes (and an admission shortfall). Below the low watermark the location demotes
        its lowest-value at-rest units until it is back at the high watermark. Returns [Move | Drop]."""
        self.calls["report_free"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        st.set_free(free_bytes)
        if st.planned_on:
            st.set_demand(shortfall)
        p, f, c = st.tight()
        if st.planned_on:  # (the shortfall below holds the planned landings the demand reaches)
            f += min(st.planned[p], st.demand[p])
        f += st.outgoing - shortfall
        out = []
        if f < st.low_free(c):
            out = self._make_room(st, st.high_free(c) - f, pools={p})
        if self._gen_capped(st) or st.pool_cap:
            out += self._rest_cap(st)
        return self._settle(out)

    def make_room_in(self, location, lifecycle, nbytes, now=None):
        """A rank's claim on the pool of one lifecycle (a ctx GPU whose window pool lacks one chunk's pages while no
        chunk runs; an FA claim would keep the FA pool the tightest, and report_free makes room in the tightest pool
        only): room for `nbytes` there, made by that pool's own units (_make_room pools={pool}). Returns
        [Move | Drop]."""
        self.calls["make_room_in"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        return self._settle(self._make_room(st, float(nbytes), pools={st.lc_pool[lifecycle]}))

    def tick(self, now):
        """Background step: the reuse predictor's census, lease expiry, then per location the watermarks and the
        gen rest cap. Returns [Move | Drop]."""
        self.calls["tick"] += 1
        self.now = now
        if self._mx is not None:
            self._mx.tick(now)
        out = []
        if self.pr is not None and now >= self.pr.next_census:
            self.pr.census(now, list(self.lru_runs))
        if self.pc.lease_timeout_s is not None:
            for lease in [l for l in self.leases.values() if now - l.t > self.pc.lease_timeout_s]:
                self.counters["lease_expired"] += 1
                out += self.release(lease)
        if self.pc.move_stale_s is not None:
            gone = []
            for mv in self.moves.values():  # (in the order they were planned)
                if now - mv.t0 <= self.pc.move_stale_s:
                    break
                if not mv.stale:
                    # its bytes no longer count as free at its source (a later complete / abort subtracts nothing)
                    mv.stale = True
                    st = self.ls[mv.src]
                    st.outgoing = max(0.0, st.outgoing - mv.nbytes * (mv.reason != "stage"))
                    self.counters["move_stale"] += 1
                    self.counters["move_stale_bytes"] += mv.nbytes
                    if self.pc.move_deadline_s > 0 and mv.reason != "load":
                        gone.append(mv)  # (move_deadline_s: it stops pinning its source)
            for mv in gone:  # (as abort: the source stays the main copy; the service frees the destination on DONE)
                self.counters["move_stale_released"] += 1
                self._give_up_move(mv, out, "stale")
                if mv.kind == "fa" and not mv.src.readable:
                    self._queue_respill(mv.run, self.ls[mv.src])
            self.version += 1 if gone else 0
        if self.grants:
            out += self._end_grants(now)  # (prefix streaming: grants past their deadline, or whose lease ran out)
        if self._respill:
            out += self._respill_unreadable()
        if self.pc.ctx_spill_retry:
            out += self._retry_ctx_spills()
        for st in self.states:
            p, f, c = st.tight()
            f += st.outgoing
            if c and f < st.low_free(c):
                out += self._make_room(st, st.high_free(c) - f, pools={p})
            if self._gen_capped(st) or st.pool_cap:
                out += self._rest_cap(st)
        return self._settle(out)

    # ================================================================== structure helpers
    def _match(self, keys, n):
        idx = self.index
        if n == 0:
            return 0
        if keys[n - 1] in idx:
            return n
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if keys[mid - 1] in idx:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @staticmethod
    def _path(r0, m):
        segs = []
        r, hi = r0, m
        while r is not None:
            segs.append((r, r.pos0, hi))
            hi = r.pos0
            r = r.parent
        return segs

    @property
    def n_sup(self):
        return len(self.sup_snaps)

    def _add_succ(self, p, s):
        if not p.succ and not self._fork_valued(p):
            self.sup_snaps[p] = None
        p.succ.append(s)
        s.pred = p

    def _remove_succ(self, p, s):
        p.succ.remove(s)
        s.pred = None
        if not p.succ:
            self.sup_snaps.pop(p, None)

    def _touch(self, run):
        run.last_use = self.now
        self.lru_runs.move_to_end(run)
        for st in run.locs:
            st.runs.move_to_end(run)

    def _touch_path(self, r):
        while r is not None:
            self._touch(r)
            r = r.parent

    def _touch_snap(self, sn):
        sn.last_use = self.now
        self.lru_snaps.move_to_end(sn)
        sn.loc.snaps.move_to_end(sn)

    # ------------------------------------------------------------------ copies
    def _split(self, run, x):
        new = None
        for c in run.ext:
            if c.a < x < c.b:
                d = Copy(x, c.b, c.loc, c.main, c.pins, c.leases, c.moving, _slice(c.slots, x - c.a, None), c.secondary,
                         c.offered, c.staged)
                c.slots = _slice(c.slots, 0, x - c.a)
                c.b = x
                if new is None:
                    new = []
                new.append(d)
        if new:
            run.ext.extend(new)

    def _merge(self, run):
        ext = run.ext
        if len(ext) < 2:
            return
        ext.sort(key=lambda c: (c.loc.loc.id, c.a))
        out = [ext[0]]
        for c in ext[1:]:
            p = out[-1]
            if p.b == c.a and p.same_state(c):
                p.b = c.b
                p.slots = _concat(p.slots, c.slots)
            else:
                out.append(c)
        run.ext = out

    def _range_add(self, run, a, b, st, field, d):
        self._split(run, a)
        self._split(run, b)
        pins = field == "pins"
        for c in run.ext:
            if c.loc is st and c.a >= a and c.b <= b:
                if pins:
                    self._pin_main(c, -1)
                setattr(c, field, getattr(c, field) + d)
                if pins:
                    self._pin_main(c, 1)
                if c.secondary and d > 0:
                    self._secondary_off(run, c)  # a secondary copy that is read / pinned counts as capacity again

        if self.pc.ctx_spill_retry:
            self._ctx_touch(run, st)

    @staticmethod
    def _pin_main(c, sign):
        """Pinned main bytes at c's location (LocState.pinned_main): -1 before a change of c's state, +1 after."""
        if c.main and c.pins:
            st = c.loc
            st.pinned_main += sign * st.fa_bytes(c.b - c.a)

    def _main_delta(self, run, st, n):
        k = run.locs.get(st, 0) + n
        if k:
            if st not in run.locs:
                st.runs[run] = None
            run.locs[st] = k
        else:
            run.locs.pop(st, None)
            st.runs.pop(run, None)
        st.main_bytes += st.fa_bytes(n)

    def _new_copy(self, run, a, b, st, main, pins=0, slots=None):
        c = Copy(a, b, st, main, pins=pins, slots=slots)
        run.ext.append(c)
        st.add_fa(b - a)
        if main:
            self._main_delta(run, st, b - a)
        self._pin_main(c, 1)
        if self.pc.ctx_spill_retry:
            self._ctx_touch(run, st)
        return c

    def _remove_copy(self, run, c, drops, reason):
        self._pin_main(c, -1)
        run.ext.remove(c)
        st = c.loc
        if c.secondary:
            st.add_secondary_fa(c.b - c.a, -1)
            self._secondary_delta(run, st, -(c.b - c.a))
        else:
            st.add_fa(c.b - c.a, -1)
        if c.main:
            self._main_delta(run, st, -(c.b - c.a))
        nb = st.fa_bytes(c.b - c.a)
        drops.append(Drop(st.loc, "fa", nb, reason, c.a, c.b, slots=c.slots, run=run))
        self.counters[f"drop_{reason}_bytes"] += nb

    def _reap(self, run, a, b, drops, reason):
        """Non-main copies in [a, b) that nothing holds any more: dropped (single copy at rest), or with secondary
        copies on kept as secondary copies (free space only)."""
        dead = [c for c in run.ext if not c.main and not c.secondary and not c.busy() and c.a < b and c.b > a]
        if self.pc.copies:
            at = self.pc.copies_at
            for c in dead:
                if (HOST if c.loc.loc.kind == HOST else c.loc.loc.role) in at:
                    self._secondary_on(run, c)
                    self.counters["secondary_made_bytes"] += c.loc.fa_bytes(c.b - c.a)
                else:
                    self._remove_copy(run, c, drops, reason)
            return
        for c in dead:
            self._remove_copy(run, c, drops, reason)

    # ------------------------------------------------------------------ secondary copies
    def _secondary_delta(self, run, st, n):
        k = run.secondary_at.get(st, 0) + n
        if k:
            run.secondary_at[st] = k
            if n > 0:
                st.secondary_runs[run] = None
                st.secondary_runs.move_to_end(run)
        else:
            run.secondary_at.pop(st, None)
            st.secondary_runs.pop(run, None)

    def _secondary_on(self, run, c):
        """Idle non-main copy c becomes a secondary: free space for the accounting, still readable."""
        n = c.b - c.a
        c.secondary, c.staged = True, False
        c.loc.add_fa(n, -1)
        c.loc.add_secondary_fa(n)
        self._secondary_delta(run, c.loc, n)

    def _secondary_off(self, run, c):
        """Secondary copy c is pinned, leased or becomes the main copy: it counts as capacity again."""
        n = c.b - c.a
        c.secondary = False
        c.loc.add_secondary_fa(n, -1)
        c.loc.add_fa(n)
        self._secondary_delta(run, c.loc, -n)

    def _drop_oldest_secondary_run(self, st, over, drops, reason):
        """Drop every secondary copy at st of the run whose secondary copies there are the oldest; returns `over` less
        their bytes (subtracted copy by copy)."""
        run = next(iter(st.secondary_runs))
        for c in [c for c in run.ext if c.loc is st and c.secondary]:
            over -= st.fa_bytes(c.b - c.a)
            self._remove_copy(run, c, drops, reason)
        st.secondary_runs.pop(run, None)  # (no secondary copy left there)
        return over

    def _reclaim(self, st, drops):
        """Drop secondary copies at st (oldest first: FA secondary copies, then speculative snapshots) until used +
        external + secondary fit the capacity. O(1) per secondary copy, no data moves."""
        over = st.over()
        while over > 0:
            if st.secondary_runs:
                over = self._drop_oldest_secondary_run(st, over, drops, "reclaim")
            elif st.secondary_snaps:
                sn = next(iter(st.secondary_snaps))
                over -= sn.total
                self._drop_snap(sn, "reclaim", drops)
            else:
                break

    def _settle(self, out):
        """End of a public call: reclaim secondary copies wherever used / external grew past the capacity."""
        g = self._grew
        if g:
            for st in sorted(g, key=lambda x: x.loc.id) if len(g) > 1 else g:
                if (st.secondary_runs or st.secondary_snaps) and st.over() > 0 and not self._private(st):
                    self._reclaim(st, out)
            g.clear()
        return out

    def _ensure_copy(self, run, a, b, st, main, pin, slots=None):
        """A copy of blocks [a, b) at st (made where missing; `main` / `pin` applied to all of it). `slots`:
        (first position, per-block slots) the engine reported for st: new copies take theirs, copies at st that had
        none get them; copies that had slots keep them."""
        self._split(run, a)
        self._split(run, b)
        have = sorted((c for c in run.ext if c.loc is st and c.a < b and c.b > a), key=lambda c: c.a)
        x = a
        for c in have:
            if c.a > x:
                self._new_copy(run, x, c.a, st, main, pins=pin, slots=_slots_at(slots, x, c.a))
            self._pin_main(c, -1)
            if c.secondary:
                self._secondary_off(run, c)
            if main and not c.main:
                c.main, c.staged = True, False  # (a staged copy that becomes the main copy is no staged copy)
                self._main_delta(run, st, c.b - c.a)
            c.pins += pin
            self._pin_main(c, 1)
            if c.slots is None:
                c.slots = _slots_at(slots, c.a, c.b)
            x = c.b
        if x < b:
            self._new_copy(run, x, b, st, main, pins=pin, slots=_slots_at(slots, x, b))

        if self.pc.ctx_spill_retry:
            self._ctx_touch(run, st)

    def _set_main(self, run, a, b, st, pin, drops, reason, slots=None):
        self._split(run, a)
        self._split(run, b)
        for c in run.ext:
            if c.main and c.loc is not st and c.a >= a and c.b <= b:
                self._pin_main(c, -1)
                c.main = False
                self._main_delta(run, c.loc, -(c.b - c.a))
        self._ensure_copy(run, a, b, st, True, pin, slots)
        self._reap(run, a, b, drops, reason)

    def _unregister(self, move):
        lst = self.moves_by_run.get(move.run)
        if lst is not None:
            lst.remove(move)
            if not lst:
                del self.moves_by_run[move.run]

    def _snap_relocate(self, sn, dst):
        src = sn.loc
        src.add_bytes(sn.nbytes, -1)
        src.snap_bytes -= sn.total
        src.snaps.pop(sn, None)
        sn.loc = dst
        dst.add_bytes(sn.nbytes)
        dst.snap_bytes += sn.total
        dst.snaps[sn] = None

    # ------------------------------------------------------------------ drops of whole units
    def _drop_snap(self, sn, reason, drops):
        run = sn.run
        del run.snaps[sn.q]
        run.snap_q.remove(sn.q)
        st = sn.loc
        if sn.secondary:
            st.add_secondary_bytes(sn.nbytes, -1)
            st.secondary_snaps.pop(sn, None)
            run.n_secondary_snaps -= 1
            drops.append(Drop(st.loc, "snap", sn.total, reason, q=sn.q, slots=sn.slots, run=sn.run))
            self.counters[f"drop_{reason}_bytes"] += sn.total
            return
        st.add_bytes(sn.nbytes, -1)
        st.snap_bytes -= sn.total
        st.snaps.pop(sn, None)
        self.lru_snaps.pop(sn, None)
        self.n_snap -= 1
        p = sn.pred
        if p is not None:
            self._remove_succ(p, sn)
        succ, sn.succ = sn.succ, []
        self.sup_snaps.pop(sn, None)
        for t in succ:
            t.pred = None
            if p is not None:
                self._add_succ(p, t)
        drops.append(Drop(st.loc, "snap", sn.total, reason, q=sn.q, slots=sn.slots, run=sn.run))
        self.counters[f"drop_{reason}_bytes"] += sn.total
        self.counters["snap_drops"] += 1

    def _drop_tail(self, run, u0, reason, drops):
        """Drop FA [u0, end) of `run` (all copies; none may be busy) and its snapshots beyond u0."""
        for q in [q for q in run.snap_q if q > u0]:
            self._drop_snap(run.snaps[q], reason, drops)
        self._split(run, u0)
        for c in [c for c in run.ext if c.a >= u0]:
            self._remove_copy(run, c, drops, reason)
        gone = run.keys[u0 - run.pos0:]
        collections.deque(map(self.index.__delitem__, gone), maxlen=0)
        del run.keys[u0 - run.pos0:]
        self.counters["fa_blocks_dropped"] += len(gone)
        if self._hint:
            self._hint_dropped(run, gone)
        if not run.keys:
            self.lru_runs.pop(run, None)
            for st in list(run.locs):
                st.runs.pop(run, None)
            run.locs.clear()
            if run.parent is not None:
                run.parent.children.remove(run)
        self.version += 1

    def _drop_unit(self, u, reason):
        if self._mx is not None:
            self._mx.drop_unit(u, reason)
        drops = []
        if reason == "capacity":
            if self._age_edges is not None:
                self._count_capacity_drop(u)
            if self.drop_ages is not None:
                self.drop_ages.append((u.age, u.nbytes))
            if (self.pc.kind == "value" or self._oracle_alive) and u.v >= 0:
                self.price = u.v if not self.price else 0.95 * self.price + 0.05 * u.v
        if u.kind == "tail":
            self._drop_tail(u.run, u.a, reason, drops)
        elif u.kind == "snap":
            self._drop_snap(u.snap, reason, drops)
        self.version += 1
        return drops

    # ================================================================== policy: value and victims
    def _tail_unit(self, run, now):
        end = run.end
        cut = run.pos0
        for ch in run.children:
            if ch.pos0 > cut:
                cut = ch.pos0
        for c in run.ext:
            if c.b > cut and c.busy():
                cut = c.b
        qs = run.snap_q
        if run.n_secondary_snaps:
            qs = [q for q in qs if not run.snaps[q].secondary]
        for q in qs:
            if q > cut and run.snaps[q].busy():
                cut = q
        if cut >= end:
            return None
        fa_bpb = self.cfg.fa_block_bytes
        age = now - run.last_use
        if self.block_resume:
            # every block is a resume point: dropping [cut, end) loses its recompute after the prefix that stays
            nbytes = (end - cut) * fa_bpb
            if self.pc.kind == "lru":
                v = run.last_use
            elif self.pc.kind == "oracle":
                v = self._oracle_v(run, cut, end, cut, nbytes, now, age)
            else:
                v = self._p(age, run) * self.cfg.cost_ms(cut, end - cut) / max(nbytes, 1)
            return Unit("tail", v, age, nbytes, run=run, a=cut)
        i = bisect.bisect_right(qs, cut)
        inside = qs[i:]
        if not inside or inside[-1] < end:
            # FA beyond the last snapshot of this run serves no resume point: dead weight
            u0 = max(cut, inside[-1]) if inside else cut
            v = run.last_use if self.pc.kind == "lru" else 0.0
            return Unit("tail", v, age, (end - u0) * fa_bpb, run=run, a=u0)
        s_end = run.snaps[inside[-1]]
        u0 = max(cut, inside[-2]) if len(inside) >= 2 else cut
        snaps = [run.snaps[q] for q in inside if q > u0]
        nbytes = (end - u0) * fa_bpb + sum(s.total for s in snaps)
        if self.pc.kind == "lru":
            v = run.last_use
        else:
            f = s_end.pred.q if s_end.pred is not None else 0
            f = min(f, u0)
            if self.pc.kind == "oracle":
                v = self._oracle_v(run, u0, end, f, nbytes, now, age)
            else:
                v = self._p(age, run) * self.cfg.cost_ms(f, end - f) / max(nbytes, 1)
        return Unit("tail", v, age, nbytes, run=run, a=u0, snaps=snaps)

    def _oracle_v(self, run, a, b, f, nbytes, now, age):
        """Oracle value of FA [a, b) of run (resume fallback f <= a). oracle_level "full": recompute the next user
        saves, per byte, per second until it comes; 0 when no request ever resumes through it. "time": the current
        value's cost per byte over the seconds to the next use. "alive": the current value function for units some
        request will use again; -1 (dropped first) for the others."""
        dt, ce = self.next_use(run, a, b, now)
        lvl = self.pc.oracle_level
        if dt == float("inf") or ce <= a:
            return 0.0 if lvl == "full" else -1.0
        if lvl == "full":
            return self.cfg.cost_ms(f, ce - f) / max(nbytes, 1) / max(dt, 1.0)
        c = self.cfg.cost_ms(f, b - f) / max(nbytes, 1)
        return c / max(dt, 1.0) if lvl == "time" else self._p(age, run) * c

    def _p(self, age, run=None):
        """Reuse probability of a unit idle for `age` s: the learned survival, with the age ladder on top
        (probably dead beyond max idle + margin; held near the idle cap for sessions that showed capped gaps); with
        reuse_model "predict", times the predictor's P(used again)^predict_gamma once it is ready."""
        pr = self.pr
        if pr is not None and pr.ready and run is not None:
            return self._p_survival(age, run) * pr.p(run, self.now) ** self.pc.predict_gamma
        return self._p_survival(age, run)

    def _p_survival(self, age, run=None):
        """The survival model alone (with the ladder)."""
        p = self.stats.p_reuse(age)
        pc = self.pc
        if not pc.ladder:
            return p
        dead = self._dead_age()
        if age > dead:
            return self.stats.floor * pc.dead_factor
        if run is not None and run.long_idle and age >= pc.max_idle_s - pc.cap_lead_s:
            return max(p, pc.cap_return_p)
        return p

    def _dead_age(self):
        return self.pc.max_idle_s + self.pc.idle_margin_s

    def _fork_valued(self, sn):
        return self.pc.fork_snapshots and (sn.kind == "fork" or sn.fork_uses > 0)

    def _snap_value(self, sn, now):
        if self.pc.kind == "lru":
            return sn.last_use
        f = sn.pred.q if sn.pred is not None else 0
        if self.pc.kind == "oracle":
            dt = self.snap_use(sn, now)
            if dt == float("inf"):
                return 0.0 if self.pc.oracle_level == "full" else -1.0
            if self.pc.oracle_level != "alive":
                return self.cfg.cost_ms(f, sn.q - f) / max(sn.total, 1) / max(dt, 1.0)
        if self._fork_valued(sn):
            # learned hazard of a fork point with k uses, idle since its last use
            p = self.fork.value(sn.fork_uses, now - sn.last_fork_use)
        else:
            w = self.stats.superseded_weight(self.n_sup, self.n_snap) if sn.succ else 1.0
            p = self._p(now - sn.last_use, sn.run) * w
        return p * self.cfg.cost_ms(f, sn.q - f) / max(sn.total, 1)

    def _snap_unit(self, sn, now):
        """A superseded snapshot is a unit of its own; a leaf snapshot (the newest on its chain) only dies with the
        FA tail it makes usable (dropping it alone would turn that whole tail into dead weight)."""
        if sn.busy():
            return None
        tu = self._tail_unit(sn.run, now)
        if tu is not None and sn.q > tu.a:
            return tu  # dies with its run's tail: the candidate is that tail
        if not sn.succ:
            return None
        return Unit("snap", self._snap_value(sn, now), now - sn.last_use, sn.total, snap=sn)

    def _cands(self, it, make, now, relevant, limit, pre=None, src=-1):
        """Up to `limit` eligible candidates from an iterator of objects in (roughly) oldest-first order. `pre`: a
        cheap necessary condition for an object's unit to hold bytes in `relevant` (objects failing it are skipped
        without building their unit: the same candidates, the same skip count)."""
        out = []
        skipped = 0
        for obj in it:
            if pre is not None and not pre(obj, relevant):
                skipped += 1
                if skipped > 4 * max(limit, 32):
                    break
                continue
            u = make(obj, now)
            if u is None or (relevant is not None and not self._in(u, relevant)):
                skipped += 1
                if skipped > 4 * max(limit, 32):
                    break
                continue
            u.src = src
            out.append(u)
            if len(out) >= limit:
                break
        return out

    def _order(self, cands, hot=None, n=None):
        """LRU: superseded snapshots, then oldest first. Value: lowest value first (ties: older first); with
        reclaim_order "d3": superseded snapshots, then units idle beyond H, then lowest value per byte. `hot` (age
        ladder): units younger than this go last. Duplicates (a run's tail reached from two lists) removed. The first
        `n` (default victim_batch)."""
        ab = self.pc.ablate
        sup = "superseded_first" not in ab
        fv = self._fork_valued
        if self.pc.kind == "lru":
            # superseded window snapshots first, as d3 does for value: they are young, so LRU age alone never reaches
            # them (plain LRU kept ~4 TiB of superseded snapshots and the simulated deployment collapsed)
            key = lambda u: (0 if sup and u.kind == "snap" and u.snap.succ and not fv(u.snap) else 1, u.v)
            if self._hint:
                key = self._hint_key(key)
        elif self.pc.kind == "oracle" and not self._oracle_alive:
            key = lambda u: (u.v, -u.age)
            hot = None
        elif self.pc.reclaim_order == "d3":
            H = self._dead_age() if self.pc.ladder else self.stats.H
            if "dead_after_h" in ab:
                H = float("inf")
            if "value_order" in ab:
                key = lambda u: ((0 if sup and u.kind == "snap" and u.snap.succ and not fv(u.snap) else
                                  1 if u.age > H else 2), -u.age)
            else:
                key = lambda u: ((0 if sup and u.kind == "snap" and u.snap.succ and not fv(u.snap) else
                                  1 if u.age > H else 2), u.v, -u.age)
        elif "value_order" in ab:
            key = lambda u: -u.age
        else:
            key = lambda u: (u.v, -u.age)
        if hot is not None:
            k0 = key
            key = lambda u: (u.age < hot, k0(u))
        if self._oracle_alive:
            # oracle "alive": units no request will use again go first, the rest in the current order
            k1 = key
            key = lambda u: (u.v >= 0, k1(u))
        cands.sort(key=key)
        n = self.pc.victim_batch if n is None else n
        seen, out = set(), []
        for u in cands:
            k = (u.kind, id(u.run) if u.kind != "snap" else id(u.snap))
            if k not in seen:
                seen.add(k)
                out.append(u)
                if len(out) >= n:
                    break
        return out

    @staticmethod
    def _run_may_be_in(run, relevant):
        """Necessary for any unit of run (its tail with the snapshots on it) to hold bytes in `relevant`."""
        for c in run.ext:
            if c.loc in relevant and not c.secondary:
                return True
        for s in run.snaps.values():
            if s.loc in relevant:
                return True
        return False

    @staticmethod
    def _snap_may_be_in(sn, relevant):
        """Necessary for a snapshot's unit (itself, or its run's tail) to hold bytes in `relevant`."""
        return sn.loc in relevant or Directory._run_may_be_in(sn.run, relevant)

    @staticmethod
    def _in(u, relevant):
        if u.kind == "snap":
            return u.snap.loc in relevant
        for c in u.run.ext:
            if c.b > u.a and not c.secondary and c.loc in relevant:
                return True
        return any(s.loc in relevant for s in u.snaps)

    def _global_cands(self, now, relevant=None, keep=None, scan=None, n=None):
        """Drop candidates of the pool (or of the locations in `relevant`), best victim first: the oldest few of each
        list (LRU: `victim_batch`; value: `victim_scan`; `scan`: that many) plus the oldest superseded snapshots
        (young, yet the first to go under LRU and reclaim_order d3; under reclaim_order "value" priced by their learned
        weight). `keep`: only the candidates it accepts (before the best are taken); `n`: how many (`_order`)."""
        K = scan if scan is not None else self.pc.victim_scan if self.pc.kind != "lru" else self.pc.victim_batch
        pr = ps = None
        if relevant is not None:
            pr, ps = self._run_may_be_in, self._snap_may_be_in
        if relevant is not None and len(relevant) <= 2:
            if len(relevant) > 1:
                # equal last uses keep a stable order: the locations by id, each one's runs / snapshots as it lists
                # them (iterating a set of objects would order them by their addresses)
                sts = sorted(relevant, key=lambda x: x.loc.id)
                runs = sorted(dict.fromkeys(r for st in sts for r in st.runs), key=lambda r: r.last_use)
                snaps = sorted((s for st in sts for s in st.snaps), key=lambda s: s.last_use)
            else:
                (st0,) = relevant
                runs, snaps = st0.runs, st0.snaps  # (iterated in place: no copy)
            c = self._run_cands(runs, now, relevant, K, pr)
            c += self._cands(iter(snaps), self._snap_unit, now, relevant, K, ps, CAND_SCAN)
        else:
            c = self._run_cands(self.lru_runs, now, relevant, K, pr)
            c += self._cands(iter(self.lru_snaps), self._snap_unit, now, relevant, K, ps, CAND_SCAN)
            c += self._cands(iter(self.sup_snaps), self._snap_unit, now, relevant, K, ps, CAND_SCAN)
            if relevant is not None and self.pc.evict_global:
                # and the oldest few of each place: a pool scan gives up after the chains it cannot use and finds
                # nothing when the oldest ones are in other places or held (a place's list has a unit demoted into it
                # at its end whatever its age, so the pool's scan stays first)
                for st0 in sorted(relevant, key=lambda x: x.loc.id):
                    c += self._run_cands(st0.runs, now, relevant, K, pr)
                    c += self._cands(iter(st0.snaps), self._snap_unit, now, relevant, K, ps, CAND_SCAN)
        if self._hint:  # (one-request chains are young: no scan of the oldest reaches them)
            c += self._cands(self._hint_singles(now), self._tail_unit, now, relevant, K, pr, CAND_SCAN)
        k = self.pc.victim_scan * 4 if self.pc.kind == "oracle" else self.pc.victim_sample
        if k:
            runs, snaps = self._sample(k)
            c += self._cands(iter(runs), self._tail_unit, now, relevant, len(runs), pr, CAND_SAMPLE)
            c += self._cands(iter(snaps), self._snap_unit, now, relevant, len(snaps), ps, CAND_SAMPLE)
        if keep is not None:
            c = [u for u in c if keep(u)]
        out = self._order(c, n=n)
        if self._mx is not None:
            self._mx.cands(1, c, out)
        return out

    def _run_cands(self, runs, now, relevant, K, pr):
        """Tail candidates of an oldest-first list of runs. With evict_hint the chains it holds back (`_kept`) are
        passed over (up to HELD_PASS of them), and are candidates only when nothing else is."""
        if self._hint:
            c = self._cands(self._not_held(runs, now), self._tail_unit, now, relevant, K, pr, CAND_SCAN)
            if c:
                return c
        return self._cands(iter(runs), self._tail_unit, now, relevant, K, pr, CAND_SCAN)

    def _sample(self, k):
        """A random sample of k of the pool's runs and k snapshots (oracle; PolicyConfig.victim_sample), so that young
        low-value units are candidates too (the scans above look at the oldest ones only)."""
        import random

        o = self._osample
        if o is None:
            o = self._osample = {"n": 0, "rng": random.Random(0), "runs": [], "snaps": []}
        if o["n"] % 64 == 0:
            o["runs"] = list(self.lru_runs)
            o["snaps"] = list(self.lru_snaps)
        o["n"] += 1
        rng = o["rng"]
        runs = [r for r in (rng.sample(o["runs"], min(k, len(o["runs"]))) if o["runs"] else ()) if r in self.lru_runs]
        snaps = [s for s in (rng.sample(o["snaps"], min(k, len(o["snaps"]))) if o["snaps"] else ())
                 if s.run.snaps.get(s.q) is s and not s.secondary]
        return runs, snaps

    def _global_victim(self, now, relevant=None):
        c = self._global_cands(now, relevant)
        return c[0] if c else None

    def _refresh(self, u, now, relevant):
        """Re-derive a queued drop candidate from the present state (None if it is gone or not droppable)."""
        if u.kind == "snap":
            sn = u.snap
            if sn.run.snaps.get(sn.q) is not sn:
                return None
            v = self._snap_unit(sn, now)
        else:
            if u.run not in self.lru_runs:
                return None
            v = self._tail_unit(u.run, now)
        if v is None or (relevant is not None and not self._in(v, relevant)):
            return None
        v.src = u.src
        return v

    def _local_unit(self, run, now, st):
        copies = [c for c in run.ext if c.loc is st and c.main and not c.busy()]
        if not copies:
            return None
        lo = min(c.a for c in copies)
        hi = max(c.b for c in copies)
        n = sum(c.b - c.a for c in copies)
        age = now - run.last_use
        if self.pc.kind == "lru":
            v = run.last_use
        elif self.pc.kind == "oracle":
            v = self._oracle_v(run, lo, hi, lo, st.fa_bytes(hi - lo), now, age)
        else:
            v = self._p(age, run) * self.cfg.cost_ms(lo, hi - lo) / max(st.fa_bytes(hi - lo), 1)
        return Unit("copies", v, age, st.fa_bytes(n), run=run, copies=copies)

    def _leased_cands(self, st, now, keep=None):
        """move_leased: demotion candidates at st made of the main copies there that only readers hold (leased, not
        pinned, not moving), oldest first. `keep`: only the candidates it accepts."""
        def unit(run, t):
            copies = [c for c in run.ext if c.loc is st and c.main and c.leases and not c.pins and not c.moving]
            if not copies:
                return None
            u = Unit("copies", run.last_use, t - run.last_use, st.fa_bytes(sum(c.b - c.a for c in copies)), run=run,
                     copies=copies)
            u.leased = True
            return u

        c = self._cands(iter(st.runs), unit, now, None, self.pc.victim_batch, None, CAND_LOCAL)
        return c if keep is None else [u for u in c if keep(u)]

    def _local_cands(self, st, now, keep=None):
        """Demotion candidates at st (at-rest main copies of runs, snapshots), best victim first. `keep`: only the
        candidates it accepts (before the best are taken)."""
        K = self.pc.victim_scan if self.pc.kind != "lru" else self.pc.victim_batch
        c = self._cands(iter(st.runs), lambda r, t: self._local_unit(r, t, st), now, None, K, None, CAND_LOCAL)
        c += self._cands(iter(st.snaps), lambda s, t: None if s.busy() else
                         Unit("snap", self._snap_value(s, t), t - s.last_use, s.total, snap=s), now, None, K, None,
                         CAND_LOCAL)
        ks = 4 * K if self.pc.kind == "oracle" else self.pc.victim_sample
        if ks and st.loc.kind == GPU and len(st.runs) > K:
            import random  # young units too (a sample)

            rs = random.Random(len(st.runs) * 7919 + int(now)).sample(list(st.runs), min(ks, len(st.runs)))
            c += self._cands(iter(rs), lambda r, t: self._local_unit(r, t, st), now, None, len(rs), None,
                             CAND_LOCAL_SAMPLE)
        if keep is not None:
            c = [u for u in c if keep(u)]
        out = self._order(c, self.pc.hot_window_s if self.pc.ladder and st.loc.kind == GPU else None)
        if self._mx is not None:
            self._mx.cands(0, c, out, st)
        return out

    # ------------------------------------------------------------------ placement
    def _target_list(self, st):
        out = []
        tl = tuple(self.pc.gen_demote_targets if st.loc.role == GEN and self.pc.gen_demote_targets else
                   self.pc.demote_targets.get(st.loc.role, ()))
        if self.pc.ctx_private_host and st.loc.kind == GPU and st.loc.role == CTX and not tl:
            tl = ("host",)
        if self.pc.ctx_pool and CTX not in tl and (st.loc.kind == HOST or (
                st.loc.role == GEN and self.cfg.paths.gen_read_via_nic and not self.pc.ctx_pool_room)):
            # ctx pool: ctx HBM takes at-rest FA from hosts, and from gens only when a gen's HBM is read over its
            # NIC: without that path the move would read the gen over NVLink, which slows its decode. ctx_pool_room:
            # from hosts only (their overflow)
            tl += (CTX,)
        for t in tl:
            if t == "host_same_node":  # (the host locations of its machine: its node's, or Location.machine's)
                if st.loc.machine is None:
                    h = self.host_of.get(st.loc.node)
                    out += [h] if h is not None and h is not st else []
                else:
                    out += [s for s in self.states if s.loc.kind == HOST and s is not st
                            and (s.loc.machine if s.loc.machine is not None else s.loc.node) == st.loc.machine]
            elif t == "host":
                out += [s for s in self.states if s.loc.kind == HOST and s is not st]
            elif t == "host_nogpu":  # (host memory of a node without GPUs: an arena written and read over NICs)
                out += [s for s in self.states if s.loc.kind == HOST and s is not st and s.loc.node not in
                        self.node_role]
            elif t == "host_ctx":  # (host memory of a node whose GPUs are all ctx GPUs, or declared ctx without any)
                out += [s for s in self.states if s.loc.kind == HOST and s is not st
                        and self._gpu_roles.get(s.loc.node, {self.node_role.get(s.loc.node)}) == {CTX}]
            elif t in (CTX, GEN):
                out += [s for s in self.states if s.loc.kind == GPU and s.loc.role == t and s is not st]
        seen, res = set(), []
        for s in out:
            if s not in seen:
                seen.add(s)
                res.append(s)
        if st.loc.sealed:
            # head slices: a sealed location's units go only to a location exclusive to it (its own host domain)
            res = [s for s in res if s.loc.exclusive is st.loc]
        elif any(s.loc.exclusive is not None for s in res):
            res = [s for s in res if s.loc.exclusive is None]  # an exclusive location takes no one else's units
        if st.loc.passive:
            res = [s for s in res if not s.loc.passive]  # (nobody could move the bytes: see Location.passive)
        return res

    def path_cost(self, src, dst):
        """Cost weight per byte of moving from src to dst (LocState or Location): what the bytes cost the busy GPUs
        they cross, not their time (paths.cost)."""
        src = self.ls.get(src, src)
        dst = self.ls.get(dst, dst)
        key = (src, dst)
        c = self._cost_cache.get(key)
        if c is None:
            c = self._cost_cache[key] = cost(self.cfg.paths, self.node_role, src.loc, dst.loc)
        return c

    @staticmethod
    def _room(t, src, nbytes, pools=None, strict=False):
        """Can target t take nbytes of at-rest units from src (by a move or a flip)? `pools` ({pool: bytes},
        ctx_pool_room): check each pool the bytes go to instead of the tightest one. `strict` (strict_room): t's outgoing moves are
        bound to the capacity: its outgoing moves count against the watermark margin but never as capacity before
        they complete."""
        if t.pool_cap and src.loc.role != CTX and t.held_rest() + nbytes > t.pool_cap:
            return False  # (ctx_pool_cap: a ctx GPU's residency cap on units from another tier)
        for f, c, nb in ((*t.pool_free(p), b) for p, b in pools.items() if b) if pools else ((*t.free(), nbytes),):
            if f + t.outgoing - nb < t.low_free(c) or (strict and f - nb < 0):
                return False
            # host -> host: only into a host that stays above its high watermark (and counts no room from its own
            # outgoing moves): two full hosts must not trade units back and forth. Same for a ctx GPU taking units
            # from another tier (ctx pool): it keeps an extra reserve, so host <-> ctx do not trade units either.
            if src.loc.kind == HOST and t.loc.kind == HOST and (f - nb < t.high_free(c) or t.outgoing > 0):
                return False
            if t.accept_reserve and src.loc.role != CTX and (
                    f - nb < t.high_free(c) + t.accept_reserve * c or t.outgoing > 0):
                return False
        return True

    def _targets_for(self, st, u):
        """Demotion targets of unit u at st: an offered unit is moved by st's own process only (to its node's host);
        no other process may read it."""
        if u.kind == "snap" and u.snap.offered:
            return []  # (an offered snapshot is dropped, never moved: its process may let it go, snapoffer.py)
        ts = self._targets[st]
        if u.kind == "copies" and any(c.offered for c in u.copies):
            ts = [t for t in ts if t.loc.kind == HOST and t.loc.node == st.loc.node]
        return ts

    def _unit_pools(self, t, u, src=None):
        """ctx_pool_room: {pool: bytes} unit u would occupy at a ctx GPU t when it comes from a host (``src``); None
        otherwise (one pool there, the switch off, or another source): the tightest pool answers."""
        if not (t.room_by_pool and src is not None and src.loc.kind == HOST) or len(t.cap) < 2:
            return None
        if u.kind == "snap":
            out = collections.Counter()
            for name, b in u.snap.nbytes.items():
                out[t.lc_pool[name]] += b
            return out
        tot = sum(b for _, b in t.fa_pools)
        return {p: u.nbytes * b / tot for p, b in t.fa_pools}

    def _room_need(self, t0, u):
        """Bytes to free at t0 so that unit u fits above its high watermark, and the pool they are needed in: t0's
        tightest pool (the one _room checks)."""
        p0, f0, c0 = t0.tight()
        return u.nbytes + t0.high * c0 - (f0 + t0.outgoing), p0

    def _room_pending(self, st, u):
        """strict_room: some target of u takes it once the moves out of that target complete (room counting its
        outgoing); then st waits for them instead of dropping."""
        return any(self._room(t, st, u.nbytes, self._unit_pools(t, u, st)) for t in self._targets_for(st, u))

    def _choose_target(self, st, nbytes, u):
        best, bk = None, None
        for t in self._targets_for(st, u):
            if not self._room(t, st, nbytes, self._unit_pools(t, u, st), self.pc.strict_room):
                continue
            k = (self.path_cost(st, t), -t.free()[0])
            if bk is None or k < bk:
                best, bk = t, k
        return best

    def _rate(self, src, dst):
        """Bytes/s of a load src -> dst (LocStates); ranks the copies a load may read (nearest copy; paths.rate)."""
        key = (src, dst)
        r = self._rate_cache.get(key)
        if r is None:
            r = self._rate_cache[key] = rate(self.cfg.paths, self.node_role, src.loc, dst.loc)
        return r

    def _end_outgoing(self, src, mv):
        """Move `mv` out of `src` ended (complete or given up): its bytes stop counting as free there, unless they
        already did (stale)."""
        if mv.stale:
            self.counters["move_stale_ended"] += 1
        else:
            src.outgoing = max(0.0, src.outgoing - mv.nbytes)

    def _plan_moves(self, u, st, t, reason):
        if self._mx is not None:
            self._mx.plan_moves(u, st, t, reason)
        moves = []
        if u.kind == "copies":
            for c in u.copies:
                n = c.b - c.a
                nb = st.fa_bytes(n)
                c.moving += 1
                st.outgoing += nb
                t.reserve_fa(n)
                mv = Move(st.loc, t.loc, "fa", nb, reason, run=u.run, a=c.a, b=c.b, id=next(self._ids), t0=self.now)
                self.moves[mv.id] = mv
                self.moves_by_run.setdefault(u.run, []).append(mv)
                moves.append(mv)
        else:
            sn = u.snap
            sn.moving += 1
            st.outgoing += sn.total
            t.add_bytes(sn.nbytes)
            mv = Move(st.loc, t.loc, "snap", sn.total, reason, snap=sn, id=next(self._ids), t0=self.now)
            self.moves[mv.id] = mv
            moves.append(mv)
        self.version += 1
        return moves

    def _make_room(self, st, need, depth=0, pools=None):
        """Free `need` bytes at st: demote its lowest-value at-rest units to the cheapest target with room; if no
        target has room, make room at the cheapest target first (recursively, at most two levels; a host never makes
        room at another host), and if the pool is full, drop
        the lowest-value unit among those that hold bytes where room is needed. Candidates come from one scan
        (a queue), re-validated when taken; a queue is rescanned only when it runs dry. `pools`: the pools of st the
        room is needed in (None: all of them). A unit counts by the bytes it frees there, and one that frees none
        there is not taken: an FA claim on a GPU whose FA and window pages are separate pools is not met by demoting
        snapshots, nor a full window pool by demoting FA. (Watermarks per pool, a window pool making room by its
        snapshots on its own, were tried in simulation and rejected.)"""
        if self.pc.ctx_resident and st.loc.kind == GPU and st.loc.role == CTX:
            return []  # (what rests on a ctx GPU is a resident session's: its service lets it go, by name)
        now = self.now
        out = []
        freed = 0.0
        relevant = None
        lq, gq = [], []
        guard = 0
        pools = set(st.cap) if pools is None else pools
        fa_bpb = sum(b for p, b in st.fa_pools if p in pools)

        def pb(x):
            return self._pool_bytes(x, st, pools)

        def frees(x):
            return pb(x) > 0

        keep = frees if pools != set(st.cap) else None  # (one pool, or all of them: every unit here frees some)
        if self._mx is not None:
            self._mx.make_room(st, need)
        while freed < need and guard < self.pc.max_moves_per_call:
            guard += 1
            u = None
            while lq and u is None:
                x = lq.pop(0)
                u = x if self._valid(x, st) else None
            if u is None:
                lq = self._local_cands(st, now, keep)
                u = lq.pop(0) if lq else None
            if u is None and self.pc.move_leased and st.loc.role == GEN:
                lq = self._leased_cands(st, now, keep)  # (nothing at rest: what queued plans are still to read)
                u = lq.pop(0) if lq else None
            if u is None:
                # nothing to move: only drops of units with bytes here can help
                gc = self._global_cands(now, {st}, keep)
                g = gc[0] if gc else None
                if g is None:
                    break
                freed += pb(g)
                out += self._drop_unit(g, "capacity")
                continue
            if self.pc.copies and u.kind == "copies" and (u.run.secondary_at or self.pc.flip_leased):
                n = self._flip(u.run, st, out)
                if n:  # the main copy went onto secondary copies at targets with room, no bytes moved
                    freed += n * fa_bpb
                    continue
            t = self._choose_target(st, u.nbytes, u)
            if t is None and self._flip_to.get(st) and u.kind == "copies" and u.run.secondary_at:
                n = self._flip(u.run, st, out, fallback=True)
                if n:  # no demotion target has room: the main copy goes onto a flip-only target's secondary copy
                    freed += n * fa_bpb
                    continue
            ts = self._targets_for(st, u)
            if t is None and depth < 2 and ts and st.loc.kind != HOST and not self.pc.evict_global:
                # (a host without a host target with room drops: making room at another host from here would move
                # that host's units on, possibly back to this one; evict_global: the drops below, among all of them)
                t0 = min(ts, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
                g = self._cheaper_here(st, t0, now, keep, u.nbytes) if self.pc.ctx_hold else None
                if g is not None:
                    # (ctx_hold) making room at t0 for u drops what t0 values least; one here is worth less: it goes
                    # instead, with no copy (a full target takes a unit only by losing another)
                    self.counters["drop_here_by_value"] += 1
                    lq.insert(0, u)
                    freed += pb(g)
                    out += self._drop_unit(g, "capacity")
                    continue
                n0, p0 = self._room_need(t0, u)
                out += self._make_room(t0, n0, depth + 1, {p0})
                if not self._valid(u, st):
                    continue  # the recursion dropped or moved it
                t = self._choose_target(st, u.nbytes, u)
            if t is None and self.pc.strict_room and self._room_pending(st, u):
                # the target frees its bytes when its moves out complete: wait for them (no drop now)
                self.counters["room_pending"] += 1
                st.deferred = need - freed
                return out
            if relevant is None:
                relevant = self._relevant(st)
            if t is None:
                g = self._pop_global(gq, now, relevant)
                if g is None:
                    gq = self._global_cands(now, relevant)
                    g = self._pop_global(gq, now, relevant)
                if g is None:
                    break
                lq.insert(0, u)  # try u again once there may be room
                freed += pb(g)
                out += self._drop_unit(g, "capacity")
                continue
            freed += pb(u)
            out += self._plan_moves(u, st, t, "demote")
        st.deferred = 0.0
        return out

    def _cheaper_here(self, st, t0, now, keep, nbytes):
        """The unit held at st alone (that `keep` accepts) to drop instead of making room for `nbytes` at full target
        t0: st's first such drop candidate when it comes before the candidate t0 would have to reach to free that much
        (the same drop order every drop follows), else None (also when t0 has nothing to drop)."""
        pools = set(st.cap)

        def whole(x):  # (a unit with bytes elsewhere too would cost them as well: only one held here entirely)
            return (keep is None or keep(x)) and self._pool_bytes(x, st, pools) >= x.nbytes

        here = self._global_cands(now, {st}, whole)
        if not here:
            return None
        losses = self._losses(t0, now, nbytes)
        return here[0] if losses[0] and self._worth_less(here[0], nbytes, losses) else None

    def _losses(self, t, now, need):
        """t's drop candidates in drop order and the bytes at t freed up to each (cumulative): what making room for
        `need` bytes at t loses. The scan of t's lists widens (twice the candidates per list each time) until its
        candidates reach `need` -- a target's first ones may be many small superseded snapshots -- or the lists end,
        or it would examine more than LOSS_SCAN of them: then the list stops short of `need`."""
        pools = set(t.cap)
        k = self.pc.victim_scan
        while True:
            cands = self._global_cands(now, {t}, scan=k, n=LOSS_SCAN)
            cum, n = [], 0.0
            for x in cands:
                n += self._pool_bytes(x, t, pools)
                cum.append(n)
            if n >= need or k >= max(len(t.runs), len(t.snaps)) or 4 * k > LOSS_SCAN:
                return cands, cum
            k *= 2

    def _worth_less(self, u, nbytes, losses):
        """Unit u comes before the candidate a target reaches to free `nbytes` (its last listed one when the list
        does not reach that far): dropping u loses less than making room for it there."""
        cands, cum = losses
        x = cands[min(bisect.bisect_left(cum, nbytes), len(cands) - 1)]
        if u.kind != "snap" and x.kind != "snap" and u.run is x.run:
            return True  # (the same tail: what the target would lose anyway)
        return self._order([u, x])[0] is u

    @staticmethod
    def _pool_bytes(u, st, pools):
        """Bytes unit u frees at st in `pools`: its main copies there, its snapshots there."""
        if u.kind == "snap":
            sn = u.snap
            return sum(n for name, n in sn.nbytes.items() if st.lc_pool[name] in pools) if sn.loc is st else 0.0
        b = 0.0
        bpb = sum(x for p, x in st.fa_pools if p in pools)
        if bpb:
            if u.kind == "copies":
                b = sum(c.b - c.a for c in u.copies) * bpb
            else:
                for c in u.run.ext:
                    if c.loc is st and c.main and not c.secondary and c.b > u.a:
                        b += (c.b - max(c.a, u.a)) * bpb
        for sn in u.snaps:
            if sn.loc is st:
                b += sum(n for name, n in sn.nbytes.items() if st.lc_pool[name] in pools)
        return b

    def _pop_global(self, gq, now, relevant):
        while gq:
            g = self._refresh(gq.pop(0), now, relevant)
            if g is not None:
                return g
        return None

    @staticmethod
    def _valid(u, st):
        if u.kind == "snap":
            sn = u.snap
            return sn.run.snaps.get(sn.q) is sn and sn.loc is st and not sn.busy()
        ext = u.run.ext
        if u.leased:
            return all(c in ext and c.main and c.loc is st and not c.pins and not c.moving for c in u.copies)
        return all(c in ext and c.main and c.loc is st and not c.busy() for c in u.copies)

    def _relevant(self, st):
        rel, frontier = {st}, [st]
        for _ in range(3):
            nxt = []
            for s in frontier:
                for t in self._targets[s]:
                    if t not in rel:
                        rel.add(t)
                        nxt.append(t)
            frontier = nxt
        return rel

    def _spill(self, r0, m, st):
        """Decode ended on a gen: move the request's at-rest FA main copies there to the cheapest target (own host
        by default config)."""
        out = []
        for r, lo, hi in self._path(r0, m):
            if self.pc.copies and (r.secondary_at or self.pc.flip_leased):
                self._flip(r, st, out, lo, hi)  # old blocks whose secondary copy survives elsewhere are not spilled
            copies = [c for c in r.ext if c.loc is st and c.main and not c.busy() and c.a < hi and c.b > lo]
            if not copies:
                continue
            n = sum(c.b - c.a for c in copies)
            u = Unit("copies", 0.0, 0.0, st.fa_bytes(n), run=r, copies=copies)
            t = self._choose_target(st, u.nbytes, u)
            ts = self._targets_for(st, u)
            if t is None and ts and self.pc.evict_global:
                t = self._room_by_drops(u, st, ts, out)
                if not self._valid(u, st):
                    continue
            elif t is None and ts:
                t0 = min(ts, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
                need, p0 = self._room_need(t0, u)
                out += self._make_room(t0, need, 1, {p0})
                if not self._valid(u, st):
                    continue
                t = self._choose_target(st, u.nbytes, u)
            if t is None:
                if self.pc.strict_room and self._room_pending(st, u):
                    self.counters["spill_pending"] += 1  # (decode end: the copies stay; the watermark retries)
                    continue
                self.counters["spill_no_room"] += 1
                continue
            out += self._plan_moves(u, st, t, "spill")
        return out

    def _room_by_drops(self, u, st, ts, out):
        """evict_global: drop the least valuable units among the targets `ts` of st (one scan serves several victims,
        as in _make_room) until one of them takes unit u, or u is gone. Returns that target, or None."""
        rel, n, gq, t = set(ts), 0, [], None
        while t is None and n < self.pc.max_moves_per_call:
            g = self._pop_global(gq, self.now, rel)
            if g is None:
                gq = self._global_cands(self.now, rel)
                g = self._pop_global(gq, self.now, rel)
            if g is None:
                break
            n += 1
            out += self._drop_unit(g, "capacity")
            if not self._valid(u, st):
                break
            t = self._choose_target(st, u.nbytes, u)
        return t

    def _flip(self, run, st, drops, lo=0, hi=None, fallback=False):
        """Demotion without bytes (secondary copies): where a target of st (cheapest first) holds a secondary copy of
        blocks that are at-rest main copies at st and has room for them, that secondary copy becomes the main copy (st
        keeps a secondary copy). ``fallback``: the flip-only targets (flip_targets) instead, for when no demotion
        target of st has room: a main copy goes there only when the bytes have no cheaper place to go (it is read
        from there later). Without ``fallback``: with flip_anywhere also any other host that holds such a copy (no
        bytes move, so who may write where does not matter), and with flip_leased also a host's copy that readers
        lease (counted as used there already: it needs no room). Returns blocks flipped."""
        if hi is None:
            hi = run.end
        done = 0
        lsd = self.pc.flip_leased and not fallback
        ts = self._flip_to.get(st, []) if fallback else self._targets[st]
        if not fallback and self.pc.flip_anywhere and not st.loc.sealed:
            ts = list(ts)
            for x in run.ext:
                t = x.loc
                if (x.secondary or lsd and x.leases and not x.main) and t.loc.kind == HOST and t is not st and \
                        t.loc.exclusive is None and t not in ts:
                    ts.append(t)
        for t in ts:
            if not run.secondary_at.get(t) and not lsd:
                continue
            sp = [(x.a, x.b, x.secondary) for x in run.ext if x.loc is t and (
                x.secondary or lsd and x.leases and not x.main and t.loc.kind == HOST)]
            hm = [(c.a, c.b) for c in run.ext if c.loc is st and c.main and not c.busy()]
            for xa, xb, sec in sp:
                for ca, cb in hm:
                    a, b = max(xa, ca, lo), min(xb, cb, hi)
                    if a >= b:
                        continue
                    nb = t.fa_bytes(b - a)
                    if sec and not self._room(t, st, nb, None, self.pc.strict_room):
                        continue
                    self._set_main(run, a, b, t, 0, drops, "flip")
                    done += b - a
                    self.counters["flip_bytes"] += nb
        if done:
            self._merge(run)
        return done
