# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The directory's introspection: what it holds per location, and every invariant it keeps (``check``)."""
from __future__ import annotations

import collections

from .config import CTX, GEN, GPU


class Introspection:
    """Read-only views of a ``Directory``'s state and the check of its invariants (a mixin of ``Directory``)."""

    def unique_bytes(self):
        """Per location: (FA bytes of main copies, snapshot bytes)."""
        return {st.loc: (st.main_bytes, st.snap_bytes) for st in self.states}

    def pool_report(self):
        """What the pool holds that it cannot drop now, and what it holds twice (read-only; O(runs + requests): a
        report asked for, never one every stats call makes). "pinned": per location name, the FA bytes that cannot
        be dropped now (a request pins or a reader leases them, a move reads them, or a branch hangs below them).
        "dup": the bytes of blocks a request holds a working copy of while their main copy is elsewhere, keyed
        "<where the request is>_<where the main copy is>": "running_host" (a request on a gen, its prefix's main copy
        on a host: the same bytes twice), "queued_host" / "queued_gpu" (a request on a ctx and the prefix its plan
        reads)."""
        pinned = collections.Counter()
        for run in self.lru_runs:
            cut = run.pos0
            for ch in run.children:
                if ch.pos0 > cut:
                    cut = ch.pos0
            for c in run.ext:
                if c.b > cut and c.busy():
                    cut = c.b
            for c in run.ext:
                if not c.secondary and c.a < cut:
                    pinned[c.loc.loc.name] += c.loc.fa_bytes(min(c.b, cut) - c.a)
        dup = collections.Counter()
        for rq in self.reqs.values():
            where = "running" if rq.loc.loc.role == GEN else "queued"
            for r, a, b, st in rq.pins:
                for c in r.ext:
                    if c.main and c.loc is not st and c.a < b and c.b > a:
                        dup[f"{where}_{c.loc.loc.kind}"] += c.loc.fa_bytes(min(c.b, b) - max(c.a, a))
        return {"pinned": dict(pinned), "dup": dict(dup)}

    def _check_layout(self):
        """The layout rules (tests/core/test_layout_invariants.py): a sealed location's units leave
        only for the location exclusive to it, an exclusive location takes only its owner's units, nothing moves
        between two passive hosts, nobody reads an unreadable location, and no main copy rests on one (a main copy
        pinned by a request, or the source of a move out, is not at rest; one whose spill failed or found no room
        waits for the next tick, which spills it again or drops it: _respill_unreadable)."""
        for st, ts in self._targets.items():
            for t in ts:
                assert not st.loc.sealed or t.loc.exclusive is st.loc, (
                    "a sealed location's target is not exclusive to it", st.loc, t.loc)
                assert t.loc.exclusive is None or t.loc.exclusive is st.loc, (
                    "another location's exclusive location as a target", st.loc, t.loc)
                assert not (st.loc.passive and t.loc.passive), ("a target between two passive hosts", st.loc, t.loc)
        for mv in self.moves.values():
            assert not mv.src.sealed or mv.dst.exclusive is mv.src, (
                "a sealed location's unit moves out of its domain", mv.src, mv.dst)
            assert mv.dst.exclusive is None or mv.dst.exclusive is mv.src, (
                "a move into another location's exclusive location", mv.src, mv.dst)
            assert not (mv.src.passive and mv.dst.passive), ("a move between two passive hosts", mv.src, mv.dst)
        for lease in self.leases.values():
            for r, a, b, st in lease.ranges:
                assert st.loc.readable, ("a read of an unreadable location", st.loc, r, a, b)
            if lease.snap is not None:
                assert lease.snap.loc.loc.readable, ("a read of an unreadable location", lease.snap.loc.loc)
        for r in self.lru_runs:
            for c in r.ext:
                assert not c.main or c.loc.loc.readable or c.pins or c.moving or (r, c.loc) in self._respill, (
                    "a main copy at rest where nobody can read it", c.loc.loc, r, c)

    def check(self):
        """Verify every structural and accounting invariant; raises AssertionError. O(everything): tests only."""
        self._check_layout()
        self._check_grants()  # (prefix streaming: the grants, their staging moves and the staged copies)
        exp_used = {st: collections.Counter() for st in self.states}
        exp_secondary = {st: collections.Counter() for st in self.states}
        runs = list(self.lru_runs)
        assert len(set(runs)) == len(runs)
        nkeys = 0
        for r in runs:
            assert r.keys, r
            nkeys += len(r.keys)
            for i, k in enumerate(r.keys):
                assert self.index.get(k) is r, (r, i)
            if r.parent is not None:
                assert r in r.parent.children
                assert r.parent.pos0 < r.pos0 <= r.parent.end, (r, r.parent)
                assert r.parent in self.lru_runs
            else:
                assert r.pos0 == 0, r
            for ch in r.children:
                assert ch.parent is r
            mains = sorted((c for c in r.ext if c.main), key=lambda c: c.a)
            x = r.pos0
            for c in mains:
                assert c.a == x, (r, mains)
                x = c.b
            assert x == r.end, (r, mains)
            per_loc = collections.defaultdict(list)
            secondary_at = collections.Counter()
            for c in r.ext:
                assert r.pos0 <= c.a < c.b <= r.end, (r, c)
                assert c.pins >= 0 and c.leases >= 0 and c.moving >= 0, c
                assert c.main or c.busy() or c.secondary, ("idle non-main copy", r, c)
                assert not c.secondary or ((self.pc.copies or self._private(c.loc)) and not c.main and not c.busy()), (
                    "secondary state", r, c)
                if c.offered:  # (its process may drop it any moment; a read waits until it is secured)
                    assert c.loc.loc.kind == GPU and (c.loc.loc.role == GEN or (
                        c.loc.loc.role == CTX and self.pc.ctx_pool)), ("offered off a gen / ctx-pool GPU", r, c)
                    assert not c.pins and (c.main or c.secondary), ("offered copy in use", r, c)
                    assert c.secondary or r in c.loc.offer_runs, ("offered main not listed", r, c)
                assert c.slots is None or len(c.slots) == c.b - c.a, ("slot count", r, c, len(c.slots))
                per_loc[c.loc].append(c)
                if c.secondary:
                    exp_secondary[c.loc]["fa"] += c.b - c.a
                    secondary_at[c.loc] += c.b - c.a
                else:
                    exp_used[c.loc]["fa"] += c.b - c.a
            assert dict(secondary_at) == r.secondary_at, (r, dict(secondary_at), r.secondary_at)
            for st in r.secondary_at:
                assert r in st.secondary_runs, (r, st.loc)
            for st, cs in per_loc.items():
                cs.sort(key=lambda c: c.a)
                for c1, c2 in zip(cs, cs[1:]):
                    assert c1.b <= c2.a, ("two copies at one location", r, c1, c2)
            locs = collections.Counter()
            for c in mains:
                locs[c.loc] += c.b - c.a
            assert dict(locs) == r.locs, (r, dict(locs), r.locs)
            for st in r.locs:
                assert r in st.runs
            assert sorted(r.snaps) == r.snap_q
            nsp = 0
            for q, sn in r.snaps.items():
                assert sn.run is r and sn.q == q and r.pos0 < q <= r.end
                assert sn.rb >= 0
                if sn.secondary:
                    nsp += 1
                    assert sn not in self.lru_snaps and sn in sn.loc.secondary_snaps and sn not in sn.loc.snaps
                    assert sn.pred is None and not sn.succ and not sn.busy(), sn
                    for lc, nb in sn.nbytes.items():
                        exp_secondary[sn.loc][sn.loc.lc_pool[lc]] += nb
                    continue
                assert sn in self.lru_snaps and sn in sn.loc.snaps
                assert not (sn.offered and sn.moving), ("an offered snapshot is never moved", sn)
                for t in sn.succ:
                    assert t.pred is sn and not t.secondary
                if sn.pred is not None:
                    assert sn in sn.pred.succ and not sn.pred.secondary
            assert nsp == r.n_secondary_snaps, (r, nsp, r.n_secondary_snaps)
        assert nkeys == len(self.index), (nkeys, len(self.index))
        for st in self.states:
            for r in st.runs:
                assert st in r.locs
            for r in st.secondary_runs:
                assert r.secondary_at.get(st), ("stale secondary copy run", st.loc, r)
            for sn in st.secondary_snaps:
                assert sn.secondary and sn.loc is st and sn.run.snaps.get(sn.q) is sn
        nsnap = sum(len(r.snaps) - r.n_secondary_snaps for r in runs)
        assert nsnap == self.n_snap == len(self.lru_snaps)
        assert self.n_sup == sum(1 for s in self.lru_snaps if s.succ and not self._fork_valued(s))
        assert all(s.succ and not self._fork_valued(s) for s in self.sup_snaps)
        assert all(r.single and r.keys for r in self.single_runs)
        for sn in self.lru_snaps:
            for lc, nb in sn.nbytes.items():
                exp_used[sn.loc][sn.loc.lc_pool[lc]] += nb
        for rq in self.reqs.values():
            for st, nb in rq.snap_res:
                for lc, n in nb.items():
                    exp_used[st][st.lc_pool[lc]] += n
        # pins / leases / moving: on every block, the count equals the number of holders whose range covers it
        pin_ranges = [x for rq in self.reqs.values() for x in rq.pins]
        lease_ranges = [x for l in self.leases.values() for x in l.ranges]
        move_ranges = [(mv.run, mv.a, mv.b, self.ls[mv.src]) for mv in self.moves.values() if mv.kind == "fa"]
        for field, ranges in (("pins", pin_ranges), ("leases", lease_ranges), ("moving", move_ranges)):
            for r in runs:
                for c in r.ext:
                    # count holders covering each block of c; must be uniform and equal to the field
                    pts = sorted({c.a, c.b} | {x for rr, a, b, st in ranges if rr is r and st is c.loc
                                               for x in (a, b) if c.a < x < c.b})
                    for x0, x1 in zip(pts, pts[1:]):
                        k = sum(1 for rr, a, b, st in ranges if rr is r and st is c.loc and a <= x0 and b >= x1)
                        assert k == getattr(c, field), (field, r, c, k)
        for sn in self.lru_snaps:
            assert sn.leases == sum(1 for l in self.leases.values() if l.snap is sn), sn
            assert sn.moving == sum(1 for mv in self.moves.values() if mv.snap is sn), sn
        reserved = collections.Counter()  # (uncounted locations: FA blocks of moves on their way there)
        for mv in self.moves.values():
            dst = self.ls[mv.dst]
            if mv.kind == "fa" and dst.working is not None:
                reserved[dst] += mv.b - mv.a
            elif mv.kind == "fa":
                exp_used[dst]["fa"] += mv.b - mv.a
            else:
                for lc, n in mv.snap.nbytes.items():
                    exp_used[dst][dst.lc_pool[lc]] += n
        for st in self.states:
            if st.working is not None:  # (Location.uncounted: its FA copies are kept apart from used)
                w = st.fa_bytes(exp_used[st].pop("fa", 0))
                assert abs(st.working - w) < 1e-3 * max(1, w) + 1, (st.loc, st.working, w)
                exp_used[st]["fa"] = reserved[st] + st.landed
            want = collections.Counter()
            for p, bpb in st.fa_pools:
                want[p] += exp_used[st]["fa"] * bpb
            for k, v in exp_used[st].items():
                if k != "fa":
                    want[k] += v
            for p in st.cap:
                assert abs(st.used[p] - want[p]) < 1e-3 * max(1, want[p]) + 1, (st.loc, p, st.used[p], want[p])
            # planned_apart: planned is the part of used the requests' unreported landings hold
            wpl = collections.Counter()
            for rq in self.reqs.values():
                if rq.planned and rq.loc is st:
                    wpl.update(rq.planned)
            for p in st.cap:
                assert abs(st.planned[p] - wpl[p]) < 1e-3 * max(1, wpl[p]) + 1, (st.loc, p, st.planned[p], wpl[p])
                assert st.planned[p] <= st.used[p] + 1e-3 * max(1, st.used[p]) + 1, (st.loc, p, st.planned[p])
            wsp = collections.Counter()
            for p, bpb in st.fa_pools:
                wsp[p] += exp_secondary[st]["fa"] * bpb
            for k, v in exp_secondary[st].items():
                if k != "fa":
                    wsp[k] += v
            for p in st.cap:
                assert abs(st.secondary[p] - wsp[p]) < 1e-3 * max(1, wsp[p]) + 1, (st.loc, p, st.secondary[p], wsp[p])
            # secondary copies only ever occupy free space (checked after every public call has settled); a ctx's
            # private copies are what its engine reports, counted in its report already
            if not self._grew and (st.secondary_runs or st.secondary_snaps) and not self._private(st):
                assert st.over() <= 1e-3 * st.total_cap() + 1, ("secondary copies beyond capacity", st.loc, st.over())
            hb = sum(st.fa_bytes(c.b - c.a) for r in runs for c in r.ext if c.main and c.loc is st)
            assert abs(st.main_bytes - hb) < 1 + 1e-9 * hb, (st.loc, st.main_bytes, hb)
            pb = sum(st.fa_bytes(c.b - c.a) for r in runs for c in r.ext if c.main and c.pins and c.loc is st)
            assert abs(st.pinned_main - pb) < 1 + 1e-9 * pb, (st.loc, st.pinned_main, pb)
        return True
