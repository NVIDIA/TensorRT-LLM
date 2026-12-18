# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copies whose life the engine decides: blocks an engine holds, lets go of or evicts on its own (``note_copy``,
``release_copy``, ``notify_evicted``), and a lost main copy handed to a copy that survives
(PolicyConfig.lost_main_handover)."""
from __future__ import annotations

from .config import CTX, GPU, HOST


class EngineCopies:
    """A mixin of ``Directory``. An engine that frees or keeps pages by itself (its own cache, its own tiers) tells
    the directory: what it holds too becomes a secondary copy at its location (free space for the accounting,
    readable, dropped first), and what it dropped goes as a lost part of its location (``drop_location``), after its
    main copies passed to secondary copies elsewhere."""

    def note_copy(self, keys, location, now=None):
        """The engine at `location` holds these blocks too, outside the directory's orders: where `location` has no
        copy of a block yet it gets a secondary copy (an idle non-main copy there becomes one); keys the directory
        does not know are skipped. Secondary copies exist only with `copies` at a location `copies_at` allows:
        elsewhere nothing is recorded (counter note_copy_refused). Returns the orders (secondary copies reclaimed
        where the location is over its capacity)."""
        self.calls["note_copy"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        if not self._may_note(st):
            self.counters["note_copy_refused"] += 1
            return []
        for r, spans in self._run_spans(keys).items():
            for lo, hi in spans:
                have = sum(min(c.b, hi) - max(c.a, lo) for c in r.ext if c.loc is st and c.a < hi and c.b > lo)
                self.counters["note_copy_bytes"] += st.fa_bytes(hi - lo - have)
                self._ensure_copy(r, lo, hi, st, main=False, pin=0)
                for c in [c for c in r.ext if c.loc is st and lo <= c.a and c.b <= hi and not c.main
                          and not c.secondary and not c.busy()]:
                    self._secondary_on(r, c)
            self._merge(r)
        self.version += 1
        return self._settle([])

    def release_copy(self, keys, location, now=None):
        """The engine at `location` lets go of blocks it held on its own (what `note_copy` recorded): its secondary
        copies of them there go, and nothing else changes. A main copy, a request's working copy or a reader's lease
        at `location` stays: a release names the engine's hold on the pages, not the pages, which a request there may
        still hold. Keys the directory does not know are skipped. Returns the drops (reason "released"). O(the runs of
        the keys): unlike `notify_evicted` (the pages are gone), no request, lease or move is looked at."""
        self.calls["release_copy"] += 1
        if now is not None:
            self.now = now
        st, out = self.ls[location], []
        for r, spans in self._run_spans(keys).items():
            for lo, hi in spans:
                if not any(c.loc is st and c.secondary and c.a < hi and c.b > lo for c in r.ext):
                    continue
                self._split(r, lo)
                self._split(r, hi)
                for c in [c for c in r.ext if c.loc is st and c.secondary and lo <= c.a and c.b <= hi]:
                    self._remove_copy(r, c, out, "released")
            self._merge(r)
        self.version += 1
        return self._settle(out)

    def _may_note(self, st):
        """Whether `note_copy` may record secondary copies at st."""
        return self._private(st) or (self.pc.copies and (HOST if st.loc.kind == HOST else st.loc.role) in
                                     self.pc.copies_at)

    def _private(self, st):
        """ctx_private_copies: st is a ctx GPU, whose secondary copies are private to its engine."""
        return self.pc.ctx_private_copies and st.loc.kind == GPU and st.loc.role == CTX

    def notify_evicted(self, location, keys, now=None):
        """The engine at `location` dropped these blocks on its own (keys the directory does not know are skipped). A
        main copy there passes to a secondary copy of the same blocks elsewhere (on a host or a gen GPU); a chain
        whose main copy of a block has none is cut before that block. The rest is `drop_location`'s for a lost part
        of the location: holders' pins and leases on what goes, moves that read it, the branches after a cut.
        Returns the orders (drops elsewhere; those at `location` name what its engine dropped already)."""
        self.calls["notify_evicted"] += 1
        spans = self._run_spans(keys)
        if not spans:
            return []
        st = self.ls[location]
        owner = {id(c): r for r in spans for c in r.ext if c.loc is st}

        def lost(c):  # (asked for the copies as they are before any of them changes)
            r = owner.get(id(c))
            if r is None:
                return False
            m = [any(lo <= x < hi for lo, hi in spans[r]) for x in range(c.a, c.b)]
            return True if all(m) else m if any(m) else False

        orders, _, _ = self.drop_location(location, lost, now, runs=list(spans), reason="evicted",
                                          hand_over="secondary")
        return orders

    def _hand_over_lost(self, st, mains, out, reason, secondary_only=False):
        """The main copies lost at st (`mains`: {run: [(a, b)]}, as drop_location found them) pass to copies of their
        blocks that survive: readable, on a host or a gen GPU, not at a lost location, not offered; one at rest first,
        then a request's working copy (`secondary_only`: a secondary copy). Returns the cut that is left: {run: the
        first chain position whose lost main copy found no such copy}."""
        left = {}
        for r, here in mains.items():
            while here:
                x, y = here.pop()
                o = min((o for o in r.ext if not o.main and o.a < y and o.b > x and o.loc is not st and not o.offered
                         and (o.secondary or not secondary_only) and not o.loc.lost and o.loc.loc.readable
                         and o.loc.loc.role != CTX), key=lambda o: (o.pins > 0, o.a, o.loc.loc.id), default=None)
                if o is None:
                    left[r] = min(left.get(r, x), x)
                    continue
                u, v = max(o.a, x), min(o.b, y)
                self._set_main(r, u, v, o.loc, 0, out, reason)
                self.counters["lost_main_handed_over_bytes"] += o.loc.fa_bytes(v - u)
                here += [(x, u)] * (x < u) + [(v, y)] * (v < y)
        return left

    # ------------------------------------------------------------------ resident sessions (ctx_resident)
    def promote_copy(self, keys, location, now=None):
        """ctx_resident: where ctx GPU `location` holds a private copy of these blocks and their main copy is at rest
        on a host, the ctx's copy becomes the main one; the host's goes the way of any copy nothing holds (dropped,
        or a secondary copy). Returns (blocks promoted, the orders); (0, []) without ctx_resident or off a ctx GPU."""
        self.calls["promote_copy"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        if not (self.pc.ctx_resident and self._private(st)):
            self.counters["promote_copy_refused"] += 1
            return 0, []
        n, drops = 0, []
        for r, spans in self._run_spans(keys).items():
            todo = []
            for lo, hi in spans:
                for c in r.ext:
                    if c.loc is st and c.secondary and c.a < hi and c.b > lo:
                        a, b = max(c.a, lo), min(c.b, hi)
                        todo += [(max(a, m.a), min(b, m.b)) for m in r.ext if m.main and m.loc.loc.kind == HOST
                                 and not m.busy() and m.a < b and m.b > a]
            for a, b in todo:
                self._set_main(r, a, b, st, 0, drops, "resident")
                n += b - a
            self._merge(r)
        self.version += 1
        return n, self._settle(drops)

    def main_at(self, keys, location):
        """The blocks of `keys` whose main copy is at `location`."""
        st, n = self.ls[location], 0
        for r, spans in self._run_spans(keys).items():
            for lo, hi in spans:
                n += sum(min(c.b, hi) - max(c.a, lo) for c in r.ext if c.main and c.loc is st and c.a < hi and c.b > lo)
        return n

    def main_prefix(self, keys, location):
        """The leading blocks of the chain `keys` whose main copy is at `location`."""
        st, segs = self.ls[location], []
        for r, spans in self._run_spans(keys).items():
            for lo, hi in spans:
                segs += [(max(c.a, lo), min(c.b, hi)) for c in r.ext
                         if c.main and c.loc is st and c.a < hi and c.b > lo]
        n = 0
        for a, b in sorted(segs):
            if a > n:
                break
            n = max(n, b)
        return n

    @staticmethod
    def _minus(a, b, holes):
        """[a, b) without the spans in `holes`: [(x, y)]."""
        out = []
        for x, y in sorted(holes):
            if y <= a or x >= b:
                continue
            if x > a:
                out.append((a, x))
            a = max(a, y)
        if a < b:
            out.append((a, b))
        return out

    def _run_spans(self, keys):
        """{run: [(lo, hi)]}: the chain-position spans of the keys the directory knows (a chain's consecutive keys
        share a run)."""
        n = len(keys)
        r = self.index.get(keys[0]) if n else None
        if r is not None:
            q = r.pos0 + r.keys.index(keys[0]) if r.keys[-1] != keys[0] else r.end - 1
            if r.keys[q - r.pos0:q - r.pos0 + n] == list(keys):  # (one run holds them all: one comparison)
                return {r: [(q, q + n)]}
        out, r, q = {}, None, -2
        for k in keys:
            if r is not None and q + 1 < r.end and r.keys[q + 1 - r.pos0] == k:
                q += 1
            else:
                r = self.index.get(k)
                if r is None:
                    continue
                q = r.pos0 + r.keys.index(k)
            out.setdefault(r, []).append(q)
        return {r: self._spans(sorted(set(p))) for r, p in out.items()}

    @staticmethod
    def _spans(pos):
        """Sorted positions as [(lo, hi)] runs of consecutive ones."""
        out, lo = [], pos[0]
        for x, y in zip(pos, pos[1:] + [None]):
            if y != x + 1:
                out.append((lo, x + 1))
                lo = y
        return out
