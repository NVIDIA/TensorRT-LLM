# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private context exports and bounded retries. Only idle time and in-flight exports consume a source's age;
requests and readers pause it. At the retry limit, an unreadable prefix and its descendants are discarded only
when every source is quiet.
"""
from dataclasses import dataclass

from .config import CTX, GPU


@dataclass
class PendingSpill:
    run: object
    source: object
    snapshot: object = None
    attempts: int = 0
    age: float = 0.0
    checked: float = 0.0
    charging: bool = False
    reported: bool = False
    busy_reported: bool = False
    pending_reported: bool = False


class ContextSpill:
    """Host-at-rest context exports; nothing is allocated or changed while the policy switches are off."""

    def _ctx_pending(self, run, source, snapshot=None):
        item = PendingSpill(run, source, snapshot, checked=self.now)
        if not self.pc.ctx_spill_retry:
            return item
        return self._ctx_spills.setdefault((run, source, snapshot), item)

    def _ctx_sources(self, item):
        run, st, sn = item.run, item.source, item.snapshot
        if st.lost or run not in self.lru_runs:
            return []
        if sn is not None:
            return [sn] if run.snaps.get(sn.q) is sn and sn.loc is st and not sn.secondary else []
        return [c for c in run.ext if c.loc is st and c.main]

    def _ctx_clock(self, item):
        if item.charging:
            item.age += self.now - item.checked
        item.checked = self.now
        sources = self._ctx_sources(item)
        readers = (any(c.leases for c in sources) if item.snapshot is not None else
                   any(c.pins or c.leases for c in sources))
        item.charging = bool(item.attempts and sources and (any(c.moving for c in sources) or not readers))

    def _ctx_touch(self, run, source, snapshot=None):
        item = (self._ctx_spills or {}).get((run, source, snapshot))
        if item is not None:
            self._ctx_clock(item)

    def _ctx_reason(self, item):
        age = item.age + (self.now - item.checked if item.charging else 0.0)
        if item.attempts and age >= self.pc.ctx_spill_max_age_s:
            return "age"
        if item.attempts >= self.pc.ctx_spill_max_tries:
            return "tries"
        return None

    def ctx_spill_gauges(self):
        """Current sources, including expired ones waiting on owners or a preserved prefix dependency."""
        if self._ctx_spills is None:
            return {}
        gauges = {"ctx_spill_pending_sources": 0, "ctx_spill_pending_bytes": 0,
                  "ctx_spill_expired_sources": 0, "ctx_spill_expired_bytes": 0}
        for item in self._ctx_spills.values():
            sources = self._ctx_sources(item)
            if not sources:
                continue
            nb = (item.snapshot.total if item.snapshot is not None else
                  item.source.fa_bytes(sum(c.b-c.a for c in sources)))
            gauges["ctx_spill_pending_sources"] += 1
            gauges["ctx_spill_pending_bytes"] += nb
            if self._ctx_reason(item):
                gauges["ctx_spill_expired_sources"] += 1
                gauges["ctx_spill_expired_bytes"] += nb
        return gauges

    def _finish_ctx_spill(self, run, matched, source):
        out = []
        for r, lo, hi in self._path(run, matched):
            if any(c.loc is source and c.main for c in r.ext):
                self._ctx_try(self._ctx_pending(r, source), out)
            for q in r.snap_q[:]:
                sn = r.snaps[q]
                if lo < q <= hi and sn.loc is source and not sn.secondary:
                    self._ctx_try(self._ctx_pending(r, source, sn), out)
        return out

    def _ctx_unit(self, item):
        from .directory import Unit

        sources = self._ctx_sources(item)
        if not sources:
            return None, False
        if item.snapshot is not None:
            sn = item.snapshot
            return Unit("snap", 0.0, 0.0, sn.total, run=item.run, snap=sn), bool(sn.busy())
        cs = [c for c in sources if not c.busy()]
        if not cs:
            return None, True
        return Unit("copies", 0.0, 0.0, item.source.fa_bytes(sum(c.b-c.a for c in cs)),
                    run=item.run, copies=cs), False

    def _ctx_forget(self, item):
        if self._ctx_spills is not None:
            self._ctx_spills.pop((item.run, item.source, item.snapshot), None)

    def _ctx_expired_busy(self, item, reason):
        if not item.reported:
            self.counters[f"ctx_spill_expired_busy_{reason}"] += 1
            item.reported = True

    def _ctx_drop(self, item, unit, reason, out):
        before = len(out)
        if unit.kind == "snap":
            self._drop_snap(item.snapshot, f"ctx_spill_{reason}", out)
        elif item.attempts >= self.pc.ctx_spill_max_tries:
            cut = min(c.a for c in unit.copies)
            if not self._busy_after(item.run, cut):
                # An unreadable prefix cannot retain reachable descendants. At the retry limit, discard the
                # whole dependency chain, as respill does, but never while any reader or writer still owns it.
                self._drop_after(item.run, cut, f"ctx_spill_{reason}", out)
        else:
            run, st = item.run, item.source
            # A resident descendant or snapshot needs its FA prefix. Keep that dependency, and only discard
            # the source's idle suffix; expiry cannot invalidate an export that already reached another tier.
            cut = max([min(c.a for c in unit.copies)] + [c.b for c in run.ext if c.loc is not st or c.busy()] +
                      [sn.q for sn in run.snaps.values()] +
                      [ch.pos0 for ch in run.children])
            if cut < run.end:
                self._drop_tail(run, cut, f"ctx_spill_{reason}", out)
        self.counters[f"ctx_spill_drop_{reason}"] += len(out) - before
        self.counters[f"ctx_spill_drop_{reason}_bytes"] += sum(d.nbytes for d in out[before:])
        if self._ctx_sources(item):
            self._ctx_expired_busy(item, reason)
        else:
            self._ctx_forget(item)

    def _ctx_try(self, item, out):
        self._ctx_clock(item)
        unit, busy = self._ctx_unit(item)
        reason = self._ctx_reason(item) if self.pc.ctx_spill_retry else None
        if busy:
            if not item.busy_reported:
                self.counters["ctx_spill_busy"] += 1
                item.busy_reported = True
            if reason:
                self._ctx_expired_busy(item, reason)
            return
        if unit is None:
            self._ctx_forget(item)
            return
        st = item.source
        target = self._choose_target(st, unit.nbytes, unit)
        if target is None and self.pc.strict_room and self._room_pending(st, unit):
            if not item.pending_reported:
                self.counters["ctx_spill_pending"] += 1
                item.pending_reported = True
            return  # pending room consumes no attempt and does not authorize a drop
        if reason:
            self._ctx_drop(item, unit, reason, out)
            # A dependency can outlive the age bound, but every further export consumes its remaining tries.
            unit, busy = self._ctx_unit(item)
            if unit is not None and not busy and item.attempts < self.pc.ctx_spill_max_tries:
                target = self._choose_target(st, unit.nbytes, unit)
                if target is not None:
                    item.attempts += 1
                    self.counters["ctx_spill_attempts"] += 1
                    out += self._plan_moves(unit, st, target, "spill")
                    self._ctx_clock(item)
            return
        item.attempts += 1
        self.counters["ctx_spill_attempts"] += 1
        candidates = self._targets_for(st, unit)
        if target is None and candidates and self.pc.evict_global:
            target = self._room_by_drops(unit, st, candidates, out)
        elif target is None and candidates:
            first = min(candidates, key=lambda s: (self.path_cost(st, s), -s.free()[0]))
            need, pool = self._room_need(first, unit)
            out += self._make_room(first, need, 1, {pool})
            target = self._choose_target(st, unit.nbytes, unit) if self._valid(unit, st) else None
        if not self._valid(unit, st):
            self._ctx_forget(item)
        elif target is not None:
            out += self._plan_moves(unit, st, target, "spill")
        else:
            self.counters["ctx_spill_no_room"] += 1
        self._ctx_clock(item)

    def _ctx_retry_move(self, move):
        if self.pc.ctx_spill_retry and move.src.kind == GPU and move.src.role == CTX:
            st = self.ls[move.src]
            item = self._ctx_pending(move.run if move.kind == "fa" else move.snap.run, st,
                                     None if move.kind == "fa" else move.snap)
            if not item.attempts:
                item.attempts, item.age = 1, self.now - move.t0
            self._ctx_clock(item)

    def _retry_ctx_spills(self):
        out = []
        items = list(self._ctx_spills.values())
        for item in sorted(items, key=lambda x: x.snapshot is None):
            self._ctx_try(item, out)
        return out
