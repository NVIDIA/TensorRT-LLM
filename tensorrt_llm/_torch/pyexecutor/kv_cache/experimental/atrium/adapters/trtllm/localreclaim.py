# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A rank's local reclaim: what atrium holds in the GPU never makes the engine wait.

The directory offers the rank units it may drop on its own (``Directory.offer``, ORDERS "offer"): every secondary
copy there, then at-rest main tails, lowest value first. Before anybody reads an offered unit, the directory asks the
rank (ORDERS "unoffer", answered DONE with a negative id): the unit leaves the offer, and the read starts only if every
page was still here (``unoffer``). So no read is ever in flight on an offered unit, and the rank frees its pages on the
executor thread, at once, without asking:

- when the engine lacks pages (``exec_deficit``: a generation-init refused or failing for room) and every engine round
  (``exec_round``): pages already let go by the directory first (the release queue), then offered secondary copies,
  then offered main copies -- the latter only once the shortage has lasted ``grace_s`` (the directory's claim path
  may still demote them to the host and keep them), or at once when the free pages are below ``free_floor`` (the
  attention-DP pad dummy and decode growth fail there and stop the whole DEP group);
- when the rank holds more at rest than its cap -- (1 - low watermark) x pool - the larger of the directory's reserve
  (gen_rest_reserve: pad dummies + the worst generation-init the deployment plans for) and the engine's (the pad
  dummies; + TRTLLM_ATRIUM_GEN_INIT_TOKENS when set): secondary copies at once, main copies only once it lasted
  ``cap_grace_s`` -- by default never: above the cap the engine does not lack pages yet; if it does, the deficit and
  floor paths above act; until then the directory's demotions, which keep the data, do the rest (measured: with a
  0.25 s cap grace, a mild burst of arrivals lost 3 % of its cache hits to cap drops; a higher gen low watermark makes
  the cap path fire more often).

The cap path is not urgent, so it runs on the pool thread (``pool_round``, every pump): it picks the units as the
other paths do, at once, but their pages go to the release queue, which the pump drains ``release_slice`` pages at a
time (a manager call and a hold-lock hold of a few hundred microseconds; the executor's KV cache manager calls wait
for no more). Measured on the executor under a 5+4 load: a cap reclaim let go of 6,045 pages p50 in one manager call per
run, 8.8 ms p50, 56 ms at most, about 1.5 us a page in the manager's page release; under attention DP every rank
waits for the slowest one. The executor keeps the urgent paths: the deficit is met in the same call however large
(the generation-init it is for allocates next), the free floor up to ``exec_budget`` pages a round (the rest the
next round); both take the release queue first (pages already let go: no choice to make, the cheapest).


A unit larger than what is still lacking is not dropped whole: only its last pages go (its tail end, at least
``drop_min_pages`` of it, so that a floor a few pages short does not cut a unit again every round), and the rest of it
stays offered. The directory cuts the chain at the first dropped block (the same lost-page semantics: what lies before
it stays resumable from the snapshots before it). Measured before this rule, on a loaded gen server: 1,152 floor
drops in an hour, each short of fewer than 64 pages, took whole units of 2.9k blocks on average.

The rank tells the directory afterwards with the lost-page semantics (GEN_DONE "lost", no request: the directory's
``drop_local``), from the pool thread, followed by a CLOCK ping. Until that ping comes back the dropped slots are
tombstones: the engine may already have reused a page for a new request, and an order the directory made before it
knew of the drop must not touch that page (a drop is ignored, a move from it refused, an offer naming it skipped).
Orders made after the directory knew come after the ping's answer (one channel each way, in order).

Pages that are the source of one of this rank's own moves in flight are never dropped (the copy still reads them);
pages a running request also uses are never dropped.

A context rank of the ctx VRAM pool does the same with the units pulled into its GPU (pages lent outside the reuse
tree) when its engine counts them as available (kv_hooks CAPABILITIES "ctx_page_budget_reclaimable"): before a
scheduler pass allocates context chunks it reports what they could lack (``exec_ctx_deficit``), met in the same call
however large, as the deficit above (the chunks allocate next): the release queue first, then the offered units, main
copies included, never deferred. Pages a landing holds are not the pool's and are never offered. With
TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED=1 a landing admitted on the offered units' pages takes them the same way, on the
pool thread before its receive slots are claimed (landadmit.py).

Threads: the executor thread reclaims under ``AtriumRank._hold_lock``; the pool thread takes the same lock around
everything that touches the holds (messages, jobs, releases, moves, the cap path).

**Members of an attention-TP instance** (lockstep.py) must drop the same pages at the same point. Their engine calls
``on_kv_deficit`` on every member at the same point of an iteration (``exec_deficit``; ``exec_round`` is an
attention-DP call and does not run there), and everything the choice reads is the same on every member:
- the offer comes through the lockstep channel (the leader's ORDERS "offer", applied at a lockstep point);
- a shortage lasts while the engine reports it at consecutive lockstep points (``grace_points``), not by the clock;
- the pages a spill of the instance reads are marked at a lockstep point (the directory's ORDERS "moving" to the
  leader) before any member starts copying, and unmarked when every member's part ended ("moved");
- tombstones carry the drop's barrier id, counted at the drop; only the leader reports (GEN_DONE "lost" and the
  barrier ping), and the barrier's answer clears them on every member at the next lockstep point.
"""

import collections
import math
import os
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from ...service import protocol as P

from .slotmaps import SlotCount, SlotMap

__all__ = ["LocalReclaim"]


class LocalReclaim:
    def __init__(self, rank):
        self.r = rank
        self.on = False  # the service enabled it (READY "gen_rest")
        self.low = 0.06  # the directory's low watermark of this GPU (fraction of the FA pool)
        self.dir_reserve_pages = 0  # the directory's gen_rest_reserve, in pages
        #: set by the connector from the engine: pages of the attention-DP pad reserves (+ a generation-init of
        #: TRTLLM_ATRIUM_GEN_INIT_TOKENS when set); the worst generation-init planned for is the directory's reserve
        self.engine_reserve_pages = 0
        self.grace_s = float(os.environ.get("TRTLLM_ATRIUM_GEN_RECLAIM_GRACE_S", "0.25"))
        #: main copies go on the cap path once it lasted this long: never (a constant: the one value that holds; tests
        #: set it to exercise the path)
        self.cap_grace_s = math.inf
        #: a unit larger than what is lacking loses only its last pages, at least this many
        self.drop_min_pages = int(os.environ.get("TRTLLM_ATRIUM_GEN_DROP_MIN_PAGES", "256"))
        #: below this many free pages (net of KVCM's resume floor) main copies go at once
        self.free_floor = int(os.environ.get("TRTLLM_ATRIUM_GEN_FREE_FLOOR_PAGES", "64"))
        #: pages the free-floor path may let go on the executor per round (the rest the next round); a deficit is met
        #: whole whatever this is (the generation-init it is for allocates next)
        self.exec_budget = int(os.environ.get("TRTLLM_ATRIUM_GEN_EXEC_RECLAIM_PAGES", "1024"))
        #: an executor reclaim at least this long is logged (lock wait, manager calls, the rest), at most slow_log_max
        self.slow_log_ms = float(os.environ.get("TRTLLM_ATRIUM_RECLAIM_SLOW_LOG_MS", "5"))
        self.slow_log_max = int(os.environ.get("TRTLLM_ATRIUM_RECLAIM_SLOW_LOG_MAX", "2000"))
        self.slow_logged = 0
        self._t_wake = 0.0  # the executor's last wake of the pool thread for the cap
        #: an engine round saw more held at rest than the cap: the pool thread's next pumps reclaim until it is not
        self.cap_due = False
        self.pool_pages = 0
        #: the offer, the tombstones, the moves' sources and the pages lent to ctx-pool units (AtriumRank._fa_lent):
        #: the pool thread changes them under it (inside the hold lock); a ctx deficit takes only this lock
        self.lock = threading.RLock()
        # per-slot state in arrays (with dicts, the pool thread walked thousands of blocks per offer / move / drop)
        self.units: List[tuple] = []  # [(secondary: bool, slots still offered, None once none)] in drop order
        self.offered = SlotMap()  # slot -> unit index
        self.tomb = SlotMap()  # slot -> barrier id: dropped here, the directory may not know yet
        self.barriers: Dict[float, int] = {}  # CLOCK c0 of a barrier ping -> barrier id
        self._bid = 0
        self.move_src = SlotCount()  # slot -> this rank's moves in flight reading it
        self._moves: Dict[int, np.ndarray] = {}  # move id -> the slots it reads
        self.lost: List[int] = []  # slots dropped, not reported yet
        #: (TRTLLM_ATRIUM_LAND_RECLAIMABLE, landadmit.py) window slots of offered snapshots dropped here, not reported
        #: yet, and as tombstones (slot -> barrier id) until the directory knows
        self.lost_win: List[int] = []
        self.tomb_win = SlotMap()
        # shortages: since when (0: none); a deficit lasts while the engine keeps reporting it (every pass)
        self.deficit_t0 = self.deficit_last = 0.0
        self.floor_t0 = 0.0
        self.cap_t0 = 0.0
        #: how long the engine lacked pages until it had them (ms): a deficit from its first report to its last; the
        #: free floor from its first breach to the first round above it
        self.waits: Dict[str, collections.deque] = {"deficit": collections.deque(maxlen=4096),
                                                    "floor": collections.deque(maxlen=4096)}
        #: members: main copies go once the engine reported a deficit at this many consecutive lockstep points
        self.grace_points = int(os.environ.get("TRTLLM_ATRIUM_GEN_RECLAIM_GRACE_POINTS", "50"))
        self.deficit_seen = False  # (members) a deficit since the last lockstep point
        self.deficit_points = 0  # (members) consecutive lockstep points with a deficit before this one
        self.deficit_t1 = 0.0  # (members) when the current streak started (monotonic s), 0: none
        #: (members) the requests the engine refused for lack of pages since the last point -> consecutive points
        self.refused: Dict[int, int] = {}
        self._refused_now: set = set()
        self.offer_t = 0.0  # when the current offer came (monotonic s)
        #: ctx_hold (READY): the offer comes as changes (unit id -> index in ``units``), and the pool thread drops
        #: offered units when the free pages fall below the demand (``pool_ctx_round``)
        self.ctx_hold = False
        self.unit_idx: Dict[int, int] = {}
        #: a ctx deficit asking more than this many pages is counted apart (ctx_deficit_big; exec_ms
        #: reclaim_ctx_deficit_big): with ctx_hold the pool thread is meant to have made the room before
        self.ctx_big_pages = 0
        self.last_units = 0  # the units the last ``_drop_lent`` cut (TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED counts them)
        self.waits["refused_points"] = collections.deque(maxlen=4096)  # per request: points refused in a row
        self.waits["offer_age_short"] = collections.deque(maxlen=4096)  # a short reclaim's offer age (ms)

    # ------------------------------------------------------------------ configuration (pool thread)
    def configure(self, gen_rest: Optional[dict]) -> None:
        r = self.r
        self.on = bool(gen_rest) and r.role == "gen"
        if not self.on:
            return
        page = r.be.page_bytes(r.fa_lg)
        self.low = float(gen_rest.get("low", self.low))
        self.dir_reserve_pages = int(math.ceil(float(gen_rest.get("reserve", 0.0)) / page))
        self.pool_pages = int(r.be.capacity_bytes()[r.fa_lg]) // page

    def cap_pages(self) -> int:
        """Pages this rank may hold at rest: (1 - low watermark) x pool - the larger reserve."""
        return int((1.0 - self.low) * self.pool_pages) - max(self.engine_reserve_pages, self.dir_reserve_pages)

    # ------------------------------------------------------------------ the directory's offer (pool thread)
    def on_offer(self, m: dict) -> None:
        """ORDERS "offer": the units this rank may drop from now on (replaces the previous offer). Slots that are
        tombstones (dropped here, the offer predates the drop) or not held (let go meanwhile) are left out with their
        unit."""
        with self.lock:
            if m.get("changes"):
                self._on_offer_changes(m)
            else:
                self._on_offer(m)

    def _on_offer_changes(self, m: dict) -> None:
        """ctx_hold: units gone or changed leave the offer, new or changed ones join at its end (the drop order is
        the order they were offered in); the work is that of the units that changed. Units with a slot not held here
        or a tombstone are left out, as with a whole offer. The units list is compacted once it holds twice as many
        gone units as live ones."""
        r = self.r
        for uid in m.get("drop") or ():
            i = self.unit_idx.pop(int(uid), None)
            if i is None:
                continue
            sl = self.units[i][1]
            if sl is not None:
                self.offered.unset(sl)
            self.units[i] = (self.units[i][0], None)
        lens = np.asarray(P.unpack(m.get("lens")), np.int64).reshape(-1)
        slots = np.asarray(P.unpack(m.get("slots")), np.int64).reshape(-1)
        ids, sec = list(m.get("ids") or ()), list(m.get("secondary") or ())
        bad = ~r._rest_held(slots)
        if self.tomb:
            bad |= self.tomb.has(slots)
        ends = np.cumsum(lens)
        for k, uid in enumerate(ids):
            sl = slots[ends[k] - lens[k]:ends[k]]
            if bad[ends[k] - lens[k]:ends[k]].any():
                r.counters["offer_units_skipped"] += 1
                continue
            self.unit_idx[int(uid)] = len(self.units)
            self.offered.set(sl, np.full(sl.size, len(self.units), np.int64))
            self.units.append((bool(sec[k]) if k < len(sec) else False, sl))
        if len(self.units) > 2 * len(self.unit_idx) + 64:
            live = sorted(self.unit_idx.items(), key=lambda x: x[1])
            units, self.unit_idx = [], {}
            self.offered.clear()
            for uid, i in live:
                secondary, sl = self.units[i]
                if sl is None:
                    continue
                self.unit_idx[uid] = len(units)
                self.offered.set(sl, np.full(sl.size, len(units), np.int64))
                units.append((secondary, sl))
            self.units = units
            r.counters["offer_compactions"] += 1
        self.offer_t = time.monotonic()
        r.counters["offers"] += 1

    def _on_offer(self, m: dict) -> None:
        r = self.r
        lens = np.asarray(P.unpack(m.get("lens")), np.int64).reshape(-1)
        slots = np.asarray(P.unpack(m.get("slots")), np.int64).reshape(-1)
        nsec = int(m.get("secondary", 0))
        bad = ~r._rest_held(slots)
        if self.tomb:
            bad |= self.tomb.has(slots)
        unit_of = np.repeat(np.arange(lens.size), lens)  # (vectorized)
        unit_bad = np.bincount(unit_of[bad], minlength=lens.size) > 0
        ends = np.cumsum(lens)
        starts = ends - lens
        units, keep_slots, keep_idx = [], [], []
        for i in range(lens.size):
            if unit_bad[i]:
                r.counters["offer_units_skipped"] += 1
                continue
            sl = slots[starts[i]:ends[i]]
            keep_slots.append(sl)
            keep_idx.append(np.full(sl.size, len(units), np.int64))
            units.append((i < nsec, sl))
        self.offer_t = time.monotonic()
        self.offered.clear()
        self.unit_idx = {}
        if keep_slots:
            self.offered.set(np.concatenate(keep_slots), np.concatenate(keep_idx))
        self.units = units
        r.counters["offers"] += 1

    def unoffer(self, slots) -> bool:
        """The directory will let a request read these pages (ORDERS "unoffer"): their units leave the offer (whole:
        what is left of each). True = every page is still held here (the read may start)."""
        r = self.r
        s = np.asarray(slots, np.int64).reshape(-1)
        with self.lock:
            bad = ~r._rest_held(s)
            if self.tomb:
                bad |= self.tomb.has(s)
            ok = not bool(bad.any())
            for i in np.unique(self.offered.values(s)).tolist():
                if i < 0 or self.units[i][1] is None:
                    continue
                self.offered.unset(self.units[i][1])
                self.units[i] = (self.units[i][0], None)
        r.counters["unoffers" if ok else "unoffers_dropped"] += 1
        return ok

    def forget(self, slots) -> None:
        """Pages let go for another reason (a drop order, a release, a discarded hold): no longer offered."""
        with self.lock:
            if self.offered:
                self.offered.unset(slots)

    def reset(self) -> None:
        """Everything held was let go (failover): nothing offered, nothing to report."""
        with self.lock:
            self.units = []
            self.unit_idx = {}
            self.offered.clear()
            self.tomb.clear()
            self.tomb_win.clear()
            self.lost_win = []
            self.barriers.clear()
            self.move_src.clear()
            self._moves.clear()
            self.lost = []
        self.deficit_t0 = self.floor_t0 = self.cap_t0 = 0.0
        self.cap_due = False

    def drop_win(self, slots) -> None:
        """(pool thread, TRTLLM_ATRIUM_LAND_RECLAIMABLE) An offered snapshot's window slots were dropped here: tombstones
        until the directory knows (an order it made before names them no more), reported with the next barrier."""
        sl = np.asarray(slots, np.int64).reshape(-1)
        with self.lock:
            self.tomb_win.set(sl, self._bid + 1)
            self.lost_win += sl.tolist()
        self.r._queue_job(("lost",))

    # ------------------------------------------------------------------ this rank's own moves (pool thread)
    def moving(self, mid: int, slots) -> None:
        """A move reading these pages of this GPU started: they are not dropped here until it ends."""
        sl = np.asarray(slots, np.int64).reshape(-1).copy()
        with self.lock:
            self._moves[mid] = sl
            self.move_src.add(sl, 1)

    def moved(self, mid: int) -> None:
        with self.lock:
            sl = self._moves.pop(mid, None)
            if sl is not None:
                self.move_src.add(sl, -1)

    # ------------------------------------------------------------------ tombstones (pool thread)
    def report(self) -> None:
        """Pool thread (job "lost"): the slots dropped since the last report go to the directory, then the barrier."""
        r = self.r
        member = r.lockstep is not None
        with r._hold_lock, self.lock:
            lost, self.lost = self.lost, []
            win, self.lost_win = self.lost_win, []
            if not (lost or win) or (member and not r.lockstep.leader):
                return  # (a follower: the leader reports for the instance)
            if member:
                bid = self._bid  # (counted at the drops, alike on every member)
            else:
                self._bid += 1
                bid = self._bid
                la = np.asarray(lost, np.int64)
                self.tomb.set(la[self.tomb.has(la)], bid)
                wa = np.asarray(win, np.int64)
                self.tomb_win.set(wa[self.tomb_win.has(wa)], bid)
        msg = {"t": P.GEN_DONE, "lost": P.pack(np.asarray(lost, np.int64))}
        if win:
            msg["lost_win"] = P.pack(np.asarray(win, np.int64))
        r.ch.send(msg)
        c0 = time.monotonic()
        while c0 in self.barriers:
            c0 = math.nextafter(c0, math.inf)
        self.barriers[c0] = bid
        r.ch.send({"t": P.CLOCK, "c0": c0})
        r.counters["local_drop_reports"] += 1

    def on_clock(self, c0) -> None:
        """A CLOCK answer: if it is a barrier's, every order made before the directory knew of those drops is in."""
        with self.lock:
            bid = self.barriers.pop(c0, None) if c0 is not None else None
            if bid is None:
                return
            for c in [c for c, b in self.barriers.items() if b <= bid]:
                del self.barriers[c]
            if self.r.lockstep is None:
                self.tomb.unset_where(lambda b: b > bid)
                if self.tomb_win:
                    self.tomb_win.unset_where(lambda b: b > bid)
                return
        self.r.lockstep.queue({"t": "barrier", "bid": int(bid)})  # (every member clears at the next point)

    def barrier(self, bid: int) -> None:
        """Member, at a lockstep point: every order the directory made before it knew of the drops up to barrier
        ``bid`` is in."""
        with self.lock:
            self.tomb.unset_where(lambda b: b > bid)

    def lockstep_point(self) -> None:
        """Member, at every lockstep point: the deficit's streak in points (an ended one is a wait: ms and points),
        and how many points in a row each refused request was refused."""
        if self.deficit_seen:
            if not self.deficit_points:
                self.deficit_t1 = time.monotonic()
            self.deficit_points += 1
        elif self.deficit_points:
            self.waits["deficit"].append((time.monotonic() - self.deficit_t1) * 1e3)
            self.r.counters["deficit_streak_points"] += self.deficit_points
            self.deficit_points = 0
        self.deficit_seen = False
        for rid in [x for x in self.refused if x not in self._refused_now]:
            self.waits["refused_points"].append(self.refused.pop(rid))
        for rid in self._refused_now:
            self.refused[rid] = self.refused.get(rid, 0) + 1
        self._refused_now = set()

    def note_refused(self, request) -> None:
        """Member: the engine refused this request for lack of pages (on_kv_deficit) at this point."""
        rid = getattr(request, "py_request_id", None)
        if rid is not None:
            self._refused_now.add(int(rid))

    # ------------------------------------------------------------------ executor thread
    def exec_deficit(self, pages: int, now: float) -> None:
        """The engine lacks ``pages`` FA pages for a generation admission (it reports it every scheduling pass)."""
        if not self.on:
            return
        if self.r.lockstep is not None:  # (a member: the streak in lockstep points, alike on every member)
            if not self.deficit_seen and not self.deficit_points:
                self.r.counters["short_deficit"] += 1
            self.deficit_seen = True
            self._exec_reclaim(int(pages), mains=self.deficit_points >= self.grace_points, why="deficit")
            return
        if self.deficit_t0 and now - self.deficit_last > 0.2:
            self._ended("deficit", self.deficit_last)
        if not self.deficit_t0:
            self.deficit_t0 = now
            self.r.counters["short_deficit"] += 1
        self.deficit_last = now
        self._exec_reclaim(int(pages), mains=now - self.deficit_t0 >= self.grace_s, why="deficit")

    def exec_ctx_deficit(self, pages: int) -> int:
        """ctx (ctx VRAM pool): the engine is about to allocate context chunks and could lack ``pages`` FA pages (its
        page budget counts the pages lent here as available). Met in this call however large, from the offered units
        whose pages are all lent to ctx-pool units, main copies included (the directory's claim path is a report
        period away and the chunks allocate now). Under this object's lock only, never the hold lock: the pool thread
        holds that through whole message batches and jobs (on hardware the executor waited 3.5-6.3 ms for it), and
        lent pages need nothing it guards. Timed as _exec_reclaim. Returns the pages freed."""
        r = self.r
        t0 = time.perf_counter()
        with self.lock:
            t1 = time.perf_counter()
            tags = self._drop_lent(int(pages))
        k0 = time.perf_counter()
        big = self.ctx_big_pages and int(pages) > self.ctx_big_pages
        if tags:
            r.be.release_pages(tags)
            acc = r._rel_acc
            acc[0] += time.perf_counter() - k0
            acc[1] += 1
            acc[2] += len(tags)
            r.counters["drop_fa_lent"] += len(tags)
        t2 = time.perf_counter()
        ex = getattr(r, "exec_ms", None)
        if ex is not None:
            ex["reclaim_lock"].add((t1 - t0) * 1e3)
            ex["reclaim_ctx_deficit"].add((t2 - t1) * 1e3)
            if big:
                ex["reclaim_ctx_deficit_big"].add((t2 - t0) * 1e3)
        if big:
            r.counters["ctx_deficit_big"] += 1
        if (t2 - t0) * 1e3 >= self.slow_log_ms and self.slow_logged < self.slow_log_max:
            self.slow_logged += 1
            r._log("info", f"[atrium] {r.cfg.name}: exec reclaim slow: ctx_deficit lock {(t1 - t0) * 1e3:.2f} ms "
                           f"work {(t2 - t1) * 1e3:.2f} ms (manager {(t2 - k0) * 1e3:.2f} ms, {len(tags)} pages) "
                           f"asked {int(pages)} freed {len(tags)}")
        return len(tags)

    def _lent_droppable(self, i: int, sl) -> bool:
        """(this object's lock held) Offered unit i (its slots ``sl``) may go now: still offered whole as unit i, no
        move of this rank reads it, every page lent to a ctx-pool unit."""
        return not ((self.offered.values(sl) != i).any() or (self.move_src and self.move_src.any(sl).any())
                    or not self.r._lent_held(sl).all())

    def lent_offered(self) -> int:
        """Pages of the offered units ``_drop_lent`` may take now (TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED counts them for a
        landing). A unit a read secured (``unoffer``) is out of the offer: not counted."""
        with self.lock:
            if not self.units or not self.r._fa_lent:
                return 0
            return sum(int(sl.size) for i, (_s, sl) in enumerate(self.units)
                       if sl is not None and self._lent_droppable(i, sl))

    def _drop_lent(self, pages: int, why: str = "ctx_deficit", most: Optional[int] = None) -> list:
        """(this object's lock held) Up to ``pages`` pages of offered units whose pages are all lent to ctx-pool units
        and none read by a move of this rank, in the offer's order; a unit larger than what is still lacking loses
        only its last pages (at least drop_min_pages, never past ``most`` pages in all when given). They leave
        _fa_lent, the offer and become tombstones; the directory hears of them from the pool thread (job "lost").
        Returns their page tags, for the caller to give back to the engine; ``last_units``: the units it cut."""
        r = self.r
        self.last_units = 0
        if pages <= 0 or not self.units or not r._fa_lent:
            return []
        tags: list = []
        dropped = []
        for i, (secondary, slots) in enumerate(self.units):
            if len(tags) >= pages:
                break
            if slots is None:
                continue
            sl = slots
            if not self._lent_droppable(i, sl):
                continue  # (let go meanwhile, being moved, or not a ctx-pool unit's pages)
            k = int(sl.size)
            if k > pages - len(tags):
                k = min(k, max(pages - len(tags), self.drop_min_pages))
            if most is not None:
                k = min(k, most - len(tags))
            take = sl[sl.size - k:]
            self.offered.unset(take)
            self.tomb.set(take, self._bid + 1)
            self.units[i] = (secondary, slots[:sl.size - k] if k < sl.size else None)
            if k < sl.size:
                r.counters["local_drop_partial"] += 1
            r._epoch_invalidate("reclaim")  # (TRTLLM_ATRIUM_EXPORT_EPOCH: a return the directory did not order)
            tags += r._unlend(take)
            dropped.append(take)
            r.counters["local_drop_secondary_blocks" if secondary else "local_drop_main_blocks"] += int(take.size)
        if dropped:
            self.last_units = len(dropped)
            self.lost += np.concatenate(dropped).tolist()
            r.counters[f"local_drops_{why}"] += 1
            r._queue_job(("lost",))
        if len(tags) < pages:
            r.counters[f"local_short_{why}"] += 1
        return tags

    def pool_ctx_round(self, need_pages: int, budget: int) -> int:
        """ctx_hold, pool thread: the engine's free FA pages are ``need_pages`` short of the demand its next passes
        allocate: offered units go now, in the offer's order, at most ``budget`` pages (the pump's release slice: one
        manager call the executor's KV cache calls may wait for), so that a deficit on the executor finds the room
        made. Reported as the deficit's drops are. Returns the pages freed."""
        r = self.r
        if need_pages <= 0 or not self.ctx_hold:
            return 0
        with self.lock:
            tags = self._drop_lent(min(int(need_pages), int(budget)), why="ctx_hold")
        for i in range(0, len(tags), max(1, int(budget))):  # (one manager call per slice)
            t0 = time.perf_counter()
            r.be.release_pages(tags[i:i + int(budget)])
            r.lat["ctx_hold_release"].add((time.perf_counter() - t0) * 1e3)
        if tags:
            r.counters["drop_fa_lent"] += len(tags)
            r.counters["ctx_hold_drop_pages"] += len(tags)
        return len(tags)

    def exec_round(self, now: float) -> None:
        """Every engine round: a deficit no longer reported is over; below the free floor (the pad dummy and decode
        growth fail there) offered units go at once, ``exec_budget`` pages a round at most. Above the cap, the pool
        thread is woken (``pool_round``): nothing is let go here."""
        if not self.on:
            return
        r = self.r
        if self.deficit_t0 and now - self.deficit_last > 0.2:
            self._ended("deficit", self.deficit_last)
        if not r._held_blocks and not self.floor_t0:
            return
        free = r.be.free_bytes().get(r.fa_lg, 0) // r.be.page_bytes(r.fa_lg)
        if free < self.free_floor:
            if not self.floor_t0:
                self.floor_t0 = now
                r.counters["short_floor"] += 1
            lack = self.free_floor - free
            if lack > self.exec_budget:
                r.counters["exec_budget_floor"] += 1  # (the rest next round)
            self._exec_reclaim(min(lack, self.exec_budget), mains=True, why="floor")
        elif self.floor_t0:
            self._ended("floor", now)
        if r._held_blocks > self.cap_pages():
            self.cap_due = True
            if now - self._t_wake >= 0.05:
                self._t_wake = now
                r.ch.wake()  # (the pool thread's pump runs the cap path)

    # ------------------------------------------------------------------ the cap path (pool thread)
    def pool_round(self, now: float) -> int:
        """Pool thread, every pump once an engine round found the rank above its cap (``cap_due``), until it is not:
        secondary copies at once and main copies after cap_grace_s, picked as the executor's paths pick them; their
        pages go to the release queue (the pump lets go of ``release_slice`` of them at a time). Pages already queued
        count as gone. Returns the pages queued."""
        if not (self.on and self.cap_due) or self.r.lockstep is not None:
            return 0  # (a member of an attention-TP instance picks pages at lockstep points only: never here)
        r = self.r
        if r._held_blocks <= self.cap_pages():
            self.cap_t0 = 0.0
            self.cap_due = False
            return 0
        with r._hold_lock:
            over = r._held_blocks - r._queued_release_pages() - self.cap_pages()
            if over <= 0:
                return 0
            if not self.cap_t0:
                self.cap_t0 = now
                r.counters["over_cap"] += 1
            t0 = time.perf_counter()
            n = self._reclaim(over, mains=now - self.cap_t0 >= self.cap_grace_s, why="cap", defer=True)
            if n:
                r.lat["cap_pick"].add((time.perf_counter() - t0) * 1e3)  # (pool thread: picking, not releasing)
        return n

    def _exec_reclaim(self, pages: int, mains: bool, why: str) -> int:
        """``_reclaim`` on the executor thread under the hold lock, timed (the executor's wait for the lock, which
        the pool thread holds through whole jobs, and the reclaim itself are on the gen fleet's critical path: the
        attention-DP allgather waits for the slowest rank). exec_ms 'reclaim_lock' / 'reclaim_<why>'."""
        r = self.r
        t0 = time.perf_counter()
        with r._hold_lock:
            t1 = time.perf_counter()
            k0 = list(r._rel_acc)
            n = self._reclaim(pages, mains=mains, why=why)
            k1 = r._rel_acc
        t2 = time.perf_counter()
        ex = getattr(r, "exec_ms", None)
        if ex is not None:
            ex["reclaim_lock"].add((t1 - t0) * 1e3)
            ex["reclaim_" + why].add((t2 - t1) * 1e3)
        if (t2 - t0) * 1e3 >= self.slow_log_ms and self.slow_logged < self.slow_log_max:
            self.slow_logged += 1
            km, kc, kp = (k1[0] - k0[0]) * 1e3, k1[1] - k0[1], k1[2] - k0[2]
            r._log("info", f"[atrium] {r.cfg.name}: exec reclaim slow: {why} lock {(t1 - t0) * 1e3:.2f} ms work "
                           f"{(t2 - t1) * 1e3:.2f} ms (manager {km:.2f} ms in {kc} calls, {kp} pages; closes "
                           f"{(k1[3] - k0[3]) * 1e3:.2f} ms) asked {int(pages)} freed {n}")
        return n

    def _ended(self, kind: str, t_end: float) -> None:
        t0 = self.deficit_t0 if kind == "deficit" else self.floor_t0
        self.waits[kind].append((t_end - t0) * 1e3)
        if kind == "deficit":
            self.deficit_t0 = self.deficit_last = 0.0
        else:
            self.floor_t0 = 0.0

    def wait_summary(self) -> dict:
        out = {}
        for k, v in self.waits.items():
            if v:
                a = np.fromiter(v, float)
                out[k] = (len(v), round(float(np.percentile(a, 50)), 1), round(float(np.percentile(a, 99)), 1),
                          round(float(a.max()), 1))
        return out

    def _reclaim(self, pages: int, mains: bool, why: str, defer: bool = False) -> int:
        """Free up to ``pages`` pages now (under the hold lock): the release queue, offered secondary copies, then
        (``mains``) offered main copies, in the offer's order. A unit larger than what is still lacking loses only its
        last pages (at least drop_min_pages; a unit's slots are in block order), the rest stays offered. Returns the
        pages freed. ``defer`` (the cap path, pool thread): the units' pages go to the release queue instead, which
        is left as it is."""
        r = self.r
        if pages <= 0:
            return 0
        freed = 0 if defer else r._release_some(budget=pages)
        with self.lock:
            return self._reclaim_units(pages, mains, why, defer, freed)

    def _reclaim_units(self, pages: int, mains: bool, why: str, defer: bool, freed: int) -> int:
        r = self.r
        dropped = []
        for i, (secondary, slots) in enumerate(self.units):
            if freed >= pages:
                break
            if not (secondary or mains) or slots is None:
                continue
            sl = slots
            if ((self.offered.values(sl) != i).any() or (self.move_src and self.move_src.any(sl).any())
                    or (r._pending_slots and r._pending_slots.has(sl).any()) or not r._rest_held(sl).all()):
                continue  # (let go meanwhile, being moved, or a running request's page too)
            k = int(sl.size)
            if k > pages - freed:  # (a unit larger than what is lacking loses only its last pages)
                k = min(k, max(pages - freed, self.drop_min_pages))
            take = sl[sl.size - k:]
            self.offered.unset(take)  # (the rest of the unit stays offered, as unit i)
            self.tomb.set(take, self._bid + 1)
            self.units[i] = (secondary, slots[:sl.size - k] if k < sl.size else None)
            if k < sl.size:
                r.counters["local_drop_partial"] += 1
            r._epoch_invalidate("reclaim")  # (TRTLLM_ATRIUM_EXPORT_EPOCH: a return the directory did not order)
            n = r._queue_held_release(take) if defer else r._release_rest_now(take)
            freed += n
            dropped.append(take)
            r.counters["local_drop_secondary_blocks" if secondary else "local_drop_main_blocks"] += n
        if dropped:
            if r.lockstep is not None:
                self._bid += 1  # (members: the drops' barrier id, counted here alike on every member)
            self.lost += np.concatenate(dropped).tolist()
            r.counters[f"local_drops_{why}"] += 1
            r._queue_job(("lost",))
        if freed < pages:
            r.counters[f"local_short_{why}"] += 1  # (the rest waits for the directory)
            # why: nothing offered, only main copies offered before the grace, or units skipped (being moved, a
            # running request's pages too, let go meanwhile)
            left = [(sec, sl) for sec, sl in self.units if sl is not None]
            if not left:
                r.counters[f"local_short_{why}_no_offer"] += 1
            elif not mains and not any(sec for sec, _ in left):
                r.counters[f"local_short_{why}_mains_in_grace"] += 1
            else:
                r.counters[f"local_short_{why}_skipped"] += 1
                for sec, sl in left:
                    if self.move_src and self.move_src.any(sl).any():
                        r.counters["local_skip_moving_blocks"] += int(sl.size)
                    elif r._pending_slots and r._pending_slots.has(sl).any():
                        r.counters["local_skip_running_blocks"] += int(sl.size)
                    elif not r._slot_holds.held(sl).all():
                        r.counters["local_skip_unheld_blocks"] += int(sl.size)
            if self.offer_t:
                self.waits["offer_age_short"].append((time.monotonic() - self.offer_t) * 1e3)
        return freed
