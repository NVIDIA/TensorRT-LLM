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
"""Victim pages: the directory's side.

Off unless the directory option `victim` is set (env TRTLLM_KV_POOL_VICTIM=1); then `Directory` keeps one `VictimBook`.

What it does. The host arena's LRU is about to evict whole leaf units (an end's own segments and its window, I17 /
I18) when an arena runs short. Instead of dropping the oldest ones, the book moves them into free KV pages a rank lends
(KVCM v2 external pages, `borrow_external_pages`): the rank becomes their owner (owner kind VICTIM), the host copies are
released, and the bytes stay readable until the rank needs its pages back. Its allocation takes them back at once
(`take_revoked_external_pages`, no write-out, no wait): a victim is what the host was going to drop anyway, so losing
it costs nothing that the pool had not already given up.

- Lenders: a ctx (or gen) rank whose hello carries a `victim_source` (the gen_source fields for its KV pool, plus
  `gens` {group: [address, slots]}: the generation words, registered with the same NIXL agent). It says how many
  pages it can lend now in `lend_offer` (free pages above its own admission reserve), and per pool group its total
  and the p99 of its own in-flight pages (`total`, `inflight_p99`). The book never asks a lender for more than its
  latest offer minus what it has asked for since, nor lends more of a group than total - inflight_p99 at once (the
  cap: below the p99 of its own work, its admissions find their pages free, I27).
- Placement (`plan`, from `Directory.tick`): for every host arena below `victim_watermark` free, the parts the oldest
  evictable units have in that arena (own segments, window) go to a lender of that arena's machine and NUMA node (the
  copy is the lender's own C2C H2D, I15), spread over the lenders by the pages they offer. A unit's parts elsewhere
  stay host-owned: it stays one unit, still evictable as a whole (its eviction or any part's loss voids all of it). The
  host copies are read-pinned until the lender answers `victim_landed` or `victim_timeout_s` passes; an arena's
  eviction (`_evict_one`) stays the fallback for what the book cannot place in time. `victim_policy` fresh (the
  default): a full lender's least recently used victims make way for the arena's next eviction -- re-reads come
  soon after an eviction, so a new victim is worth more than an old one; keep: a full
  lender takes no more.
- Ownership: on `victim_landed` (every object at the version it was ordered at) the rows' owner becomes the lender:
  segments get owner VICTIM, the window keeps state OWNED with no host copy, and the book records every page's (slot,
  generation, tag). The host copies are released.
- Reads: lookups answer victim rows ready; binds answer `victim_reads` / `victim_win` with every slot's generation from
  its latest landing (I28), the writer signatures in the payload. The reader reads the generation word, then the pages,
  then the word again, over the NIC, and uses the bytes only if both words equal the answered value and the writer
  signatures match (I29, the reader's side): a slot its lender took back reads as a miss, never as wrong bytes.
- Loss: `victim_lost` (tags revoked by the lender's allocations) voids every unit with a page among them, counted as a
  pool eviction (the miss bucket of `evicted`). A victim row that leaves the tables any other way (superseded,
  replaced, dropped with its request) is given back to its lender (`victim_free`). A lender that leaves takes its
  victims with it.

Invariants the tests ablate (Directory(ablate=...)):
  I27 a move ordered beyond the lender's offer (the planner ignores what the lender said it can spare)
  I28 a victim read answered with a stale generation (the slot's first, not its latest landing's)
  I29 (the reader) a victim read used without reading the generation word again after the pages
"""

import collections
import heapq
from typing import Deque, Dict, List, Optional, Tuple

from .protocol import GRAIN_BYTES, HOST, LANDING, OWNED, VICTIM

VICTIM_ENV = "TRTLLM_KV_POOL_VICTIM"
#: directory options of the book (Directory DEFAULTS): placement starts when an arena has less than `victim_watermark`
#: of its grains free; a move not answered by its deadline is given up (host copies unpinned) -- `victim_timeout_s`,
#: plus the bytes of the lender's moves in flight and its own at `victim_timeout_gibps` (or the lender's own pace,
#: its offer's step_bytes a step_s, if slower), plus one lender step for each of them (a lender copies its moves in
#: order, a step budget at a time, and acts only between its steps; a deadline of the move's own bytes alone
#: timed out 151 of 304 moves queued behind others at 0.8-2 s steps); at most
#: `victim_moves_per_lender` moves in flight per lender and `victim_units_per_tick` new ones per tick.
OPTIONS = {
    "victim": False,
    "victim_watermark": 0.05,
    "victim_timeout_s": 5.0,
    "victim_timeout_gibps": 0.25,
    "victim_moves_per_lender": 4,
    "victim_units_per_tick": 8,
    "victim_policy": "fresh",
    "victim_replace_units": 8,
}
POLICIES = ("fresh", "keep")
INVARIANTS = {
    "I27": "a victim move ordered beyond the lender's offer or its cap (total - in-flight p99)",
    "I28": "a victim read answered with a stale generation",
    "I29": "a victim read used without the generation word read again after the pages (the reader)",
    "I55": "a victim row given back (victim_free) while a grant still reads it: a drop under readers waits for the "
    "last unread",
}


def read_usable(published: int, before: int, after: int, sigs_ok: bool, ablate=()) -> bool:
    """The reader's rule for one lent slot (I29): the generation word read before the pages and again after them
    both equal the value the directory answered, and the landed bytes match the writer signatures. Anything else is
    a miss (the request recomputes), never a use."""
    if "I29" in ablate:
        return True
    return before == published and after == published and sigs_ok


class VictimRow:
    """A row (segment or window) the lender `peer` holds in lent pages: per page (slot, generation, tag). Its units
    are the directory's: a segment's every unit that uses it (a successor unit shares its predecessor's segments), a
    window's its own unit (`VictimBook.units_of`). `readers`: the open grants that read it (a bind answered its
    slots, its load_done not in yet): while there are any, neither an eviction nor a replacement voids it, and a row
    that leaves the tables otherwise (`dropped`) keeps its pages lent until the last of them is done."""

    __slots__ = (
        "key",
        "kind",
        "peer",
        "group",
        "slots",
        "first_gens",
        "readers",
        "dropped",
        "obj",
        "born",
        "read",
        "gone",
    )

    def __init__(
        self,
        key: bytes,
        kind: str,
        peer: str,
        group: int,
        slots: List[Tuple[int, int, int]],
        obj=None,
        born: float = 0.0,
    ):
        self.key, self.kind, self.peer, self.group, self.slots = key, kind, peer, group, slots
        self.obj = obj  # the segment or window it holds: a drop of another object with the same key is not its
        self.first_gens = None  # for the I28 ablation: the generations of the slots' first landing
        self.readers = 0
        self.dropped = False
        self.born = born  # the directory's clock at its landing (a split's tail keeps it)
        self.read = False  # a bind answered it (its survival line's re-read share)
        self.gone = False  # its end counted (taken back or given back: the first of them)


class _Move:
    __slots__ = ("task", "peer", "uid", "objects", "deadline", "hosts", "pages", "nbytes")


class VictimBook:
    """The directory's victim pages (module doc). `d`: the Directory it belongs to (its tables and helpers)."""

    def __init__(self, d):
        if d.cfg["victim_policy"] not in POLICIES:
            raise ValueError(f"victim_policy {d.cfg['victim_policy']!r}: one of {POLICIES}")
        self.d = d
        self.lenders: Dict[
            str, dict
        ] = {}  # peer -> {instance, rank, machine, numa, source, offer, asked, moves}
        self.rows: Dict[bytes, VictimRow] = {}  # segment / window key -> row
        self.by_tag: Dict[
            Tuple[str, int], VictimRow
        ] = {}  # (lender peer, tag) -> the row holding it
        self.draining: List[
            VictimRow
        ] = []  # rows out of the tables whose readers are not done: pages still lent
        self.moves: Dict[int, _Move] = {}
        self.moving_units: Dict[int, int] = {}  # unit uid -> task
        self.seen_gens: Dict[
            Tuple[str, int, int], int
        ] = {}  # (peer, group, slot) -> first generation (I28 ablation)
        #: rows that ended (taken back, given back): (age s, read by a bind, how), the last 4096 -- the stats line's
        #: survival median and re-read share
        self.ended: Deque[Tuple[float, bool, str]] = collections.deque(maxlen=4096)
        self._task = 0

    # ---- lenders ----

    def hello(self, peer: str, info: dict, msg: dict) -> None:
        """A lender's victim_source: in its hello, or later in lend_source (a context rank, victim_lender.py). A
        context rank's hello names no instance: its sources are keyed by the hello's name (ctx:<machine>:<rank>)."""
        src = msg.get("victim_source")
        if not src or info["role"] not in ("ctx", "gen"):
            return
        instance = info["instance"] or str(info.get("name") or peer)
        self.lenders[peer] = {
            "instance": instance,
            "rank": info["rank"],
            "machine": info["machine"],
            "numa": info["numa"],
            "source": src,
            "offer": {},
            "asked": {},
            "credit": {},
            "cap": {},
            "lent": {},
            "keys": set(),
            "moves": 0,
            "inflight_bytes": 0,
            "step_s": 0.0,
            "step_bytes": 0,
        }
        self.d._announce("victim_sources", {f"{instance}/{info['rank']}": src}, peer, ("mover",))
        self.d._count("victim_lenders")

    def sources(self) -> Dict[str, dict]:
        return {f"{x['instance']}/{x['rank']}": x["source"] for x in self.lenders.values()}

    def on_offer(self, peer: str, msg: dict) -> None:
        lender = self.lenders.get(peer)
        if lender is None:
            self.d._count("victim_offer_unknown")
            return
        lender["offer"] = {int(g): int(n) for g, n in (msg.get("pages") or {}).items()}
        total, p99 = msg.get("total") or {}, msg.get("inflight_p99") or {}
        lender["cap"] = {int(g): max(0, int(total[g]) - int(p99.get(g, 0))) for g in total}
        lender[
            "asked"
        ] = {}  # the new offer already counts what was lent before it and what was given back
        lender["credit"] = {}
        lender["step_s"] = float(msg.get("step_s") or 0.0)  # the lender's step (p90; none yet: 0)
        lender["step_bytes"] = int(msg.get("step_bytes") or 0)

    def _room(self, peer: str, lender: dict, group: int) -> int:
        """Pages of `group` the lender may still be asked for: its offer less what was asked since, plus what the
        book gave back since (replaced victims), and never past its cap less what it lends and what is in flight."""
        if "I27" in self.d.ablate:
            return 1 << 40
        room = (
            lender["offer"].get(group, 0)
            - lender["asked"].get(group, 0)
            + lender["credit"].get(group, 0)
        )
        cap = lender["cap"].get(group)
        if cap is not None:
            pending = sum(m.pages.get(group, 0) for m in self.moves.values() if m.peer == peer)
            room = min(room, cap - lender["lent"].get(group, 0) - pending)
        return room

    # ---- placement ----

    def _parts_in(self, u, arena) -> list:
        """The unit's own segments and window whose host copy is in `arena`: the parts a lender of that arena's
        machine and NUMA node takes with its own copy engine (I15). The unit's other parts stay where they are; it
        stays one unit (its loss voids all of it, I13)."""
        parts = [("seg", s) for s in self.d._own(u) if s.host is not None and s.host.arena is arena]
        if u.win.host is not None and u.win.host.arena is arena:
            parts.append(("win", u.win))
        return parts

    def plan(self, now: float) -> None:
        d = self.d
        budget = int(d.cfg["victim_units_per_tick"])
        for arena in list(d.arenas.values()):
            if budget <= 0:
                return
            if (
                arena.owner is not None or arena.total == 0
            ):  # device arenas hold no windows: never a source
                continue
            if arena.free >= d.cfg["victim_watermark"] * arena.total:
                continue
            lenders = [
                (p, x)
                for p, x in self.lenders.items()
                if x["machine"] == arena.machine
                and x["numa"] == arena.numa
                and x["moves"] < int(d.cfg["victim_moves_per_lender"])
            ]
            if not lenders:
                continue
            heap = d._heaps.get(arena.key) or []
            for item in heapq.nsmallest(4 * budget + 8, heap):
                if budget <= 0:
                    break
                u = d.units.get(item[3])
                if u is None or u.seq != item[2] or u.uid in self.moving_units:
                    continue
                if not d._evictable(u):
                    continue
                parts = self._parts_in(u, arena)
                if not parts:
                    continue
                fa = sum(o.n for k, o in parts if k == "seg")
                win = sum(o.pages for k, o in parts if k == "win")
                lenders.sort(
                    key=lambda px: -min(
                        self._room(px[0], px[1], d.fa_group), self._room(px[0], px[1], d.win_group)
                    )
                )
                placed = False
                for peer, x in lenders:
                    if (
                        x["moves"] < int(d.cfg["victim_moves_per_lender"])
                        and self._room(peer, x, d.fa_group) >= fa
                        and self._room(peer, x, d.win_group) >= win
                    ):
                        self._order(peer, x, u, parts, now)
                        budget -= 1
                        placed = True
                        break
                if not placed and d.cfg["victim_policy"] == "fresh":
                    peer, x = lenders[0]  # the most room: the fewest old victims to give up
                    if x["moves"] < int(d.cfg["victim_moves_per_lender"]) and self._replace(
                        peer, x, {d.fa_group: fa, d.win_group: win}, u.uid
                    ):
                        self._order(peer, x, u, parts, now)
                        budget -= 1

    def _replace(self, peer: str, lender: dict, want: Dict[int, int], keep_uid: int) -> bool:
        """`victim_policy` fresh: void the lender's least recently used victim units (at most victim_replace_units)
        until `want` pages of each group fit; their pages go back (victim_free, before the next move on the same
        link) and count as given back until the lender's next offer. Whether `want` fits now."""
        d = self.d
        uids = set()
        for key in list(lender["keys"]):
            row = self.rows.get(key)
            if row is not None:
                uids |= self.units_of(row)
        uids.discard(keep_uid)
        # what an eviction may take (a leaf, not landing, nobody reading any of it: d._evictable, which counts the
        # victim rows' readers too) and whose voiding gives pages of this lender back (an own segment or its window)
        order = sorted(
            (d.units[uid].last_use, uid)
            for uid in uids
            if uid in d.units
            and uid not in self.moving_units
            and d._evictable(d.units[uid])
            and self._frees(d.units[uid], peer)
        )
        for _, uid in order[: int(d.cfg["victim_replace_units"])]:
            if all(self._room(peer, lender, g) >= n for g, n in want.items()):
                break
            before = dict(lender["lent"])
            d._void(d.units[uid], "victim_replaced")
            d._count("victim_replaced_units")
            for g, n in before.items():
                freed = n - lender["lent"].get(g, 0)
                if freed > 0:
                    lender["credit"][g] = lender["credit"].get(g, 0) + freed
                    d._count("victim_replaced_pages", freed)
        return all(self._room(peer, lender, g) >= n for g, n in want.items())

    def _frees(self, u, peer: str) -> bool:
        """Whether voiding `u` gives lent pages of `peer` back: one of its own segments, or its window, is a row
        there."""
        rows = [self.rows.get(s.key) for s in self.d._own(u)] + [self.rows.get(u.win.key)]
        return any(row is not None and row.peer == peer for row in rows)

    def reading(self, key: bytes) -> bool:
        """Whether an open grant reads the victim row `key`."""
        row = self.rows.get(key)
        return row is not None and row.readers > 0

    def unread(self, g) -> None:
        """Grant `g`'s reads of victim rows are over (its load_done, or its connection went); a dropped row's last
        reader gives its pages back."""
        rows, g.victim_rows = list(getattr(g, "victim_rows", None) or ()), []
        for row in rows:
            row.readers = max(0, row.readers - 1)
            if row.dropped and row.readers == 0 and row in self.draining:
                self.draining.remove(row)
                self._release(row)

    def _order(self, peer: str, lender: dict, u, parts, now: float) -> None:
        d = self.d
        self._task += 1
        m = _Move()
        m.task, m.peer, m.uid = self._task, peer, u.uid
        m.objects, m.hosts = [], []
        objs = []
        m.pages = {d.fa_group: 0, d.win_group: 0}
        for kind, o in parts:
            n, group = (o.n, d.fa_group) if kind == "seg" else (o.pages, d.win_group)
            m.objects.append((kind, o.key, o.version, n))
            m.hosts.append(o.host)
            m.pages[group] += n
            objs.append(
                {
                    "kind": kind,
                    "key": o.key.hex(),
                    "version": o.version,
                    "group": group,
                    "pages": n,
                    "runs": o.host.wire(),
                }
            )
        m.nbytes = (
            m.pages[d.fa_group] * d.fa_grains + m.pages[d.win_group] * d.win_grains
        ) * GRAIN_BYTES
        timeout = self._timeout(lender, m.nbytes)
        m.deadline = now + timeout
        lender["inflight_bytes"] += m.nbytes
        for h in m.hosts:  # pinned until the answer: the unit is not evictable meanwhile (I3)
            d._read(h)
        for g, n in m.pages.items():
            lender["asked"][g] = lender["asked"].get(g, 0) + n
        lender["moves"] += 1
        self.moves[m.task] = m
        self.moving_units[u.uid] = m.task
        d._send(
            peer,
            {
                "op": "victim_move",
                "task": m.task,
                "version": d._v,
                "objects": objs,
                "timeout_s": timeout,
            },
        )
        d._count("victim_moves")
        d._count("victim_move_pages", sum(m.pages.values()))

    def _timeout(self, lender: dict, nbytes: int) -> float:
        """A new move's deadline after now (OPTIONS): the moves in flight to this lender go first."""
        cfg = self.d.cfg
        rate = float(cfg["victim_timeout_gibps"]) * (1 << 30)
        step_s, step_bytes = float(lender.get("step_s") or 0.0), int(lender.get("step_bytes") or 0)
        if step_s > 0 and step_bytes > 0:
            rate = min(rate, step_bytes / step_s)
        return (
            float(cfg["victim_timeout_s"])
            + (lender["inflight_bytes"] + nbytes) / rate
            + step_s * (lender["moves"] + 1)
        )

    def _end_move(self, m: _Move) -> None:
        self.moves.pop(m.task, None)
        self.moving_units.pop(m.uid, None)
        lender = self.lenders.get(m.peer)
        if lender is not None:
            lender["moves"] = max(0, lender["moves"] - 1)
            lender["inflight_bytes"] = max(0, lender["inflight_bytes"] - m.nbytes)
        for h in m.hosts:
            self.d._unread(h)

    def tick(self, now: float) -> None:
        for m in [m for m in self.moves.values() if now >= m.deadline]:
            self.d._count("victim_move_timeouts")
            self._end_move(m)  # a late landed for it frees its tags (on_landed: unknown task)
        self.plan(now)

    # ---- the lender's answers ----

    def on_landed(self, peer: str, msg: dict) -> None:
        d = self.d
        m = self.moves.get(int(msg.get("task", -1)))
        tags_back = []
        answered = {o.get("key"): o for o in (msg.get("objects") or [])}
        if m is None or m.peer != peer:  # timed out (or unknown): give whatever it lent back
            for o in answered.values():
                tags_back += [int(t[2]) for t in o.get("slots") or []]
            self._free(peer, tags_back)
            d._count("victim_landed_late")
            return
        self._end_move(m)
        if not msg.get("ok"):
            d._count("victim_move_refused")
            for o in answered.values():
                tags_back += [int(t[2]) for t in o.get("slots") or []]
            self._free(peer, tags_back)
            return
        u = d.units.get(m.uid)
        current = []
        for kind, key, version, pages in m.objects:
            row = (
                d.segs.get(key)
                if kind == "seg"
                else (u.win if u is not None and u.win.key == key else None)
            )
            o = answered.get(key.hex())
            size = (
                None if row is None else (row.n if kind == "seg" else row.pages)
            )  # now: a split cut it since
            ok = (
                row is not None
                and u is not None
                and u.live
                and row.version == version
                and o is not None
                and len(o.get("slots") or []) == pages == size
                and row.state == OWNED
                and row.host is not None
            )
            current.append((kind, key, row, o, ok))
        if not all(
            c[4] for c in current
        ):  # the unit changed under the move: keep the host, give the pages back
            for _, _, _, o, _ in current:
                if o is not None:
                    tags_back += [int(t[2]) for t in o.get("slots") or []]
            self._free(peer, tags_back)
            d._count("victim_landed_stale")
            return
        for kind, key, row, o, _ in current:
            slots = [(int(t[0]), int(t[1]), int(t[2])) for t in o["slots"]]
            group = d.fa_group if kind == "seg" else d.win_group
            vr = VictimRow(key, kind, peer, group, slots, row, born=d.clock())
            vr.first_gens = [
                self.seen_gens.setdefault((peer, group, sl), gen) for sl, gen, _ in slots
            ]
            self.rows[key] = vr
            lender = self.lenders.get(peer)
            if lender is not None:
                lender["lent"][group] = lender["lent"].get(group, 0) + len(slots)
                lender["keys"].add(key)
            for _, _, tag in slots:
                self.by_tag[(peer, tag)] = vr
            h = row.host
            row.host = None
            if kind == "seg":
                row.owner = VICTIM
            d._bump(row)
            d._let_go(h)
        d._count("victim_units_in")
        d._count("victim_pages_in", sum(len(o["slots"]) for _, _, _, o, _ in current))

    def units_of(self, row: VictimRow) -> set:
        """The uids of the live units that use `row`: a segment's every unit, a window's own."""
        d = self.d
        if row.kind == "seg":
            s = d.segs.get(row.key)
            return {
                uid
                for uid in (s.units if s is not None else ())
                if uid in d.units and d.units[uid].live
            }
        u = d.by_end.get(row.key)
        return {u.uid} if u is not None and u.live and u.win.key == row.key else set()

    def on_lost(self, peer: str, msg: dict) -> None:
        d = self.d
        uids = set()
        lender = self.lenders.get(peer)
        for t in msg.get("tags") or []:
            row = self.by_tag.pop((peer, int(t)), None)
            if row is None or row.peer != peer:
                continue
            if lender is not None:  # taken back: no longer lent, whatever becomes of its row
                lender["lent"][row.group] = lender["lent"].get(row.group, 0) - 1
            if not row.dropped and self.rows.get(row.key) is row:
                self._ended(row, "taken_back")
                uids |= self.units_of(row)
        for uid in uids:
            u = d.units.get(uid)
            if u is not None and u.live:
                d._void(u, "victim_lost")
                d._count("victim_units_lost")

    # ---- rows leaving the tables ----

    def held(self, key: bytes) -> Optional[VictimRow]:
        return self.rows.get(key)

    def drop(self, obj) -> None:
        """`obj` (a segment or window) leaves the directory's tables (`_drop_seg` / `_drop_win`: superseded, voided,
        lost with its request...): the row holding it -- that object, not another with its key (a duplicate request's
        own window) -- gives its pages back to the lender, once no open grant reads them (as a host copy's grains wait
        for their readers, `_let_go`); until then they stay lent, counted in the lender's room and cap."""
        key = obj.key
        row = self.rows.get(key)
        if row is None or row.obj is not obj:
            return
        del self.rows[key]
        lender = self.lenders.get(row.peer)
        if lender is not None:
            lender["keys"].discard(key)
        if row.readers > 0 and "I55" not in self.d.ablate:
            row.dropped = True
            self.draining.append(row)
            self.d._count("victim_drop_deferred")
            return
        self._release(row)

    def _release(self, row: VictimRow) -> None:
        """A row out of the tables and unread: the pages it still holds go back (victim_free); the lender's lent count
        drops by them (a tag it took back meanwhile was dropped from the count when reported lost)."""
        tags = []
        for _, _, tag in row.slots:
            if self.by_tag.get((row.peer, tag)) is row:
                del self.by_tag[(row.peer, tag)]
                tags.append(tag)
        lender = self.lenders.get(row.peer)
        if lender is not None:
            lender["lent"][row.group] = lender["lent"].get(row.group, 0) - len(tags)
        if tags:
            self._ended(row, "given_back")
        self._free(row.peer, tags)

    def _ended(self, row: VictimRow, how: str) -> None:
        if not row.gone:
            row.gone = True
            self.ended.append((self.d.clock() - row.born, row.read, how))

    def split(self, s, t, k: int) -> None:
        """`Directory._split` cut the victim segment `s` after its first `k` blocks into `t`: the tail's pages go
        with `t`."""
        row = self.rows.get(s.key)
        if row is None:
            return
        tail = VictimRow(t.key, "seg", row.peer, row.group, row.slots[k:], t, born=row.born)
        tail.read = row.read
        tail.first_gens = row.first_gens[k:] if row.first_gens is not None else None
        tail.readers = (
            row.readers
        )  # every grant reading the row reads both halves (Directory._split lists them)
        row.slots = row.slots[:k]
        if row.first_gens is not None:
            row.first_gens = row.first_gens[:k]
        self.rows[t.key] = tail
        lender = self.lenders.get(row.peer)
        if lender is not None:
            lender["keys"].add(t.key)
        for _, _, tag in tail.slots:
            self.by_tag[(row.peer, tag)] = tail
        for g in self.d.grants.values():  # a grant reading the row reads both halves
            if any(r is row for r in g.victim_rows):
                g.victim_rows.append(tail)

    def split_host(self, h1, h2) -> None:
        """`Directory._split` cut a host copy a move pins into `h1` and `h2` (h2 got the pin with the reader count):
        the move lets go of both when it ends."""
        for m in self.moves.values():
            if any(h is h1 for h in m.hosts):
                m.hosts.append(h2)

    def _free(self, peer: str, tags: List[int]) -> None:
        if tags and peer in self.lenders:
            self.d._send(peer, {"op": "victim_free", "tags": tags})
            self.d._count("victim_pages_freed", len(tags))

    def peer_gone(self, peer: str) -> None:
        d = self.d
        lender = self.lenders.pop(peer, None)
        if lender is None:
            return
        for m in [m for m in self.moves.values() if m.peer == peer]:
            self._end_move(m)
        uids = set().union(*[self.units_of(r) for r in self.rows.values() if r.peer == peer])
        for uid in uids:
            u = d.units.get(uid)
            if u is not None and u.live:
                d._void(u, "victim_lost")
        for k in [k for k, r in self.rows.items() if r.peer == peer]:
            self.rows.pop(k, None)
        self.draining = [r for r in self.draining if r.peer != peer]  # its pages went with it
        for k in [k for k in self.by_tag if k[0] == peer]:
            del self.by_tag[k]
        d._announce(
            "victim_sources", {f"{lender['instance']}/{lender['rank']}": None}, "", ("mover",)
        )

    # ---- reads ----

    def readable(self, key: bytes) -> bool:
        row = self.rows.get(key)
        return row is not None and row.peer in self.lenders

    def where(self, key: bytes) -> str:
        row = self.rows.get(key)
        return self.lenders.get(row.peer, {}).get("machine", "") if row is not None else ""

    def _slots(self, row: VictimRow) -> List[List[int]]:
        if "I28" in self.d.ablate and row.first_gens is not None:
            return [[sl, g0] for (sl, _, _), g0 in zip(row.slots, row.first_gens)]
        return [[sl, gen] for sl, gen, _ in row.slots]

    def seg_read(self, s, rows: list, g) -> None:
        """`s` read from its lender's lent pages by grant `g` (a reader of the row until its load_done): consecutive
        segments of one lender go in one victim_reads row."""
        row = self.rows[s.key]
        row.readers += 1
        row.read = True
        g.victim_rows.append(row)
        x = self.lenders[row.peer]
        last = rows[-1] if rows else None
        if (
            last is not None
            and last[2:4] == [x["instance"], x["rank"]]
            and last[0] + last[1] == s.start
        ):
            last[1] += s.n
            last[4] += self._slots(row)
        else:
            rows.append([s.start, s.n, x["instance"], x["rank"], self._slots(row)])
        self.d._count("victim_read_blocks", s.n)

    def win_read(self, end: int, w, g) -> list:
        row = self.rows[w.key]
        row.readers += 1
        row.read = True
        g.victim_rows.append(row)
        x = self.lenders[row.peer]
        self.d._count("victim_read_windows")
        return [end, x["instance"], x["rank"], self._slots(row)]

    # ---- accounting and checks ----

    def unique_bytes(self) -> Dict[str, int]:
        d, out = self.d, {}
        for row in self.rows.values():
            x = self.lenders.get(row.peer, {})
            key = f"victim:{x.get('instance')}/{x.get('rank')}"
            per = d.fa_page_bytes if row.kind == "seg" else d.win_grains * GRAIN_BYTES
            out[key] = out.get(key, 0) + len(row.slots) * per
        return out

    def check(self) -> List[str]:
        """Violations of the book's own invariants (the directory's check_invariants raises on any)."""
        d, bad = self.d, []
        readers: Dict[int, int] = {}
        for g in d.grants.values():
            for r in getattr(g, "victim_rows", None) or ():
                readers[id(r)] = readers.get(id(r), 0) + 1
        for row in list(self.rows.values()) + self.draining:
            if row.readers != readers.get(id(row), 0):
                bad.append(
                    f"victim row {row.key.hex()[:12]}: {row.readers} readers, {readers.get(id(row), 0)} open "
                    "grants read it"
                )
        for row in self.draining:
            if not row.dropped or row.readers <= 0 or self.rows.get(row.key) is row:
                bad.append(
                    f"victim row {row.key.hex()[:12]} draining without a reader, or still in the tables"
                )
        for key, row in self.rows.items():
            if row.kind == "seg":
                obj = d.segs.get(key)
                if obj is None or obj.owner != VICTIM or obj.host is not None:
                    bad.append(f"victim row {key.hex()[:12]} without a VICTIM segment")
                elif not self.units_of(row):
                    bad.append(f"victim segment {key.hex()[:12]} that no live unit uses")
                elif len(row.slots) != obj.n:
                    bad.append(
                        f"victim segment {key.hex()[:12]}: {len(row.slots)} slots for {obj.n} blocks"
                    )
            else:
                u = d.by_end.get(key)
                if (
                    u is None
                    or not u.live
                    or u.win.key != key
                    or u.win.host is not None
                    or u.win.state != OWNED
                ):
                    bad.append(f"victim window {key.hex()[:12]} not a live unit's held window")
                elif len(row.slots) != u.win.pages:
                    bad.append(
                        f"victim window {key.hex()[:12]}: {len(row.slots)} slots for {u.win.pages} pages"
                    )
        for s in d.segs.values():
            if s.owner == VICTIM and s.key not in self.rows:
                bad.append(f"VICTIM segment {s.key.hex()[:12]} without a row")
        for p, x in self.lenders.items():
            if "I27" not in d.ablate:
                for g, n in x["asked"].items():
                    if n > x["offer"].get(g, 0) + x["credit"].get(g, 0):
                        bad.append(
                            f"lender {p} asked {n} pages of group {g} over its offer {x['offer'].get(g, 0)} "
                            f"and what was given back since ({x['credit'].get(g, 0)})"
                        )
            lent = {}
            for key in x["keys"]:
                row = self.rows.get(key)
                if row is None or row.peer != p:
                    bad.append(f"lender {p} lists victim row {key.hex()[:12]} it does not hold")
            for row in [r for r in self.rows.values() if r.peer == p] + [
                r for r in self.draining if r.peer == p
            ]:
                held = sum(1 for _, _, tag in row.slots if self.by_tag.get((p, tag)) is row)
                lent[row.group] = lent.get(row.group, 0) + held
            if {g: n for g, n in lent.items() if n} != {g: n for g, n in x["lent"].items() if n}:
                bad.append(f"lender {p} lent count {x['lent']} != its rows' {lent}")
        for m in self.moves.values():
            for h in m.hosts:
                if h.readers <= 0:
                    bad.append(f"victim move {m.task}: a host copy not pinned")
        return bad

    def stats(self) -> dict:
        ages = sorted(a for a, _, _ in self.ended)
        q = (
            (lambda f: round(ages[min(len(ages) - 1, int(f * (len(ages) - 1) + 0.5))], 3))
            if ages
            else (lambda f: None)
        )
        return {
            "lenders": len(self.lenders),
            "rows": len(self.rows),
            "moves": len(self.moves),
            "pages": sum(len(r.slots) for r in self.rows.values()),
            "offers": {p: x["offer"] for p, x in self.lenders.items()},
            # rows that ended (the last 4096): how long they lived in lent pages, and how many a bind read first
            "ended": {
                "n": len(self.ended),
                "age_s_p10": q(0.1),
                "age_s_p50": q(0.5),
                "age_s_p90": q(0.9),
                "read": sum(1 for _, rd, _ in self.ended if rd),
                "taken_back": sum(1 for _, _, how in self.ended if how == "taken_back"),
            },
        }


__all__ = [
    "VICTIM_ENV",
    "OPTIONS",
    "INVARIANTS",
    "VictimBook",
    "VictimRow",
    "read_usable",
    "HOST",
    "LANDING",
    "OWNED",
    "VICTIM",
]
