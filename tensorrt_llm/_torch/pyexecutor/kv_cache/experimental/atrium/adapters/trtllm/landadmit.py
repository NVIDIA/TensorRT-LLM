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
"""A ctx rank's landing admission past the budget's fit (``ctxdemand._land_fits``): what the rank measures to
forecast with, the rank-balance order and EASY backfill past an aged landing that does not fit. Mixed into
``AtriumRank``. Each switch is off by default; with every one off nothing here decides anything.

What the rank measures (causal: its own past passes and requests, no message from another rank):
- the prefill rate, tokens per wall second: the tokens its context chunks computed over the wall time of the passes
  that computed them (a pass that computed nothing -- idle pacing, a spin -- adds neither), an EWMA over windows of a
  second of such wall time (``_land_rate``). With TRTLLM_ATRIUM_LAND_WALL_HORIZON=1 the FREE reports' claim horizon
  reads it (``ctxdemand._horizon_tokens``): a pass count over the pass interval reached every admitted prompt once
  idle passes drove the interval to about 0;
- with BACKFILL, the hold time: an EWMA of a request's prefill end to the engine's release of its cache (its pages
  rest here then, where a claim has the directory demote them), and the landing rate: an EWMA of a landing's bytes
  over its start to ready.

TRTLLM_ATRIUM_LAND_BALANCE=1 (rank balance). The ranks of an attention-DP server step in lockstep, and a rank that
runs short stalls its share of every step: most of that imbalance was a rank whose next request waited for its
landing. When this rank would run short in its next step -- what is schedulable here (the started prompts' rest, the
ready requests' prompts less a landed prefix, none the page budget refuses: ``_starving``) fits in one step's tokens
-- the landings of the requests the engine bound here go smallest first (the first to land unblocks the rank) instead
of shortest prefill first. A landing aged past land_aged_s keeps its place: the aged ones go first, oldest first, and
one that does not fit holds back everything behind it (promoting small landings past an aged one delayed the largest
prefixes); with BACKFILL a landing passes it only as a backfill.

TRTLLM_ATRIUM_LAND_BACKFILL=1 (EASY backfill). The aged landing H that does not fit held back every landing behind it,
whatever room the rank had: a reservation of all the free pages in space. It is one in time instead: H's shadow time
t_H is the earliest time the free pages and the forecast releases cover what the budget wants for it (its prefix and
prefill, what the admitted requests owe, the slack and the margin, as ``_land_fits`` counts; and the fill bound). The
releases forecast, in FA bytes:
- the pages held here at rest: after a demotion (the claim horizon, as the FREE reports' demand; H's claim is what has
  the directory demote them);
- each admitted request's prompt pages: once its prefill is done -- the work admitted here in order (started ones
  first, then by readiness, none the page budget refuses), at the measured prefill rate -- then the hold time and a
  demotion; a finished prefill's at its prefill end plus the hold time and a demotion.
A younger landing x starts if it fits the budget now, takes none of H's window pages, does not delay the prefills
whose releases t_H counts on (it lands after they are done, or its prefill fits the compute t_H leaves spare after
them), and either (a) its pages come back before t_H (its landing at the landing rate, its prefill -- the scheduler
runs a short prompt first -- the hold time, a demotion) or (b) its prefix and prefill fit the pages spare at t_H (the
forecast room less H's). Otherwise it waits. No backfill before the rank measured a busy second and a hold time,
while H waits for the window pool, when no forecast release lets H fit, or once H waited land_backfill_bound_s in the
queue (it holds the queue as before; land_queue_s stays its timeout). The forecast is made anew at every look; H's
first one is kept, and when H starts the counters say whether it started later than that (``land_backfill_head_late``,
by how much ``land_backfill_late_ms``) or earlier, and how many landings passed it.
While H holds its reservation, the engine's page budget does not see H's own pages (its prefix and prefill) among the
pages atrium offers it (``reclaimable_pages``: held at rest, lent), so it admits no new first chunk on them; the
requests admitted here before H keep their room. Pages free in the KV cache manager stay the engine's.

TRTLLM_ATRIUM_LAND_RECLAIMABLE=1 (reclaimable snapshots). A superseded window snapshot (a newer one further along its
chain serves its resumes) is the cheapest unit to reclaim, yet its pages kept landings out of the window budget until
a claim's round trip had the directory drop it. The rank declares ``snap_offer``: the directory offers it its
superseded snapshots nothing reads (core/snapoffer.py; ORDERS "snap_offer"), whose window pages then count as free at
the landing admission (``_land_snap_room``; in the FA budget too where the window pages share its pool group). A
landing admitted on them drops as many of them as its receive cache lacks before its slots are claimed
(``_land_snap_take``): out of the snapshot records, their pages back to the manager, tombstones until the directory
knows (``localreclaim`` lost_win, reported with a barrier as the local reclaim's drops). A snapshot with a reader is
never counted: the directory offers none a plan leases or a move reads, never moves an offered one, and a plan that
reads an offered one asks the rank first (ORDERS "unoffer" "win": it leaves the offer, ``_snap_unoffer``).

TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED=1 (offered pool units). With ctx_hold the directory offers this rank the pool units
resting in its GPU that it would rather drop than make room for at a full target (``Directory.offer``, ORDERS "offer",
``localreclaim``): its pool thread drops them when the free pages fall below the demand, its executor on a deficit. A
landing admitted on their pages went the long way round: its receive cache found them still lent, it claimed, the
claim's demand reached the pool thread's next round, and only then were they free, while the landing held its place
in the budget. The budget counts them already: every page lent to a pool unit here counts as free in its FA budget
(``ctxdemand._land_state``), offered or not, so the switch counts none of them again. It changes the start: a landing
whose receive cache would lack pages (the engine's free pages at the look, less what the landings started before it
in the look take) drops as many pages of offered units as it lacks, in the offer's order
(lowest value first; a unit larger than the rest loses only its last pages, at least the drop minimum), on the thread
that admits it, before its slots are claimed (``_land_offer_take``), through the executor's local-drop path
(``LocalReclaim._drop_lent``: out of the offer and of the lent pages, tombstones, reported with a barrier; the pages
back to the manager). Only units whose pages are all lent and that no move of this rank reads are taken; a unit a read
secured first (ORDERS "unoffer") is out of the offer, so it is neither counted nor dropped. What the offer does not
cover, the landing claims as before. While an aged landing holds a BACKFILL reservation, the offered pages of its
prefix and prefill are kept for it (the pages its reservation hides from the engine's page budget): a backfill starts
only if its receive cache fits the engine's free pages and the offered pages beyond the head's, and takes none of the
head's (``_land_offer_keeps``); one that would claim waits instead, since its claim would have the pool thread drop the
head's pages for it.
"""

import math
import os
import time
from typing import Optional

import numpy as np

from ...service import protocol as P

from .rankstate import CtxReq

#: the prefill rate before a busy second was measured: one chunk per this many seconds
PRIOR_PASS_S = 0.25
#: the EWMAs' weight of a new sample, and the busy wall time a rate sample spans (s)
ALPHA = 0.25
RATE_WINDOW_S = 1.0
#: BACKFILL's one-time counts per head (CtxReq.bf_seen)
_SEEN = {"forecast": 1, "bound": 2, "unfit": 4, "window": 8, "unforecast": 16}


class LandAdmit:
    """The landing admission's measurements, balance and backfill of ``AtriumRank`` (a mixin: its state is the
    rank's)."""

    def _land_admit_init(self, cfg) -> None:
        """The landing admission's switches (each engages as ``caps.SWITCHES`` says) and measurements."""
        caps = cfg.caps

        def on(name: str) -> bool:
            return os.environ.get(name, "0") == "1"

        # the claim horizon at the prefill rate on wall time (ctxdemand._horizon_tokens)
        self.land_wall_horizon = on("TRTLLM_ATRIUM_LAND_WALL_HORIZON") and (caps is None or caps.lands)
        # what admitted requests owe the landing budget: within the claim horizon only (ctxdemand._land_owed)
        self.land_owed_horizon = on("TRTLLM_ATRIUM_LAND_OWED_HORIZON") and (caps is None or caps.lands)
        self.land_balance = on("TRTLLM_ATRIUM_LAND_BALANCE") and (caps is None or caps.balances_landings)
        self.land_backfill = on("TRTLLM_ATRIUM_LAND_BACKFILL") and (caps is None or (caps.lands
                                                                                     and caps.pool_thread_pages))
        self.land_backfill_bound_s = float(os.environ.get("TRTLLM_ATRIUM_LAND_BACKFILL_BOUND_S", "6"))
        self.land_reclaimable = on("TRTLLM_ATRIUM_LAND_RECLAIMABLE") and (caps is None or (caps.lands
                                                                                           and caps.pool_thread_pages))
        #: RECLAIMABLE: the snapshots the directory offered here, {id(record): (record, window slots)}, oldest use first
        self._snap_offered: dict = {}
        self.land_reclaim_offered = on("TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED") and (caps is None or (
            caps.lands and caps.pool_thread_pages))
        self._la_offer_pages = 0  # RECLAIM_OFFERED: offered pages a landing could drop, at the last look that counted
        self._la_tok = 0  # (executor) tokens the context chunks computed since the last scheduler pass
        self._la_acc = [0.0, 0.0]  # (executor) tokens and busy wall seconds of the current rate window
        self._la_rate = 0.0  # prefill tokens per wall second (EWMA; 0: none measured)
        self._la_hold: Optional[float] = None  # prefill end -> the engine's release (EWMA s; None: none measured)
        self._la_land_bps = 0.0  # a landing's bytes per second, start to ready (EWMA; 0: none measured)
        self._la_short = False  # BALANCE: the landing order's last look found the rank short
        #: BACKFILL: pages of the engine's offered room left out while an aged head holds its reservation
        self._land_hide = 0

    # ------------------------------------------------------------------------------ measurements
    def _land_rate(self, dt: float) -> None:
        """(executor, after every scheduler pass, ``dt`` after the last one) The prefill rate on wall time: a pass that
        computed tokens adds them and its wall time; a busy second of them is one sample of the EWMA."""
        tok, self._la_tok = self._la_tok, 0
        if tok <= 0 or not 0.0 < dt < 5.0:
            return
        acc = self._la_acc
        acc[0] += tok
        acc[1] += dt
        if acc[1] >= RATE_WINDOW_S:
            r = acc[0] / acc[1]
            self._la_rate = r if self._la_rate <= 0 else self._la_rate + ALPHA * (r - self._la_rate)
            acc[0] = acc[1] = 0.0

    def _tok_rate(self) -> float:
        """Prefill tokens per wall second this rank computes while it has work (the prior before a busy second)."""
        return self._la_rate or self.chunk_tokens / PRIOR_PASS_S

    def _land_hold_note(self, dt: float) -> None:
        """(executor, BACKFILL) A request's cache went back ``dt`` after its prefill ended."""
        if dt >= 0.0:
            h = self._la_hold
            self._la_hold = dt if h is None else h + ALPHA * (dt - h)

    def _land_note(self, st: CtxReq) -> None:
        """(BACKFILL) Landing st is ready: its bytes over its start to ready join the landing rate."""
        dt = st.ready_t - st.land_t
        if st.land_need > 0 and dt > 0.0:
            r = st.land_need / dt
            self._la_land_bps = r if self._la_land_bps <= 0 else self._la_land_bps + ALPHA * (r - self._la_land_bps)

    # ------------------------------------------------------------------------------ balance
    def _land_short(self, now: float) -> bool:
        """BALANCE: this rank would run short in its next step: what is schedulable here fits in one step's tokens."""
        starving = {id(st) for st in self._starving(now)}
        with self._cv:
            sts = [st for st in self._ctx.values() if not st.prefill_sent and not st.freed]
        tok = 0
        for st in sts:
            if st.started:
                tok += max(0, st.prompt_len - st.pos_done)
            elif st.state == "ready" and id(st) not in starving:
                tok += max(0, st.prompt_len - (st.q * self.tpb if st.rs is not None else 0))
        return tok <= self.chunk_tokens

    def _land_key(self, now: float):
        """The landing queue's order key (see land_aged_s): aged ones first, oldest first; then, while BALANCE finds
        the rank short, the landings of requests bound here smallest first, else shortest prefill first; staged
        landings after the active ones."""
        short = self._la_short = self.land_balance and self._land_short(now)

        def key(x):
            st = x[0]
            if now - st.t0 > self.land_aged_s:
                return (st.staged, False, st.t0, 0.0)
            if short and not st.staged:
                return (False, True, float(st.land_need), self._owed(st))
            return (st.staged, True, self._owed(st), 0.0)
        return key

    # ------------------------------------------------------------------------------ backfill
    def _land_once(self, st: CtxReq, what: str, counter: str) -> None:
        bit = _SEEN[what]
        if not st.bf_seen & bit:
            st.bf_seen |= bit
            self.counters[counter] += 1

    def _land_tokens(self, st: CtxReq) -> Optional[int]:
        """The prompt tokens admitted request st still computes here (None: not schedulable yet)."""
        if st.started:
            return max(0, st.prompt_len - st.pos_done)
        if st.rs is not None:
            return max(0, st.prompt_len - st.q * self.tpb)
        if st.state == "asked" and st.planned and st.land_need:  # (a landing waiting for receive slots)
            return max(0, st.prompt_len - st.land_need // self.be.page_bytes(self.fa_lg) * self.tpb)
        if st.state == "ready":
            return st.prompt_len
        return None

    def _land_reserve(self, b: dict, h: CtxReq, now: float) -> Optional[dict]:
        """BACKFILL: the reservation of h, the aged landing that does not fit (its shadow, ``_land_shadow``), or None:
        h waited past the bound, waits for the window pool, nothing is measured yet or no forecast release lets it
        fit (each counted once per head). Its first forecast is kept (CtxReq.bf_t)."""
        if now - h.queued_t > self.land_backfill_bound_s:
            self._land_once(h, "bound", "land_backfill_head_bound")
            return None
        if b["win"] is not None and b["win"] < self._land_win_bytes(h):
            self._land_once(h, "window", "land_backfill_head_window")
            return None
        if self._la_rate <= 0 or self._la_hold is None:
            self._land_once(h, "unforecast", "land_backfill_unforecast")
            return None
        res = self._land_shadow(b, h, now)
        if res is None:
            self._land_once(h, "unfit", "land_backfill_head_unfit")
            return None
        if not h.bf_t:
            h.bf_t = res["t"]
        self._land_once(h, "forecast", "land_backfill_heads")
        if "fa_free" in b:
            b["res"] = res  # (RECLAIM_OFFERED: the landings started behind it keep its offered pages)
        return res

    def _land_shadow(self, b: dict, h: CtxReq, now: float) -> Optional[dict]:
        """BACKFILL: h's shadow (see the module): {"t": t_H, "extra": FA bytes spare at t_H, "done": when the last
        prefill whose release t_H counts on is done (None: it counts on none), "spare": prefill tokens a backfill may
        run before that without moving t_H, "head": h, and the forecast's rates}; None when no forecast release lets h
        fit."""
        rate, hold = self._la_rate, self._la_hold
        page = self.be.page_bytes(self.fa_lg)
        ptok = page / self.tpb
        cap = b["cap"]
        slack = (0 if self.engine_held_hook else max(b["pmax"], h.land_need)) + self._chunk_bytes()
        req = h.land_need + self._owed(h) + slack + self.land_margin * cap
        floor = (1.0 - self.land_hw) * cap
        demote = self.ctx_demand_s or 2.0 * self.cfg.free_report_s
        events = []  # (release time, FA bytes, when its prefill is done: None for pages computed already)
        if self._held_blocks > 0:
            events.append((now + demote, float(int(self._held_blocks) * page), None))
        starving = {id(st) for st in self._starving(now)}
        with self._cv:
            sts = list(self._ctx_by_ref.values())
        work = []
        for st in sts:
            if st.freed or st.staged or st.state == "queued" or id(st) in starving:
                continue
            pages = float(-(-st.prompt_len // self.tpb) * page)
            if st.prefill_sent:  # (its cache waits for the engine's release)
                events.append((max(now, (st.pf_t or now) + hold) + demote, pages, None))
                continue
            tok = self._land_tokens(st)
            if tok is not None:
                work.append((not st.started, st.ready_t or st.t0, tok, pages))
        work.sort(key=lambda w: (w[0], w[1]))
        total = 0
        for _, _, tok, pages in work:
            total += tok
            events.append((now + total / rate + hold + demote, pages, now + total / rate))
        events.sort(key=lambda e: e[0])
        room, rel, done = b["free"] - b["owed"], 0.0, None
        for t, nb, tc in events:
            room += nb
            rel += nb
            if tc is not None:
                done = tc if done is None else max(done, tc)
            free = b["free"] + rel - min(rate * (t - now), total) * ptok
            if room >= req and free >= floor:
                spare = math.inf if done is None else rate * max(0.0, t - hold - demote - done)
                return {"t": t, "extra": min(room - req, free - floor), "done": done, "spare": spare, "rate": rate,
                        "hold": hold, "demote": demote, "head": h}
        return None

    def _land_backfill(self, b: dict, res: dict, x: CtxReq, now: float) -> bool:
        """BACKFILL: whether landing x, behind the reserved head, starts now (see the module): it fits the budget, keeps
        the head's window pages, its prefill fits the compute spare before the prefills the head's shadow counts on
        are done (unless it lands after them), and (a) its pages come back before the shadow time or (b) its prefix and
        prefill fit the pages spare then. Taken from the reservation's spare pages and compute when it starts."""
        h = res["head"]
        if not self._land_fits(b, x):
            return False
        if b["win"] is not None and b["win"] - self._land_win_bytes(x) < self._land_win_bytes(h):
            return False
        owed = self._owed(x)
        tok = owed * self.tpb / self.be.page_bytes(self.fa_lg)
        ready = now + (x.land_need / self._la_land_bps if self._la_land_bps > 0 else 0.0)
        early = res["done"] is not None and ready < res["done"]  # (its prefill could run before them)
        if early and tok > res["spare"]:
            return False
        how = None
        if self._la_land_bps > 0 and ready + tok / res["rate"] + res["hold"] + res["demote"] <= res["t"]:
            how = "a"
        elif x.land_need + owed <= res["extra"]:
            how = "b"
        if how is None or not self._land_offer_keeps(b, res, x):
            return False
        if how == "b":
            res["extra"] -= x.land_need + owed
        if early:
            res["spare"] -= tok
        h.bf_n += 1
        self.counters[f"land_backfills_{how}"] += 1
        return True

    def _land_hide_pages(self, b: dict, res: Optional[dict]) -> int:
        """BACKFILL: the pages of the engine's offered room (held at rest, lent) its page budget does not see while the
        head of `res` holds its reservation: the head's prefix and prefill, at most what leaves the requests admitted
        here before it their room (0 without a reservation)."""
        if res is None:
            return 0
        h = res["head"]
        page = self.be.page_bytes(self.fa_lg)
        with self._cv:
            before = sum(self._owed(st) for st in self._ctx.values()
                         if st.t0 <= h.t0 and st is not h and not st.prefill_sent and not st.freed)
        own = math.ceil((h.land_need + self._owed(h)) / page)
        offered = int(self._held_blocks) + len(self._fa_lent)
        room = int((b["free"] - len(self._fa_lent) * page + offered * page - before) // page)
        return max(0, min(own, offered, room))

    def _land_head_started(self, st: CtxReq, now: float) -> None:
        """BACKFILL: a head that held a reservation starts (or gives up): its start against its first forecast."""
        err = now - st.bf_t
        if err > 0.0:
            self.counters["land_backfill_head_late"] += 1
            self.lat["land_backfill_late_ms"].add(err * 1e3)
        else:
            self.lat["land_backfill_early_ms"].add(-err * 1e3)
        self.lat["land_backfill_per_head"].add(float(st.bf_n))
        st.bf_t = 0.0

    # ------------------------------------------------------------------------------ reclaimable snapshots
    def _snap_offer_msg(self, m: dict) -> None:
        """RECLAIMABLE, ORDERS "snap_offer": the superseded snapshots here nothing reads, which this rank may drop on
        its own from now on (replaces the previous offer). A unit whose slots are not one snapshot held here (let go
        meanwhile) or are tombstones (dropped here, the offer predates the drop) is left out."""
        lens = np.asarray(P.unpack(m.get("lens")), np.int64).reshape(-1)
        slots = np.asarray(P.unpack(m.get("slots")), np.int64).reshape(-1)
        tomb = self.reclaim.tomb_win
        offer = {}
        ends = np.cumsum(lens)
        for k in range(lens.size):
            sl = slots[ends[k] - lens[k]:ends[k]]
            recs = {id(self._win_tags.get(int(s))) for s in sl.tolist()}
            rec = self._win_tags.get(int(sl[0])) if sl.size else None
            if rec is None or len(recs) != 1 or (tomb and tomb.has(sl).any()):
                self.counters["snap_offer_skipped"] += 1
                continue
            offer[id(rec)] = (rec, sl)
        self._snap_offered = offer
        self.counters["snap_offers"] += 1

    def _snap_unoffer(self, win) -> bool:
        """RECLAIMABLE, ORDERS "unoffer" "win": a plan will read these window slots: their snapshots leave the offer.
        True = every slot still holds its snapshot here (the read may start)."""
        sl = np.asarray(win, np.int64).reshape(-1)
        self._snap_forget(sl)
        tomb = self.reclaim.tomb_win
        ok = all(int(s) in self._win_tags for s in sl.tolist()) and not (tomb and tomb.has(sl).any())
        self.counters["snap_unoffers" if ok else "snap_unoffers_dropped"] += 1
        return ok

    def _snap_forget(self, slots) -> None:
        """The snapshots holding any of these window slots leave the offer (a read secured them, a drop took them)."""
        if not self._snap_offered:
            return
        gone = {int(s) for s in np.asarray(slots, np.int64).reshape(-1).tolist()}
        for key in [k for k, (rec, sl) in self._snap_offered.items() if gone.intersection(sl.tolist())]:
            del self._snap_offered[key]

    def _land_snap_pages(self) -> int:
        """RECLAIMABLE: window pages of the offered snapshots this rank may drop now (their copies done)."""
        n = 0
        for rec, sl in self._snap_offered.values():
            if rec[2] is None or self.be.peek(rec[2]):
                n += len(rec[0])
        return n

    def _land_snap_take(self, b: dict, st: CtxReq) -> None:
        """RECLAIMABLE: landing st starts on the offered snapshots' pages the budget counted (``_land_snap_room``): as
        many of them as the pages its receive cache claims lack (its window pages; its FA pages too where they share the
        window's pool group) go first, oldest offered first, before its slots are claimed: out of the snapshot records,
        tombstones until the directory knows (``localreclaim`` lost_win, reported with a barrier), their pages back to
        the manager. A snapshot whose copy has not ended is left."""
        wp = self.be.page_bytes(self.win_lg)
        lack = max(0.0, self._land_win_bytes(st) - b["win_real"]) / wp
        if b.get("fa_shared"):
            lack = max(lack, (st.land_need - b["free_real"]) / self.be.page_bytes(self.fa_lg))
        got = 0
        with self._hold_lock:  # (as the release queue lets window pages go)
            for key, (rec, sl) in list(self._snap_offered.items()):
                if got >= lack:
                    break
                if rec[2] is not None and not self.be.done(rec[2]):
                    continue
                del self._snap_offered[key]
                for s in sl.tolist():
                    self._win_tags.pop(int(s), None)
                self.reclaim.drop_win(sl)
                self._epoch_invalidate("reclaim")  # (TRTLLM_ATRIUM_EXPORT_EPOCH: a return the directory did not order)
                tags = rec[0]
                self._set_forget(tags)
                self.be.release_window(tags)
                got += len(tags)
                self.counters["land_snap_reclaims"] += 1
                self.counters["land_snap_reclaim_pages"] += len(tags)
        n = got * wp
        b["win_real"] += n
        b["snap"] -= got
        if b.get("fa_shared"):
            b["free_real"] += got * self.be.page_bytes(self.fa_lg)
            if "fa_free" in b:  # (RECLAIM_OFFERED: free in the FA pool group now)
                b["fa_free"] += got * self.be.page_bytes(self.fa_lg)

    def _land_snap_room(self, b: dict) -> None:
        """RECLAIMABLE, ``_land_state``: the offered snapshots' window pages count as free in the window budget, and in
        the FA budget where the window pages share the FA pool group (a page given back there is an FA page too);
        ``win_real`` / ``free_real``: the budget without them, as the receive cache would find the pages."""
        b["win_real"], b["free_real"], b["snap"] = b["win"], b["free"], 0
        if not self._snap_offered or b["win"] is None:
            return
        n = self._land_snap_pages()
        if not n:
            return
        b["snap"] = n
        b["win"] += n * self.be.page_bytes(self.win_lg)
        pg = getattr(self.be, "pool_group_of", None)
        b["fa_shared"] = pg is not None and pg(self.win_lg) == pg(self.fa_lg)
        if b["fa_shared"]:
            b["free"] += n * self.be.page_bytes(self.fa_lg)

    # ------------------------------------------------------------------------------ offered pool units
    def _land_offer_room(self, b: dict, fa_free: float) -> None:
        """RECLAIM_OFFERED, ``_land_state``: the engine's free FA bytes (what a receive cache finds without a drop) and
        whether the window pages share the FA pool group. The offered units' pages are in b["free"] already (every lent
        page is) and are not added: they are counted apart, as the pages a landing may drop, once a look needs them."""
        pg = getattr(self.be, "pool_group_of", None)
        b["fa_free"], b["offer"], b["res"] = fa_free, None, None
        b["offer_shared"] = self.win_lg is not None and pg is not None and pg(self.win_lg) == pg(self.fa_lg)

    def _land_offer(self, b: dict) -> int:
        """RECLAIM_OFFERED: pages of the offered units a landing may drop now (``LocalReclaim.lent_offered``), counted
        once a look (less the drops since)."""
        if b["offer"] is None:
            b["offer"] = self._la_offer_pages = self.reclaim.lent_offered()
            self.lat["land_offer_room_pages"].add(float(b["offer"]))
        return b["offer"]

    def _land_offer_lack(self, b: dict, st: CtxReq) -> tuple:
        """RECLAIM_OFFERED: (pages landing st's receive cache takes from the FA pool group, of them what the engine's
        free pages lack)."""
        page = self.be.page_bytes(self.fa_lg)
        need = -(-int(st.land_need) // page)
        if b["offer_shared"]:
            need += -(-self._land_win_bytes(st) // self.be.page_bytes(self.win_lg))
        return need, need - int(b["fa_free"] // page)

    def _land_offer_most(self, b: dict, res: Optional[dict] = None) -> Optional[int]:
        """RECLAIM_OFFERED: the offered pages a landing starting now may drop: any (None), or, while an aged head holds
        a BACKFILL reservation (``res``, else this look's), those beyond its prefix and prefill (the head's own, as
        ``_land_hide_pages`` counts them, stay for it)."""
        res = res if res is not None else b.get("res")
        if res is None:
            return None
        h = res["head"]
        own = math.ceil((h.land_need + self._owed(h)) / self.be.page_bytes(self.fa_lg))
        return max(0, self._land_offer(b) - own)

    def _land_offer_keeps(self, b: dict, res: dict, x: CtxReq) -> bool:
        """BACKFILL with RECLAIM_OFFERED: backfill x starts only if its receive cache fits the engine's free pages and
        the offered pages beyond the reserved head's (no claim, and none of the head's pages); else it waits. True
        without RECLAIM_OFFERED."""
        if "fa_free" not in b:
            return True
        _, lack = self._land_offer_lack(b, x)
        if lack <= 0 or lack <= self._land_offer_most(b, res):
            return True
        self.counters["land_offer_kept"] += 1
        return False

    def _land_offer_take(self, b: dict, st: CtxReq) -> None:
        """RECLAIM_OFFERED: landing st starts (see the module): what its receive cache would lack of the engine's free
        pages goes from the offered units now, before its slots are claimed, and its pages count as taken for the rest
        of the look. A landing that lacked pages and that the budget fits only with the offered units' pages is counted
        (land_offer_only); one the offer did not cover claims the rest as before (land_offer_short)."""
        page = self.be.page_bytes(self.fa_lg)
        need, lack = self._land_offer_lack(b, st)
        if lack > 0:
            self.counters["land_offer_lacks"] += 1
            off = self._land_offer(b)
            if not self._land_fits(dict(b, free=b["free"] - off * page), st):
                self.counters["land_offer_only"] += 1
            most = self._land_offer_most(b)
            t0 = time.perf_counter()
            rc = self.reclaim
            with rc.lock:
                tags = rc._drop_lent(lack if most is None else min(lack, most), why="landing", most=most)
                units = rc.last_units
            if tags:
                self.be.release_pages(tags)
                self.lat["land_offer_drop_ms"].add((time.perf_counter() - t0) * 1e3)
                self.counters["drop_fa_lent"] += len(tags)
                self.counters["land_offer_takes"] += 1
                self.counters["land_offer_drop_units"] += units
                self.counters["land_offer_drop_pages"] += len(tags)
                b["fa_free"] += len(tags) * page
                b["offer"] = max(0, off - len(tags))
            if len(tags) < lack:
                self.counters["land_offer_short"] += 1
        b["fa_free"] = max(0.0, b["fa_free"] - need * page)

    def _land_caps(self, caps: dict) -> None:
        """The hello's facts: RECLAIMABLE declares that this rank takes the offer of its superseded snapshots."""
        if self.land_reclaimable:
            caps[P.CAP_SNAP_OFFER] = True

    def _land_admit_part(self) -> str:
        """For the stats line: the prefill rate on wall time; BALANCE's and BACKFILL's counts when on."""
        out = f" rate {self._la_rate / 1e3:.1f}k tok/s"
        c = self.counters
        if self.land_balance:
            out += f" balance {c['land_balance_starts']}"
        if self.land_backfill:
            def s(k):
                x = self.lat[k].summary() if k in self.lat else {"n": 0}
                return f"{x['p50']:.0f}/{x['max']:.0f}" if x["n"] else "-"
            hold = f"{self._la_hold:.2f}" if self._la_hold is not None else "-"
            out += (f" backfill {c['land_backfills_a']}+{c['land_backfills_b']} heads {c['land_backfill_heads']} late "
                    f"{c['land_backfill_head_late']} ({s('land_backfill_late_ms')} ms) early "
                    f"{s('land_backfill_early_ms')} ms bound {c['land_backfill_head_bound']} hold {hold} s hide "
                    f"{self._land_hide}")
        if self.land_reclaimable:
            out += (f" snaps offered {len(self._snap_offered)} reclaimed {c['land_snap_reclaims']} "
                    f"({c['land_snap_reclaim_pages']} pages)")
        if self.land_reclaim_offered:
            x = self.lat["land_offer_drop_ms"].summary() if "land_offer_drop_ms" in self.lat else {"n": 0}
            ms = f"{x['p50']:.2f}/{x['max']:.2f}" if x["n"] else "-"
            out += (f" offered {self._la_offer_pages} pages: takes {c['land_offer_takes']} "
                    f"({c['land_offer_drop_units']} units, {c['land_offer_drop_pages']} pages, {ms} ms) of "
                    f"{c['land_offer_lacks']} lacking, only {c['land_offer_only']} short {c['land_offer_short']} kept "
                    f"{c['land_offer_kept']}")
        return out
