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
"""A ctx rank's pool demand: what its admitted requests will still allocate here (the FREE reports' claims and
their cap), the landing budget and the queue of landings waiting for it, and the census of what the pool holds (the
stats line's ``kv`` field). Mixed into ``AtriumRank``.
"""

import collections
import math
import time
from typing import Dict, Optional

from ...service import protocol as P

from .rankstate import CtxReq


class CtxDemand:
    """The ctx pool demand and the landing queue of ``AtriumRank`` (a mixin: its state is the rank's)."""

    def _ctx_hold_round(self) -> None:
        """ctx_hold (pool thread, every land_poll_s): the engine's free FA pages are kept at the demand of its next
        passes (``_ctx_demand``: the chunks of the horizon, the landings it allocates next) by dropping offered pool
        units ahead of it, at most a release slice a pump (the directory does not demote them for that demand: it is
        net of the offered bytes). What it cannot meet in time a deficit on the executor meets."""
        page = self.be.page_bytes(self.fa_lg)
        free = self.be.free_bytes().get(self.fa_lg, 0)
        need = int(math.ceil((self._ctx_demand(count=False) - free) / page))
        self._hold_more = False
        if need > 0:
            self.counters["ctx_hold_rounds"] += 1
            got = self.reclaim.pool_ctx_round(need, self.cfg.release_slice)
            self._hold_more = 0 < got < need

    def _ctx_demand(self, count: bool = True) -> float:
        """ctx: the FA bytes the free pages here must cover from now to the end of the claim horizon (the standing
        demand every FREE report carries: the directory keeps the free pages above it and its watermarks, and puts
        no unit where it would take it back within the horizon).
        - An engine whose page budget counts the pages atrium can give back as available (engine_ctx_reclaimable):
          what it allocates within the horizon: the context chunks of the prompts admitted here (one chunk_tokens per
          scheduler pass at most, passes as measured, at most what those prompts still compute), the landings waiting
          for receive slots, and the head of the landing queue: its prefix when the landing budget lets it start,
          else all that budget wants free before it does (``_ctx_land_claim``: nothing but this demand makes the
          directory make that room; a landing that waited for it without asking timed out and computed its prompt).
        - Otherwise what the page budget reserves before it admits the next first chunk or landing (_ctx_claim_need):
          the whole prompt of the head and the rest of every started one (measured on hardware: some 40 s of
          allocation ahead at the median), so the units are taken out long before their pages are written.
        Either way capped as ``_claim_cap`` says: what this GPU could not free (claim_unfit) is left to the landing's
        queue timeout and the request's own prefill. `count`: count such heads (a FREE report's demand does; the pool
        thread's look at it every land_poll_s does not, or claim_unfit would count its looks, not the reports)."""
        if not self.engine_ctx_reclaimable:
            return self._ctx_claim_need(count)
        tok = 0
        with self._cv:
            sts = [st for st in self._ctx.values() if not st.prefill_sent and not st.freed]
        for st in sts:
            if st.started:
                tok += max(0, st.prompt_len - st.pos_done)
            elif st.state == "ready":
                tok += max(0, st.prompt_len - (st.q * self.tpb if st.rs is not None else 0))
        need = min(tok, self._horizon_tokens()) * self.be.page_bytes(self.fa_lg) / self.tpb
        need += sum(st.land_need for st, *_ in self._landing_retry if not st.freed)
        if self._land_queue:
            head = self._land_order(time.monotonic())[0][0]
            need += (head.land_need if self._land_fits(self._land_state(), head)
                     else self._ctx_land_claim(head, count))
        return need

    def _horizon_tokens(self) -> int:
        """The tokens the engine computes here within the claim horizon (ctx_demand_s, else two FREE report periods):
        one chunk_tokens per scheduler pass at most, passes as measured. With TRTLLM_ATRIUM_LAND_WALL_HORIZON=1 at the
        prefill rate on wall time instead (``landadmit._land_rate``: tokens over the wall time of the passes that
        computed them), in whole chunks, one at least: idle passes (pacing, a spin) drove the pass interval to about 0
        on hardware, and the horizon to every admitted prompt."""
        horizon = self.ctx_demand_s or 2.0 * self.cfg.free_report_s
        if self.land_wall_horizon:
            return self.chunk_tokens * max(1, math.ceil(horizon / (self.chunk_tokens / self._tok_rate())))
        return self.chunk_tokens * max(1, math.ceil(horizon / max(self._pass_dt, 0.01)))

    def _ctx_claim_need(self, count: bool = True) -> float:
        """ctx: the FA bytes the next allocation here needs: the larger of the engine's next first chunk (the head of
        the requests schedulable here, the earliest ready: the page budget admits a first chunk only when its whole
        prompt fits, one at a time) and the landing queue's next landing (``_land_order``'s first: its prefix and its
        prefill), each as ``_ctx_head_claim`` counts it. 0 when none waits."""
        with self._cv:
            ready = [st for st in self._ctx.values()
                     if st.state == "ready" and not st.prefill_sent and not st.started and not st.freed]
        need = self._ctx_head_claim(ready, count)
        if self._land_queue:
            need = max(need, self._ctx_land_claim(self._land_order(time.monotonic())[0][0], count))
        return need

    def _ctx_land_claim(self, st: CtxReq, count: bool = True) -> float:
        """The FA bytes the landing budget wants free before it starts queued landing st (``_land_fits``): its prefix
        and prefill, what the admitted requests here still allocate, the scheduler's slack and the margin, and no less
        than land_hw leaves free; capped as ``_claim_cap`` says."""
        b = self._land_state()
        slack = (0 if self.engine_held_hook else max(b["pmax"], st.land_need)) + self._chunk_bytes()
        need = st.land_need + b["owed"] + self._owed(st) + slack + self.land_margin * b["cap"]
        return self._claim_cap(max(need, (1.0 - self.land_hw) * b["cap"]), st if count else None)

    def _ctx_starving(self, now: float) -> float:
        """ctx (pool thread): the starvation guard. Requests schedulable here (planned, landed or a miss) that have not
        started for ctx_starve_s while the engine's page budget refuses them (a pass said page_refused within 2 s, or
        no pass ran for 2 s: the engine idles) starve; the claim is for the head of them (the earliest ready: the one
        the budget admits first), see ``_ctx_head_claim``. 0 when none starves. Notes the longest such wait."""
        starving = self._starving(now)
        if not starving:
            return 0.0
        self._starve_max_s = max(self._starve_max_s, max(now - st.ready_t for st in starving))
        return self._ctx_head_claim(starving)

    def _starving(self, now: float) -> list:
        """The requests ``_ctx_starving`` finds starving (none with ctx_starve_s 0)."""
        T = self.ctx_starve_s
        if T <= 0:
            return []
        with self._cv:
            sts = [st for st in self._ctx.values() if not st.prefill_sent and not st.freed and not st.started]
        idle = now - self._t_ctx_pass > 2.0
        return [st for st in sts if st.state == "ready" and now - st.ready_t >= T and (idle or now - st.refused_t < 2.0)]

    def _ctx_head_claim(self, heads, count: bool = True) -> float:
        """The FA bytes a claim asks for so that the engine's page budget admits the first of `heads` (the earliest
        ready): its prompt (less a landed prefix the engine does not claim again), the reserve the budget keeps, its
        snapshot, and what the started prompts here still allocate (the budget counts them committed); capped as
        ``_claim_cap`` says. Each FREE report claims for one head; the next one's turn comes when it started (seen on
        hardware: the sum over a warm-up's starving requests asked for 80-88 GiB of a 66.8 GiB pool and evicted every
        unit)."""
        if not heads:
            return 0.0
        head = min(heads, key=lambda st: st.ready_t)
        page = self.be.page_bytes(self.fa_lg)
        tok = head.prompt_len + self.ctx_claim_reserve_tokens
        if head.rs is not None and self.engine_held_hook:
            tok -= min(head.prompt_len, int(head.q) * self.tpb)
        snap = self.win_blocks * self.be.page_bytes(self.win_lg) if self.win_lg is not None else 0.0
        with self._cv:
            started = sum(self._owed(st) for st in self._ctx.values()
                          if st.started and not st.prefill_sent and not st.freed)
        return self._claim_cap(tok * page / self.tpb + snap + started, head if count else None)

    def _claim_cap(self, need: float, head: Optional[CtxReq] = None) -> float:
        """A claim of `need` FA bytes for `head`, or 0 when this GPU could not free that much even with every page
        atrium holds here given back (the free bytes + the pages lent to ctx-pool units + those held at rest): such a
        head is not the pool's to solve. Counted when `head` is given (claim_unfit: per claim left out;
        claim_unfit_heads: per request, whose outcome claim_unfit_ready_<hit|miss> counts)."""
        page = self.be.page_bytes(self.fa_lg)
        if need > self.be.free_bytes().get(self.fa_lg, 0) + (int(self._held_blocks) + len(self._fa_lent)) * page:
            if head is not None:
                self.counters["claim_unfit"] += 1
                if not head.unfit:
                    head.unfit = True
                    self.counters["claim_unfit_heads"] += 1
            return 0.0
        return need

    def _send_free(self, shortfall: int = 0, lack: bool = False, early: bool = False,
                   pool_short: Optional[Dict[int, int]] = None) -> bool:
        """FREE report; ``shortfall``: the bytes allocations about to happen need here in all (the core's report_free
        semantics: the directory keeps the free bytes above it); ``lack``: ``shortfall`` is what it lacks beyond the
        free bytes (admission deficits); ``early``: sent only if it claims more than the free bytes. Counted as a
        claim (claims_sent, claim_bytes) when it does, else as a standing demand (demand_reports). True: sent."""
        free = self.be.free_bytes()
        if self._mx_steps is not None:
            cap = sum(self.be.capacity_bytes().values())
            self._mx_steps.kv(float(cap - sum(free.values())), float(cap))
        free_fa = free.get(self.fa_lg, 0)
        if lack and shortfall:
            shortfall += int(free_fa)
        msg = {"t": P.FREE, "free": {str(k): v for k, v in free.items()}}
        if pool_short:
            msg["pool_short"] = {str(k): float(v) for k, v in pool_short.items()}
        if self.role == "ctx" and self.ready:
            # secondary copies / ctx-pool units here hold pages the directory counts as free or as at rest; the
            # requests admitted here need them first: every report carries what they need within the claim horizon
            # (_ctx_demand), so the directory reclaims secondary copies and demotes units before the engine lacks
            # pages, and puts none where it would take it back (a demand sent only while it exceeded the free pages
            # let the units back in as soon as it was met: on hardware every claim demoted ~11 GiB of units and as
            # many came back within seconds). It goes with every report, whatever holds the pages here (ctx-pool
            # units, main copies at rest, secondary copies, snapshots) and whatever READY said: a 777k-token miss once
            # waited an hour behind 49.7 GiB of lent pages, and landings waited in the landing queue until they timed
            # out behind main copies held here at rest while the directory, seeing free pages above its watermarks,
            # made no room. A request refused pages for ctx_starve_s claims what the page budget needs
            # (``_ctx_starving``).
            demand = int(self._ctx_demand())
            starve = int(self._ctx_starving(time.monotonic()))
            if starve > demand:
                demand = starve
                if starve > free_fa:
                    self.counters["starve_claims"] += 1
            self._demands.append(demand)
            shortfall = max(shortfall, demand)
        if early and shortfall <= free_fa:
            return False
        if shortfall:
            msg["shortfall"] = float(shortfall)
            if shortfall > free_fa:
                self.counters["claims_sent"] += 1
                self.counters["claim_bytes"] += int(shortfall)
            else:
                self.counters["demand_reports"] += 1
        if self.tpctx is not None:  # (a context instance's leader: in whole-block bytes, the group's location's)
            msg = self.tpctx.whole_bytes(msg)
        self._epoch_put(msg, host=True)  # (TRTLLM_ATRIUM_EXPORT_EPOCH: the word's value, on every report)
        self.ch.send(msg)
        return True

    # ------------------------------------------------------------------------------ ctx: landing admission
    def _land_bytes(self, q: int) -> int:
        """FA bytes a landing of q blocks allocates (the budget is on the FA pool; the window share is small)."""
        return int(q) * self.be.page_bytes(self.fa_lg)

    def _chunk_bytes(self) -> int:
        return self.chunk_tokens // self.tpb * self.be.page_bytes(self.fa_lg)

    def _enqueue_landing(self, st: CtxReq, m: dict) -> None:
        with self._cv:
            st.state = "queued"
        st.queued_t = time.monotonic()
        st.land_need = self._land_bytes(int(m["q"]))
        self._land_queue.append((st, m))
        self._land_new = True
        self.counters["landings_queued"] += 1
        # started by the pump after this batch of messages and jobs: a landing's start (receive slots, reads) takes
        # milliseconds, and the plans behind it in the batch must not wait for it (two answers once processed after
        # the 2 s admit timeout were computed and their landings refused)

    def _census(self) -> dict:
        """What this ctx rank's HBM holds for atrium's requests, by category (bytes, counts)."""
        c = collections.Counter()
        fa_page = self.be.page_bytes(self.fa_lg)
        with self._cv:
            sts = list(self._ctx_by_ref.values())
        for st in sts:
            if st.freed or st.prefill_sent:
                continue
            if st.started:
                c["prefilling_n"] += 1
                c["prefilling_tok"] += st.prompt_len
            elif st.state == "queued":
                c["queued_n"] += 1
                c["queued_b"] += st.land_need
            elif st.rs is not None:
                key = "landing" if st.state == "landing" else "landed"
                c[key + "_n"] += 1
                c[key + "_b"] += st.land_need or self._land_bytes(st.q)
            elif st.state in ("new", "asked"):
                c["asking_n"] += 1
            else:
                c["waiting_n"] += 1  # ready without pages (a miss)
            if st.state != "queued":
                c["owed_b"] += int(self._owed(st))
            if st.state == "ready" and not st.started:
                c["ready_n"] += 1
                c["ready_age_ms"] = max(c["ready_age_ms"], int((time.monotonic() - (st.ready_t or st.t0)) * 1e3))
        c["held_b"] = int(self._held_blocks) * fa_page
        c["lent_b"] = len(self._fa_lent) * fa_page
        if self.win_lg is not None:
            wp = self.be.page_bytes(self.win_lg)
            c["snap_b"] = len(self._win_tags) * wp
            c["reserve_b"] = sum(len(t) for t, _ in list(self._snap_reserve)) * wp
        return c

    def census_line(self) -> str:
        """One field of the stats line: what this GPU's KV pool holds, by category (requests / GiB)."""
        try:
            free = self.be.free_bytes().get(self.fa_lg, 0)
            cap = self.be.capacity_bytes().get(self.fa_lg, 0)
        except Exception:  # noqa: BLE001 - a log line
            free = cap = 0
        g = 2 ** 30
        if self.role != "ctx":
            return (f"kv free {free / g:.1f}/{cap / g:.1f} GiB held "
                    f"{self._held_blocks * self.be.page_bytes(self.fa_lg) / g:.1f} GiB")
        c = self._census()
        return (f"kv free {free / g:.1f}/{cap / g:.1f} GiB | landed {c['landed_n']}/{c['landed_b'] / g:.1f} landing "
                f"{c['landing_n']}/{c['landing_b'] / g:.1f} queued {c['queued_n']}/{c['queued_b'] / g:.1f} prefilling "
                f"{c['prefilling_n']}/{c['prefilling_tok']} tok owed {c['owed_b'] / g:.1f} asking {c['asking_n']} "
                f"waiting {c['waiting_n']} schedulable {c['ready_n']} oldest {c['ready_age_ms'] / 1e3:.1f} s held "
                f"{c['held_b'] / g:.1f} lent {c['lent_b'] / g:.1f} snaps {c['snap_b'] / g:.1f} reserve "
                f"{c['reserve_b'] / g:.1f} GiB wedge {self.counters['ctx_wedge_breaks']} breaks "
                f"{self.counters['ctx_wedge_pages']} pages recover {self._wedge_recover()} starve "
                f"{self.counters['starve_claims']} claims max {self._starve_max_s:.1f} s unfit "
                f"{self.counters['claim_unfit']} | {self._demand_line()} |")

    def _demand_line(self) -> str:
        """ctx, since the last line: the standing demand of the FREE reports (p50 / max GiB) and the claim horizon it
        covers, what the engine allocated here (GiB/s: context chunks, landings), the scheduler pass interval, the
        deficits the engine reported (calls, of them with drops, GiB dropped, the call's p99 ms), and the landing
        admission's (the prefill rate on wall time; balance and backfill when on: ``landadmit._land_admit_part``)."""
        g = 2 ** 30
        now = time.monotonic()
        dt = max(1e-9, now - self._t_alloc)
        d = sorted(self._demands)
        ch, ld = self._alloc["chunks"] / g / dt, self._alloc["landings"] / g / dt
        self._demands.clear()
        self._alloc.clear()
        self._t_alloc = now
        c = self.counters
        x = self.exec_ms["ctx_deficit"].summary() if "ctx_deficit" in self.exec_ms else {"n": 0}
        return (f"demand {d[len(d) // 2] / g if d else 0:.1f}/{d[-1] / g if d else 0:.1f} GiB horizon "
                f"{self.ctx_demand_s or 2.0 * self.cfg.free_report_s:.1f} s "
                f"{'engine' if self.engine_ctx_reclaimable else 'budget'} alloc {ch + ld:.2f} GiB/s (chunks {ch:.2f} "
                f"landings {ld:.2f}) pass {self._pass_dt:.2f} s deficits {c['ctx_deficits']} drops "
                f"{c['ctx_deficit_drops']} {c['ctx_deficit_drop_bytes'] / g:.1f} GiB p99 "
                f"{x.get('p99', 0) if x['n'] else 0:.2f} ms" + self._hold_part() + self._land_admit_part())

    def _hold_part(self) -> str:
        """ctx_hold, for the stats line: the pool thread's drops ahead of the demand (rounds, GiB) and the deficits
        above the bound with their p99 (ms); empty without ctx_hold."""
        if not self.reclaim.ctx_hold:
            return ""
        c = self.counters
        b = self.exec_ms["reclaim_ctx_deficit_big"].summary() if "reclaim_ctx_deficit_big" in self.exec_ms else {"n": 0}
        return (f" hold {c['ctx_hold_rounds']} {c['ctx_hold_drop_pages'] * self.be.page_bytes(self.fa_lg) / 2**30:.1f}"
                f" GiB big {c['ctx_deficit_big']} p99 {b.get('p99', 0) if b['n'] else 0:.2f} ms")

    def _wedge_recover(self) -> str:
        """The hold-and-wait breaker's recovery times, its action to the next chunk (n p50/max ms; '-' none)."""
        x = self.lat["ctx_wedge_recover_ms"].summary() if "ctx_wedge_recover_ms" in self.lat else {"n": 0}
        return f"{x['n']} {x['p50']:.0f}/{x['max']:.0f} ms" if x["n"] else "-"

    def _owed(self, st: CtxReq) -> float:
        """FA bytes request st will still allocate on this GPU (see land_margin)."""
        tok = self.be.page_bytes(self.fa_lg) / self.tpb
        if st.started:
            return max(0, st.prompt_len - st.pos_done) * tok
        if st.state == "queued":
            return max(0.0, st.prompt_len * tok - st.land_need)  # its prefill (its prefix is the landing's need)
        if st.rs is not None:
            return max(0, st.prompt_len - st.q * self.tpb) * tok  # landing or landed: its prefill
        if st.state == "asked" and st.planned and st.land_need:
            return st.prompt_len * tok  # a landing waiting for receive slots (a claim): prefix and prefill
        if st.state == "ready":
            return st.prompt_len * tok  # a miss: its whole prompt (a local hit is pinned when it starts)
        return 0.0

    def _land_state(self) -> dict:
        """The landing budget's inputs (FA bytes): pool capacity, free + evictable + lent to ctx-pool units at rest (a
        landing that finds no slots claims them: the directory demotes units), what admitted requests still allocate,
        the largest landed-not-started prefix; and the window pool's free bytes (None without one)."""
        cap = float(self.be.capacity_bytes().get(self.fa_lg, 0)) or 1.0
        fb = self.be.free_bytes()
        free = float(fb.get(self.fa_lg, 0)) + len(self._fa_lent) * self.be.page_bytes(self.fa_lg)
        win = float(fb.get(self.win_lg, 0)) if self.win_lg is not None else None
        owed, pmax, started = 0.0, 0, 0.0
        with self._cv:
            sts = list(self._ctx_by_ref.values())
        for st in sts:
            if st.freed or st.prefill_sent or st.state == "queued":
                continue
            owed += self._owed(st)
            if st.started:
                started += self._owed(st)
            if st.rs is not None and not st.started:
                pmax = max(pmax, st.land_need)
        b = {"cap": cap, "free": free, "owed": owed, "pmax": pmax, "win": win}
        if self.land_owed_horizon:
            starving = self._starving(time.monotonic())
            head = min(starving, key=lambda st: st.ready_t) if starving else None
            b.update(owed_all=owed, owed_started=started, owed_rest=owed - started,
                     owed_horizon=self._horizon_tokens() * self.be.page_bytes(self.fa_lg) / self.tpb,
                     owed_starve=self._owed(head) if head is not None else 0.0)
            self._land_owed(b)
        if self.land_reclaimable:
            self._land_snap_room(b)  # (TRTLLM_ATRIUM_LAND_RECLAIMABLE: offered snapshots count as free, landadmit.py)
        if self.land_reclaim_offered:  # (TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED: what a landing may drop, landadmit.py)
            self._land_offer_room(b, float(fb.get(self.fa_lg, 0)))
        return b

    def _land_owed(self, b: dict) -> None:
        """TRTLLM_ATRIUM_LAND_OWED_HORIZON: what the landing budget keeps for the admitted requests (b["owed"]): the
        started ones' rest of their prompts whole (the engine's page budget admitted each with its whole prompt; a
        landing must not take those pages), and of the others' what the engine allocates within the claim horizon
        (``_horizon_tokens``, the horizon of the FREE reports' standing demand, ``_ctx_demand``), or the starving
        head's need if more (the room its claim makes is for it). Beyond the horizon the standing demand makes room
        as the engine goes on. The whole count (every admitted request's whole prompt) kept requests far back in the
        engine's queue owed: on an attention-TP context server, tens of admitted requests that run one chunk a pass
        owed more than the pool's capacity while most of it was free, and every landing timed out."""
        b["owed"] = b["owed_started"] + max(min(b["owed_rest"], b["owed_horizon"]), b["owed_starve"])

    def _land_owed_add(self, b: dict, owed: float) -> None:
        """A landing started: its request's prefill joins what the admitted requests owe."""
        if "owed_rest" in b:
            b["owed_all"] += owed
            b["owed_rest"] += owed
            self._land_owed(b)
        else:
            b["owed"] += owed

    def _land_fits_all(self, b: dict, st: CtxReq) -> bool:
        """Whether landing st fits the budget with every admitted request's whole prompt owed (the count without
        TRTLLM_ATRIUM_LAND_OWED_HORIZON): a landing the horizon alone lets start is counted (land_owed_horizon)."""
        return "owed_all" not in b or self._land_fits(dict(b, owed=b["owed_all"]), st)

    def _land_win_bytes(self, st: CtxReq) -> int:
        """Window bytes landing st takes: the window and rewind tail its receive cache holds until the request starts,
        and, unless its plan's snapshot page set is borrowed already, the set it takes from the snapshot reserve, which
        the pool thread borrows again at once. The engine's cache of the request takes no new window page when it starts
        it: a reuse match holds the tree's pages of the live window (seam.py), the ones the landing committed; so
        the landed requests waiting to start owe the window pool nothing more."""
        return (self.win_blocks + (0 if st.snap_set is not None else self.win_blocks)) * self.be.page_bytes(self.win_lg)

    def _land_fits(self, b: dict, st: CtxReq) -> bool:
        need = st.land_need
        if (b["cap"] - b["free"]) / b["cap"] > self.land_hw:
            return False
        if b["win"] is not None and b["win"] < self._land_win_bytes(st):
            return False  # (the window pool above the resume floor once it landed: the request could not start)
        slack = (0 if self.engine_held_hook else max(b["pmax"], need)) + self._chunk_bytes()
        return b["free"] - need - b["owed"] - self._owed(st) - slack >= self.land_margin * b["cap"]

    def _land_order(self, now: float) -> list:
        """The landing queue in the scheduler's order (see land_aged_s; TRTLLM_ATRIUM_LAND_BALANCE:
        ``landadmit._land_key``)."""
        return sorted(self._land_queue, key=self._land_key(now))

    def _pump_land_queue(self, force: bool = False) -> None:
        """Start the queued landings the budget allows, in the scheduler's order (see land_margin). At most every
        land_poll_s unless forced (each pass reads the manager's storage statistics); a pump that queued a plan looks at
        once (its landing does not wait up to land_poll_s)."""
        if not self._land_queue:
            self._land_hide = 0  # (BACKFILL: no head holds a reservation)
            return
        now = time.monotonic()
        if not force and now - self._t_land_poll < self.land_poll_s:
            return
        self._t_land_poll = now
        self._land_new = False
        b = self._land_state()
        keep, blocked, res = [], False, None
        for st, m in self._land_order(now):
            if st.freed or st.state != "queued" or self._ctx_by_ref.get(st.ref) is not st:
                self.ch.send({"t": P.LANDED, "req": st.ref, "ok": False})  # the lease goes back
                self.counters["landings_dropped"] += 1
                continue
            if now - st.queued_t > self.land_queue_s:
                self.ch.send({"t": P.LANDED, "req": st.ref, "ok": False})
                self.counters["landings_queue_timeout"] += 1
                if st.bf_t:
                    self.counters["land_backfill_head_timeout"] += 1
                self._set_ready(st, "miss")
                continue
            if now < st.land_after:
                keep.append((st, m))  # (its last landing came back: readmit_s)
                continue
            if not blocked and self._land_fits(b, st):
                self._land_start(b, st, m, now)
                continue
            if res is not None and self._land_backfill(b, res, st, now):
                self._land_start(b, st, m, now)  # (TRTLLM_ATRIUM_LAND_BACKFILL: it does not delay the head)
                continue
            if now - st.t0 > self.land_aged_s and not blocked:
                blocked = True  # an aged request keeps its place: nothing behind it lands (but a backfill)
                if self.land_backfill:
                    res = self._land_reserve(b, st, now)
            keep.append((st, m))
        self._land_queue = keep
        self._land_hide = self._land_hide_pages(b, res) if self.land_backfill else 0
        if keep:
            self.counters["land_queue_waits"] += 1
            # the directory hears of the head's wait at once when it starts, and again whenever the pool let go of
            # pages here while it still waits: the room made for it did not reach it (a claim the directory met by
            # demoting snapshots freed window pages, not the FA pages the landing waits for). Not while pages wait in
            # the release queue: the report would count them as taken.
            if not self._to_release:
                head = (keep[0][0], self._held_blocks + len(self._fa_lent) + len(self._win_tags))
                last = self._land_head
                if last is None or head[0] is not last[0] or head[1] < last[1]:
                    self._free_now = True
                self._land_head = head
        else:
            self._land_head = None

    def _land_start(self, b: dict, st: CtxReq, m: dict, now: float) -> None:
        """Queued landing st starts: what it takes leaves the budget's state `b` for the rest of this look."""
        owed = self._owed(st)
        win = self._land_win_bytes(st) if b["win"] is not None else 0
        if not self._land_fits_all(b, st):
            self.counters["land_owed_horizon"] += 1
        if self._la_short:
            self.counters["land_balance_starts"] += 1  # (TRTLLM_ATRIUM_LAND_BALANCE: while the rank was short)
        if st.bf_t:
            self._land_head_started(st, now)  # (TRTLLM_ATRIUM_LAND_BACKFILL: against its first forecast)
        if b.get("snap"):
            self._land_snap_take(b, st)  # (TRTLLM_ATRIUM_LAND_RECLAIMABLE: the snapshots it lands on go first)
        if "fa_free" in b:
            self._land_offer_take(b, st)  # (TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED: then the offered units it lacks)
        with self._cv:
            st.state = "asked"
        self.lat["land_queue_ms"].add((now - st.queued_t) * 1e3)
        self._try_landing(st, m, now + self.landing_claim_s)
        b["free"] -= st.land_need
        self._land_owed_add(b, owed)
        b["pmax"] = max(b["pmax"], st.land_need)
        if b["win"] is not None:
            b["win"] -= win
        if "win_real" in b:  # (RECLAIMABLE: the pages it takes, without the offered snapshots')
            b["free_real"] -= st.land_need
            if b["win_real"] is not None:
                b["win_real"] -= win
