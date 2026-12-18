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
"""A member of an attention-TP context instance (TEP4 / TEP8 context server) in the pool.

Every member runs every request and holds a head slice of every block, so the members' KV cache managers must change
identically at the same points (lockstep.py). A whole-head context rank changes its pages from its pool thread when a
plan or a landing's completion comes in; a member cannot. Here:

- **decisions at the leader**: the leader's pool thread looks requests up (when the engine enqueues them: their
  verdict usually rides the lockstep point that activates them, and every member keeps a verdict on a request not
  active yet until it activates), keeps the landing queue and its budget
  (the rank's own code, from its manager, whose counts equal every member's) and decides each request's fate: a
  *verdict* (``"tpv"``) in its lockstep payload. Followers decide nothing that reads a clock or their pool thread's
  timing (the admit timeout, the hold-and-wait breaker and the sweep stay with the leader);
- **page changes at lockstep points**: a verdict is applied on every member at the same point: the snapshot sets a plan
  asks for are borrowed, a landing's receive slots are allocated (the same slot ids on every member: the engine's
  deterministic slots), each member's copies of its own head slices are queued on the landing's stream, the blocks are
  published to the reuse tree with the copies' event, and the request is ready. The engine's forward waits for the
  copies on the GPU (the pages' ready events): no host confirmation and no parked iteration;
- **parts**: each member's pool thread sees its own copies end and reports its part (LANDED with ``member`` and
  ``members``, a ctx group's report); the directory releases the plan's sources once every part is in;
- **one location**: the instance is a ctx group of the directory (HELLO ``instance``, ``kv_logical``, its
  members declaring ``slices`` ``heads``); the leader's FREE is in whole-block bytes (``whole_bytes``);
- **copy-engine sources only** (phase 1): the instance's own HBM and host domain, other instances' HBM and host
  domains, read member to member (member m reads member m's slices). A plan with a NIC source computes instead;
- the prefill report, the ctx free, holds, drops and releases are the generation members' mechanisms (lockstep
  jobs, the leader's outbox); the leader's prefill report waits for the forward on its channel (``MemberChannel.after``).

Members join the pool together: each says ``tp_ready`` once its READY is in, the directory tells the leader when every
member did, and the leader's next payload starts them at one lockstep point (``tpgo``).

**Stores mapped at READY, verdicts for the whole instance.** A member maps every store a landing of it may read at
READY, on its pool thread: the other instances' pools (each one's member with this index) and its arena of each host
domain (a gang). Its ``tp_ready`` names what it mapped (``locs``, ``arenas``); the directory relays a follower's to the
leader (``tp_maps``). The leader plans a landing only from sources every member mapped: anything else is a miss, decided
when the plan comes and again when the landing would start, and applied on every member at a lockstep point. At a point
no store is made (stores.py ``_not_at_point``: no PEER round trip on the executor thread). Once a landing's verdict
is applied, every member reports its own part (LANDED ``member`` / ``members``), failed or not, so the directory ends
the plan's lease only when every member's reads ended. Every LANDED names the plan it reports on (``plan_id``, the
PLAN's: protocol CAP_PLAN_ID, which a context member declares), so a report about a request's earlier plan never ends
a later plan's lease.

**Owner boots** (TRTLLM_ATRIUM_OWNER_BOOT=1, stores.py): with its stores a member reports the owner and the boot of
each handle it mapped (``owners``). The leader checks a plan's grant against every member's handles (``_boots_refused``,
the check stores.py ``_boot_refused`` makes on one rank), when the plan comes and when the landing would start: a
read one member would refuse is a miss, or a failed landing, on every member. At the lockstep point no member
refuses on its own (landing.py): it reads each source through the handle that maps the boot the grant names
(stores.py ``_bound_stores``). A READY that replaced an owner after the member's report retired that handle, and the
retired import stays open until the leader's word that it has a later report of the member (``maps_seen``: a verdict
queued before it was decided on the earlier report), while a verdict kept for a request not active yet names it, and
while a landing that read it copies; only a member with no handle of the granted boot any more fails alone.
"""

import collections
import os
import threading
import time
from typing import Optional

import numpy as np

from ...service import protocol as P

__all__ = ["CtxMember", "GO", "MAPS", "READY_MSG", "VERDICT", "start"]

#: the leader's verdict on a request, applied on every member at one lockstep point; with owner boots also its word
#: that it has a member's report of its stores (``v`` "maps": CtxMember.maps_seen)
VERDICT = "tpv"
#: every member is ready: the members start serving the pool at this lockstep point
GO = "tpgo"
#: a member's READY is in (member -> directory), with the stores it mapped: ``locs`` (other instances' locations whose
#: pools it reads: its peer member's) and ``arenas`` (the host domains' gang arenas whose own arena it mapped); with
#: owner boots ``owners``: {"locs": {location: {"boots": {owner: boot}}}, "arenas": {gang: {"boots": ...}}}, the owners
#: each of those handles reads and the boot it maps (stores.py ``_read_owners``), shaped like a grant's "boots"
READY_MSG = "tp_ready"
#: a follower's ``tp_ready`` stores, relayed to its leader (directory -> leader): ``member``, ``locs``, ``arenas``
#: (and ``owners``)
MAPS = "tp_maps"
#: what a member never does on its own (the leader decides, every member applies at a point)
INF = float("inf")
#: a context member's lockstep budget: work pieces a point runs (each bounded: rankstate.LOCKSTEP_CHUNK slots, a dedupe
#: piece LOCKSTEP_DEDUPE_CHUNK), and the release queue's pages and calls at a point. A context instance ends and
#: dedupes thousands of blocks per request (a generation member a few), so its budget is larger than lockstep.py's;
#: measured, a page release costs about 1.4 us, so 4,096 pages cost about 6 ms at most per point
UNITS = int(os.environ.get("TRTLLM_ATRIUM_TP_CTX_UNITS", "16"))
RELEASE_PAGES = int(os.environ.get("TRTLLM_ATRIUM_TP_CTX_RELEASE_PAGES", "4096"))
RELEASE_CALLS = int(os.environ.get("TRTLLM_ATRIUM_TP_CTX_RELEASE_CALLS", "64"))
#: TRTLLM_ATRIUM_TP_CTX_EARLY_MAX (0: no bound): the leader looks up at most this many enqueued requests ahead of
#: their activation. Every lookup reserves its landing's pages at the instance in the directory and pins its sources;
#: a request far back in the engine's queue landed early only holds pages the running ones need, and was forgotten
#: after early_ttl_s anyway. The others are looked up as earlier ones activate, or at their own activation
EARLY_MAX = int(os.environ.get("TRTLLM_ATRIUM_TP_CTX_EARLY_MAX", "0"))
#: TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM=1: while the landing queue's head waits for window pages, the leader claims them in
#: the window pool (FREE "pool_short"): the directory makes room there with that pool's own units (snapshots at rest
#: here). Without it nothing asks for window room: the directory makes room in the tightest pool by its own count,
#: where the landings it planned are already counted, so with a long landing queue that is the FA pool. A claim
#: only asks; no page changes outside a lockstep point. At most one claim every WIN_CLAIM_S (a demotion's round trip:
#: the move, its report, the drop at the members' next lockstep point; a claim before it ends would ask again)
WIN_CLAIM = os.environ.get("TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM", "0") == "1"
WIN_CLAIM_S = float(os.environ.get("TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM_S", "0.5"))
#: the landings one claim covers at most (a claim per head alone let a queue of tens start one per WIN_CLAIM_S)
WIN_CLAIM_LANDINGS = 16
#: TRTLLM_ATRIUM_TP_CTX_PACE (1, 0: off): the leader paces an idle loop's points (lockstep.py ``_pace``): with every
#: request waiting on the pool the engine's loop spins with no forward, a lockstep point a millisecond (2.9 M points
#: in an hour on hardware); paced, at most one per TRTLLM_ATRIUM_LOCKSTEP_IDLE_S, any work or request at once
PACE = os.environ.get("TRTLLM_ATRIUM_TP_CTX_PACE", "1") == "1"


class CtxMember:
    """The context side of one member (rank.tpctx; the rank's lockstep is ``rank.lockstep``)."""

    def __init__(self, rank):
        self.rank = rank
        ls = rank.lockstep
        self.member = int(ls.member)
        self.members = int(ls.members)
        self.leader = bool(ls.leader)
        #: serving the pool: set at the lockstep point that carries GO, on every member alike
        self.active = False
        #: per thread: a verdict is being applied on it (the executor thread at a lockstep point): _set_ready changes
        #: the state there; anywhere else (the leader's pool thread) it becomes a verdict
        self._tls = threading.local()
        self._lock = threading.Lock()
        #: [ref, event, t]: this member's landing copies still running (appended at points, polled by the pool thread)
        self.parts = []
        #: leader: (st, plan) a point found no receive slots for: back to the pool thread's landing retries
        self.retry = collections.deque()
        #: leader: ref -> the landing's claim deadline (a retry keeps its first deadline)
        self.deadline = {}
        #: the leader decides admit timeouts (its pool thread); followers never time a request out
        self.admit_timeout_s = float(rank.admit_timeout_s)
        rank.admit_timeout_s = INF
        rank.admit_wait_s = 0.0
        rank.ctx_wedge_s = 0.0
        rank.snap_reserve_target = 0  # (snapshot sets are borrowed at the chunk, on the executor: a lockstep point)
        rank.cfg.abandon_s = INF
        #: leader: requests the engine enqueued (a server thread) whose lookup the pool thread starts now
        self.early = collections.deque()
        #: every member: verdicts on requests not active here yet (ref -> verdict), applied at their activation
        self.early_verdicts = {}
        #: every member: requests activated here (ref, most recent last): a verdict on one of them that is gone
        #: lets its lease go; on any other ref it waits for the activation
        self.activated = collections.OrderedDict()
        #: leader: a request looked up at enqueue and never activated within this long is forgotten
        self.early_ttl_s = 120.0
        #: leader: lookups at enqueue at most this many ahead of their activation (0: no bound)
        self.early_max = EARLY_MAX
        #: leader: member index -> {"locs", "arenas", "owners"} it mapped at its last READY (its tp_ready, relayed:
        #: tp_maps; "owners" with owner boots only)
        self.maps = {}
        #: leader: claims window pages for the landing queue's head (TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM)
        self.win_claim = WIN_CLAIM
        self.win_claim_s = WIN_CLAIM_S
        self._t_win_claim = 0.0
        ls.pace = PACE
        ls.units = max(ls.units, UNITS)
        ls.release_pages = max(ls.release_pages, RELEASE_PAGES)
        ls.release_calls = max(ls.release_calls, RELEASE_CALLS)
        ch = rank.ch
        ch.be = rank.be  # (MemberChannel.after: its markers are events of this rank)

    # ---------------------------------------------------------------------- start
    def on_ready(self) -> None:
        """Pool thread, at READY: the stores this member reads, mapped now, never at a lockstep point: every other
        instance's pools (its member with this index) and this member's arena of each host domain read by copy
        engines; then ``tp_ready`` with what it mapped (the leader plans from what every member mapped)."""
        r = self.rank
        locs, arenas = [], []
        for loc, x in sorted(r.locs.items()):
            if loc == r.loc or x.get("role") != "ctx":
                continue
            try:
                r._store(int(loc))
                locs.append(int(loc))
            except Exception as exc:  # noqa: BLE001 - that instance's GPU copies are then unreadable here: computed
                r.counters["tp_peer_map_failed"] += 1
                r._log("warning", f"no map of location {loc}'s member {self.member} pools ({exc!r})")
        for idx, a in sorted(r.arenas.items()):
            if not a.get("gang") or r._via_nic(self.arena(int(idx))):
                continue  # (a NIC source is never planned here: _copy_engine)
            try:
                r._arena_store(int(idx))
                arenas.append(int(idx))
            except Exception as exc:  # noqa: BLE001 - that host domain's copies are then unreadable here: computed
                r.counters["tp_arena_map_failed"] += 1
                r._log("warning", f"no map of member {self.member}'s arena of host domain {idx} ({exc!r})")
        mine = {"t": READY_MSG, "member": self.member, "locs": locs, "arenas": arenas}
        if r.owner_boot:  # (the boots its handles map: the leader decides the instance's boot verdict on them)
            mine["owners"] = {"locs": {x: {"boots": dict(r._read_owners(x, None))} for x in locs},
                              "arenas": {x: {"boots": dict(r._read_owners(-1, x))} for x in arenas}}
        if self.leader:
            self.on_maps(dict(mine, member=-1))
        r.ch.send(mine)

    def on_maps(self, m: dict) -> None:
        """Leader, pool thread: a follower's stores (its tp_ready, relayed); the leader keeps its own (member -1:
        its own report, from on_ready)."""
        i = int(m["member"])
        if i == self.member:
            return
        own = m.get("owners")
        if own is not None:  # (source id -> [(owner, boot)] its handle reads)
            own = {k: {int(x): list((v.get("boots") or {}).items()) for x, v in (own.get(k) or {}).items()}
                   for k in ("locs", "arenas")}
        i = self.member if i < 0 else i
        self.maps[i] = {"locs": set(m.get("locs") or ()), "arenas": set(m.get("arenas") or ()), "owners": own}
        if self.rank.owner_boot:  # (every verdict queued from now on is decided on this report: maps_seen)
            self.rank.lockstep.queue({"t": VERDICT, "v": "maps", "member": i, "owners": own or {}})

    def maps_seen(self, m: dict) -> None:
        """Every member, at a lockstep point (owner boots): the leader has member ``m["member"]``'s report of its
        handles (``owners``, as on_maps keeps them), and every verdict it decided on an earlier report of that member
        was applied before (one outbox, in order). This member's retired imports whose (owner, boot) the report does
        not name for their source any more, or that a current handle maps alike, wait no longer for a verdict
        (stores._ctx_retired)."""
        if int(m["member"]) != self.member:
            return
        r, own = self.rank, m.get("owners") or {}
        for ent in r._retired:
            if ent[7] is None:
                continue
            kind, x = ent[5]
            ids = [x] if kind == "gpu" else [g for g in own.get("arenas") or {} if self.arena(int(g)) == x]
            seen = {tuple(o) for g in ids for o in (own.get("locs" if kind == "gpu" else "arenas") or {}).get(g, ())}
            label = tuple(ent[6][1:])
            if label not in seen or (ent[5] in r._stores and r._handle_label(ent[5]) == label):
                ent[7]["wait"] = False

    def part_keys(self) -> set:
        """(ref, plan id) of this member's landing parts still copying."""
        with self._lock:
            return {(p[0], p[3]) for p in self.parts}

    def retired_users(self) -> tuple:
        """What holds this member's retired imports besides their own landings and moves (owner boots,
        stores._ctx_retired): the parts still copying, and the (owner, boot) pairs the grants of the land verdicts it
        keeps for requests not active yet name (each one binds its sources at its activation)."""
        kept = {(o, b) for v in list(self.early_verdicts.values()) if v.get("v") == "land"
                for ld in (v.get("m") or {}).get("loads") or () for o, b in (ld.get("boots") or {}).items()}
        return self.part_keys(), kept

    @property
    def off_pool(self) -> bool:
        """On the executor thread (a lockstep point, an engine call), where this member makes no store. The pool
        thread is known by its identity (the channel's ``exec_side`` is the executor's flag, set while a point runs
        on another thread); only a harness without one reads that flag."""
        if self.at_point:
            return True
        ch = self.rank.ch
        pool = getattr(ch, "pool_thread", None)
        if pool is not None:
            return threading.current_thread() is not pool
        return bool(getattr(ch, "exec_side", False))

    def go(self) -> None:
        """Lockstep point (GO): every member starts serving the pool here."""
        self.active = True
        self.rank.counters["tp_go"] += 1

    @property
    def at_point(self) -> bool:
        return bool(getattr(self._tls, "on", False))

    # ---------------------------------------------------------------------- leader, pool thread
    def on_plan(self, m: dict) -> None:
        """The leader's PLAN (rank._on_plan's checks): a miss or a plan this instance cannot land with copy engines
        becomes a verdict now, a hit joins the landing queue (its start, a verdict too: ``try_landing``)."""
        r = self.rank
        st = r._ctx_by_ref.get(m["req"])
        q = int(m.get("q", 0))
        if st is None or st.state != "asked" or st.planned:
            if q > 0:
                r.ch.send(self.landed(m["req"], False, m))
            r.counters["plan_orphan"] += 1
            return
        r.lat["admit_rtt"].add((time.monotonic() - st.t0) * 1e3)
        st.planned = True
        st.plan_id = m.get("plan_id")
        if q > 0 and not st.freed and not self._copy_engine(m):
            r.counters["tp_plan_not_copy_engine"] += 1
            q = 0
        elif q > 0 and not st.freed and self._unmapped(m):
            r.counters["tp_plan_unmapped"] += 1  # (a member could not read it: a miss on every member)
            q = 0
        elif q > 0 and not st.freed and self._boots_refused(m):
            r.counters["tp_plan_boot_refused"] += 1  # (a member would refuse its read: a miss on every member)
            q = 0
        if q <= 0 or st.freed:
            if int(m.get("q", 0)) > 0:
                r.ch.send(self.landed(st.ref, False, m))
            self._verdict(st, "miss", m)
            return
        r._enqueue_landing(st, m)

    def _copy_engine(self, m: dict) -> bool:
        """Whether every source of the plan is read by copy engines from here: no NIC (a generation node's host or
        GPU, a host daemon, another NVLink fabric domain: transport.py)."""
        r = self.rank
        for ld in m.get("loads") or ():
            src = int(ld["src"])
            if src in r.host_locs:
                arena, _ = P.split_global_slot(P.unpack(ld["slots"]))
                if any(r._via_nic(int(self.arena(int(a)))) for a in set(arena.tolist())):
                    return False
            elif r._needs_nic(src, None):
                return False
        return True

    def _unmapped(self, m: dict) -> Optional[str]:
        """Why some member cannot read a source of plan ``m`` from the stores it mapped (its last tp_ready), or None
        when every member can: another instance's location every member mapped, or host slots of gang arenas every
        member mapped (this instance's own pools need no map)."""
        r = self.rank
        for ld in m.get("loads") or ():
            src = int(ld["src"])
            if src == r.loc:
                continue
            if src in r.host_locs:
                kind, need = "arenas", set(P.split_global_slot(P.unpack(ld["slots"]))[0].tolist())
            else:
                kind, need = "locs", {src}
            for i in range(self.members):
                got = self.maps.get(i)
                if got is None or not need <= got[kind]:
                    return f"member {i} did not map {kind} {sorted(need - (got or {}).get(kind, set()))}"
        return None

    def _boots_refused(self, m: dict) -> Optional[str]:
        """Owner boots: why some member would refuse a read of plan ``m`` (stores.py ``_boot_refused``: an owner its
        handle reads that the grant does not name, or names under another boot than the handle maps, as the member
        reported its handles), or None. The leader decides it for the instance: no member refuses alone (counted on
        the leader, read_refused_boot)."""
        r = self.rank
        if not r.owner_boot:
            return None
        loads = m.get("loads") or ()
        boots = r._grant_boots(loads)
        why = "two boots for one owner" if boots is None else None
        for ld in () if why else loads:
            src = int(ld["src"])
            if src == r.loc:
                continue
            if src in r.host_locs:
                kind, ids = "arenas", set(P.split_global_slot(P.unpack(ld["slots"]))[0].tolist())
            else:
                kind, ids = "locs", {src}
            for i in range(self.members):
                owners = (self.maps.get(i) or {}).get("owners") or {}
                for owner, have in (o for x in sorted(ids) for o in (owners.get(kind) or {}).get(x, ())):
                    if owner not in boots:
                        why = f"member {i}: {owner} is not granted"
                    elif boots[owner] != have:
                        why = f"member {i}: {owner} is granted under boot {boots[owner]}, its handle maps boot {have}"
                    if why:
                        break
                if why:
                    break
            if why:
                break
        if why:
            r.counters["read_refused_boot"] += 1
            if r.counters["read_refused_boot"] <= 20:
                r._log("warning", f"a read is not granted for the instance: {why}")
        return why

    def try_landing(self, st, m: dict, deadline: float) -> None:
        """rank._try_landing on the leader: the landing starts at the next lockstep point, on every member. One whose
        sources some member did not map, or whose read some member would refuse (owner boots: its stores changed since
        the plan), fails there instead, on every member."""
        r = self.rank
        if st.freed or st.state not in ("asked", "queued"):
            r.ch.send(self.landed(st.ref, False, m))
            r.counters["landing_stale"] += 1
            return
        why, kind = self._unmapped(m), "unmapped"
        if not why:
            why, kind = self._boots_refused(m), "boot_refused"
        if why:
            r.ch.send(self.landed(st.ref, False, m))  # (no member started it: the leader reports)
            r.counters[f"tp_land_{kind}"] += 1
            r._log("warning", f"landing of {st.ref} not started: {why}")
            self.deadline.pop(st.ref, None)
            self._verdict(st, "ready", how="failed")
            return
        self.deadline.setdefault(st.ref, deadline)
        self._verdict(st, "land", m)

    def queue_ready(self, st, how: str) -> None:
        """rank._set_ready off a lockstep point (the leader's pool thread: a timeout, a refused landing): the state
        changes on every member at the next point."""
        if self.leader:
            self._verdict(st, "ready", how=how)

    def _verdict(self, st, v: str, m: Optional[dict] = None, how: str = "") -> None:
        msg = {"t": VERDICT, "req": st.ref, "v": v}
        if m is not None:
            if v == "land":
                msg["m"] = {k: x for k, x in m.items() if k != "t"}
            else:
                msg["m"] = {k: m[k] for k in ("snap_rb", "snap_at") if k in m}
        if how:
            msg["how"] = how
        self.rank.lockstep.queue(msg)
        self.rank.counters[f"tp_verdict_{v}"] += 1

    def pump(self, now: float) -> None:
        """Pool thread: this member's landing parts that ended are reported; the leader's retries and timeouts."""
        r = self.rank
        if self.parts:
            with self._lock:
                parts, self.parts = self.parts, []
            keep = []
            for ref, ev, t0, pid in parts:
                if r.be.done(ev):
                    r.be.destroy(ev)
                    r.lat["tp_part_ms"].add((now - t0) * 1e3)
                    r.ch.send(self.landed(ref, True, {"plan_id": pid}, part=True))
                else:
                    keep.append([ref, ev, t0, pid])
            if keep:
                with self._lock:
                    self.parts = keep + self.parts
        if not self.leader:
            return
        self._early(now)
        if self.win_claim:
            self._claim_window(now)
        while self.retry:
            st, m = self.retry.popleft()
            deadline = self.deadline.get(st.ref, now)
            if now < deadline and not st.freed:
                need = int(m["q"]) * r.be.page_bytes(r.fa_lg)
                if r.win_lg is not None:
                    need += r.win_blocks * r.be.page_bytes(r.win_lg)
                r._send_free(shortfall=need)
                r._landing_retry.append((st, m, now + r.landing_retry_s, deadline))
                r.counters["landing_claims"] += 1
            else:
                self.deadline.pop(st.ref, None)
                r.ch.send(self.landed(st.ref, False, m))
                r.counters["landing_start_failed"] += 1
                self._verdict(st, "ready", how="failed")
        if self.active and self.admit_timeout_s < INF:
            with r._cv:
                late = [st for st in r._ctx.values() if st.state in ("new", "asked") and not st.planned
                        and now - st.t0 > self.admit_timeout_s]
            for st in late:
                st.planned = True  # (a late answer is refused: _on_plan)
                r.counters["admit_timeout"] += 1
                self._verdict(st, "ready", how="timeout")

    def whole_bytes(self, msg: dict) -> dict:
        """The leader's FREE in whole-block bytes (a ctx group's location counts whole blocks; this member's pages are
        head slices, members times smaller): free, shortfall and pool claims times the member count."""
        n = self.members
        out = dict(msg, free={k: float(v) * n for k, v in msg["free"].items()})
        if msg.get("shortfall"):
            out["shortfall"] = float(msg["shortfall"]) * n
        if msg.get("pool_short"):
            out["pool_short"] = {k: float(v) * n for k, v in msg["pool_short"].items()}
        return out

    def on_enqueue(self, ref, tokens, prompt_len: int, scope, salt, expect_gen: bool) -> None:
        """Leader, the engine's enqueue (a server thread): the request's lookup starts now (the instance is known:
        every member runs every request), so its verdict usually rides the lockstep point that activates it."""
        if self.leader and self.active and int(prompt_len) > self.rank.tpb:
            self.early.append((str(ref), tokens, int(prompt_len), scope, salt, bool(expect_gen), time.monotonic()))
            self.rank.ch.wake()

    def _claim_window(self, now: float) -> None:
        """Leader, pool thread (TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM): the window pages the landing queue lacks: the landings
        its FA budget would start now, in the scheduler's order (at most WIN_CLAIM_LANDINGS; each takes its receive
        cache's window and snapshot set), and one chunk after them, less the window pool's free pages, is claimed there
        (FREE "pool_short"; rank.pump sends it). This member's bytes: the directory scales them to the instance."""
        r = self.rank
        if r.win_lg is None or not r._land_queue or now < self._t_win_claim:
            return
        b = r._land_state()
        free_win, b["win"] = int(b["win"] or 0), None  # (the FA budget alone: which landings would start)
        need, n = r.chunk_tokens // r.tpb * r.be.page_bytes(r.win_lg), 0
        for st, _m in r._land_order(now):
            if n >= WIN_CLAIM_LANDINGS or st.state != "queued" or not r._land_fits(b, st):
                break
            need += r._land_win_bytes(st)
            b["free"] -= st.land_need
            r._land_owed_add(b, r._owed(st))
            b["pmax"] = max(b["pmax"], st.land_need)
            n += 1
        need -= free_win
        if not n or need <= 0:
            return
        self._t_win_claim = now + self.win_claim_s
        with r._cv:
            r._claim_pool[r.win_lg] = max(r._claim_pool.get(r.win_lg, 0), int(need))
        r.counters["tp_win_claims"] += 1
        r.counters["tp_win_claim_bytes"] += int(need)

    def _early(self, now: float) -> None:
        """Leader, pool thread: lookups of enqueued requests (at most early_max ahead of their activation: the rest
        wait here in the engine's order); the ones never activated are forgotten after the TTL (their lease goes, the
        directory forgets them, every member drops a verdict it keeps for them)."""
        from .rankstate import CtxReq

        r = self.rank
        ahead = sum(1 for st in list(r._ctx_by_ref.values()) if st.rid < 0) if self.early_max > 0 else 0
        while self.early:
            ref, tokens, n, scope, salt, eg, t0 = self.early[0]
            if ref in r._ctx_by_ref or ref in self.activated:
                self.early.popleft()  # (activated first: looked up then)
                if self.early_max > 0 and ref not in r._ctx_by_ref:
                    r.counters["tp_early_skipped"] += 1
                continue
            if self.early_max > 0 and now - t0 > self.early_ttl_s:
                self.early.popleft()  # (waited here and never activated: nothing to forget)
                r.counters["tp_early_skipped"] += 1
                continue
            if self.early_max > 0 and ahead >= self.early_max:
                break
            self.early.popleft()
            ahead += 1
            st = CtxReq(-1, ref, np.asarray(tokens), n, max((n - 1) // r.tpb, 0), scope, salt, eg, t0=t0)
            st.snap_lo = max(0, st.k - r.win_blocks)
            with r._cv:
                r._ctx_by_ref[ref] = st
            r._job_admit(st)
            r.counters["tp_admit_at_enqueue"] += 1
        stale = [st for st in list(r._ctx_by_ref.values()) if st.rid < 0 and now - st.t0 > self.early_ttl_s]
        for st in stale:
            with r._cv:
                r._ctx_by_ref.pop(st.ref, None)
            r._land_queue = [x for x in r._land_queue if x[0] is not st]
            r.ch.send(self.landed(st.ref, False, {"plan_id": st.plan_id}))
            r.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": False})
            self.rank.lockstep.queue({"t": VERDICT, "req": st.ref, "v": "forget"})
            r.counters["tp_enqueued_never_active"] += 1

    def activate(self, *args, **kw) -> bool:
        """Every member, the request's activation (rank.exec_admit; the same requests in the same order on every
        member). True when the request was looked up at enqueue: it joins the active requests here without a lookup
        of its own, and a verdict already broadcast for it applies now. False: the usual path (a lookup now). Under
        the hold lock, as at a lockstep point: a READY's retirement of an import (stores._retire) comes before the
        landing starts here, which then reads the new handle, or after its part is in flight, which then holds the
        retired import open (stores._close_retired decides under that lock); with owner boots a verdict kept for the
        request holds the retired imports its grant names until its landing binds them."""
        with self.rank._hold_lock:
            return self._activate(*args, **kw)

    def _activate(self, rid: int, ref: str, tokens, prompt_len: int, scope, salt, expect_gen: bool,
                  max_tokens: int = 0) -> bool:
        from .rankstate import CtxReq

        r = self.rank
        self.activated[ref] = None
        if len(self.activated) > 65536:
            self.activated.popitem(last=False)
        st = r._ctx_by_ref.get(ref) if self.leader else None
        early = st is not None and st.rid < 0
        v = self.early_verdicts.pop(ref, None)
        if not early and v is None:
            return False
        if not early:
            n = int(prompt_len)
            st = CtxReq(rid, ref, tokens, n, max((n - 1) // r.tpb, 0), scope, salt, bool(expect_gen),
                        t0=time.monotonic(), max_tokens=int(max_tokens or 0))
            st.snap_lo = max(0, st.k - r.win_blocks)
            st.state = "asked"
        st.rid = int(rid)
        st.scope = scope  # (every member allocates under the activation's reuse scope: the leader's from enqueue may
        # be another object of the same scope)
        st.max_tokens = int(max_tokens or 0)
        with r._cv:
            r._ctx[st.rid] = st
            r._ctx_by_ref[ref] = st
        r.counters["tp_activated_early"] += 1
        if v is not None:
            for _ in self.verdict_steps(v):
                pass
        return True

    # ---------------------------------------------------------------------- every member, lockstep point
    def verdict_steps(self, m: dict):
        """A verdict at a lockstep point (MemberLockstep work), or at its request's activation: the same on every
        member. A verdict on a request not active here yet waits for its activation (every member alike: the
        leader's own lookup record of it does not count as active)."""
        r = self.rank
        v = m.get("v")
        if v == "maps":  # (owner boots: the leader has a member's report)
            self.maps_seen(m)
            return
        st = r._ctx_by_ref.get(m["req"])
        if v == "forget":
            self.early_verdicts.pop(m["req"], None)
            return
        if (st is None or st.rid < 0) and m["req"] not in self.activated:
            self.early_verdicts[m["req"]] = m
            r.counters["tp_verdict_early"] += 1
            return
        if st is None or st.freed or st.state == "ready":
            if v == "land" and self.leader:  # (gone, or another verdict came first)
                r.ch.send(self.landed(m["req"], False, m.get("m") or {}))
            self.deadline.pop(m["req"], None)
            return
        plan = m.get("m") or {}
        # (a landing retried for its receive slots comes back with its plan's verdict again: the fork sets its first
        # verdict borrowed stay its own; borrowing new ones over them left those borrowed for good)
        if v in ("miss", "land") and ("snap_rb" in plan or "snap_at" in plan) and not st.freed and st.forks is None:
            r._snap_plan(st, plan)
            yield
        self._tls.on = True
        try:
            if v == "land":
                self._land(st, plan)
            else:
                r._set_ready(st, m.get("how") or v)
        finally:
            self._tls.on = False

    def _land(self, st, m: dict) -> None:
        r = self.rank
        be = r.be
        st.plan_id = m.get("plan_id")  # (every member: its part's report names the plan)
        try:
            ok = r._start_landing(st, m)
        except Exception as exc:  # noqa: BLE001 - a landing that cannot start is a miss on every member alike
            r._log("error", f"landing of {st.ref} failed to start: {exc!r}")
            ok = False
        if ok == "retry":
            if self.leader:
                self.retry.append((st, m))
            return
        self.deadline.pop(st.ref, None)
        if ok is not True:
            r.counters["landing_start_failed"] += 1
            r._fail_landing(st)
            return
        # published at issue: the pages' ready events cover the copies (KVCM v2), so every later user of them, this
        # request's forward included, waits for them on the GPU
        be.receive_publish(st.rs, st.land_ev, r.cfg.publish_slice)
        if r.win_lg is not None:
            st.rs_win = (0, be.receive_slots(st.rs, r.win_lg, st.q))
        r._landing_rebased(st)
        ev, st.land_ev = st.land_ev, None
        for path, nb in st.land_bytes.items():
            r.counters[f"load_bytes_{path}"] += nb
        r.counters["landed_blocks"] += st.q
        r.counters["landed_tokens"] += st.q * r.tpb
        r.counters["tp_landed_at_issue"] += 1
        with self._lock:
            self.parts.append([st.ref, ev, time.monotonic(), st.plan_id])
        r._set_ready(st, "hit")

    def prefill_steps(self, st, fa, ev):
        """The prefill job at a lockstep point (rank._job_prefill without its wait on the host): the receive cache
        closes after the forward and the snapshot copies (on the executor-following stream), the report waits on the
        channel until they are done (the directory may order reads of these pages once it has it)."""
        r = self.rank
        be = r.be
        if r.degraded:
            return
        # the executor-following stream (the receive cache's close) and the backend's (snapshot sets released later)
        # wait for the forward and the snapshot copies: no release here waits on the host
        be.wait_event(ev)
        be.wait_on(None, ev)
        r.ch.after(be.exec_event())
        r._job_prefill(st, fa, None)
        be.destroy(ev)
        yield

    def adopt_steps(self, st, cache, fa):
        """rank._job_adopt_ctx at lockstep points, in pieces: the hold (the KV cache manager's change) first, then its
        bookkeeping (the pending slots it leaves, the dedupe of pages older holds share) a chunk a step."""
        from .rankstate import LOCKSTEP_CHUNK

        r = self.rank
        if st.snap_set is not None or st.forks:
            r._drop_snap_sets(st)
        h = None
        try:
            h = r._new_hold(st.ref, cache, st.k, fa)
            st.hold = h
            yield
            n = max(1, h.fa.size)
            for a in range(0, n, LOCKSTEP_CHUNK):  # (rank._apply_early)
                r._pending_slots.forget(st, h.fa[a:a + LOCKSTEP_CHUNK], done=a + LOCKSTEP_CHUNK >= n)
                yield
            if st.early_drops and st.tracked is not None:
                r._queue_release(h, np.asarray(sorted(st.early_drops), np.int64))
            st.early_drops = None
        except Exception as exc:  # noqa: BLE001 - as rank._job_adopt_ctx
            r._adopt_failed(st, h, cache, exc)
            r.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": st.expect_gen, "lost": r._lost(st)})
            return
        r.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": st.expect_gen})
        if st.tracked is not None:
            yield
            yield from r._steps_apply_tracked(h, st.tracked)
            r._ctx_by_ref.pop(st.ref, None)

    def ack_steps(self, m: dict):
        """rank._on_ack's context branch at lockstep points, its hold's tracked pages applied in pieces."""
        r = self.rank
        st = r._ctx_by_ref.get(m["req"])
        if st is None:
            return
        hold, st.hold = st.hold, None
        try:
            r._on_ack(m)  # (without a hold: the mask, the snapshot records; the hold's part below, in pieces)
        finally:
            st.hold = hold
        if hold is not None:
            yield
            yield from r._steps_apply_tracked(hold, st.tracked)
            r._ctx_by_ref.pop(st.ref, None)

    # ---------------------------------------------------------------------- stores
    def arena(self, arena: int) -> int:
        """A host domain's gang arena -> this member's arena of it (slot s of the gang is slot s there)."""
        a = self.rank.arenas.get(int(arena))
        g = a.get("gang") if a is not None else None
        return int(g[self.member]) if g else int(arena)

    def part(self, st) -> dict:
        """The fields of this member's report of its part of request ``st``'s landing (LANDED): once a landing's
        verdict is applied, every member reports its own, failed or not, naming the plan."""
        return {"member": self.member, "members": self.members,
                **({"plan_id": st.plan_id} if st.plan_id is not None else {})}

    def landed(self, ref: str, ok: bool, plan: dict, part: bool = False) -> dict:
        """A LANDED about request ``ref``'s plan ``plan`` (the PLAN, or its id): the plan's id when it has one; this
        member's part with ``part``."""
        pid = plan.get("plan_id")
        return {"t": P.LANDED, "req": ref, "ok": bool(ok), **({"plan_id": pid} if pid is not None else {}),
                **({"member": self.member, "members": self.members} if part else {})}


def start(rank) -> CtxMember:
    """At READY (pool thread): the context side of a member whose lockstep was just made; its peers mapped, its
    ``tp_ready`` sent."""
    rank.tpctx = m = CtxMember(rank)  # (its peer stores are read as this member's)
    m.on_ready()
    return m
