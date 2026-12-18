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
"""A rank that is a member of an attention-TP instance (TEP / TP gen) in the pool.

The members of an instance each hold a head slice of every block, schedule independently from the same inputs and
must therefore change their KV cache managers identically at the same points of their iterations: a free page count
that differs between members for one iteration makes their schedules differ, and the instance hangs. The invariant:
**a member's KV cache manager changes only at lockstep points** -- the engine's own per-iteration calls (``take_over``,
``on_kv_received``, ``on_kv_deficit``) and the lockstep channel, which the engine runs on every member at the same
point of every iteration (rank 0's payload, broadcast with the iteration's request count).

So on a member:
- the pool thread moves bytes (its own head slice of a spill, NIC registrations) and talks to the directory, and never
  holds, releases or offers pages;
- the leader (member 0) does not apply what it receives from the directory that changes pages (drops, request
  releases, offers, a claim's ACK): it queues those messages, and ``payload()`` hands them to the engine at the next
  lockstep point; ``apply(payload)`` then runs on every member, the leader included, in the same order: the jobs the
  engine's own calls left since the last point (a claim's registration, a finished request's cache becoming a hold)
  and the messages join one work queue (a context member's verdicts and its start excepted: they wait in their own,
  ``decide``, tpctx.py), the point runs its decisions first, each whole, then a bounded number of its pieces (each at
  most ``rank.LOCKSTEP_CHUNK`` slots; a count, never a time, so every member runs the same pieces at the same point),
  then a bounded slice of the release queue: the executor's step path does bounded work;
- the point's budget: what one point applies of all that is bounded by a count and a time (POINT_BUDGET_ITEMS,
  POINT_BUDGET_MS); the rest carries to the next point in its order. The leader cuts (``_cut``: from its own measured
  costs) and its payload carries the cut (``CTRL`` "cut"), so every member applies the same items at the same point and
  none reads a clock to decide. The payload itself may be bounded in bytes (PAYLOAD_BYTES, off by default): the
  messages that do not fit wait at the head of the queue for the next points;
- only the leader reports to the directory (FREE, CLAIM, GEN_DONE, the answers to offers); every member reports the
  parts of moves it ran (DONE). Messages produced on the executor thread are sent by the pool thread;
- liveness: no lockstep work depends on the engine having a runnable request. The engine
  runs a point per iteration of its loop and does not iterate while idle, so the leader's pool thread asks it for an
  iteration (``engine_kick``) when work waits and no point ran for IDLE_S (``liveness``). The other side: a context
  instance's loop spinning with no forward and no work runs a point at most every IDLE_S (``_pace``). A point handed to
  the engine and not applied after STUCK_S is named in the leader's log, with the members behind (``_stuck``);
- agreement, checked: the leader's payload of a point with work carries its point count (``CTRL``), every member
  digests what each point decided, the followers' digests reach the leader through the directory, and a difference
  loses the instance at once instead of hanging its next collective (lockdigest.py);
- losing the directory (failover.py): the leader decides, every member degrades at the same lockstep point;
- local reclaim (localreclaim.py): pages are dropped at the engine's ``on_kv_deficit`` only, from what every member
  knows alike. A spill's pages are marked at a lockstep point before any member copies them: a member's part of a move
  of the instance (it names the move, "mv") waits on the pool thread until the leader's "moving" for that move has
  been applied, and the mark goes when the directory says every part ended ("moved").
"""

import collections
import os
import threading
import time
from typing import Optional

from ...service import protocol as P

from . import failover, lockdigest, lockwire
from .rankstats import _Lat
from .tpctx import GO, MAPS, VERDICT

__all__ = ["MemberLockstep", "MemberChannel", "LEADER_ONLY", "DEGRADE", "CTRL"]

#: a lockstep point at least this long logs its composition: the first SLOW_MAX such points of the process, then only
#: a point slower than every point logged so far (a rising record), at most SLOW_RECORDS of those: the start-up's
#: points of a few milliseconds no longer use up the lines the worst points need
SLOW_MS = float(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_SLOW_MS", "2"))
SLOW_MAX = 50
SLOW_RECORDS = 50
#: work pieces one lockstep point runs: the engine's calls' jobs and the leader's messages wait in one
#: queue, and a point runs UNITS pieces of it (each at most rank.LOCKSTEP_CHUNK slots), one more per BACKLOG pieces
#: waiting (a burst drains); the count, never the time, so every member runs the same pieces at the same point
UNITS = int(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_UNITS", "2"))
BACKLOG = 16
#: the release queue at a point: at most RELEASE_PAGES pages in at most RELEASE_CALLS calls of the KV cache manager
RELEASE_PAGES = int(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_RELEASE_PAGES", "256"))
RELEASE_CALLS = int(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_RELEASE_CALLS", "4"))

#: TRTLLM_ATRIUM_LOCKSTEP_IDLE_S: the longest lockstep work waits for a point (the liveness bound). The engine runs a
#: point once per iteration of its loop and does not iterate while it has no runnable request (TensorRT-LLM's rank 0
#: then blocks on its request queue): the leader asks it for one (``engine_kick``) once work waited this long
IDLE_S = float(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_IDLE_S", "0.02"))

#: TRTLLM_ATRIUM_LOCKSTEP_STUCK_S (30; 0: off): a point whose payload the leader handed to the engine and whose apply
#: has not run after this long is named once, in the leader's log (``_stuck``, from its pool thread): its number, how
#: long, its payload's bytes, and each member's last point as the leader knows it (a follower's from its digests,
#: lockdigest.py), which names the members behind (counted lockstep_stuck). A hang inside the engine's broadcast (a
#: collective of every member) otherwise leaves the point unnamed. It decides nothing and sends nothing
STUCK_S = float(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_STUCK_S", "30"))

#: the leader's decision to serve without the pool (failover.py), carried like a directory message
DEGRADE = "degrade"
#: the first item of the payload of a point with work: the leader's word on the point ("n": its point count, which
#: numbers the point on every member, lockdigest.py; "cut": [decisions, pieces, release pages] the point applies at
#: most, when its budget binds)
CTRL = "lsc"
#: TRTLLM_ATRIUM_LOCKSTEP_POINT_BUDGET_ITEMS, _MS (0: no bound of that kind): the most one point applies of its
#: decisions (a context member's verdicts, its start) and pieces, by count and by time, its release pages within the
#: time left. What does not fit carries to the next point, in its order, and the liveness bound brings that point soon.
#: Every member applies the same items at the same point: the leader cuts, in its payload, from its own estimates (ms
#: per verdict block, per piece, per released page, from its points' phases, with an engine wired only: harnesses and
#: replays never cut by time); no member cuts by its own clock. A normal point never reaches either: it takes under
#: SLOW_MS (2 ms) and runs a few verdicts and the pieces its count allows (UNITS, a context member's 16, and one per
#: BACKLOG waiting); 50 ms is a quarter of a context step (0.2-0.3 s) and 256 items a backlog of about 4,000 pieces at
#: once. Only a burst is cut: a whole batch of verdicts in one point stalls every request's iteration for its length
POINT_BUDGET_ITEMS = int(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_POINT_BUDGET_ITEMS", "256"))
POINT_BUDGET_MS = float(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_POINT_BUDGET_MS", "50"))
#: a cut point still releases this many pages (the release queue drains whatever the budget)
RELEASE_FLOOR = 64
#: TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES (0, off: every queued message goes at the next point): the most bytes of the
#: leader's queued messages one payload carries. The point takes the longest prefix of the queue that fits (its first
#: message always, and its CTRL word); the rest stays at the head of the queue, in its order, for the next points,
#: and counts as waiting work for the liveness bound, so the next point comes within IDLE_S. Every member applies
#: what the payload carries: the same items at the same point. Each payload is one broadcast of the engine (a
#: collective, rank 0 to every member): a bound keeps it under the size at which the transport changes protocol
#: (an MPI transport's eager limit), whatever a burst queued
PAYLOAD_BYTES = int(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES", "0"))
#: the weight of a point's measurement in the leader's estimates
COST_EWMA = 0.25


def _weight(m: dict) -> int:
    """A decision's size for the time budget: a landing verdict's blocks (its slots, copies and publish scale with
    them), one otherwise."""
    if m.get("v") == "land":
        return 1 + int((m.get("m") or {}).get("q", 0) or 0)
    return 1

#: messages only the leader sends to the directory
LEADER_ONLY = frozenset((P.CLAIM, P.GEN_DONE, P.FREE, P.CTX_FREE, P.ADMIT, P.LANDED, P.PREFILL))


def engine_kick(engine) -> Optional[bool]:
    """TensorRT-LLM (any thread): one iteration of the engine's loop on every member, and so one lockstep point, when
    the loop waits on rank 0's request queue: a no-op there (a prefix-load completion that names no load; it rides the
    request broadcast and every rank drops it). None when the loop is not waiting there (it iterates, or computes: its
    next point comes without one); False when the engine takes no more items (no queue, shut down)."""
    q = getattr(engine, "executor_request_queue", None)
    rq = getattr(q, "request_queue", None)
    if rq is None or not getattr(q, "active", True):
        return False
    waiting = getattr(getattr(rq, "not_empty", None), "_waiters", None)  # (CPython's queue.Queue: blocked get() calls)
    if waiting is not None and not waiting:
        return None
    from tensorrt_llm._torch.pyexecutor import executor_request_queue as erq

    with q.enqueue_lock:
        rq.put(erq.RequestQueueItem(erq.PREFIX_LOAD_COMPLETION_REQUEST_ID, finished_prefix_load_ids=[]))
    return True


class _After:
    """A marker in a member's queue of messages: the ones behind it go once its event is done."""

    __slots__ = ("ev",)

    def __init__(self, ev):
        self.ev = ev


class MemberChannel:
    """A member's channel to the directory: messages sent off the pool thread (the lockstep point runs on the
    executor thread) wait for the pool thread; a follower's leader-only messages are not sent (counted), except a
    landing's part (LANDED with "member" / "members": every member reports its own copies, tpctx.py)."""

    def __init__(self, ch, leader: bool, counters):
        self._ch = ch
        self.leader = bool(leader)
        self.counters = counters
        self.pool_thread = None  # set by the rank's pool thread when it starts
        self.later = collections.deque()
        self.exec_side = False  # set while the lockstep point runs (single-threaded harnesses)
        self.be = None  # the rank's backend, for the events of ``after`` markers (tpctx.py sets it)

    def send(self, msg: dict) -> None:
        t = msg.get("t")
        if not self.leader and ((t in LEADER_ONLY and "members" not in msg)
                                or (t == P.DONE and int(msg.get("id", 0)) < 0)):
            self.counters[f"member_not_sent_{t}"] += 1  # (the leader reports for the instance)
            return
        # (off the pool thread: by thread identity once the pool thread is known; the flag, which the executor sets
        # while a point runs, only in a single-threaded harness: the pool thread's own sends, a PEER at READY among
        # them, go out while a point runs on the executor)
        if self.exec_side if self.pool_thread is None else threading.current_thread() is not self.pool_thread:
            self.later.append(msg)
            return
        self._ch.send(msg)

    def after(self, ev) -> None:
        """Executor side: the messages queued from now on go once ``ev`` (a CUDA event of this rank) is done."""
        self.later.append(_After(ev))

    def flush(self) -> None:
        while self.later:
            x = self.later[0]
            if isinstance(x, _After):
                if not self.be.done(x.ev):
                    return  # (the rest waits for the next pump)
                self.be.destroy(x.ev)
                self.later.popleft()
                continue
            self._ch.send(self.later.popleft())

    def __getattr__(self, name):
        return getattr(self._ch, name)


class MemberLockstep:
    """The lockstep side of one member (see the module doc)."""

    def __init__(self, rank, info: dict):
        self.rank = rank
        self.name = info["name"]
        self.member = int(info["member"])
        self.members = int(info["members"])
        self.leader = self.member == 0
        self.gang = info.get("gang")  # the gang arena's index: slot s of it = slot s of this member's own arena
        #: the directory's instance_main: True ("gen") = the instance claims hand-offs and holds their prompts;
        #: False ("ctx", the default) = the main copy stays on the ctx side and this member claims and holds nothing
        self.claims = bool(info.get("claims", True))
        self.outbox = []  # leader: directory messages for the next lockstep point
        self.local = []  # every member: jobs of the engine's own calls since the last point
        self.points = 0
        self.lock = threading.Lock()
        self.degrade_queued = False
        self.marked = set()  # moves of the instance whose source pages are marked (applied "moving")
        self.slow_logged = self.slow_records = 0
        self.slow_worst = 0.0  # (ms) the slowest point logged so far
        self.parts = []  # (pool thread) this member's move parts waiting for their move's mark
        #: (executor thread) the lockstep work not done yet: generators, one per job or message, in arrival order;
        #: a context member's decisions (verdicts, its start) not applied yet, in arrival order
        self.work = collections.deque()
        self.decide = collections.deque()
        #: the point's budget (leader: it cuts), and the leader's estimates [ms per verdict block, per piece, per
        #: released page] (0: not measured; with an engine wired only)
        self.items, self.budget_ms = POINT_BUDGET_ITEMS, POINT_BUDGET_MS
        self.payload_bytes = PAYLOAD_BYTES  # (leader: the payload's byte budget; 0: none)
        self.cost = [0.0, 0.0, 0.0]
        self.units_max = 0  # the most pieces one point ran
        #: (leader) the bytes of each payload it hands to the engine for its broadcast (the most: the counter
        #: lockstep_payload_bytes_max)
        self.payload_b = _Lat()
        #: this member's budget at a point (a context member's is larger: tpctx.py)
        self.units, self.release_pages, self.release_calls = UNITS, RELEASE_PAGES, RELEASE_CALLS
        #: liveness (leader): how the engine is asked for a point (``rank.engine``, the connector's, is its argument;
        #: none, as in harnesses that run the points themselves: nothing asks), the bound, and the pool thread's clock
        self.kick, self.idle_s, self.clock = engine_kick, IDLE_S, time.monotonic
        self.t_point = None  # (with an engine) when the last point ended, on that clock
        self._kicked = -1  # the point count the last kick was posted at (one kick per point)
        #: pacing (leader, executor thread; a context instance's, tpctx.py sets it): an engine loop that spins with no
        #: forward and no lockstep work runs a point at most every idle_s; work cuts the wait short (wake)
        self.pace = False
        self._woke = threading.Event()
        self._wakes = self._wakes_seen = self._nopace = 0
        self._t_payload = self._chunk_seen = None
        #: the stuck-point diagnostic (leader, with an engine wired): (point, when on ``clock``, payload bytes) of the
        #: last payload handed to the engine (executor thread), the point whose apply runs, the last point named
        self.stuck_s = STUCK_S
        self._handed = self._applying = None
        self._stuck_named = -1
        #: the agreement check: what each point decided, digested, compared at the leader (lockdigest.py)
        self.dg = lockdigest.Digests(self)

    @classmethod
    def on_ready(cls, rank, info: dict) -> bool:
        """Keep queued work across READY. True when a changed identity requires a new context member too."""
        ls = rank.lockstep
        if ls is None or (ls.name, ls.member) != (info["name"], int(info["member"])):
            rank.lockstep = cls(rank, info)
            return True
        ls.gang = info.get("gang")
        return False

    # -------------------------------------------------------------------- pool thread
    def intercept(self, m: dict) -> bool:
        """A directory message that changes pages waits for the lockstep point (leader); moves run now. True: taken."""
        t = m.get("t")
        if t == MAPS and self.rank.tpctx is not None:
            self.rank.tpctx.on_maps(m)  # (the leader's pool thread: what it plans from)
            return True
        if t == lockdigest.DIGEST:
            self.dg.on_msg(m)  # (a follower's digests, relayed to the leader)
            return True
        if (t == P.ACK and (m.get("claim") or self.rank.tpctx is not None)) or t == GO:
            with self.lock:  # (a context instance's prefill ACK changes pages too; GO starts the members)
                self.outbox.append(m)
            self.wake()
            return True
        if t == P.ORDERS:
            rest = {k: v for k, v in m.items() if k not in ("t", "moves")}
            if rest:
                if not self.leader:
                    self.rank.counters["member_orders_ignored"] += 1  # (the directory sends them to the leader)
                else:
                    with self.lock:
                        self.outbox.append(dict(rest, t=P.ORDERS))
                    self.wake()
            if m.get("moves"):
                t = time.monotonic()
                for mv in m["moves"]:
                    mv["_t_recv"] = t  # (its wait for the mark is measured from here)
                    if self.rank.owner_boot:  # (the arenas it writes as now: compared when it starts, stores.py)
                        mv["_targets"] = self.rank._write_targets(mv)
                self.parts.extend(m["moves"])
                self.start_parts()
            return True
        return False

    def start_parts(self) -> None:
        """Pool thread (under the hold lock): this member's move parts whose move is marked start; a move that does
        not name an instance move ("mv") starts at once."""
        if not self.parts:
            return
        with self.lock:
            marked = set(self.marked)
        go = [mv for mv in self.parts if mv.get("mv") is None or int(mv["mv"]) in marked]
        if not go:
            return
        self.parts = [mv for mv in self.parts if not (mv.get("mv") is None or int(mv["mv"]) in marked)]
        self.rank._on_orders({"t": P.ORDERS, "moves": go})

    def pending(self) -> bool:
        """Lockstep work waits for a point: the leader's messages, the engine's calls' jobs, pieces carried over, or
        the release queues (every member has the same: their jobs, pieces and releases are the same at every point)."""
        r = self.rank
        return bool(self.outbox or self.local or self.work or self.decide or r._to_release or r._snap_release)

    def liveness(self, timeout: float) -> float:
        """Leader, pool thread: no lockstep work waits longer than ``idle_s`` for a point. The engine runs one per
        iteration of its loop and does not iterate while it has no runnable request (every request done, or every one
        waiting for a verdict, a landing or pages that only a point gives): work waiting when no point ran for
        ``idle_s`` gets one, the engine's kick, at most one per point, when the engine's loop waits for requests (one
        that computes or iterates brings its own point). Every job, message and point wakes this thread, so it sees
        work at once. Returns the pool thread's wait, at most ``timeout`` (its next look is due by then). Every
        member's digests go out from here too (lockdigest.py)."""
        timeout = self.dg.pump(timeout)
        engine = getattr(self.rank, "engine", None)
        if engine is None or not self.leader:
            return timeout
        now = self.clock()
        if self._handed is not None and self.stuck_s > 0:
            timeout = self._stuck(now, timeout)
        if not self.pending():
            return timeout
        if self.t_point is None:
            self.t_point = now  # (no point yet: the wait starts at the first look)
        due = self.t_point + self.idle_s - now
        if due > 0 or self._kicked == self.points:
            return min(timeout, due if due > 0 else self.idle_s)
        try:
            ok = self.kick(engine)
        except Exception as exc:  # noqa: BLE001 - counted, and tried again after the next point
            ok = False
            self.rank._error("lockstep_kick", exc)
        if ok is not None:  # (None: the loop is not idle, its own next point comes; looked at again later)
            self._kicked = self.points
            self.rank.counters["lockstep_kicks" if ok else "lockstep_kicks_refused"] += 1
        return min(timeout, self.idle_s)

    def _stuck(self, now: float, timeout: float) -> float:
        """Leader, pool thread: the point last handed to the engine, if its apply has not ended after ``stuck_s``,
        is named once (STUCK_S; it decides nothing). Returns the pool thread's wait, at most until that is due."""
        n, t, nbytes = self._handed
        if self.points != n or self._stuck_named == n:
            return timeout  # (applied, or named already: the next hand-off is noted when it comes)
        late = now - t
        if late < self.stuck_s:
            return min(timeout, self.stuck_s - late)
        self._stuck_named = n
        r = self.rank
        r.counters["lockstep_stuck"] += 1
        where = ("its apply runs" if self._applying == n else
                 "its apply has not started (the engine's broadcast of it has not returned)")
        r._log("error", f"lockstep point {n} stuck: handed to the engine {late:.1f} s ago, {where}; payload {nbytes} "
                        f"bytes; {self.dg.reached(self.points - 1)}")
        return timeout

    def queue(self, msg: dict) -> None:
        """Leader, pool thread: a message for every member at the next lockstep point."""
        with self.lock:
            self.outbox.append(msg)
        self.wake()

    def queue_degrade(self, why: str) -> bool:
        """Leader, pool thread: every member degrades at the next lockstep point. False if already queued."""
        with self.lock:
            if self.degrade_queued:
                return False
            self.degrade_queued = True
            self.outbox.append({"t": DEGRADE, "why": str(why)})
        self.wake()
        return True

    def mark(self, moving, moved) -> None:
        """Lockstep point (ORDERS "moving" / "moved"): spill pages marked and unmarked, alike on every member."""
        rc = self.rank.reclaim
        for x in moving or ():
            rc.moving(int(x["id"]), P.unpack(x["slots"]))
        for i in moved or ():
            rc.moved(int(i))
        with self.lock:
            self.marked |= {int(x["id"]) for x in moving or ()}
            self.marked -= {int(i) for i in moved or ()}

    def map_arena(self, arena):
        """Global slots of the gang arena are slots of this member's own arena."""
        if self.gang is None or self.rank.own_arena is None:
            return arena
        import numpy as np

        a = np.asarray(arena, np.int64)
        return np.where(a == int(self.gang), int(self.rank.own_arena), a)

    # -------------------------------------------------------------------- executor thread, every member alike
    def payload(self) -> Optional[bytes]:
        """Leader: the directory messages queued since the last point, for the engine to broadcast (with a byte
        budget, ``payload_bytes``, the longest prefix of them that fits; the rest at the next points); None when there
        are none (the engine then adds nothing to its broadcast)."""
        if not self.leader:
            return None
        if self.pace:
            self._pace()
        with self.lock:
            out, self.outbox = self.outbox, []
        items, n = lockwire.take(out, self.payload_bytes)  # (packed, slot lists as runs: lockwire.py)
        if n < len(out):  # (the byte budget: the rest waits at the head of the queue, in its order)
            with self.lock:
                self.outbox[:0] = out[n:]
            c = self.rank.counters
            c["lockstep_payload_carried_points"] += 1
            c["lockstep_payload_carried_msgs"] += len(out) - n
            out = out[:n]
        ctrl = {}
        if self.dg.on and (out or self.local or self.work or self.decide or self.rank._to_release):
            ctrl["n"] = self.points  # (a point with work: its number, for every member's digest)
        cut = self._cut(out) if out or self.local or self.work or self.decide or self.rank._to_release else None
        if cut is not None:
            ctrl["cut"] = cut
        if ctrl:
            items.insert(0, lockwire.packed(dict(ctrl, t=CTRL)))
        raw = lockwire.join(items) if items else None
        if raw is not None:
            self._measure(len(raw))
        if self.stuck_s > 0 and getattr(self.rank, "engine", None) is not None:  # (the stuck point's diagnostic)
            self._handed = (self.points, self.clock(), len(raw) if raw else 0)
        return raw

    def _measure(self, nbytes: int) -> None:
        """Leader: a payload's size, for its distribution in the status line and the largest one's counter."""
        self.payload_b.add(nbytes)
        c = self.rank.counters
        if nbytes > c["lockstep_payload_bytes_max"]:
            c["lockstep_payload_bytes_max"] = nbytes

    def _cut(self, out: list) -> Optional[list]:
        """Leader: what this point applies at most, [decisions, pieces, release pages], when its budget binds (None:
        everything the usual counts allow fits). The point's work is known here: the decisions carried over and this
        payload's (``out``: what the payload carries, the byte budget's prefix of the queue), in order, and the pieces
        the usual count allows (the same count every member computes); decisions go first (a request's fate is the
        latency path), at least one of each kind that waits (every queue moves)."""
        dec = list(self.decide) + [m for m in out if m.get("t") in (VERDICT, GO)]
        waiting = len(self.work) + len(self.local) + len(out) - (len(dec) - len(self.decide))
        units = self.units + waiting // BACKLOG
        nv, nu, pages = len(dec), units, self.release_pages
        floor_u = 1 if waiting else 0
        if self.items > 0 and nv + nu > self.items:
            nv = min(nv, max(1, self.items - floor_u))
            nu = min(nu, max(floor_u, self.items - nv))
        cv, cu, cr = self.cost
        if self.budget_ms > 0 and (cv > 0 or cu > 0 or cr > 0):
            spend, k = 0.0, 0
            for m in dec[:nv]:
                c = cv * _weight(m)
                if k and spend + c > self.budget_ms:
                    break
                spend, k = spend + c, k + 1
            nv = k
            if cu > 0:
                nu = min(nu, max(floor_u, int((self.budget_ms - spend) / cu)))
                spend += nu * cu
            if cr > 0:
                pages = min(pages, max(RELEASE_FLOOR, int(max(0.0, self.budget_ms - spend) / cr)))
        if nv == len(dec) and nu == units and pages == self.release_pages:
            return None
        return [nv, nu, pages]

    def _slow_line(self, ms: float) -> Optional[str]:
        """Whether a slow point logs its composition (None: not; else what its line adds): one of the process's first
        SLOW_MAX, or a point slower than every point logged so far (one of at most SLOW_RECORDS such records)."""
        if self.slow_logged < SLOW_MAX:
            self.slow_logged += 1
            self.slow_worst = max(self.slow_worst, ms)
            return ""
        if ms <= self.slow_worst or self.slow_records >= SLOW_RECORDS:
            return None
        self.slow_records += 1
        self.slow_worst = ms
        return " (the slowest so far)"

    def _learn(self, weight: int, t_dec: float, pieces: int, t_work: float, pages: int, t_rel: float) -> None:
        """Leader, with an engine wired: this point's phases (s) per unit into the estimates the cut reads."""
        for i, (n, t) in enumerate(((weight, t_dec), (pieces, t_work), (pages, t_rel))):
            if n > 0:
                ms = t * 1e3 / n
                self.cost[i] = ms if self.cost[i] <= 0 else self.cost[i] + COST_EWMA * (ms - self.cost[i])

    def line(self, fmt) -> str:
        """The member's part of the status line (``fmt``: an executor timing's name -> its p50/p99/max): the point's
        duration and its phases, the leader's payload bytes (p50/p99/max), what waits, how often the budget cut a
        point."""
        c = self.rank.counters
        x = self.payload_b.summary()
        pb = f"{x['p50']:.0f}/{x['p99']:.0f}/{x['max']:.0f}" if x["n"] else "-"
        return (f" lockstep point ms {fmt('lockstep')} (work {fmt('ls_work')} release {fmt('ls_release')} lock "
                f"{fmt('ls_lock')}; payload bytes {pb}; pieces max {self.units_max} waiting {len(self.work)}, "
                f"decisions waiting {len(self.decide)}, cut points {c['lockstep_cut_points']}, digests checked "
                f"{c['lockstep_digests_checked']} diverged {c['lockstep_diverged']})")

    def wake(self) -> None:
        """Work for the next point (any thread): a paced payload stops waiting, and the next two do not wait (a
        request enqueued now is fetched by the engine's next iteration or the one after)."""
        self._wakes += 1
        self._woke.set()

    def _pace(self) -> None:
        """Leader, executor thread, before a point's payload (``pace``, with an engine wired): a loop that spins with
        no forward (no context chunk since the last point) and no lockstep work waiting runs its points at most every
        ``idle_s``, the liveness bound: the payload waits for the rest of it, cut short by any work (``wake``: a
        message or verdict for the outbox, a request enqueued). A point with no work costs nothing, but such a loop
        spins at a point a millisecond (its request broadcast, its scheduler pass over every waiting request, its
        iteration log line) while every request waits on the pool. No decision reads this wait: it only delays."""
        r = self.rank
        if getattr(r, "engine", None) is None:
            return
        if self._wakes != self._wakes_seen:
            self._woke.clear()  # (before the count is read: a wake after it still ends the next wait)
            self._wakes_seen = self._wakes
            self._nopace = 2
        chunk, self._chunk_seen = self._chunk_seen, r._t_ctx_chunk
        now = self.clock()
        last, self._t_payload = self._t_payload, now
        if self._nopace:
            self._nopace -= 1
            return
        if last is None or chunk != r._t_ctx_chunk or self.pending():
            return
        wait = last + self.idle_s - now
        if wait > 0:
            r.counters["lockstep_paced"] += 1
            self._woke.wait(wait)
            self._t_payload = self.clock()

    def _job_steps(self, job):
        """An engine call's job as lockstep work; a context member's prefill report and ctx free its own (tpctx)."""
        tp = self.rank.tpctx
        if tp is not None and job[0] == "prefill":
            return tp.prefill_steps(*job[1:])
        if tp is not None and job[0] == "adopt_ctx":
            return tp.adopt_steps(*job[1:])
        return self.rank.ls_job_steps(job)

    def _msg_steps(self, m: dict):
        """A leader's message as lockstep work (a generator of pieces)."""
        rank = self.rank
        t = m.get("t")
        if t == P.ACK and not m.get("claim") and rank.tpctx is not None:
            yield from rank.tpctx.ack_steps(m)
        elif t == P.ACK:
            yield from rank.ls_ack_steps(m)
        elif t == P.ORDERS:
            yield from rank.ls_orders_steps(m)
        elif t == VERDICT:
            yield from rank.tpctx.verdict_steps(m)
        elif t == GO:
            rank.tpctx.go()
        elif t == DEGRADE:
            failover.degrade_at_point(rank, m.get("why", ""))
        elif t == "barrier":
            rank.reclaim.barrier(int(m["bid"]))

    def apply(self, payload: Optional[bytes], release_budget: Optional[int] = None) -> None:
        """The lockstep point: the engine's own calls' jobs and the leader's messages join the work queue (in this
        order), the point runs a bounded number of its pieces, then a bounded slice of the release queue: the same on
        every member (the executor's step path does bounded work; nothing here reads a clock to decide)."""
        rank = self.rank
        self._applying = self.points  # (the stuck-point diagnostic: this point's apply runs)
        t0 = time.perf_counter()
        msgs = lockwire.unpack(payload)  # (every slot list as the leader queued it)
        ctrl = msgs.pop(0) if msgs and msgs[0].get("t") == CTRL else None
        cut = ctrl.get("cut") if ctrl is not None and not rank.degraded else None  # (degraded: everything, at once)
        ch = rank.ch
        prev = getattr(ch, "exec_side", False)
        if isinstance(ch, MemberChannel):
            ch.exec_side = True
        what = collections.Counter()  # (a slow point's composition)
        try:
            with rank._hold_lock:
                t1 = time.perf_counter()
                self.dg.begin(ctrl)
                rank.reclaim.lockstep_point()
                jobs, self.local = self.local, []
                for job in jobs:
                    self.work.append(self._job_steps(job))
                    what[f"job_{job[0]}"] += 1
                for m in msgs:
                    if m.get("t") in (VERDICT, GO):
                        self.decide.append(m)
                        what[f"msg_{m.get('t')}"] += 1
                        continue
                    if m.get("t") == P.ORDERS:
                        for k in ("drops", "release_req", "offer", "unoffer", "moving", "moved"):
                            if m.get(k):
                                what[f"orders_{k}"] += len(m[k]) if isinstance(m[k], list) else 1
                    self.work.append(self._msg_steps(m))
                    what[f"msg_{m.get('t')}"] += 1
                # a context member's verdicts and its start run whole, first, in their order: a request's fate is the
                # latency path (its activation or its next pass waits for it), each one bounded work (a landing's
                # slots and copies, a state); as many as the cut lets through, the rest at the next point
                weight = decided = 0
                while self.decide and (cut is None or decided < int(cut[0])):
                    m = self.decide.popleft()
                    weight, decided = weight + _weight(m), decided + 1
                    try:
                        for _ in self._msg_steps(m):
                            pass
                    except Exception as exc:  # noqa: BLE001 - one item's error is that item's
                        rank._error("lockstep_item", exc)
                what["decided"] = decided
                if self.decide:
                    rank.counters["lockstep_decisions_carried"] += len(self.decide)
                t2 = time.perf_counter()
                units = self.units + len(self.work) // BACKLOG
                if cut is not None:
                    units = min(units, int(cut[1]))
                    rank.counters["lockstep_cut_points"] += 1
                done = 0
                while self.work and (done < units or rank.degraded):  # (degraded: whatever is left, at once)
                    done += 1
                    try:
                        next(self.work[0])
                    except StopIteration:
                        self.work.popleft()
                    except Exception as exc:  # noqa: BLE001 - one item's error is that item's, as a job's was
                        self.work.popleft()
                        rank._error("lockstep_item", exc)
                self.units_max = max(self.units_max, done)
                what["units"] = done
                if self.work:
                    rank.counters["lockstep_carried_points"] += 1
                t3 = time.perf_counter()
                if rank.degraded:
                    failover.degrade_at_point(rank, "")  # (stragglers: whatever the engine's calls left since)
                else:
                    pages = self.release_pages if release_budget is None else int(release_budget)
                    what["released_pages"] = rank._release_some_locked(
                        pages if cut is None else min(pages, int(cut[2])), max_calls=self.release_calls)
                t4 = time.perf_counter()
                # (what this point decided, digested: its work is the same on every member, so is the decision to look)
                self.dg.end(bool(msgs or jobs or decided or done or what["released_pages"]))
        finally:
            if isinstance(ch, MemberChannel):
                ch.exec_side = prev
        ex = rank.exec_ms
        ex["ls_lock"].add((t1 - t0) * 1e3)
        if done:
            ex["ls_work"].add((t3 - t2) * 1e3)
        if what["released_pages"]:
            ex["ls_release"].add((t4 - t3) * 1e3)
        if self.leader and getattr(rank, "engine", None) is not None:  # (the cut's estimates; harnesses: none)
            self._learn(weight, t2 - t1, done, t3 - t2, what["released_pages"], t4 - t3)
        ms = (t4 - t0) * 1e3
        if ms >= SLOW_MS:
            rank.counters["lockstep_slow_points"] += 1
            record = self._slow_line(ms)
            if record is not None:
                rank._log("warning", f"slow lockstep point {self.points}{record}: {ms:.2f} ms (lock "
                                     f"{(t1 - t0) * 1e3:.2f}, queue {(t2 - t1) * 1e3:.2f}, work {(t3 - t2) * 1e3:.2f}, "
                                     f"release {(t4 - t3) * 1e3:.2f}; payload {len(payload) if payload else 0} "
                                     f"bytes): {dict(what)}")
        self.points += 1
        self._applying = None
        if getattr(rank, "engine", None) is not None:  # (the liveness bound's clock: liveness)
            self.t_point = self.clock()
        rank.counters["lockstep_points"] += 1
        if msgs:
            rank.counters["lockstep_msgs"] += len(msgs)
        if hasattr(ch, "wake"):
            ch.wake()
