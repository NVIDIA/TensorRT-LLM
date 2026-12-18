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
"""Lockstep agreement, checked: the members of a
lockstep group decide alike at every point, or the instance fails fast instead of hanging in a collective.

The members of an attention-TP instance (lockstep.py) apply the same work at the same points, so after each point
every member's view of what the engine reads from atrium is the same. A member whose view differs (its pool thread
overrode a state a point decided, an item failed on it alone) schedules differently, and the instance's next forward
waits for members that never run it: on hardware a silent hang. Here every member says what each point decided, and
the leader compares.

- **The decided view** (``view``): per request the engine's gate reads (a context member: schedulable or not, and the
  prompt blocks its landing holds; a verdict kept for a request not active yet), the claims a generation member
  registered and its requests, and the member's pool totals (holds, held blocks, the release queue, the work carried
  over; a decision carried over shows in its request when a point applies it). Every member computes it from what only lockstep points and the engine's own calls change.
- **Digests**: at a point that did work (its payload, the engine's calls' jobs, pieces, releases: the same on every
  member) each member takes the changes of its view since its last one, in a canonical sorted form, and hashes them
  (8 bytes). A point with no change has no digest; a point that did no work is not looked at (nothing changed it).
- **Point numbers**: the leader's payload of a point with work carries its point count (``lockstep.CTRL``), and each
  member numbers its points from it: the same number for the same point on every member.
- **The way back**: the lockstep broadcast runs leader -> members only, so a follower's digests go to the directory
  over its own channel and the directory relays them to the leader (``tp_digest``). A follower sends while its points
  do work, at most one message per ``send_s``: its digests since the last one and the point it reached (``upto``: a
  point it has no digest of is the empty one, so a follower that missed a decision is found too). A digest carries
  its changes while they are few (``SET_MAX``), for the log.
- **The comparison** (leader, pool thread): once both the leader and a follower reached a point, their digests of it
  must be equal (no digest is the empty one). A difference fails the instance at once: both decided sets (or their
  difference) in the log, ``lockstep_diverged`` counted, and the instance lost through the path an instance loss takes
  (failover.lose_instance: the directory drops it now, every member degrades at the next point, its requests compute).
- **The gate**: a context member's scheduler gate (exec_pending) answers from the state, and a pool-thread override
  of a decided state reaches the engine there before any later point could show it. Each gate pass therefore checks
  its answers for the requests the last point saw against what that point decided: a difference is reported at once
  (``lockstep_gate_overridden``; the leader fails the instance on it). In a correct run nothing but a point changes a
  known request's state, so the check never trips.

Cost: a point that did work walks the member's live context requests (a few hundred at most, a dict each), compares
two sets of request ids and hashes its changes; a gate pass reads one dict entry per candidate. A follower sends at
most one message per ``send_s`` (10 a second; the directory relays each), and only while its points do work.
"""

import collections
import hashlib
import os
import threading
from typing import Optional

import msgpack

from . import failover

__all__ = ["DIGEST", "Digests", "ON"]

#: TRTLLM_ATRIUM_LOCKSTEP_DIGEST (1; 0: off): the agreement check of a lockstep group's members
ON = os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_DIGEST", "1") == "1"
#: a follower's digests (follower -> directory -> leader): {"since", "upto", "pts": [[n, digest, changes or None]],
#: "gate": [[n, [[request, decided ready, answered ready, state]]]]}; the directory adds "member"
DIGEST = "tp_digest"
#: a follower's pool thread sends what waits at most this often (a gate report at once): every digest names its
#: point, so a later send only batches; it bounds the directory's relays to 10 a second per follower
SEND_S = 0.1
#: a digest carries its changes while they are this many at most (the leader logs the difference with them)
SET_MAX = 32
#: the leader keeps its own digests of this many points at most while a follower lags (older ones are not compared)
KEEP = 8192
#: the digest of no change
EMPTY = 0
#: at most this many divergence and gate lines per process
LOG_MAX = 20


def digest(changes: list) -> int:
    """A canonical form's hash: the changes sorted by key, packed, 63 bits of blake2b (an unsigned int64 on the
    wire); never EMPTY."""
    h = hashlib.blake2b(msgpack.packb(changes, use_bin_type=True), digest_size=8).digest()
    return (int.from_bytes(h, "big") >> 1) or 1


class Digests:
    """The agreement check of one member (``MemberLockstep.dg``; see the module doc)."""

    def __init__(self, ls):
        self.ls = ls
        self.rank = ls.rank
        self.on = ON
        self.send_s = SEND_S
        self.lock = threading.Lock()
        #: (executor thread) this point's number in the leader's count (None until a stamped payload), the first point
        #: this member numbered (its view taken before that point's work), and its view at its last digest
        self.n: Optional[int] = None
        self.since: Optional[int] = None
        self.base = None
        self.gen_refs = {}  # request id -> its request of the generation requests in ``base``
        #: (under lock) the last point applied; a follower's digests and gate reports waiting for its pool thread
        self.upto: Optional[int] = None
        self.out = []
        self.gate_out = []
        self.fresh = False  # (a follower) a point did work since its last send: the leader learns how far it is
        self.worked: Optional[int] = None  # (executor thread) the last numbered point that did work
        self.t_sent: Optional[float] = None
        #: leader: its own digests by point {n: (digest, changes)}, oldest first; per follower {"since", "upto",
        #: "done", "q"}; the newest point dropped from ``mine`` unchecked
        self.mine = collections.OrderedDict()
        self.peers = {}
        self.pruned = -1
        self.diverged = False
        self.logged = 0

    # ------------------------------------------------------------------ executor thread, every member alike
    def view(self):
        """(context requests {request id: (request, schedulable, prompt blocks held)}, verdicts kept {request:
        verdict}, generation request ids, claims registered, pool totals)."""
        r, ls = self.rank, self.ls
        ctx = {}
        for st in list(r._ctx.values()):
            ready = st.state == "ready"
            ctx[st.rid] = (st.ref, ready, int(st.q) if ready and st.rs is not None and not st.started else 0)
        tp = r.tpctx
        kept = {ref: str(v.get("v")) for ref, v in list(tp.early_verdicts.items())} if tp is not None else {}
        pool = (len(r._holds), int(r._held_blocks), len(r._to_release), len(ls.work))
        return ctx, kept, frozenset(r._gen), frozenset(r._gen_by_ref), pool

    def changes(self, old, new) -> list:
        """What changed between two views: [key, value] (None: gone), sorted."""
        out = []
        if old[0] != new[0]:
            a, b = old[0], new[0]
            for rid in a.keys() | b.keys():
                x, y = a.get(rid), b.get(rid)
                if x != y:
                    out.append(["r:" + (y or x)[0], None if y is None else [y[1], y[2]]])
        if old[1] != new[1]:
            a, b = old[1], new[1]
            out.extend(["v:" + ref, b.get(ref)] for ref in a.keys() | b.keys() if a.get(ref) != b.get(ref))
        if old[2] != new[2]:
            gen = self.rank._gen
            for rid in new[2] - old[2]:
                g = gen.get(rid)
                self.gen_refs[rid] = g.ref if g is not None else str(rid)
                out.append(["g:" + self.gen_refs[rid], 1])
            for rid in old[2] - new[2]:
                out.append(["g:" + self.gen_refs.pop(rid, str(rid)), None])
        if old[3] != new[3]:
            out.extend(["c:" + ref, 1] for ref in new[3] - old[3])
            out.extend(["c:" + ref, None] for ref in old[3] - new[3])
        if old[4] != new[4]:
            out.append(["pool", list(new[4])])
        out.sort(key=lambda e: (e[0], repr(e[1])))
        return out

    def begin(self, ctrl: Optional[dict]) -> None:
        """The start of a lockstep point (under the hold lock, before its work): its number (the leader's, from a
        stamped payload, or the last one's next). A member's first numbered point takes its view here, before the
        point's work, so that point's own work is digested too."""
        if not self.on:
            return
        if ctrl is not None and "n" in ctrl:
            n = int(ctrl["n"])
            if self.n is not None and n != self.n + 1:
                self.rank.counters["lockstep_digest_renumbered"] += 1  # (a member that missed points)
            self.n = n
        elif self.n is not None:
            self.n += 1
        else:
            return  # (no stamp yet: nothing is numbered)
        if self.base is None:
            self.since = self.n
            self.base = self.view()
            for rid in self.base[2]:
                g = self.rank._gen.get(rid)
                self.gen_refs[rid] = g.ref if g is not None else str(rid)

    def end(self, worked: bool) -> None:
        """The end of a lockstep point (under the hold lock): when it did work, the digest of what changed in this
        member's view since its last one."""
        if not self.on or self.n is None:
            return
        entry = None
        if worked:
            new = self.view()
            ch = self.changes(self.base, new)
            if ch:
                entry = (digest(ch), ch)
            self.base = new
        with self.lock:
            if entry is not None:
                if self.ls.leader:
                    self.mine[self.n] = entry
                else:
                    self.out.append([self.n, entry[0], entry[1] if len(entry[1]) <= SET_MAX else None])
                    if len(self.out) > KEEP:
                        self.out.pop(0)  # (a channel that cannot send: the oldest are not compared)
                        self.rank.counters["lockstep_digest_dropped"] += 1
            self.upto = self.n
            self.fresh = self.fresh or (worked and not self.ls.leader)
            if worked:
                self.worked = self.n

    def gate(self, rids, held) -> None:
        """A context member's scheduler gate (exec_pending; ``held``: the candidates it holds back): an answer for a
        request the last point saw that differs from what the point decided is an override from outside a point,
        reported at once (the engine schedules on this answer now)."""
        base = self.base
        if base is None or self.diverged:
            return
        known = base[0]
        bad = None
        for rid in rids:
            x = known.get(rid)
            if x is not None and x[1] == (rid in held):
                st = self.rank._ctx.get(rid)
                bad = bad or []
                bad.append([x[0], x[1], not x[1], getattr(st, "state", None)])
        if bad is None:
            return
        r = self.rank
        r.counters["lockstep_gate_overridden"] += len(bad)
        if self.logged < LOG_MAX:
            self.logged += 1
            r._log("error", f"lockstep gate after point {self.n}: decided at the point and answered otherwise "
                            f"(request, decided schedulable, answered schedulable, state): {bad[:8]}")
        with self.lock:
            self.gate_out.append([self.n, bad])
        if hasattr(r.ch, "wake"):
            r.ch.wake()

    # ------------------------------------------------------------------ pool thread
    def pump(self, timeout: float) -> float:
        """Every pump of a member's pool thread: a follower sends its digests (at most one message per ``send_s``,
        a gate report at once); the leader compares what came in and fails the instance on its own gate reports.
        Returns the pool thread's wait, at most ``timeout``."""
        if not self.on:
            return timeout
        if self.ls.leader:
            with self.lock:
                gate, self.gate_out = self.gate_out, []
            for n, bad in gate:
                self.fail(n, 0, f"the leader's gate answered against point {n}: {bad[:8]}")
            if self.peers:
                self.resolve()
            return timeout
        with self.lock:
            if not self.fresh and not self.gate_out:
                return timeout  # (no point did work since the last send: nothing new to compare)
            urgent = bool(self.gate_out)
        if self.send_s > 0 and not urgent:
            now = self.ls.clock()
            if self.t_sent is not None and now - self.t_sent < self.send_s:
                return min(timeout, self.t_sent + self.send_s - now)
            self.t_sent = now
        with self.lock:
            out, self.out = self.out, []
            gate, self.gate_out = self.gate_out, []
            self.fresh = False
            msg = {"t": DIGEST, "since": self.since, "upto": self.upto, "pts": out}
        if gate:
            msg["gate"] = gate
        self.rank.ch.send(msg)
        self.rank.counters["lockstep_digests_sent"] += 1
        return timeout

    def on_msg(self, m: dict) -> None:
        """Leader: a follower's digests, relayed by the directory."""
        if not self.on or not self.ls.leader or self.diverged:
            return
        k = int(m.get("member", -1))
        for n, bad in m.get("gate") or ():
            self.fail(n, k, f"member {k}'s gate answered against point {n} (request, decided schedulable, answered "
                            f"schedulable, state): {bad[:8]}")
            return
        if m.get("since") is None:
            return
        p = self.peers.get(k)
        if p is None or int(m["since"]) != p["since"]:  # (its first message, or a new alignment of it)
            since = int(m["since"])
            # (aligned at the leader's own first point: compared from that point's work on; a follower aligned later
            # took its first view at a point whose engine calls before it the leader's view had already seen)
            p = self.peers[k] = {"since": since, "upto": -1, "done": since - 1 if since == self.since else since,
                                 "q": collections.deque()}
        p["q"].extend(m.get("pts") or ())
        if m.get("upto") is not None:
            p["upto"] = max(p["upto"], int(m["upto"]))
        self.resolve()

    def resolve(self) -> None:
        """Leader: every point both it and a follower reached, compared; then its own digests every follower passed
        are let go."""
        with self.lock:
            upto, mine = self.upto, dict(self.mine)
        if upto is None:
            return
        for k, p in self.peers.items():
            limit = min(p["upto"], upto)
            if limit <= p["done"]:
                continue
            lo = max(p["done"], self.since - 1 if self.since is not None else -1, self.pruned)
            theirs = {}
            while p["q"] and int(p["q"][0][0]) <= limit:
                n, d, ch = p["q"].popleft()
                theirs[int(n)] = (int(d), ch)
            for n in sorted({n for n in theirs if n > lo} | {n for n in mine if lo < n <= limit}):
                a, b = mine.get(n, (EMPTY, [])), theirs.get(n, (EMPTY, []))
                self.rank.counters["lockstep_digests_checked"] += 1
                if a[0] != b[0]:
                    self.fail(n, k, self.difference(n, k, a[1], b[1]))
                    return
            p["done"] = limit
        n_members = int(self.ls.members)
        with self.lock:
            if len(self.peers) >= n_members - 1:
                low = min(p["done"] for p in self.peers.values())
                while self.mine and next(iter(self.mine)) <= low:
                    self.mine.popitem(last=False)
            while len(self.mine) > KEEP:
                n, _ = self.mine.popitem(last=False)
                self.pruned = max(self.pruned, n)
                self.rank.counters["lockstep_digest_dropped"] += 1

    def reached(self, mine: int) -> str:
        """Leader, pool thread (the stuck-point diagnostic, lockstep.py ``_stuck``): each member's last point as the
        leader knows it (``mine``: its own), and the members behind: a follower whose last report is before the
        leader's last point with work. A follower reports after points with work, at most every ``send_s``, so one
        that applied them all and reported is there; one behind is behind, its reports are lost, or its pool thread
        does not run."""
        if not self.on:
            return "the members' points are not known (TRTLLM_ATRIUM_LOCKSTEP_DIGEST=0)"
        parts, behind = [f"member 0 (the leader) at {mine}"], []
        worked = self.worked
        for k in range(1, int(self.ls.members)):
            p = self.peers.get(k)
            upto = None if p is None or p["upto"] < 0 else int(p["upto"])
            late = worked is not None and (upto is None or upto < worked)
            if late:
                behind.append(k)
            parts.append(f"member {k} " + ("no report" if upto is None else f"at {upto}") + (" (behind)" if late else ""))
        return (f"last points as the leader knows them: {'; '.join(parts)}; behind its last point with work "
                f"({worked}): {behind}")

    @staticmethod
    def difference(n: int, k: int, mine: list, theirs: Optional[list]) -> str:
        """Both decided sets of point ``n`` and where they differ (the follower's set when it came with its
        digest)."""
        if theirs is None:
            return f"point {n}: the leader's changes {mine[:SET_MAX]}; member {k}'s were too many to carry"
        a, b = {e[0]: e[1] for e in mine}, {e[0]: e[1] for e in theirs}
        diff = [[key, a.get(key, "-"), b.get(key, "-")] for key in sorted(a.keys() | b.keys())
                if a.get(key, "-") != b.get(key, "-")]
        return (f"point {n}: differs on (key, leader, member {k}) {diff[:SET_MAX]}; the leader's changes "
                f"{mine[:SET_MAX]}; member {k}'s {theirs[:SET_MAX]}")

    def fail(self, n, k: int, why: str) -> None:
        """Leader: the members disagree. The instance fails at once (failover.lose_instance) instead of hanging in
        its next collective."""
        if self.diverged:
            return
        self.diverged = True
        r = self.rank
        r.counters["lockstep_diverged"] += 1
        if self.logged < LOG_MAX:
            self.logged += 1
            r._log("error", f"lockstep diverged: {why}")
        failover.lose_instance(r, f"lockstep diverged at point {n} (member {k})")
