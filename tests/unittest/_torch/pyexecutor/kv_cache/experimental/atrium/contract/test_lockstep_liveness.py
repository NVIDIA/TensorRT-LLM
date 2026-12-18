"""The lockstep liveness contract: no lockstep work
depends on the engine having a runnable request. Every class with lockstep groups is held to it: C4 (attention-TP
generation instances, tests/tp_harness.py) and C5 / C6 (attention-TP context instances, tp_ctx_harness.py).

The engine runs a lockstep point once per iteration of its loop, and an engine with no runnable request does not
iterate: TensorRT-LLM's rank 0 blocks on its request queue (every request done, or every one waiting on the pool: its
verdict, its landing, pages only a point gives). ``IdleEngine`` is that engine: the harness's loop goes on as time
(each look a ``STEP`` of the members' clock), and a point runs only for an item in rank 0's queue, the leader's kick.
Each case idles a group while one kind of lockstep work is queued -- a decision of the leader's for a request (a
context instance's verdict, a generation instance's claim ACK), pieces of the engine's calls' jobs carried over
several points, drops of held pages -- and asserts that every point the work waited for came within the bound and
that the members stayed in step.

Its other side, for context instances (tpctx.PACE): a loop that spins with no forward and no lockstep work (every
request waiting on the pool) runs a point at most every bound, and any work or request ends the wait."""

import contextlib
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from test_tep_ctx import conversation  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from tp_ctx_harness import TepCtxDeployment  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402

#: the members' clock per look of the engine's loop, and the liveness bound (s)
STEP, BOUND = 0.005, 0.02


def waiting(r) -> bool:
    """Lockstep work of member ``r`` waits for a point: the leader's messages, the engine's calls' jobs, pieces and
    decisions carried over, the release queues."""
    ls = r.lockstep
    return bool(ls.outbox or ls.local or ls.work or ls.decide or r._to_release or r._snap_release)


class FakeWait:
    """A paced payload's wait (lockstep.py ``_pace``) on the members' clock: it advances it, unless woken."""

    def __init__(self, eng):
        self.eng, self.flag = eng, False

    def set(self):
        self.flag = True

    def clear(self):
        self.flag = False

    def wait(self, t):
        if not self.flag:
            self.eng.t += t
            self.eng.paced.append(t)
        return self.flag


class IdleEngine:
    """An engine with no runnable request (see the module doc). ``point`` runs one lockstep point on every member;
    ``points_at`` and ``waits`` record when each kicked point ran and how long the work it served had waited."""

    def __init__(self, members, point):
        self.t, self.items, self.point = 100.0, 0, point
        self.members = members
        self.points_at, self.waits, self.paced = [], [], []
        self._since = None  # when this loop first saw the leader's work waiting
        for r in members:
            r.engine = self
            r.lockstep.kick = IdleEngine._kick
            r.lockstep.clock = lambda: self.t
            r.lockstep.idle_s = BOUND
            r.lockstep._woke = FakeWait(self)

    @staticmethod
    def _kick(engine) -> bool:
        engine.items += 1
        return True

    def tick(self, *_):
        """One look of the engine's loop: blocked on its request queue unless an item came."""
        if self._since is None and waiting(self.members[0]):
            self._since = self.t
        self.t += STEP
        if self.items:
            self.items = 0
            if self._since is not None:
                self.waits.append(self.t - self._since)
            self.points_at.append(self.t)
            self._since = None
            self.point()

    @contextlib.contextmanager
    def idle(self, d):
        """The harness's lockstep points are this engine's for the block: none unless kicked."""
        real = d.lockstep_point
        d.lockstep_point = self.tick
        try:
            yield
        finally:
            d.lockstep_point = real

    def run(self, d, seconds: float):
        """Time passing on an idle group: the pool threads pump, the engine's loop looks at its queue."""
        for _ in range(int(seconds / STEP)):
            for r in d.ranks.values():
                r.pump(0)
            self.tick()

    def check(self, bound: float = BOUND):
        assert self.points_at, "the idle group never got a point"
        assert max(self.waits) <= bound + 2 * STEP + 1e-9, (self.waits, bound)  # (a look of each loop)
        assert not any(waiting(r) for r in self.members), "work still waits for a point"
        assert self.members[0].counters["lockstep_kicks"] == len(self.points_at)


def _ctx_group(members):
    d = TepCtxDeployment(instances=2, members=members)
    group = d.groups[1]
    eng = IdleEngine(group, lambda: TepCtxDeployment.lockstep_point(d, 1))
    return d, group, eng


def _ctx_case(members, case):
    d, group, eng = _ctx_group(members)
    inst, lead = d.insts[1], group[0]
    if case == "decision":
        # a request activated on every member; its lookup, its plan and its land verdict come while nothing runs
        p = conversation(71, 2)
        d.turn(0, p[0])
        tokens = np.asarray(p[1], np.int64)
        d.remember(tokens)
        d.rid += 1
        rid = d.rid
        with inst.step():
            for r in group:
                r.exec_admit(rid, "dec", tokens, len(tokens), None, None, False)
        with eng.idle(d):
            eng.run(d, 0.5)
        with inst.step():
            assert [bool(r.exec_pending([rid])) for r in group] == [False] * members
        assert lead.counters["tp_verdict_land"] == 1 and all(r.counters["ready_hit"] == 1 for r in group)
        cid, m, _ = d.finish(1, rid, "dec", tokens)
        d.ctx_free(1, rid, cid)
    elif case == "pieces":
        # the last request's take_over: its hold and dedupe, a piece a point (one piece a point here), then idle
        for r in group:
            r.lockstep.units = 1
        rid, ref, cid, m, _ = d.ctx_request(1, conversation(72, 1, first=64)[0])
        with inst.step():
            kept = [r.exec_adopt(rid, c) for r, c in zip(group, inst.caches[cid])]
            for k, c in zip(inst.members, inst.caches[cid]):
                c.detached = True
        del inst.caches[cid]
        assert all(kept) and all(r.lockstep.local for r in group)
        with eng.idle(d):
            eng.run(d, 0.5)
        assert len(eng.points_at) >= 3  # (several points, each one kicked)
        assert len({len(r._holds) for r in group}) == 1 and lead._holds
    else:
        # pages held at rest; the leader claims room and the directory demotes them: the moves' marks, the parts and
        # the drops all wait for points while nothing runs
        for c in range(3):
            d.turn(1, conversation(300 + c, 1, first=64)[0])
        held = lead._held_blocks
        assert held > 0
        page = lead.be.page_bytes(lead.fa_lg)
        with eng.idle(d):
            lead._send_free(shortfall=int(lead.be.free_bytes()[lead.fa_lg] + 30 * page))
            eng.run(d, 0.5)
        assert d.svc.counters["drop_gpu_ctx_fa_moved"] > 0
        assert len({r._held_blocks for r in group}) == 1 and lead._held_blocks < held
    eng.check()
    d.pump()
    d.check()


def _gen_case(members, case):
    d = TepDeployment(members=members, gen_pool=True, stay=True, instance_main="gen")
    eng = IdleEngine(d.members, lambda: TepDeployment.lockstep_point(d))
    lead = d.members[0]
    rc = d.ctx(0)
    conv = toks(1700, 33)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    if case == "decision":
        # the hand-off's claim: its registration on every member and the directory's ACK wait for points
        with eng.idle(d):
            grid, cid = d.handoff(rc, c, None, ref, conv)
            eng.run(d, 0.5)
        assert lead.counters["claims"] == 1 and not lead.lockstep.outbox
        d.ctx_free(rc, rid, c)
        d.gen_end(grid)
    elif case == "pieces":
        # the decode's end: every member's hold of the request, in pieces over several points, while nothing runs
        grid, cid = d.handoff(rc, c, None, ref, conv)
        d.ctx_free(rc, rid, c)
        for r in d.members:
            r.lockstep.units = 1
        with eng.idle(d):
            d.gen_end(grid)
            eng.run(d, 0.5)
        assert len(eng.points_at) >= 2
        assert len({len(r._holds) for r in d.members}) == 1
    else:
        # the instance's held pages at rest; the leader claims room and the directory takes them back while nothing
        # runs: the drops wait for points
        grid, cid = d.handoff(rc, c, None, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(grid)
        held = lead._held_blocks
        assert held > 0
        page = lead.be.page_bytes(lead.fa_lg)
        with eng.idle(d):
            lead._send_free(shortfall=int(lead.be.free_bytes()[lead.fa_lg] + 200 * page))
            eng.run(d, 0.5)
        assert len({r._held_blocks for r in d.members}) == 1 and lead._held_blocks < held
    eng.check()
    d.hub.tick()
    d.pump()
    d.check()


@pytest.mark.parametrize("case", ["decision", "pieces", "drops"])
@pytest.mark.parametrize("cls", ["C4", "C5", "C6"])
def test_lockstep_work_needs_no_runnable_request(cls, case):
    if cls == "C4":
        _gen_case(4, case)
    else:
        _ctx_case(4 if cls == "C5" else 8, case)


def test_no_kick_while_points_come_or_nothing_waits():
    # the engine iterating (a point every look) or nothing queued: the leader never asks for a point
    d, group, eng = _ctx_group(4)
    d.turn(1, conversation(73, 1)[0])
    eng.run(d, 0.2)  # (nothing waits)
    assert not eng.points_at and not group[0].counters["lockstep_kicks"]
    group[0]._send_free(shortfall=int(1e12))  # (work comes, and the engine runs its points itself)
    for _ in range(40):
        for r in d.ranks.values():
            r.pump(0)
        eng.t += STEP
        d.lockstep_point()
    assert not eng.items and not group[0].counters["lockstep_kicks"]
    d.check()


def test_a_loop_that_is_not_waiting_for_requests_is_not_kicked():
    # the kick is for a loop blocked on its request queue: one that computes (a long forward) brings its own point, so
    # nothing is posted while it does; once it waits, the kick comes
    d, group, eng = _ctx_group(4)
    lead = group[0]
    for r in group:
        r.lockstep.units = 1
    rid, ref, cid, m, _ = d.ctx_request(1, conversation(74, 1, first=64)[0])
    with d.insts[1].step():
        for r, c in zip(group, d.insts[1].caches[cid]):
            r.exec_adopt(rid, c)
            c.detached = True
    del d.insts[1].caches[cid]
    busy = [True]
    for r in group:
        r.lockstep.kick = lambda e: None if busy[0] else IdleEngine._kick(e)
    with eng.idle(d):
        eng.run(d, 0.2)
        assert not eng.points_at and not lead.counters["lockstep_kicks"] and waiting(lead)
        busy[0], eng._since = False, None  # (the loop waits for requests from now on: the bound runs from here)
        eng.run(d, 0.5)
    eng.check()
    d.pump()
    d.check()


# ------------------------------------------------------------------ pacing an idle context instance's loop (tpctx.PACE)
LOOK = 0.0006  # one iteration of a loop that runs no forward (measured on hardware: 0.6 ms)


def _spin(d, eng, seconds, i=1):
    """The engine's loop with every request waiting on the pool: it iterates without a forward, a point each time."""
    n, end = 0, eng.t + seconds
    while eng.t < end:
        for r in d.ranks.values():
            r.pump(0)
        eng.t += LOOK
        TepCtxDeployment.lockstep_point(d, i)
        n += 1
    return n


def _parked(d, group, n=3):
    """``n`` requests activated on instance 1 whose landings wait in the leader's queue (held back: nothing lands)."""
    for r in group:
        r.land_hw = -1.0
        r.land_queue_s = 1e9
    convs = [conversation(90 + c, 2) for c in range(n)]
    for c in convs:
        d.turn(0, c[0])
    for c in convs:
        d.admit(1, c[1])
    d.pump()
    assert group[0].counters["landings_queued"] == n and not group[0].lockstep.pending()


@pytest.mark.parametrize("pace", [True, False])
def test_an_idle_context_instance_runs_its_points_at_the_liveness_bound(pace):
    # every request waits on the pool and nothing waits for a point: the loop spins with no forward. Paced, it runs a
    # point at most every BOUND (the payload waits on the leader); off, one every look
    d, group, eng = _ctx_group(4)
    _parked(d, group)
    for r in group:
        r.lockstep.pace = pace
    lead = group[0]
    points, paced = lead.lockstep.points, lead.counters["lockstep_paced"]
    eng.paced.clear()
    looks = _spin(d, eng, 1.0)
    ran = lead.lockstep.points - points
    if pace:
        assert 0.8 / BOUND <= ran <= 1.2 / BOUND, ran  # (about 50 a second, where the loop looked 50 times)
        assert lead.counters["lockstep_paced"] > paced and max(eng.paced) <= BOUND
    else:
        assert ran == looks and ran > 0.9 / LOOK and lead.counters["lockstep_paced"] == paced
    assert all(r.lockstep.points == lead.lockstep.points for r in group)
    d.check()


def test_work_and_requests_cut_a_paced_wait_short():
    d, group, eng = _ctx_group(4)
    _parked(d, group)
    lead, ls = group[0], group[0].lockstep
    _spin(d, eng, 0.1)
    assert eng.paced  # (pacing)

    def waited():
        n = len(eng.paced)
        _spin(d, eng, LOOK / 2)  # (one look)
        return len(eng.paced) > n

    assert waited()
    ls.wake()  # (a request enqueued: its next iteration and the one after fetch it at once)
    assert not waited() and not waited() and waited()
    lead._t_ctx_chunk += 1.0  # (a context chunk ran since the last point: a forward, not a spin)
    assert not waited()
    assert waited()
    ls.outbox.append({"t": "noop"})  # (work for the point, put there without a wake)
    assert not waited()
    d.check()


def test_a_wake_interrupts_a_paced_wait_at_once():
    # the real wait: a payload pacing for 5 s returns as soon as work comes
    import threading
    import time

    d, group, eng = _ctx_group(4)
    _parked(d, group)
    ls = group[0].lockstep
    ls._woke, ls.clock, ls.idle_s = threading.Event(), time.monotonic, 5.0
    ls.payload()  # (the first look: no wait)
    threading.Timer(0.05, ls.wake).start()
    t0 = time.monotonic()
    ls.payload()
    assert time.monotonic() - t0 < 2.0
