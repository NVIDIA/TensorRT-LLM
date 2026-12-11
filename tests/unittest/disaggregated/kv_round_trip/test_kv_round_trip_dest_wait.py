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
"""CPU tests of the bounded destination wait, the first rank's FA-room rung and the group drop.

Settings: ``KvRoundTripConfig.dest_wait_ms``, ``fa_room_rung``, ``group_drop``.

- A pipeline follower has no GPU rung: a return the reserve and the worker budget cannot serve at the executor
  rung is dropped today, although the budget frees as soon as the return in flight lands. With the wait, the
  follower retries every iteration until its deadline and lands the return instead.
- The first rank's GPU rung asks for the room of a whole context chunk in every pool group; with the FA-room
  rung it asks for full-attention slots only.
- With the group drop, the first rank gives its copy back instead of landing a return some follower dropped.

Copies are deferred (``defer_copies``) so that a return stays in flight, and so holds its worker budget, for
as many executor iterations as a test needs.
"""

import dataclasses
import os
import sys
import threading
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState
runtime = F.round_trip_module("runtime")
transport_return_path = F.round_trip_module("transport_return_path")

TPB = 32
# 2048 MB of worker budget in 256 KiB slots; the fake reserve holds 64 slots, so a large return misses it.
# release_cap 0: a rank releases a chain larger than its worker budget too (HUGE).
BASE = {
    "worker_alloc": True,
    "worker_alloc_mb": 2048,
    "reserve_mb": 1,
    "release_cap": 0,
}
BUDGET = 8192
GIANT = 5000
HUGE = 9000  # larger than the worker budget: only a GPU rung can serve it
DT = 0.05
NEW_KEYS = ("dest_wait", "dest_rung", "fa_room", "land_wall", "dropped_group")


def _pair(n_ctx=2, defer=True, kv_kwargs=None, **config_kwargs):
    kw = dict(BASE)
    kw.update(config_kwargs)
    return F.make_pair(
        n_ctx=n_ctx,
        n_gen=1,
        pp=n_ctx > 1,
        config_kwargs=kw,
        loopback_kwargs={"defer_copies": defer},
        kv_kwargs=kv_kwargs,
    )


def _start(p, rid, n_blocks):
    """Plan and snapshot on every stage, track on the generation side, release on every stage."""
    n_prompt = n_blocks * TPB - 5
    table = np.arange(n_blocks, dtype=np.int64) + 100
    for c in p.ctx:
        c.ctx_plan(rid, F.kv_cache(n_blocks), n_prompt, gen_instance="gen")
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(len(p.gen))})
    caches = []
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], n_prompt, table)
        g.gen_mark_verified(rid, True)
        caches.append(F.kv_cache(n_blocks))
    for c in p.ctx:
        c.ctx_release(rid)
    return caches


class Rig:
    """Steps every core once per iteration.

    ``lag``: follower reports reach the first rank one iteration late (the lagged consensus); the first
    rank's decisions reach the followers in the same iteration.
    """

    def __init__(self, p, lag=False):
        self.p = p
        self.lag = lag
        self._buf = []

    def round(self):
        p = self.p
        if len(p.ctx) < 2:
            return
        decision = p.ctx[0].pp_decision()
        for c in p.ctx[1:]:
            c.pp_apply(decision)
        reports = [(st, c.pp_report()) for st, c in enumerate(p.ctx[1:], start=1)]
        if self.lag:
            reports, self._buf = self._buf, reports
        for st, rep in reports:
            p.ctx[0].pp_accept_report(st, rep)

    def free(self, returns):
        for rid, caches in returns:
            for g, cache in zip(self.p.gen, caches):
                g.gen_free(rid, cache, "finished")

    def finish(self, pred=lambda ctx_rank, rid: True):
        """Complete the deferred copies ``pred(ctx_rank, rid)`` selects."""
        lb = self.p.lb
        with lb._lock:
            go = [x for x in lb._pending_copies if pred(x[0], x[2])]
            lb._pending_copies = [x for x in lb._pending_copies if not pred(x[0], x[2])]
        for ctx_rank, gen_rank, rid in go:
            lb._finish_copy(ctx_rank, gen_rank, rid)
        return len(go)

    def step(self, n=1, dt=DT):
        p = self.p
        for _ in range(n):
            p.clock.t += dt
            p.lb.pump()
            for c in p.ctx:
                c.ctx_step()
            self.round()
            p.lb.pump()
            for g in p.gen:
                g.gen_step()


def _fields(line):
    return dict(f.split("=", 1) for f in line.split() if "=" in f)


def _no_leak(c):
    assert len(c.ledger) == 0 and not c._done and not c._failed and not c._orphans
    assert not c._wait_dest and c._worker_used == 0 and not c._worker_dests


def _gen_closed(p, n):
    g = p.gen[0]
    assert g.stats["closed"] == n and not g.stats["unexpected_quarantine"] and len(g.ledger) == 0


# ---- knobs -----------------------------------------------------------------------------------------------


def test_wait_is_off_on_a_tensor_parallel_core():
    p = F.make_pair(
        n_ctx=2,
        config_kwargs={"dest_wait_ms": 1500},
        tp_allgather=lambda r: lambda local: [local, local],
    )
    assert p.ctx[0].tp_size == 2 and not p.ctx[0].dest_wait_on
    assert _pair(n_ctx=1, dest_wait_ms=1500).ctx[0].dest_wait_on


# ---- the follower waits for its worker budget and lands -----------------------------------------------


def _two_giants_over_the_worker_budget(p, rig, finish_after=4):
    """Two giants: the second exceeds every rank's worker budget while the first is in flight."""
    a = _start(p, 7, GIANT)
    b = _start(p, 8, GIANT)
    rig.round()
    rig.free([(7, a), (8, b)])
    rig.step(finish_after)
    rig.finish(lambda r, rid: rid == 7)
    for _ in range(12):
        rig.step()
        rig.finish()


def test_follower_waits_for_its_budget_and_lands_instead_of_dropping():
    p = _pair(dest_wait_ms=1500)
    rig = Rig(p)
    _two_giants_over_the_worker_budget(p, rig)
    leader, follower = p.ctx
    assert follower.stats["dropped_no_dest"] == 0 and follower.stats["returns_landed"] == 2
    assert follower.stats["dest_wait_started"] == 1 and follower.stats["dest_wait_retries"] >= 4
    assert (
        follower.stats["dest_wait_served_worker"] == 1 and follower.stats["dest_wait_expired"] == 0
    )
    assert follower.stats["dest_rung_worker_over_budget"] >= 4
    # Only the transport thread's refusal is a worker_over_budget; the retries are counted apart.
    assert follower.stats["worker_alloc_over_budget"] == 1
    assert leader.stats["fallback_gpu"] == 1 and leader.stats["returns_landed"] == 2
    assert leader.stats["land_with_dropped_follower"] == 0 and leader.stats["returns_dropped"] == 0
    for c in p.ctx:
        _no_leak(c)
    _gen_closed(p, 2)


@pytest.mark.parametrize("wait_ms", [0, 1500])
def test_first_rank_lands_only_after_a_waiting_follower_settles(wait_ms):
    """A land with a waiting follower waits for the follower's outcome.

    ``hold_iters`` 1: the iteration bound alone lets the first rank land after 2 iterations with a follower
    still away; with the wait the bound also needs ``DEST_WAIT_MS + 500`` ms after the copy completed.
    """
    p = _pair(dest_wait_ms=wait_ms, hold_iters=1)
    rig = Rig(p, lag=True)
    a = _start(p, 7, GIANT)
    b = _start(p, 8, GIANT)
    rig.round()
    rig.free([(7, a), (8, b)])
    rig.step()
    rig.finish(lambda r, rid: r == 0)  # the first rank's copies complete at once
    rig.step(8)  # 400 ms: the follower's first giant still holds its budget
    leader, follower = p.ctx
    if wait_ms:
        assert leader.ledger.get(7) is not None and leader.ledger.get(8) is not None
        assert leader.stats["land_wall_waits"] > 0 and leader.stats["returns_landed"] == 0
    else:
        assert leader.stats["land_bound_unsettled"] >= 1
    rig.finish(lambda r, rid: rid == 7)
    for _ in range(10):
        rig.step()
        rig.finish()
    if wait_ms:
        assert leader.stats["land_bound_unsettled"] == 0 and leader.stats["returns_landed"] == 2
        assert follower.stats["dropped_no_dest"] == 0 and follower.stats["returns_landed"] == 2
    for c in p.ctx:
        _no_leak(c)
    _gen_closed(p, 2)


def test_control_without_the_wait_drops_the_follower_copy():
    p = _pair()
    rig = Rig(p)
    _two_giants_over_the_worker_budget(p, rig)
    leader, follower = p.ctx
    assert follower.stats["dropped_no_dest"] == 1 and follower.stats["returns_landed"] == 1
    assert leader.stats["land_with_dropped_follower"] == 1
    _gen_closed(p, 2)


# ---- deadline expiry, then the group drop -------------------------------------------------------------


@pytest.mark.parametrize("group_drop", [False, True])
def test_expired_wait_drops_and_the_first_rank_drops_with_the_group(group_drop):
    p = _pair(dest_wait_ms=300, group_drop=group_drop)
    lines = []
    for c in p.ctx:
        c._debug = lines.append
    rig = Rig(p)
    _two_giants_over_the_worker_budget(
        p, rig, finish_after=10
    )  # the first giant's copy holds the budget for 500 ms
    leader, follower = p.ctx
    assert follower.stats["dest_wait_expired"] == 1 and follower.stats["dropped_no_dest"] == 1
    assert follower.stats["dest_wait_served_worker"] == 0
    drop = [
        _fields(ln)
        for ln in lines
        if ln.startswith("[kv-round-trip-drop]") and "reason=no_dest" in ln
    ]
    assert len(drop) == 1 and int(drop[0]["waited_ms"]) >= 250 and int(drop[0]["dest_waits"]) >= 5
    if group_drop:
        assert leader.stats["dropped_group_dropped"] == 1 and leader.stats["returns_landed"] == 1
        assert leader.stats["land_with_dropped_follower"] == 0
        assert any(
            ln.startswith("[kv-round-trip-drop]") and "reason=group_dropped" in ln for ln in lines
        )
    else:
        assert (
            leader.stats["returns_landed"] == 2 and leader.stats["land_with_dropped_follower"] == 1
        )
    for c in p.ctx:
        _no_leak(c)
    _gen_closed(p, 2)


def test_group_drop_alone_gives_back_the_first_rank_copy():
    """Without the wait, the follower drops at its first executor rung; the first rank's copy goes back."""
    p = _pair(group_drop=True)
    rig = Rig(p)
    _two_giants_over_the_worker_budget(p, rig)
    leader, follower = p.ctx
    assert follower.stats["dropped_no_dest"] == 1
    assert (
        leader.stats["dropped_group_dropped"] == 1
        and leader.stats["land_with_dropped_follower"] == 0
    )
    assert leader.ledger.get(8) is None and leader._worker_used == 0
    for c in p.ctx:
        _no_leak(c)
    _gen_closed(p, 2)


# ---- the generation side aborts while a stage waits ---------------------------------------------------


def _announce_no_deadline(p):
    """The generation side behaves as a peer whose READY carries no deadline."""
    submit = p.lb.gen_submit
    p.lb.gen_submit = lambda req: submit(dataclasses.replace(req, deadline_ms=0))


def test_gen_abort_while_a_stage_waits_answers_and_leaks_nothing():
    """A generation peer that announces no deadline in its READY: the stage waits until the abort."""
    p = _pair(dest_wait_ms=5000, gen_deadline_ms=600, group_drop=True)
    _announce_no_deadline(p)
    rig = Rig(p)
    caches = _start(p, 9, HUGE)
    rig.round()
    rig.free([(9, caches)])
    rig.step()
    rig.finish(lambda r, rid: r == 0)  # the first rank's GPU-rung copy completes
    rig.step(3)
    leader, follower = p.ctx
    rec = follower.ledger.get(9)
    assert rec is not None and rec.state is CtxState.RETURNING and rec.t_wait_dest
    assert p.gen[0].stats["aborts"] == 0
    rig.step(14)  # past the generation deadline
    assert p.gen[0].stats["aborts"] == 1
    assert follower.stats["dest_wait_expired"] == 0 and follower.stats["dropped_no_dest"] == 0
    assert follower.stats["returns_dropped"] == 1
    assert leader.stats["dropped_group_dropped"] == 1 and leader.stats["returns_landed"] == 0
    for c in p.ctx:
        _no_leak(c)
    _gen_closed(p, 1)


def test_announced_gen_deadline_caps_the_wait():
    """The READY carries the generation deadline.

    The waiting stage drops its return a copy margin before it, so the generation side gets an answer instead
    of aborting.
    """
    p = _pair(dest_wait_ms=5000, gen_deadline_ms=600, group_drop=True)
    rig = Rig(p)
    caches = _start(p, 9, HUGE)
    rig.round()
    rig.free([(9, caches)])
    rig.step()
    rig.finish(lambda r, rid: r == 0)
    rig.step(17)
    leader, follower = p.ctx
    assert follower.stats["dest_wait_gen_capped"] == 1 and follower.stats["dropped_no_dest"] == 1
    assert p.gen[0].stats["aborts"] == 0
    assert leader.stats["dropped_group_dropped"] == 1 and leader.stats["returns_landed"] == 0
    for c in p.ctx:
        _no_leak(c)
    _gen_closed(p, 1)


def test_ready_deadline_trailer_is_wire_compatible():
    r = F.records
    tail = b"\x07" * 8
    new = r.pack_ready(5, 1, 100, 4, 9, "gen", "ep", tail, deadline_ms=4000)
    old = r.pack_ready(5, 1, 100, 4, 9, "gen", "ep", tail)
    assert new.startswith(old) and len(new) == len(old) + 12
    got = r.unpack_ready(new)
    assert got["deadline_ms"] == 4000 and got["tail"] == tail and got["rid"] == 5
    # A peer without the field: no deadline, the tail is unchanged.
    got = r.unpack_ready(old)
    assert got["deadline_ms"] == 0 and got["tail"] == tail
    # A reader that predates the trailer sees it as part of the tail, which it reads from the start only.
    pos = len(old) - len(tail)
    assert new[pos : pos + len(tail)] == tail
    assert r.unpack_ready(r.pack_ready(5, 1, 1, 1, 1, "", ""))["deadline_ms"] == 0


def test_dest_wait_not_below_gen_default_warns_once_at_start():
    logged = []
    c = F.cfg(return_path="loopback", dest_wait_ms=4000)
    F.core.KvRoundTripCtxCore(
        c, F.FakeKv(), F.transport.LoopbackTransport().view(0), F.Wire(), log=logged.append
    )
    assert len(logged) == 1 and "dest_wait_ms=4000" in logged[0]
    logged.clear()
    c = F.cfg(return_path="loopback", dest_wait_ms=1500)
    F.core.KvRoundTripCtxCore(
        c, F.FakeKv(), F.transport.LoopbackTransport().view(0), F.Wire(), log=logged.append
    )
    assert logged == []


# ---- the first rank's FA-room rung --------------------------------------------------------------------


@pytest.mark.parametrize("fa_room", [None, True, False])
def test_fa_room_rung_serves_a_giant_the_chunk_room_test_refuses(fa_room):
    knob = fa_room is not None
    p = _pair(n_ctx=1, kv_kwargs={"room": False}, fa_room_rung=knob)
    asked = []
    if knob:
        p.kv[0].has_fa_room_slots = lambda n: asked.append(n) or fa_room
    rig = Rig(p)
    caches = _start(p, 9, HUGE)
    rig.free([(9, caches)])
    rig.step()
    rig.finish()
    rig.step(2)
    c = p.ctx[0]
    if fa_room:
        assert asked == [HUGE] and c.stats["fa_room_gpu"] == 1 and c.stats["fallback_gpu"] == 1
        assert c.stats["returns_landed"] == 1 and c.stats["dropped_no_dest"] == 0
    else:
        assert c.stats["dropped_no_dest"] == 1 and c.stats["fallback_gpu"] == 0
        assert c.stats["fa_room_refused"] == (1 if knob else 0)
    _no_leak(c)
    _gen_closed(p, 1)


def test_fa_room_rung_leaves_a_follower_on_its_gpu_budget():
    p = _pair(fa_room_rung=True, dest_wait_ms=0)
    p.kv[1].has_fa_room_slots = lambda n: pytest.fail("a follower asked for FA room")
    p.kv[0].has_fa_room_slots = lambda n: True
    rig = Rig(p)
    caches = _start(p, 9, HUGE)
    rig.round()
    rig.free([(9, caches)])
    for _ in range(4):
        rig.step()
        rig.finish()
    assert p.ctx[1].stats["dropped_no_dest"] == 1 and p.ctx[0].stats["fa_room_gpu"] == 1


def test_adapter_counts_fa_slots_less_the_round_trip_room():
    class Manager:
        def __init__(self):
            self._kv_round_trip = SimpleNamespace(deficit_slots=lambda g: 100 if g == 0 else 7)

        def available_pages_per_level(self):
            return [[1000, 5], [50000, 50000]]

    ad = runtime.KvRoundTripKvAdapter.__new__(runtime.KvRoundTripKvAdapter)
    ad._m = Manager()
    ad._probed = True
    ad.fa_pool_group = 0
    assert ad.has_fa_room_slots(900) and not ad.has_fa_room_slots(901)
    ad._m._kv_round_trip = None
    assert ad.has_fa_room_slots(1000) and not ad.has_fa_room_slots(1001)
    ad.fa_pool_group = None
    assert not ad.has_fa_room_slots(1)


# ---- a transport take during the wait starts the parked writers ---------------------------------------


def _waiting_single(**kw):
    p = _pair(n_ctx=1, worker_alloc=False, kv_kwargs={"room": False}, dest_wait_ms=1000, **kw)
    calls = []
    p.ctx[0].transport.ctx_unpark = lambda rid: calls.append(rid) or True
    rig = Rig(p)
    caches = _start(p, 5, 100)  # more blocks than the 64-slot reserve holds
    rig.free([(5, caches)])
    rig.step()
    rec = p.ctx[0].ledger.get(5)
    assert rec.t_wait_dest and rec.wait_dest and rec.dest is None
    return p, rig, rec, calls


def _grow_reserve(p, n):
    reserve = p.kv[0].reserve
    reserve.target = n
    reserve.refill()


def test_take_before_the_rung_unparks_once():
    p, rig, rec, calls = _waiting_single()
    c = p.ctx[0]
    _grow_reserve(p, 256)
    ords = [int(o) for o in rec.wait_dest_ordinals]
    dest = c.ctx_take_destination(5, ords, False, False)  # another writer's take
    assert dest is not None and rec.dest is dest
    c._wait_dest.add(5)
    c.ctx_step()
    assert calls == [5] and not rec.wait_dest
    assert c.stats["dest_wait_unparked"] == 1 and c.stats["dest_wait_served_take"] == 1
    c._wait_dest.add(5)
    c.ctx_step()
    assert calls == [5]  # once


def test_take_racing_the_rung_allocation_unparks():
    p, rig, rec, calls = _waiting_single()
    c = p.ctx[0]
    p.kv[0].room = True
    _grow_reserve(p, 256)
    original = rec.handle.prepare_return

    def racing(level, ordinals):
        out = original(level, ordinals)
        assert c.ctx_take_destination(5, list(ordinals), False, False) is not None
        return out

    rec.handle.prepare_return = racing
    rig.step()
    assert c.stats["dest_rung_reserve"] == 1  # the reserve grew: the wait's own take served it
    assert calls == []
    # The race proper: the reserve is empty for the rung, a take lands while the GPU rung allocates.
    p2, rig2, rec2, calls2 = _waiting_single()
    c2 = p2.ctx[0]
    p2.kv[0].room = True
    original2 = rec2.handle.prepare_return

    def racing2(level, ordinals):
        out = original2(level, ordinals)
        _grow_reserve(p2, 256)
        assert c2.ctx_take_destination(5, list(ordinals), False, False) is not None
        return out

    rec2.handle.prepare_return = racing2
    rig2.step()
    assert c2.stats["fallback_raced"] == 1 and calls2 == [5]
    assert c2.stats["dest_wait_unparked"] == 1 and not rec2.wait_dest


def _return_path_ctx():
    t = transport_return_path.ReturnPathTransport.__new__(transport_return_path.ReturnPathTransport)
    t._lock = threading.Lock()
    t._work = []
    t._dest = {}
    t._parked = {}
    t._busy = []
    t._unready = []
    t._late = []
    t.counters = defaultdict(int)
    t._engine_failure_noted = False
    t.native_ctx = SimpleNamespace(
        wake=lambda: None, next_event=lambda timeout: None, alive=lambda: True
    )
    planned = []
    t._plan_guarded = lambda p, rid, dest: planned.append((p, rid, dest))
    return t, planned


def test_return_path_unpark_plans_parked_flows_on_the_held_destination():
    t, planned = _return_path_ctx()
    assert t.ctx_unpark(3) is True and t._work == [("unpark", 3, None)]
    t._parked[3] = ["flow-a", "flow-b"]
    t._ctx_iteration()  # nothing held yet: the flows keep waiting
    assert planned == [] and t._parked[3] == ["flow-a", "flow-b"]
    held = object()
    t._dest[3] = held
    t.ctx_unpark(3)
    t._ctx_iteration()
    assert planned == [("flow-a", 3, held), ("flow-b", 3, held)] and 3 not in t._parked
    assert t.counters["unparked"] == 2 and not t._late
    # The base transport serves every waiting writer of a take itself.
    assert F.transport.LoopbackTransport().view(0).ctx_unpark(3) is False


# ---- knobs off are the base code path -----------------------------------------------------------------


class _Spy:
    def __init__(self, inner, log):
        self._inner = inner
        self._log = log

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name.startswith("ctx_") and callable(attr):

            def call(*args):
                self._log.append(
                    (name,) + tuple(a if isinstance(a, (int, str)) else "o" for a in args)
                )
                return attr(*args)

            return call
        return attr


def _two_giants_trace(**kw):
    p = _pair(**kw)
    log = []
    lines = []
    for c in p.ctx:
        c.transport = _Spy(c.transport, log)
        c._debug = lines.append
    _two_giants_over_the_worker_budget(p, Rig(p))
    # Host wall time of a step is not part of the code path.
    stats = [{k: v for k, v in c.stats.items() if k != "step_ms_max_x1000"} for c in p.ctx]
    return log, stats, lines


def test_knobs_off_are_identical_to_unset():
    unset = _two_giants_trace()
    zero = _two_giants_trace(dest_wait_ms=0, fa_room_rung=False, group_drop=False)
    assert unset == zero
    assert unset[0] and not any(call[0] == "ctx_unpark" for call in unset[0])
    drops = [ln for ln in unset[2] if ln.startswith("[kv-round-trip-drop]")]
    assert len(drops) == 1 and "waited_ms" not in drops[0] and "dest_waits" not in drops[0]
    for stats in unset[1]:
        assert not [k for k in stats if k.startswith(NEW_KEYS)]
    # The follower drops its copy (no destination) and the first rank takes its GPU rung, as with the knobs unset.
    assert unset[1][1]["dropped_no_dest"] == 1 and unset[1][0]["fallback_gpu"] == 1
    assert unset[1][0]["land_with_dropped_follower"] == 1


# ---- PP4 under the lagged consensus: no deadlock ------------------------------------------------------


@pytest.mark.parametrize("wait_ms", [1500, 60])
@pytest.mark.parametrize("leader_room", [True, False])
def test_pp4_lagged_consensus_every_return_ends(wait_ms, leader_room):
    """PP4 under the lagged consensus: every return ends, nothing is left behind.

    Four giants, each larger than half the worker budget, on four stages: every rank serves them one at a
    time from its worker budget. The first rank's budget is held by returns that wait for the followers'
    outcomes (it lands last), and, without GPU room, its own next giants wait for that budget; the followers
    wait for theirs. Copies complete in a staggered order; follower reports reach the first rank one
    iteration late. Every return must end on every stage within the generation deadline, with nothing left
    behind.
    """
    p = _pair(
        n_ctx=4,
        kv_kwargs={"room": leader_room, "gpu_slots": 40000},
        dest_wait_ms=wait_ms,
        group_drop=True,
        gen_deadline_ms=4000,
    )
    drops = {r: [] for r in range(4)}
    for r, c in enumerate(p.ctx):
        c._debug = lambda ln, r=r: (
            drops[r].append(_fields(ln)) if ln.startswith("[kv-round-trip-drop]") else None
        )
    rig = Rig(p, lag=True)
    rids = [11, 12, 13, 14]
    caches = [_start(p, rid, GIANT) for rid in rids]
    rig.round()
    rig.round()
    rig.free(list(zip(rids, caches)))
    it = 0
    for it in range(1, 200):
        rig.step(dt=0.03)
        rig.finish(lambda r, rid, it=it: (r + rid + it) % 3 == 0)
        if all(len(c.ledger) == 0 for c in p.ctx) and len(p.gen[0].ledger) == 0:
            break
    assert it < 150, "returns did not end"
    assert p.gen[0].stats["aborts"] == 0
    for c in p.ctx:
        _no_leak(c)
        assert c.stats["land_with_dropped_follower"] == 0
        ended = c.stats["returns_landed"] + c.stats["returns_dropped"]
        assert ended == len(rids)
    _gen_closed(p, len(rids))
    followers = p.ctx[1:]
    if wait_ms == 1500:
        assert all(c.stats["dropped_no_dest"] == 0 for c in p.ctx)
        assert all(c.stats["returns_landed"] == len(rids) for c in p.ctx)
        assert all(c.stats["dest_wait_served_worker"] >= 1 for c in followers)
    else:
        assert any(c.stats["dest_wait_expired"] for c in followers)
        # A return some follower dropped is given back on the first rank, never landed there.
        follower_dropped = {int(f["rid"]) for r in (1, 2, 3) for f in drops[r]}
        leader_dropped = {int(f["rid"]) for f in drops[0]}
        assert follower_dropped and follower_dropped <= leader_dropped
        assert p.ctx[0].stats["returns_landed"] == len(rids) - len(leader_dropped)
        if leader_room:
            # Its GPU rung served every return: the first rank dropped only with the group.
            group = {int(f["rid"]) for f in drops[0] if f["reason"] == "group_dropped"}
            assert group == leader_dropped
