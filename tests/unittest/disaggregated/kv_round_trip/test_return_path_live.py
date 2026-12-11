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
"""Liveness and epochs of the return path engines (host build with the ``RETURN_PATH_TESTING`` hooks).

Liveness: a partition (heartbeats dropped) makes each side declare the other dead after the dead period;
a CTX drops the GEN session (its core is told, ``ctx_peer_gone``); a GEN drops its returns to that peer (one with
copies pending only once they completed), forgets the peer and unmaps its imports once nothing of it is in
flight. A session the CTX ended is never resumed.

Epochs: a READY for another CTX process is answered DROPPED without a lookup; a CTX restarted at the same
endpoint is detected by its epoch, the old imports are unmapped, and a later return reaches the new process.
Connecting a CTX rank again with the same info imports nothing new; with a new epoch the old peer is retired.

The CTX here exports its pools through a fake export and the GEN imports them through a fake import (both in one
address space), so the imports' unmapping is observed.
"""

import socket
import threading
import time

import numpy as np
import pytest
from return_path_fakes import (  # noqa: F401  (host_engine: fixture)
    ENGINE_SKIP,
    FakeCtxCore,
    FakeGenCore,
    cfg,
    host_engine,
    make_request,
    pp4_tep4_layout,
    records,
    return_path_native,
    transport_return_path,
    wait_poll,
)

# The engine pairs are built inside each test and shut down by the fixture after it, so their transport
# threads (kv-round-trip-return-ctx, kv-round-trip-return-gen) are still running when pytest-threadleak checks the test
# call.
pytestmark = [
    pytest.mark.cpu_only,
    ENGINE_SKIP,
    pytest.mark.usefixtures("host_engine"),
    pytest.mark.threadleak(enabled=False),
]

N_BLOCKS = 32
HB = 0.05
DEAD = 0.5


@pytest.fixture
def lib():
    lib = return_path_native.load(False)
    return_path_native.set_fault(lib, return_path_native.FAULT_RESET)
    yield lib
    return_path_native.set_fault(lib, return_path_native.FAULT_RESET)


def _until(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class FakeImport:
    """A fabric import of one CTX memory range, mapped at the same address (one address space)."""

    def __init__(self, base: int, size: int):
        self._bases = np.asarray([base], np.uint64)
        self._ends = np.asarray([base + size], np.uint64)
        self._local = np.asarray([base], np.uint64)
        self.closed = False

    def close(self):
        self.closed = True


class _Ctx:
    """One CTX rank with its own memory and fake export."""

    def __init__(self, ctx_slot, port=0, **kw):
        self.core = FakeCtxCore(0)
        self.mem = np.zeros(ctx_slot * (N_BLOCKS + 8), np.uint8)
        self.t = transport_return_path.ReturnPathTransport(
            "ctx",
            instance_name="ctx",
            instance_rank=0,
            device_id=0,
            config=cfg(bind_port=port, **kw),
            cuda=False,
            pool_ranges=[(int(self.mem.ctypes.data), self.mem.size)],
            export_fn=lambda ranges: b"fake-handles",
        )
        self.t.bind(self.core, None)

    @property
    def base(self):
        return int(self.mem.ctypes.data)


class _Live:
    """One CTX rank and one GEN rank, liveness constants of the test (``HB``, ``DEAD``) unless overridden."""

    def __init__(self, port=0, ctx_kw=None, gen_kw=None):
        _s, _d, _z, _o, self.gen_slot, self.ctx_slot = pp4_tep4_layout(1, 0, 0, 0, 0, n_gen=1)
        self.ctx_kw = dict(dict(heartbeat_s=HB, peer_dead_s=DEAD), **(ctx_kw or {}))
        self.ctx = _Ctx(self.ctx_slot, port, **self.ctx_kw)
        rng = np.random.default_rng(9)
        self.gen_mem = rng.integers(0, 256, size=self.gen_slot * (N_BLOCKS + 8), dtype=np.uint8)
        self.imports = []
        self.gen_core = FakeGenCore(0)
        self.gen = transport_return_path.ReturnPathTransport(
            "gen",
            instance_name="gen",
            instance_rank=0,
            device_id=0,
            config=cfg(**dict(dict(heartbeat_s=HB, peer_dead_s=DEAD), **(gen_kw or {}))),
            cuda=False,
            source_ranges=[(int(self.gen_mem.ctypes.data), self.gen_mem.size)],
            import_fn=self._import,
        )
        self.gen.bind(None, self.gen_core)
        self.closed = []

    def _import(self, handles, device_id):
        assert handles == b"fake-handles"
        imp = FakeImport(self.ctx.base, self.ctx.mem.size)
        self.imports.append(imp)
        return imp

    def connect(self, info=None):
        assert self.gen.connect_peer(
            "ctx", 0, info if info is not None else self.ctx.t.local_info()
        )

    def add(self, rid, ctx=None):
        ctx = ctx or self.ctx
        ctx.core.add_return(rid, 1, N_BLOCKS)
        src, dst, sizes, _o, _gs, _cs = pp4_tep4_layout(
            N_BLOCKS, 0, 0, int(self.gen_mem.ctypes.data), ctx.base, n_gen=1
        )
        ctx.core.metas[(rid, 0)] = (src, dst, sizes)

    def submit(self, rid):
        self.gen.gen_submit(make_request(rid, 0, N_BLOCKS))

    def answers(self):
        with self.gen_core.lock:
            return list(self.gen_core.answers)

    def sessions(self, ctx=None):
        return (ctx or self.ctx).t.stats()["ctx_gen_sessions"]

    def close(self, *more):
        for t in (self.gen, self.ctx.t) + more:
            if t not in self.closed:
                self.closed.append(t)
                t.shutdown()


@pytest.fixture
def make_live(lib):
    made = []

    def make(**kw):
        made.append(_Live(**kw))
        return made[-1]

    yield make
    return_path_native.set_fault(lib, return_path_native.FAULT_RESET)
    for p in made:
        p.close()


# ---- liveness -----------------------------------------------------------------------------------


def test_heartbeats_keep_a_quiet_pair_alive(lib, make_live):
    live = make_live()
    live.connect()
    time.sleep(4 * DEAD)
    assert live.gen.has_peer("ctx", 0) and live.ctx.core.peers_gone == []
    assert live.sessions() == 1 and not live.imports[0].closed
    live.add(1)
    live.submit(1)
    res = wait_poll(live.ctx.t, 1)
    assert [(r[0], r[1]) for r in res] == [(1, records.CtxStatus.DONE)]


def test_partition_makes_each_side_declare_the_other_dead(lib, make_live):
    live = make_live()
    live.connect()
    assert _until(lambda: live.sessions() == 1)
    t0 = time.monotonic()
    return_path_native.set_fault(
        lib,
        return_path_native.FAULT_DROP_MESSAGES,
        return_path_native.DROP_PING | return_path_native.DROP_PONG,
    )
    assert _until(lambda: live.ctx.core.peers_gone == [("gen", 0, "silent")])
    assert time.monotonic() - t0 >= DEAD * 0.8
    assert _until(lambda: not live.gen.has_peer("ctx", 0))
    assert _until(lambda: live.imports[0].closed)
    assert live.gen.counters["peers_dead_silent"] == 1 and live.gen.counters["peers_released"] == 1
    assert live.ctx.t.stats()["ctx_sessions_dropped"] == 1
    # A return to the forgotten peer is dropped at once (no READY).
    live.add(2)
    live.submit(2)
    assert live.gen_core.wait(1)
    assert live.answers() == [(2, 0, int(records.Answer.DROPPED))]
    assert live.gen.counters["no_peer"] == 1 and live.ctx.core.lookups == []


def test_a_dead_ctx_answers_a_return_with_copies_pending_only_once_they_completed(lib, make_live):
    """A CTX declared dead with a copy pending: answered after the copy, imports unmapped after that.

    The GEN declares the CTX dead while a copy of a return is pending: the flow is answered DROPPED after the
    copy completed, and the imports are unmapped only after that.
    """
    live = make_live()
    live.connect()
    assert _until(lambda: live.sessions() == 1)
    live.add(3)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    live.submit(3)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 1
    )
    return_path_native.set_fault(
        lib, return_path_native.FAULT_DROP_MESSAGES, return_path_native.DROP_PONG
    )
    assert _until(lambda: not live.gen.has_peer("ctx", 0))
    time.sleep(0.2)
    assert live.answers() == [] and not live.imports[0].closed and live.gen.gen_inflight(3)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 0)
    assert live.gen_core.wait(1)
    assert live.answers() == [(3, 0, int(records.Answer.DROPPED))]
    assert _until(lambda: live.imports[0].closed)
    assert not live.gen.gen_inflight(3)
    # The CTX still heard the pings (only PONGs were lost): its session lives, and the copy's CHUNK_DONE
    # retired the credit truthfully.
    res = wait_poll(live.ctx.t, 1)
    assert [(r[0], r[1]) for r in res] == [(3, records.CtxStatus.DONE)]
    assert live.ctx.core.peers_gone == []


def test_a_session_the_ctx_ended_is_never_resumed(lib, make_live):
    """A session the CTX declared dead stays dead after the partition heals.

    The CTX alone declares the GEN dead; once the partition heals, the GEN's pings of that session are answered
    with the session ended, and the GEN drops the peer too.
    """
    live = make_live(gen_kw=dict(peer_dead_s=30.0))
    live.connect()
    assert _until(lambda: live.sessions() == 1)
    return_path_native.set_fault(
        lib, return_path_native.FAULT_DROP_MESSAGES, return_path_native.DROP_PING
    )
    assert _until(lambda: live.ctx.core.peers_gone == [("gen", 0, "silent")])
    assert live.gen.has_peer("ctx", 0)
    return_path_native.set_fault(lib, return_path_native.FAULT_DROP_MESSAGES, 0)
    assert _until(lambda: not live.gen.has_peer("ctx", 0))
    assert live.gen.counters["peers_dead_session"] == 1
    assert _until(lambda: live.imports[0].closed)
    # The ended session is not resumed: one drop, the session table keeps one entry.
    assert live.ctx.core.peers_gone == [("gen", 0, "silent")]
    # A new connect is a new session; the dead one is not reported again.
    live.connect()
    assert _until(lambda: live.sessions() == 2)
    time.sleep(3 * HB)
    assert live.ctx.core.peers_gone == [("gen", 0, "silent")]
    live.add(4)
    live.submit(4)
    res = wait_poll(live.ctx.t, 1)
    assert [(r[0], r[1]) for r in res] == [(4, records.CtxStatus.DONE)]


def test_a_restarted_gen_rank_drops_the_old_session(lib, make_live):
    """A new GEN process with the same instance and rank (a new epoch): the CTX drops the old session."""
    live = make_live(gen_kw=dict(peer_dead_s=30.0))
    live.connect()
    assert _until(lambda: live.sessions() == 1)
    again = transport_return_path.ReturnPathTransport(
        "gen",
        instance_name="gen",
        instance_rank=0,
        device_id=0,
        config=cfg(heartbeat_s=HB, peer_dead_s=30.0),
        cuda=False,
        source_ranges=[(int(live.gen_mem.ctypes.data), live.gen_mem.size)],
        import_fn=live._import,
    )
    try:
        again.bind(None, FakeGenCore(0))
        assert again.connect_peer("ctx", 0, live.ctx.t.local_info())
        assert _until(lambda: live.ctx.core.peers_gone == [("gen", 0, "restart")])
        # The replaced session stays ended: the old process drops its peer, and the two never take turns.
        assert _until(lambda: not live.gen.has_peer("ctx", 0))
        assert live.gen.counters["peers_dead_session"] == 1 and again.has_peer("ctx", 0)
        time.sleep(4 * HB)
        assert live.ctx.core.peers_gone == [("gen", 0, "restart")]
    finally:
        again.shutdown()


# ---- epochs ---------------------------------------------------------------------------------------


def _with_epoch(info: bytes, epoch: int) -> bytes:
    d = transport_return_path.unpack_info(info)
    return transport_return_path.pack_info(
        epoch, d["ctx_rank"], d["endpoint"], 0, 0, d["flags"], d["handles"]
    )


def test_a_ready_for_another_ctx_epoch_is_dropped_without_a_lookup(lib, make_live):
    live = make_live()
    # PONGs are lost, so the GEN cannot learn the epoch from the heartbeat: only the READY check stands.
    return_path_native.set_fault(
        lib, return_path_native.FAULT_DROP_MESSAGES, return_path_native.DROP_PONG
    )
    live.connect(_with_epoch(live.ctx.t.local_info(), live.ctx.t.epoch ^ 1))
    live.add(5)
    live.submit(5)
    assert live.gen_core.wait(1)
    assert live.answers() == [(5, 0, int(records.Answer.DROPPED))]
    assert live.ctx.t.counters["stale_epoch_ready"] == 1 and live.ctx.core.lookups == []
    assert live.ctx.t.stats()["ctx_credits"] == 0
    assert not live.ctx.mem.any()


def test_a_ctx_restarted_at_the_same_endpoint_is_detected_by_its_epoch(lib, make_live):
    """A CTX restarted at the same endpoint is told apart by its epoch.

    CTX A dies without a word and CTX B binds its endpoint: the GEN's heartbeat reaches B, B answers with its own
    epoch, and the GEN drops the peer and unmaps A's imports. Nothing lands in B under A's imports; once the GEN
    connects B's info, a return lands in B.
    """
    port = _free_port()
    live = make_live(port=port)
    live.connect()
    live.add(6)
    live.submit(6)
    res = wait_poll(live.ctx.t, 1)
    assert [(r[0], r[1]) for r in res] == [(6, records.CtxStatus.DONE)]
    a = live.ctx
    # Without a word: its KV_ROUND_TRIP_RETURN_PATH_CTX_GONE is dropped.
    return_path_native.set_fault(
        lib, return_path_native.FAULT_DROP_MESSAGES, return_path_native.DROP_CTX_GONE
    )
    a.t.shutdown()
    live.closed.append(a.t)
    b = _Ctx(live.ctx_slot, port, **live.ctx_kw)
    live.ctx = b
    try:
        assert _until(lambda: not live.gen.has_peer("ctx", 0))
        assert live.gen.counters["peers_dead_restart"] == 1
        assert _until(lambda: live.imports[0].closed)
        assert b.core.lookups == [] and not b.mem.any()
        live.connect()
        assert len(live.imports) == 2 and not live.imports[1].closed
        live.add(7, ctx=b)
        live.submit(7)
        res = wait_poll(b.t, 1)
        assert [(r[0], r[1]) for r in res] == [(7, records.CtxStatus.DONE)]
        assert b.mem.any()
    finally:
        live.close(b.t)


def test_connecting_a_ctx_rank_again_imports_only_for_a_new_epoch(lib, make_live):
    live = make_live()
    return_path_native.set_fault(
        lib, return_path_native.FAULT_DROP_MESSAGES, return_path_native.DROP_PONG
    )
    info = live.ctx.t.local_info()
    live.connect(info)
    live.connect(info)
    assert len(live.imports) == 1 and live.gen.stats()["gen_peers"] == 1
    live.connect(_with_epoch(info, live.ctx.t.epoch ^ 2))
    assert len(live.imports) == 2 and live.gen.counters["peers_replaced"] == 1
    assert _until(lambda: live.imports[0].closed)
    assert not live.imports[1].closed and live.gen.has_peer("ctx", 0)
    assert live.gen.counters["peers_dead_replaced"] == 1


# ---- graceful exit ------------------------------------------------------------------------------


def _record_close_order(live, lib):
    """Each import remembers the engine's stream-sync count at its unmap."""
    order = []
    for imp in live.imports:
        close = imp.close

        def closing(close=close):
            order.append(
                return_path_native.fault_counter(lib, return_path_native.COUNTER_SYNC_CALLS)
            )
            close()

        imp.close = closing
    return order


def test_gen_exit_says_gone_and_unmaps_only_after_the_stream_wait(lib, make_live):
    live = make_live()
    live.connect()
    live.add(1)
    live.submit(1)
    res = wait_poll(live.ctx.t, 1)
    assert [(r[0], r[1]) for r in res] == [(1, records.CtxStatus.DONE)]
    syncs = return_path_native.fault_counter(lib, return_path_native.COUNTER_SYNC_CALLS)
    order = _record_close_order(live, lib)
    live.gen.shutdown()
    live.closed.append(live.gen)
    g = live.gen.stats()
    assert g["gen_exit_drained"] == 1 and g["gen_exit_pending_left"] == 0
    assert live.imports[0].closed and order and order[0] > syncs
    # The CTX drops the session at once (reason gone), not after the dead period.
    t0 = time.monotonic()
    assert _until(lambda: live.ctx.core.peers_gone == [("gen", 0, "gone")])
    assert time.monotonic() - t0 < DEAD
    assert live.ctx.t.stats()["ctx_gen_gone"] == 1


def test_gen_exit_that_does_not_drain_keeps_the_imports(lib, make_live):
    """A copy still pending at the end of the exit wait: the imports stay mapped and the engine says so."""
    live = make_live(
        gen_kw=dict(stop_wait_s=0.3), ctx_kw=dict(write_window_s=0.5, copy_bound_s=3600.0)
    )
    live.connect()
    live.add(2)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    live.submit(2)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) > 0
    )
    t0 = time.monotonic()
    live.gen.shutdown()
    live.closed.append(live.gen)
    assert time.monotonic() - t0 < 3.0
    g = live.gen.stats()
    assert g["gen_exit_drained"] == 0 and g["gen_exit_pending_left"] == 1
    assert not live.imports[0].closed and live.gen.counters["exit_imports_kept"] == 1
    assert live.gen.gen_inflight(2)  # a closed engine that did not drain still answers in flight


def test_after_an_exit_that_did_not_drain_the_watchdog_disarms_once_the_stream_is_idle(
    lib, make_live
):
    """An exit that did not drain leaves the watchdog armed until the copy stream is idle.

    The engine thread leaves its copier (its destructor would wait for the stream without a bound); the
    watchdog then queries the stream every tick and stops (disarmed) once it is idle.
    """
    live = make_live(
        gen_kw=dict(stop_wait_s=0.3), ctx_kw=dict(write_window_s=0.5, copy_bound_s=3600.0)
    )
    live.connect()
    live.add(2)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    live.submit(2)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) > 0
    )
    live.gen.shutdown()
    live.closed.append(live.gen)
    assert live.gen.stats()["gen_exit_drained"] == 0

    def queries():
        return return_path_native.fault_counter(lib, return_path_native.COUNTER_SYNC_CALLS)

    n0 = queries()
    assert _until(lambda: queries() >= n0 + 3)  # still pending: the watchdog keeps querying
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 0)
    time.sleep(0.2)
    n1 = queries()
    time.sleep(0.3)
    assert queries() == n1  # idle seen once: disarmed, no more queries
    assert not live.imports[0].closed  # the imports stay mapped all the same


@pytest.mark.parametrize("how", ["retired", "ctx_gone"])
def test_a_dead_peer_is_not_released_while_a_copy_is_in_doubt(lib, make_live, how):
    """A dead or retired peer keeps its imports while a copy is in doubt.

    A copy in doubt may still store through the imports: a peer that dies or is retired meanwhile is
    reported dead but never released, so its imports stay mapped (the exit drain decides about them).
    """
    live = make_live(gen_kw=dict(stop_wait_s=0.3), ctx_kw=dict(copy_bound_s=3600.0))
    live.connect()
    assert _until(lambda: live.sessions() == 1)
    info = live.ctx.t.local_info()
    live.add(5)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    live.submit(5)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 1
    )
    time.sleep(0.05)
    return_path_native.set_fault(lib, return_path_native.FAULT_QUERY_ERROR, 1)
    assert _until(lambda: not live.gen.native_gen.alive())
    assert live.gen.stats()["gen_in_doubt"] == 1
    if how == "retired":
        live.connect(_with_epoch(info, live.ctx.t.epoch ^ 2))
        assert _until(lambda: live.gen.counters["peers_dead_replaced"] == 1)
    else:
        live.ctx.t.ctx_gone()
        assert _until(lambda: live.gen.counters["peers_dead_gone"] == 1)
    assert live.gen_core.wait(1)
    time.sleep(0.3)
    assert live.gen.counters["peers_released"] == 0 and not live.imports[0].closed
    assert live.gen.stats()["gen_peers_released"] == 0


def test_gen_close_waits_for_a_running_call_and_refuses_later_ones(lib, make_live):
    """A GEN close never frees the engine under a running call.

    ``close`` frees the engine only once no call on another thread uses it; a later call raises, and an
    info that arrives after the shutdown connects nothing.
    """
    live = make_live()
    live.connect()
    info = live.ctx.t.local_info()
    native = live.gen.native_gen
    entered = threading.Event()

    def caller():
        with native._handle.use("test call"):
            entered.set()
            time.sleep(0.4)

    th = threading.Thread(target=caller)
    th.start()
    assert entered.wait(5)
    t0 = time.monotonic()
    live.gen.shutdown()
    live.closed.append(live.gen)
    assert time.monotonic() - t0 >= 0.3  # the free waited for the call
    th.join()
    with pytest.raises(return_path_native.ReturnPathEngineError, match="closed"):
        native.submit(9, 0, 1, b"")
    with pytest.raises(return_path_native.ReturnPathEngineError, match="closed"):
        native.wait(1)
    assert not native.alive() and native.stats()["exit_drained"] == 1
    n = len(live.imports)
    assert not live.gen.connect_peer("ctx", 0, _with_epoch(info, live.ctx.t.epoch ^ 4))
    assert len(live.imports) == n


def test_ctx_exit_says_gone_and_the_gen_drops_the_peer(lib, make_live):
    live = make_live()
    live.connect()
    live.add(3)
    live.submit(3)
    assert [(r[0], r[1]) for r in wait_poll(live.ctx.t, 1)] == [(3, records.CtxStatus.DONE)]
    live.ctx.t.ctx_gone()
    t0 = time.monotonic()
    assert _until(lambda: not live.gen.has_peer("ctx", 0))
    assert time.monotonic() - t0 < DEAD
    assert live.gen.counters["peers_dead_gone"] == 1
    assert _until(lambda: live.imports[0].closed)
    # A return submitted now is answered DROPPED without a READY.
    lookups = len(live.ctx.core.lookups)
    live.submit(4)
    assert live.gen_core.wait(2)
    assert live.answers()[-1] == (4, 0, int(records.Answer.DROPPED))
    assert len(live.ctx.core.lookups) == lookups
    live.ctx.t.shutdown()
    live.closed.append(live.ctx.t)
    assert live.ctx.t.stats()["ctx_exit_live_flows"] == 0
