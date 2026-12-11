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
"""Fault tests of the return path engines (host build with the ``RETURN_PATH_TESTING`` hooks).

Truthful completion: a copy whose driver call fails reports its credit only once nothing of it can still
land (after its event, or after a wait for the whole stream); when neither can be had the credit is in doubt,
the context keeps the destination until its orphan timer, and the generation engine stops.

Exception safety: an exception thrown in a C ABI call or in an engine thread becomes an error result and
the engine's last error, never ``std::terminate``.

The write window: a credit that reaches the GEN engine later than ``write_window_s`` after its READY
left issues no copy. The copy bound: a copy still outstanding ``copy_bound_s`` after its issue ends the
GEN process.
"""

import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from return_path_fakes import (  # noqa: F401  (host_engine: fixture)
    ENGINE_SKIP,
    FakeCtxCore,
    FakeDest,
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

N_BLOCKS = 96
REUSE_S = 1.0
# The in-doubt tests check that the CTX holds the destination before the orphan timer: a longer timer keeps
# that check clear of a loaded runner's scheduling delays.
REUSE_S_IN_DOUBT = 3.0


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


class _Pair:
    """One CTX rank and ``n_gen`` GEN ranks, direct form, host engines, one address space.

    The direct plan of a flow is one 2 KiB run per block (the stage's layers are contiguous on both sides), so
    with ``ce_batch`` 8 the copy of ``N_BLOCKS`` blocks is 12 batch calls.
    """

    def __init__(self, n_gen=1, reuse_after_s=REUSE_S, **cfg_kw):
        self.n_gen = n_gen
        self.reuse_after_s = reuse_after_s
        self.ctx_core = FakeCtxCore(0)
        _s, _d, _z, _o, gen_slot, ctx_slot = pp4_tep4_layout(1, 0, 0, 0, 0, n_gen=n_gen)
        rng = np.random.default_rng(5)
        self.gen_mems = [
            rng.integers(0, 256, size=gen_slot * (N_BLOCKS + 8), dtype=np.uint8)
            for _ in range(n_gen)
        ]
        self.ctx_mem = np.zeros(ctx_slot * (N_BLOCKS + 8), np.uint8)
        c = cfg(ce_batch=8, reuse_after_s=reuse_after_s, **cfg_kw)
        self.ctx = transport_return_path.ReturnPathTransport(
            "ctx",
            instance_name="ctx",
            instance_rank=0,
            device_id=0,
            config=c,
            cuda=False,
            pool_ranges=[(int(self.ctx_mem.ctypes.data), self.ctx_mem.size)],
            identity=True,
        )
        self.ctx.bind(self.ctx_core, None)
        self.gen_cores, self.gens = [], []
        for g in range(n_gen):
            core = FakeGenCore(g)
            t = transport_return_path.ReturnPathTransport(
                "gen",
                instance_name="gen",
                instance_rank=g,
                device_id=0,
                config=c,
                cuda=False,
                source_ranges=[(int(self.gen_mems[g].ctypes.data), self.gen_mems[g].size)],
            )
            t.bind(None, core)
            assert t.connect_peer("ctx", 0, self.ctx.local_info())
            self.gen_cores.append(core)
            self.gens.append(t)
        self.gen_core, self.gen = self.gen_cores[0], self.gens[0]
        self._closed = False

    def add(self, rid):
        self.ctx_core.add_return(rid, self.n_gen, N_BLOCKS)
        cb = int(self.ctx_mem.ctypes.data)
        for g in range(self.n_gen):
            gb = int(self.gen_mems[g].ctypes.data)
            src, dst, sizes, _o, _gs, _cs = pp4_tep4_layout(
                N_BLOCKS, g, 0, gb, cb, n_gen=self.n_gen
            )
            self.ctx_core.metas[(rid, g)] = (src, dst, sizes)

    def submit(self, rid, gen_rank=0):
        self.gens[gen_rank].gen_submit(make_request(rid, gen_rank, N_BLOCKS))

    def close(self):
        if self._closed:
            return
        self._closed = True
        for t in self.gens:
            t.shutdown()
        self.ctx.shutdown()


@pytest.fixture
def make_pair(lib):
    made = []

    def make(**kw):
        made.append(_Pair(**kw))
        return made[-1]

    yield make
    # Held events would keep the GEN engine's drain waiting at shutdown.
    return_path_native.set_fault(lib, return_path_native.FAULT_RESET)
    for p in made:
        p.close()


@pytest.fixture
def pair(make_pair):
    return make_pair()


def _answers(core):
    with core.lock:
        return list(core.answers)


def test_clean_return_needs_one_event_per_credit_and_no_stream_wait(lib, pair):
    pair.add(1)
    pair.submit(1)
    res = wait_poll(pair.ctx, 1)
    assert [(r[0], r[1]) for r in res] == [(1, records.CtxStatus.DONE)]
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) == 12
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_RECORD_CALLS) == 1
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_SYNC_CALLS) == 0


def test_failed_batch_is_reported_only_after_its_event(lib, pair):
    """Batch 3 of 12 fails after batches 0-2 were enqueued: no CHUNK_DONE until their event completed."""
    pair.add(2)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    return_path_native.set_fault(lib, return_path_native.FAULT_FAIL_BATCH_AT, 3)
    pair.submit(2)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 4
    )
    time.sleep(0.3)
    # The copy stopped at the failed call, and its event (after batches 0-2) is still pending.
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) == 4
    assert pair.ctx.ctx_poll() == [] and pair.ctx.ctx_inflight(2)
    assert pair.gen.gen_inflight(2) and _answers(pair.gen_core) == []
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 0)
    res = wait_poll(pair.ctx, 1)
    assert [(r[0], r[1], r[3]) for r in res] == [(2, records.CtxStatus.FAILED, "copy_failed")]
    assert pair.gen_core.wait(1) and _answers(pair.gen_core) == [
        (2, 0, int(records.Answer.DROPPED))
    ]
    g = pair.gen.stats()
    assert g["gen_copy_failures"] == 1 and g["gen_in_doubt"] == 0 and g["gen_failed"] == 0
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_SYNC_CALLS) == 0
    assert pair.gen.native_gen.alive()


@pytest.mark.parametrize("fail_batch", [False, True])
def test_no_event_waits_for_the_stream_before_it_reports(lib, pair, fail_batch):
    """No event can be recorded: the copy waits for the whole stream, then reports the credit failed."""
    pair.add(3)
    return_path_native.set_fault(lib, return_path_native.FAULT_FAIL_RECORD, 1)
    if fail_batch:
        return_path_native.set_fault(lib, return_path_native.FAULT_FAIL_BATCH_AT, 3)
    pair.submit(3)
    res = wait_poll(pair.ctx, 1)
    assert [(r[0], r[1], r[3]) for r in res] == [(3, records.CtxStatus.FAILED, "copy_failed")]
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_SYNC_CALLS) == 1
    g = pair.gen.stats()
    assert g["gen_copy_failures"] == 1 and g["gen_stream_syncs"] == 1 and g["gen_in_doubt"] == 0
    assert pair.gen.native_gen.alive()


def _make_in_doubt(lib, pair, rid, how):
    """Copies the GEN-rank-0 flow of ``rid`` and leaves its credit in doubt; the GEN engine fail-stops."""
    if how == "no_event_no_wait":
        return_path_native.set_fault(lib, return_path_native.FAULT_FAIL_RECORD, 1)
        return_path_native.set_fault(lib, return_path_native.FAULT_FAIL_SYNC, 1)
    else:
        return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    t0 = time.monotonic()
    pair.submit(rid)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 12
    )
    if how == "query_error":
        time.sleep(0.05)
        return_path_native.set_fault(lib, return_path_native.FAULT_QUERY_ERROR, 1)
    assert _until(lambda: not pair.gen.native_gen.alive())
    assert _until(lambda: pair.ctx.stats().get("ctx_in_doubt", 0) == 1)
    return t0


def _assert_held_then_unfenced(pair, rid, t0):
    """The CTX holds the destination until its orphan timer, then reports it unfenced."""
    time.sleep(0.3)
    assert time.monotonic() - t0 < pair.reuse_after_s
    assert pair.ctx.ctx_poll() == [] and pair.ctx.ctx_inflight(rid)
    assert pair.ctx.stats()["ctx_orphans"] == 0
    res = wait_poll(pair.ctx, 1, timeout=pair.reuse_after_s + 5)
    assert [(r[0], r[1], r[3]) for r in res] == [(rid, records.CtxStatus.FAILED, "unfenced")]
    assert time.monotonic() - t0 >= pair.reuse_after_s
    assert pair.ctx.stats()["ctx_orphans"] == 1


@pytest.mark.parametrize("how", ["no_event_no_wait", "query_error"])
def test_in_doubt_keeps_the_destination_until_the_orphan_timer(lib, make_pair, how):
    """A credit in doubt (status 2) holds its destination until the orphan timer.

    The CTX leaves the credit unlanded and reports the destination only at the orphan timer, as unfenced; the
    GEN never fences the flow, even once the core gives it up, and stops, so later returns are dropped at once.
    """
    pair = make_pair(reuse_after_s=REUSE_S_IN_DOUBT)
    pair.add(4)
    t0 = _make_in_doubt(lib, pair, 4, how)
    # The core gives the flow up: still no fence, since a copy of it may land.
    pair.gen.gen_abort(4)
    _assert_held_then_unfenced(pair, 4, t0)
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_FENCES_SENT) == 0
    g = pair.gen.stats()
    assert g["gen_in_doubt"] == 1 and g["gen_failed"] == 1
    assert g["gen_pending_tokens"] == 0
    assert "GEN copy" in return_path_native.last_error(lib)
    # Fail-stop: a later return is dropped without a READY.
    lookups = len(pair.ctx_core.lookups)
    pair.add(5)
    pair.submit(5)
    assert pair.gen_core.wait(1)
    assert _answers(pair.gen_core) == [(5, 0, int(records.Answer.DROPPED))]
    assert pair.gen.counters["engine_failed"] == 1 and pair.gen.counters["engine_drops"] == 1
    time.sleep(0.1)
    assert len(pair.ctx_core.lookups) == lookups
    assert not pair.gen.gen_inflight(4) and not pair.gen.gen_inflight(5)


def test_gen_shutdown_never_fences_a_flow_in_doubt(lib, make_pair):
    """The GEN engine's exit drain fences its open flows, except one with a credit in doubt."""
    pair = make_pair(reuse_after_s=REUSE_S_IN_DOUBT)
    pair.add(14)
    t0 = _make_in_doubt(lib, pair, 14, "no_event_no_wait")
    pair.gen.shutdown()
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_FENCES_SENT) == 0
    _assert_held_then_unfenced(pair, 14, t0)


def test_ctx_ignores_a_fence_for_a_flow_in_doubt(lib, make_pair):
    """A fence does not land a credit reported in doubt: the CTX still waits for its orphan timer.

    The host hook lets the GEN fence the flow anyway, so only the CTX guard keeps the destination.
    """
    pair = make_pair(reuse_after_s=REUSE_S_IN_DOUBT)
    pair.add(24)
    t0 = _make_in_doubt(lib, pair, 24, "no_event_no_wait")
    return_path_native.set_fault(lib, return_path_native.FAULT_FENCE_IN_DOUBT, 1)
    pair.gen.gen_abort(24)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_FENCES_SENT) == 1
    )
    _assert_held_then_unfenced(pair, 24, t0)


def test_unfenced_flow_wins_over_a_sibling_plan_failure(lib, make_pair):
    """Two writers: one credit in doubt, and no plan for the sibling. The group reports unfenced, not plan.

    Detail ``plan`` gives the destination back at once; ``unfenced`` keeps it held until the orphan timer, as the
    stores the in-doubt copy may still make require.
    """
    pair = make_pair(n_gen=2, reuse_after_s=REUSE_S_IN_DOUBT)
    pair.add(34)
    src, dst, sizes = pair.ctx_core.metas[(34, 1)]
    src = src.copy()
    src[1] = src[0]  # two fragments read the same GEN bytes: no plan for writer 1
    pair.ctx_core.metas[(34, 1)] = (src, dst, sizes)
    t0 = _make_in_doubt(lib, pair, 34, "no_event_no_wait")
    pair.submit(34, gen_rank=1)
    assert pair.gen_cores[1].wait(1)
    assert _answers(pair.gen_cores[1]) == [(34, 0, int(records.Answer.DROPPED))]
    assert pair.ctx.stats()["ctx_plan_invalid"] == 1
    _assert_held_then_unfenced(pair, 34, t0)


def test_abi_exception_is_an_error_result(lib):
    gen = return_path_native.NativeGen(lib, -1, 8)
    try:
        return_path_native.set_fault(
            lib, return_path_native.FAULT_THROW_AT, return_path_native.THROW_ABI
        )
        with pytest.raises(
            return_path_native.ReturnPathEngineError, match="return_path_gen_abort: injected fault"
        ):
            gen.abort(7)
        # One call threw; the engine itself is fine.
        assert gen.alive() and gen.poll() == []
        return_path_native.set_fault(
            lib, return_path_native.FAULT_THROW_AT, return_path_native.THROW_ABI
        )
        assert gen.inflight(7)  # a failed query answers "in flight"
    finally:
        gen.close()


def test_gen_thread_exception_stops_the_engine(lib):
    gen = return_path_native.NativeGen(lib, -1, 8)
    try:
        assert gen.alive()
        return_path_native.set_fault(
            lib, return_path_native.FAULT_THROW_AT, return_path_native.THROW_GEN_RUN
        )
        assert _until(lambda: not gen.alive())
        assert "GEN engine thread: injected fault" in return_path_native.last_error(lib)
        assert gen.stats()["failed"] == 1
        gen.submit(9, 0, 1, b"ready")
        assert gen.wait(1000) == 1
        assert gen.poll() == [(9, 0, int(records.Answer.DROPPED))]
        assert not gen.inflight(9)
    finally:
        gen.close()


def test_ctx_thread_exception_keeps_granted_destinations(lib, pair):
    """A CTX engine thread that throws keeps the destinations a writer may still store into.

    The thread throws while a granted copy is pending (rid 6) and another return waits for its destination
    (rid 8): rid 6 stays held, and rid 8's destination goes back to the core (detail ``engine``).
    """
    pair.add(6)
    pair.add(8)
    pair.ctx_core.no_dest.add(8)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    pair.submit(6)
    pair.submit(8)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 12
    )
    assert _until(lambda: 8 in pair.ctx_core.dest_requests)
    return_path_native.set_fault(
        lib, return_path_native.FAULT_THROW_AT, return_path_native.THROW_CTX_RUN
    )
    assert _until(lambda: not pair.ctx.native_ctx.alive())
    assert "CTX engine thread: injected fault" in return_path_native.last_error(lib)
    pair.ctx.ctx_destination_ready(8, FakeDest(8, range(N_BLOCKS)))
    res = wait_poll(pair.ctx, 1, timeout=3)
    assert [(r[0], r[1], r[3]) for r in res] == [(8, records.CtxStatus.FAILED, "engine")]
    st = pair.ctx.stats()
    assert st["ctx_held_after_failure"] == 1 and st["ctx_failed"] == 1
    assert pair.ctx.counters["engine_failed"] == 1
    assert pair.ctx.ctx_inflight(6) and pair.ctx.ctx_poll() == []
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 0)


# ---- the write window and the copy bound ------------------------------------------------------------


def test_a_credit_past_the_write_window_issues_no_copy(lib, make_pair):
    """The destination comes only after the window: the GEN refuses the credit and no batch call is made.

    The refusal is a truthful failed CHUNK_DONE (nothing was issued), so the CTX gets the destination back at
    once and the GEN core is answered DROPPED.
    """
    window = 0.3
    pair = make_pair(write_window_s=window)
    pair.add(61)
    pair.ctx_core.no_dest.add(61)
    pair.submit(61)
    assert _until(lambda: 61 in pair.ctx_core.dest_requests)
    time.sleep(window + 0.2)
    pair.ctx.ctx_destination_ready(61, FakeDest(61, range(N_BLOCKS)))
    res = wait_poll(pair.ctx, 1, timeout=5)
    assert [(r[0], r[1]) for r in res] == [(61, records.CtxStatus.FAILED)]
    assert res[0][3] != "unfenced"
    assert pair.gen_core.wait(1)
    assert _answers(pair.gen_core) == [(61, 0, int(records.Answer.DROPPED))]
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) == 0
    g = pair.gen.stats()
    assert g["gen_late_credits"] == 1 and g["gen_ack_while_pending"] == 0
    # A return whose destination is there at once is still copied.
    pair.add(62)
    pair.submit(62)
    res = wait_poll(pair.ctx, 1)
    assert [(r[0], r[1]) for r in res] == [(62, records.CtxStatus.DONE)]


_WATCHDOG_CHILD = textwrap.dedent(
    """
    import sys, time
    sys.path.insert(0, {tests!r})
    import test_return_path_faults as T
    T.return_path_native.use_host_library({engine!r})
    lib = T.return_path_native.load(False)
    T.return_path_native.set_fault(lib, T.return_path_native.FAULT_RESET)
    pair = T._Pair(copy_bound_s={bound!r}, reuse_after_s=3700.0)
    pair.add(71)
    T.return_path_native.set_fault(lib, T.return_path_native.FAULT_HOLD_EVENTS, 1)
    pair.submit(71)
    print("submitted", flush=True)
    time.sleep(30)
    print("survived", flush=True)
    """
)


def test_watchdog_ends_the_process_at_the_copy_bound(host_engine):  # noqa: F811
    """A copy whose event never completes: the watchdog kills the GEN process at its issue + ``copy_bound_s``."""
    bound = 0.5
    here = os.path.dirname(os.path.abspath(__file__))
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", _WATCHDOG_CHILD.format(tests=here, engine=host_engine, bound=bound)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=here,
    )
    took = time.monotonic() - t0
    assert proc.returncode in (-9, 137), (proc.returncode, proc.stdout, proc.stderr[-2000:])
    assert "submitted" in proc.stdout and "survived" not in proc.stdout
    assert "a return copy has been outstanding" in proc.stderr, proc.stderr[-2000:]
    assert took < 30


def test_a_plan_after_its_group_ended_is_refused(lib, make_pair):
    """A writer that plans only after its aborted group reported copies nothing.

    It counts ``late_plans``, is answered DROPPED, and the destination its plan took goes back at once.
    """
    pair = make_pair(n_gen=2)
    pair.add(81)
    pair.submit(81, gen_rank=0)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 12
    )
    time.sleep(0.1)
    assert pair.ctx.ctx_poll() == []  # writer 1 never planned: the group waits
    pair.ctx.ctx_abort(81)
    res = wait_poll(pair.ctx, 1, timeout=5)
    assert [r[0] for r in res] == [81]
    batches = return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS)
    pair.submit(81, gen_rank=1)
    assert pair.gen_cores[1].wait(1)
    assert _answers(pair.gen_cores[1]) == [(81, 0, int(records.Answer.DROPPED))]
    late = wait_poll(pair.ctx, 1, timeout=5)
    assert [(r[0], r[1], r[3]) for r in late] == [(81, records.CtxStatus.FAILED, "plan")]
    assert late[0][2] is not res[0][2]  # the late plan's own destination, not the group's
    assert pair.ctx.stats()["ctx_late_plans"] == 1
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) == batches
    assert not pair.ctx.ctx_inflight(81)


def test_a_group_waits_for_a_plan_still_being_built(lib, make_pair):
    """A group whose present flows are final does not report while a writer's plan is pending.

    Writer 0's copy fails, and its failure is reported while writer 1's plan is held in the planner. Reporting
    then would hand the destination back while writer 1 is about to be granted it; the group reports only once
    writer 1's flow is final too, once, and no plan of it is late.
    """
    pair = make_pair(n_gen=2)
    pair.add(91)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
    return_path_native.set_fault(lib, return_path_native.FAULT_FAIL_BATCH_AT, 3)
    pair.submit(91, gen_rank=0)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 4
    )
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_PLANS, 1)
    pair.submit(91, gen_rank=1)
    assert _until(lambda: (91, 1) in pair.ctx_core.lookups)
    time.sleep(0.2)
    # Writer 0's failed credit is reported now: its flow is final, writer 1's plan is still held.
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 0)
    assert pair.gen_cores[0].wait(1)
    time.sleep(0.3)
    assert pair.ctx.ctx_poll() == [] and pair.ctx.ctx_inflight(91)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_PLANS, 0)
    res = wait_poll(pair.ctx, 1, timeout=5)
    assert [(r[0], r[1], r[3]) for r in res] == [(91, records.CtxStatus.FAILED, "copy_failed")]
    assert pair.gen_cores[1].wait(1)
    assert _answers(pair.gen_cores[1]) == [(91, 0, int(records.Answer.DONE))]
    time.sleep(0.2)
    assert pair.ctx.ctx_poll() == []
    assert pair.ctx.stats()["ctx_late_plans"] == 0
    assert not pair.ctx.ctx_inflight(91)


def test_an_abort_before_the_first_plan_is_kept_for_that_plan(lib, make_pair):
    """The abort reaches the engine before any plan of its request, so no group exists yet.

    The plan that arrives afterwards is not granted: its writer is answered DROPPED, nothing is copied, and
    the group reports FAILED (aborted) at once instead of waiting for writers the core no longer serves.
    """
    pair = make_pair(n_gen=2)
    pair.add(92)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_PLANS, 1)
    pair.submit(92, gen_rank=0)
    assert _until(lambda: (92, 0) in pair.ctx_core.lookups)
    time.sleep(0.2)
    pair.ctx.ctx_abort(92)
    time.sleep(0.1)
    return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_PLANS, 0)
    res = wait_poll(pair.ctx, 1, timeout=3)
    assert [(r[0], r[1], r[3]) for r in res] == [(92, records.CtxStatus.FAILED, "aborted")]
    assert pair.gen_cores[0].wait(1)
    assert _answers(pair.gen_cores[0]) == [(92, 0, int(records.Answer.DROPPED))]
    assert return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) == 0
    st = pair.ctx.stats()
    assert st["ctx_aborted_plans"] == 1 and st["ctx_late_plans"] == 0
    assert not pair.ctx.ctx_inflight(92)


def test_a_failed_plan_after_its_group_ended_gives_its_destination_back(lib, make_pair):
    """A writer whose plan fails (no meta) only after its group reported: the destination it took goes back."""
    pair = make_pair(n_gen=2)
    pair.add(93)
    del pair.ctx_core.metas[(93, 1)]
    pair.submit(93, gen_rank=0)
    assert _until(
        lambda: return_path_native.fault_counter(lib, return_path_native.COUNTER_BATCH_CALLS) >= 12
    )
    time.sleep(0.1)
    pair.ctx.ctx_abort(93)
    res = wait_poll(pair.ctx, 1, timeout=5)
    assert [r[0] for r in res] == [93]
    pair.submit(93, gen_rank=1)
    assert pair.gen_cores[1].wait(1)
    assert _answers(pair.gen_cores[1]) == [(93, 0, int(records.Answer.DROPPED))]
    late = wait_poll(pair.ctx, 1, timeout=5)
    assert [(r[0], r[1], r[3]) for r in late] == [(93, records.CtxStatus.FAILED, "plan")]
    assert pair.ctx.stats()["ctx_late_plans"] == 1
    assert not pair.ctx.ctx_inflight(93)
