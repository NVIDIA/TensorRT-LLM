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
"""The landing gate's rules (connectors/landing_gate.py), on a CPU model of CUDA streams.

What matters: a pass's compute never reads a prefix page before that page's own copy is done -- when a pass holds two
loads that issue at different times, when a loader reports its load before recording its event -- a load nobody
claimed is failed by the waiting executor even with no watchdog thread, a loader that comes back after its load was
failed writes nothing, a claimed load that never issues is a loud hang, and no lock of the gate can hold the watchdog
or the hang dump while a loader is stuck between its claim and its issue. Where a case is about one guard it runs
twice: with the gate as written it passes; with that guard taken out by a stand-in gate it fails -- so each test can
see the bug it guards against.

The model keeps CUDA's semantics where the gate depends on them: a stream runs its work in order; an event completes
when its stream reaches it; a stream wait on an event never recorded waits for nothing. The GPU test
(kv_cache_manager_v2_tests/test_landing_gate_gpu.py) repeats the ordering cases on real streams with byte compares.
"""

import queue
import threading
import time

import pytest

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG

TIMEOUT = 10.0
#: How long a case lets the compute run while a copy is still held: a gate as written keeps the read waiting, a
#: broken one lets it read the stale bytes within this window.
SETTLE_S = 0.5


class Stream:
    """Runs its work in order on its own thread."""

    def __init__(self, name):
        self.name = name
        self.cuda_stream = id(self)
        self._work = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"model-stream-{name}")
        self._thread.start()

    def _run(self):
        while True:
            item = self._work.get()
            if item is None:
                return
            item()

    def enqueue(self, fn):
        self._work.put(fn)

    def wait_event(self, event):
        snapshot = event.snapshot()
        if snapshot is not None:  # a wait on an event never recorded waits for nothing
            self.enqueue(lambda: snapshot.wait(TIMEOUT))

    def drain(self):
        done = threading.Event()
        self.enqueue(done.set)
        assert done.wait(TIMEOUT), f"stream {self.name} did not drain"

    def close(self):
        self._work.put(None)
        self._thread.join(TIMEOUT)


class Event:
    def __init__(self):
        self._latest = None

    def record(self, stream):
        reached = threading.Event()
        self._latest = reached
        stream.enqueue(reached.set)

    def snapshot(self):
        return self._latest

    def query(self):
        return self._latest is None or self._latest.is_set()


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Bench:
    """One rank: the gate, the execution stream, a loader stream per load, and the pages."""

    def __init__(self, gate_cls=LG.LandingGate, **gate_kwargs):
        self.exec = Stream("exec")
        self.loaders = []
        self.clock = Clock()
        self.hangs = []
        gate_kwargs.setdefault("on_hang", self.hangs.append)
        self.gate = gate_cls(event_factory=Event, clock=self.clock, **gate_kwargs)
        self.pages = {}
        self.reads = {}
        self.forward_error = []
        self.unclaimed = None

    def loader(self):
        stream = Stream(f"loader{len(self.loaders)}")
        self.loaders.append(stream)
        return stream

    def h2d(self, stream, page, data, hold=None):
        """Enqueue a host-to-device copy of `data` into `page` on `stream`, held until `hold` is set."""

        def copy():
            if hold is not None:
                assert hold.wait(TIMEOUT)
            self.pages[page] = data

        stream.enqueue(copy)

    def forward(self, number, pages, label):
        """The pass's forward, on a thread of its own (its host waits): wait for the issue, make the execution stream
        wait on the events, read `pages`. Returns the thread."""

        def run():
            try:
                events, self.unclaimed = self.gate.wait_issued(number)
            except LG.LandingHang as exc:
                self.forward_error.append(exc)
                return
            for event in events:
                self.exec.wait_event(event.raw)
            self.exec.enqueue(
                lambda: self.reads.__setitem__(label, [self.pages.get(p) for p in pages])
            )

        thread = threading.Thread(target=run, daemon=True, name=f"forward-{label}")
        thread.start()
        return thread

    def settle(self, label):
        """Give the compute SETTLE_S to read while copies are still held (see SETTLE_S)."""
        deadline = time.monotonic() + SETTLE_S
        while label not in self.reads and time.monotonic() < deadline:
            time.sleep(0.01)

    def finish(self):
        self.exec.drain()
        for stream in [self.exec, *self.loaders]:
            stream.close()


# ---- the guards, each taken out by a stand-in gate ----


class FirstLoadGate(LG.LandingGate):
    """Lets the forward go once the first load of its pass is issued."""

    def wait_issued(self, number):
        first = self._passes[number][0]
        assert first._issued.wait(TIMEOUT)
        return [first.event], []


class UncheckedEventGate(LG.LandingGate):
    """Takes an issue whose event is not recorded yet."""

    def issued(self, ticket, event):
        ticket.event = event
        ticket.state = LG.ISSUED
        ticket._issued.set()

    def wait_issued(self, number):
        events = []
        for ticket in self._passes[number]:
            assert ticket._issued.wait(TIMEOUT)
            events.append(ticket.event)
        return events, []


class NoClaimGate(LG.LandingGate):
    """Lets a loader whose load was already failed go on and copy."""

    def claim(self, ticket):
        ticket.owner = LG.LOADER
        return True


class WatchdogOnlyGate(LG.LandingGate):
    """The waiting executor never fails an unclaimed load itself: it relies on the watchdog thread."""

    def wait_issued(self, number):
        events = []
        for ticket in self._passes[number]:
            while not ticket._issued.is_set():
                if self._clock() - ticket.issued_at >= self._hard_s:
                    self._hang(ticket, self._clock() - ticket.issued_at)
                ticket._issued.wait(0.01)
        return events, []


class SharedLockGate(LG.LandingGate):
    """Holds one lock from a load's claim to its issue, as the first version held its lock across CUDA calls."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.lock = threading.Lock()

    def claim(self, ticket):
        self.lock.acquire()
        return super().claim(ticket)

    def issued(self, ticket, event):
        super().issued(ticket, event)
        self.lock.release()

    def scan(self):
        with self.lock:
            return super().scan()


def run_both(case):
    """The case with the gate as written must pass; with its guard taken out, fail."""
    good = case(LG.LandingGate)
    assert good["ok"], good
    broken = case(case.broken_gate)
    assert not broken["ok"], f"taking out the guard did not show: {broken}"


# ---- the cases ----


def two_loads_issue_apart(gate_cls):
    bench = Bench(gate_cls)
    number = bench.gate.begin_pass()
    t1 = bench.gate.add_load(number, 11)
    t2 = bench.gate.add_load(number, 12)
    bench.gate.close_pass(number)
    s1, s2 = bench.loader(), bench.loader()
    assert bench.gate.claim(t1) and bench.gate.claim(t2)
    hold1, hold2 = threading.Event(), threading.Event()
    bench.h2d(s1, "a", "loaded-a", hold1)
    bench.gate.issued_after(t1, s1)
    forward = bench.forward(number, ["a", "b"], "pass")
    time.sleep(0.05)
    bench.h2d(
        s2, "b", "loaded-b", hold2
    )  # the second load issues after the forward started waiting
    bench.gate.issued_after(t2, s2)
    hold1.set()
    bench.settle("pass")  # the second copy is still held
    hold2.set()
    forward.join(TIMEOUT)
    bench.finish()
    return {"ok": bench.reads.get("pass") == ["loaded-a", "loaded-b"], "reads": bench.reads}


two_loads_issue_apart.broken_gate = FirstLoadGate


def issue_before_record(gate_cls):
    """A loader that reports its load before it recorded the event: refused, so it records first and reports again."""
    bench = Bench(gate_cls)
    number = bench.gate.begin_pass()
    ticket = bench.gate.add_load(number, 21)
    bench.gate.close_pass(number)
    stream = bench.loader()
    assert bench.gate.claim(ticket)
    hold = threading.Event()
    bench.h2d(stream, "a", "loaded", hold)
    event = bench.gate.event()
    refused = False
    try:
        bench.gate.issued(ticket, event)  # not recorded yet
    except RuntimeError:
        refused = True
    forward = bench.forward(number, ["a"], "pass")
    if refused:
        event.record(stream)
        bench.gate.issued(ticket, event)
    bench.settle("pass")
    hold.set()
    if not refused:
        event.record(stream)
    forward.join(TIMEOUT)
    bench.finish()
    return {
        "ok": refused and bench.reads.get("pass") == ["loaded"],
        "refused": refused,
        "reads": bench.reads,
    }


issue_before_record.broken_gate = UncheckedEventGate


def late_loader_after_watchdog(gate_cls):
    bench = Bench(gate_cls, watchdog_s=2.0)
    number = bench.gate.begin_pass()
    ticket = bench.gate.add_load(number, 31)
    bench.gate.close_pass(number)
    bench.clock.now = 2.5
    released = bench.gate.scan()  # the watchdog fails it
    forward = bench.forward(number, ["a"], "pass")
    forward.join(TIMEOUT)
    stream = bench.loader()
    if bench.gate.claim(ticket):  # the loader comes back late
        bench.h2d(stream, "a", "late bytes")
        stream.drain()
    bench.finish()
    return {
        "ok": released == [31] and bench.gate.outcome(ticket) is False and "a" not in bench.pages,
        "released": released,
        "pages": bench.pages,
        "reads": bench.reads,
    }


late_loader_after_watchdog.broken_gate = NoClaimGate


def executor_fails_unclaimed_alone(gate_cls):
    """No watchdog thread runs: the waiting executor fails the load nobody claimed and its forward goes on."""
    bench = Bench(gate_cls, watchdog_s=2.0, hard_s=10.0)
    number = bench.gate.begin_pass()
    ticket = bench.gate.add_load(number, 41)
    bench.gate.close_pass(number)
    forward = bench.forward(number, ["a"], "pass")
    time.sleep(0.05)
    bench.clock.now = 3.0
    time.sleep(0.1)
    bench.clock.now = 11.0  # a gate that leaves it to the watchdog reaches its hard limit
    forward.join(TIMEOUT)
    bench.finish()
    return {
        "ok": not bench.forward_error
        and bench.unclaimed == [41]
        and bench.gate.outcome(ticket) is False
        and ticket.owner == LG.EXECUTOR
        and "pass" in bench.reads,
        "errors": bench.forward_error,
        "hangs": bench.hangs,
    }


executor_fails_unclaimed_alone.broken_gate = WatchdogOnlyGate


def stuck_loader_does_not_hold_the_watchdog(gate_cls):
    """A loader stuck between its claim and its issue (in a CUDA call, say): the watchdog's scan and the hang dump's
    snapshot still return at once."""
    bench = Bench(gate_cls, watchdog_s=2.0)
    number = bench.gate.begin_pass()
    stuck = bench.gate.add_load(number, 51)
    bench.gate.close_pass(number)
    other_pass = bench.gate.begin_pass()
    unclaimed = bench.gate.add_load(other_pass, 52)
    bench.gate.close_pass(other_pass)
    release = threading.Event()
    claimed = threading.Event()

    def loader():
        assert bench.gate.claim(stuck)
        claimed.set()
        release.wait(TIMEOUT)  # stuck
        stream = bench.loader()
        bench.gate.issued_after(stuck, stream)
        bench.gate.landed(stuck)

    threading.Thread(target=loader, daemon=True).start()
    assert claimed.wait(TIMEOUT)
    bench.clock.now = 2.5
    result = {}

    def watchdog():
        result["released"] = bench.gate.scan()
        result["snapshot"] = bench.gate.snapshot()

    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    thread.join(1.0)
    returned = not thread.is_alive()
    release.set()
    thread.join(TIMEOUT)
    bench.finish()
    return {
        "ok": returned
        and result.get("released") == [52]
        and bench.gate.outcome(unclaimed) is False,
        "returned": returned,
        "result": result,
    }


stuck_loader_does_not_hold_the_watchdog.broken_gate = SharedLockGate


@pytest.mark.parametrize(
    "case",
    [
        two_loads_issue_apart,
        issue_before_record,
        late_loader_after_watchdog,
        executor_fails_unclaimed_alone,
        stuck_loader_does_not_hold_the_watchdog,
    ],
    ids=lambda c: c.__name__,
)
def test_guard(case):
    run_both(case)


def test_a_claimed_load_never_issued_dumps_then_raises():
    bench = Bench(watchdog_s=2.0, hard_s=30.0)
    number = bench.gate.begin_pass()
    ticket = bench.gate.add_load(number, 61)
    bench.gate.close_pass(number)
    assert bench.gate.claim(ticket)
    forward = bench.forward(number, ["a"], "pass")
    time.sleep(0.05)
    bench.clock.now = 5.0
    time.sleep(0.05)
    assert forward.is_alive()  # claimed: past the watchdog it is still the loader's
    bench.clock.now = 31.0
    forward.join(TIMEOUT)
    bench.finish()
    assert len(bench.forward_error) == 1 and "61" in str(bench.forward_error[0])
    assert len(bench.hangs) == 1 and "claimed by the loader but not issued" in bench.hangs[0]


def test_a_failure_after_the_issue_fails_the_outcome_and_the_judgment_gets_a_moment():
    bench = Bench()
    number = bench.gate.begin_pass()
    bad = bench.gate.add_load(number, 71)
    good = bench.gate.add_load(number, 72)
    bench.gate.close_pass(number)
    stream = bench.loader()
    for ticket in (bad, good):
        assert bench.gate.claim(ticket)
        bench.gate.issued_after(ticket, stream)
    events, unclaimed = bench.gate.wait_issued(number)
    assert len(events) == 2 and unclaimed == []
    assert bench.gate.outcome(bad) is None  # issued, not judged yet
    bench.gate.loader_failed(bad)  # its scan failed after the forward was let go
    assert bench.gate.outcome(bad) is False and bad.why == "after issue" and bench.gate.failed(71)
    threading.Timer(0.1, bench.gate.landed, args=(good,)).start()
    assert bench.gate.wait_outcome(good, 5.0) is True
    bench.finish()


def test_issue_needs_the_loaders_claim():
    bench = Bench()
    number = bench.gate.begin_pass()
    ticket = bench.gate.add_load(number, 81)
    bench.gate.close_pass(number)
    with pytest.raises(RuntimeError, match="issued by a none owner"):
        bench.gate.issued_after(ticket, bench.loader())
    bench.finish()


def test_cap_counts_and_the_event_pool():
    bench = Bench(cap_per_pass=2)
    number = bench.gate.begin_pass()
    t1 = bench.gate.add_load(number, 91)
    t2 = bench.gate.add_load(number, 92)
    assert bench.gate.add_load(number, 93) is None  # over the cap
    bench.gate.close_pass(number)
    assert bench.gate.add_load(number, 94) is None  # closed
    stream = bench.loader()
    assert bench.gate.claim(t1)
    event = bench.gate.issued_after(t1, stream)
    bench.gate.landed(t1)
    bench.clock.now = 3.0
    assert bench.gate.scan() == [92]
    assert not bench.gate.claim(t2)  # its loader came late
    bench.gate.forget(91)
    bench.gate.forget(92)
    assert bench.gate.event() is event  # back in the pool once forgotten
    assert not bench.gate.has_loads(number)
    stats = bench.gate.stats
    assert (stats["landed"], stats["failed_unclaimed"], stats["issued"], stats["lost_claims"]) == (
        1,
        1,
        1,
        1,
    )
    bench.finish()


# ---- fetch-at-bind step 1: a parked load's ticket in no pass, attached later (FETCH_AT_BIND_ENV) ----


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class _Event:
    def __init__(self):
        self.recorded_on = None

    def record(self, stream):
        self.recorded_on = stream


def test_a_ticket_in_no_pass_is_never_timed_out_and_its_watchdog_starts_at_the_attach():
    clock = _Clock()
    gate = LG.LandingGate(event_factory=_Event, watchdog_s=2.0, hard_s=60.0, clock=clock)
    ticket = gate.open_load(7)
    clock.t += (
        30.0  # parked for long, its loader not there yet: nothing waits for it, nobody fails it
    )
    assert gate.scan() == [] and gate.outcome(ticket) is None and ticket.pass_no is None
    number = gate.begin_pass()
    assert (
        gate.attach(number, 7) is ticket
        and ticket.pass_no == number
        and ticket.issued_at == clock.t
    )
    gate.close_pass(number)
    assert gate.scan() == []  # just taken: its watchdog counts from now
    clock.t += 2.5
    assert gate.scan() == [7] and gate.outcome(ticket) is False  # now a pass waits for it
    assert "in no pass" not in gate.snapshot()


def test_an_attached_ticket_already_issued_or_landed_gives_its_recorded_event_at_once():
    gate = LG.LandingGate(event_factory=_Event, watchdog_s=2.0)
    for reservation, land in ((1, False), (2, True)):
        ticket = gate.open_load(reservation)
        assert gate.claim(ticket)
        gate.issued_after(ticket, "loader-stream")
        if land:
            gate.landed(ticket)
    number = gate.begin_pass()
    assert gate.attach(number, 1) is not None and gate.attach(number, 2) is not None
    gate.close_pass(number)
    events, unclaimed = gate.wait_issued(number)
    assert unclaimed == [] and [e.raw.recorded_on for e in events] == [
        "loader-stream",
        "loader-stream",
    ]


def test_attach_refuses_a_failed_load_a_ticket_in_a_pass_already_and_a_full_or_closed_pass():
    gate = LG.LandingGate(event_factory=_Event, cap_per_pass=1)
    failed = gate.open_load(1)
    gate.loader_failed(failed)
    gate.open_load(2)
    gate.open_load(3)
    number = gate.begin_pass()
    assert gate.attach(number, 1) is None  # failed: its request goes the failed load's way
    assert gate.attach(number, 2) is not None and gate.attach(number, 2) is None  # once
    assert gate.attach(number, 3) is None  # the pass is full
    gate.close_pass(number)
    other = gate.begin_pass()
    gate.close_pass(other)
    assert gate.attach(other, 3) is None  # closed
    assert gate.attach(gate.begin_pass(), 99) is None  # no such load
    assert "in no pass" in gate.snapshot()  # reservation 3
