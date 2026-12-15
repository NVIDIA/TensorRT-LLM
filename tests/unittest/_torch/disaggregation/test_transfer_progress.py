# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of the doorbell the executor's idle pacing waits on, and of two of its ring sites."""

import contextlib
import errno
import functools
import itertools
import math
import os
import queue
import select
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest

from tensorrt_llm._torch.disaggregation import progress as progress_module
from tensorrt_llm._torch.disaggregation.progress import TransferProgress

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def doorbell():
    if not TransferProgress.supported():
        pytest.skip("needs eventfd and poll")
    progress = TransferProgress()
    assert progress.start()
    yield progress
    progress.stop(5)
    # The eventfd is this fixture's own; a test that reset the doorbell (_forget) closed it already.
    if progress._fd is not None:
        os.close(progress._fd)


@pytest.fixture
def writes(monkeypatch):
    """The eventfd writes the doorbell makes."""
    written = []
    real = os.eventfd_write if hasattr(os, "eventfd_write") else None

    def record(fd, value):
        written.append(value)
        real(fd, value)

    monkeypatch.setattr(progress_module.os, "eventfd_write", record)
    return written


def test_nothing_rings_before_start():
    progress = TransferProgress()
    owner = object()
    progress.ring()
    progress.wake_by(time.monotonic(), owner, "clock")
    assert not progress.started and progress.rings() == 0
    assert progress.next_deadline(owner) is None


def test_a_doorbell_that_cannot_open_its_eventfd_does_not_start(monkeypatch):
    """Out of descriptors, start() reports that the loop cannot pace on progress, so the
    executor keeps the fixed sleep instead of failing to construct."""
    if not TransferProgress.supported():
        pytest.skip("needs eventfd and poll")

    def refuse(*args):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(progress_module.os, "eventfd", refuse)
    progress = TransferProgress()
    assert progress.start() is False
    progress.ring()
    assert not progress.started and progress.rings() == 0


@pytest.mark.parametrize(
    "error",
    [OSError(errno.ENOMEM, "Cannot allocate memory"), MemoryError()],
    ids=["os_error", "other_error"],
)
def test_a_doorbell_that_cannot_poll_its_eventfd_closes_it(monkeypatch, error):
    """A failed poll setup closes the eventfd it opened. An OSError then reports that the loop
    cannot pace on progress, as a refused eventfd does; another error propagates."""
    if not TransferProgress.supported():
        pytest.skip("needs eventfd and poll")
    opened = []
    real_eventfd = os.eventfd

    def eventfd(*args):
        opened.append(real_eventfd(*args))
        return opened[-1]

    class FailingPoll:
        def register(self, fd, events):
            raise error

    monkeypatch.setattr(progress_module.os, "eventfd", eventfd)
    monkeypatch.setattr(progress_module.select, "poll", FailingPoll)
    progress = TransferProgress()
    if isinstance(error, OSError):
        assert progress.start() is False
    else:
        with pytest.raises(MemoryError):
            progress.start()
    assert not progress.started and len(opened) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(opened[0])
    assert closed.value.errno == errno.EBADF


def test_an_unarmed_ring_only_counts(doorbell, writes):
    """While the loop computes, a ring costs no system call."""
    doorbell.ring()
    doorbell.ring()
    assert doorbell.rings() == 2 and writes == []


def test_a_ring_after_the_snapshot_ends_the_wait_at_once(doorbell, writes):
    """A ring between the snapshot and the wait shows in the count, which the
    armed wait re-checks before it parks."""
    since = doorbell.rings()
    doorbell.ring()
    start = time.monotonic()
    assert doorbell.wait(since, 5.0) is True
    assert time.monotonic() - start < 1.0 and writes == []


def test_a_ring_while_parked_writes_the_eventfd_and_ends_the_wait(doorbell, writes):
    """A ring while the wait is armed writes the eventfd, which ends the parked wait. The ring
    comes once the wait has armed (its poll starts), and the wait's own bound only protects the
    test. Fail-before (a timer, and no bound): a ring before the arm only counted, so the test
    failed though the code was right, and a lost write hung it."""
    poll = doorbell._poller = _ArmedPoll(doorbell._poller)
    since = doorbell.rings()
    ringer = threading.Thread(target=lambda: poll.armed.wait(5) and doorbell.ring())
    ringer.start()
    try:
        assert doorbell.wait(since, 5.0) is True
    finally:
        ringer.join(5)
    assert writes == [1]
    # The poll returned the readable eventfd, not its bound: the write ended the wait.
    assert poll.returned == [[(doorbell.fileno(), select.POLLIN)]]


class _ArmedPoll:
    """Wraps a doorbell's poller. Each poll, which runs with the wait armed, sets ``armed`` and,
    given ``release``, waits for it (bounded) before polling; ``asked`` gets each poll's bound in
    ms, and ``returned`` what each poll returned. A poll unbounded or longer than any wait of these
    tests (5 s) fails before it arms, rather than hang the test where nothing ends it."""

    def __init__(self, poller, release=None):
        self._poller = poller
        self.armed = threading.Event()
        self.release = release
        self.asked = []
        self.returned = []

    def register(self, fd, events):
        self._poller.register(fd, events)

    def unregister(self, fd):
        self._poller.unregister(fd)

    def poll(self, timeout_ms):
        assert 0 <= timeout_ms <= 5000, f"an unbounded poll ({timeout_ms} ms)"
        self.armed.set()
        self.asked.append(timeout_ms)
        if self.release is not None:
            self.release.wait(5)
        events = self._poller.poll(timeout_ms)
        self.returned.append(events)
        return events


def test_rings_while_parked_end_one_wait(doorbell, writes):
    """Two rings while the wait is armed both write the eventfd, and the wait drains both, so the
    next wait does not end on either."""
    poll = doorbell._poller = _ArmedPoll(doorbell._poller, release=threading.Event())
    since = doorbell.rings()

    def ring_twice():
        if poll.armed.wait(5):
            doorbell.ring()
            doorbell.ring()
        poll.release.set()

    ringer = threading.Thread(target=ring_twice)
    ringer.start()
    assert doorbell.wait(since, 5.0) is True
    ringer.join(5)
    assert writes == [1, 1]
    assert doorbell.wait(doorbell.rings(), 0.01) is False


def test_the_wait_ends_at_its_timeout(doorbell):
    start = time.monotonic()
    assert doorbell.wait(doorbell.rings(), 0.05) is False
    assert time.monotonic() - start >= 0.04


def test_a_ring_calls_the_relay_while_one_is_set(doorbell):
    """A follower rank's group pace relays its rings to the leader."""
    calls = []
    doorbell.set_relay(lambda: calls.append(doorbell.rings()))
    doorbell.ring()
    doorbell.set_relay(None)
    doorbell.ring()
    assert calls == [1] and doorbell.rings() == 2


def test_a_wait_on_a_poll_set_ends_when_another_source_is_ready(doorbell):
    """A group's leader polls its eventfd together with its followers' relay endpoints. Another
    source ends the wait without a ring (False), and the wait reports it in ``ready``, which a
    timeout leaves empty, so that the leader reads only that source; a write to the eventfd, as a
    follower on the leader's node relays, ends it as a ring does (True), and is no source to
    report."""
    read_end, write_end = os.pipe()
    os.set_blocking(read_end, False)  # its drain below cannot block, whatever the writer did
    relay = os.dup(doorbell.fileno())
    # Each writer is stopped and joined before the descriptors close, also when an assertion
    # fails first: a late write must not land on a closed or reused descriptor.
    writers = []
    try:
        poller = select.poll()
        poller.register(doorbell.fileno(), select.POLLIN)
        poller.register(read_end, select.POLLIN)
        writers.append(threading.Timer(0.05, os.write, (write_end, b"x")))
        writers[-1].start()
        ready = []
        assert doorbell.wait(doorbell.rings(), 5.0, poller=poller, ready=ready) is False
        assert ready == [read_end], f"the wait reported {ready}, not the source that ended it"
        writers[-1].join()
        os.read(read_end, 1)
        writers.append(threading.Timer(0.05, os.eventfd_write, (relay, 1)))
        writers[-1].start()
        start = time.monotonic()
        ready = []
        assert doorbell.wait(doorbell.rings(), 5.0, poller=poller, ready=ready) is True
        assert time.monotonic() - start < 1.0
        assert ready == [], f"the wait reported {ready} as other sources"
        writers[-1].join()
    finally:
        for writer in writers:
            writer.cancel()
            writer.join(5)
        os.close(relay)
        os.close(read_end)
        os.close(write_end)


def test_a_doorbell_has_no_fileno_before_start():
    with pytest.raises(ValueError):
        TransferProgress().fileno()


def test_a_registered_deadline_bounds_the_wait(doorbell):
    """A registered deadline bounds a wait that has no timeout of its own. A poll that the
    deadline did not bound, with no bound or a longer one, fails before it polls, rather than
    hang the test."""
    real = doorbell._poller
    asked = []

    class Bounded:
        def poll(self, timeout_ms):
            asked.append(timeout_ms)
            assert 0 <= timeout_ms <= 50, "the registered deadline did not bound the poll"
            return real.poll(timeout_ms)

    owner = object()
    doorbell._poller = Bounded()
    # The clock starts before the deadline counts from it, so a slow test cannot shorten the wait.
    start = time.monotonic()
    doorbell.wake_by(start + 0.05, owner, "clock")
    assert doorbell.wait(doorbell.rings(), None, owner=owner) is False
    assert 0.04 <= time.monotonic() - start < 5.0
    assert len(asked) == 1


def test_a_passed_deadline_ends_the_wait_at_once_and_is_dropped(doorbell):
    owner = object()
    doorbell.wake_by(time.monotonic() - 1.0, owner, "clock")
    start = time.monotonic()
    assert doorbell.wait(doorbell.rings(), 5.0, owner=owner) is False
    assert time.monotonic() - start < 1.0
    assert doorbell.next_deadline(owner) is None
    assert doorbell.wait(doorbell.rings(), 0.01, owner=owner) is False


def test_each_executors_waits_see_only_its_own_deadlines(doorbell):
    """The doorbell is one per process, and two executors of one process (in-process workers) may
    pace on it. A wait sees only its own executor's deadlines: another's passed deadline neither
    ends it nor goes with it, and still ends that executor's next wait at once. Each source of an
    executor's deadlines holds one, which the next replaces, and a group pace's next_deadline and
    drop_deadlines see only their own executor's. Fail-before: every wait took every passed
    deadline, so one executor's wait ended on the other's, which then waited on."""
    first, second = object(), object()
    doorbell.wake_by(time.monotonic() - 1.0, first, "clock")
    start = time.monotonic()
    assert doorbell.wait(doorbell.rings(), 0.05, owner=second) is False
    assert time.monotonic() - start >= 0.04, "a wait ended on another executor's deadline"
    assert doorbell.next_deadline(second) is None
    start = time.monotonic()
    assert doorbell.wait(doorbell.rings(), 5.0, owner=first) is False
    assert time.monotonic() - start < 1.0, "the executor's passed deadline did not end its wait"
    assert doorbell.next_deadline(first) is None
    later = time.monotonic() + 60.0
    doorbell.wake_by(later, first, "clock")
    doorbell.wake_by(later + 2.0, first, "drain")
    doorbell.wake_by(later + 1.0, first, "clock")  # replaces the clock's, keeps the drain's
    assert doorbell.next_deadline(first) == later + 1.0
    doorbell.drop_deadlines(later + 1.0, second)
    assert doorbell.next_deadline(first) == later + 1.0
    doorbell.drop_deadlines(later + 1.0, first)
    assert doorbell.next_deadline(first) == later + 2.0


@pytest.mark.parametrize(
    "deadline, timeout, polled_ms",
    [(100.05, None, 0.0), (101.0, None, 900.0), (101.0, 0.12, 20.0)],
    ids=["passed_while_waiting_for_the_lock", "future", "the_callers_timeout"],
)
def test_the_wait_reads_the_clock_once_it_holds_the_deadline_lock(
    doorbell, monkeypatch, deadline, timeout, polled_ms
):
    """The wait bounds its poll by the executor's deadlines from a clock read once it holds the
    lock that guards them: time spent waiting for that lock (here 0.1 s, as while another
    executor's thread starts its fence helper under it) is not waited again. A deadline 50 ms out
    has passed once the lock is held, so the poll is 0 ms and the deadline is taken; one 1 s out
    bounds the poll by the 0.9 s left. Nor is it waited again under the caller's own timeout: one
    of 0.12 s, under that 1 s deadline, bounds the poll by the 0.02 s left of it. Fail-before:
    with the clock read before the lock, the passed deadline bounded the poll by 50 ms and the
    later one by the whole second; with the lock wait not taken out of the caller's timeout, that
    timeout bounded it by its whole 0.12 s."""
    clock = {"now": 100.0}
    monkeypatch.setattr(
        progress_module, "time", SimpleNamespace(monotonic=lambda: clock["now"], sleep=time.sleep)
    )
    owner = object()
    doorbell.wake_by(deadline, owner, "clock")
    asked = []

    class Recorded:
        def poll(self, timeout_ms):
            asked.append(timeout_ms)
            return []

    class TakenLate:
        """The deadline lock, which the wait gets 0.1 s after it asks for it."""

        def __init__(self, lock):
            self._lock = lock

        def __enter__(self):
            self._lock.acquire()
            clock["now"] += 0.1
            return self

        def __exit__(self, *exc_info):
            self._lock.release()

    monkeypatch.setattr(doorbell, "_poller", Recorded())
    monkeypatch.setattr(doorbell, "_lock", TakenLate(doorbell._lock))
    assert doorbell.wait(doorbell.rings(), timeout, owner=owner) is False
    assert asked == [pytest.approx(polled_ms)], f"polled for {asked} ms"
    assert doorbell.next_deadline(owner) == (None if polled_ms == 0.0 else deadline)


_OWNER = object()
"""The executor token (wake_by, ring_after) of the tests that pace one executor's fences."""


def _helper(progress, owner=_OWNER):
    """``owner``'s fence helper thread, or None."""
    helper = progress._helpers.get(owner)
    return None if helper is None else helper[1]


def _stop(progress):
    """End the helper threads before the test returns: the per-test thread-leak check runs then,
    before any teardown."""
    threads = [thread for _, thread in progress._helpers.values()]
    progress.stop(5)
    assert not any(thread.is_alive() for thread in threads)


@pytest.mark.parametrize("fails", [False, True], ids=["completes", "fails"])
def test_the_fence_thread_rings_after_the_fence(doorbell, fails):
    """The helper thread rings once the fence's blocking event is synchronized,
    and rings when synchronizing fails too, so the loop's poll finds the error."""
    synced = threading.Event()

    class _Fence:
        def synchronize(self):
            synced.set()
            if fails:
                raise RuntimeError("device error")

    since = doorbell.rings()
    doorbell._ring_when_done(_Fence(), _OWNER)
    try:
        assert doorbell.wait(since, 5.0) is True
        assert synced.is_set()
    finally:
        _stop(doorbell)


class _FailingFence:
    def synchronize(self):
        raise RuntimeError("device error")


def test_a_failed_fence_rings_and_the_thread_rings_after_the_next(doorbell, monkeypatch):
    """A fence whose synchronize raises rings, and the thread lives on to ring after the next."""
    uncaught = []
    monkeypatch.setattr(threading, "excepthook", uncaught.append)
    released = threading.Event()

    class _Fence:
        def synchronize(self):
            released.wait(5)

    since = doorbell.rings()
    doorbell._ring_when_done(_FailingFence(), _OWNER)
    try:
        assert doorbell.wait(since, 5.0) is True
        since = doorbell.rings()
        doorbell._ring_when_done(_Fence(), _OWNER)
        released.set()
        assert doorbell.wait(since, 5.0) is True
        assert _helper(doorbell).is_alive() and uncaught == []
    finally:
        released.set()
        _stop(doorbell)


def test_the_fence_thread_ends_quietly_at_exit(doorbell, monkeypatch):
    """At exit a None ends the thread at its next fence, after a failed one too: no uncaught
    exception, and nothing left writing while the interpreter finalizes."""
    at_exit = []
    monkeypatch.setattr(progress_module.atexit, "register", lambda *call: at_exit.append(call))
    uncaught = []
    monkeypatch.setattr(threading, "excepthook", uncaught.append)
    since = doorbell.rings()
    doorbell._ring_when_done(_FailingFence(), _OWNER)
    thread = _helper(doorbell)
    try:
        assert doorbell.wait(since, 5.0) is True
        assert len(at_exit) == 1
        function, *args = at_exit[0]
        function(*args)  # as the interpreter does at exit: stop() without waiting
        thread.join(5)
        assert not thread.is_alive() and uncaught == []
        assert doorbell._helpers == {}
    finally:
        _stop(doorbell)


class _DoneFence:
    def synchronize(self):
        pass


def test_stop_ends_the_thread_after_the_fences_queued_before_and_a_later_fence_starts_another(
    doorbell,
):
    since = doorbell.rings()
    doorbell._ring_when_done(_DoneFence(), _OWNER)
    first = _helper(doorbell)
    doorbell.stop(5)
    assert not first.is_alive() and doorbell.rings() == since + 1
    since = doorbell.rings()
    doorbell._ring_when_done(_DoneFence(), _OWNER)
    try:
        assert doorbell.wait(since, 5.0) is True
        assert _helper(doorbell) is not first
    finally:
        _stop(doorbell)


def _private_streams(monkeypatch, make) -> list:
    """Stand in multi_stream_utils.private_stream, which ring_after takes its ring streams from: one
    stream per device and purpose, made by ``make`` and kept, as the real one keeps each. Returns
    the streams made, in order."""
    made = []

    @functools.cache
    def private_stream(device: int, purpose: str):
        stream = make()
        stream.device, stream.purpose = device, purpose
        made.append(stream)
        return stream

    module = ModuleType("tensorrt_llm._torch.modules.multi_stream_utils")
    module.private_stream = private_stream
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return made


def test_ring_after_rings_once_the_fence_completes_and_not_before(doorbell, monkeypatch):
    """ring_after has a side stream wait for the recorded fence and record a blocking-sync event
    after it, which the fence helper synchronizes on before it rings: no ring while the fence is
    pending, and one once it completes. Fail-before: no test ran the real ring_after, so one that
    rang at once, or recorded its event without the stream's wait, passed."""
    entered, completed = threading.Event(), threading.Event()
    events = []

    class Stream:
        def __init__(self):
            self.waits_for = []

        def wait_event(self, event):
            self.waits_for.append(event)

    class Event:
        def __init__(self, blocking=False):
            self.blocking, self.after = blocking, None
            events.append(self)

        def record(self, stream):
            self.after = list(stream.waits_for)

        def synchronize(self):
            entered.set()
            completed.wait(5)

    cuda = SimpleNamespace(current_device=lambda: 0, Stream=Stream, Event=Event)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    _private_streams(monkeypatch, Stream)
    fence = object()  # the admission's recorded readiness event
    since = doorbell.rings()
    try:
        doorbell.ring_after(fence, _OWNER)
        assert entered.wait(5), "the helper did not wait for the fence"
        assert doorbell.rings() == since, "it rang before the fence completed"
        assert [(e.blocking, e.after) for e in events] == [(True, [fence])]
        completed.set()
        assert doorbell.wait(since, 5.0) is True
        assert doorbell.rings() == since + 1
    finally:
        completed.set()
        _stop(doorbell)


def test_a_fence_thread_that_cannot_start_leaves_none_behind(doorbell, monkeypatch):
    """A fence helper that cannot start (no thread left to start) raises to the caller, which
    leaves that fence's receive to polling (DisaggTransferCoordinator.receive_gen_init), and leaves
    no queue that nothing reads: the next fence starts a thread that rings, and stop has a thread
    to end. Fail-before: the next fence went onto the dead queue and never rang, and stop raised
    that it cannot join a thread that never started."""
    real_thread = threading.Thread
    starts = []

    class FirstStartFails(real_thread):
        def start(self):
            starts.append(self.name)
            if len(starts) == 1:
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(progress_module.threading, "Thread", FirstStartFails)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        doorbell._ring_when_done(_DoneFence(), _OWNER)
    assert doorbell._helpers == {}
    since = doorbell.rings()
    doorbell._ring_when_done(_DoneFence(), _OWNER)
    try:
        assert doorbell.wait(since, 5.0) is True
        assert len(starts) == 2
    finally:
        _stop(doorbell)


class _HeldFence:
    """A fence whose ``synchronize`` returns only once ``done`` is set: GPU work still running."""

    def __init__(self) -> None:
        self.entered, self.done = threading.Event(), threading.Event()

    def synchronize(self):
        self.entered.set()
        self.done.wait(10)


def test_each_executors_fence_rings_on_a_helper_of_its_own(doorbell):
    """Two executors pace in one process (in-process workers). The first's fence is still pending
    when the second's completes: the second's rings at once, on a helper of its own, and the
    first's rings once its fence completes. Fail-before: one helper synchronized every fence of
    the process in turn, so the completed fence waited for the pending one, and so did the
    publish of its receive and its executor's pace."""
    first, second = object(), object()
    held = _HeldFence()
    try:
        doorbell._ring_when_done(held, first)
        assert held.entered.wait(5), "the first executor's helper did not wait for its fence"
        since = doorbell.rings()
        doorbell._ring_when_done(_DoneFence(), second)
        assert doorbell.wait(since, 5.0) is True, "the second executor's fence did not ring"
        assert doorbell.rings() == since + 1 and not held.done.is_set()
        assert _helper(doorbell, first) is not _helper(doorbell, second)
        since = doorbell.rings()
        held.done.set()
        assert doorbell.wait(since, 5.0) is True
    finally:
        held.done.set()
        _stop(doorbell)


def _cuda_stand_in(monkeypatch) -> tuple[list, list]:
    """A torch.cuda for ring_after: the ring streams it takes (private_stream), and its completion
    events, each with the stream it was recorded on and the events that stream had waited for by
    then. Its events complete at once. Its ``Stream()`` hands out a pool's 32 streams in turn, as
    PyTorch's does on each device. Its ``current_device()`` is its ``device``, 0 until a test
    sets another."""
    events = []

    class Stream:
        def __init__(self):
            self.waits_for = []

        def wait_event(self, event):
            self.waits_for.append(event)

    class Event:
        def __init__(self, blocking=False):
            self.stream, self.after = None, None
            events.append(self)

        def record(self, stream):
            self.stream, self.after = stream, list(stream.waits_for)

        def synchronize(self):
            pass

    pool, turn = [Stream() for _ in range(32)], itertools.count()
    cuda = SimpleNamespace(device=0, Stream=lambda: pool[next(turn) % len(pool)], Event=Event)
    cuda.current_device = lambda: cuda.device
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return _private_streams(monkeypatch, Stream), events


def test_each_executor_records_its_fences_on_a_ring_stream_of_its_own(doorbell, monkeypatch):
    """ring_after records an executor's completion event on a side stream of that executor's on
    the device, after that stream waits for the executor's fence: on the GPU, one executor's
    completion follows its own fences only, in order, and never another executor's on the same
    device. Fail-before: one ring stream per device ordered every completion after every fence
    recorded before it, whichever executor's."""
    _, events = _cuda_stand_in(monkeypatch)
    first, second = object(), object()
    try:
        doorbell.ring_after("first's fence", first)
        doorbell.ring_after("second's fence", second)
        doorbell.ring_after("first's next fence", first)
        ring = [event.stream for event in events]
        assert ring[2] is ring[0] and ring[1] is not ring[0]
        assert [event.after for event in events] == [
            ["first's fence"],
            ["second's fence"],
            ["first's fence", "first's next fence"],
        ]
    finally:
        _stop(doorbell)


def test_each_executors_ring_stream_is_a_private_stream_of_its_own(doorbell, monkeypatch):
    """ring_after takes each executor's ring stream from private_stream, under a purpose of that
    executor's, never from PyTorch's pool, whose 32 streams per device go round to every
    torch.cuda.Stream() of the process: there two executors' ring streams can be one stream, and a
    ring stream can be a model's or a communicator's, whose later work then waits for the fence.
    Here 31 pool streams are drawn between the two executors' first fences. Fail-before: the ring
    streams came from the pool, and the second executor's was the first's."""
    streams, events = _cuda_stand_in(monkeypatch)
    pool = sys.modules["torch"].cuda.Stream
    first, second = object(), object()
    try:
        doorbell.ring_after("first's fence", first)
        drawn = [pool() for _ in range(31)]  # the process's other streams, a model's say
        doorbell.ring_after("second's fence", second)
        ring = [event.stream for event in events]
        assert ring[1] is not ring[0], "the two executors' ring streams are one stream"
        assert not any(stream is other for stream in ring for other in drawn), "a pool stream"
        assert ring == streams and len({stream.purpose for stream in streams}) == 2
        assert all(stream.device == 0 for stream in streams)
    finally:
        _stop(doorbell)


def test_stop_ends_every_executors_helper_after_its_queued_fences(doorbell):
    """stop(), as at exit, ends each executor's helper once it has rung after the fences queued
    before: none is left writing while the interpreter finalizes, and none rings late. stop()
    forgets the helpers, so the test keeps them to join, on a failure too."""
    owners, held = [object(), object()], [_HeldFence(), _HeldFence()]
    threads = []
    try:
        for owner, fence in zip(owners, held):
            doorbell._ring_when_done(fence, owner)
        assert all(fence.entered.wait(5) for fence in held)
        threads = [_helper(doorbell, owner) for owner in owners]
        since = doorbell.rings()
        doorbell.stop()  # each helper's end goes after its fence; stop does not wait
        assert doorbell._helpers == {} and all(thread.is_alive() for thread in threads)
        for fence in held:
            fence.done.set()
        for thread in threads:
            thread.join(5)
        assert not any(thread.is_alive() for thread in threads)
        assert doorbell.rings() == since + 2
    finally:
        for fence in held:
            fence.done.set()
        for thread in threads:
            if thread is not None:  # None: that executor's helper never started
                thread.join(5)
        _stop(doorbell)


def test_release_ends_one_executors_helper_and_frees_its_ring_stream_after_its_fences(
    doorbell, monkeypatch
):
    """An executor's loop exit releases its fence helper, which still rings after the fence queued
    before, while another executor's helper rings on. The released executor's ring stream goes to
    a later executor (a rebind's new token), but only once that helper has rung after the
    released executor's fences, so the later executor's fences never wait behind them. The
    process keeps a private stream per executor pacing at once, not one per token. A later fence
    of the released token starts a new helper. Fail-before: each executor's first fence drew a
    pool stream, and none was taken back."""
    streams, events = _cuda_stand_in(monkeypatch)
    first, second, third, fourth = (object() for _ in range(4))
    held = _HeldFence()

    def ring_after(fence, owner):
        since = doorbell.rings()
        doorbell.ring_after(fence, owner)
        assert doorbell.wait(since, 5.0) is True
        return events[-1].stream

    released = None
    try:
        first_stream = ring_after("a fence", first)
        ring_after("a fence", second)
        doorbell._ring_when_done(held, first)
        assert held.entered.wait(5)
        released, kept = _helper(doorbell, first), _helper(doorbell, second)
        since = doorbell.rings()
        doorbell.release(first)
        assert first not in doorbell._helpers and released.is_alive()
        third_stream = ring_after("third's fence", third)
        assert third_stream is not first_stream, "the released stream went on with a fence on it"
        held.done.set()
        released.join(5)
        assert not released.is_alive() and doorbell.rings() == since + 2
        fourth_stream = ring_after("fourth's fence", fourth)
        assert fourth_stream is first_stream, "the released executor's ring stream was not reused"
        assert ring_after("first's fence after its release", first) not in streams[:3]
        assert _helper(doorbell, first) not in (None, released) and kept.is_alive()
        assert len(streams) == 4
    finally:
        held.done.set()
        if released is not None:
            released.join(5)  # release() took it out of the helpers that _stop ends
        _stop(doorbell)


def test_a_ring_stream_whose_last_fence_went_unmarked_goes_to_no_later_executor(
    doorbell, monkeypatch
):
    """A fence's ring stream waited for it, but the completion event after that wait could not be
    recorded: the stream may still wait for the fence, and no event tells when it is clear. At the
    executor's release its ring stream then goes to no later executor, as for one whose helper
    never ran, also after a fence of that executor's on another device recorded its event: that
    event follows the other device's ring stream only. A later fence of the same executor on the
    same device that records its event marks the stream again, and after that executor's release
    a later one takes its stream back. Fail-before: the record on the other device cleared the
    executor's mark, and the released stream went to the next executor with the unmarked wait
    still on it."""
    _, events = _cuda_stand_in(monkeypatch)
    cuda = sys.modules["torch"].cuda
    make_event, refuse = cuda.Event, []

    def event(blocking=False):
        made = make_event(blocking)
        if refuse:
            refuse.pop()

            def record(stream):
                raise RuntimeError("CUDA error: out of memory")

            made.record = record
        return made

    monkeypatch.setattr(cuda, "Event", event)
    first, second, third, fourth = (object() for _ in range(4))

    def ring_after(fence, owner):
        since = doorbell.rings()
        doorbell.ring_after(fence, owner)
        assert doorbell.wait(since, 5.0) is True
        return events[-1].stream

    def release(owner):
        helper = _helper(doorbell, owner)
        doorbell.release(owner)
        helper.join(5)
        assert not helper.is_alive()

    try:
        first_stream = ring_after("first's fence", first)
        refuse.append(True)
        with pytest.raises(RuntimeError, match="out of memory"):
            doorbell.ring_after("first's unmarked fence", first)
        assert first_stream.waits_for[-1] == "first's unmarked fence"
        cuda.device = 1
        assert ring_after("first's fence on device 1", first).device == 1
        cuda.device = 0
        release(first)
        second_stream = ring_after("second's fence", second)
        assert second_stream is not first_stream, (
            "the released stream went on with an unmarked wait on it"
        )
        assert "first's unmarked fence" not in second_stream.waits_for
        third_stream = ring_after("third's fence", third)
        refuse.append(True)
        with pytest.raises(RuntimeError, match="out of memory"):
            doorbell.ring_after("third's unmarked fence", third)
        assert ring_after("third's next fence", third) is third_stream
        release(third)
        assert ring_after("fourth's fence", fourth) is third_stream, (
            "a stream marked again by a later event was not reused"
        )
    finally:
        _stop(doorbell)


def test_a_helper_that_cannot_start_leaves_another_executors_helper_ringing(doorbell, monkeypatch):
    """One executor's fence helper cannot start (no thread left to start): that fence raises to its
    caller, which polls its receive on the fixed sleep, and leaves nothing behind for that
    executor, while another executor's running helper rings on. The first executor's next fence
    starts its helper."""
    real_thread = threading.Thread
    refuse = []

    class StartMayFail(real_thread):
        def start(self):
            if refuse:
                refuse.pop()
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(progress_module.threading, "Thread", StartMayFail)
    first, second = object(), object()
    try:
        since = doorbell.rings()
        doorbell._ring_when_done(_DoneFence(), second)
        assert doorbell.wait(since, 5.0) is True
        running = _helper(doorbell, second)
        refuse.append(True)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            doorbell._ring_when_done(_DoneFence(), first)
        assert first not in doorbell._helpers
        since = doorbell.rings()
        doorbell._ring_when_done(_DoneFence(), second)
        assert doorbell.wait(since, 5.0) is True and _helper(doorbell, second) is running
        since = doorbell.rings()
        doorbell._ring_when_done(_DoneFence(), first)
        assert doorbell.wait(since, 5.0) is True and _helper(doorbell, first) is not None
    finally:
        _stop(doorbell)


def test_a_wait_for_a_deadline_days_away_polls_within_polls_limit(doorbell):
    """poll(2) takes its timeout as a C int of milliseconds, and CPython refuses a longer one with
    OverflowError. A transfer timeout of days (a context send may wait three of them for its peer)
    makes such a wait, given as a timeout or registered as a deadline: it polls up to poll's
    limit, and the loop's next pace waits again. Fail-before: the wait asked poll for about
    3e9 ms, which raises."""
    asked = []

    class Recorder:
        def poll(self, timeout_ms):
            asked.append(timeout_ms)
            return []

    owner = object()
    assert doorbell.wait(doorbell.rings(), 3e6, poller=Recorder()) is False
    doorbell.wake_by(time.monotonic() + 3e6, owner, "drain")
    assert doorbell.wait(doorbell.rings(), None, poller=Recorder(), owner=owner) is False
    doorbell.drop_deadlines(time.monotonic() + 4e6, owner)
    assert asked == [2**31 - 1, 2**31 - 1]


def test_a_second_waiter_takes_the_fixed_sleep_while_one_is_parked(doorbell):
    """The doorbell is one per process, and so are its poll set and armed flag, while two
    executors of one process (in-process workers) can pace at once. One parks; the other sleeps
    the fixed pacing's 1 ms instead of polling the same set, which CPython refuses (RuntimeError,
    a concurrent poll) and which would let the first to return disarm the other. Fail-before:
    the second polled the same set."""
    poll = doorbell._poller = _ArmedPoll(doorbell._poller, release=threading.Event())
    since = doorbell.rings()
    first = []
    parked = threading.Thread(target=lambda: first.append(doorbell.wait(since, 5.0)))
    parked.start()
    try:
        assert poll.armed.wait(5), "the first waiter did not arm"
        start = time.monotonic()
        assert doorbell.wait(since, 5.0) is False  # no ring: it slept and returned
        assert time.monotonic() - start < 1.0
        assert poll.returned == []  # only the first waiter polls, and it is still parked
    finally:
        poll.release.set()
        doorbell.ring()
        parked.join(5)
    assert first == [True] and len(poll.returned) == 1


class _GatedFences(queue.SimpleQueue):
    """The fence helper's queue, whose fence puts wait at ``gate`` while it is closed."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()
        self.at_gate = threading.Event()

    def put(self, item, block=True, timeout=None):
        if item is not None and not self.gate.is_set():
            self.at_gate.set()
            self.gate.wait(5)
        super().put(item, block, timeout)


class _SignalingLock:
    """A lock that sets ``asked`` when the thread named ``name`` asks for it, before it waits."""

    def __init__(self, lock, name: str) -> None:
        self._lock, self._name = lock, name
        self.asked = threading.Event()

    def __enter__(self):
        if threading.current_thread().name == self._name:
            self.asked.set()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)

    def locked(self) -> bool:
        return self._lock.locked()


def test_a_stop_between_a_fences_pick_and_its_put_still_rings_for_it(doorbell, monkeypatch):
    """A fence goes on the helper's queue under the lock that stop() takes to detach the queue. A
    stop that comes while a submit holds the queue then waits for the put and queues its None
    after the fence, so the helper rings for the fence before it ends. The submit goes on only
    once the stop waits for the lock. Fail-before: the submit went on at once, so a stop that
    detached the queue without the lock passed whenever it ran after the put."""
    monkeypatch.setattr(progress_module.queue, "SimpleQueue", _GatedFences)
    since = doorbell.rings()
    doorbell._ring_when_done(_DoneFence(), _OWNER)  # the helper starts, on a gated queue
    assert doorbell.wait(since, 5.0) is True
    fences = doorbell._helpers[_OWNER][0]
    lock = doorbell._lock = _SignalingLock(doorbell._lock, "stopper")
    fences.gate.clear()
    since = doorbell.rings()
    submit = threading.Thread(target=doorbell._ring_when_done, args=(_DoneFence(), _OWNER))
    stopper = threading.Thread(target=doorbell.stop, args=(5,), name="stopper")
    try:
        submit.start()
        assert fences.at_gate.wait(5)
        held = lock.locked()
        stopper.start()
        assert lock.asked.wait(5), "stop did not wait for the lock"
        held_queue = doorbell._helpers.get(_OWNER, (None,))[0]
        assert held_queue is fences, "stop detached the queue while the submit held it"
        fences.gate.set()
        submit.join(5)
        stopper.join(5)
    finally:
        fences.gate.set()
        for thread in (submit, stopper):
            if thread.ident is not None:
                thread.join(5)
    assert held, "the fence was put outside the lock, so stop's None could come first"
    assert doorbell.wait(since, 5.0) is True
    assert doorbell._helpers == {}


# Run in a fresh interpreter, which loads the progress module from its file: the module registers
# its own fork hook for its TRANSFER_PROGRESS, and the child checks what that hook left.
_FORKED_CHILD = """
import errno, functools, importlib.util, os, sys, types

spec = importlib.util.spec_from_file_location("progress_under_test", sys.argv[1])
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)
doorbell = progress.TRANSFER_PROGRESS
assert doorbell.start()


class Stream:
    def wait_event(self, event):
        pass


class Done:
    def __init__(self, blocking=False):
        pass

    def record(self, stream):
        pass

    def synchronize(self):
        pass


# ring_after's torch and private streams, stood in
torch = types.ModuleType("torch")
torch.cuda = types.SimpleNamespace(current_device=lambda: 0, Event=Done)
streams = types.ModuleType("tensorrt_llm._torch.modules.multi_stream_utils")
streams.private_stream = functools.cache(lambda device, purpose: Stream())
sys.modules.update({"torch": torch, streams.__name__: streams})


def rings_after_a_fence(owner):
    since = doorbell.rings()
    doorbell.ring_after(object(), owner)
    return doorbell.wait(since, 5.0)


owners = (object(), object())
assert all(rings_after_a_fence(owner) for owner in owners)  # each executor's helper runs
assert sorted(doorbell._slots.values()) == [0, 1]  # and each has its ring stream
fd = doorbell.fileno()
pid = os.fork()
if pid == 0:
    code = 2
    try:
        try:
            os.fstat(fd)
            closed = False
        except OSError as error:
            closed = error.errno == errno.EBADF
        reset = (
            not doorbell.started
            and doorbell.rings() == 0
            and doorbell._helpers == {}
            and doorbell._slots == {}
            and doorbell._free_slots == []
            and doorbell._slots_made == 0
        )
        # None of the parent's helper threads runs here: a fence starts the child's own.
        own = reset and doorbell.start() and rings_after_a_fence(owners[0])
        code = 0 if closed and reset and own else 3
    finally:
        os._exit(code)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
os.fstat(fd)
assert doorbell.started and doorbell.fileno() == fd
assert all(rings_after_a_fence(owner) for owner in owners)  # the parent's helpers ring on
doorbell.stop(5)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_starts_without_the_doorbell():
    """The module's registered fork hook, in a real child: the child closes its copy of the
    eventfd and starts with no doorbell and with no executor's fence helper or ring-stream slot,
    since none of the parent's helper threads runs in it (a fence queued for one would never
    ring); its own doorbell's fence starts a helper of the child's that rings. The parent's
    descriptor stays open, and every executor's helper there rings on."""
    if not TransferProgress.supported():
        pytest.skip("needs eventfd and poll")
    child = subprocess.run(
        [sys.executable, "-I", "-c", _FORKED_CHILD, progress_module.__file__],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 0, child.stderr


def test_a_latched_retirement_deadline_rings(monkeypatch):
    """A latched retirement timeout fails the session's logical outcome, which
    the executor's status poll reads, so the watchdog rings."""
    from tensorrt_llm._torch.disaggregation.lifecycle import retirement

    rings = []
    monkeypatch.setattr(retirement.TRANSFER_PROGRESS, "ring", lambda: rings.append(None))
    clock = [0.0]
    watchdog = retirement.RetirementWatchdog(lambda event: None, clock=lambda: clock[0])
    owner = watchdog.create_owner(7, "receive", 1.0)
    assert owner.expose(object())

    clock[0] = 0.5
    watchdog.progress()
    assert rings == []

    clock[0] = 1.5
    watchdog.progress()
    watchdog.progress()
    assert rings == [None]


@pytest.mark.parametrize("rings", [True, False], ids=["ringing_put", "silent_put"])
def test_a_put_that_races_the_queue_check_ends_the_pace(doorbell, monkeypatch, rings):
    """pace_idle's queued-request check reads the request queue without its
    lock, so a put can land just after the check read it empty. The put rings
    once its item is queued, so the pace that follows does not park: it makes
    no poll. The control, the same put with no ring, parks: its one poll runs
    to its 300 ms bound with nothing ready. The ring, not the check, is what
    keeps the pace from parking. Fail-before (elapsed time): the ringing case,
    which makes no poll, could fail only under a stall.
    """
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import _RingingQueue

    monkeypatch.setattr(coordinator_module, "TRANSFER_PROGRESS", doorbell)
    poll = doorbell._poller = _ArmedPoll(doorbell._poller)
    requests = _RingingQueue(doorbell.ring if rings else lambda: None)
    waits = []
    real_wait = doorbell.wait

    def wait(*args, **kwargs):
        woke = real_wait(*args, **kwargs)
        waits.append(woke)
        return woke

    monkeypatch.setattr(doorbell, "wait", wait)

    def check_then_a_put_lands():
        found = len(requests.queue) > 0  # the snapshot: no lock
        requests.put(object())
        return found

    c = object.__new__(coordinator_module.DisaggTransferCoordinator)
    c._retiring_gen_receives = {}
    c._transfers = SimpleNamespace(has_any_inflight_requests=lambda: True)
    c._registry = SimpleNamespace(has_queued_requests=check_then_a_put_lands)
    c._dist = None
    c._paces_on_progress = True
    c._pace_group = None  # no group: this rank paces alone
    c._pending_ctx_transfer_failures = set()
    c._pause_hang_detector = contextlib.nullcontext
    c._pacing_owner = object()
    c._idle_wait_timeout = lambda: (False, 0.3)
    c._progress_seen = c._progress_counted = doorbell.rings()
    c._progress_quiet_paces = (
        coordinator_module._QUIET_PARK_PACES
    )  # the gate is open: it would park
    c._progress_gap = 0.0
    c._progress_decays = 0

    c.pace_idle()
    assert requests.qsize() == 1
    if rings:
        assert poll.asked == [], "the pace parked after the put's ring"
        assert False not in waits, "a wait ran to its bound after the ring"
    else:
        assert poll.asked == [pytest.approx(300)], "the pace did not park without a ring"
        assert poll.returned == [[]] and waits == [False]


def test_a_watched_descriptor_ends_the_wait_as_a_ring(doorbell):
    """A queue whose puts come from another process rings nothing here, so the doorbell watches its
    descriptor: one that turns readable ends the parked wait and counts as a ring. Unwatched, it
    no longer does."""
    read_end, write_end = os.pipe()
    writer = threading.Timer(0.05, os.write, (write_end, b"x"))
    try:
        doorbell.watch(read_end)
        since = doorbell.rings()
        writer.start()
        start = time.monotonic()
        assert doorbell.wait(since, 5.0) is True
        assert time.monotonic() - start < 1.0
        writer.join()
        assert doorbell.rings() == since + 1
        doorbell.unwatch(read_end)
        assert doorbell.wait(doorbell.rings(), 0.05) is False  # still readable, no longer watched
    finally:
        # Stopped and joined before the pipe closes, also when an assertion fails first.
        writer.cancel()
        if writer.ident is not None:
            writer.join(5)
        os.close(read_end)
        os.close(write_end)


def test_a_watched_descriptor_closed_under_the_wait_is_dropped(doorbell):
    """A watched descriptor that closes can never turn readable again: the wait drops it instead
    of returning at once on every later wait."""
    read_end, write_end = os.pipe()
    doorbell.watch(read_end)
    os.close(read_end)
    os.close(write_end)
    since = doorbell.rings()
    assert doorbell.wait(since, 5.0) is False  # the poll reports the closed descriptor
    start = time.monotonic()
    assert doorbell.wait(since, 0.05) is False
    assert time.monotonic() - start >= 0.04


def test_watching_before_start_does_nothing():
    """A watch before start records nothing: once the doorbell starts, that descriptor, readable
    all along, does not end a wait. Watched after start, it does."""
    if not TransferProgress.supported():
        pytest.skip("needs eventfd and poll")
    read_end, write_end = os.pipe()
    progress = TransferProgress()
    try:
        progress.watch(read_end)
        os.write(write_end, b"x")
        assert progress.start()
        start = time.monotonic()
        assert progress.wait(progress.rings(), 0.1) is False
        assert time.monotonic() - start >= 0.09
        progress.watch(read_end)
        since = progress.rings()
        assert progress.wait(since, 5.0) is True
        assert progress.rings() == since + 1
    finally:
        progress.stop(5)
        if progress._fd is not None:
            os.close(progress._fd)
        os.close(read_end)
        os.close(write_end)


def _paced_single_rank(coordinator_module, doorbell, has_queued_requests, owner=None):
    """A single rank's coordinator with a transfer pending and its park gate open; its wait for
    progress is bounded at 5 s. ``owner`` is its executor's token for its deadlines."""
    c = object.__new__(coordinator_module.DisaggTransferCoordinator)
    c._pacing_owner = owner
    c._retiring_gen_receives = {}
    c._transfers = SimpleNamespace(has_any_inflight_requests=lambda: True)
    c._registry = SimpleNamespace(has_queued_requests=has_queued_requests)
    c._dist = None
    c._paces_on_progress = True
    c._pace_group = None  # no group: this rank paces alone
    c._pending_ctx_transfer_failures = set()
    c._pause_hang_detector = contextlib.nullcontext
    c._idle_wait_timeout = lambda: (False, 5.0)
    c._progress_seen = c._progress_counted = doorbell.rings()
    c._progress_quiet_paces = coordinator_module._QUIET_PARK_PACES  # the gate is open: it parks
    c._progress_gap = 0.0
    c._progress_decays = 0
    return c


def test_a_context_send_failure_held_for_the_next_loop_head_ends_the_single_rank_pace(
    doorbell, monkeypatch
):
    """A single rank whose pass's reap found a context send's failure after the send left the
    transfer manager does not pace: the next loop head fails the request and frees its KV, and
    nothing rings for that, so the pass neither waits nor sleeps. Without one, the same pass parks,
    bounded by its wait's timeout. The doorbell's wait and the pace's sleep are recorded, not
    taken, so no thread's timing decides the outcome. Fail-before: the rank parked until a
    deadline or unrelated progress."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module

    monkeypatch.setattr(coordinator_module, "TRANSFER_PROGRESS", doorbell)
    waits, sleeps = [], []

    def wait(*args, **kwargs):
        waits.append(args)
        return False  # as at its bound, without waiting for it

    monkeypatch.setattr(doorbell, "wait", wait)
    monkeypatch.setattr(
        coordinator_module, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleeps.append)
    )
    since = doorbell.rings()
    for pending, parks in (({7}, False), (set(), True)):
        c = _paced_single_rank(coordinator_module, doorbell, lambda: False)
        c._idle_wait_timeout = lambda: (False, 0.3)
        c._pending_ctx_transfer_failures = set(pending)
        waits.clear()
        c.pace_idle()
        assert waits == ([(since, 0.3)] if parks else []), f"the pace's waits: {waits}"
        assert sleeps == [], f"the pace slept {sleeps} s"


def _governor_executor(queue):
    """Rank 0 of a single-rank executor that paces on progress, with the resource governor."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(rank=0, broadcast=lambda value, root=0: value)
    executor._paces_on_transfer_progress = True
    executor._resource_governor_enabled = True
    executor._resource_governor_queue = queue
    return executor


def _governor_queues(kind):
    """The governor's end and the executor's end of a resource governor queue.

    The multi-process queue's sender gives up a send after 5 s instead of blocking for a peer that
    never connects, so a test's putter always ends, and the sockets close only after it.
    """
    if kind == "in_process":
        from tensorrt_llm.executor.utils import IntraProcessQueue

        queue = IntraProcessQueue()
        return queue, queue
    import zmq

    from tensorrt_llm.executor.ipc import ZeroMqQueue

    sender = ZeroMqQueue(
        is_server=True, name="test_resource_governor", socket_options={zmq.SNDTIMEO: 5000}
    )
    return sender, ZeroMqQueue(sender.address, is_server=False, name="test_resource_governor")


def _primed(sender, governor) -> None:
    """Send a first request through a multi-process governor queue and take it: the connection is
    then up, and the readiness its socket's descriptor showed for it is taken, so that only a
    later request can end a wait on that descriptor."""
    # The governor's end connects at its first use, here; the sender's put waits for that.
    assert not governor.poll(0)
    sender.put("prime")
    assert governor.poll(5), "the governor queue's connection did not come up"
    assert governor.drain() == ["prime"]
    assert not governor.poll(0)


def _putter(sender, ready) -> tuple[threading.Thread, list]:
    """A thread that puts one governor request once ``ready()`` returns True; ``outcome`` gets None
    once the put returns, or what it raised."""
    outcome: list = []

    def put():
        if not ready():
            outcome.append(TimeoutError("the put never became ready"))
            return
        try:
            sender.put("truncate")
        except Exception as error:
            outcome.append(error)
        else:
            outcome.append(None)

    thread = threading.Thread(target=put, daemon=True)
    thread.start()
    return thread, outcome


@pytest.mark.parametrize("kind", ["in_process", "zeromq"])
def test_a_resource_governor_request_ends_the_single_rank_pace(doorbell, monkeypatch, kind):
    """A single rank paces on transfer progress with the resource governor too. Rank 0's governor
    sync at the loop head lets each later request end the wait: an in-process queue rings the
    doorbell after its put, and the doorbell watches the multi-process queue's ZeroMQ socket,
    whose puts come from another process. The request waits for the next loop head's drain, and
    it is there when the pace returns: its arrival ended the wait, not another readiness of the
    socket's descriptor. Fail-before: the governor kept the fixed sleep, and nothing ended a wait
    for its requests."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(coordinator_module, "TRANSFER_PROGRESS", doorbell)
    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    # The request comes once the pace's wait has armed (its poll starts), and that park must end
    # by it, not by its bound.
    poll = _ArmedPoll(doorbell._poller)
    monkeypatch.setattr(doorbell, "_poller", poll)
    waits = []
    real_wait = doorbell.wait

    def wait(*args, **kwargs):
        woke = real_wait(*args, **kwargs)
        waits.append(woke)
        return woke

    monkeypatch.setattr(doorbell, "wait", wait)
    sender, governor = _governor_queues(kind)
    putter = None
    try:
        if kind == "zeromq":
            _primed(sender, governor)
        executor = _governor_executor(governor)
        executor._sync_and_process_resource_governor_queue()  # the loop head: nothing yet
        c = _paced_single_rank(coordinator_module, doorbell, lambda: False)
        putter, outcome = _putter(sender, lambda: poll.armed.wait(5))
        start = time.monotonic()
        c.pace_idle()
        elapsed = time.monotonic() - start
        assert governor.poll(0), "the pace returned before the governor's request was there"
        putter.join(15)
        assert not putter.is_alive() and outcome == [None], f"the put: {outcome}"
        assert poll.armed.is_set(), "the pace never parked"
        assert waits and waits[-1] is True and False not in waits, f"waits: {waits}"
        assert elapsed < 1.0, "the governor's request did not end the pace"
        # The in-process put rings the eventfd; the multi-process one readies the watched socket.
        expected = doorbell.fileno() if kind == "in_process" else governor.fileno()
        assert {fd for events in poll.returned for fd, _ in events} == {expected}
        assert governor.drain() == ["truncate"]
    finally:
        # ZeroMQ sockets are not thread-safe: they close only once the putter has ended, and stay
        # open for the process's exit otherwise.
        if putter is not None:
            putter.join(15)
        if kind == "zeromq" and (putter is None or not putter.is_alive()):
            governor.close()
            sender.close()


def _clock_paced_executor(owner=None):
    """A single-rank executor's state that paces on progress, for its clock events
    (py_executor._wake_on_clock_due); ``owner`` is its token for its deadlines."""
    return SimpleNamespace(_paces_on_transfer_progress=True, _pacing_owner=owner)


@pytest.mark.parametrize("source", ["reorder", "resume"])
def test_a_clock_event_ends_the_single_rank_pace(doorbell, monkeypatch, source):
    """Timed generation admission and the wait cap reorder the waiting queue as time passes, and GEN
    slot preemption resumes a paused request when its pause runs out; nothing rings then. The pass
    takes the next such event as a deadline of the pace's wait, so a single rank parks until it,
    not for the wait's whole bound. Fail-before: these features kept the fixed sleep, and nothing
    ended a park at their events."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(coordinator_module, "TRANSFER_PROGRESS", doorbell)
    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    owner = object()
    executor = _clock_paced_executor(owner)
    c = _paced_single_rank(coordinator_module, doorbell, lambda: False, owner)
    start = time.monotonic()  # before the event's delay starts, so a slow test cannot shorten it
    if source == "reorder":
        queue = SimpleNamespace(seconds_until_reorder=lambda: 0.05)
        py_executor._wake_on_clock_due(executor, queue.seconds_until_reorder())
    else:
        preemption = SimpleNamespace(seconds_until_resume=lambda: 0.05)
        py_executor._wake_on_clock_due(executor, preemption.seconds_until_resume())
    c.pace_idle()
    elapsed = time.monotonic() - start
    assert 0.04 <= elapsed < 1.0, f"the pace ended after {elapsed:.3f} s, not at the clock event"


def test_another_executors_pace_leaves_a_due_clock_event(doorbell, monkeypatch):
    """Two single-rank executors pace in one process (in-process workers). The first registers a
    clock event that is already due: the second's pace runs to its own bound without taking it, and
    the first's next pace takes it and ends at once, its poll bounded at 0 ms. Fail-before: the
    second's wait took the first's deadline and ended at once, and the first's pace then parked to
    its bound past the event."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(coordinator_module, "TRANSFER_PROGRESS", doorbell)
    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    poll = doorbell._poller = _ArmedPoll(doorbell._poller)
    first, second = object(), object()
    paces = {
        owner: _paced_single_rank(coordinator_module, doorbell, lambda: False, owner)
        for owner in (first, second)
    }
    for c in paces.values():
        c._idle_wait_timeout = lambda: (False, 0.3)
    observed = time.monotonic()
    py_executor._wake_on_clock_due(_clock_paced_executor(first), 0.0, observed - 1.0)
    start = time.monotonic()
    paces[second].pace_idle()
    took = time.monotonic() - start
    assert took >= 0.25, (
        f"the second executor's pace ended after {took:.3f} s, on the first's event"
    )
    paces[first].pace_idle()
    assert poll.asked == [pytest.approx(300), 0], (
        f"the paces polled for {poll.asked} ms: the first's did not end at its due event"
    )
    assert doorbell.next_deadline(first) is None, "the first executor's pace left its due event"


@pytest.mark.parametrize(
    "paces, group, registered",
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["paces_alone", "paces_only_as_a_group", "keeps_the_sleep"],
)
def test_a_clock_event_is_a_deadline_wherever_the_pacing_may_wait(
    doorbell, monkeypatch, paces, group, registered
):
    """The fetch and the preemption step register their clock events behind
    ``_pacing_waits_on_clock``: for a rank that paces alone, for one that paces only as a group
    (its group pace waits on the same doorbell), and not for one that keeps the fixed sleep."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    owner = object()
    executor = SimpleNamespace(
        _paces_on_transfer_progress=paces, _pace_group_eligible=group, _pacing_owner=owner
    )
    assert py_executor._pacing_waits_on_clock(executor) is registered
    start = time.monotonic()
    if py_executor._pacing_waits_on_clock(executor):  # the call sites' statement
        py_executor._wake_on_clock_due(executor, 0.5)
    deadline = doorbell.next_deadline(owner)
    if registered:
        assert deadline is not None and start + 0.5 <= deadline <= time.monotonic() + 0.51
    else:
        assert deadline is None


def test_each_clock_event_is_registered_once_and_an_earlier_one_at_once(monkeypatch):
    """A deadline registered for an instant no later than the next event, and not yet passed,
    stands: an unchanged event registers nothing more each pass, an earlier one registers at once,
    and the pass that the standing deadline ends registers the next. One that passed only after
    the pass's clock observation stands too: the pass did not act on its event, so the next wait
    must still end at once. No event, no deadline. Each registration is the executor's clock slot.
    Fail-before: a deadline that passed after the observation was registered over. The
    executor's clock moves only where the test moves it, so a stalled test thread cannot let a
    standing deadline pass."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    registered, slots = [], set()

    def wake_by(deadline, *slot):
        registered.append(deadline)
        slots.add(slot)

    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", SimpleNamespace(wake_by=wake_by))
    clock = [100.0]
    monkeypatch.setattr(py_executor, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    executor = _clock_paced_executor(object())
    wake = py_executor._wake_on_clock_due
    margin = py_executor._CLOCK_WAKE_MARGIN_S
    wake(executor, None)
    assert registered == []
    wake(executor, 5.0)
    wake(executor, 5.0)
    wake(executor, 9.0)
    assert registered == [pytest.approx(105.0 + margin)]
    wake(executor, 2.0)  # earlier: at once
    assert registered[1:] == [pytest.approx(102.0 + margin)]
    clock[0] = 103.0  # it passed
    wake(executor, 9.0)
    assert registered[2:] == [pytest.approx(112.0 + margin)]
    # Passed after this pass's observation: its event came after the clock the pass acts on.
    clock[0] = 120.0
    executor._clock_wake = (executor._pacing_owner, 119.5)
    wake(executor, 9.0, 119.0)
    assert len(registered) == 3
    # Passed before the observation: the pass acted on its event, so the next one replaces it.
    wake(executor, 9.0, 119.75)
    assert registered[3:] == [pytest.approx(128.75 + margin)]
    assert slots == {(executor._pacing_owner, "clock")}


def test_clock_events_that_pass_without_a_wait_leave_one_deadline(doorbell, monkeypatch):
    """A busy worker registers its clock events on every pass and may not wait for a long time (a
    rank whose group pace stayed inactive never does). Each registration replaces the executor's
    previous one, so 1,000 events that pass with no wait leave one clock deadline, and an earlier
    event replaces the standing one rather than adding to it. Fail-before: each registration added
    an entry that only a wait drained, and 1,000 remained."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    clock = {"now": 100.0}
    monkeypatch.setattr(py_executor, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    owner = object()
    executor = _clock_paced_executor(owner)
    margin = py_executor._CLOCK_WAKE_MARGIN_S
    for _ in range(1000):
        py_executor._wake_on_clock_due(executor, 0.01)
        clock["now"] += 0.02  # past the standing deadline, with no wait
    assert len(doorbell._deadlines) == 1
    py_executor._wake_on_clock_due(executor, 5.0)
    py_executor._wake_on_clock_due(executor, 2.0)  # earlier: it replaces the standing one
    assert doorbell._deadlines == {owner: {"clock": pytest.approx(clock["now"] + 2.0 + margin)}}


def test_a_rebound_executors_new_token_registers_its_own_clock_deadline(doorbell, monkeypatch):
    """A rebind gives the executor a new pacing token after its loop's exit dropped the old token's
    deadlines. The clock deadline the old token registered does not stand for the new one: the
    next clock event registers under the new token, even one later than the old deadline.
    Fail-before: the old token's deadline stood, so the new token had no clock deadline, and an
    idle wait missed the event until a pass after the old deadline."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    first, second = object(), object()
    executor = _clock_paced_executor(first)
    py_executor._wake_on_clock_due(executor, 10.0)
    assert doorbell.next_deadline(first) is not None
    doorbell.drop_deadlines(math.inf, first)  # the loop's exit
    executor._pacing_owner = second  # the rebind's token
    start = time.monotonic()
    py_executor._wake_on_clock_due(executor, 20.0)
    deadline = doorbell.next_deadline(second)
    assert deadline is not None, "the new token has no clock deadline"
    assert start + 20.0 <= deadline <= time.monotonic() + 20.01


def test_a_clock_event_deadline_counts_from_its_observation(monkeypatch):
    """A clock event's delay counts from the clock observation it was measured at (``observed_at``,
    this rank's time of it), not from when the pass registers it, so the deadline does not move
    later by the pass's own time; an event already due registers a passed deadline, which ends the
    next wait at once; without an observation the delay counts from now. Fail-before: every
    deadline counted from the registration, 0.3 s late here."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    registered = []
    monkeypatch.setattr(
        py_executor,
        "TRANSFER_PROGRESS",
        SimpleNamespace(wake_by=lambda deadline, owner, slot: registered.append(deadline)),
    )
    monkeypatch.setattr(py_executor, "time", SimpleNamespace(monotonic=lambda: 100.3))
    margin = py_executor._CLOCK_WAKE_MARGIN_S
    py_executor._wake_on_clock_due(_clock_paced_executor(), 0.5, 100.0)
    py_executor._wake_on_clock_due(_clock_paced_executor(), 0.1, 100.0)  # already due
    py_executor._wake_on_clock_due(_clock_paced_executor(), 0.5)
    assert registered == [
        pytest.approx(100.0 + 0.5 + margin),
        pytest.approx(100.0 + 0.1 + margin),
        pytest.approx(100.3 + 0.5 + margin),
    ]


def test_the_fetch_and_the_preemption_step_register_their_clock_events():
    """Each pass's fetch registers the waiting queue's next reordering once the new requests are in,
    and the GEN preemption step its next forced resume, wherever the pacing may wait. Each
    registration is pinned to its method and to the exact branches it sits under: the fetch's at
    its method's top level, the preemption step's under its own ``if preemption is not None``, so
    a registration moved under a branch that never runs fails. Fail-before: any enclosing branch
    passed."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/pyexecutor/py_executor.py"
    tree = ast.parse(source.read_text())
    (cls,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PyExecutor"]
    wanted = {
        "_wake_on_clock_due(self, waiting_queue.seconds_until_reorder(), observed_at)": (
            "_fetch_and_enqueue_requests",
            (),
            "waiting_queue.add_requests(new_requests)",
        ),
        "_wake_on_clock_due(self, preemption.seconds_until_resume(), self.request_broadcaster.rank0_local)": (
            "_fetch_new_requests",
            ("if preemption is not None",),
            "scheduler.set_gen_paused_ids(preemption.paused_ids, preemption.resumed_ids)",
        ),
    }
    found = {}

    def visit(body, method, branches):
        for before, statement in zip(body, body[1:]):
            if (
                isinstance(statement, ast.If)
                and ast.unparse(statement.test) == "_pacing_waits_on_clock(self)"
                and len(statement.body) == 1
            ):
                found[ast.unparse(statement.body[0])] = (method, branches, ast.unparse(before))
        for statement in body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue  # a nested definition runs only when called
            if isinstance(statement, ast.If):
                label = f"if {ast.unparse(statement.test)}"
            elif isinstance(statement, ast.While):
                label = f"while {ast.unparse(statement.test)}"
            else:
                label = type(statement).__name__
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(statement, field, None)
                if isinstance(inner, list) and inner:
                    tag = label if field == "body" else f"{label} ({field})"
                    visit(inner, method, branches + (tag,))
            for handler in getattr(statement, "handlers", ()):
                visit(handler.body, method, branches + (f"{label} (except)",))

    for method in cls.body:
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit(method.body, method.name, ())
    assert found == wanted


def test_a_swapped_resource_governor_queue_takes_over_at_the_next_drain(doorbell, monkeypatch):
    """Rank 0 swaps to the multi-process governor queue after construction
    (set_resource_governor_queue). The next drain moves the wake: the old in-process queue's puts
    ring nothing any more, and the doorbell watches the new queue's socket instead: a request put
    once the wait has armed ends it, and is there when it ends. Fail-before: neither queue's
    requests ended a wait."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "TRANSFER_PROGRESS", doorbell)
    poll = _ArmedPoll(doorbell._poller)
    monkeypatch.setattr(doorbell, "_poller", poll)
    old, _ = _governor_queues("in_process")
    sender, new = _governor_queues("zeromq")
    putter = None
    try:
        executor = _governor_executor(old)
        executor._sync_and_process_resource_governor_queue()
        since = doorbell.rings()
        old.put("truncate")
        assert doorbell.rings() == since + 1
        assert old.drain() == ["truncate"]
        _primed(sender, new)
        executor.set_resource_governor_queue(new)
        executor._sync_and_process_resource_governor_queue()
        since = doorbell.rings()
        old.put("stale")
        assert doorbell.rings() == since
        poll.armed.clear()
        putter, outcome = _putter(sender, lambda: poll.armed.wait(5))
        start = time.monotonic()
        assert doorbell.wait(since, 5.0) is True
        assert new.poll(0), "the wait ended before the request was there"
        assert time.monotonic() - start < 1.0
        putter.join(10)
        assert not putter.is_alive() and outcome == [None], f"the put: {outcome}"
        assert new.drain() == ["truncate"]
    finally:
        # ZeroMQ sockets are not thread-safe: they close only once the putter has ended, and stay
        # open for the process's exit otherwise.
        if putter is not None:
            putter.join(10)
        if putter is None or not putter.is_alive():
            new.close()
            sender.close()


def test_a_queued_resource_governor_request_is_work_the_next_pass_takes():
    """A governor request that came before the pace's wait shows only in the queued-request check,
    which keeps a single rank from pacing. It counts even with a control request pending, since
    the loop head drains the governor's queue whatever the fetch takes, and only on rank 0, which
    drains it. Fail-before: the check read the request queue alone."""
    from tensorrt_llm._torch.pyexecutor.disagg_adapter import PyExecutorRequestRegistry

    governor, _ = _governor_queues("in_process")
    executor = _governor_executor(governor)
    executor.control_requests = [object()]
    executor.request_accumulated = []
    registry = PyExecutorRequestRegistry(executor)
    assert registry.has_queued_requests() is False
    governor.put("truncate")
    assert registry.has_queued_requests() is True
    executor.dist = SimpleNamespace(rank=1)
    assert registry.has_queued_requests() is False


class _ErrorWithoutRepr(OSError):
    def __repr__(self):
        raise RuntimeError("this error cannot be formatted")


@pytest.mark.parametrize("logged", [True, False], ids=["warning_logged", "warning_raises"])
@pytest.mark.parametrize(
    "error", [OSError, _ErrorWithoutRepr], ids=["error", "error_whose_repr_raises"]
)
def test_a_ring_that_fails_leaves_the_governor_put_done(monkeypatch, error, logged):
    """The in-process governor queue rings after its put: a ring that raises leaves the request
    queued, as the request queue's does. The warning, once, is a fixed text, so an error that
    cannot be formatted fails nothing, and a warning that raises fails nothing either.
    Fail-before: a warning that raised failed the put of an item already queued."""
    from tensorrt_llm.executor import utils as executor_utils
    from tensorrt_llm.executor.utils import IntraProcessQueue

    warnings = []

    def warning(message):
        warnings.append(message)
        if not logged:
            raise RuntimeError("the logger failed")

    monkeypatch.setattr(executor_utils, "logger", SimpleNamespace(warning=warning))

    def ring():
        raise error(errno.EBADF, "closed")

    governor = IntraProcessQueue()
    governor.set_ring(ring)
    governor.put("truncate")
    governor.put("again")
    assert governor.drain() == ["truncate", "again"]
    assert len(warnings) == 1 and "the item stays queued" in warnings[0]


@pytest.mark.parametrize(
    "attention_dp, item_id, held",
    [
        (False, 7, True),
        # A cancellation of a submit behind the control stays with that submit.
        (False, 8, False),
        # Another rank's request may be the one cancelled: only the drain fetch's allgather shows.
        (True, 8, True),
    ],
    ids=["cancels_retained", "cancels_a_later_submit", "attention_dp"],
)
def test_a_cancellation_held_behind_a_drain_is_work_only_polling_advances(
    attention_dp, item_id, held
):
    """Rank 0's cancellation fetched with or after a drain control waits behind it, and nothing
    rings for it: the drain's next fetch takes it if it cancels work already on this side of the
    control. The registry reports it, and the coordinator counts it as work that only polling
    advances, so a single rank's pace keeps the fixed sleep and a group's vote rules the park out.
    Fail-before: neither saw it, so a single rank parked until unrelated progress or a deadline."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor.disagg_adapter import PyExecutorRequestRegistry
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    retained = SimpleNamespace(
        py_request_id=7,
        is_child=False,
        py_client_id=70,
        py_kv_transfer_timed_out=False,
        py_kv_transfer_start_time=None,
    )
    transfers = SimpleNamespace(requests_in_transfer=lambda: {7: retained})
    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(rank=0, world_size=1)
    executor.enable_attention_dp = attention_dp
    executor.kv_connector_manager = None
    executor.kv_cache_transceiver = SimpleNamespace(supports_idle_request_cancellation=lambda: True)
    executor.async_transfer_manager = transfers
    executor.active_requests = []
    executor.waiting_queue = []
    executor.control_requests = [SimpleNamespace(control_requires_drain=True)]
    executor.request_accumulated = [
        SimpleNamespace(is_canceled_request=True, id=item_id, cancel_context_client_id=None)
    ]
    c = object.__new__(coordinator_module.DisaggTransferCoordinator)
    c._registry = PyExecutorRequestRegistry(executor)
    c._transfers = transfers
    c._transceiver = SimpleNamespace(
        kv_transfer_timeout_ms=None, next_progress_deadline=lambda: None
    )
    c._legacy_retire_retry = False
    c._deferred_gen_receives = c._pending_gen_cancellation_intents = {}
    c._unrung_gen_receives = set()
    c._peer_failed_gen_cancellations = {}
    assert c._idle_wait_timeout() == ((True, None) if held else (False, None))
    assert c._polled_only() is held


@pytest.mark.parametrize("pending", [True, False], ids=["step_pending", "none_pending"])
def test_a_pending_encoder_step_is_work_only_polling_advances(pending):
    """An encoder-decoder model's encoder step on one rank waits to be published until a later
    pass's poll finds its ready event complete, and nothing rings for that. The registry reports
    the pending step, and the coordinator counts it as work that only polling advances: a single
    rank's pace keeps the fixed sleep while a step is pending, and a group's vote rules the park
    out. Fail-before: neither saw the step, so a single rank parked until unrelated transfer
    progress or a deadline."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor.disagg_adapter import PyExecutorRequestRegistry
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    transfers = SimpleNamespace(requests_in_transfer=dict)
    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(rank=0, world_size=1)
    executor.active_requests = []
    executor.control_requests = []
    executor.pending_encoder_steps = [SimpleNamespace(requests=[])] if pending else []
    c = object.__new__(coordinator_module.DisaggTransferCoordinator)
    c._registry = PyExecutorRequestRegistry(executor)
    c._transfers = transfers
    c._transceiver = SimpleNamespace(
        kv_transfer_timeout_ms=None, next_progress_deadline=lambda: None
    )
    c._legacy_retire_retry = False
    c._deferred_gen_receives = c._pending_gen_cancellation_intents = {}
    c._unrung_gen_receives = set()
    c._peer_failed_gen_cancellations = {}
    assert c._idle_wait_timeout() == ((True, None) if pending else (False, None))
    assert c._polled_only() is pending


def test_the_paces_wait_counts_from_a_clock_read_after_its_deadline_scan(monkeypatch):
    """The pace turns its first transfer deadline into a wait from a clock read after the scan of
    the deadlines: time the scan took (here 0.1 s, as for a thread descheduled in it) is not waited
    again, and the wait ends just after the deadline. Fail-before: the wait counted from the read
    before the scan, so it ran past the deadline by the time the scan took."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module

    clock = {"now": 100.0}
    monkeypatch.setattr(coordinator_module, "time", SimpleNamespace(monotonic=lambda: clock["now"]))

    def next_progress_deadline():
        clock["now"] += 0.1  # the scan's thread is off the CPU here
        return 100.025

    c = object.__new__(coordinator_module.DisaggTransferCoordinator)
    c._registry = SimpleNamespace(active_requests=list)
    c._transfers = SimpleNamespace(requests_in_transfer=dict)
    c._transceiver = SimpleNamespace(
        kv_transfer_timeout_ms=None, next_progress_deadline=next_progress_deadline
    )
    c._legacy_retire_retry = False
    c._deferred_gen_receives = c._pending_gen_cancellation_intents = {}
    c._unrung_gen_receives = set()
    c._peer_failed_gen_cancellations = set()
    assert c._idle_wait_timeout() == (False, pytest.approx(coordinator_module._DEADLINE_SLACK_S))
