# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of the doorbell the executor's idle pacing waits on, and of two of its ring sites."""

import contextlib
import errno
import os
import select
import threading
import time
from types import SimpleNamespace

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
    progress.ring()
    progress.wake_by(time.monotonic())
    assert not progress.started and progress.rings() == 0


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
    since = doorbell.rings()
    ringer = threading.Timer(0.05, doorbell.ring)
    ringer.start()
    assert doorbell.wait(since, None) is True
    ringer.join()
    assert writes == [1]


def test_rings_while_parked_end_one_wait(doorbell):
    since = doorbell.rings()
    ringer = threading.Timer(0.05, lambda: (doorbell.ring(), doorbell.ring()))
    ringer.start()
    assert doorbell.wait(since, 5.0) is True
    ringer.join()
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
    source ends the wait without a ring (False); a write to the eventfd, as a follower on the
    leader's node relays, ends it as a ring does (True)."""
    read_end, write_end = os.pipe()
    relay = os.dup(doorbell.fileno())
    try:
        poller = select.poll()
        poller.register(doorbell.fileno(), select.POLLIN)
        poller.register(read_end, select.POLLIN)
        writer = threading.Timer(0.05, os.write, (write_end, b"x"))
        writer.start()
        start = time.monotonic()
        assert doorbell.wait(doorbell.rings(), 5.0, poller=poller) is False
        assert time.monotonic() - start < 1.0
        writer.join()
        os.read(read_end, 1)
        writer = threading.Timer(0.05, os.eventfd_write, (relay, 1))
        writer.start()
        start = time.monotonic()
        assert doorbell.wait(doorbell.rings(), 5.0, poller=poller) is True
        assert time.monotonic() - start < 1.0
        writer.join()
    finally:
        os.close(relay)
        os.close(read_end)
        os.close(write_end)


def test_a_doorbell_has_no_fileno_before_start():
    with pytest.raises(ValueError):
        TransferProgress().fileno()


def test_a_registered_deadline_bounds_the_wait(doorbell):
    doorbell.wake_by(time.monotonic() + 0.05)
    start = time.monotonic()
    assert doorbell.wait(doorbell.rings(), None) is False
    assert 0.04 <= time.monotonic() - start < 5.0


def test_a_passed_deadline_ends_the_wait_at_once_and_is_dropped(doorbell):
    doorbell.wake_by(time.monotonic() - 1.0)
    start = time.monotonic()
    assert doorbell.wait(doorbell.rings(), 5.0) is False
    assert time.monotonic() - start < 1.0
    assert doorbell.wait(doorbell.rings(), 0.01) is False


def _stop(progress):
    """End the helper thread before the test returns: the per-test thread-leak check runs then,
    before any teardown."""
    thread = progress._fence_thread
    progress.stop(5)
    assert thread is None or not thread.is_alive()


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
    doorbell._ring_when_done(_Fence())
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
    doorbell._ring_when_done(_FailingFence())
    try:
        assert doorbell.wait(since, 5.0) is True
        since = doorbell.rings()
        doorbell._ring_when_done(_Fence())
        released.set()
        assert doorbell.wait(since, 5.0) is True
        assert doorbell._fence_thread.is_alive() and uncaught == []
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
    doorbell._ring_when_done(_FailingFence())
    thread = doorbell._fence_thread
    try:
        assert doorbell.wait(since, 5.0) is True
        assert len(at_exit) == 1
        function, *args = at_exit[0]
        function(*args)  # as the interpreter does at exit: stop() without waiting
        thread.join(5)
        assert not thread.is_alive() and uncaught == []
        assert doorbell._fence_thread is None
    finally:
        _stop(doorbell)


class _DoneFence:
    def synchronize(self):
        pass


def test_stop_ends_the_thread_after_the_fences_queued_before_and_a_later_fence_starts_another(
    doorbell,
):
    since = doorbell.rings()
    doorbell._ring_when_done(_DoneFence())
    first = doorbell._fence_thread
    doorbell.stop(5)
    assert not first.is_alive() and doorbell.rings() == since + 1
    since = doorbell.rings()
    doorbell._ring_when_done(_DoneFence())
    try:
        assert doorbell.wait(since, 5.0) is True
        assert doorbell._fence_thread is not first
    finally:
        _stop(doorbell)


def test_a_forked_child_starts_without_the_doorbell(doorbell):
    doorbell.ring()
    doorbell._forget()
    assert not doorbell.started and doorbell.rings() == 0 and doorbell._fence_thread is None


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


def test_a_put_that_races_the_queue_check_ends_the_pace(doorbell, monkeypatch):
    """pace_idle's queued-request check reads the request queue without its
    lock, so a put can land just after the check read it empty. The put rings
    once its item is queued, so the pace that follows does not wait through it.
    """
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import _RingingQueue

    monkeypatch.setattr(coordinator_module, "TRANSFER_PROGRESS", doorbell)
    requests = _RingingQueue(doorbell.ring)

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
    c._pause_hang_detector = contextlib.nullcontext
    c._idle_wait_timeout = lambda: (False, 5.0)
    c._progress_seen = c._progress_counted = doorbell.rings()
    c._progress_quiet_paces = (
        coordinator_module._QUIET_PARK_PACES
    )  # the gate is open: it would park
    c._progress_gap = 0.0
    c._progress_decays = 0

    start = time.monotonic()
    c.pace_idle()
    assert time.monotonic() - start < 1.0, "the put's ring did not end the pace"
    assert requests.qsize() == 1
