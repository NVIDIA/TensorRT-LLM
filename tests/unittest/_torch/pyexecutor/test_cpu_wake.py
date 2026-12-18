# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the same-node wake group, on real futexes and shared memory.

Each node-group test that depends on the implementation runs for both: ``python``
and ``native``. The native cases need the helper library
(``TLLM_NODE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``) and are skipped
without it.
"""

import _ctypes
import ctypes
import ctypes.util
import errno
import multiprocessing
import os
import platform
import random
import threading
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import cpu_wake
from tensorrt_llm._torch.pyexecutor.cpu_wake import MAX_WAKE_VALUE, NodeWakeGroup

pytestmark = pytest.mark.cpu_only
needs_node_wake = pytest.mark.skipif(
    not cpu_wake.node_wake_supported("python"), reason="needs Linux futexes and /dev/shm"
)


IMPLS = ["python", "native"]


def _require(impl: str) -> None:
    """Skip where this host cannot run ``impl``; a native helper that is there but broken fails.

    Both need Linux futexes and ``/dev/shm``. ``native`` also needs its helper
    (``TLLM_NODE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``), and is skipped
    only where neither is there: a helper that cannot be loaded or lacks an export
    fails the test, since a skip would hide the broken helper these tests check.
    """
    if not cpu_wake.node_wake_supported("python"):
        pytest.skip("needs Linux futexes and /dev/shm")
    if impl != "native":
        return
    if not os.environ.get(cpu_wake._LIBRARY_ENV) and not os.path.exists(cpu_wake._DEFAULT_LIBRARY):
        pytest.skip("needs the node wake helper (libth_common.so or TLLM_NODE_WAKE_LIBRARY)")
    cpu_wake._native_library()


@pytest.fixture
def make_group():
    """Create groups with a given implementation; close them after the test."""
    created = []

    def make(impl: str) -> NodeWakeGroup:
        _require(impl)
        group = NodeWakeGroup.create(impl=impl)
        created.append(group)
        return group

    yield make
    for group in created:
        group.close()


@pytest.fixture
def futex_calls(monkeypatch: pytest.MonkeyPatch):
    """Return a function that counts this process's futex wait and wake system calls so far."""
    ops: list[int] = []
    futex = cpu_wake._futex

    def counted(address, op, value, timeout):
        ops.append(op)
        return futex(address, op, value, timeout)

    monkeypatch.setattr(cpu_wake, "_futex", counted)

    def calls() -> dict[str, int]:
        waits, wakes = ops.count(cpu_wake._FUTEX_WAIT), ops.count(cpu_wake._FUTEX_WAKE)
        if cpu_wake.node_wake_supported("native"):
            counters = cpu_wake._native_counters()
            waits += counters["parks"]
            wakes += counters["wake_calls"]
        return {"wait": waits, "wake": wakes}

    return calls


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: after[key] - before[key] for key in before}


# A waiter thread's own bound: longer than all of the parent's waits after the thread starts
# waiting (its park check, then its join), so a result that the parent sees comes from a wake,
# not from this bound.
_WAIT_S = 30
# A child process's own bound: longer than all of the parent's waits after the child starts
# waiting, so a result that the parent receives comes from a wake, not from this bound.
_CHILD_WAIT_S = 30


def _close_after(waiter: threading.Thread, follower: NodeWakeGroup) -> None:
    """Close ``follower`` once ``waiter``, whose wait is bounded, has left it.

    A native park touches the word and the waiter count when it returns, so the
    mapping must outlive the wait; a waiter still alive keeps it mapped.
    """
    if waiter.ident is not None:
        waiter.join(_WAIT_S + 5)
    if not waiter.is_alive():
        follower.close()


def _parked_on(pid: int, tid: int, address: int) -> bool | None:
    """Whether task ``tid`` of ``pid`` sleeps in a futex call on ``address``.

    None where its system call cannot be read: the read is refused (EACCES, EPERM), or the task
    is gone (ENOENT, ESRCH), which the callers tell apart by whether it still runs. Any other
    error, such as EMFILE, is the observer's own failure and is raised.
    """
    try:
        with open(f"/proc/{pid}/task/{tid}/syscall") as syscall_file:
            fields = syscall_file.read().split()
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EPERM, errno.ENOENT, errno.ESRCH):
            return None
        raise
    return fields[:2] == [str(cpu_wake._SYS_FUTEX[platform.machine()]), hex(address)]


def _wait_until_parked(thread: threading.Thread, group: NodeWakeGroup) -> None:
    """Return once ``thread`` sleeps in its futex wait on ``group``'s word.

    A sleeping state alone does not tell: a thread that waits for the GIL before
    its wait reaches the futex sleeps too, and a publish then finds no waiter.
    Nor does a native group's waiter count: the waiter counts itself before it
    rechecks the word and parks, so a publish in between finds no one parked.
    Where a live thread's system call cannot be read, the test is skipped, and
    the waiter ends at its own bound. A thread that has exited never parked:
    that fails the test.
    """
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        parked = _parked_on(os.getpid(), thread.native_id, group._address)
        if parked is None:
            if not thread.is_alive():
                pytest.fail("The waiter exited before it parked")
            pytest.skip("cannot see the waiter park: its system call is unreadable")
        if parked:
            return
        time.sleep(0.001)
    pytest.fail("The waiter did not park on its word")


def _wait_for_child_park(where: tuple[int, int, int], child: multiprocessing.Process) -> None:
    """Return once the child's thread ``where`` (pid, tid, word address) sleeps in its futex wait.

    Where this process may not read a live child's system call, the child is
    stopped and the test is skipped: a native group's waiter count is no proof
    of a park (see :func:`_wait_until_parked`). A child that has exited never
    parked: that fails the test.
    """
    pid, tid, address = where
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        parked = _parked_on(pid, tid, address)
        if parked is None:
            if not child.is_alive():
                pytest.fail("The child exited before it parked")
            child.terminate()
            pytest.skip("cannot see the child park: its system call is unreadable")
        if parked:
            return
        time.sleep(0.001)
    pytest.fail("The child did not park on its word")


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_an_unreadable_park_skips_rather_than_trusting_the_waiter_count(
    make_group, monkeypatch, impl
) -> None:
    # Where a waiter's system call cannot be read, nothing shows that it parked: a native
    # group's waiter count is raised before the waiter rechecks the word and parks. So the
    # helper skips, for either implementation. Fail-before: a native waiter's count passed as
    # its park.
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    waiter = threading.Thread(target=follower.wait, args=(0,), kwargs={"timeout": _WAIT_S})
    monkeypatch.setitem(globals(), "_parked_on", lambda pid, tid, address: None)
    try:
        waiter.start()
        with pytest.raises(pytest.skip.Exception):
            _wait_until_parked(waiter, follower)
    finally:
        group.publish(1)
        _close_after(waiter, follower)


@needs_node_wake
def test_an_observer_out_of_file_descriptors_fails_rather_than_skips(
    make_group, monkeypatch
) -> None:
    # Only a refused read skips: an observer that cannot open the waiter's system call file for
    # another reason, such as EMFILE, fails, so a run cannot lose the parked-waiter check without
    # reporting it. Fail-before: _parked_on() read every OSError as unreadable, and the test skipped.
    group = make_group("python")
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl="python")
    waiter = threading.Thread(target=follower.wait, args=(0,), kwargs={"timeout": _WAIT_S})

    def no_descriptor(path, *args, **kwargs):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)

    monkeypatch.setitem(globals(), "open", no_descriptor)
    try:
        waiter.start()
        try:
            _wait_until_parked(waiter, follower)
        except pytest.skip.Exception as skipped:
            pytest.fail(f"skipped, not failed: {skipped}")
        except OSError as error:
            assert error.errno == errno.EMFILE
        else:
            pytest.fail("the observer saw a park it could not read")
    finally:
        group.publish(1)
        _close_after(waiter, follower)


def _observed(observe) -> str:
    """What ``observe()`` ended in: its failure's text; a skip or a return fails this test."""
    try:
        observe()
    except pytest.skip.Exception as skipped:
        pytest.fail(f"skipped, not failed: {skipped}")
    except pytest.fail.Exception as failed:
        return str(failed)
    pytest.fail("the observer saw a park that never happened")


@needs_node_wake
def test_a_waiter_that_exits_before_it_parks_fails_rather_than_skips() -> None:
    # A wait that returns at once (a regression) leaves no system call to read: that is a
    # failure, not an unreadable park. Fail-before: both observers skipped.
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    word = SimpleNamespace(_address=0)
    assert _observed(lambda: _wait_until_parked(thread, word)) == (
        "The waiter exited before it parked"
    )
    child = multiprocessing.get_context("fork").Process(target=lambda: None)
    child.start()
    try:
        child.join(_WAIT_S)
        assert not child.is_alive()
        where = (child.pid, child.pid, 0)
        assert _observed(lambda: _wait_for_child_park(where, child)) == (
            "The child exited before it parked"
        )
    finally:
        # A child that outlives its bound fails the test and is stopped here, so it cannot hold
        # up the test process's exit.
        if child.is_alive():
            child.terminate()
            child.join(10)


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_new_value_returns_without_a_system_call(make_group, futex_calls, impl) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        group.publish(5)
        before = futex_calls()
        assert follower.wait(0, timeout=_WAIT_S) == 5
        assert follower.wait(4, timeout=_WAIT_S) == 5
        assert _delta(before, futex_calls()) == {"wait": 0, "wake": 0}
    finally:
        follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_publish_with_nobody_parked(make_group, futex_calls, impl) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        before = futex_calls()
        group.publish(7)
        # The Python implementation always makes the wake call; the native one
        # makes none while no waiter is counted.
        expected = 1 if impl == "python" else 0
        assert _delta(before, futex_calls()) == {"wait": 0, "wake": expected}
        assert follower.wait(0, timeout=_WAIT_S) == 7
    finally:
        follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_publish_wakes_a_parked_waiter_once(make_group, futex_calls, impl) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    result = []
    # A missed wake leaves the waiter parked past the join below, which the check then fails.
    waiter = threading.Thread(target=lambda: result.append(follower.wait(0, timeout=_WAIT_S)))
    try:
        before = futex_calls()
        waiter.start()
        _wait_until_parked(waiter, follower)
        group.publish(9)
        waiter.join(5)
        assert not waiter.is_alive() and result == [9]
        calls = _delta(before, futex_calls())
        assert calls["wake"] == 1 and calls["wait"] >= 1
        assert group._waiters.value == 0
    finally:
        _close_after(waiter, follower)


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_publish_wakes_every_parked_waiter_with_one_call(make_group, futex_calls, impl) -> None:
    # Two followers, each parked on its own mapping of the word: one publication must wake both. A
    # publication that woke one waiter leaves the other parked past its join below.
    group = make_group(impl)
    followers = [NodeWakeGroup.attach(group.name, group.nonce, impl=impl) for _ in range(2)]
    results = [[], []]
    waiters = [
        threading.Thread(
            target=lambda i=i: results[i].append(followers[i].wait(0, timeout=_WAIT_S))
        )
        for i in range(2)
    ]
    try:
        before = futex_calls()
        for waiter, follower in zip(waiters, followers):
            waiter.start()
            _wait_until_parked(waiter, follower)
        group.publish(9)
        for waiter in waiters:
            waiter.join(5)
        assert not any(waiter.is_alive() for waiter in waiters) and results == [[9], [9]]
        calls = _delta(before, futex_calls())
        assert calls["wake"] == 1 and calls["wait"] >= 2
        assert group._waiters.value == 0
    finally:
        for waiter, follower in zip(waiters, followers):
            _close_after(waiter, follower)


def _holds_the_gil(function) -> bool:
    """Whether ctypes calls ``function`` with the GIL held, as it does a ``ctypes.PyDLL`` function."""
    return bool(function._flags_ & _ctypes.FUNCFLAG_PYTHONAPI)


@needs_node_wake
def test_futex_wake_holds_the_gil_and_futex_wait_releases_it(monkeypatch) -> None:
    held = {}
    syscall = cpu_wake._syscall

    def recording(hold_gil=False):
        function = syscall(hold_gil)

        def call(number, address, op, *args):
            held[op.value] = _holds_the_gil(function)
            return function(number, address, op, *args)

        return call

    monkeypatch.setattr(cpu_wake, "_syscall", recording)
    # The wait's own clock: its deadline from 0.0, 10 ms left when it parks, then 1 s on. So it
    # makes one real FUTEX_WAIT, which times out, and then raises, however long this thread
    # stalls between its reads. Only this module's reference is replaced.
    readings = [0.0, 0.0]
    clock = SimpleNamespace(monotonic=lambda: readings.pop(0) if readings else 1.0)
    monkeypatch.setattr(cpu_wake, "time", clock)
    group = NodeWakeGroup.create(impl="python")
    follower = None
    try:
        follower = NodeWakeGroup.attach(group.name, group.nonce, impl="python")
        group.publish(5)
        with pytest.raises(TimeoutError):
            follower.wait(5, timeout=0.01)
    finally:
        if follower is not None:
            follower.close()
        group.close()
    assert held == {cpu_wake._FUTEX_WAKE: True, cpu_wake._FUTEX_WAIT: False}


def test_native_publish_holds_the_gil_and_park_releases_it() -> None:
    _require("native")
    library = cpu_wake._native_library()
    assert _holds_the_gil(library.publish)
    assert _holds_the_gil(library.counters)
    assert not _holds_the_gil(library.park)


def test_wake_word_gives_the_creators_words_and_check_value_checks_a_publish(
    monkeypatch,
) -> None:
    import mmap

    monkeypatch.setattr(cpu_wake, "_native_library", lambda: SimpleNamespace())
    native = NodeWakeGroup("test", 1, mmap.mmap(-1, cpu_wake._SIZE), creator=True, native=True)
    assert native.wake_word() == (native._address, native._waiters_address)
    # A Python group publishes with a wake call every time: no waiter count.
    python = NodeWakeGroup("test", 1, mmap.mmap(-1, cpu_wake._SIZE), creator=True, native=False)
    assert python.wake_word() == (python._address, None)
    follower = NodeWakeGroup("test", 1, mmap.mmap(-1, cpu_wake._SIZE), creator=False, native=True)
    with pytest.raises(RuntimeError, match="creating process"):
        follower.wake_word()
    assert NodeWakeGroup.check_value(5) == 5
    for value in (0, cpu_wake.MAX_WAKE_VALUE + 1):
        with pytest.raises(ValueError, match="Node wake value"):
            NodeWakeGroup.check_value(value)


def _wait_in_child(name: str, nonce: int, impl: str, ready, results) -> None:
    follower = NodeWakeGroup.attach(name, nonce, impl=impl)
    # Where the parent can watch this thread's wait: its process, thread and word.
    ready.put((os.getpid(), threading.get_native_id(), follower._address))
    results.put(follower.wait(0, timeout=_CHILD_WAIT_S))
    follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_publish_wakes_a_waiter_in_another_process(make_group, impl) -> None:
    group = make_group(impl)
    context = multiprocessing.get_context("fork")
    ready, results = context.Queue(), context.Queue()
    child = context.Process(
        target=_wait_in_child, args=(group.name, group.nonce, impl, ready, results)
    )
    child.start()
    try:
        where = ready.get(timeout=10)
        group.unlink()
        # The child is in its futex wait, not about to read: the publish must wake it.
        _wait_for_child_park(where, child)
        group.publish(MAX_WAKE_VALUE)
        assert results.get(timeout=10) == MAX_WAKE_VALUE
    finally:
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(10)
    assert child.exitcode == 0


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_timeout_with_nothing_published(make_group, impl) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            follower.wait(0, timeout=0.05)
        assert time.monotonic() - start >= 0.05
        assert group._waiters.value == 0
    finally:
        follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_a_stale_value_does_not_satisfy_the_next_wait(make_group, impl) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        group.publish(1)
        seen = follower.wait(0, timeout=_WAIT_S)
        with pytest.raises(TimeoutError):
            follower.wait(seen, timeout=0.02)
        group.publish(2)
        assert follower.wait(seen, timeout=_WAIT_S) == 2
    finally:
        follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("first", ["unlink", "close"])
def test_a_name_already_removed_still_unlinks_and_closes(make_group, impl, first) -> None:
    # Something else removed the name (a /dev/shm cleanup) before the creator's unlink, or
    # before its close, which unlinks too: neither raises, and the close still publishes the
    # closed bit to an attached follower.
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        os.unlink(os.path.join(cpu_wake._SHM_DIR, group.name))
        if first == "unlink":
            group.unlink()
        group.close()
        with pytest.raises(ConnectionAbortedError):
            follower.wait(0, timeout=5)
    finally:
        follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_close_wakes_and_releases_even_when_the_name_cannot_be_removed(
    make_group, monkeypatch, impl
) -> None:
    # Removing the name fails, and not because it is gone: the close still wakes the parked
    # follower and releases the mapping, then raises the error, and a later unlink retries.
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    path = os.path.join(cpu_wake._SHM_DIR, group.name)
    errors = []

    def wait() -> None:
        try:
            follower.wait(0, timeout=_WAIT_S)
        except ConnectionAbortedError as error:
            errors.append(error)

    def refuse(name: str) -> None:
        raise PermissionError(f"cannot remove {name}")

    waiter = threading.Thread(target=wait)
    try:
        waiter.start()
        _wait_until_parked(waiter, follower)
        with monkeypatch.context() as patched:
            patched.setattr(os, "unlink", refuse)
            with pytest.raises(PermissionError):
                group.close()
        waiter.join(5)
        assert not waiter.is_alive() and len(errors) == 1
        assert group._memory.closed and os.path.exists(path)
        group.unlink()
        assert not os.path.exists(path)
    finally:
        _close_after(waiter, follower)
        group.unlink()


@needs_node_wake
@pytest.mark.parametrize("unlink_fails", [False, True], ids=["wake", "unlink-and-wake"])
def test_close_releases_the_mapping_when_the_closing_wake_fails(
    make_group, monkeypatch, unlink_fails
) -> None:
    # The closing FUTEX_WAKE fails after the closed bit is stored. close() still releases the
    # mapping and raises: the wake's error, or the removal's when that failed too, with the
    # failed wake noted on it. The word keeps the closed bit, so an attached follower's next wait
    # ends at once. A second close() is harmless. Fail-before: the failed wake raised before the
    # mapping was released, and replaced the removal's error.
    group = make_group("python")
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl="python")
    futex = cpu_wake._futex

    def failing_wake(address, op, value, timeout):
        if op == cpu_wake._FUTEX_WAKE:
            return -errno.EIO
        return futex(address, op, value, timeout)

    def refuse(name: str) -> None:
        raise PermissionError(f"cannot remove {name}")

    try:
        with monkeypatch.context() as patched:
            patched.setattr(cpu_wake, "_futex", failing_wake)
            if unlink_fails:
                patched.setattr(os, "unlink", refuse)
            with pytest.raises(OSError) as raised:
                group.close()
        if unlink_fails:
            assert isinstance(raised.value, PermissionError)
            assert any("closing wake also failed" in note for note in raised.value.__notes__)
        else:
            assert raised.value.errno == errno.EIO
        assert group._memory.closed
        # A same-node follower relies on the closed bit: with nothing new published, its wait
        # raises rather than parks until its bound.
        with pytest.raises(ConnectionAbortedError):
            follower.wait(0, timeout=1)
        group.close()
    finally:
        follower.close()
        group.unlink()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("published", [None, 4])
def test_close_wakes_a_parked_waiter_and_later_waits(make_group, impl, published) -> None:
    # The waiter has read everything published, nothing or 4, when the group closes.
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    last = 0
    if published is not None:
        group.publish(published)
        last = follower.wait(0, timeout=_WAIT_S)
    errors = []

    def wait() -> None:
        try:
            # Bounded: a close that does not wake it fails the errors check below.
            follower.wait(last, timeout=_WAIT_S)
        except ConnectionAbortedError as error:
            errors.append(error)

    waiter = threading.Thread(target=wait)
    try:
        waiter.start()
        _wait_until_parked(waiter, follower)
        group.close()
        waiter.join(5)
        assert not waiter.is_alive() and len(errors) == 1
        with pytest.raises(ConnectionAbortedError):
            follower.wait(last, timeout=_WAIT_S)
        group.close()
    finally:
        _close_after(waiter, follower)


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_close_keeps_the_last_value_for_a_waiter_that_has_not_read_it(
    make_group, futex_calls, impl
) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        group.publish(3)
        assert follower.wait(0, timeout=_WAIT_S) == 3
        group.publish(MAX_WAKE_VALUE)
        group.close()
        before = futex_calls()
        # The value published before the close comes first, then the close;
        # a waiter whose last value is older still gets the value.
        assert follower.wait(3, timeout=_WAIT_S) == MAX_WAKE_VALUE
        with pytest.raises(ConnectionAbortedError):
            follower.wait(MAX_WAKE_VALUE, timeout=_WAIT_S)
        assert follower.wait(0, timeout=_WAIT_S) == MAX_WAKE_VALUE
        # A closed group never parks a waiter.
        assert _delta(before, futex_calls())["wait"] == 0
    finally:
        follower.close()


def _read_after_close_in_child(name: str, nonce: int, impl: str, ready, closed, results) -> None:
    follower = NodeWakeGroup.attach(name, nonce, impl=impl)
    ready.put((os.getpid(), threading.get_native_id(), follower._address))
    if closed is not None and not closed.wait(10):
        results.put("the creator did not close")
        return
    outcome = [follower.wait(0, timeout=_CHILD_WAIT_S)]
    try:
        follower.wait(outcome[0], timeout=10)
    except ConnectionAbortedError:
        outcome.append("closed")
    results.put(outcome)
    follower.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("reader", ["late", "parked"])
def test_a_value_published_just_before_close_reaches_another_process(
    make_group, impl, reader
) -> None:
    # The creator publishes, then closes at once. The other process reads only
    # after the close ("late"), or is parked when the value lands ("parked").
    group = make_group(impl)
    context = multiprocessing.get_context("fork")
    ready, closed, results = context.Queue(), context.Event(), context.Queue()
    child = context.Process(
        target=_read_after_close_in_child,
        args=(group.name, group.nonce, impl, ready, closed if reader == "late" else None, results),
    )
    child.start()
    try:
        where = ready.get(timeout=10)
        group.unlink()
        if reader == "parked":
            _wait_for_child_park(where, child)
        group.publish(7)
        group.close()
        closed.set()
        assert results.get(timeout=10) == [7, "closed"]
    finally:
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(10)
    assert child.exitcode == 0


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_attach_checks_name_nonce_owner_mode_and_size(make_group, impl) -> None:
    group = make_group(impl)
    path = os.path.join(cpu_wake._SHM_DIR, group.name)
    with pytest.raises(ValueError, match="name"):
        NodeWakeGroup.attach("trtllm-wake-../../etc", group.nonce, impl=impl)
    with pytest.raises(ValueError, match="nonce"):
        NodeWakeGroup.attach(group.name, group.nonce ^ 1, impl=impl)
    os.chmod(path, 0o640)
    with pytest.raises(PermissionError):
        NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    os.chmod(path, 0o600)
    os.truncate(path, 2 * os.path.getsize(path))
    with pytest.raises(PermissionError):
        NodeWakeGroup.attach(group.name, group.nonce, impl=impl)


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_attach_refuses_a_segment_of_another_owner(make_group, monkeypatch, impl) -> None:
    # Only the owner differs: the name, nonce, mode, size and mapping are the group's own.
    group = make_group(impl)
    fstat = os.fstat

    def foreign(fd):
        fields = list(fstat(fd)[:10])
        fields[4] += 1  # st_uid
        return os.stat_result(fields)

    with monkeypatch.context() as patched:
        patched.setattr(cpu_wake.os, "fstat", foreign)
        with pytest.raises(PermissionError, match="owner or mode"):
            NodeWakeGroup.attach(group.name, group.nonce, impl=impl)


@needs_node_wake
@pytest.mark.parametrize("creator,follower", [("python", "native"), ("native", "python")])
def test_attach_rejects_another_implementation(make_group, creator, follower) -> None:
    # A Python waiter does not count itself, so a native publisher would not wake it.
    _require("native")
    group = make_group(creator)
    with pytest.raises(ValueError, match="implementation"):
        NodeWakeGroup.attach(group.name, group.nonce, impl=follower)
    attached = NodeWakeGroup.attach(group.name, group.nonce, impl=creator)
    assert attached.impl == group.impl == creator
    attached.close()


@needs_node_wake
def test_the_native_helper_is_used_when_it_loads(monkeypatch) -> None:
    _require("native")
    cpu_wake.node_wake_impl.cache_clear()
    try:
        # The release dropped TLLM_NODE_WAKE_IMPL: it is not read.
        monkeypatch.setenv("TLLM_NODE_WAKE_IMPL", "python")
        assert cpu_wake.node_wake_impl() == "native"
        group = NodeWakeGroup.create()
        try:
            assert group.impl == "native"
        finally:
            group.close()
    finally:
        monkeypatch.undo()
        cpu_wake.node_wake_impl.cache_clear()


def test_python_is_used_without_the_helper(monkeypatch) -> None:
    cpu_wake.node_wake_impl.cache_clear()
    try:
        monkeypatch.setenv("TLLM_NODE_WAKE_LIBRARY", "/nonexistent/libnode_wake.so")
        assert cpu_wake.node_wake_impl() == "python"
    finally:
        monkeypatch.undo()
        cpu_wake.node_wake_impl.cache_clear()


@needs_node_wake
def test_a_missing_native_helper_skips_and_a_broken_one_fails(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(cpu_wake._LIBRARY_ENV, raising=False)
    monkeypatch.setattr(cpu_wake, "_DEFAULT_LIBRARY", str(tmp_path / "libth_common.so"))
    with pytest.raises(pytest.skip.Exception):
        _require("native")
    _require("python")
    # A helper that loads but lacks the helper's exports (the C library here) fails.
    monkeypatch.setenv(cpu_wake._LIBRARY_ENV, ctypes.util.find_library("c") or "libc.so.6")
    with pytest.raises(OSError, match="does not export trtllm_node_wake_"):
        _require("native")
    # So does a helper that the setting names and that is not there.
    monkeypatch.setenv(cpu_wake._LIBRARY_ENV, str(tmp_path / "missing.so"))
    with pytest.raises(OSError):
        _require("native")


@needs_node_wake
def test_an_unknown_or_unloadable_implementation_leaves_the_node_tier_unsupported(
    monkeypatch,
) -> None:
    assert not cpu_wake.node_wake_supported("fast")
    with pytest.raises(ValueError):
        NodeWakeGroup.create(impl="fast")
    monkeypatch.setenv("TLLM_NODE_WAKE_LIBRARY", "/nonexistent/libnode_wake.so")
    assert not cpu_wake.node_wake_supported("native")
    with pytest.raises(OSError):
        NodeWakeGroup.create(impl="native")


@needs_node_wake
def test_segment_is_private_and_unlink_removes_its_name(make_group) -> None:
    group = make_group("python")
    path = os.path.join(cpu_wake._SHM_DIR, group.name)
    assert os.stat(path).st_mode & 0o777 == 0o600
    group.unlink()
    group.unlink()
    assert not os.path.exists(path)
    with pytest.raises(FileNotFoundError):
        NodeWakeGroup.attach(group.name, group.nonce, impl="python")


def _record_backing(monkeypatch, fallocate_error=None, pwrites=None):
    """Record the segment's page allocation and its mapping, in order.

    ``pwrites`` scripts the zero writes in turn: how many bytes each writes of what it is given,
    or the ``OSError`` it raises. A write past the script raises ``EIO``, so a loop that would
    not end fails its test instead of hanging it.
    """
    calls = []
    real_fallocate, real_pwrite, real_mmap = os.posix_fallocate, os.pwrite, cpu_wake.mmap.mmap
    script = None if pwrites is None else iter(pwrites)

    def fallocate(fd, offset, size):
        calls.append(("fallocate", offset, size))
        if fallocate_error is not None:
            raise fallocate_error
        return real_fallocate(fd, offset, size)

    def pwrite(fd, data, offset):
        calls.append(("pwrite", offset, len(data)))
        if script is None:
            return real_pwrite(fd, data, offset)
        written = next(script, None)
        if written is None:
            raise OSError(errno.EIO, "a zero write past the test's script")
        if isinstance(written, OSError):
            raise written
        return real_pwrite(fd, data[:written], offset)

    def mapped(*args, **kwargs):
        calls.append(("mmap",))
        return real_mmap(*args, **kwargs)

    monkeypatch.setattr(os, "posix_fallocate", fallocate)
    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(cpu_wake.mmap, "mmap", mapped)
    return calls


@needs_node_wake
@pytest.mark.parametrize("full_at", ["fallocate", "zero_write_takes_nothing", "zero_write_fails"])
def test_a_full_dev_shm_fails_create_and_leaves_no_name(monkeypatch, full_at) -> None:
    """tmpfs allocates a page at its first write, and a full /dev/shm answers that fault with
    SIGBUS. create allocates the page before it maps the segment, so a full /dev/shm is an
    OSError that the tier selection falls back on, and the name is removed: from fallocate, or,
    where the file system has none, from a zero write that takes nothing or fails."""
    token = os.urandom(16).hex()
    monkeypatch.setattr(cpu_wake.secrets, "token_hex", lambda size: token)
    full = OSError(errno.ENOSPC, "No space left on device")
    backing = [("fallocate", 0, cpu_wake._SIZE)]
    if full_at == "fallocate":
        calls = _record_backing(monkeypatch, full)
    else:
        unsupported = OSError(errno.EOPNOTSUPP, "Operation not supported")
        writes = [0] if full_at == "zero_write_takes_nothing" else [full]
        calls = _record_backing(monkeypatch, unsupported, writes)
        backing.append(("pwrite", 0, cpu_wake._SIZE))
    with pytest.raises(OSError) as raised:
        NodeWakeGroup.create(impl="python")
    assert raised.value.errno == errno.ENOSPC
    assert calls == backing
    assert not os.path.exists(os.path.join(cpu_wake._SHM_DIR, f"trtllm-wake-{token}"))


@needs_node_wake
@pytest.mark.parametrize("fallocate", ["supported", "unsupported", "unsupported_short_writes"])
def test_create_allocates_the_page_before_it_maps_the_segment(monkeypatch, fallocate) -> None:
    """Where the file system has no fallocate, create writes the page's zeros instead, each write
    from where the last one stopped, and the group starts unpublished either way."""
    unsupported = OSError(errno.EOPNOTSUPP, "Operation not supported")
    half = cpu_wake._SIZE // 2
    calls = _record_backing(
        monkeypatch,
        None if fallocate == "supported" else unsupported,
        [half, half] if fallocate == "unsupported_short_writes" else None,
    )
    group = NodeWakeGroup.create(impl="python")
    try:
        backing = [("fallocate", 0, cpu_wake._SIZE)]
        if fallocate == "unsupported":
            backing.append(("pwrite", 0, cpu_wake._SIZE))
        elif fallocate == "unsupported_short_writes":
            backing += [("pwrite", 0, cpu_wake._SIZE), ("pwrite", half, half)]
        assert calls == backing + [("mmap",)]
        follower = NodeWakeGroup.attach(group.name, group.nonce, impl="python")
        try:
            # The page holds no value yet, however its zeros were written: nothing was published,
            # and no one waits. Fail-before: a fallback that wrote nonzero bytes at the same offsets
            # passed the call list.
            with pytest.raises(TimeoutError):
                follower.wait(0, timeout=0)
            assert group._waiters.value == 0
        finally:
            follower.close()
    finally:
        group.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("value", [0, -1, MAX_WAKE_VALUE + 1])
def test_publish_rejects_reserved_values(make_group, value, impl) -> None:
    group = make_group(impl)
    with pytest.raises(ValueError):
        group.publish(value)


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_only_the_creator_publishes(make_group, impl) -> None:
    group = make_group(impl)
    follower = NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
    try:
        with pytest.raises(RuntimeError, match="creating process"):
            follower.publish(3)
    finally:
        follower.close()


def _jitter(rng: random.Random) -> None:
    """Delay at random so a publish sometimes lands between a waiter's check and its sleep."""
    draw = rng.random()
    if draw < 0.3:
        end = time.perf_counter() + rng.random() * 20e-6
        while time.perf_counter() < end:
            pass
    elif draw < 0.4:
        time.sleep(0)


def _receive_within(connection, seconds: float = 10):
    """The next message, or ``TimeoutError`` if none comes within ``seconds``."""
    if not connection.poll(seconds):
        raise TimeoutError("no message from the other process")
    return connection.recv()


def _echo_in_child(name: str, nonce: int, impl: str, rounds: int, connection, parent_end) -> None:
    # The fork copied the parent's end of the pipe too: closed first, the parent's close of its
    # own then ends this process's receive at once.
    parent_end.close()
    rng = random.Random(2)
    leader = NodeWakeGroup.attach(name, nonce, impl=impl)
    reply = NodeWakeGroup.create(impl=impl)
    try:
        connection.send((reply.name, reply.nonce))
        _receive_within(connection)
        reply.unlink()
        last = 0
        for _ in range(rounds):
            last = leader.wait(last, timeout=10)
            _jitter(rng)
            reply.publish(last)
        _receive_within(connection)
    finally:
        connection.close()
        reply.close()
        leader.close()


@needs_node_wake
@pytest.mark.parametrize("impl", IMPLS)
def test_cross_process_ping_pong_loses_no_wake(make_group, impl) -> None:
    rounds = 2000
    group = make_group(impl)
    context = multiprocessing.get_context("fork")
    parent, child_end = context.Pipe()
    child = context.Process(
        target=_echo_in_child, args=(group.name, group.nonce, impl, rounds, child_end, parent)
    )
    child.start()
    # Each process holds only its own end, so either one's close or exit ends the other's receive.
    child_end.close()
    rng = random.Random(1)
    reply = named = None
    try:
        named = _receive_within(parent)
        reply = NodeWakeGroup.attach(*named, impl=impl)
        parent.send(True)
        seen = 0
        for value in range(1, rounds + 1):
            _jitter(rng)
            group.publish(value)
            seen = reply.wait(seen, timeout=10)
            assert seen == value
        parent.send(True)
    finally:
        parent.close()
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(10)
        if reply is not None:
            reply.close()
        if named is not None:
            # The child removes its reply group's name once the parent has attached, and on its
            # way out; a child stopped before either leaves it, which goes here.
            try:
                os.unlink(os.path.join(cpu_wake._SHM_DIR, named[0]))
            except FileNotFoundError:
                pass
    assert child.exitcode == 0
