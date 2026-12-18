# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The channel's wake (service/client.py ``ZmqChannel``): coalesced, one pipe write per poll cycle however many callers
ask, and never a lost one: work queued before a wake is run by the poll cycle that wake ends or by one already under
way."""
import collections
import itertools
import os
import threading
import time

import pytest

pytest.importorskip("zmq")
pytest.importorskip("msgpack")
import zmq  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import ZmqChannel  # noqa: E402

_ADDR = itertools.count()


@pytest.fixture
def ch():
    """A channel to an in-process router nobody reads (the wake pipe is what is tested)."""
    addr = f"inproc://atrium-wake-{os.getpid()}-{next(_ADDR)}"
    router = zmq.Context.instance().socket(zmq.ROUTER)
    router.bind(addr)
    c = ZmqChannel(addr, "waker")
    yield c
    c.close()
    router.close(0)


def pending(c) -> int:
    """Bytes in the wake pipe (read out)."""
    n = 0
    try:
        while True:
            b = os.read(c._wake_r, 4096)
            if not b:
                break
            n += len(b)
    except BlockingIOError:
        pass
    return n


def test_wakes_between_two_polls_write_the_pipe_once(ch):
    for _ in range(5):
        ch.wake()
    assert pending(ch) == 1 and ch._woken  # (one write; the flag stays until a poll)
    ch.wake()
    assert pending(ch) == 0  # (still pending: no second write)
    ch.poll(0)
    assert not ch._woken
    ch.wake()
    ch.wake()
    assert pending(ch) == 1  # (after a poll the next wake writes again)


def test_a_poll_ends_at_once_after_a_wake_and_waits_without_one(ch):
    ch.wake()
    t0 = time.monotonic()
    ch.poll(5.0)
    assert time.monotonic() - t0 < 1.0 and not ch._woken
    t0 = time.monotonic()
    ch.poll(0.05)
    assert time.monotonic() - t0 >= 0.04  # (nothing pending: the poll waits its time-out)


def test_no_wake_is_lost_under_concurrent_wakers(ch):
    """A pump (poll with a long time-out, then every queued item) and several threads that queue an item and wake, in
    bursts: every item is run well before the poll's time-out, burst after burst (a lost wake would leave one waiting
    for it)."""
    jobs = collections.deque()
    done = collections.deque()
    stop = threading.Event()

    def pump():
        while not stop.is_set():
            ch.poll(10.0)
            while jobs:
                done.append(jobs.popleft())

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    n = 0
    try:
        for burst in range(150):
            ws = []
            for w in range(3):
                def waker(w=w):
                    for i in range(4):
                        jobs.append((burst, w, i))
                        ch.wake()
                ws.append(threading.Thread(target=waker))
            for x in ws:
                x.start()
            for x in ws:
                x.join()
            n += 12
            t0 = time.monotonic()
            while len(done) < n:
                assert time.monotonic() - t0 < 2.0, (burst, len(done), n)
                time.sleep(0.0005)
    finally:
        stop.set()
        ch.wake()
        t.join(5.0)
    assert len(done) == n
