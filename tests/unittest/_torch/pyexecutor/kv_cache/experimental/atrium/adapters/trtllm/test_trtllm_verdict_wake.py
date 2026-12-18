# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context rank's release verdict on the engine's executor thread (prefixstream.py ``ps_release_ok``): where the
engine tells its releases (on_prefix_released) a yes queues RELEASE and wakes nobody. RELEASE runs behind the request's
prefill report, which exec_prefill_end queued and woke the pool thread for, and the engine's release and its hook,
which wakes the pool thread, follow a yes at once. Without the hook a yes still wakes. The messages and their order are
the same either way.

The microbenchmark (opt-in: ATRIUM_PERF_TESTS=1, a wall-clock measurement; ``-s`` prints it): the verdict's time on a
thread that holds the interpreter lock between verdicts, while a pool thread polls a real channel (service/client.py
``ZmqChannel``) and drains the jobs, as the rank's does: before (a wake per yes, one pipe write each), with the
channel's coalesced wake, and with no wake (the hook); and a wake alone, before and after coalescing."""
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from test_trtllm_prefix_seams import _prefilled  # noqa: E402

PERF = os.environ.get("ATRIUM_PERF_TESTS") == "1"


def test_a_yes_wakes_nobody_where_the_engine_tells_its_releases():
    d, r0, v, rid, req = _prefilled(hook=True)
    assert r0._ps_hook
    sent, wakes = [], []
    send, wake = r0.ch.send, r0.ch.wake
    r0.ch.send = lambda m: (sent.append(m), send(m))
    r0.ch.wake = lambda: (wakes.append("wake"), wake())
    assert v.release_ok(req, 6) is True and wakes == []  # (the verdict: a job, no wake)
    assert r0._jobs[-1][0] == "ps_release"
    r0.ps_prefix_released(req, 6)  # (the engine's release follows the yes at once: its hook wakes the pool thread)
    assert wakes == ["wake"]
    d.pump()
    ps = [m for m in sent if m["t"] in (P.RELEASE, P.PREFIX_RELEASED)]  # (not the periodic reports)
    assert [m["t"] for m in ps] == [P.RELEASE, P.PREFIX_RELEASED] and ps[0]["k"] == 6


def test_without_the_hook_a_yes_still_wakes():
    d, r0, v, rid, req = _prefilled()
    assert not r0._ps_hook
    wakes = []
    wake = r0.ch.wake
    r0.ch.wake = lambda: (wakes.append("wake"), wake())
    assert v.release_ok(req, 6) is True and wakes == ["wake"]
    assert not v.release_ok(req, 99) and wakes == ["wake"]  # (a no: nothing queued, no wake)


# ------------------------------------------------------------------------------------------------- microbenchmark
def _channel(old: bool):
    """A real channel to an in-process router nobody reads; ``old``: the wake before coalescing (a write per call)."""
    import zmq

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import ZmqChannel

    addr = f"inproc://atrium-verdict-{os.getpid()}-{int(old)}-{time.monotonic_ns()}"
    router = zmq.Context.instance().socket(zmq.ROUTER)
    router.bind(addr)
    ch = ZmqChannel(addr, "bench")
    if old:
        def wake():
            try:
                os.write(ch._wake_w, b"x")
            except BlockingIOError:
                pass

        ch.wake = wake
    return ch, router


def _spin(s: float) -> None:
    t = time.perf_counter()
    while time.perf_counter() - t < s:
        pass


def _measure(call, ch, jobs, n: int, gap_s: float = 100e-6):
    """``call``'s time (us) on this thread, ``n`` times ``gap_s`` apart (this thread holds the interpreter lock in
    between: the executor's own work), while a pool thread polls ``ch`` (0.25 s, as an idle rank) and then drains
    ``jobs`` and works 20 us (its pump, holding the lock)."""
    stop = threading.Event()

    def pool():
        while not stop.is_set():
            ch.poll(0.25)
            jobs.clear()
            _spin(20e-6)

    t = threading.Thread(target=pool, daemon=True)
    t.start()
    out = np.empty(n)
    for i in range(n):
        _spin(gap_s)
        t0 = time.perf_counter()
        call()
        out[i] = (time.perf_counter() - t0) * 1e6
    stop.set()
    os.write(ch._wake_w, b"x")
    t.join(5.0)
    return {"p50": float(np.percentile(out, 50)), "p99": float(np.percentile(out, 99)), "max": float(out.max())}


@pytest.mark.skipif(not PERF, reason="a wall-clock microbenchmark: opt-in (ATRIUM_PERF_TESTS=1)")
def test_microbenchmark_the_verdict_and_the_wake_before_and_after():
    pytest.importorskip("zmq")
    d, r0, v, rid, req = _prefilled(hook=True)
    k = 6
    n = 4000
    rows = {}
    for name, old, hook in (("verdict, a wake per yes (before)", True, False),
                            ("verdict, coalesced wake (no hook)", False, False),
                            ("verdict, no wake (the hook; after)", False, True)):
        ch, router = _channel(old)
        r0.ch, r0._ps_hook = ch, hook
        try:
            rows[name] = _measure(lambda: v.release_ok(req, k), ch, r0._jobs, n)
        finally:
            ch.close()
            router.close(0)
    for name, old in (("wake, a write per call (before)", True), ("wake, coalesced (after)", False)):
        ch, router = _channel(old)
        try:
            rows[name] = _measure(ch.wake, ch, r0._jobs, n)
        finally:
            ch.close()
            router.close(0)
    print()
    for name, s in rows.items():
        print(f"  {name:40s} p50 {s['p50']:7.2f} us  p99 {s['p99']:8.2f} us  max {s['max']:9.1f} us")
    before, after = rows["verdict, a wake per yes (before)"], rows["verdict, no wake (the hook; after)"]
    assert after["p50"] < before["p50"] and after["p99"] < before["p99"], rows
    assert rows["wake, coalesced (after)"]["p50"] < rows["wake, a write per call (before)"]["p50"], rows
