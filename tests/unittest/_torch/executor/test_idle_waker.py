# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of rank 0's idle wait under the prefix pull (stdlib only; run with python3 -I or pytest).

Loads ``idle_waker.py`` from ``IDLE_WAKER_PATH`` (default: ./ovl/idle_waker.py next to this file, or the
installed tensorrt_llm/_torch/pyexecutor/kv_cache/idle_waker.py).

1. ``test_model_check_*``: exhaustive interleavings of the executor loop (fetch -> drain, the
   PP-loop order of py_executor, and drain -> fetch) against listener threads that append
   a message and wake, plus unrelated queue items. Checks the OLD waker (skip when the queue is
   non-empty) and the NEW one (one token, flag cleared on dequeue). Result:
   neither loses a wake when every message's sender calls the waker.
2. ``test_lost_wake_*``: the failure class that hangs an idle rank 0: a message reaches the inbox
   and the waker never runs (a path that does not wake, a swallowed waker error). Reproduced on
   real threads with the stock unbounded wait (the loop stays blocked) and healed by the heartbeat
   (drained within one heartbeat, counted as ``rescued``).
3. ``test_stress_*``: real threads, random timing, 1 s heartbeat OFF: every waked message is
   drained within 0.25 s (no lost wake on the token protocol), queue noise included.
"""

import collections
import datetime
import importlib.util
import os
import queue
import random
import threading
import time

try:  # stdlib only when run directly; under pytest the file is cpu_only
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:  # pragma: no cover
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_idle_waker():
    cands = [
        os.environ.get("IDLE_WAKER_PATH", ""),
        os.path.join(_HERE, "ovl", "idle_waker.py"),
        os.path.join(
            _HERE,
            "..",
            "..",
            "..",
            "..",
            "tensorrt_llm",
            "_torch",
            "pyexecutor",
            "kv_cache",
            "idle_waker.py",
        ),
    ]
    try:
        import tensorrt_llm._torch.pyexecutor.kv_cache as kvc  # noqa: F401 (pod only)

        cands.append(os.path.join(os.path.dirname(kvc.__file__), "idle_waker.py"))
    except Exception:
        pass
    for path in cands:
        if path and os.path.exists(path):
            spec = importlib.util.spec_from_file_location("idle_waker_under_test", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("idle_waker.py not found; set IDLE_WAKER_PATH")


idle_waker = _load_idle_waker()


# ------------------------------------------------------------------------------------------------
# 1. Exhaustive model check
# ------------------------------------------------------------------------------------------------
# Loop (rank 0): IDLE decision -> GET (blocks while the queue is empty and the wait is unbounded)
# -> AFTER (new: clear the token flag if the token was dequeued) -> DRAIN (inbox -> handled).
# Order "FD" = fetch then drain (py_executor _executor_loop_pp: fetch, then _pp_disagg_lag.step());
# order "DF" = drain then fetch. Every message makes no further work after its drain (worst case:
# the loop is idle again right away), so the next idle decision always relies on the wake.
# Sender i: APPEND (inbox += 1) then WAKE. OLD wake = two steps (read rq.empty(); put if it was
# empty); NEW wake = one atomic step under the enqueue lock (flag test-and-set + put).
# Noise: unrelated items put into the queue at any time (requests, cancels).


def _model_check(
    waker: str,
    order: str,
    n_senders: int = 2,
    n_noise: int = 2,
    pending_check: bool = False,
    skip_wake: bool = False,
):
    """Returns the list of lost-wake end states (loop blocked, inbox non-empty, nothing left)."""
    stages = (
        ["IDLE", "GET", "AFTER", "DRAIN"] if order == "FD" else ["DRAIN", "IDLE", "GET", "AFTER"]
    )
    # state: (stage_idx, bounded, took_token, rq(tuple), inbox, flag, senders(tuple), noise_left)
    # sender pc: 0 = before append, 1 = appended, 2 = old: read empty -> will put, 3 = done
    init = (0, False, False, (), 0, False, tuple([0] * n_senders), n_noise)
    seen = {init}
    todo = collections.deque([init])
    lost = []

    def loop_step(st):
        si, unbounded, took, rq, inbox, flag, snd, noise = st
        stage = stages[si]
        nxt = (si + 1) % len(stages)
        if stage == "IDLE":
            unb = not (pending_check and inbox > 0)
            return (nxt, unb, False, rq, inbox, flag, snd, noise)
        if stage == "GET":
            if not rq:
                if unbounded:
                    return None  # blocked
                return (nxt, unbounded, False, rq, inbox, flag, snd, noise)
            if unbounded:  # blocking get returns one item (batch wait 0)
                item, rest = rq[0], rq[1:]
                return (nxt, unbounded, item == "T", rest, inbox, flag, snd, noise)
            return (nxt, unbounded, "T" in rq, (), inbox, flag, snd, noise)  # drain all
        if stage == "AFTER":
            nf = False if (waker == "new" and took) else flag
            return (nxt, unbounded, False, rq, inbox, nf, snd, noise)
        if stage == "DRAIN":
            return (nxt, unbounded, took, rq, 0, flag, snd, noise)
        raise AssertionError(stage)

    def other_steps(st):
        si, unb, took, rq, inbox, flag, snd, noise = st
        out = []
        if noise:
            out.append((si, unb, took, rq + ("N",), inbox, flag, snd, noise - 1))
        for i, pc in enumerate(snd):
            s2 = list(snd)
            if pc == 0:
                s2[i] = 1
                out.append((si, unb, took, rq, inbox + 1, flag, tuple(s2), noise))
            elif pc == 1:
                if skip_wake:
                    s2[i] = 3
                    out.append((si, unb, took, rq, inbox, flag, tuple(s2), noise))
                elif waker == "new":
                    s2[i] = 3
                    if flag:
                        out.append((si, unb, took, rq, inbox, flag, tuple(s2), noise))
                    else:
                        out.append((si, unb, took, rq + ("T",), inbox, True, tuple(s2), noise))
                else:
                    s2[i] = 2 if not rq else 3
                    out.append((si, unb, took, rq, inbox, flag, tuple(s2), noise))
            elif pc == 2:  # old: put (it read the queue empty earlier)
                s2[i] = 3
                out.append((si, unb, took, rq + ("T",), inbox, flag, tuple(s2), noise))
        return out

    while todo:
        st = todo.popleft()
        succ = other_steps(st)
        ls = loop_step(st)
        if ls is not None:
            succ.append(ls)
        others_done = all(pc == 3 for pc in st[6]) and st[7] == 0
        if ls is None and others_done:
            if st[4] > 0:
                lost.append(st)
            continue
        if others_done and ls is not None and st[4] == 0 and not st[3] and stages[st[0]] == "GET":
            continue  # quiescent: will block with nothing pending (fine)
        for s in succ:
            if s not in seen:
                seen.add(s)
                todo.append(s)
    return lost, len(seen)


def test_model_check_old_waker_fetch_then_drain():
    lost, n = _model_check("old", "FD")
    assert n > 100 and not lost, lost[:3]


def test_model_check_old_waker_drain_then_fetch():
    lost, n = _model_check("old", "DF")
    assert n > 100 and not lost, lost[:3]


def test_model_check_new_waker_both_orders():
    for order in ("FD", "DF"):
        for pending in (False, True):
            lost, n = _model_check("new", order, pending_check=pending)
            assert n > 100 and not lost, (order, pending, lost[:3])


def test_model_check_detects_a_missing_wake():
    """Negative control: a sender that appends but never wakes IS caught as a lost wake."""
    for order in ("FD", "DF"):
        lost, _ = _model_check("new", order, skip_wake=True)
        assert lost, order


# ------------------------------------------------------------------------------------------------
# 2 + 3. Real threads
# ------------------------------------------------------------------------------------------------


class _Item:
    def __init__(self, kind, control_id=None):
        self.kind = kind
        self.control_id = control_id


class _Loop:
    """Rank 0's loop on real threads: idle decision, the stock get_from_request_queue logic
    (executor_request_queue.py daf168bc, batch wait 0), after_fetch, drain (py_executor order)."""

    def __init__(self, heartbeat_s):
        self.rq = queue.Queue()
        self.lock = threading.Lock()
        self.inbox = []
        self.inbox_lock = threading.Lock()
        self.active = True
        self.drained = []  # (msg id, t_append, t_drain)
        self.r1 = idle_waker.IdleWaker(
            request_queue=self.rq,
            enqueue_lock=self.lock,
            make_token=lambda: _Item("T", control_id=idle_waker.WAKE_TOKEN_TAG),
            is_active=lambda: self.active,
            pending_input=self._pending,
            heartbeat_s=heartbeat_s,
        )
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _pending(self):
        with self.inbox_lock:
            return bool(self.inbox)

    def _get(self, timeout):
        items = []
        secs = timeout.total_seconds() if timeout is not None else None
        try:
            if self.rq.empty() and (secs is None or secs > 0):
                items.append(self.rq.get(timeout=secs))
            else:
                while True:
                    items.append(self.rq.get_nowait())
        except queue.Empty:
            pass
        return items

    def _run(self):
        while not self.stop.is_set():
            idle = True  # every drained message is finished at once: the loop is idle again
            timeout = self.r1.idle_timeout(None) if idle else datetime.timedelta(0)
            t0 = time.monotonic()
            items = []
            try:
                items = self._get(timeout)
            finally:
                self.r1.after_fetch(items, idle, time.monotonic() - t0)
            if any(i.kind == "STOP" for i in items):
                return
            with self.inbox_lock:
                msgs, self.inbox = self.inbox, []
            now = time.monotonic()
            for mid, t_app in msgs:
                self.drained.append((mid, t_app, now))

    def deliver(self, mid, wake=True):
        with self.inbox_lock:
            self.inbox.append((mid, time.monotonic()))
        if wake:
            self.r1.wake()

    def noise(self):
        with self.lock:
            self.rq.put(_Item("N"))

    def finish(self):
        self.stop.set()
        with self.lock:
            self.rq.put(_Item("STOP"))
        self.thread.join(5)


def test_lost_wake_hangs_stock_wait_and_heartbeat_heals():
    # Stock: unbounded idle wait (heartbeat 0) + a message whose sender never wakes.
    loop = _Loop(heartbeat_s=0.0)
    loop.thread.start()
    time.sleep(0.05)  # rank 0 is blocked idle now
    loop.deliver(1, wake=False)
    time.sleep(1.5)
    hung = not loop.drained
    loop.finish()
    assert hung, "the stock unbounded idle wait should stay blocked on an un-woken message"

    # Fixed: the heartbeat bounds the wait; the message is drained and counted as rescued.
    loop = _Loop(heartbeat_s=idle_waker.HEARTBEAT_DEFAULT_S)
    assert loop.r1.heartbeat_s == 1.0
    loop.thread.start()
    time.sleep(0.05)
    loop.deliver(1, wake=False)
    deadline = time.monotonic() + 2.0
    while not loop.drained and time.monotonic() < deadline:
        time.sleep(0.01)
    loop.finish()
    assert loop.drained, "heartbeat did not rescue the message"
    _, t_app, t_drain = loop.drained[0]
    assert t_drain - t_app <= 1.15, t_drain - t_app
    assert loop.r1.n_rescued >= 1, loop.r1.stats_line()


def test_stress_token_wake_no_heartbeat():
    random.seed(1234)
    loop = _Loop(heartbeat_s=0.0)  # no safety net: any lost wake would hang a message
    loop.thread.start()
    n = 600
    threads = []

    def sender(base):
        for k in range(n // 3):
            time.sleep(random.random() * 0.002)
            loop.deliver(base + k)
            if random.random() < 0.3:
                loop.noise()

    for b in (0, 10000, 20000):
        t = threading.Thread(target=sender, args=(b,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    deadline = time.monotonic() + 2.0
    while len(loop.drained) < n and time.monotonic() < deadline:
        time.sleep(0.01)
    loop.finish()
    assert len(loop.drained) == n, (len(loop.drained), loop.r1.stats_line())
    worst = max(t_d - t_a for _, t_a, t_d in loop.drained)
    assert worst < 0.25, worst
    assert loop.r1.n_wakes >= 1 and loop.r1.n_wake_errors == 0


def test_flag_heals_when_token_vanishes():
    loop = _Loop(heartbeat_s=0.0)
    loop.r1.wake()
    assert loop.r1._token_queued
    loop.rq.get_nowait()  # the token leaves without after_fetch
    t = loop.r1.idle_timeout(None)
    assert loop.r1.n_flag_heals == 1 and not loop.r1._token_queued and t is None


def test_pending_input_is_not_a_rescue():
    loop = _Loop(heartbeat_s=1.0)
    loop.inbox.append((1, time.monotonic()))
    t = loop.r1.idle_timeout(None)
    assert t.total_seconds() == 0
    loop.r1.after_fetch([], True, 0.0)
    assert loop.r1.n_rescued == 0 and loop.r1.n_hb_timeouts == 0 and loop.r1.n_pending_at_idle == 1


if __name__ == "__main__":
    import sys

    names = [k for k in sorted(globals()) if k.startswith("test_")]
    fails = 0
    for name in names:
        t0 = time.monotonic()
        try:
            globals()[name]()
            print(f"IDLE_WAKER_TEST PASS {name} ({time.monotonic() - t0:.2f} s)")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"IDLE_WAKER_TEST FAIL {name}: {e!r}")
    print(f"IDLE_WAKER_TEST {'PASS' if not fails else 'FAIL'} {len(names) - fails}/{len(names)}")
    sys.exit(1 if fails else 0)
