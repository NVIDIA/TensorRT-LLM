# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asynchronous saves (TRTLLM_KV_POOL_SAVE_ASYNC), on CPU.

The worker's half on the stream model (stream_fakes.py: a stream is a thread running its queued work in order): a
pass writes a page on the executor's stream, `wait_for_save` hands the pass to the pool (the worker's real
`_snapshot_to_pool`: the pass's event recorded now, the copy after it, the copy's event kept), the pool's planner runs
it late (a random delay, as behind the interpreter lock), and the executor then reuses the page -- after the worker's
real `join_async_saves`, as it does before it allocates, slides or frees. Every copy reads its pass's bytes; the
ablation (the reuse without the join) is caught in every seed. The pool's half: the planner thread runs the queued
passes in order, `drain_saves` returns once they ran, the calls that end a request drain first, and `close` issues
what is left. (The integrated world runs the switch too: test_kv_pool_world.py's asynchronous-save arm and its
`ctx_late_saves` ablation.)
"""

__extra_import_path__ = ["."]

import random
import threading
import time
from types import SimpleNamespace

import pytest
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from stream_fakes import FakeCudaEvent, FakeStream  # noqa: E402

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (  # noqa: E402  (after load_kv_pool())
    worker as worker_module,
)
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402

SEEDS = range(8)
Worker = worker_module.MooncakeStoreConnectorWorker


class LatePool:
    """The pool's planner on the stream model: a pass runs `delay_s` after it was queued, on its own thread -- the
    copy (`order_after`, then a read of the pass's pages on the copy stream, then `order_before`)."""

    save_async = True

    def __init__(self, device, copy_stream, delay_s):
        self.device, self.copy_stream, self.delay_s = device, copy_stream, delay_s
        self.read = {}
        self._queue, self._cv, self.drains = [], threading.Condition(), 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def snapshot(self, saves, *, order_after, order_before, **_kw):
        with self._cv:
            self._queue.append((saves, order_after, order_before))
            self._cv.notify_all()

    def _run(self):
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                saves, order_after, order_before = self._queue[0]
            time.sleep(self.delay_s)
            order_after()
            pages = [p for entry in saves for p in entry.pages]
            self.copy_stream.enqueue(
                lambda pages=pages: self.read.update({p: self.device[p] for p in pages})
            )
            order_before()
            with self._cv:
                self._queue.pop(0)
                self._cv.notify_all()

    def drain_saves(self, timeout_s=None):
        self.drains += 1
        with self._cv:
            while self._queue:
                self._cv.wait()
        return True


def _worker(pool, copy_stream):
    return SimpleNamespace(
        kv_pool=pool,
        _snapshot_stream=copy_stream,
        _landing_gate=None,
        _async_save_lock=threading.Lock(),
        _async_save_events=[],
    )


def _round(seed, join):
    """One pass writes pages 0..3 ("A"), the late planner copies them, the executor then reuses them ("B")."""
    rng = random.Random(seed)
    device = {p: "init" for p in range(4)}
    executor, copy_stream = FakeStream(), FakeStream()
    pool = LatePool(device, copy_stream, delay_s=0.005 + 0.02 * rng.random())
    w = _worker(pool, copy_stream)
    for p in device:
        executor.enqueue(lambda p=p: device.__setitem__(p, "A"))
    saves = [SimpleNamespace(request_id=1, pages=list(device))]
    Worker._snapshot_to_pool(w, saves, executor)  # wait_for_save
    if join:
        Worker.join_async_saves(w, [executor])  # before the scheduler hands the pages out again
    for p in device:
        executor.enqueue(lambda p=p: device.__setitem__(p, "B"))
    pool.drain_saves()
    executor.drain()
    copy_stream.drain()
    for s in (executor, copy_stream):
        s.close()
    return pool.read


@pytest.fixture(autouse=True)
def _fake_events(monkeypatch):
    monkeypatch.setattr(worker_module.torch.cuda, "Event", FakeCudaEvent)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_join_keeps_a_late_copy_ahead_of_the_pages_reuse(seed):
    assert _round(seed, join=True) == {p: "A" for p in range(4)}


@pytest.mark.parametrize("seed", SEEDS)
def test_without_the_join_the_reused_pages_bytes_are_caught(seed):
    read = _round(seed, join=False)
    assert read and any(v == "B" for v in read.values()), (
        read
    )  # the ablation: the copy read the new owner's bytes


def test_the_copy_waits_for_the_pass_not_for_the_stream_at_issue():
    """The pass's event is recorded at `wait_for_save`: a copy issued later does not wait for the next pass's work
    queued on the executor's stream meanwhile (it would read that pass's bytes)."""
    device = {0: "init"}
    executor, copy_stream = FakeStream(), FakeStream()
    pool = LatePool(device, copy_stream, delay_s=0.05)
    w = _worker(pool, copy_stream)
    executor.enqueue(lambda: device.__setitem__(0, "A"))
    Worker._snapshot_to_pool(w, [SimpleNamespace(request_id=1, pages=[0])], executor)
    gate = threading.Event()
    executor.enqueue(
        lambda: gate.wait(timeout=5)
    )  # the next pass, still running when the late copy goes out
    pool.drain_saves()
    copy_stream.drain()  # does not hang behind the executor's next pass
    assert pool.read == {0: "A"}
    gate.set()
    for s in (executor, copy_stream):
        s.drain()
        s.close()


def test_the_join_is_free_without_the_switch_and_takes_each_event_once():
    calls = []
    sync_pool = SimpleNamespace(save_async=False, drain_saves=lambda **k: calls.append("drain"))
    assert Worker.join_async_saves(_worker(sync_pool, None), [object()]) == 0 and calls == []

    class Stream:
        def __init__(self):
            self.waited = []

        def wait_event(self, e):
            self.waited.append(e)

    pool = SimpleNamespace(save_async=True, drain_saves=lambda **k: calls.append("drain"))
    w = _worker(pool, None)
    w._async_save_events = ["e1", "e2"]
    a, b = Stream(), Stream()
    assert Worker.join_async_saves(w, [a, None, b]) == 2
    assert (
        calls == ["drain"] and a.waited == b.waited == ["e1", "e2"] and w._async_save_events == []
    )
    assert Worker.join_async_saves(w, [a]) == 0 and a.waited == ["e1", "e2"]


# ---- the pool's queue (CtxPool's own methods on a stand-in: the planner thread, the drains, close) ----


def _queue_pool(ran, threads, delay_s=0.0):
    pool = object.__new__(kc.CtxPool)
    pool.save_async, pool.rank, pool._closed = True, 0, False
    pool._snap_q, pool._snap_cv, pool._snap_running = kc.deque(), threading.Condition(), 0
    pool._save_thread_init = lambda: ran.append("init")
    pool.counts = {"saves_queued": 0, "save_errors": 0, "slow_hooks": 0}
    pool.ms = {"save_plan": kc.Samples()}
    pool.hook_ms = {k: kc.Samples() for k in kc.HOOKS}

    def snapshot_now(saves, **_kw):
        time.sleep(delay_s)
        ran.append(saves[0].request_id)
        return 1

    pool._snapshot_now = snapshot_now
    pool._threads = []
    if threads:
        t = threading.Thread(target=pool._save_plan_loop, daemon=True)
        t.start()
        pool._threads.append(t)
    return pool


@pytest.mark.parametrize("threads", (True, False), ids=("planner_thread", "inline"))
def test_the_queue_runs_passes_in_order_and_drain_waits_for_them(threads):
    ran = []
    pool = _queue_pool(ran, threads, delay_s=0.01)
    for rid in range(1, 6):
        assert kc.CtxPool.snapshot(pool, [SimpleNamespace(request_id=rid, pages=[0, 1])]) == 2
    assert kc.CtxPool.drain_saves(pool, timeout_s=10.0)
    assert [x for x in ran if x != "init"] == [1, 2, 3, 4, 5] and pool.counts["saves_queued"] == 5
    assert ("init" in ran) == threads and pool.ms["save_plan"].quantiles().get("n") == 5
    with pool._snap_cv:
        pool._closed = True
        pool._snap_cv.notify_all()
    for t in pool._threads:
        t.join(timeout=5)
        assert not t.is_alive()


def test_without_the_switch_snapshot_runs_in_the_pass():
    ran = []
    pool = _queue_pool(ran, threads=False)
    pool.save_async = False
    assert kc.CtxPool.snapshot(pool, [SimpleNamespace(request_id=7, pages=[0])]) == 1
    assert ran == [7] and not pool._snap_q and kc.CtxPool.drain_saves(pool)


@pytest.mark.parametrize(
    "env, on", [({}, False), ({kc.SAVE_ASYNC_ENV: "0"}, False), ({kc.SAVE_ASYNC_ENV: "1"}, True)]
)
def test_the_switch(env, on):
    assert kc.save_async_on(env) is on


def test_a_bad_switch_value_is_refused():
    with pytest.raises(ValueError, match=kc.SAVE_ASYNC_ENV):
        kc.save_async_on({kc.SAVE_ASYNC_ENV: "yes"})
