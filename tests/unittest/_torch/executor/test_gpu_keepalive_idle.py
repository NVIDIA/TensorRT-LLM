# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle GPU keepalive: from worker ready, chunks after the grace without a forward; every forward (and a
fetch that brings requests) first waits for the chunks in flight and restarts the idle clock. Tested on the real
GpuKeepalive (its thread, lock and queue; the launch is the real Triton chunk on a GPU node, a timed stand-in on CPU)
and on the real PyExecutor paths that call it (_forward_step, _fetch_and_enqueue_requests, _event_loop_wrapper)."""

import threading
import time
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import gpu_keepalive as gk
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.py_executor import DEPLOYMENT_ROLE_ENV, PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

GRACE = 0.3
CHUNK = 0.06


class _Chunk:
    """A stand-in CUDA event of one chunk that runs CHUNK seconds from its launch (CPU runs)."""

    def __init__(self, log):
        self.done_at = time.monotonic() + CHUNK
        self.log = log

    def query(self):
        return time.monotonic() >= self.done_at

    def synchronize(self):
        while not self.query():
            time.sleep(0.002)
        self.log.append(("chunk_done", time.monotonic()))


def _keepalive(monkeypatch, lines):
    """The real GpuKeepalive with the idle grace GRACE; on CPU its device side is a timed stand-in."""
    monkeypatch.setenv(gk.IDLE_ENV_VAR_NAME, str(GRACE))
    monkeypatch.setattr(
        gk, "_log", lambda: SimpleNamespace(info=lines.append, warning=lines.append)
    )
    ka = gk.GpuKeepalive(0)
    ka.period_s = CHUNK
    ka.launch_log = []
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

        def _initialize():
            ka._initialized, ka.mode, ka._recalibrate_when_hot = True, "spin", False
            return True

        def _launch_chunk():
            ka._inflight.append(_Chunk(ka.launch_log))
            ka._launches += 1
            ka.launch_log.append(("launch", time.monotonic()))

        ka._initialize = _initialize
        ka._launch_chunk = _launch_chunk
    else:
        real = ka._launch_chunk

        def _launch_chunk():
            real()
            ka.launch_log.append(("launch", time.monotonic()))

        ka._launch_chunk = _launch_chunk
    return ka


def _wait(cond, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_idle_chunks_start_after_the_grace_and_stop_at_a_yield(monkeypatch):
    lines = []
    ka = _keepalive(monkeypatch, lines)
    try:
        assert ka.start_idle("ctx")
        assert any("[gpu-keepalive] enabled role=ctx at ready" in str(x) for x in lines)
        assert not ka.start_idle("ctx")  # once per process
        time.sleep(GRACE / 2)
        assert ka._idle_launches == 0, "a chunk before the grace"
        assert _wait(lambda: ka._idle_launches >= 3), "no idle chunks after the grace"
        assert any("[gpu-keepalive] idle: no forward for" in str(x) for x in lines)
        ka.yield_for_work()
        assert not ka._inflight and ka._idle_chunks == 0
        assert any("[gpu-keepalive] yielded to served work after" in str(x) for x in lines)
        launched = ka._idle_launches
        time.sleep(GRACE * 0.6)
        assert ka._idle_launches == launched, "a chunk within the grace after served work"
        assert _wait(lambda: ka._idle_launches > launched), "the next idle episode never started"
    finally:
        ka.close()
    assert ka._idle_thread is not None and not ka._idle_thread.is_alive()
    assert any("idle keepalive stopped" in str(x) for x in lines)


def test_yield_waits_for_every_chunk_in_flight(monkeypatch):
    """The yield returns only after the last launched chunk finished: nothing of the keepalive runs past it."""
    lines = []
    ka = _keepalive(monkeypatch, lines)
    try:
        ka.start_idle("gen")
        assert _wait(lambda: len(ka._inflight) >= 1)
        ka.yield_for_work()
        t_yield = time.monotonic()
        launches = [t for kind, t in ka.launch_log if kind == "launch"]
        assert launches and max(launches) < t_yield
        if not torch.cuda.is_available():
            done = [t for kind, t in ka.launch_log if kind == "chunk_done"]
            assert done and max(done) <= t_yield
    finally:
        ka.close()


def test_grace_zero_is_off(monkeypatch):
    monkeypatch.setenv(gk.IDLE_ENV_VAR_NAME, "0")
    ka = gk.GpuKeepalive(0)
    assert not ka.start_idle("ctx")
    ka.yield_for_work()  # a no-op
    ka.close()


def test_unset_is_off_and_yield_touches_nothing_as_in_the_baseline(monkeypatch):
    """TRTLLM_GPU_KEEPALIVE_IDLE_S unset: no idle thread, and a forward's yield neither takes the lock nor waits for the
    fill-gate chunks the keepalive may have in flight."""
    monkeypatch.delenv(gk.IDLE_ENV_VAR_NAME, raising=False)
    ka = gk.GpuKeepalive(0)
    assert gk._idle_grace_seconds() == 0.0 and not ka.start_idle("ctx")
    sentinel = object()
    ka._inflight.append(sentinel)  # a fill-gate chunk still queued
    before = ka._last_work
    ka.yield_for_work()
    assert list(ka._inflight) == [sentinel] and ka._last_work == before
    ka._inflight.clear()
    ka.close()


# ---- the real executor paths ----


def _forward_executor(ka, seen):
    ex = object.__new__(PyExecutor)
    ex._gpu_keepalive = ka
    ex._head_split = None
    ex.iter_counter = 0
    ex._iter_adp_dummy_ctx_tokens = ex._iter_adp_dummy_gen_tokens = 0
    ex._compute_adp_dummy_tokens = lambda batch: (0, 0)
    ex.sampler = types.SimpleNamespace(get_cache_indirection=lambda: None)
    ex.execution_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
    ex.resource_manager = None
    for name in (
        "_maybe_record_hang_diagnostic_phase",
        "_attach_encoder_output_to_execution_stream",
        "_mark_cross_kv_projection_consumed",
        "_kv_connector_wait_for_save",
    ):
        setattr(ex, name, lambda *a, **k: None)

    class _Engine:
        route_capture = None
        is_warmup = False

        def forward(
            self, scheduled, resource_manager, new_tensors_device, cache_indirection_buffer=None
        ):
            # the keepalive state the forward starts with, and whether a chunk launches while it runs
            seen.append(
                ("enter", len(ka._inflight), ka._idle_chunks, ka._idle_launches, time.monotonic())
            )
            time.sleep(GRACE / 3)
            seen.append(("exit", ka._idle_launches, time.monotonic()))
            return {"ok": True}

    ex.model_engine = _Engine()

    def _raise(msg):
        raise AssertionError(f"forward failed: {msg}")

    ex._handle_errors = _raise
    return ex


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the real _forward_step runs on the execution stream"
)
def test_real_forward_step_waits_for_the_idle_chunks(monkeypatch):
    lines, seen = [], []
    ka = _keepalive(monkeypatch, lines)
    ex = _forward_executor(ka, seen)
    try:
        ka.start_idle("ctx")
        assert _wait(lambda: ka._idle_launches >= 2)
        assert PyExecutor._forward_step(ex, ScheduledRequests()) == {"ok": True}
        (_, inflight, idle_chunks, launches_in, _), (_, launches_out, _) = seen
        assert inflight == 0 and idle_chunks == 0, (
            "the forward started with keepalive chunks in flight"
        )
        assert launches_out == launches_in, "a keepalive chunk launched during the forward"
        assert any("[gpu-keepalive] yielded to served work after" in str(x) for x in lines)
    finally:
        ka.close()


def test_forward_step_yields_before_anything_else():
    """The yield is the first statement of the real _forward_step (before the hang diagnostic and the stream work)."""
    import inspect

    src = inspect.getsource(PyExecutor._forward_step)
    assert src.index("keepalive.yield_for_work()") < src.index(
        "_maybe_record_hang_diagnostic_phase("
    )
    assert src.index("keepalive.yield_for_work()") < src.index("self.execution_stream.wait_stream")


def _fetch_executor(items, ka):
    """test_kv_connector_executor_lifetime's fetch harness (single rank) with the keepalive attached."""
    ex = object.__new__(PyExecutor)
    ex._gpu_keepalive = ka
    ex.kv_connector_manager = None
    ex.control_requests = []
    ex.is_shutdown = False
    ex._disable_mpi = False
    ex.request_accumulated = []
    ex.hang_detector = SimpleNamespace(pause=nullcontext)
    ex.dist = SimpleNamespace(rank=0, world_size=1, tp_size=1, has_pp=False, cp_size=1)
    ex.request_broadcaster = RequestBroadcaster(ex.dist, ex.hang_detector)
    ex.executor_request_queue = Mock()
    ex.executor_request_queue.get_from_request_queue.return_value = items
    ex._has_pending_connector_transfers = lambda: False
    ex._kv_defer_close_armed = False
    return ex


def test_real_fetch_yields_when_requests_arrive(monkeypatch):
    lines = []
    ka = _keepalive(monkeypatch, lines)
    calls = []
    real_yield = ka.yield_for_work
    ka.yield_for_work = lambda: (calls.append(len(ka._inflight)), real_yield())[1]
    waiting_queue = Mock()
    waiting_queue.__len__ = Mock(return_value=0)
    try:
        ka.start_idle("ctx")
        assert _wait(lambda: ka._idle_launches >= 1)
        ex = _fetch_executor([], ka)
        try:
            PyExecutor._fetch_and_enqueue_requests(ex, waiting_queue, total_num_live_requests=0)
        except Exception:  # noqa: BLE001 - the rest of the fetch glue is not stubbed; only the hook order matters
            pass
        assert calls == [], "an empty fetch must not stop the idle keepalive"
        ex = _fetch_executor([RequestQueueItem(7, None)], ka)
        try:
            PyExecutor._fetch_and_enqueue_requests(ex, waiting_queue, total_num_live_requests=0)
        except Exception:  # noqa: BLE001
            pass
        assert calls, "a fetch that brought a request did not yield"
        assert not ka._inflight and ka._idle_chunks == 0
    finally:
        ka.close()


def test_event_loop_wrapper_starts_the_idle_keepalive_after_warmup(monkeypatch):
    started = []
    ka = SimpleNamespace(start_idle=lambda role: started.append(role))
    monkeypatch.setenv(DEPLOYMENT_ROLE_ENV, "gen")
    for warm in (True, False):
        ex = object.__new__(PyExecutor)
        ex._gpu_keepalive = ka
        ex.garbage_collection_gen0_threshold = None
        ex.event_loop = lambda: setattr(ex, "_event_loop_completed", True)
        ex._disarm_native_watchdog = lambda: None
        ex._executor_loop_cleanup = lambda: None
        ex._is_warmup = warm  # the is_warmup property reads it (its setter would touch the engines)
        try:
            PyExecutor._event_loop_wrapper(ex)
        except Exception:  # noqa: BLE001 - teardown glue not stubbed
            pass
    assert started == ["gen"], started


def test_thread_never_launches_without_the_lock(monkeypatch):
    """The idle thread launches under the lock a yield holds: a yield in progress blocks every launch."""
    lines = []
    ka = _keepalive(monkeypatch, lines)
    try:
        ka.start_idle("ctx")
        assert _wait(lambda: ka._idle_launches >= 1)
        with ka._lock:
            before = ka._idle_launches
            time.sleep(4 * CHUNK)
            assert ka._idle_launches == before
        assert threading.active_count() >= 2
    finally:
        ka.close()
