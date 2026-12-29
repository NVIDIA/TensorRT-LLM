# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor completion and LLM cleanup have independent retry boundaries."""

import asyncio
import gc
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest

from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.rpc.rpc_client import StreamEnd, _put_stream_response
from tensorrt_llm.executor.rpc.rpc_common import RPCResponse
from tensorrt_llm.executor.utils import ErrorResponse
from tensorrt_llm.llmapi.engine_client import executor_shutdown, rpc_proxy_mixin
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.llmapi.llm import BaseLLM, RequestOutput
from tensorrt_llm.llmapi.utils import AsyncQueue
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _owner(cls: type[Any] = GenerationExecutorRpcProxy, owned=True):
    llm = object.__new__(BaseLLM)
    llm._owns_mpi_session = owned
    llm.mpi_session = Mock()
    llm._encoder_executor = Mock()
    proxy = llm._executor = object.__new__(cls)
    proxy._last_client_id = 0
    proxy._results = {}
    proxy._rpc_results_lock = threading.Lock()
    proxy._shutdown_lock = threading.Lock()
    proxy._shutdown_event = threading.Event()
    proxy._stream_end = None
    proxy.doing_shutdown = False
    proxy._fatal_error = None
    proxy.main_loop_thread = None
    proxy.rpc_client = Mock()
    if cls is GenerationExecutorRpcProxy:
        proxy.mpi_session = llm.mpi_session
        proxy.worker_futures = []
        proxy._owns_mpi_session = False
        proxy._uses_collective_shutdown = lambda: True
        proxy._shutdown_call = Mock()
    else:
        proxy._memory_control_lock = threading.RLock()
        proxy._memory_control_failed = False
        proxy._memory_operation_active = None
        proxy._memory_parked_tags = set()
        proxy.has_start_local_cluser = False
        proxy.workers = [Mock()]
        proxy._wait_for_cluster_resource_release = Mock()
    return llm, proxy


def _request():
    return GenerationRequest([1], SamplingParams(max_tokens=1))


@pytest.mark.parametrize("direct_first", [False, True])
@pytest.mark.parametrize("backend", ["rpc", "ray"])
def test_executor_completion_precedes_owner_disconnect(
    ray_executor_cls, monkeypatch, direct_first, backend
):
    llm, proxy = _owner(ray_executor_cls if backend == "ray" else GenerationExecutorRpcProxy)
    closing, finish_close, joined = threading.Event(), threading.Event(), threading.Event()
    disconnecting, resume = threading.Event(), threading.Event()
    session = llm.mpi_session

    def close(*, wait):
        assert wait is False
        closing.set()
        assert finish_close.wait(5)

    def disconnect():
        assert llm._executor is None
        disconnecting.set()
        assert resume.wait(5)

    proxy.rpc_client.close.side_effect = close
    session.shutdown.side_effect = disconnect
    with ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(proxy.shutdown if direct_first else llm.shutdown)
            assert closing.wait(5)
            attempt = proxy._shutdown_attempt
            join = attempt.join

            def observe():
                joined.set()
                return join()

            monkeypatch.setattr(attempt, "join", observe)
            second = pool.submit(llm.shutdown if direct_first else proxy.shutdown)
            assert joined.wait(5)
            finish_close.set()
            assert disconnecting.wait(5)
            direct, owner = (first, second) if direct_first else (second, first)
            direct.result(timeout=2)
            assert not owner.done()
            assert llm._executor is None
        finally:
            finish_close.set()
            resume.set()
        owner.result(timeout=2)
    session.shutdown.assert_called_once()


@pytest.mark.parametrize("owned", [True, False])
def test_ray_retry_transport_then_owner_only(ray_executor_cls, owned):
    llm, proxy = _owner(ray_executor_cls, owned)
    actor, session, encoder = proxy.workers[0], llm.mpi_session, llm._encoder_executor
    proxy.rpc_client.close.side_effect = [TimeoutError("reader"), None]
    session.shutdown.side_effect = [OSError("disconnect"), None]
    with pytest.raises(TimeoutError, match="reader"):
        llm.shutdown()
    assert llm._executor is proxy
    encoder.shutdown.assert_not_called()
    if owned:
        with pytest.raises(OSError, match="disconnect"):
            llm.shutdown()
        assert llm._executor is None
        assert llm.mpi_session is session
    llm.shutdown()
    assert proxy.rpc_client.close.call_count == 2
    actor.shutdown.remote.assert_called_once()
    encoder.shutdown.assert_called_once()
    assert session.shutdown.call_count == (2 if owned else 0)


@pytest.mark.parametrize("started", [True, False])
def test_internal_claim_survives_thread_start_error(ray_executor_cls, monkeypatch, started):
    llm, proxy = _owner(ray_executor_cls)
    session = llm.mpi_session
    seen = []
    original = threading.Thread.start
    entered, resume = threading.Event(), threading.Event()

    def close(**kwargs):
        entered.set()
        assert resume.wait(5)

    def start(thread):
        seen.append(proxy._shutdown_attempt)
        if started:
            original(thread)
            assert entered.wait(5)
        raise RuntimeError("schedule")

    proxy.rpc_client.close.side_effect = close
    proxy.rpc_client._loop_thread = threading.current_thread()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", start)
            with pytest.raises(RuntimeError, match="schedule"):
                llm.shutdown()
            assert seen[0].done() is not started
            assert (proxy._shutdown_attempt is seen[0]) is started
    finally:
        proxy.rpc_client._loop_thread = None
        resume.set()
    llm.shutdown()
    session.shutdown.assert_called_once()
    proxy.rpc_client.close.assert_called_once()


@pytest.mark.parametrize("where", ["worker", "session", "reader"])
def test_retry_does_not_pin_frontend(where):
    llm, proxy = _owner()
    session = llm.mpi_session
    done = threading.Event()
    error = OSError(where)
    if where == "worker":
        future = Future()
        future.set_exception(error)
        proxy.worker_futures = [future]
    elif where == "session":
        session.shutdown.side_effect = [error, None]
    else:
        proxy.rpc_client.close.side_effect = [error, None]
    with pytest.raises(OSError, match=where):
        llm.shutdown()
    session.shutdown.side_effect = done.set
    ref = weakref.ref(llm)
    del llm
    gc.collect()
    assert ref() is None
    if where != "worker":
        assert done.wait(3)


def test_interrupted_publisher_cannot_clear_successor(monkeypatch):
    llm, proxy = _owner()
    original = executor_shutdown._unstarted
    interrupted, claimed, resume = threading.Event(), threading.Event(), threading.Event()

    def before_store(self, key, value):
        if key == "_shutdown_attempt" and value is not None and not interrupted.is_set():
            raise KeyboardInterrupt()
        object.__setattr__(self, key, value)

    def unwind(*args):
        interrupted.set()
        assert claimed.wait(5)
        original(*args)

    def close(**kwargs):
        claimed.set()
        assert resume.wait(5)

    monkeypatch.setattr(type(proxy), "__setattr__", before_store)
    monkeypatch.setattr(executor_shutdown, "_unstarted", unwind)
    proxy.rpc_client.close.side_effect = close
    with ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(proxy.shutdown)
            assert interrupted.wait(5)
            second = pool.submit(llm.shutdown)
            with pytest.raises(KeyboardInterrupt):
                first.result(timeout=5)
            assert proxy._shutdown_attempt is not None
        finally:
            resume.set()
        second.result(timeout=5)
    proxy.rpc_client.close.assert_called_once()


def test_rank_local_reader_can_finish_after_transport():
    llm, proxy = _owner()
    proxy._uses_collective_shutdown = lambda: False
    proxy._shutdown_rank_local = Mock()
    proxy._stream_end = StreamEnd(proxy._discard_responses)
    proxy.main_loop_thread = Mock()
    pending = proxy.submit(_request())
    llm.shutdown()
    assert pending.queue.empty()
    final = ErrorResponse(1, "final", 1)
    proxy.handle_responses([final])
    assert pending.queue.get_nowait() is final
    proxy.main_loop_thread.join.assert_called_once_with(timeout=2.0)


def test_timer_handoff_preserves_original_error_and_rearms(monkeypatch):
    llm, proxy = _owner()
    proxy._stream_end = StreamEnd(proxy._discard_responses)
    proxy.main_loop_thread = Mock()
    timers = []

    def timer(delay, callback):
        item = Mock(expire=callback)
        timers.append(item)
        return item

    monkeypatch.setattr(threading, "Timer", timer)
    proxy._arm_retry_drain()

    def cancel():
        timers[0].expire()
        raise KeyboardInterrupt()

    timers[0].cancel.side_effect = cancel
    with pytest.raises(KeyboardInterrupt):
        llm.shutdown()
    proxy.rpc_client._cancel_stream.assert_not_called()
    proxy._shutdown_call.assert_not_called()
    assert proxy._retry_timer is timers[1]
    proxy.main_loop_thread = None
    proxy._stream_end = None
    llm.shutdown()
    timers[1].expire()
    proxy.rpc_client._cancel_stream.assert_not_called()


def test_failed_deferred_start_preserves_scheduling_error(monkeypatch):
    llm, proxy = _owner()
    proxy._stream_end = StreamEnd(proxy._discard_responses)
    proxy.main_loop_thread = Mock()
    timer = proxy._retry_timer = Mock()
    timer.cancel.side_effect = KeyboardInterrupt()
    proxy.rpc_client._loop_thread = threading.current_thread()
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("schedule")))
        with pytest.raises(RuntimeError, match="schedule") as exc:
            llm.shutdown()
        assert isinstance(exc.value.__cause__, KeyboardInterrupt)
    assert proxy._shutdown_attempt is None
    assert proxy._retry_timer is not timer
    proxy.rpc_client._cancel_stream.assert_called_once()
    proxy.rpc_client._loop_thread = None
    proxy.main_loop_thread = None
    proxy._stream_end = None
    llm.shutdown()


@pytest.mark.asyncio
async def test_transient_stream_notification_failure_never_requeues(monkeypatch):
    queue = AsyncQueue()
    loop = asyncio.get_running_loop()
    original = loop.call_soon_threadsafe
    pending = asyncio.create_task(queue.get())
    await asyncio.sleep(0)
    with monkeypatch.context() as patch:
        patch.setattr(loop, "call_soon_threadsafe", Mock(side_effect=[MemoryError(), None]))
        frame = RPCResponse("subscription", result=None, is_streaming=True, stream_status="error")
        _put_stream_response(queue, frame)
        assert loop.call_soon_threadsafe.call_count == 2
        args = loop.call_soon_threadsafe.call_args.args
        original(*args)
    assert await asyncio.wait_for(pending, 1) is frame
    assert queue.empty()


@pytest.mark.asyncio
async def test_unread_disposal_outside_lock_without_gc(monkeypatch):
    llm, proxy = _owner()
    disposed = []

    def release(frame):
        assert not proxy._rpc_results_lock.locked()
        disposed.append(frame.client_id)

    monkeypatch.setattr(rpc_proxy_mixin, "release_undelivered_response", release)
    first, second = proxy.submit(_request()), proxy.submit(_request())
    view = RequestOutput._from_generation_result(second)
    del first, second
    fail = RuntimeError("notification")

    def notify(queues):
        raise fail

    proxy._notify_results = notify
    with pytest.raises(RuntimeError, match="notification"):
        proxy.handle_responses([[ErrorResponse(i, "done", i)] for i in (1, 2)])
    assert disposed == [1]
    del view
    assert disposed == [1, 2]
    del proxy._notify_results
    llm.shutdown()


def test_ray_reused_identity_and_final_state(ray_executor_cls):
    llm, proxy = _owner(ray_executor_cls)
    leader = proxy.workers[0]
    result = proxy.submit(_request().set_id(17))
    view = RequestOutput._from_generation_result(result)
    proxy.handle_responses([ErrorResponse(17, "first", 17)])
    fresh = proxy.submit(_request().set_id(17))
    proxy.handle_responses([ErrorResponse(17, "late", 17)])
    assert fresh.queue.empty() and proxy._results[17] is fresh
    proxy._abort_wire_request = Mock()
    proxy.abort_request(18)
    proxy._abort_wire_request.assert_not_called()
    proxy.abort_request(17)
    proxy._abort_wire_request.assert_called_once_with(18)
    view._abort_on_local_stop()
    leader.abort_request.remote.assert_not_called()
    fresh._abort_on_local_stop()
    leader.abort_request.remote.assert_called_once_with(request_id=18)
    proxy.handle_responses([ErrorResponse(18, "second", 18)])
    assert fresh.queue.get_nowait().error_msg == "second"
    llm.shutdown()


def test_ray_live_stop_outside_gate_and_retired_actor(ray_executor_cls):
    import ray

    llm, proxy = _owner(ray_executor_cls)
    actor = proxy.workers[0]

    def wait(ref, timeout):
        assert not proxy._memory_control_lock._is_owned() and timeout > 0
        raise ray.exceptions.GetTimeoutError()

    ray.get.side_effect = wait
    with pytest.raises(ray.exceptions.GetTimeoutError):
        proxy.submit(_request())._abort_on_local_stop()
    ray.get.side_effect = ray.exceptions.RayActorError()
    proxy.submit(_request())._abort_on_local_stop()
    proxy.workers = None
    proxy.submit(_request())._abort_on_local_stop()
    assert actor.abort_request.remote.call_count == 2
    llm.shutdown()


def test_formatted_stop_cancels_before_publication():
    from tensorrt_llm.executor.rpc_worker_mixin import RpcWorkerMixin

    worker = SimpleNamespace(abort_request=Mock(side_effect=[None, OSError("retry")]))
    batch = [PostprocWorker.Output(i, "", True, should_abort=True) for i in (1, 2)]
    RpcWorkerMixin._cancel_formatted_stops(worker, batch)
    assert worker.abort_request.call_args_list == [call(1), call(2)]
    assert batch[0].abort_sent and not batch[1].abort_sent


def test_cancelled_worker_never_waits_for_scheduler_notification():
    from concurrent.futures import CancelledError

    llm, proxy = _owner(owned=False)
    proxy._uses_collective_shutdown = lambda: False
    call = Future()
    call.set_result(None)
    proxy.rpc_client._control_future.return_value = call
    worker = Future()
    worker.cancel()
    proxy.worker_futures = [worker]
    with pytest.raises(CancelledError):
        llm.shutdown()
    llm.mpi_session.release_exit_joins.assert_called_once()
    llm.mpi_session.shutdown.assert_not_called()


def test_late_teardown_does_not_poll_or_abandon_new_borrower():
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    llm, proxy = _owner(owned=False)
    pool = object.__new__(MpiPoolSession)
    pool.check_worker_error = Mock(side_effect=AssertionError("polled another borrower"))
    pool.release_exit_joins = Mock()
    proxy.mpi_session = pool
    worker = Future()
    worker.set_result(None)
    proxy.worker_futures = [worker]
    proxy._shutdown_call.side_effect = OSError("late failure")
    with pytest.raises(OSError):
        llm.shutdown()
    pool.release_exit_joins.assert_not_called()
    pool.check_worker_error.assert_not_called()


@pytest.mark.asyncio
async def test_bad_result_queue_preserves_the_remaining_batch(monkeypatch):
    llm, proxy = _owner()
    first, second, third = [proxy.submit(_request()) for _ in range(3)]
    first.queue = SimpleNamespace(put=Mock(side_effect=MemoryError()))
    dropped = Mock()
    monkeypatch.setattr(rpc_proxy_mixin, "release_undelivered_response", dropped)
    blocked = asyncio.create_task(second.aqueue.get())
    await asyncio.sleep(0)
    finals = [ErrorResponse(i, "done", i) for i in (1, 2)]
    proxy.handle_responses([finals])
    dropped.assert_called_once_with(finals[0])
    assert await asyncio.wait_for(blocked, 1) is finals[1]
    assert proxy._results == {3: third}
    llm.shutdown()


def test_context_final_can_still_cancel_transfer(ray_executor_cls):
    llm, proxy = _owner(ray_executor_cls)
    req = _request()
    result = proxy.submit(req)
    result._disaggregated_params = SimpleNamespace(request_type="context_only")
    proxy.handle_responses([PostprocWorker.Output(req.id, "", True)])
    result._abort_on_local_stop()
    proxy.workers[0].abort_request.remote.assert_called_once_with(request_id=req.id)
    llm.shutdown()
