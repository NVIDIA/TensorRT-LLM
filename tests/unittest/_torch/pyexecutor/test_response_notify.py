# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests: _enqueue_responses wakes the response waiters only when it delivers responses."""

import contextlib
import threading
import time
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.disagg_adapter import PyExecutorEffects
from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _RequestIdRetired
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm.bindings.executor import Request, SamplingConfig

pytestmark = pytest.mark.cpu_only


class _PyExecutorStandIn(SimpleNamespace):
    """The attributes the bound PyExecutor methods read, plus PyExecutor's own execution_error."""

    execution_error = PyExecutor.execution_error
    _early_host_work = PyExecutor._early_host_work
    _overlap_ctx_finish_first = PyExecutor._overlap_ctx_finish_first


class _CountingCondition:
    """The response channel's condition, counting the wake-ups it sends."""

    def __init__(self):
        self._cond = threading.Condition()
        self.notifies = 0

    def __enter__(self):
        return self._cond.__enter__()

    def __exit__(self, *exc):
        return self._cond.__exit__(*exc)

    def notify_all(self):
        self.notifies += 1
        self._cond.notify_all()

    def wait_for(self, predicate, timeout=None):
        return self._cond.wait_for(predicate, timeout)


def _executor(attention_dp=False, gathered=None, stage=False, rank=0, gather_all=False):
    channel = ResponseChannel()
    channel.response_cv = _CountingCondition()
    gathers = []
    phases = []

    def gather(responses):
        gathers.append(responses)
        return gathered

    executor = _PyExecutorStandIn(
        dist=SimpleNamespace(
            rank=rank,
            world_size=4,
            cp_size=1,
            mapping=SimpleNamespace(tp_group=[0, 1, 2, 3]),
            tp_gather=gather,
            allgather=gather,
        ),
        gather_all_responses=gather_all,
        enable_attention_dp=attention_dp,
        _pending_request_id_releases=[],
        canceled_req_ids=[],
        _response_channel=channel,
        _maybe_record_hang_diagnostic_phase=phases.append,
        _merged_transfer_flush=None,
        _stage_responses=stage,
        _staged_responses=[],
        _staged_at=0,
        _staged_retirements=[],
        _staged_request_id_releases=[],
        _loop_iteration=7,
        gathers=gathers,
        phases=phases,
        terminated=[],
        is_shutdown=False,
        _event_loop_error=None,
        _fatal_error=None,
        _event_loop_error_delivered=threading.Event(),
        # What _handle_errors reads besides the above. The error budget is spent: any error is fatal.
        active_requests=[],
        _error_budget=SimpleNamespace(consume=lambda message: True, budget=0.0),
        waiting_queue=None,
        executor_request_queue=SimpleNamespace(enqueue_shutdown_request=lambda: None),
        disagg=SimpleNamespace(retain_fatal_gen_receive=lambda request: None),
        _pending_transfer_responses=[],
        _pending_response_terminations=[],
        _postlaunch_items=[],
    )
    executor._terminate_request = executor.terminated.append
    for name in (
        "_enqueue_responses",
        "_gather_and_publish_responses",
        "_flush_staged_responses",
        "_release_request_id_on_admitting_rank",
        "_handle_special_queue_items",
        "_await_single_response",
        "_mark_loop_error_delivered",
        "_handle_errors",
        "_publish_responses_and_terminate",
        "_terminate_requests",
        "_held_transfer_failures",
    ):
        setattr(executor, name, MethodType(getattr(PyExecutor, name), executor))
    return executor


@pytest.mark.parametrize("empty", [[], (), iter([])], ids=["list", "tuple", "iterator"])
def test_an_empty_batch_wakes_nobody(empty):
    """Fail-before: the empty batch was delivered, which woke every waiter."""
    executor = _executor()
    executor._enqueue_responses(empty)
    assert executor._response_channel.response_cv.notifies == 0
    assert executor._response_channel.responses == {}


def test_a_batch_is_stored_then_its_waiters_woken_once():
    executor = _executor()
    first, second = object(), object()
    executor._enqueue_responses([(1, first), (1, second), (2, first)])
    assert executor._response_channel.response_cv.notifies == 1
    assert executor._response_channel.responses == {1: [first, second], 2: [first]}


@pytest.mark.parametrize(
    "rank, gather_all, gathered, notifies",
    [
        (0, False, [[], [], None, []], 0),
        (0, False, [[], [(3, "r")], None, []], 1),
        (1, True, [[], [], None, []], 0),
        (1, True, [[], [(3, "r")], None, []], 1),
    ],
    ids=[
        "all_ranks_empty",
        "one_rank_responds",
        "gather_all_rank1_empty",
        "gather_all_rank1_responds",
    ],
)
def test_attention_dp_still_gathers_and_wakes_only_for_gathered_responses(
    rank, gather_all, gathered, notifies
):
    """The gather is a collective that every rank enters, so an empty batch still joins it."""
    executor = _executor(attention_dp=True, gathered=gathered, rank=rank, gather_all=gather_all)
    executor._enqueue_responses([])
    assert executor.gathers == [[]]
    assert executor._response_channel.response_cv.notifies == notifies


@pytest.mark.parametrize(
    "respond", [False, True], ids=["retirement_only", "response_before_retirement"]
)
def test_attention_dp_retirement_releases_route_before_optional_delivery(respond):
    response = LlmResponse(request_id=3, client_id=3, error_msg="done")
    gathered_responses = [(3, response)] if respond else []
    gathered_responses.append((3, _RequestIdRetired()))
    executor = _executor(attention_dp=True, gathered=[[], gathered_responses, [], []])
    route = Mock()
    queue = ExecutorRequestQueue(executor.dist, 8, False, 0)
    request = Request(
        input_token_ids=[1], max_tokens=2, disagg_request_id=3, sampling_config=SamplingConfig()
    )
    assert queue.enqueue_request(request, waiter=(executor._response_channel, route)) == 3
    executor.executor_request_queue = queue
    with pytest.raises(ValueError, match="already in use"):
        queue.enqueue_request(request)

    executor._enqueue_responses([])

    assert executor.gathers == [[]]
    assert 3 not in executor._response_channel.result_wait_queues
    assert executor._response_channel.response_cv.notifies == int(respond)
    if respond:
        route.put_response.remote.assert_called_once_with(3, response)
    else:
        route.put_response.remote.assert_not_called()
    replacement_route = Mock()
    assert (
        queue.enqueue_request(request, waiter=(executor._response_channel, replacement_route)) == 3
    )
    replacement = LlmResponse(request_id=3, client_id=4, error_msg="replacement")
    executor._response_channel.publish([(3, replacement)])
    replacement_route.put_response.remote.assert_called_once_with(4, replacement)


def test_an_empty_batch_stages_nothing_and_the_flush_wakes_once():
    executor = _executor(stage=True)
    executor._enqueue_responses([])
    assert executor._staged_responses == []
    response = object()
    executor._loop_iteration = 8
    executor._enqueue_responses([(5, response)])
    assert executor._staged_at == 8
    assert executor._response_channel.response_cv.notifies == 0
    executor._flush_staged_responses()
    assert executor._response_channel.responses == {5: [response]}
    assert executor._response_channel.response_cv.notifies == 1


def test_an_empty_staged_batch_leaves_staging_unchanged_and_says_so():
    """While responses are staged, an empty batch stages nothing, and the hang
    diagnostics record that it was enqueued, not staged."""
    executor = _executor(stage=True)
    executor._enqueue_responses([])
    assert executor._staged_responses == [] and executor._staged_at == 0
    assert executor.phases == ["enqueueing_responses", "responses_enqueued"]


def test_a_merged_transfer_flush_without_responses_still_terminates_its_requests():
    executor = _executor()
    executor._merged_transfer_flush = ([], ["request"])
    executor._enqueue_responses([])
    assert executor.terminated == ["request"]
    assert executor._merged_transfer_flush is None
    assert executor._response_channel.response_cv.notifies == 0


def test_a_waiter_sleeps_through_an_empty_batch_and_wakes_for_a_response():
    """1000 empty batches leave a waiter asleep; a response wakes it. Fail-before:
    each empty batch woke the waiter, which found nothing and slept again."""
    executor = _executor()
    channel = executor._response_channel
    empty_checks = []
    parked, checked_again = threading.Event(), threading.Event()

    def is_shutdown():
        # The waiter asks this each time it checks and finds no response.
        empty_checks.append(None)
        (checked_again if len(empty_checks) > 1 else parked).set()
        return False

    response = object()
    taken = []
    waiter = threading.Thread(
        target=lambda: taken.extend(channel.await_any(10, is_shutdown=is_shutdown))
    )
    waiter.start()
    assert parked.wait(timeout=5)
    with channel.response_cv:  # the waiter released the condition: it sleeps in wait()
        pass
    for _ in range(1000):
        executor._enqueue_responses([])
    checked_again.wait(timeout=0.2)  # a woken waiter checks again before the response arrives
    executor._enqueue_responses([(9, response)])
    waiter.join(timeout=5)
    assert taken == [response]
    assert len(empty_checks) == 1


def test_a_shutdown_request_wakes_a_waiter_while_the_loop_keeps_running():
    """The loop takes a shutdown request while an active request keeps it
    running and nothing is delivered. A waiter for that request's response
    learns of the shutdown at once, not at its own timeout or the loop's exit.
    Fail-before: only an empty response batch woke it."""
    executor = _executor()
    channel = executor._response_channel
    checked = threading.Event()
    raised = []

    def is_shutdown():
        checked.set()
        return executor.is_shutdown

    def waiter():
        try:
            channel.await_single(
                7,
                3.0,
                is_shutdown=is_shutdown,
                read_error=lambda: None,
                mark_error_delivered=lambda error: None,
            )
        except RuntimeError:
            raised.append(time.monotonic())

    thread = threading.Thread(target=waiter)
    thread.start()
    assert checked.wait(timeout=5)
    with channel.response_cv:  # the waiter released the condition: it sleeps in wait()
        pass
    start = time.monotonic()
    shutdown = SimpleNamespace(is_prefix_load_completion_request=False, is_shutdown_request=True)
    assert executor._handle_special_queue_items([shutdown]) == []
    thread.join(timeout=5)
    assert executor.is_shutdown
    assert raised and raised[0] - start < 1.0


def _encoder(rank=0):
    """A scheduled encoder executor as its _receive, _fail and _await_single read it, with a real response channel."""
    from tensorrt_llm._torch.pyexecutor.scheduled_encoder_executor import ScheduledEncoderExecutor

    class _EncoderStandIn(SimpleNamespace):
        execution_error = ScheduledEncoderExecutor.execution_error

    fetched = []
    executor = _EncoderStandIn(
        dist=SimpleNamespace(rank=rank, world_size=1),
        is_shutdown=False,
        _response_channel=ResponseChannel(),
        _waiting_queue=[],
        _hang_detector=SimpleNamespace(pause=contextlib.nullcontext),
        _request_queue=SimpleNamespace(
            get_from_request_queue=lambda timeout: fetched.pop(0) if fetched else [],
            enqueue_shutdown_request=lambda: None,
        ),
        _broadcaster=SimpleNamespace(broadcast=lambda items, prefer_cpu: items, sync_clock=False),
        _respond_with_errors=lambda rejected: None,
        _error_budget=SimpleNamespace(consume=lambda message: True),
        _publish=lambda responses, released, *, queued_items=(): None,
        fetched=fetched,
        _event_loop_error=None,
        _completion_error=None,
        _fatal_error=None,
        _event_loop_error_delivered=threading.Event(),
    )
    for name in ("_receive", "_fail", "_await_single", "_mark_loop_error_delivered"):
        setattr(executor, name, MethodType(getattr(ScheduledEncoderExecutor, name), executor))
    return executor


def _sleeping_waiter(executor):
    """A waiter in await_single for request 7, asleep on the condition; returns it and the times it raised."""
    channel = executor._response_channel
    checked = threading.Event()
    raised = []

    def is_shutdown():
        checked.set()
        return executor.is_shutdown

    def waiter():
        try:
            channel.await_single(
                7,
                3.0,
                is_shutdown=is_shutdown,
                read_error=lambda: None,
                mark_error_delivered=lambda error: None,
            )
        except RuntimeError:
            raised.append(time.monotonic())

    thread = threading.Thread(target=waiter)
    thread.start()
    assert checked.wait(timeout=5)
    with channel.response_cv:  # the waiter released the condition: it sleeps in wait()
        pass
    return thread, raised


def test_a_shutdown_request_wakes_an_encoder_waiter_before_the_loops_cleanup():
    """The encoder executor's loop takes a shutdown request while it still drains. A waiter for a
    response learns of the shutdown at once, not at its own timeout or the loop's cleanup.
    Fail-before: only the cleanup woke it."""
    executor = _encoder()
    thread, raised = _sleeping_waiter(executor)
    start = time.monotonic()
    executor.fetched.append([SimpleNamespace(is_shutdown_request=True)])
    executor._receive()
    thread.join(timeout=5)
    assert executor.is_shutdown
    assert raised and raised[0] - start < 1.0


@pytest.mark.parametrize("rank", [0, 1])
def test_a_fatal_error_wakes_an_encoder_waiter_before_the_loops_cleanup(monkeypatch, rank):
    """A fatal error shuts the encoder executor down. A waiter whose request was not in the failed
    batch learns of it at once, on every rank. Fail-before: only the cleanup woke it."""
    from tensorrt_llm._torch.pyexecutor import scheduled_encoder_executor

    monkeypatch.setattr(scheduled_encoder_executor, "drain_queued_items", lambda *queues: [])
    executor = _encoder(rank)
    thread, raised = _sleeping_waiter(executor)
    start = time.monotonic()
    executor._fail([], RuntimeError("the device was lost"))
    thread.join(timeout=5)
    assert executor.is_shutdown
    assert raised and raised[0] - start < 1.0


def _sleeping_executor_waiter(executor, wait):
    """A waiter in the executor's own wait for request 7, asleep on the condition; returns it and what it raised."""
    channel = executor._response_channel
    checked = threading.Event()
    raised = []
    await_single = channel.await_single

    def probing_await_single(*args, is_shutdown, **kwargs):
        def probe():
            checked.set()
            return is_shutdown()

        return await_single(*args, is_shutdown=probe, **kwargs)

    channel.await_single = probing_await_single

    def waiter():
        try:
            wait(7, 3.0)
        except RuntimeError as error:
            raised.append(str(error))

    thread = threading.Thread(target=waiter)
    thread.start()
    assert checked.wait(timeout=5)
    with channel.response_cv:  # the waiter released the condition: it sleeps in wait()
        pass
    return thread, raised


def _errors_at_each_wake(executor):
    """Record the executor's terminal error as each wake of its response waiters is sent."""
    condition = executor._response_channel.response_cv
    notify_all = condition.notify_all
    errors = []

    def record_then_notify_all():
        errors.append(executor.execution_error)
        notify_all()

    condition.notify_all = record_then_notify_all
    return errors


def test_a_device_failure_reaches_an_encoder_waiter_that_the_shutdown_wakes_first():
    """The completion thread records a device error and queues a shutdown request. The loop's wake
    reaches a waiter before the loop records that error; the waiter raises it, not a generic shutdown,
    and leaves the delivery mark clear, since the loop's crash has not been recorded yet.
    Fail-before: the waiter raised a generic shutdown, as it read only the loop's recorded error; once it
    read the device error, it also marked it delivered."""
    executor = _encoder()
    executor._completion_error = RuntimeError("the device was lost")
    thread, raised = _sleeping_executor_waiter(executor, executor._await_single)
    executor.fetched.append([SimpleNamespace(is_shutdown_request=True)])
    executor._receive()
    thread.join(timeout=5)
    assert raised == ["Event loop terminated with error: the device was lost"]
    assert not executor._event_loop_error_delivered.is_set()


def test_a_fatal_error_reaches_an_encoder_waiter_that_the_shutdown_wakes_first(monkeypatch):
    """A fatal error wakes the encoder executor's waiters before its error responses are published. A
    waiter whose response is not stored yet raises the fatal error, not a generic shutdown, and leaves
    the delivery mark clear: with several ranks the loop raises next, and its rank-crash kill must fire.
    Fail-before: the waiter raised a generic shutdown, as it read only the loop's recorded error; once it
    read the fatal error, it also marked it delivered."""
    from tensorrt_llm._torch.pyexecutor import scheduled_encoder_executor

    monkeypatch.setattr(scheduled_encoder_executor, "drain_queued_items", lambda *queues: [])
    executor = _encoder()
    thread, raised = _sleeping_executor_waiter(executor, executor._await_single)
    errors_at_wake = _errors_at_each_wake(executor)
    executor._fail([], RuntimeError("the device was lost"))
    thread.join(timeout=5)
    assert raised == ["Event loop terminated with error: the device was lost"]
    assert errors_at_wake == [executor._fatal_error]  # the wake came after the error was recorded
    assert not executor._event_loop_error_delivered.is_set()


def test_an_encoder_waiter_marks_the_loops_recorded_error_delivered():
    """The loop recorded its crash before the wake. The waiter raises that error and marks it
    delivered, which lets the rank-crash kill stand down."""
    executor = _encoder()
    executor._completion_error = RuntimeError("the device was lost")
    executor._event_loop_error = RuntimeError("A forward failed on the device: the device was lost")
    thread, raised = _sleeping_executor_waiter(executor, executor._await_single)
    # The wake the loop's cleanup makes after it records the crash.
    with executor._response_channel.response_cv:
        executor.is_shutdown = True
        executor._response_channel.response_cv.notify_all()
    thread.join(timeout=5)
    assert raised == [
        "Event loop terminated with error: A forward failed on the device: the device was lost"
    ]
    assert executor._event_loop_error_delivered.is_set()


def test_a_fatal_error_reaches_a_waiter_that_the_shutdown_wakes_first(monkeypatch):
    """A fatal error wakes the response waiters before its error responses are published. A waiter
    whose response is not stored yet raises the fatal error, not a generic shutdown, and leaves the
    delivery mark clear: a crash after a fatal error is what the rank-crash kill exists for. The test
    holds the error responses until the waiter has raised, so only _handle_errors' own wake can reach
    it, and it checks that each wake comes after the fatal error is recorded.
    Fail-before: the waiter raised a generic shutdown, as it read only the loop's recorded error; once it
    read the fatal error, it also marked it delivered."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "drain_queued_items", lambda *queues: [])
    executor = _executor()
    request = SimpleNamespace(py_request_id=7, py_client_id=None)
    executor.active_requests = [request]
    thread, raised = _sleeping_executor_waiter(executor, executor._await_single_response)
    errors_at_wake = _errors_at_each_wake(executor)
    enqueue_responses = executor._enqueue_responses
    published, raised_first = [], []

    def enqueue_once_the_waiter_raised(responses):
        assert executor.terminated == []
        thread.join(timeout=2)
        raised_first.extend(raised)
        published.extend(request_id for request_id, _ in responses)
        enqueue_responses(responses)

    executor._enqueue_responses = enqueue_once_the_waiter_raised
    executor._handle_errors("the device was lost")
    thread.join(timeout=5)
    assert raised_first == ["Event loop terminated with error: Fatal error: the device was lost"]
    assert published == [7]
    assert executor.terminated == [request]
    # _handle_errors' own wake, then the one that publishes the error response.
    assert errors_at_wake == [executor._fatal_error] * 2
    assert not executor._event_loop_error_delivered.is_set()


def test_a_coordinator_fatal_error_wakes_a_waiter_before_the_error_path_runs():
    """The disaggregated coordinator's fatal error (PyExecutorEffects.fail_fatal) shuts the executor
    down as every other shutdown does: it wakes the response waiters itself, after it records the fatal
    error. The test holds the error path until the waiter has raised, so only that wake can reach it.
    Fail-before: fail_fatal set is_shutdown without a wake, so the waiter slept until _handle_errors woke it."""
    executor = _executor()
    thread, raised = _sleeping_executor_waiter(executor, executor._await_single_response)
    errors_at_wake = _errors_at_each_wake(executor)
    raised_first = []

    def handle_errors(*_args, **_kwargs):
        thread.join(timeout=2)
        raised_first.extend(raised)

    executor._handle_errors = handle_errors
    PyExecutorEffects(executor).fail_fatal("the device was lost")
    thread.join(timeout=5)
    assert raised_first == ["Event loop terminated with error: Fatal error: the device was lost"]
    assert errors_at_wake == [executor._fatal_error]
    assert not executor._event_loop_error_delivered.is_set()


def test_a_waiter_marks_the_loops_recorded_error_delivered():
    """The loop recorded its crash, after a fatal error, before the wake. The waiter raises the
    loop's error and marks it delivered, which lets the rank-crash kill stand down."""
    executor = _executor()
    thread, raised = _sleeping_executor_waiter(executor, executor._await_single_response)
    executor._fatal_error = RuntimeError("Fatal error: the device was lost")
    executor._event_loop_error = RuntimeError("the loop crashed")
    # The wake the loop's cleanup makes after it records the crash.
    with executor._response_channel.response_cv:
        executor.is_shutdown = True
        executor._response_channel.response_cv.notify_all()
    thread.join(timeout=5)
    assert raised == ["Event loop terminated with error: the loop crashed"]
    assert executor._event_loop_error_delivered.is_set()


def test_a_crash_recorded_after_a_waiter_reads_the_fatal_error_leaves_the_mark_clear():
    """The loop records its crash, outside the response condition, between a woken waiter's read of the fatal error
    and its mark. The waiter raises the fatal error it read and leaves the mark clear, so the rank-crash kill still
    fires for the crash. Fail-before: the mark checked only that some loop error was recorded."""
    executor = _executor()
    executor._fatal_error = RuntimeError("Fatal error: the device was lost")

    def read_error():
        error = executor.execution_error
        executor._event_loop_error = RuntimeError("the loop crashed")
        return error

    with pytest.raises(RuntimeError, match="Fatal error: the device was lost"):
        executor._response_channel.await_single(
            7,
            0,
            is_shutdown=lambda: True,
            read_error=read_error,
            mark_error_delivered=executor._mark_loop_error_delivered,
        )
    assert not executor._event_loop_error_delivered.is_set()


def test_a_crash_recorded_after_an_encoder_waiter_reads_its_error_leaves_the_mark_clear():
    """As above for the encoder executor: a device error read by a woken waiter, then the loop's crash recorded before
    the mark. The waiter raises the device error and leaves the mark clear.
    Fail-before: the mark checked only that some loop error was recorded."""
    executor = _encoder()
    executor._completion_error = RuntimeError("the device was lost")

    def read_error():
        error = executor.execution_error
        executor._event_loop_error = RuntimeError(
            "A forward failed on the device: the device was lost"
        )
        return error

    with pytest.raises(RuntimeError, match="with error: the device was lost"):
        executor._response_channel.await_single(
            7,
            0,
            is_shutdown=lambda: True,
            read_error=read_error,
            mark_error_delivered=executor._mark_loop_error_delivered,
        )
    assert not executor._event_loop_error_delivered.is_set()
