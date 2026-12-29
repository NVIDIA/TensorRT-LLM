# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import request_delivery
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import RankZeroIOGate, ResponseChannel
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest
from tensorrt_llm._torch.pyexecutor.scheduled_encoder_executor import ScheduledEncoderExecutor
from tensorrt_llm.bindings.executor import Request, SamplingConfig

pytestmark = pytest.mark.cpu_only


def _response(request_id: int, client_id: int | None = None) -> LlmResponse:
    return LlmResponse(request_id=request_id, error_msg="done", client_id=client_id)


class _WaitQueue:
    def __init__(self):
        self.received = []
        self.put_response = SimpleNamespace(
            remote=lambda client_id, response: self.received.append((client_id, response))
        )


def _await_single(channel, request_id, timeout, *, shutdown=False, error=None, delivered=None):
    return channel.await_single(
        request_id,
        timeout,
        is_shutdown=lambda: shutdown,
        read_error=lambda: error,
        mark_error_delivered=lambda raised: (delivered or threading.Event()).set(),
    )


def test_await_any_takes_every_response_once():
    channel = ResponseChannel()
    first, second, third = _response(1), _response(1), _response(2)
    channel.publish([(1, first), (2, third)])
    channel.publish([(1, second)])

    assert channel.await_any(0.01, is_shutdown=lambda: False) == [first, second, third]
    assert channel.await_any(0.01, is_shutdown=lambda: False) == []


def test_await_any_returns_empty_on_shutdown_without_waiting_for_timeout():
    channel = ResponseChannel()
    assert channel.await_any(None, is_shutdown=lambda: True) == []


def test_await_single_takes_only_its_own_responses():
    channel = ResponseChannel()
    mine, other = _response(1), _response(2)
    channel.publish([(1, mine), (2, other)])

    assert _await_single(channel, 1, 0.01) == [mine]
    assert _await_single(channel, 1, 0.01) == []
    assert channel.await_any(0.01, is_shutdown=lambda: False) == [other]


def test_await_single_wakes_when_a_response_is_published():
    channel = ResponseChannel()
    response = _response(5)
    publisher = threading.Timer(0.05, channel.publish, args=([(5, response)],))
    publisher.start()
    try:
        assert _await_single(channel, 5, 5.0) == [response]
    finally:
        publisher.join()


def test_await_single_returns_pending_response_after_shutdown():
    channel = ResponseChannel()
    response = _response(3)
    channel.publish([(3, response)])
    delivered = threading.Event()

    assert _await_single(
        channel, 3, 0.01, shutdown=True, error=ValueError("x"), delivered=delivered
    ) == [response]
    assert not delivered.is_set()


def test_await_single_raises_original_error_on_shutdown_and_marks_it_delivered():
    channel = ResponseChannel()
    error = ValueError("loop crashed")
    delivered = threading.Event()

    with pytest.raises(RuntimeError, match="Event loop terminated") as raised:
        _await_single(channel, 3, None, shutdown=True, error=error, delivered=delivered)

    assert raised.value.__cause__ is error
    assert delivered.is_set()


def test_await_single_raises_on_clean_shutdown_without_marking_delivery():
    channel = ResponseChannel()
    delivered = threading.Event()

    with pytest.raises(RuntimeError, match="shut down before a response"):
        _await_single(channel, 3, None, shutdown=True, delivered=delivered)

    assert not delivered.is_set()


def _request(
    client_id: int,
    disagg_request_id: int | None = None,
    num_return_sequences: int = 1,
) -> ExecutorRequest:
    request_kwargs = {}
    if disagg_request_id is not None:
        request_kwargs["disagg_request_id"] = disagg_request_id
    if num_return_sequences != 1:
        request_kwargs["sampling_config"] = SamplingConfig(
            num_return_sequences=num_return_sequences
        )
    return ExecutorRequest.adapt(
        Request(input_token_ids=[1], max_tokens=1, client_id=client_id, **request_kwargs)
    )


@pytest.mark.parametrize("executor_type", [ScheduledEncoderExecutor, PyExecutor])
def test_forwards_rejection_before_enqueue_returns(
    monkeypatch: pytest.MonkeyPatch,
    executor_type: type[ScheduledEncoderExecutor] | type[PyExecutor],
) -> None:
    executor = object.__new__(executor_type)
    channel = executor._response_channel = ResponseChannel()
    requests = ExecutorRequestQueue(Mock(), 1, False, 0)
    if isinstance(executor, ScheduledEncoderExecutor):
        executor._request_queue = requests
    else:
        executor.executor_request_queue = requests
    wait_queue = _WaitQueue()
    put = requests.request_queue.put
    publish = channel.publish
    published = threading.Event()

    def record_publish(responses: list[tuple[int, LlmResponse]]) -> None:
        publish(responses)
        published.set()

    monkeypatch.setattr(channel, "publish", record_publish)

    def reject_queued(queued: RequestQueueItem) -> None:
        if isinstance(executor, ScheduledEncoderExecutor):
            executor._respond_with_errors([(queued, "rejected")])
        else:
            assert queued.request is not None
            response = LlmResponse(
                request_id=queued.id, error_msg="rejected", client_id=queued.request.client_id
            )
            channel.publish([(queued.id, response)])
            channel.release(queued.id)

    # The consumer may publish before put returns, then retire after the enqueue lock opens.
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = []

        def reject_immediately(item: RequestQueueItem) -> None:
            put(item)
            queued = requests.request_queue.get_nowait()
            futures.append(pool.submit(reject_queued, queued))
            assert published.wait(timeout=5)

        monkeypatch.setattr(requests.request_queue, "put", reject_immediately)
        request_id = executor.enqueue_request(_request(70), result_wait_queue=wait_queue)
        for future in futures:
            future.result(timeout=5)

    (response,) = _await_single(channel, request_id, timeout=0)
    assert response.error_msg == "rejected"
    assert wait_queue.received == [(70, response)]
    assert not channel.result_wait_queues


def test_enqueue_does_not_wait_for_response_delivery() -> None:
    executor = object.__new__(PyExecutor)
    channel = executor._response_channel = ResponseChannel()
    requests = executor.executor_request_queue = ExecutorRequestQueue(Mock(), 1, False, 0)
    wait_queue = _WaitQueue()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with channel.response_cv:
            future = pool.submit(
                executor.enqueue_request, _request(70), result_wait_queue=wait_queue
            )
            request_id = future.result(timeout=5)

    assert requests.request_queue.get_nowait().id == request_id
    assert channel.result_wait_queues == {request_id: wait_queue}


def test_partial_batch_keeps_only_the_queued_waiter(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = object.__new__(PyExecutor)
    channel = executor._response_channel = ResponseChannel()
    requests = executor.executor_request_queue = ExecutorRequestQueue(Mock(), 2, False, 0)
    wait_queue = _WaitQueue()
    pending = requests.request_queue = queue.Queue(maxsize=1)
    put = pending.put
    attempted: list[RequestQueueItem] = []

    def put_nonblocking(item: RequestQueueItem) -> None:
        attempted.append(item)
        put(item, block=False)

    monkeypatch.setattr(pending, "put", put_nonblocking)
    with pytest.raises(queue.Full):
        executor.enqueue_requests(
            [
                _request(70, disagg_request_id=70),
                _request(80, disagg_request_id=80, num_return_sequences=2),
                _request(90, disagg_request_id=90),
            ],
            result_wait_queue=wait_queue,
        )

    assert [item.id for item in attempted] == [70, 80]
    (child_id,) = attempted[1].child_req_ids or ()
    first = pending.get_nowait()
    assert first.id == 70
    assert channel.result_wait_queues == {first.id: wait_queue}
    response = _response(first.id, client_id=70)
    channel.publish([(first.id, response)])
    assert wait_queue.received == [(70, response)]
    with pytest.raises(ValueError, match="already in use"):
        requests.enqueue_request(_request(70, disagg_request_id=70))
    for request_id in (80, child_id, 90):
        assert (
            requests.enqueue_request(_request(request_id, disagg_request_id=request_id))
            == request_id
        )
        assert pending.get_nowait().id == request_id
        requests.release_request_id(request_id)


def test_registered_wait_queue_receives_responses_until_released():
    channel = ResponseChannel()
    wait_queue = _WaitQueue()
    channel.register([7, 8], wait_queue)

    first = _response(7, client_id=70)
    channel.publish([(7, first)])
    channel.release(7)
    channel.publish([(7, _response(7, client_id=70)), (9, _response(9, client_id=90))])

    assert wait_queue.received == [(70, first)]


def test_a_routed_response_reaches_its_queue_after_the_request_is_released():
    channel = ResponseChannel()
    wait_queue = _WaitQueue()
    channel.register([7], wait_queue)
    staged = _response(7, client_id=70)

    routed = channel.route([(7, staged)])
    channel.release(7)
    channel.deliver(routed)

    assert wait_queue.received == [(70, staged)]
    assert _await_single(channel, 7, timeout=0) == [staged]


def test_a_registered_queue_gets_no_token_after_its_groups_error():
    channel = ResponseChannel()
    wait_queue = _WaitQueue()
    channel.register([1], wait_queue)
    error = LlmResponse(request_id=1, error_msg="x", client_id=10, ends_sequence_group=True)
    # A sibling can already have a routed token and never reach retirement.
    token = LlmResponse(request_id=1, client_id=10)
    late = channel.route([(2, token)])
    assert late[0][2] is wait_queue
    routed = channel.route([(1, error)])
    assert 1 not in channel.result_wait_queues

    channel.deliver(routed)
    assert _await_single(channel, 1, timeout=0) == [error]
    channel.deliver(late)
    channel.publish([(2, token)])

    assert _await_single(channel, 1, timeout=0) == []
    assert wait_queue.received == [(10, error)]


def test_a_repeated_error_keeps_its_ended_key_past_eviction(monkeypatch):
    monkeypatch.setattr(request_delivery, "_MAX_ENDED_KEYS", 2)
    channel = ResponseChannel()
    ends = [
        LlmResponse(request_id=k, error_msg="x", ends_sequence_group=True) for k in (1, 2, 1, 3)
    ]
    channel.publish([(r.request_id, r) for r in ends])
    channel.await_any(0, is_shutdown=lambda: False)

    channel.publish([(key, LlmResponse(request_id=key)) for key in (1, 2)])

    assert [r.request_id for r in channel.await_any(0, is_shutdown=lambda: False)] == [2]


def test_a_single_sequence_error_does_not_end_its_key():
    """A retry reusing the request id, with the default client id, still delivers."""
    channel = ResponseChannel()
    channel.publish([(1, _response(1, client_id=1)), (1, LlmResponse(request_id=1, client_id=1))])
    assert len(channel.await_any(0, is_shutdown=lambda: False)) == 2


def test_ordered_postproc_rejects_single_request_waits() -> None:
    channel = ResponseChannel()
    channel.ordered_postproc = True
    with pytest.raises(RuntimeError, match="await_any"):
        _await_single(channel, 1, timeout=0)


@pytest.mark.parametrize("timeout_ms", [1, 30])
def test_gate_wait_uses_remaining_deadline(
    monkeypatch: pytest.MonkeyPatch, timeout_ms: int
) -> None:
    now = 0.0
    monkeypatch.setattr(request_delivery, "time", SimpleNamespace(monotonic=lambda: now))
    gate = RankZeroIOGate(timeout_ms)
    waits: list[float] = []
    monkeypatch.setattr(gate._condition, "wait", waits.append)

    gate.defer()
    now = 0.00025
    gate.wait()
    assert waits == [pytest.approx(timeout_ms / 1000 - now)]

    waits.clear()
    now = timeout_ms / 1000
    gate.wait()
    assert not waits


def test_gate_deadline_without_notification() -> None:
    gate = RankZeroIOGate(1)
    gate.defer()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            pool.submit(gate.wait).result(timeout=1)
        finally:
            gate.resume(shutdown=True)
