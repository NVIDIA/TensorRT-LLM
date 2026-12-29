# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import gc
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from queue import Queue
from threading import Barrier, Event, RLock
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.rpc_worker_mixin import RpcWorkerMixin
from tensorrt_llm.executor.utils import ErrorResponse, RequestError, RequestRejectedError
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("send_fails", [False, True])
def test_proxy_registers_result_before_immediate_response(send_fails: bool) -> None:
    """Retain immediate rejection responses and clean up failed sends.

    Args:
        send_fails: Whether the RPC send fails instead of returning an error reply.
    """
    proxy = object.__new__(GenerationExecutorRpcProxy)
    proxy._results = {}
    proxy._rpc_results_lock = RLock()
    proxy.doing_shutdown = False
    proxy.rpc_client = MagicMock()
    proxy._get_next_client_id = MagicMock(return_value=17)
    proxy._get_logprob_params = MagicMock(return_value=None)
    proxy._handle_background_error = None
    rejection = ErrorResponse(17, "request rejected", 17)

    def dispatch(*, need_response: bool) -> None:
        """Exercise the real response handler before submit returns."""
        assert not need_response
        if send_fails:
            raise RuntimeError("send failed")
        proxy.handle_responses([rejection])

    proxy.rpc_client.submit.return_value.remote.side_effect = dispatch
    request = GenerationRequest([1], SamplingParams(max_tokens=1))
    if send_fails:
        with pytest.raises(RuntimeError, match="send failed"):
            proxy.submit(request)
    else:
        result = proxy.submit(request)
        assert result.queue.get_nowait() == rejection
    assert not proxy._results


class _WorkerBaseStub:
    await_responses_hook: Callable[[], None] | None
    submit = BaseWorker.submit
    proxy_holds_results = False  # an RPC worker keeps every request's result

    def start(self) -> None:
        pass

    def _handle_background_error(self) -> None:
        pass

    def _get_logprob_params(self, request: GenerationRequest) -> None:
        return None

    def _enqueue_request(self, request: GenerationRequest) -> int:
        return request.id + 100

    def set_postproc_queues(self, queues, coexist_with_result_queue: bool) -> None:
        pass

    def await_responses(self, timeout):
        self.await_responses_timeout = timeout
        responses = self.engine_responses
        self.engine_responses = []
        if self.await_responses_hook is not None:
            self.await_responses_hook()
        return responses


class _RpcWorkerStub(RpcWorkerMixin, _WorkerBaseStub):
    postproc_config: SimpleNamespace
    _streaming_clients = None
    _pop_result = BaseWorker._pop_result

    def __init__(self, engine_responses):
        self.engine_responses = engine_responses
        self.await_responses_hook = None
        self.engine = SimpleNamespace(
            shutdown_event=Event(),
            execution_error=None,
            _event_loop_error_delivered=Event(),
        )
        self._results: dict[int, object] = {}
        self._client_id_to_request_id: dict[int, int] = {}
        self._results_lock = RLock()
        self.rank = 0
        self._fetch_timeout = 0.1
        self._response_queue = Queue()
        self._error_queue = Queue()
        self.shutdown_event = Event()
        self.enable_postprocess_parallel = False
        self._await_response_helper = AwaitResponseHelper(self)
        self._await_response_helper.responses_handler = self._responses_handler
        self.handler_responses = None

    def _register_pending_request(self, client_id: int, request_id: int) -> None:
        self._results[client_id] = object()
        self._client_id_to_request_id[client_id] = request_id

    def _crash_engine(self, message: str) -> None:
        self.engine.execution_error = RuntimeError(message)
        self.engine.shutdown_event.set()

    def _responses_handler(self, responses):
        self.handler_responses = responses
        if responses:
            self._response_queue.put(responses)


class _FakeIpcQueue:
    def __init__(self, *args, **kwargs) -> None:
        self.address = "unused"

    def setup_lazily(self) -> None:
        pass

    def get(self, timeout: float | None = None) -> None:
        # The shutdown sentinel: the collector thread exits at once.
        return None

    def close(self) -> None:
        pass


class _FakeProcessPool:
    def __init__(self, max_workers: int) -> None:
        pass

    def submit(self, *args) -> Future:
        return Future()

    def shutdown(self, wait: bool = True) -> None:
        pass


def _start_postproc_workers(
    worker: _RpcWorkerStub, monkeypatch: pytest.MonkeyPatch, num: int = 2
) -> list[Future]:
    monkeypatch.setattr("tensorrt_llm.executor.ipc.IpcQueue", _FakeIpcQueue)
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _FakeProcessPool)
    worker.postproc_config = SimpleNamespace(
        num_postprocess_workers=num, postprocess_tokenizer_dir=None, post_processor_hook=None
    )
    worker._postproc_collector_stop = Event()
    worker._postproc_futures = []
    worker.init_postproc_workers()
    worker._postproc_collector_thread.join(timeout=5)
    return worker._postproc_futures


def _request(client_id: int) -> GenerationRequest:
    return GenerationRequest([1, 2, 3], SamplingParams(max_tokens=1)).set_id(client_id)


@pytest.mark.parametrize(
    "engine_responses, expected_engine_responses",
    [
        (["first-response", "second-response"], ["first-response", "second-response"]),
        (
            [None, "first-response", None, "second-response", None],
            ["first-response", "second-response"],
        ),
        ([None, None], []),
        ([], []),
    ],
    ids=["normal", "mixed-none", "all-none", "empty"],
)
def test_fetch_responses_dispatches_engine_responses_and_submission_errors(
    engine_responses, expected_engine_responses
):
    worker = _RpcWorkerStub(engine_responses)
    original_responses = list(engine_responses)
    submission_error = ErrorResponse(client_id=1, error_msg="submit failed", request_id=2)
    worker._await_response_helper.temp_error_responses.put(submission_error)

    responses = worker.fetch_responses(timeout=0.25)

    assert worker.await_responses_timeout == 0.25
    expected = [*expected_engine_responses, submission_error]
    assert worker.handler_responses == expected
    assert responses == expected
    assert responses[-1] is submission_error
    assert engine_responses == original_responses
    assert worker._await_response_helper.temp_error_responses.empty()


def test_concurrent_drains_share_one_batch() -> None:
    worker = RpcWorkerMixin()
    worker._response_queue = queue = Queue()
    queue.put([1])
    size = queue.qsize
    readers = Barrier(2)

    def snapshot() -> int:
        count = size()
        readers.wait(timeout=5)
        return count

    with patch.object(queue, "qsize", snapshot), ThreadPoolExecutor(2) as pool:
        drains = [pool.submit(worker._drain_response_queue) for _ in range(2)]
        try:
            assert sorted(future.result(timeout=5) for future in drains) == [[], [1]]
        finally:
            queue.put([])  # Release a blocked reader on regression.


def test_fatal_submit_waits_for_rejection_and_ends_response_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.rpc_worker import RpcWorker

    worker = RpcWorker()
    worker.rank = 0
    worker._rpc_shutdown_state = "running"
    worker.engine = engine = MagicMock()
    monkeypatch.setattr(BaseWorker, "_enqueue_request", lambda *args, enqueue_guard=None: 42)
    publishing, closing = Event(), Event()
    errors = worker._await_response_helper.temp_error_responses
    put = errors.put
    wait_for = worker._engine_condition.wait_for

    def publish(error: ErrorResponse) -> None:
        publishing.set()
        assert closing.wait(5)
        put(error)

    def wait_for_calls(predicate: Callable[[], bool]) -> None:
        assert not predicate()
        closing.set()
        assert wait_for(predicate, timeout=5)

    monkeypatch.setattr(errors, "put", publish)
    monkeypatch.setattr(worker._engine_condition, "wait_for", wait_for_calls)
    worker._error_queue.put(RequestError("rejected"))
    with ThreadPoolExecutor(1) as pool:
        rejected = pool.submit(worker.submit, _request(1))
        try:
            assert publishing.wait(5)
            worker._error_queue.put(RuntimeError("postproc crashed"))
            with pytest.raises(RuntimeError, match="postproc crashed"):
                worker.submit(_request(2))
            engine.shutdown.assert_called_once_with()
        finally:
            closing.set()
        assert rejected.result(timeout=5) is None

    async def consume() -> None:
        stream = worker.fetch_responses_loop_async()
        assert await stream.__anext__() == [ErrorResponse(1, "rejected", 1)]
        with pytest.raises(RuntimeError, match="postproc crashed"):
            await stream.__anext__()

    asyncio.run(asyncio.wait_for(consume(), timeout=5))
    assert not worker._results and not worker._client_id_to_request_id
    worker.shutdown()
    assert worker.shutdown_event.is_set()


def test_long_poll_leaves_finals_and_rejections_for_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import rpc_worker

    worker = rpc_worker.RpcWorker()
    worker.rank = 0
    worker._rpc_collective_shutdown = True
    worker._rpc_shutdown_state = "running"
    worker._results = {1: None}
    monkeypatch.setattr(worker, "_pop_result", worker._results.pop)
    stopped, polling, closing = Event(), Event(), Event()
    crash = TimeoutError("engine failure")
    engine = worker.engine = MagicMock(
        shutdown_all_ranks=True, shutdown_event=stopped, execution_error=crash
    )
    rejection = ErrorResponse(2, "rejected", 2)

    def poll(timeout: timedelta) -> list[str | None]:
        if timeout.total_seconds() == 0:
            assert stopped.is_set()
            return ["final"]
        polling.set()
        assert timeout.total_seconds() <= worker.DEFAULT_FETCH_TIMEOUT
        assert closing.wait(5)
        return ["late", None]

    def dispatch(batch: list) -> None:
        worker._response_queue.put([*batch, rejection])

    engine.await_responses.side_effect = poll
    worker._await_response_helper = MagicMock()
    worker._await_response_helper.responses_handler.side_effect = worker._response_queue.put
    process = worker._await_response_helper.process_and_handle_responses
    process.side_effect = dispatch
    wait_for = worker._engine_condition.wait_for

    def wait_for_calls(predicate: Callable[[], bool]) -> None:
        closing.set()
        assert wait_for(predicate, timeout=5)

    monkeypatch.setattr(worker._engine_condition, "wait_for", wait_for_calls)
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: SimpleNamespace(allgather=lambda x: [x]))
    monkeypatch.setattr(
        BaseWorker, "shutdown", MagicMock(side_effect=RuntimeError("early failure"))
    )
    with ThreadPoolExecutor(1) as pool:
        fetch = pool.submit(worker.fetch_responses, timeout=600)
        assert polling.wait(5)
        with pytest.raises(rpc_worker.RpcCleanupError, match="early failure"):
            worker.shutdown()
        assert fetch.result(timeout=5) == []
    assert worker.fetch_responses(timeout=600) == []
    process.assert_not_called()

    async def consume() -> None:
        stream = worker.fetch_responses_loop_async()
        stopped.set()
        assert await stream.__anext__() == ["late", "final", rejection]
        with pytest.raises(TimeoutError) as raised:
            await stream.__anext__()
        assert raised.value is crash

    asyncio.run(asyncio.wait_for(consume(), timeout=5))
    assert engine.await_responses.call_count == 2
    process.assert_called_once_with(["final"])
    assert not worker._results


def test_fetch_responses_fails_pending_and_late_requests_after_loop_crash() -> None:
    worker = _RpcWorkerStub([])
    worker._crash_engine("loop crashed")
    worker._register_pending_request(1, 11)
    worker._register_pending_request(2, 12)

    assert worker.fetch_responses() == [
        ErrorResponse(1, "Event loop terminated with error: loop crashed", -1),
        ErrorResponse(2, "Event loop terminated with error: loop crashed", -1),
    ]
    assert not worker._results
    assert not worker._client_id_to_request_id
    assert not worker.engine._event_loop_error_delivered.is_set()
    assert worker.fetch_responses() == []

    worker.submit(_request(3))

    assert worker.fetch_responses() == [
        ErrorResponse(3, "Event loop terminated with error: loop crashed", -1),
    ]
    assert not worker._results


def test_fetch_responses_dispatches_flushed_final_response_before_crash_errors() -> None:
    worker = _RpcWorkerStub([])
    worker.engine.execution_error = RuntimeError("loop crashed")
    worker._register_pending_request(1, 11)
    worker._register_pending_request(2, 12)
    final_response = SimpleNamespace(client_id=1)

    def finish_cleanup() -> None:
        worker.engine_responses = [final_response]
        worker.engine.shutdown_event.set()
        worker.await_responses_hook = None

    def dispatch_final_responses(responses: list[SimpleNamespace]) -> None:
        worker._responses_handler(responses)
        for response in responses:
            worker._pop_result(response.client_id)

    worker.await_responses_hook = finish_cleanup
    worker._await_response_helper.responses_handler = dispatch_final_responses

    assert worker.fetch_responses() == []
    assert worker.fetch_responses() == [
        final_response,
        ErrorResponse(2, "Event loop terminated with error: loop crashed", -1),
    ]


@pytest.mark.parametrize(
    "reason", ["PyExecutor has already been shutdown.", "Cannot enqueue while parking"]
)
def test_submit_rejection_reaches_client_on_response_stream(
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    worker = _RpcWorkerStub([])

    def reject(submitted: GenerationRequest) -> int:
        raise RequestError(reason)

    monkeypatch.setattr(worker, "_enqueue_request", reject)

    assert worker.submit(_request(3)) is None
    assert worker.fetch_responses() == [
        ErrorResponse(3, reason, 3),
    ]
    assert not worker._results
    assert not worker._client_id_to_request_id


def test_submit_rejection_raises_without_response_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    worker._response_queue = None

    def reject(submitted: GenerationRequest) -> int:
        raise RequestError("Failed to load LoRA adapter")

    monkeypatch.setattr(worker, "_enqueue_request", reject)

    with pytest.raises(RequestError, match="Failed to load LoRA adapter"):
        worker.submit(_request(3))
    assert worker._await_response_helper.temp_error_responses.empty()


def test_postproc_failure_fails_pending_requests_on_its_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    futures = _start_postproc_workers(worker, monkeypatch)
    worker._register_pending_request(1, 11)
    worker._register_pending_request(2, 12)

    futures[1].set_exception(RuntimeError("postproc crashed"))

    assert worker.fetch_responses() == [
        ErrorResponse(1, "PostprocWorker process died: postproc crashed", -1),
    ]
    assert list(worker._results) == [2]
    assert worker._error_queue.empty()


def test_postproc_failure_without_pending_requests_on_its_shard_reports_background_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    futures = _start_postproc_workers(worker, monkeypatch)
    worker._register_pending_request(2, 12)
    error = RuntimeError("postproc crashed")

    futures[1].set_exception(error)

    assert worker._error_queue.get_nowait() is error
    assert list(worker._results) == [2]
    assert worker.fetch_responses() == []


def test_postproc_failure_does_not_report_request_retired_by_loop_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    futures = _start_postproc_workers(worker, monkeypatch)
    worker._register_pending_request(1, 11)
    worker._crash_engine("loop crashed")
    assert worker.fetch_responses() == [
        ErrorResponse(1, "Event loop terminated with error: loop crashed", -1),
    ]

    futures[1].set_exception(RuntimeError("postproc crashed"))

    assert worker.fetch_responses() == []
    assert worker._error_queue.empty()


class _ClientIdThatActsDuringShardScan(int):
    during_scan: Callable[[], None]

    def __mod__(self, other: int) -> int:
        # Stands in for an RPC thread changing _results while the callback picks shards.
        self.during_scan()
        return int(self) % other


def test_postproc_failure_tolerates_submission_during_shard_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    futures = _start_postproc_workers(worker, monkeypatch)
    client_id = _ClientIdThatActsDuringShardScan(1)
    client_id.during_scan = lambda: worker._results.setdefault(99, object())
    worker._register_pending_request(client_id, 11)

    futures[1].set_exception(RuntimeError("postproc crashed"))

    assert worker.fetch_responses() == [
        ErrorResponse(1, "PostprocWorker process died: postproc crashed", -1),
    ]
    assert list(worker._results) == [99]


def test_postproc_failure_skips_request_rolled_back_during_shard_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    futures = _start_postproc_workers(worker, monkeypatch)
    client_id = _ClientIdThatActsDuringShardScan(1)
    # submit answers its own rejected request on the stream after this rollback.
    client_id.during_scan = lambda: worker._results.pop(3, None)
    worker._register_pending_request(client_id, 11)
    worker._register_pending_request(3, 13)

    futures[1].set_exception(RuntimeError("postproc crashed"))

    assert worker.fetch_responses() == [
        ErrorResponse(1, "PostprocWorker process died: postproc crashed", -1),
    ]


def test_postproc_failure_claim_excludes_concurrent_retirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RpcWorkerStub([])
    futures = _start_postproc_workers(worker, monkeypatch)
    worker._register_pending_request(1, 11)
    pop_result = worker._pop_result
    retired_elsewhere = []

    def try_retiring(client_id: int) -> None:
        # Non-blocking, as a blocking acquire would wait for this test's own claim.
        if worker._results_lock.acquire(blocking=False):
            try:
                retired_elsewhere.append(pop_result(client_id))
            finally:
                worker._results_lock.release()

    with ThreadPoolExecutor(max_workers=1) as other_thread:

        def pop_after_concurrent_attempt(client_id: int) -> object | None:
            other_thread.submit(try_retiring, client_id).result(timeout=5)
            return pop_result(client_id)

        monkeypatch.setattr(worker, "_pop_result", pop_after_concurrent_attempt)
        futures[1].set_exception(RuntimeError("postproc crashed"))

    assert retired_elsewhere == []
    assert worker.fetch_responses() == [
        ErrorResponse(1, "PostprocWorker process died: postproc crashed", -1),
    ]
    assert not worker._results
    assert not worker._client_id_to_request_id


def _transport_worker(transport: str) -> GenerationExecutorWorker:
    """Set up the real submit MRO without starting an engine or a response thread."""
    worker = object.__new__(GenerationExecutorWorker)
    worker.doing_shutdown = True  # No engine or threads for the finalizer to shut down.
    if transport == "rpc":
        worker.postproc_queues = None
        worker.frontend_result_queues = None
        worker.init_rpc_worker(0, "ipc://unused", b"test")
        worker._await_response_helper = SimpleNamespace(temp_error_responses=Queue())
    elif transport == "ipc-stats-rpc":
        worker.rpc_server = object()
    return worker


@pytest.mark.parametrize("transport", ["ipc", "ipc-stats-rpc", "rpc"])
@pytest.mark.parametrize("error_type", [RequestError, RequestRejectedError, RuntimeError])
def test_submit_rejection_preserves_transport_error_route(
    transport: str, error_type: type[Exception]
) -> None:
    worker = _transport_worker(transport)
    request = _request(17)
    error = error_type("request rejected")
    stream_rejection = transport == "rpc" and isinstance(error, RequestError)
    with (
        patch.object(BaseWorker, "submit", side_effect=error) as submit,
        patch("tensorrt_llm.executor.rpc_worker_mixin.logger") as logger,
    ):
        if stream_rejection:
            assert worker.submit(request) is None
        else:
            with pytest.raises(error_type, match="request rejected") as caught:
                worker.submit(request)
            assert caught.value is error
    submit.assert_called_once_with(request)
    if transport == "rpc":
        errors = worker._await_response_helper.temp_error_responses
        if stream_rejection:
            sent = errors.get_nowait()
            assert (sent.client_id, sent.request_id) == (17, 17)
            # A client rejection logs at debug only; any other request error
            # keeps its error line.
            rejected = error_type is RequestRejectedError
            (logger.debug if rejected else logger.error).assert_called_once_with(
                "Failed to submit request 17: request rejected"
            )
            (logger.error if rejected else logger.debug).assert_not_called()
            if error_type is RequestRejectedError:
                # It keeps its type, so the server logs a client error, but
                # carries no traceback that would keep the request alive.
                assert type(sent.error_msg) is RequestRejectedError
                assert str(sent.error_msg) == "request rejected"
                assert sent.error_msg.__traceback__ is None
            else:
                assert sent.error_msg == "request rejected"
        assert errors.empty()
        assert worker._response_queue.empty()
    else:
        assert worker._response_queue is None


def test_postproc_collector_stops_promptly_after_unauthenticated_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Postproc collector uses bounded get() and exits on shutdown after invalid frames."""
    import zmq

    from tensorrt_llm.executor.ipc import ZeroMqQueue

    worker = _RpcWorkerStub([])
    worker.postproc_config = SimpleNamespace(
        num_postprocess_workers=1, postprocess_tokenizer_dir=None, post_processor_hook=None
    )
    worker._postproc_collector_stop = Event()
    worker._postproc_futures = []
    worker._postproc_collector_thread = None
    worker._postproc_input_queues = None
    worker._postproc_collector = None
    worker._postproc_pool = None
    raw_ctx = zmq.Context()
    raw_push = raw_ctx.socket(zmq.PUSH)
    raw_push.setsockopt(zmq.LINGER, 0)
    rejected = Event()
    cycled_after_reject = Event()
    collector_errors: list[BaseException] = []
    try:
        from queue import Empty

        orig_verify_hmac = ZeroMqQueue._verify_hmac
        orig_get = ZeroMqQueue.get

        def tracked_verify_hmac(
            queue_self: ZeroMqQueue, data: bytes | memoryview, actual_hmac: bytes | memoryview
        ) -> bool:
            valid = orig_verify_hmac(queue_self, data, actual_hmac)
            if queue_self is worker._postproc_collector and not valid:
                rejected.set()
            return valid

        def tracked_get(queue_self: ZeroMqQueue, *args: object, **kwargs: object) -> object:
            try:
                return orig_get(queue_self, *args, **kwargs)
            except Empty:
                if queue_self is worker._postproc_collector and rejected.is_set():
                    cycled_after_reject.set()
                raise
            except BaseException as exc:
                if queue_self is worker._postproc_collector:
                    collector_errors.append(exc)
                    cycled_after_reject.set()
                raise

        monkeypatch.setattr(ZeroMqQueue, "_verify_hmac", tracked_verify_hmac)
        monkeypatch.setattr(ZeroMqQueue, "get", tracked_get)
        with patch("concurrent.futures.ProcessPoolExecutor", _FakeProcessPool):
            worker.init_postproc_workers()
        raw_push.connect(worker._postproc_collector.address_endpoint)
        raw_push.send(b"unauthenticated" * 16)
        assert rejected.wait(timeout=3.0), "Collector did not verify and reject the invalid frame"
        assert cycled_after_reject.wait(timeout=3.0), (
            "Collector did not return from bounded get() after rejecting the invalid frame"
        )
        assert not collector_errors, f"Collector raised after invalid frame: {collector_errors}"
        signed_batch = [{"request_id": 1}]
        raw_push.send(worker._postproc_collector._prepare_data(signed_batch))
        assert worker._response_queue.get(timeout=3.0) == signed_batch
        assert worker._postproc_collector_thread.is_alive()
        worker._postproc_collector_stop.set()
        worker._postproc_collector_thread.join(timeout=3.0)
        assert not worker._postproc_collector_thread.is_alive()
    finally:
        worker._postproc_collector_stop.set()
        collector_exited = True
        if worker._postproc_collector_thread is not None:
            if (
                worker._postproc_collector_thread.is_alive()
                and worker._postproc_collector is not None
            ):
                try:
                    raw_push.send(worker._postproc_collector._prepare_data(None), flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    pass
            worker._postproc_collector_thread.join(timeout=3.0)
            collector_exited = not worker._postproc_collector_thread.is_alive()
            worker._postproc_collector_thread = None
        raw_push.close()
        raw_ctx.term()
        for queue in worker._postproc_input_queues or []:
            if queue.socket is not None:
                queue.socket.setsockopt(zmq.LINGER, 0)
            queue.close()
        worker._postproc_input_queues = None
        if worker._postproc_collector is not None:
            if collector_exited:
                if worker._postproc_collector.socket is not None:
                    worker._postproc_collector.socket.setsockopt(zmq.LINGER, 0)
                worker._postproc_collector.close()
            else:
                worker._postproc_collector.abandon_on_del()
            worker._postproc_collector = None
        worker._postproc_pool = None


def test_shutdown_postproc_workers_defers_close_when_collector_still_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Started collector owns final close on both delayed-read and pre-stop error exits."""
    import threading

    import zmq

    from tensorrt_llm.executor import ipc as ipc_module
    from tensorrt_llm.executor.ipc import ZeroMqQueue

    orig_ipc_queue = ipc_module.IpcQueue
    orig_close = ZeroMqQueue.close

    def make_ipc_queue(*args: object, **kwargs: object) -> object:
        if kwargs.get("name") == "rpc_worker_postproc_collector":
            return orig_ipc_queue(*args, **kwargs)
        return _FakeIpcQueue(*args, **kwargs)

    def _run_case(error_before_stop: bool) -> None:
        in_get = Event()
        release_get = Event()
        in_excepthook = Event()
        release_excepthook = Event()
        close_threads: list[threading.Thread] = []
        collector_thread: threading.Thread | None = None
        orig_join = None
        collector = None

        worker = _RpcWorkerStub([])
        worker.postproc_config = SimpleNamespace(
            num_postprocess_workers=1, postprocess_tokenizer_dir=None, post_processor_hook=None
        )
        worker._postproc_collector_stop = Event()
        worker._postproc_futures = []
        worker._postproc_collector_thread = None
        worker._postproc_input_queues = None
        worker._postproc_collector = None
        worker._postproc_pool = None

        def tracked_get(queue_self: ZeroMqQueue, timeout: float | None = None) -> None:
            nonlocal collector_thread
            if queue_self is worker._postproc_collector:
                collector_thread = threading.current_thread()
                in_get.set()
                if error_before_stop:
                    raise RuntimeError("simulated collector recv error")
                release_get.wait(5.0)
                return None
            return None

        def tracked_close(queue_self: ZeroMqQueue) -> None:
            if queue_self is worker._postproc_collector:
                caller = threading.current_thread()
                owner = collector_thread or worker._postproc_collector_thread
                close_threads.append(caller)
                if caller is not owner:
                    return
            if queue_self.socket is not None:
                queue_self.socket.setsockopt(zmq.LINGER, 0)
            orig_close(queue_self)

        orig_excepthook = threading.excepthook

        def tracked_excepthook(args: threading.ExceptHookArgs) -> None:
            owner = collector_thread or worker._postproc_collector_thread
            if args.thread is owner:
                in_excepthook.set()
                release_excepthook.wait(5.0)
                return
            orig_excepthook(args)

        with monkeypatch.context() as mp:
            mp.setattr("tensorrt_llm.executor.ipc.IpcQueue", make_ipc_queue)
            mp.setattr("concurrent.futures.ProcessPoolExecutor", _FakeProcessPool)
            mp.setattr(ZeroMqQueue, "get", tracked_get)
            mp.setattr(ZeroMqQueue, "close", tracked_close)
            if error_before_stop:
                mp.setattr(threading, "excepthook", tracked_excepthook)
            try:
                worker.init_postproc_workers()
                collector = worker._postproc_collector
                if collector_thread is None:
                    collector_thread = worker._postproc_collector_thread
                assert collector is not None and collector_thread is not None
                assert in_get.wait(timeout=2.0), "collector did not enter get()"
                if error_before_stop:
                    assert in_excepthook.wait(timeout=2.0), "collector did not enter excepthook"

                orig_join = collector_thread.join
                mp.setattr(
                    collector_thread,
                    "join",
                    lambda timeout=None: orig_join(timeout=0.05),
                )

                worker.shutdown_postproc_workers()
                assert collector_thread.is_alive()
                assert worker._postproc_collector_thread is collector_thread
                if not error_before_stop:
                    assert close_threads == [], "shutdown closed live collector socket cross-thread"
                    assert collector.socket is not None and collector.context is not None
                else:
                    assert all(t is collector_thread for t in close_threads)

                release_get.set()
                release_excepthook.set()
                orig_join(timeout=3.0)
                assert not collector_thread.is_alive()
                assert close_threads == [collector_thread]
                assert collector.socket is None and collector.context is None
            finally:
                release_get.set()
                release_excepthook.set()
                worker._postproc_collector_stop.set()
                owner = collector_thread or worker._postproc_collector_thread
                if owner is not None:
                    join_fn = orig_join if orig_join is not None else owner.join
                    join_fn(timeout=3.0)
                owner_exited = owner is None or not owner.is_alive()
                worker._postproc_input_queues = None
                if collector is not None:
                    if owner_exited:
                        if collector.socket is not None or collector.context is not None:
                            if collector.socket is not None:
                                collector.socket.setsockopt(zmq.LINGER, 0)
                            orig_close(collector)
                    else:
                        collector.abandon_on_del()

    _run_case(error_before_stop=False)
    _run_case(error_before_stop=True)


@pytest.mark.parametrize("rpc_enabled", [False, True], ids=["ipc", "rpc"])
def test_successful_submit_does_not_emit_error(rpc_enabled: bool) -> None:
    """Return the base result without adding an RPC error response.

    Args:
        rpc_enabled: Whether the worker initializes an RPC response stream.
    """
    worker = _transport_worker("rpc" if rpc_enabled else "ipc")
    request = _request(17)
    expected_result = object()
    with patch.object(BaseWorker, "submit", return_value=expected_result) as submit:
        assert worker.submit(request) is expected_result
    submit.assert_called_once_with(request)
    if rpc_enabled:
        assert worker._await_response_helper.temp_error_responses.empty()
        assert worker._response_queue.empty()
    else:
        assert worker._response_queue is None


class _Payload(bytearray):
    """A pickled request whose release a weak reference can see."""


@pytest.mark.parametrize("ingress", ["direct", "batched", "protobuf"])
@pytest.mark.parametrize("error_type", [RequestError, RequestRejectedError])
def test_worker_main_logs_a_rejected_submit_at_debug(
    monkeypatch: pytest.MonkeyPatch, error_type: type[RequestError], ingress: str
) -> None:
    """worker_main's IPC request loop answers a refused submit with an ErrorResponse.

    Once that response is taken, nothing holds the refused request, in any
    ingress format, while the worker waits for its next one, which it serves.
    """
    import pickle

    import tensorrt_llm.executor.worker as worker_mod
    import tensorrt_llm.executor.zmq_wire.worker_bridge as worker_bridge
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.utils import WorkerCommIpcAddrs

    frames = {}  # each protobuf frame's bytes and the request they decode to
    held = []  # weak references to what the worker must release

    def wrap(request: GenerationRequest) -> object:
        if ingress == "batched":
            payload = _Payload(pickle.dumps(request))
            if request.id == 17:
                held.append(weakref.ref(payload))
            return [payload]
        if ingress == "protobuf":
            data = b"frame-%d" % request.id
            frames[data] = request
            return RawServeEngineFrame(data)
        return request

    monkeypatch.setattr(
        worker_bridge,
        "worker_decode_raw_frame",
        lambda data, *args, **kwargs: iter([frames.pop(data)]),
    )
    requests = Queue()
    for item in (wrap(_request(17)), wrap(_request(18)), None):
        requests.put(item)
    del item
    errors = Queue()
    seen = []
    submitted = []

    class _Queue:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.hmac_key = b""

        def get(self) -> object:
            if requests.qsize() == 2:  # the worker waits after the refusal
                # The response thread takes the refused request's response.
                sent = errors.get_nowait()
                error = sent.error_msg
                seen.append((sent.client_id, sent.request_id, type(error), str(error)))
                seen.append(error.__traceback__ is None)
                del sent, error
                gc.collect()
                seen.append(all(ref() is None for ref in held))
            return requests.get_nowait()

        def put(self, item: object) -> None:
            pass

        def notify_with_retry(self, message: object) -> bool:
            return True

    class _Worker:
        def __init__(self, **kwargs: object) -> None:
            self.engine = SimpleNamespace()
            self._await_response_helper = SimpleNamespace(temp_error_responses=errors)

        def __enter__(self) -> "_Worker":
            return self

        def __exit__(self, *exc_info: object) -> bool:
            return False

        def block_subordinates(self) -> None:
            pass

        def set_result_queue(self, queue: object) -> None:
            pass

        def submit(self, request: GenerationRequest) -> None:
            if request.id == 17:
                held.append(weakref.ref(request))
                raise error_type("request rejected")
            submitted.append(request.id)

    comm = SimpleNamespace(barrier=lambda: None, allgather=lambda value: [value])
    monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)
    monkeypatch.setattr(worker_mod, "mpi_comm", lambda: comm)
    monkeypatch.setattr(worker_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_mod, "set_mpi_session_cpp", lambda comm: None)
    monkeypatch.setattr(worker_mod, "IpcQueue", _Queue)
    monkeypatch.setattr(worker_mod, "FusedIpcQueue", _Queue)
    logger = MagicMock()
    monkeypatch.setattr(worker_mod, "logger", logger)

    worker_mod.worker_main(
        worker_queues=WorkerCommIpcAddrs(
            request_queue_addr=("inproc://requests", b""),
            worker_init_status_queue_addr=("inproc://status", b""),
            result_queue_addr=("inproc://results", b""),
        ),
        log_level="error",
        worker_cls=_Worker,
        ready_signal="READY",
    )

    # The exception crosses to the proxy, so a rejection keeps its type; a
    # rejection is a fresh copy, without the traceback that holds the request.
    rejected = error_type is RequestRejectedError
    assert seen == [(17, 17, error_type, "request rejected"), rejected, True]
    assert errors.empty() and submitted == [18]
    # A client rejection logs at debug only; any other request error keeps
    # its error line and traceback.
    assert logger.debug.called == rejected
    if rejected:
        logger.debug.assert_called_once_with("Request 17 rejected: request rejected")
        logger.error.assert_not_called()
    else:
        first, second = logger.error.call_args_list
        assert first.args == ("submit request failed: request rejected",)
        traceback_text = second.args[0]
        assert traceback_text.startswith("Traceback") and 'File "' in traceback_text
        assert traceback_text.rstrip().endswith("RequestError: request rejected")
