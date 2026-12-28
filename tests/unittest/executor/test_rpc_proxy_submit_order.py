# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""submit() must register the GenerationResult before the RPC send.

The response loop runs on another thread and handle_responses() drops any
response whose client_id is not in _results ("Received response for unknown
client_id"). A request that completes before the submitting thread reaches the
registration -- a short generation, or the submitter stalled between the send
and the registration -- therefore lost its final response and the caller waited
for it forever (seen as 1800 s request timeouts in disaggregated serving).
"""

import importlib.util
import types
from queue import Queue
from threading import Event, Lock
from unittest.mock import Mock, call

import pytest

from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.rpc_worker import RpcWorker
from tensorrt_llm.executor.utils import AdmissionResponse
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.llmapi.engine_client.rpc_proxy_mixin import RpcExecutorMixin
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _FinalResponse:
    """Duck-typed final LlmResponse (is_llm_response keys on has_error)."""

    def __init__(self, client_id: int):
        self.client_id = client_id
        self.result = types.SimpleNamespace(is_final=True)

    def has_error(self) -> bool:
        return False


class _RacingRpcClient:
    """rpc_client stand-in that answers synchronously inside the send.

    The final response is delivered before submit() can run anything that
    follows the send: the extreme form of the response-thread race.
    """

    def __init__(self, proxy):
        self._proxy = proxy
        self.sent = []

    def submit(self, request):
        client = self

        class _Call:
            def remote(self, need_response=False):
                client.sent.append(request.id)
                client._proxy.handle_responses([[_FinalResponse(request.id)]])

        return _Call()


class _FailingRpcClient:
    def submit(self, request):
        class _Call:
            def remote(self, need_response=False):
                raise RuntimeError("send failed")

        return _Call()


class _MixinProxy(RpcExecutorMixin, GenerationExecutor):
    """Host class providing what the mixin expects from the executor."""


# GenerationExecutor is abstract; the tests never call the abstract methods
# and construct the proxy with __new__, which refuses abstract classes.
_MixinProxy.__abstractmethods__ = frozenset()


def _proxy_classes():
    classes = [_MixinProxy]
    if importlib.util.find_spec("ray") is not None:
        from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

        classes.append(RayExecutor)
    return classes


def _make_proxy(cls, rpc_client_factory):
    # No __init__: the real constructors start workers / Ray. Set only what
    # submit() and handle_responses() touch.
    proxy = cls.__new__(cls)
    proxy._results = {}
    proxy._admission_lock = Lock()
    proxy._fatal_error = None
    proxy._last_client_id = 0
    proxy.postproc_config = types.SimpleNamespace(num_postprocess_workers=0)
    proxy.rpc_client = rpc_client_factory(proxy)
    return proxy


def _request() -> GenerationRequest:
    return GenerationRequest([1, 2, 3], SamplingParams(max_tokens=1))


@pytest.mark.parametrize("cls", _proxy_classes(), ids=lambda c: c.__name__)
def test_response_arriving_during_send_is_delivered(cls):
    proxy = _make_proxy(cls, _RacingRpcClient)
    request = _request()

    result = proxy.submit(request)

    assert proxy.rpc_client.sent == [request.id]
    # The final response was delivered to the result queue instead of being
    # dropped as "unknown client_id" ...
    delivered = result.queue.get_nowait()
    assert delivered.client_id == request.id
    # ... and, being final, the registration was released.
    assert request.id not in proxy._results


@pytest.mark.parametrize("cls", _proxy_classes(), ids=lambda c: c.__name__)
def test_failed_send_leaves_no_registration(cls):
    proxy = _make_proxy(cls, lambda _proxy: _FailingRpcClient())
    request = _request()

    with pytest.raises(RuntimeError, match="send failed"):
        proxy.submit(request)

    assert proxy._results == {}


@pytest.mark.parametrize("streaming", [True, False])
def test_standby_abort_before_rpc_admission(streaming: bool) -> None:
    proxy = _make_proxy(GenerationExecutorRpcProxy, lambda _: Mock())
    proxy.worker_kwargs = {
        "llm_args": types.SimpleNamespace(env_overrides={"TRTLLM_STANDBY_ROLE": "active"})
    }
    request = GenerationRequest([1], SamplingParams(max_tokens=2), streaming=streaming)
    result = proxy.submit(request)
    responses = Queue()
    live: set[int] = set()
    worker = object.__new__(RpcWorker)
    worker.shutdown_event = Event()
    worker.doing_shutdown = True
    worker.engine = types.SimpleNamespace(
        executor_request_queue=types.SimpleNamespace(standby=object()),
        notify_submission=Mock(),
        can_enqueue_requests=lambda: True,
        cancel_request=live.discard,
    )
    worker.rank = 0
    worker.start = Mock()
    worker._error_queue = Queue()
    worker._enqueue_request = Mock(return_value=42)
    worker._client_id_to_request_id = {}
    worker._results = {}
    worker.postproc_config = types.SimpleNamespace(enabled=False)
    worker.result_queue = worker._response_queue = responses
    worker.frontend_result_queues = worker.postproc_queues = None
    worker._await_response_helper = AwaitResponseHelper(worker)
    abort = proxy.rpc_client.abort_request.return_value

    def abort_request(client_id: int) -> Mock:
        abort.remote_future.side_effect = lambda **_: BaseWorker.abort_request(worker, client_id)
        return abort

    proxy.rpc_client.abort_request.side_effect = abort_request
    RequestOutput._from_generation_result(result).abort()
    abort.remote_future.assert_called_once_with(need_response=False)
    abort.remote.assert_not_called()

    # Submission completes after cancellation missed the worker's ID mapping.
    live.add(42)
    BaseWorker.submit(worker, request)
    worker._await_response_helper.process_responses([])
    ack = responses.get_nowait()
    assert ack == [AdmissionResponse(request.id)]
    proxy.handle_responses(ack)
    assert not live
    assert proxy.rpc_client.abort_request.call_args_list == [call(request.id)] * 2
    assert abort.remote_future.call_args_list == [call(need_response=False)] * 2
    abort.remote.assert_not_called()
    proxy.handle_responses([_FinalResponse(request.id)])
    assert request.id not in proxy._results
