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
"""Admission and stream behavior for managed workers."""

import asyncio
import json
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.responses import JSONResponse
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM

from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.request import GenerationRequest, PostprocParams
from tensorrt_llm.executor.standby import ADMISSION_CLOSED
from tensorrt_llm.executor.utils import (
    AdmissionResponse,
    EngineDeadError,
    ErrorResponse,
    context_length_exceeded_message,
)
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.llm import PreprocessedInputs, RequestOutput
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest, CompletionRequest
from tensorrt_llm.serve.openai_server import OpenAIServer

pytestmark = pytest.mark.cpu_only

_KV_ERROR = (
    "Insufficient KV cache for gen-only benchmark mode: one or more requests "
    "are waiting for KV cache allocation"
)


@pytest.fixture
def managed_server(tmp_path: Path) -> Iterator[OpenAIServer]:
    with isolated_serve_env(tmp_path) as env:
        yield env.build_openai_server(
            AggConfig(runtime_control=True, managed_standby=True, model_name="test-model")
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "endpoint", "status", "phase"),
    [
        (ADMISSION_CLOSED, "completion", 503, "PARKING"),
        (ADMISSION_CLOSED, "completion", 503, "PARKED"),
        (ADMISSION_CLOSED, "completion", 503, "WAKING"),
        (ADMISSION_CLOSED, "chat", 503, "PARKED"),
        (ADMISSION_CLOSED, "harmony", 503, "PARKED"),
        (_KV_ERROR, "completion", 400, None),
        (context_length_exceeded_message(2, 3), "completion", 400, None),
    ],
)
async def test_real_llm_dispatch_preserves_worker_admission_errors(
    managed_server: OpenAIServer,
    message: str,
    endpoint: str,
    status: int,
    phase: str | None,
) -> None:
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm.executor.standby import StandbyInstance

    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
    queue.standby = StandbyInstance(queue, "active")
    if phase:
        queue.begin_sleep_transition(["model_weights"])
        if phase != "PARKING":
            queue.complete_sleep_transition()
        if phase == "WAKING":
            queue.begin_wakeup_transition(["model_weights"])
        assert queue.standby_phase == phase
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(executor_request_queue=queue)
    worker.rank = 0
    worker.start = Mock()
    worker._get_logprob_params = Mock(return_value=None)
    worker._results = {}
    worker._enqueue_request = (
        queue.enqueue_request if phase else Mock(side_effect=ValueError(message))
    )

    def generate_async(
        inputs: dict | list[int] | PreprocessedInputs,
        sampling_params: SamplingParams,
        _postproc_params: PostprocParams | None,
        streaming: bool,
        **_kwargs: object,
    ) -> RequestOutput:
        if isinstance(inputs, PreprocessedInputs):
            inputs = inputs.prompt_token_ids
        request = GenerationRequest(
            inputs["prompt_token_ids"] if isinstance(inputs, dict) else inputs,
            sampling_params,
            streaming=streaming,
            postproc_params=_postproc_params,
        )
        request.set_id(1)
        with pytest.raises(RuntimeError if phase else ValueError) as rejection:
            worker.submit(request)
        assert not worker._results and queue.request_queue.empty()
        # The proxy's worker loop serializes submit failures to this result queue.
        result = GenerationResult(request, background_error_handler=worker._handle_background_error)
        result.aqueue.put(ErrorResponse(request.id, str(rejection.value), request.id))
        output = RequestOutput._from_generation_result(result)
        output.abort = lambda: None
        return output

    managed_server.generator.generate_async = generate_async
    raw_request = SimpleNamespace(
        state=SimpleNamespace(no_client_connection=True),
        headers={},
        json=AsyncMock(return_value={}),
    )
    if endpoint == "completion":
        request = CompletionRequest(model="test-model", prompt=[1, 2, 3], max_tokens=4, stream=True)
        response = await managed_server.openai_completion(request, raw_request)
    else:
        chat = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "Hello"}],
            prompt_token_ids=[1, 2, 3],
            max_tokens=4,
            stream=True,
        )
        if endpoint == "harmony":
            managed_server.harmony_adapter = Mock()
            managed_server.harmony_adapter.get_stop_tokens.return_value = [4]
            response = await managed_server.chat_harmony(chat, raw_request)
        else:
            with managed_server._input_proc_executor:
                response = await managed_server.openai_chat(chat, raw_request)
    await asyncio.sleep(0)

    assert response.status_code == status
    assert isinstance(response, JSONResponse)
    payload = json.loads(response.body)
    assert payload["message"] == message
    if message == context_length_exceeded_message(2, 3):
        assert payload["code"] == "context_length_exceeded"


@pytest.mark.asyncio
async def test_standby_responses_stream_emits_opening_events_and_keepalives_before_first_token(
    managed_server: OpenAIServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standby admission wait must not block Responses opening events or keepalives on first token."""
    from queue import Queue
    from threading import RLock

    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
    from tensorrt_llm.executor import standby as standby_module
    from tensorrt_llm.executor.standby import StandbyAdmissionError, StandbyInstance
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.llmapi.engine_client.result import CompletionOutput
    from tensorrt_llm.sampling_params import SamplingParams
    from tensorrt_llm.serve import openai_server as server_module
    from tensorrt_llm.serve import responses_utils
    from tensorrt_llm.serve.openai_protocol import ResponsesRequest

    monkeypatch.setattr(responses_utils, "RESPONSES_STREAM_KEEPALIVE_INTERVAL_S", 0.02)

    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
    standby = StandbyInstance(queue, "active")

    next_client_id = 100
    late_request_id: int | None = None

    promises: list[RequestOutput] = []
    submitted_late = asyncio.Event()

    def _generate_async(**_kwargs: object) -> RequestOutput:
        nonlocal next_client_id
        next_client_id += 1
        req = GenerationRequest([1, 2, 3], SamplingParams(max_tokens=1), streaming=True)
        req.set_id(next_client_id)
        result = GenerationResult(req)
        proxy._results[next_client_id] = result
        promise = RequestOutput._from_generation_result(result)
        promise.abort = Mock()
        promises.append(promise)
        if next_client_id == late_request_id:
            submitted_late.set()
        elif next_client_id == 104:
            promise.aqueue.put(EngineDeadError(RuntimeError("Failed to open /private/backup")))
        else:
            assert not proxy.result_queue.empty()
            assert GenerationExecutorProxy.dispatch_result_task(proxy)
        return promise

    queue.standby = standby
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    channel = ResponseChannel()
    worker.engine = SimpleNamespace(
        executor_request_queue=queue,
        wait_standby_drain=Mock(),
        notify_submission=channel.notify_any,
    )
    worker.rank = 0
    worker.start = Mock()
    worker._get_logprob_params = Mock(return_value=None)
    worker._handle_background_error = Mock()
    worker._results = {}
    worker._client_id_to_request_id = {}
    worker._results_lock = RLock()
    worker.proxy_holds_results = True
    worker.postproc_queues = None
    worker.postproc_config = SimpleNamespace(enabled=False)
    worker.frontend_result_queues = None
    worker.result_queue = Queue()
    worker._await_response_helper = AwaitResponseHelper(worker)
    proxy = SimpleNamespace(
        _results={},
        result_queue=worker.result_queue,
        _serve_engine_wire_mode="off",
        _wire_decode_logged_handles=None,
    )

    def enqueue(request: GenerationRequest) -> int:
        with queue.enqueue_lock:
            queue.check_standby_admission()
        assert request.id is not None
        return request.id

    worker._enqueue_request = enqueue

    def submit(request_id: int) -> None:
        request = GenerationRequest([1, 2, 3], SamplingParams(max_tokens=1), streaming=True)
        request.set_id(request_id)
        worker.submit(request)

    calls: list[tuple[str, dict]] = []

    def collective_rpc(
        method: str, *, args: tuple[str, dict], kwargs: dict | None = None
    ) -> list[dict]:
        assert method == "standby_control"
        calls.append(args)
        return [worker.standby_control(*args, **(kwargs or {}))]

    generator = managed_server.generator
    assert isinstance(generator, FakeLLM)
    monkeypatch.setattr(generator, "generate_async", _generate_async)
    monkeypatch.setattr(generator, "_collective_rpc", collective_rpc)

    async def _preprocess(**kwargs: Any) -> tuple[list[int], Any]:
        return [1, 2, 3], kwargs["request"].to_sampling_params()

    monkeypatch.setattr(server_module, "responses_api_request_preprocess", _preprocess)

    request = ResponsesRequest(model="test-model", input="hi", stream=True)
    raw_request = SimpleNamespace(state=SimpleNamespace(no_client_connection=True), headers={})

    # Case 1: admitted by the real worker while the first token stays withheld.
    submit(101)
    assert channel._notified
    worker._await_response_helper.process_and_handle_responses([])
    response = await asyncio.wait_for(
        managed_server.openai_responses(request, raw_request), timeout=2.0
    )
    assert isinstance(response, responses_utils.ClosingStreamingResponse)
    assert not calls
    assert await promises[-1].aqueue.peek() == AdmissionResponse(101)
    assert 101 in proxy._results
    seen_events: list[str] = []
    it = response.body_iterator
    assert isinstance(it, AsyncGenerator)

    def record_events(frame: str | bytes | memoryview) -> None:
        assert isinstance(frame, str)
        for line in frame.splitlines():
            if line.startswith("event: "):
                seen_events.append(line.removeprefix("event: ").strip())

    try:
        while seen_events.count("response.in_progress") < 2:
            frame = await asyncio.wait_for(it.__anext__(), timeout=2.0)
            record_events(frame)
        assert seen_events[0] == "response.created"
        assert seen_events[1] == "response.in_progress"
        assert "response.output_text.delta" not in seen_events
        promises[-1].aqueue.put(
            PostprocWorker.Output(
                client_id=101,
                res=CompletionOutput(index=0, text="hello", token_ids=[6], finish_reason="stop"),
                is_final=True,
            )
        )

        async def _drain_remaining() -> None:
            async for frame in it:
                record_events(frame)

        await asyncio.wait_for(_drain_remaining(), timeout=2.0)
    finally:
        await it.aclose()
    assert seen_events.count("response.output_text.delta") == 1
    assert "response.completed" in seen_events

    # Admission closed before the stream opened.
    with queue.enqueue_lock:
        queue.standby_gate = "DRAINING"
    with pytest.raises(StandbyAdmissionError, match=ADMISSION_CLOSED) as rejection:
        submit(102)
    worker._await_response_helper.submission_responses.put(
        ErrorResponse(102, str(rejection.value), 102)
    )
    worker._await_response_helper.process_and_handle_responses([])
    rejected = await asyncio.wait_for(
        managed_server.openai_responses(request, raw_request), timeout=2.0
    )
    assert isinstance(rejected, JSONResponse)
    assert rejected.status_code == 503
    assert json.loads(rejected.body)["message"] == ADMISSION_CLOSED

    # A request in transit still times out before SSE headers if drain wins.
    late_request_id = 103
    monkeypatch.setattr(standby_module, "ADMISSION_WAIT_SECONDS", 0.1)
    with queue.enqueue_lock:
        queue.standby_gate = "SERVING"
    pending = asyncio.create_task(managed_server.openai_responses(request, raw_request))
    try:
        await asyncio.wait_for(submitted_late.wait(), timeout=2.0)
        identity = {
            "expected_instance_id": standby.instance_id,
            "group_revision": 1,
            "operation_id": "late-admission",
        }
        assert generator._standby_control("bind", {**identity, "command_id": "bind"})["bound"]
        assert (
            generator._standby_control("drain", {**identity, "command_id": "drain"})["phase"]
            == "DRAINED"
        )
        unseen = await asyncio.wait_for(pending, timeout=2.0)
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
    assert isinstance(unseen, JSONResponse)
    assert unseen.status_code == 503
    assert json.loads(unseen.body)["message"] == standby_module.ADMISSION_TIMEOUT
    promises[-1].abort.assert_called_once()
    with pytest.raises(StandbyAdmissionError, match=ADMISSION_CLOSED):
        submit(late_request_id)
    failed = await asyncio.wait_for(
        managed_server.openai_responses(request, raw_request), timeout=2.0
    )
    assert isinstance(failed, JSONResponse)
    assert failed.status_code == 500
    assert json.loads(failed.body)["message"] == standby_module.ADMISSION_FAILED
    assert b"/private/backup" not in failed.body
    assert [action for action, _ in calls] == ["bind", "drain"]


@pytest.mark.asyncio
async def test_managed_server_info_retries_missing_endpoint_and_caches_success(
    managed_server: OpenAIServer,
) -> None:
    generator = managed_server.generator
    assert isinstance(generator, FakeLLM)
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

    generator.args.cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT")
    generator._disaggregated_params = None
    generator._startup_metrics = {}
    metadata = Mock(side_effect=[{}, {"ctx_info_endpoint": ["tcp://ctx:1"]}])
    generator._executor = SimpleNamespace(
        shutdown=Mock(),
        get_disaggregated_params=metadata,
        get_kv_cache_capacity=Mock(return_value={"tokensPerBlock": 32}),
    )

    async def info() -> dict:
        return json.loads((await managed_server.get_server_info()).body)

    assert (await info())["disaggregated_params"] == {}
    before = await info()
    assert before["disaggregated_params"] == {"ctx_info_endpoint": ["tcp://ctx:1"]}
    assert "sleep_enabled" not in before
    assert (await info())["disaggregated_params"] == before["disaggregated_params"]
    assert metadata.call_count == 2

    generator.args.cache_transceiver_config = None
    generator._disaggregated_params = None
    metadata.side_effect = [{}]
    assert (await info())["disaggregated_params"] == {}
    assert (await info())["disaggregated_params"] == {}
    assert metadata.call_count == 3
