# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import ScriptedOutput

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.executor import GenerationResultBase
from tensorrt_llm.llmapi.llm import BaseLLM
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_protocol import CompletionRequest, StreamOptions
from tensorrt_llm.serve.openai_server import OpenAIServer
from tensorrt_llm.serve.postprocess_handlers import ChatPostprocArgs, chat_stream_post_processor
from tensorrt_llm.serve.responses_utils import ClosingStreamingResponse

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def _stream_payloads_from_chunks(chunks):
    payloads = []
    for chunk in chunks:
        if isinstance(chunk, bytes):
            chunk = chunk.decode()
        for line in chunk.splitlines():
            if line.startswith("data: "):
                data = line[len("data: ") :].strip()
                if data != "[DONE]":
                    payloads.append(json.loads(data))
    return payloads


def test_chat_stream_post_processor_reuses_stream_metadata() -> None:
    result = GenerationResultBase(123, SamplingParams())
    output = result._outputs[0]
    output.text = "x"
    output.token_ids = [1]

    args = ChatPostprocArgs(role="assistant", model="test-model")
    chunks = chat_stream_post_processor(result, args)

    output._last_text_len = len(output.text)
    output._last_token_ids_len = len(output.token_ids)
    output.text = "xy"
    output.token_ids.append(2)
    chunks += chat_stream_post_processor(result, args)

    payloads = _stream_payloads_from_chunks(chunks)

    assert {payload["id"] for payload in payloads} == {"chatcmpl-123"}
    assert len({payload["created"] for payload in payloads}) == 1
    assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    assert payloads[-1]["choices"][0]["delta"]["content"] == "y"


def test_chat_stream_post_processor_usage_applies_prompt_token_offset() -> None:
    result = GenerationResultBase(123, SamplingParams())
    output = result._outputs[0]
    output.text = "x"
    output.token_ids = [1]
    output.finish_reason = "stop"
    result._done = True

    args = ChatPostprocArgs(
        role="assistant",
        model="test-model",
        num_prompt_tokens=5,
        num_prompt_tokens_offset=3,
        stream_options=StreamOptions(include_usage=True),
    )
    payloads = _stream_payloads_from_chunks(chat_stream_post_processor(result, args))

    final_chunk = payloads[-1]
    assert final_chunk["choices"] == []
    assert final_chunk["usage"]["prompt_tokens"] == 2
    assert final_chunk["usage"]["completion_tokens"] == 1
    assert final_chunk["usage"]["total_tokens"] == 3


def test_chat_stream_post_processor_usage_requires_prompt_token_count() -> None:
    # Usage arithmetic needs a concrete count: a missing one must surface as a
    # clear error, never as None leaking into UsageInfo or a TypeError.
    result = GenerationResultBase(123, SamplingParams())
    args = ChatPostprocArgs(
        role="assistant", model="test-model", stream_options=StreamOptions(include_usage=True)
    )

    with pytest.raises(ValueError, match="num_prompt_tokens"):
        chat_stream_post_processor(result, args)


class _FakeCompletionGeneratorArgs:
    backend = "pytorch"
    gather_generation_logits = False
    num_postprocess_workers = 0
    return_perf_metrics = False
    reasoning_parser = None


class _FakeModelConfig:
    vocab_size = 32000


class _FakeCompletionStreamResult(GenerationResultBase):
    @property
    def finished(self):
        return self._done

    @property
    def request_id(self):
        return self.id


class _FakeCompletionPromise:
    def __init__(self, result, prompt_token_ids):
        self._result = result
        self._yielded = False
        self.prompt_token_ids = prompt_token_ids
        self.aborted = False

    @property
    def finished(self):
        return True

    @property
    def request_id(self):
        return self._result.id

    def abort(self):
        self.aborted = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return self._result


class _FakeCompletionGenerator:
    def __init__(self):
        self.args = _FakeCompletionGeneratorArgs()
        self.postproc_args = []

    def input_processor(self, prompt, _sampling_params):
        token_id = ord(prompt["prompt"])
        return [token_id], {}

    def generate_async(self, inputs, sampling_params, _postproc_params, streaming, **_kwargs):
        assert streaming
        result_id = 100 + len(self.postproc_args)
        result = _FakeCompletionStreamResult(result_id, sampling_params)
        result._done = True

        output = result._outputs[0]
        output.text = f"text-{result_id}"
        output.token_ids = [result_id]
        output.finish_reason = "stop"

        self.postproc_args.append(_postproc_params.postproc_args)
        return _FakeCompletionPromise(result, inputs["prompt_token_ids"])


class _FakeRawRequestState:
    pass


class _FakeRawRequest:
    def __init__(self):
        self.headers = {}
        self.state = _FakeRawRequestState()
        self.client = "test-client"

    async def is_disconnected(self):
        return True


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "checkpoint_io_policy",
    [
        None,
        {
            "requested": "auto",
            "selected": "rank_striped_read_ahead",
            "activated": True,
            "effective": "native",
            "fallback_reason": "reader failed after activation",
        },
    ],
)
def test_startup_metrics_by_server_info(
    checkpoint_io_policy: dict[str, str | bool | None] | None,
) -> None:
    class FakeExecutor:
        def __init__(self):
            self.calls = 0

        def get_startup_metrics(self):
            self.calls += 1  # keep track of # calls to ensure the cache in the server works
            if self.calls == 1:
                return None
            return {
                "model_loader": {
                    "total_model_loading_seconds": 1.5,
                    "checkpoint_io_policy": checkpoint_io_policy,
                }
            }

    executor = FakeExecutor()
    generator = object.__new__(BaseLLM)
    generator._executor = executor
    generator._startup_metrics = None
    generator._disaggregated_params = {}

    server = object.__new__(OpenAIServer)
    server.generator = generator
    first_response = asyncio.run(server.get_server_info())
    second_response = asyncio.run(server.get_server_info())
    third_response = asyncio.run(server.get_server_info())

    first, second, third = (
        json.loads(response.body) for response in (first_response, second_response, third_response)
    )
    # The render fingerprint is covered by its own tests; here it only has to be
    # present and the same on every call.
    fingerprints = [body.pop("render_fingerprint") for body in (first, second, third)]
    assert fingerprints[0]["digest"]
    assert fingerprints[0] == fingerprints[1] == fingerprints[2]

    assert first == {
        "disaggregated_params": {},
        "startup_metrics": {},
        "supports_logical_context_cancellation": False,
    }
    expected_success = {
        "disaggregated_params": {},
        "supports_logical_context_cancellation": False,
        "startup_metrics": {
            "model_loader": {
                "total_model_loading_seconds": 1.5,
                "checkpoint_io_policy": checkpoint_io_policy,
            }
        },
    }
    assert second == expected_success
    assert third == expected_success
    assert executor.calls == 2


def test_openai_completion_list_prompt_stream_reuses_stream_metadata() -> None:
    async def run_request():
        generator = _FakeCompletionGenerator()
        server = object.__new__(OpenAIServer)
        server.generator = generator
        server.model = "test-model"
        server.model_config = _FakeModelConfig()
        server.tokenizer = None
        server.metrics_collector = None
        server._collect_perf_metrics = False
        server._input_proc_executor = None
        server._adjusted_steady_clock = AdjustedSteadyClock()

        request = CompletionRequest(model="test-model", prompt=["A", "B"], stream=True)
        response = await server.openai_completion(request, _FakeRawRequest())
        assert isinstance(response, StreamingResponse)
        chunks = [chunk async for chunk in response.body_iterator]
        return generator, _stream_payloads_from_chunks(chunks)

    generator, payloads = asyncio.run(run_request())

    ids = {payload["id"] for payload in payloads}
    created = {payload["created"] for payload in payloads}
    choice_indexes = {payload["choices"][0]["index"] for payload in payloads if payload["choices"]}

    assert len(payloads) == 2
    assert len(ids) == 1
    assert ids.isdisjoint({"cmpl-100", "cmpl-101"})
    assert len(created) == 1
    assert choice_indexes == {0, 1}
    assert {args.stream_response_id for args in generator.postproc_args} == ids
    assert {args.stream_created for args in generator.postproc_args} == created


def test_merge_generators_trailing_await_does_not_deadlock() -> None:
    async def prompt_0():
        yield "chunk-0"
        await asyncio.sleep(0.01)

    async def prompt_1():
        yield "chunk-1"
        await asyncio.sleep(0.03)

    async def run():
        return [chunk async for chunk in OpenAIServer._merge_generators([prompt_0(), prompt_1()])]

    collected = asyncio.run(asyncio.wait_for(run(), timeout=1.0))
    assert sorted(collected) == ["chunk-0", "chunk-1"]


def test_merge_generators_aclose_cancels_producer_tasks() -> None:
    async def run():
        cancelled = [False, False]
        started = [asyncio.Event(), asyncio.Event()]

        async def slow_prompt(idx: int):
            try:
                yield f"chunk-{idx}"
                started[idx].set()
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled[idx] = True
                raise

        merged = OpenAIServer._merge_generators([slow_prompt(0), slow_prompt(1)])
        first = await anext(merged)
        assert first in {"chunk-0", "chunk-1"}
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in started)), timeout=1.0)
        await asyncio.wait_for(merged.aclose(), timeout=1.0)
        assert cancelled == [True, True]

    asyncio.run(run())


def test_merge_generators_propagates_producer_exception_and_cancels_siblings() -> None:
    async def run():
        sibling_cancelled = False

        async def failing_prompt():
            yield "before-error"
            await asyncio.sleep(0.01)
            raise RuntimeError("producer failed")

        async def slow_sibling():
            nonlocal sibling_cancelled
            try:
                await asyncio.sleep(10.0)
                yield "never"
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise

        collected = []
        with pytest.raises(RuntimeError, match="producer failed"):
            async for chunk in OpenAIServer._merge_generators([failing_prompt(), slow_sibling()]):
                collected.append(chunk)

        assert collected == ["before-error"]
        assert sibling_cancelled is True

    asyncio.run(asyncio.wait_for(run(), timeout=1.0))


def test_merge_generators_aclose_error_closes_remaining_and_preserves_original_error() -> None:
    class _CloseableIter:
        def __init__(self, *, fail_close: bool = False):
            self.fail_close = fail_close
            self.closed = False
            self._yielded = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._yielded:
                self._yielded = True
                return "chunk"
            await asyncio.sleep(10.0)
            raise StopAsyncIteration

        async def aclose(self):
            self.closed = True
            if self.fail_close:
                raise RuntimeError("aclose failed")

    async def failing_prompt():
        yield "before-error"
        await asyncio.sleep(0.01)
        raise ValueError("original failure")

    async def run():
        failing_close = _CloseableIter(fail_close=True)
        healthy_close = _CloseableIter(fail_close=False)
        with pytest.raises(ValueError, match="original failure"):
            async for _ in OpenAIServer._merge_generators(
                [failing_close, healthy_close, failing_prompt()]
            ):
                pass
        assert failing_close.closed is True
        assert healthy_close.closed is True

    asyncio.run(asyncio.wait_for(run(), timeout=1.0))


def test_merge_generators_propagates_independent_cancelled_error_and_cancels_siblings() -> None:
    async def run():
        sibling_cancelled = False

        async def cancelling_prompt():
            yield "before-cancel"
            await asyncio.sleep(0.01)
            raise asyncio.CancelledError("sub-generator cancelled")

        async def slow_sibling():
            nonlocal sibling_cancelled
            try:
                await asyncio.sleep(10.0)
                yield "never"
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise

        collected = []
        with pytest.raises(asyncio.CancelledError):
            async for chunk in OpenAIServer._merge_generators(
                [cancelling_prompt(), slow_sibling()]
            ):
                collected.append(chunk)

        assert collected == ["before-cancel"]
        assert sibling_cancelled is True

    asyncio.run(asyncio.wait_for(run(), timeout=1.0))


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_openai_completion_list_prompt_disconnect_during_send_cleans_up_streams(
    tmp_path,
    spec_version: str,
) -> None:
    class _ConnectedRawRequest(_FakeRawRequest):
        async def is_disconnected(self):
            return False

    class _BlockingCompletionPromise(_FakeCompletionPromise):
        def __init__(self, result, prompt_token_ids, waiting: asyncio.Event):
            super().__init__(result, prompt_token_ids)
            self._waiting = waiting
            self._done = False
            self.cleaned_up = False

        @property
        def finished(self):
            return self._done

        def abort(self):
            super().abort()
            self._done = True

        async def __anext__(self):
            if not self._yielded:
                self._yielded = True
                return self._result
            self._waiting.set()
            try:
                await asyncio.sleep(10.0)
            finally:
                self.cleaned_up = True
            raise StopAsyncIteration

    async def run_request():
        with isolated_serve_env(tmp_path) as env:
            server = env.build_openai_server(AggConfig(model_name="test-model"))
            waiting_events: list[asyncio.Event] = []
            promises: list[_BlockingCompletionPromise] = []
            disconnect_cancelled: list[int] = []

            def generate_async(inputs, sampling_params, _postproc_params, streaming, **_kwargs):
                assert streaming
                result_id = 100 + len(promises)
                result = _FakeCompletionStreamResult(result_id, sampling_params)
                result._done = False

                output = result._outputs[0]
                output.text = f"text-{result_id}"
                output.token_ids = [result_id]
                output.finish_reason = None

                waiting = asyncio.Event()
                promise = _BlockingCompletionPromise(result, inputs["prompt_token_ids"], waiting)
                waiting_events.append(waiting)
                promises.append(promise)
                return promise

            orig_await_disconnected = server.await_disconnected

            async def tracked_await_disconnected(raw_req, promise):
                try:
                    await orig_await_disconnected(raw_req, promise)
                except asyncio.CancelledError:
                    disconnect_cancelled.append(promise.request_id)
                    raise

            server.generator.generate_async = generate_async
            server.await_disconnected = tracked_await_disconnected

            request = CompletionRequest(model="test-model", prompt=["hi", "hello"], stream=True)
            response = await server.openai_completion(request, _ConnectedRawRequest())
            assert isinstance(response, ClosingStreamingResponse)

            first_body = asyncio.Event()
            bodies = 0

            async def send(message):
                nonlocal bodies
                if message["type"] != "http.response.body":
                    return
                bodies += 1
                if bodies == 1:
                    await asyncio.wait_for(
                        asyncio.gather(*(event.wait() for event in waiting_events)),
                        timeout=1.0,
                    )
                    first_body.set()
                    if spec_version == "2.4":
                        raise OSError("connection reset")
                    await asyncio.Event().wait()

            async def receive():
                await first_body.wait()
                return {"type": "http.disconnect"}

            scope = {"type": "http", "asgi": {"spec_version": spec_version}}
            with contextlib.suppress(ClientDisconnect):
                await asyncio.wait_for(response(scope, receive, send), timeout=2.0)

            await asyncio.sleep(0)

            assert bodies == 1
            assert len(promises) == 2
            assert all(promise.cleaned_up for promise in promises)
            assert all(promise.aborted for promise in promises)
            assert len(disconnect_cancelled) == 2

    asyncio.run(run_request())


def test_openai_completion_list_prompt_error_cancels_sibling_and_emits_single_done(
    tmp_path,
) -> None:
    class _ConnectedRawRequest(_FakeRawRequest):
        async def is_disconnected(self):
            return False

    class _FailingCompletionPromise(_FakeCompletionPromise):
        def __init__(self, result, prompt_token_ids, sibling_waiting: asyncio.Event):
            super().__init__(result, prompt_token_ids)
            self._sibling_waiting = sibling_waiting
            self._done = False

        @property
        def finished(self):
            return self._done

        def abort(self):
            super().abort()
            self._done = True

        async def __anext__(self):
            if not self._yielded:
                self._yielded = True
                return self._result
            await asyncio.wait_for(self._sibling_waiting.wait(), timeout=1.0)
            raise RuntimeError("prompt-0 exploded")

    class _BlockedSiblingPromise(_FakeCompletionPromise):
        def __init__(self, result, prompt_token_ids, waiting: asyncio.Event):
            super().__init__(result, prompt_token_ids)
            self._waiting = waiting
            self._done = False
            self.cancelled = False
            self.cleaned_up = False

        @property
        def finished(self):
            return self._done

        def abort(self):
            super().abort()
            self._done = True

        async def __anext__(self):
            self._waiting.set()
            try:
                await asyncio.sleep(10.0)
                return self._result
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            finally:
                self.cleaned_up = True

    async def _collect_chunks(iterator):
        return [chunk async for chunk in iterator]

    async def run_request():
        with isolated_serve_env(tmp_path) as env:
            server = env.build_openai_server(AggConfig(model_name="test-model"))
            sibling_waiting = asyncio.Event()
            promises: list[_FakeCompletionPromise] = []
            sibling_promise: _BlockedSiblingPromise | None = None
            disconnect_cancelled: list[int] = []

            def generate_async(inputs, sampling_params, _postproc_params, streaming, **_kwargs):
                nonlocal sibling_promise
                assert streaming
                idx = len(promises)
                result_id = 100 + idx
                result = _FakeCompletionStreamResult(result_id, sampling_params)
                result._done = False

                output = result._outputs[0]
                output.text = f"text-{result_id}"
                output.token_ids = [result_id]
                output.finish_reason = None

                if idx == 0:
                    promise: _FakeCompletionPromise = _FailingCompletionPromise(
                        result, inputs["prompt_token_ids"], sibling_waiting
                    )
                else:
                    sibling_promise = _BlockedSiblingPromise(
                        result, inputs["prompt_token_ids"], sibling_waiting
                    )
                    promise = sibling_promise
                promises.append(promise)
                return promise

            orig_await_disconnected = server.await_disconnected

            async def tracked_await_disconnected(raw_req, promise):
                try:
                    await orig_await_disconnected(raw_req, promise)
                except asyncio.CancelledError:
                    disconnect_cancelled.append(promise.request_id)
                    raise

            server.generator.generate_async = generate_async
            server.await_disconnected = tracked_await_disconnected

            request = CompletionRequest(model="test-model", prompt=["hi", "hello"], stream=True)
            response = await server.openai_completion(request, _ConnectedRawRequest())
            assert isinstance(response, ClosingStreamingResponse)

            chunks = await asyncio.wait_for(
                _collect_chunks(response.body_iterator), timeout=1.0
            )
            await asyncio.sleep(0)
            return promises, sibling_promise, disconnect_cancelled, chunks

    promises, sibling_promise, disconnect_cancelled, chunks = asyncio.run(run_request())

    assert sibling_promise is not None
    assert sibling_promise.cancelled is True
    assert sibling_promise.cleaned_up is True
    assert sibling_promise.aborted is True
    assert all(promise.aborted for promise in promises)
    assert len(disconnect_cancelled) == 2

    done_indices = [i for i, chunk in enumerate(chunks) if chunk == "data: [DONE]\n\n"]
    assert done_indices == [len(chunks) - 1]

    payloads = _stream_payloads_from_chunks(chunks)
    error_payloads = [payload for payload in payloads if "error" in payload]
    assert len(error_payloads) == 1
    assert error_payloads[0]["error"]["type"] == "server_error"
    assert "prompt-0 exploded" in error_payloads[0]["error"]["message"]
    assert payloads[-1] == error_payloads[0]


@pytest.mark.parametrize("fail_after_first", [False, True])
def test_openai_completion_single_prompt_error_emits_single_done(
    tmp_path,
    fail_after_first: bool,
) -> None:
    class _ConnectedRawRequest(_FakeRawRequest):
        async def is_disconnected(self):
            return False

    class _SingleFailingPromise(_FakeCompletionPromise):
        def __init__(self, result, prompt_token_ids):
            super().__init__(result, prompt_token_ids)
            self._done = False

        @property
        def finished(self):
            return self._done

        def abort(self):
            super().abort()
            self._done = True

        async def __anext__(self):
            if fail_after_first and not self._yielded:
                self._yielded = True
                return self._result
            raise RuntimeError("single prompt failed")

    async def run_request():
        with isolated_serve_env(tmp_path) as env:
            server = env.build_openai_server(AggConfig(model_name="test-model"))
            promises: list[_SingleFailingPromise] = []

            def generate_async(inputs, sampling_params, _postproc_params, streaming, **_kwargs):
                assert streaming
                result_id = 100 + len(promises)
                result = _FakeCompletionStreamResult(result_id, sampling_params)
                result._done = False
                output = result._outputs[0]
                output.text = f"text-{result_id}"
                output.token_ids = [result_id]
                output.finish_reason = None
                promise = _SingleFailingPromise(result, inputs["prompt_token_ids"])
                promises.append(promise)
                return promise

            server.generator.generate_async = generate_async

            request = CompletionRequest(model="test-model", prompt="hi", stream=True)
            response = await server.openai_completion(request, _ConnectedRawRequest())
            assert isinstance(response, ClosingStreamingResponse)
            chunks = [chunk async for chunk in response.body_iterator]
            await asyncio.sleep(0)
            return promises, chunks

    promises, chunks = asyncio.run(asyncio.wait_for(run_request(), timeout=1.0))

    assert len(promises) == 1
    assert promises[0].aborted is True

    done_indices = [i for i, chunk in enumerate(chunks) if chunk == "data: [DONE]\n\n"]
    assert done_indices == [len(chunks) - 1]

    payloads = _stream_payloads_from_chunks(chunks)
    error_payloads = [payload for payload in payloads if "error" in payload]
    assert len(error_payloads) == 1
    assert error_payloads[0]["error"]["type"] == "server_error"
    assert "single prompt failed" in error_payloads[0]["error"]["message"]
    assert payloads[-1] == error_payloads[0]
    if fail_after_first:
        assert len(payloads) == 2
    else:
        assert len(payloads) == 1


def test_openai_completion_empty_stream_emits_single_done_without_metrics(tmp_path) -> None:
    async def run_request():
        with isolated_serve_env(tmp_path) as env:
            server = env.build_openai_server(AggConfig(model_name="test-model"))
            server.generator.script(ScriptedOutput(steps=()))
            extract_metrics = AsyncMock()
            server._extract_metrics = extract_metrics

            request = CompletionRequest(model="test-model", prompt="hi", stream=True)
            response = await server.openai_completion(request, _FakeRawRequest())
            assert isinstance(response, ClosingStreamingResponse)
            chunks = [chunk async for chunk in response.body_iterator]
            await asyncio.sleep(0)
            return chunks, extract_metrics

    chunks, extract_metrics = asyncio.run(asyncio.wait_for(run_request(), timeout=1.0))

    assert chunks == ["data: [DONE]\n\n"]
    assert _stream_payloads_from_chunks(chunks) == []
    extract_metrics.assert_not_awaited()
