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
"""A request the post-processing worker drops without a final response tells its hook.

The worker forwards an executor ``ErrorResponse`` without detokenizing, and turns a
postprocessing exception into one. Neither path gives the post-processing hook a final
chunk, so a hook that keeps per-request state would hold it for as long as the worker
lives. These tests drive the worker's own loop over both paths.
"""

import asyncio
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import (
    EngineDeadError,
    ErrorResponse,
    PostprocWorkerConfig,
    RequestError,
    RequestRejectedError,
)
from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.postprocessor_hook import (
    PostProcessorHookChunk,
    PostProcessorHookVerdict,
    apply_post_processor_hook,
    emit,
)
from tensorrt_llm.llmapi.engine_client.result import (
    CompletionOutput,
    DetokenizedGenerationResultBase,
    GenerationResult,
)
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _Hook:
    def __init__(self):
        self.ended = []

    def __call__(self, chunk):  # pragma: no cover - never reached on these paths
        raise AssertionError("no chunk is expected")

    def on_request_end(self, request_id, reason):
        self.ended.append((request_id, reason))


class _Record:
    """Stands in for a request the worker has already post-processed chunks for."""

    def __init__(self, record_id, hook):
        self.id = record_id
        self._post_processor_hook = hook


class _Pipe:
    def __init__(self, items):
        self._items = list(items)

    async def get_async(self):
        return self._items.pop(0)


class _BrokenResponse:
    """A response whose result cannot be read: postprocessing raises on it."""

    def __init__(self, client_id):
        self.client_id = client_id
        self.request_id = client_id

    @property
    def result(self):
        raise RuntimeError("unreadable result")


class _Response:
    """A readable response for a request the worker has no record for yet."""

    def __init__(self, client_id):
        self.client_id = client_id
        self.request_id = client_id
        self.result = SimpleNamespace(context_logits=None, generation_logits=None)


class _NewRecord:
    """The record the worker creates for a new request; each response runs its hook."""

    def __init__(self, inp, tokenizer):
        self.id = inp.rsp.client_id
        self.outputs = [CompletionOutput(index=0, text="hello")]
        self._done = False
        self._aborted = False
        self._streaming = True

    def _handle_response(self, response):
        DetokenizedGenerationResultBase._apply_post_processor_hook(self)


class _FailingHook(_Hook):
    """Keeps state for each request it sees, then raises on the chunk."""

    def __init__(self):
        super().__init__()
        self.state = {}

    def __call__(self, chunk):
        self.state[chunk.request_id] = chunk.text
        raise RuntimeError("hook bug")

    def on_request_end(self, request_id, reason):
        super().on_request_end(request_id, reason)
        self.state.pop(request_id, None)


class _HookWithRaisingEndLookup(_Hook):
    """A hook whose ``on_request_end`` raises as soon as it is looked up."""

    @property
    def on_request_end(self):
        raise RuntimeError("broken property")


def _worker(hook, inputs):
    worker = object.__new__(PostprocWorker)
    worker._records = {}
    worker._post_processor_hook = hook
    worker._to_stop = asyncio.Event()
    # The trailing None is the shutdown sentinel that ends the loop.
    worker._pull_pipe = _Pipe(inputs + [None])
    return worker


async def _drain(worker):
    batches = []
    async for batch in worker._mainloop():
        if batch is not None:
            batches.append(batch)
    return batches


def test_an_executor_error_releases_the_request_in_the_hook():
    hook = _Hook()
    worker = _worker(hook, [[PostprocWorker.Input(rsp=ErrorResponse(7, "boom", 7))]])
    worker._records[7] = _Record(7, hook)

    batches = asyncio.run(_drain(worker))

    assert worker._records == {}
    assert hook.ended == [(7, "error")], (
        "a request that ends in an executor error must be released in the hook"
    )
    assert isinstance(batches[0][0], ErrorResponse)
    assert batches[0][0].client_id == 7


def test_an_error_of_a_request_without_a_record_passes_through():
    """The error of a request the worker never saw, such as one the executor's submit rejected."""
    hook = _Hook()
    worker = _worker(hook, [[PostprocWorker.Input(rsp=ErrorResponse(7, "rejected", 7))]])

    batches = asyncio.run(_drain(worker))

    assert worker._records == {}
    assert hook.ended == []
    assert isinstance(batches[0][0], ErrorResponse)
    assert batches[0][0].client_id == 7


def test_a_postprocessing_exception_releases_the_request_in_the_hook():
    hook = _Hook()
    worker = _worker(hook, [[PostprocWorker.Input(rsp=_BrokenResponse(8))]])
    worker._records[8] = _Record(8, hook)

    batches = asyncio.run(_drain(worker))

    assert worker._records == {}
    assert hook.ended == [(8, "postprocessing_error")], (
        "a request whose postprocessing raised must be released in the hook"
    )
    assert isinstance(batches[0][0], ErrorResponse)
    assert batches[0][0].client_id == 8


def test_a_hook_exception_releases_the_request_in_the_hook():
    hook = _FailingHook()
    worker = _worker(hook, [[PostprocWorker.Input(rsp=_Response(8))]])
    worker._record_creator = _NewRecord
    worker._tokenizer = None

    batches = asyncio.run(_drain(worker))

    assert isinstance(batches[0][0], ErrorResponse)
    assert batches[0][0].client_id == 8
    assert "hook bug" in batches[0][0].error_msg, "the hook itself must be what raised"
    assert worker._records == {}
    # The hook failure and worker teardown both notify the idempotent callback.
    assert hook.ended == [(8, "postprocessing_error")] * 2
    assert hook.state == {}, "the state the hook kept for the request must be released"


@pytest.mark.parametrize("streaming", [False, True])
def test_a_hook_exception_releases_the_request_without_a_worker(streaming):
    hook = _FailingHook()
    result = SimpleNamespace(
        id=8, outputs=[CompletionOutput(index=0, text="hello")], _done=False, _aborted=False
    )

    with pytest.raises(RuntimeError, match="hook bug"):
        apply_post_processor_hook(hook, result, streaming)

    assert hook.ended == [(8, "postprocessing_error")]
    assert hook.state == {}, "in-proxy hook failures must release per-request state too"


@pytest.mark.parametrize(
    "response, expected_msg",
    [(ErrorResponse(7, "boom", 7), None), (_BrokenResponse(7), "unreadable result")],
    ids=["executor_error", "postprocessing_error"],
)
def test_a_raising_on_request_end_lookup_still_forwards_the_error(response, expected_msg):
    hook = _HookWithRaisingEndLookup()
    worker = _worker(hook, [[PostprocWorker.Input(rsp=response)]])
    worker._records[7] = _Record(7, hook)

    batches = asyncio.run(_drain(worker))

    assert worker._records == {}
    assert isinstance(batches[0][0], ErrorResponse)
    assert batches[0][0].client_id == 7
    if expected_msg is None:
        assert batches[0][0] is response, "the executor's own error must be forwarded"
    else:
        assert expected_msg in batches[0][0].error_msg


def test_an_error_for_a_request_the_worker_never_saw_is_harmless():
    hook = _Hook()
    worker = _worker(hook, [[PostprocWorker.Input(rsp=ErrorResponse(9, "boom", 9))]])

    batches = asyncio.run(_drain(worker))

    assert hook.ended == []
    assert isinstance(batches[0][0], ErrorResponse)


@pytest.mark.parametrize("read_method", ["result", "__next__", "aresult", "__anext__"])
@pytest.mark.parametrize("abort_raises", [False, True])
def test_hook_failure_is_terminal_for_repeated_reads(read_method, abort_raises):
    hook = _FailingHook()
    result = SimpleNamespace(
        id=8,
        outputs=[CompletionOutput(index=0, text="hello")],
        _done=False,
        _aborted=False,
        _terminal_error=None,
        abort=Mock(side_effect=RuntimeError("abort failed") if abort_raises else None),
    )

    def step(*args):
        apply_post_processor_hook(hook, result, streaming=True)

    async def astep():
        step()

    result._result_step = step
    result._aresult_step = astep

    def read():
        value = getattr(GenerationResult, read_method)(result)
        if read_method in ("aresult", "__anext__"):
            asyncio.run(value)

    with pytest.raises(RuntimeError, match="hook bug") as first:
        read()
    with pytest.raises(RuntimeError, match="hook bug") as second:
        read()

    assert second.value is first.value
    assert result._done
    assert result._aborted
    result.abort.assert_called_once_with()
    assert hook.ended == [(8, "postprocessing_error")]
    assert hook.state == {}


class _InlineHook(_Hook):
    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[PostProcessorHookChunk] = []
        self.state: dict[int, str] = {}

    def __call__(self, chunk: PostProcessorHookChunk) -> PostProcessorHookVerdict:
        self.chunks.append(chunk)
        self.state[chunk.request_id] = chunk.text
        if chunk.is_final:
            self.state.pop(chunk.request_id, None)
        return emit(chunk.text_diff)

    def on_request_end(self, request_id: int, reason: str) -> None:
        super().on_request_end(request_id, reason)
        self.state.pop(request_id, None)


def _inline_result(
    request_id: int = 7,
    handler: Callable[[str | None], None] | None = None,
    streaming: bool = True,
) -> tuple[DetokenizedGenerationResultBase, _InlineHook, SimpleNamespace]:
    hook = _InlineHook()
    tokenizer = SimpleNamespace(decode=Mock(side_effect=lambda tokens, **_: "x" * len(tokens)))
    result = DetokenizedGenerationResultBase(
        request_id,
        SamplingParams(),
        tokenizer=tokenizer,
        streaming=streaming,
        background_error_handler=handler,
        post_processor_hook=hook,
    )
    return result, hook, tokenizer


def _inline_response(
    request_id: int = 7, token_ids: Sequence[int] = (1, 2), is_final: bool = False
) -> LlmResponse:
    return LlmResponse(
        request_id=request_id,
        client_id=request_id,
        result=SimpleNamespace(
            is_final=is_final,
            context_phase_params=None,
            decoding_iter=1,
            avg_decoded_tokens_per_iter=None,
            finish_reasons=[FinishReason.LENGTH if is_final else FinishReason.NOT_FINISHED],
            output_token_ids=[list(token_ids)],
            sequence_index=0,
            cum_log_probs=None,
            log_probs=None,
            generation_logits=None,
            per_pos_drafted=None,
            per_pos_accepted=None,
            spec_dec_totals=None,
            time_breakdown_metrics=None,
            request_perf_metrics=None,
            additional_context_outputs=None,
            additional_generation_outputs=None,
            context_logits=None,
        ),
    )


class _InlineErrorHandler:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.messages: list[str] = []

    def handle(self, error_msg: str | None = None) -> None:
        if error_msg is not None:
            self.messages.append(error_msg)
            if self.error is not None:
                raise self.error


@pytest.mark.parametrize("response_type", [ErrorResponse, LlmResponse])
@pytest.mark.parametrize(
    "handler_mode", ["absent", "returning", "raising", "request_error", "rejecting"]
)
@pytest.mark.parametrize("prior_output", [False, True])
@pytest.mark.parametrize("message", ["boom", ""])
def test_an_inline_executor_error_ends_without_a_normal_hook_chunk(
    response_type: type[ErrorResponse] | type[LlmResponse],
    handler_mode: Literal["absent", "returning", "raising", "request_error", "rejecting"],
    prior_output: bool,
    message: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    error = {
        "raising": RuntimeError("handler failure"),
        "request_error": RequestError("handler request error"),
        "rejecting": RequestRejectedError("handler rejection"),
    }.get(handler_mode)
    owner = _InlineErrorHandler(error)
    result, hook, tokenizer = _inline_result(
        handler=None if handler_mode == "absent" else owner.handle
    )
    if prior_output:
        result._handle_response(_inline_response())
    chunks_before = list(hook.chunks)
    text_before = result.outputs[0].text
    decode_calls_before = tokenizer.decode.call_count
    response = response_type(client_id=7, error_msg=message, request_id=7)

    if error is not None:
        with pytest.raises(type(error)) as raised:
            result._handle_response(response)
        assert raised.value is error
    else:
        result._handle_response(response)
    # Any other error prints its whole traceback; a client rejection none.
    printed = capfd.readouterr().err
    assert ("Traceback" in printed) == (error is not None and handler_mode != "rejecting")
    if "Traceback" in printed:
        assert 'File "' in printed and f"{type(error).__name__}: {error}" in printed

    assert result.error == message
    assert result._done
    assert hook.chunks == chunks_before
    assert tokenizer.decode.call_count == decode_calls_before
    assert result.outputs[0].text == text_before
    assert hook.ended == [(7, "error")]
    assert hook.state == {}
    assert owner.messages == ([] if handler_mode == "absent" else [message])


@pytest.mark.parametrize("is_final", [False, True])
@pytest.mark.parametrize("prior_error", [False, True])
def test_worker_outputs_keep_their_postprocessing_owner(is_final: bool, prior_error: bool) -> None:
    result, hook, tokenizer = _inline_result()
    if prior_error:
        result._handle_response(ErrorResponse(7, "boom", 7))
    ends_before = list(hook.ended)
    processed = CompletionOutput(index=0, text="already processed")

    result._handle_response(PostprocWorker.Output(client_id=7, res=processed, is_final=is_final))

    assert result.outputs[0] is processed
    assert result._done is is_final
    assert result.error == ("boom" if prior_error else None)
    assert hook.chunks == []
    assert hook.ended == ends_before
    tokenizer.decode.assert_not_called()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("prior_output", [False, True])
def test_normal_inline_final_output_still_runs_its_hook(
    streaming: bool, prior_output: bool
) -> None:
    result, hook, tokenizer = _inline_result(streaming=streaming)
    if prior_output:
        result._handle_response(_inline_response())

    result._handle_response(_inline_response(token_ids=(3,), is_final=True))

    assert result._done
    assert result.error is None
    assert hook.chunks[-1].is_final
    assert hook.chunks[-1].text == result.outputs[0].text
    assert result.outputs[0].text == "x" * (3 if prior_output else 1)
    assert tokenizer.decode.call_count == (2 if prior_output else 1)
    assert hook.ended == []
    assert hook.state == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_engine_death_ends_frontend_hook_once(asynchronous: bool) -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.llm import RequestOutput

    hook = _InlineHook()
    request = GenerationRequest([1], SamplingParams(), streaming=True).set_id(7)
    result = RequestOutput._from_generation_result(
        GenerationResult(request),
        tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: "partial"),
        post_processor_hook=hook,
    )
    result._handle_response(_inline_response())
    assert hook.state == {7: "partial"}
    failure = EngineDeadError(RuntimeError("lost worker"))
    result.aqueue.put(failure)
    for _ in range(2):
        with pytest.raises(EngineDeadError) as raised:
            if asynchronous:
                await asyncio.wait_for(result.aresult(), 1)
            else:
                result.result(timeout=0)
        assert raised.value is failure
    assert hook.ended == [(7, "error")] and not hook.state


@pytest.mark.asyncio
@pytest.mark.parametrize("postprocessed", [False, True])
async def test_queued_text_stop_after_terminal_shutdown(postprocessed: bool) -> None:
    from threading import Event

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.rpc.rpc_client import RPCNotSent
    from tensorrt_llm.llmapi.llm import RequestOutput

    executor = Mock()
    executor.abort_request.side_effect = RPCNotSent("closed")
    params = SamplingParams(stop="STOP")
    params._stop_word_ids = [[99]]
    request = GenerationRequest([1], params, streaming=True).set_id(7)
    result = RequestOutput._from_generation_result(
        GenerationResult(request, executor=executor),
        tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: "replySTOP"),
    )
    if postprocessed:
        result.aqueue.put(PostprocWorker.Output(7, "reply", True, should_abort=True))
    else:
        result.aqueue.put(_inline_response())
        result.aqueue.put(_inline_response(is_final=True))
    result._rpc_shutdown_event = Event()
    result._rpc_shutdown_event.set()
    assert await asyncio.wait_for(result.aresult(), 1) is result
    assert result.aborted()
    if not postprocessed:
        assert result.outputs[0].text == "reply"
    executor.abort_request.assert_not_called()
    with pytest.raises(RPCNotSent):
        result.abort()


def test_local_stop_suppresses_only_terminal_cancellation() -> None:
    from threading import Event

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.rpc.rpc_client import RPCNotSent

    executor = Mock()
    request = GenerationRequest([1], SamplingParams()).set_id(7)
    result = GenerationResult(request, executor=executor)
    result._rpc_shutdown_event = Event()
    executor.abort_request.side_effect = RPCNotSent("retryable")
    with pytest.raises(RPCNotSent):
        result._abort_on_local_stop()

    def close_during_abort(request_id):
        result._rpc_shutdown_event.set()
        raise RPCNotSent("closed")

    executor.abort_request.side_effect = close_during_abort
    result._abort_on_local_stop()
    assert result.aborted() and executor.abort_request.call_count == 2


def test_prefill_final_replaces_partial_metadata_without_mutating_inputs() -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocProcessor

    processor = PostprocProcessor(
        None,
        PostprocWorker.default_record_creator,
        tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: "text"),
    )
    handoff = DisaggregatedParams(multimodal_embedding_handles=[{"name": "input"}])
    partial = processor.process(
        PostprocWorker.Input(
            _inline_response(),
            sampling_params=SamplingParams(),
            streaming=True,
            disaggregated_params=handoff,
        ),
        7,
    )
    raw = _inline_response(token_ids=(3,), is_final=True)
    setattr(raw.result, "mrope_position_ids_handle", {"name": "ids"})
    setattr(raw.result, "mrope_position_deltas_handle", {"name": "deltas"})
    final = processor.process(PostprocWorker.Input(raw), 7)
    assert isinstance(partial, PostprocWorker.Output)
    assert isinstance(final, PostprocWorker.Output)
    assert not partial.output_handles
    assert handoff.mrope_position_ids_handle is None
    assert partial.disaggregated_params.mrope_position_ids_handle is None
    assert final.disaggregated_params.mrope_position_ids_handle == {"name": "ids"}
    assert final.output_handles == ({"name": "ids"}, {"name": "deltas"})


def _export_response(request_id: int = 7, *, final: bool = True) -> LlmResponse:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmResult

    raw = _inline_response(request_id, is_final=final)
    exports = SimpleNamespace(**dict.fromkeys(LlmResult.py_result_properties))
    exports.mm_embedding_handles = [_local_handle(request_id)]
    raw.result = LlmResult(raw.result, exports, is_final=final)
    return raw


def _local_handle(token: int) -> dict[str, int]:
    import os

    return {"method_key": 3, "producer_pid": os.getpid(), "local_token": token}


@pytest.fixture
def released(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

    tokens = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        lambda handle: tokens.append(handle.get("local_token", -1)),
    )
    return tokens


@pytest.mark.parametrize("frontend", [False, True])
def test_deferred_formatter_only_sees_live_handles(frontend: bool, released: list[int]) -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.request import PostprocArgs, PostprocParams
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase

    observed = []

    def format_response(record: GenerationResultBase, args: PostprocArgs) -> str:
        observed.append(
            (list(released), record.disaggregated_params, record.outputs[1].disaggregated_params)
        )
        return "done"

    sampling = SamplingParams(n=2, best_of=2, top_k=8)
    formatter = PostprocParams(post_processor=format_response, postproc_args=PostprocArgs())
    handoff = DisaggregatedParams(multimodal_embedding_handles=[_local_handle(10)])
    first = _export_response(final=False)
    first.result._result.sequence_index = 1
    first.result._result.finish_reasons = [FinishReason.LENGTH]
    first.result._py_result.mm_embedding_handles = None
    first.result._py_result.mrope_position_ids_handle = _local_handle(11)
    first.result._py_result.mrope_position_deltas_handle = _local_handle(12)
    last = _inline_response(is_final=True)
    if frontend:
        request = GenerationRequest(
            [1], sampling, postproc_params=formatter, streaming=False
        ).set_id(7)
        result = GenerationResult(request, disaggregated_params=handoff)
        pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
        try:
            for response in (first, last):
                pool.submit(response, result, lambda *_: None)
            assert result.queue.get(timeout=2).res == "done"
        finally:
            pool.shutdown()
    else:
        worker = _worker(
            None,
            [
                [
                    PostprocWorker.Input(first, sampling, formatter, handoff, streaming=False),
                    PostprocWorker.Input(last),
                ]
            ],
        )
        worker._record_creator = PostprocWorker.default_record_creator
        worker._tokenizer = None
        (batch,) = asyncio.run(_drain(worker))
        assert len(batch) == 1 and batch[0].res == "done" and not batch[0].output_handles

    assert released == [11, 12]
    assert len(observed) == 1
    at_callback, current, prior = observed[0]
    assert at_callback == [11, 12]
    for params in (current, prior, handoff):
        assert params.mrope_position_ids_handle is params.mrope_position_deltas_handle is None
        assert params.multimodal_embedding_handles == [_local_handle(10)]
    assert first.result.mrope_position_ids_handle == _local_handle(11)


@pytest.mark.parametrize("cancel", [False, True])
def test_packed_formatter_failure_accounts_for_the_whole_batch(
    cancel: bool, released: list[int]
) -> None:
    import pickle

    from tensorrt_llm.executor.packed_postproc import PackedPostprocDelivery

    packed = PackedPostprocDelivery(pickle.dumps([_export_response(i) for i in (2, 3)]))
    worker = _worker(
        None,
        [
            [
                PostprocWorker.Input(_export_response(1)),
                packed,
                PostprocWorker.Input(_export_response(4)),
                None,
                PostprocWorker.Input(_export_response(5)),
            ]
        ],
    )

    def format_response(inp: PostprocWorker.Input, client_id: int, request: object) -> tuple:
        if client_id == 2:
            if cancel:
                raise asyncio.CancelledError()
            raise ValueError("formatter failed")
        return client_id, None, None, None

    worker._handle_record = format_response
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(_drain(worker))
        assert sorted(released) == [1, 2, 3, 4, 5]
    else:
        (batch,) = asyncio.run(_drain(worker))
        assert [item.client_id for item in batch] == [1, 2, 3, 4]
        assert isinstance(batch[1], ErrorResponse)
        assert worker._to_stop.is_set()
        assert released == [2, 5]


@pytest.mark.asyncio
async def test_marker_failure_after_send_preserves_the_delivered_batch(
    monkeypatch: pytest.MonkeyPatch, released: list[int]
) -> None:
    import zmq

    from tensorrt_llm.executor import ipc

    reader = ipc.ZeroMqQueue(is_async=True, is_server=True, socket_type=zmq.PULL)
    pipe = ipc.ZeroMqQueue(reader.address, is_async=True, is_server=False, socket_type=zmq.PUSH)
    worker = _worker(None, [[PostprocWorker.Input(_export_response())]])
    worker._handle_record = Mock(return_value=("ok", None, None, None))
    worker._push_pipes = [pipe]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(ipc, "nvtx_mark", Mock(side_effect=RuntimeError("send marker")))
            with pytest.raises(RuntimeError, match="send marker"):
                await asyncio.wait_for(worker._batched_put(), 5)
        (delivered,) = await asyncio.wait_for(reader.get_async(), 5)
        assert delivered.output_handles == (_local_handle(7),)
        assert not released
    finally:
        pipe.close()
        reader.close()


@pytest.mark.parametrize("reject_discard", [False, True])
def test_shard_rejection_ends_partial_request(
    reject_discard: bool, released: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = GenerationResult(GenerationRequest([1], SamplingParams(), streaming=True).set_id(7))
    result.abort = Mock(side_effect=RuntimeError("abort failed"))
    hook = _InlineHook()
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1),
        tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: "text"),
    )
    shard = pool._shards[0]
    shard.processor._post_processor_hook = hook
    retire = Mock()
    try:
        pool.submit(_inline_response(), result, retire)
        result._result_step(timeout=2)
        assert hook.state == {7: "text"}
        assert (7, 0) in shard.completion_state
        queue = shard.queue

        def reject(item: object) -> None:
            assert pool._lock.locked()
            if isinstance(item, tuple) or reject_discard:
                raise MemoryError("work queue full")
            queue.put(item)

        with monkeypatch.context() as patch:
            patch.setattr(
                shard,
                "queue",
                SimpleNamespace(put=reject, get=queue.get, get_nowait=queue.get_nowait),
            )
            pool.submit(_export_response(), result, retire)
        with pytest.raises(EngineDeadError, match="work queue full"):
            result.result(timeout=2)
        retire.assert_called_once_with(7, result)
        assert released == [7]
        # The next request is a FIFO barrier for the discard.
        later = GenerationResult(GenerationRequest([1], SamplingParams()).set_id(8))
        pool.submit(_inline_response(8, is_final=True), later, lambda *_: None)
        later.result(timeout=2)
        assert (7 in shard.processor._records) is reject_discard
        assert ((7, 0) in shard.completion_state) is reject_discard
        assert hook.ended == ([] if reject_discard else [(7, "error")])
    finally:
        pool.shutdown()
    assert not hook.state and not shard.processor._records


@pytest.mark.parametrize("on_exit", [False, True])
def test_shutdown_rejection_preserves_other_readers_and_drain(
    on_exit: bool, released: list[int]
) -> None:
    from threading import Event

    pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
    shard = pool._shards[0]
    entered, resume = Event(), Event()

    def blocked(*args: object, **kwargs: object) -> None:
        entered.set()
        assert resume.wait(5)

    shard.processor.process = blocked
    first, second = [
        GenerationResult(GenerationRequest([1], SamplingParams()).set_id(i)) for i in (7, 8)
    ]
    first.abort = second.abort = Mock()
    first.queue = SimpleNamespace(put=Mock(side_effect=MemoryError("unavailable")))
    retire = Mock()
    try:
        pool.submit(_export_response(), first, retire)
        assert entered.wait(2)
        pool.submit(_export_response(8), second, retire)
        if on_exit:
            pool._on_shard_exit(shard)
        else:
            pool.shutdown(timeout=0)
        assert released == [8]
        assert retire.call_count == 2
        assert not first._postproc_terminal_published.is_set()
        with pytest.raises(EngineDeadError):
            second.result(timeout=1)
    finally:
        resume.set()
        pool.shutdown()
        shard.thread.join(timeout=2)
    assert not shard.thread.is_alive() and released == [8, 7]


@pytest.mark.parametrize("read", [False, True])
def test_idle_frontend_releases_only_an_unread_wire_final(
    read: bool, released: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref
    from threading import Event

    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse, ZmqStepResult
    from tensorrt_llm.executor.zmq_wire.tensor_handles import VerifiedTensorHandle
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.llmapi.llm import RequestOutput

    proxy = object.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    GenerationExecutor.__init__(proxy, is_llm_executor=True)
    proxy._engine_dead = False
    proxy._num_frontends = 1
    proxy._start_dispatch_threads = lambda: None
    proxy._send_request = lambda request: True
    pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
    proxy._frontend_postproc_pool = pool
    loop = asyncio.new_event_loop()

    async def submit() -> GenerationResult:
        return proxy.submit(GenerationRequest([1], SamplingParams()))

    try:
        result = loop.run_until_complete(submit())
        consumer = RequestOutput._from_generation_result(result)
        dropped = Event()
        ref = weakref.ref(result, lambda _: dropped.set())
        handles = [
            VerifiedTensorHandle(_local_handle(7)),
            VerifiedTensorHandle(transport="nixl"),
            VerifiedTensorHandle(method_key=3, local_token=8),
        ]
        final = ZmqStepResponse(
            client_id=result.request_id,
            request_id=result.request_id,
            result=ZmqStepResult(
                is_final=True,
                output_token_ids=[[1]],
                finish_reasons=[FinishReason.LENGTH],
                mm_embedding_handles=handles,
            ),
        )
        wake = Mock(side_effect=[MemoryError("wake"), MemoryError("again") if read else None])
        monkeypatch.setattr(loop, "call_soon_threadsafe", wake)
        pool.submit(final, result, proxy._retire_postprocessed_result)
        assert result._postproc_terminal_published.wait(2)
        assert wake.call_count == 2 and not proxy._results
        del result
        assert dropped.wait(2) and ref() is None
        assert released == []
        if read:
            with pytest.warns(UserWarning, match="sync API"):
                consumer.result(timeout=0)
            assert consumer.disaggregated_params.multimodal_embedding_handles == handles
        del consumer
        assert released == ([] if read else [7])
        assert pool._shards[0].thread.is_alive()
    finally:
        pool.shutdown()
        loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("final", [False, True])
async def test_rejected_chunk_wakes_shared_reader_and_keeps_shard_alive(
    final: bool, released: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.llmapi.llm import RequestOutput

    result = GenerationResult(GenerationRequest([1], SamplingParams(), streaming=True).set_id(7))
    result.abort = Mock()
    consumer = RequestOutput._from_generation_result(result)
    pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
    reader = asyncio.create_task(consumer.aresult())
    try:
        await asyncio.sleep(0)
        assert not reader.done()
        monkeypatch.setattr(result.queue, "put_nowait", Mock(side_effect=MemoryError("rejected")))
        pool.submit(_export_response(final=final), result, lambda *_: None)
        with pytest.raises(EngineDeadError, match="rejected"):
            await asyncio.wait_for(reader, 2)
        assert released == [7] and result.aqueue.empty()
        assert not pool._pending and not pool._pending_counts
        assert pool._shards[0].thread.is_alive()
    finally:
        reader.cancel()
        pool.shutdown()


@pytest.mark.parametrize("front", [False, True])
def test_plain_result_queue_accounts_before_transferring_ownership(
    front: bool, released: list[int]
) -> None:
    class BrokenCount(int):
        def __add__(self, value: int) -> int:
            raise MemoryError("accounting")

    result = GenerationResult(GenerationRequest([1], SamplingParams()).set_id(7))
    result.queue.unfinished_tasks = BrokenCount()
    frame = PostprocWorker.Output(7, "final", True, output_handles=(_local_handle(7),))
    with pytest.raises(MemoryError, match="accounting"):
        FrontendPostprocPool._put_output(result, frame, front=front)
    assert result.queue.empty() and result.queue.unfinished_tasks == 0
    assert released == [7]
    result.queue.unfinished_tasks = 0
    result.queue.put("first")
    FrontendPostprocPool._put_output(result, ErrorResponse(7, "error", 7), front=front)
    assert result.queue.unfinished_tasks == 2
    items = [result.queue.get_nowait(), result.queue.get_nowait()]
    assert items[int(front)] == "first"
    result.queue.task_done()
    result.queue.task_done()
    assert result.queue.unfinished_tasks == 0


def test_formatter_replacement_releases_raw_before_abort_and_rejected_error(
    released: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
    result = GenerationResult(GenerationRequest([1], SamplingParams()).set_id(7))
    at_abort = []

    def abort() -> None:
        at_abort.extend(released)
        raise RuntimeError("failed cancellation")

    result.abort = abort
    pool._shards[0].processor.process = Mock(side_effect=ValueError("bad format"))
    monkeypatch.setattr(pool, "_put_output", Mock(side_effect=MemoryError("rejected error")))
    try:
        pool.submit(_export_response(), result, lambda *_: None)
        with pytest.raises(EngineDeadError, match="rejected error"):
            result.result(timeout=2)
        assert at_abort == released == [7]
    finally:
        pool.shutdown()
