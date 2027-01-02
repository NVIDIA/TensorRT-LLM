# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib
import importlib.util
import pickle
import re
import sys
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Event, Lock, RLock
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from tensorrt_llm._torch.pyexecutor.executor_request_queue import \
    ExecutorRequestQueue
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.bindings.executor import (FinishReason, RequestType,
                                            SamplingConfig)
from tensorrt_llm.bindings.internal.batch_manager import LlmRequestType
from tensorrt_llm.executor.mpi_session import MpiPoolSession
from tensorrt_llm.inputs.multimodal import MultimodalParams

# isort: off
from utils.llm_data import llm_models_root
from utils.util import skip_single_gpu
# isort: on

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm.executor import base_worker
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.logprobs import LogProbsResult
from tensorrt_llm.executor.request import GenerationRequest, LoRARequest
from tensorrt_llm.executor.utils import (ErrorResponse, RequestError,
                                         RequestRejectedError,
                                         context_length_exceeded_message)
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.engine_client.rpc_proxy_mixin import RpcExecutorMixin
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig, TorchLlmArgs
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.sampling_params import LogprobParams, SamplingParams

default_model_name = "Qwen3/Qwen3-0.6B"
model_path = llm_models_root() / default_model_name


@pytest.mark.cpu_only
@pytest.mark.parametrize("return_metrics", [False, True, None],
                         ids=["opt_out", "opt_in", "untracked"])
def test_response_metrics_are_deserialized_only_when_requested(
        monkeypatch: pytest.MonkeyPatch, return_metrics: bool | None) -> None:
    metrics = {"latency": 0.125}
    deserialize = Mock(return_value=SimpleNamespace(
        request_perf_metrics=metrics))
    response = SimpleNamespace(client_id=7,
                               result=SimpleNamespace(is_final=False,
                                                      _result=None,
                                                      get_result=deserialize))
    results = {} if return_metrics is None else {
        7:
        SimpleNamespace(sampling_params=SimpleNamespace(
            return_perf_metrics=return_metrics))
    }
    monkeypatch.setattr("tensorrt_llm.executor.utils._build_perf_metrics_dict",
                        lambda value: value)

    wrapped = base_worker._maybe_wrap_response(
        SimpleNamespace(_results=results), response)

    if return_metrics is False:
        assert wrapped is response
        deserialize.assert_not_called()
    else:
        assert isinstance(wrapped, base_worker.ResponseWrapper)
        assert wrapped.request_perf_metrics is metrics
        deserialize.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("collective", [False, True])
def test_shutdown_stops_response_thread_with_admission_closed(collective):
    """Checkpoint admission does not control ownership of the response thread."""
    worker = object.__new__(GenerationExecutorWorker)
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.llm_args = SimpleNamespace(backend="pytorch")
    worker.engine = MagicMock()
    worker.engine.can_enqueue_requests.return_value = False
    worker.await_response_thread = MagicMock()
    worker.await_response_thread.is_alive.return_value = True
    worker._handle_background_error = MagicMock()
    thread = worker.await_response_thread
    engine = worker.engine
    with (
            patch("tensorrt_llm.executor.worker.uses_collective_shutdown",
                  return_value=collective),
            patch("tensorrt_llm.executor.worker.mpi_comm") as comm,
            patch("torch.distributed.is_initialized", return_value=False),
            patch("torch.cuda.empty_cache"),
    ):
        comm.return_value.allgather.side_effect = lambda value: [value]
        worker.shutdown()
    thread.stop.assert_called_once()
    thread.join.assert_called_once()
    engine.shutdown.assert_called_once()
    assert worker.engine is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("drop_context_logits", [False, True])
@pytest.mark.parametrize("simple", [False, True])
def test_prompt_logprobs_computation_and_streaming_cache(
        monkeypatch, streaming, drop_context_logits, simple):
    prompt_logprobs = [-0.5, -0.25, -0.125] if simple else [{11: "logprob"}]
    logits = object()
    calls = []

    def compute(k_prompt_logprobs: int,
                context_logits: torch.Tensor | None,
                prompt_token_ids: list[int] | None = None,
                simple_prompt_logprobs: bool = False) -> LogProbsResult:
        k = k_prompt_logprobs
        calls.append(
            (k, context_logits, prompt_token_ids, simple_prompt_logprobs))
        return LogProbsResult(prompt=prompt_logprobs)

    monkeypatch.setattr(base_worker, "compute_prompt_logprobs", compute)
    generation_result = SimpleNamespace(
        _logprob_params=LogprobParams(prompt_logprobs=0,
                                      drop_context_logits=drop_context_logits,
                                      prompt_logprobs_simple_format=simple),
        _streaming=streaming,
        _generation_request=SimpleNamespace(prompt_token_ids=[10, 11, 12]))
    generation_result.clear_logprob_params = lambda: delattr(
        generation_result, "_logprob_params")
    worker = SimpleNamespace(_results={1: generation_result})

    def make_response(context_logits):
        result = SimpleNamespace(
            context_logits=context_logits,
            context_prompt_logprob_rows=None,
            is_final=False,
            get_result=lambda: SimpleNamespace(output_token_ids=[[13]]))
        return SimpleNamespace(client_id=1,
                               result=result,
                               clear_context_logits=lambda: setattr(
                                   result, "context_logits", None))

    response = make_response(logits)
    assert base_worker._get_logprobs(worker, response).prompt == prompt_logprobs
    assert calls == [(0, logits, [11, 12, 13], simple)]
    assert response.result.context_logits is (None if drop_context_logits else
                                              logits)

    if streaming:
        # Later streaming chunks do not carry the original context logits.
        response = make_response(None)
        assert base_worker._get_logprobs(worker,
                                         response).prompt == prompt_logprobs
        assert len(calls) == 1

    if not streaming:
        response = make_response(logits)
    response.result.is_final = True
    assert base_worker._get_logprobs(worker, response).prompt == prompt_logprobs
    assert not hasattr(generation_result, "_logprob_params")


@pytest.mark.cpu_only
def test_generation_logprobs_do_not_recompute_logits(monkeypatch):

    def unexpected_compute(
            k_prompt_logprobs: int,
            context_logits: torch.Tensor | None,
            prompt_token_ids: list[int] | None = None,
            simple_prompt_logprobs: bool = False) -> LogProbsResult:
        pytest.fail("Generation logprobs must come from the sampler")

    monkeypatch.setattr(base_worker, "compute_prompt_logprobs",
                        unexpected_compute)
    generation_result = SimpleNamespace(
        _logprob_params=None,
        clear_logprob_params=lambda: delattr(generation_result,
                                             "_logprob_params"))
    worker = SimpleNamespace(_results={1: generation_result})
    response = SimpleNamespace(client_id=1,
                               result=SimpleNamespace(is_final=True))
    assert base_worker._get_logprobs(worker, (response)) is None
    assert not hasattr(generation_result, "_logprob_params")


@pytest.mark.cpu_only
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("num_sequences", [1, 2])
def test_queued_context_cancellation_without_prompt_logits(
        monkeypatch: pytest.MonkeyPatch, streaming: bool,
        num_sequences: int) -> None:
    """Deliver native cancellation results without computing nonexistent logits."""
    params = SamplingParams(max_tokens=4,
                            n=num_sequences,
                            temperature=1.0,
                            prompt_logprobs=0)
    generation_request = GenerationRequest(prompt_token_ids=[10, 11, 12],
                                           sampling_params=params,
                                           streaming=streaming)
    generation_request.set_id(7)
    generation_result = GenerationResult(
        generation_request, logprob_params=LogprobParams(prompt_logprobs=0))
    worker = SimpleNamespace(_results={7: generation_result})
    request = LlmRequest(
        request_id=1,
        client_id=7,
        max_new_tokens=4,
        input_tokens=[10, 11, 12],
        sampling_config=params._get_sampling_config(),
        is_streaming=streaming,
        exclude_input_from_output=True,
        return_context_logits=True,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
    for child_id in range(2, num_sequences + 1):
        request.create_child_request(child_id)

    def unexpected_compute(
            k_prompt_logprobs: int,
            context_logits: torch.Tensor | None,
            prompt_token_ids: list[int] | None = None,
            simple_prompt_logprobs: bool = False) -> LogProbsResult:
        pytest.fail("A queued cancellation cannot have prompt logits")

    monkeypatch.setattr(base_worker, "compute_prompt_logprobs",
                        unexpected_compute)
    for index, sequence in enumerate([request, *request.child_requests]):
        sequence.finish_by_reason(FinishReason.CANCELLED)
        response = sequence.create_response()
        assert response is not None
        assert response.result.context_logits is None
        wrapped = base_worker._maybe_wrap_response(worker, response)
        generation_result._handle_response(wrapped)
        is_last = index == num_sequences - 1
        assert generation_result.finished == is_last
        assert hasattr(generation_result, "_logprob_params") != is_last

    assert all(output.finish_reason == "cancelled"
               for output in generation_result.outputs)
    assert all(output.prompt_logprobs == []
               for output in generation_result.outputs)
    assert all(output.token_ids == [] for output in generation_result.outputs)


@pytest.mark.cpu_only
def test_cancelled_stream_keeps_cached_prompt_logprobs() -> None:
    """A later cancellation must preserve prompt data produced before it."""
    params = SamplingParams(max_tokens=4, prompt_logprobs=0)
    generation_request = GenerationRequest(prompt_token_ids=[10, 11, 12],
                                           sampling_params=params,
                                           streaming=True)
    generation_request.set_id(7)
    generation_result = GenerationResult(
        generation_request, logprob_params=LogprobParams(prompt_logprobs=0))
    cached = [{11: "cached prompt logprob"}]
    setattr(generation_result, "_cached_prompt_logprobs", cached)
    worker = SimpleNamespace(_results={7: generation_result})
    request = LlmRequest(request_id=1,
                         client_id=7,
                         max_new_tokens=4,
                         input_tokens=[10, 11, 12],
                         sampling_config=params._get_sampling_config(),
                         is_streaming=True,
                         exclude_input_from_output=True,
                         return_context_logits=True)
    request.finish_by_reason(FinishReason.CANCELLED)
    response = request.create_response()
    assert response is not None
    wrapped = base_worker._maybe_wrap_response(worker, response)
    generation_result._handle_response(wrapped)
    assert generation_result.finished
    assert generation_result.outputs[0].prompt_logprobs is cached
    assert not hasattr(generation_result, "_logprob_params")


@pytest.mark.cpu_only
# A non-streamed output starts with the prompt unless exclude_input_from_output.
@pytest.mark.parametrize("streaming, exclude_input", [(False, True),
                                                      (True, True),
                                                      (False, False)])
@pytest.mark.parametrize("num_sequences", [1, 2])
def test_cancellation_between_prefill_chunks_without_prompt_logprobs(
        streaming: bool, exclude_input: bool, num_sequences: int) -> None:
    """A request cancelled between prefill chunks has prompt rows but no token."""
    params = SamplingParams(max_tokens=4,
                            n=num_sequences,
                            temperature=1.0,
                            prompt_logprobs=0,
                            exclude_input_from_output=exclude_input)
    generation_request = GenerationRequest(prompt_token_ids=[10, 11, 12],
                                           sampling_params=params,
                                           streaming=streaming)
    generation_request.set_id(7)
    generation_result = GenerationResult(
        generation_request, logprob_params=LogprobParams(prompt_logprobs=0))
    worker = SimpleNamespace(_results={7: generation_result})
    request = LlmRequest(request_id=1,
                         client_id=7,
                         max_new_tokens=4,
                         input_tokens=[10, 11, 12],
                         sampling_config=params._get_sampling_config(),
                         is_streaming=streaming,
                         exclude_input_from_output=exclude_input)
    for child_id in range(2, num_sequences + 1):
        request.create_child_request(child_id)
    for sequence in [request, *request.child_requests]:
        # The first chunk scored prompt token 11; the cancel lands before the next.
        sequence.py_result.append_prompt_logprobs(
            torch.zeros(1, 2, dtype=torch.float64))
        sequence.finish_by_reason(FinishReason.CANCELLED)
        response = sequence.create_response()
        assert response is not None
        assert response.result.context_prompt_logprob_rows
        wrapped = base_worker._maybe_wrap_response(worker, response)
        generation_result._handle_response(wrapped)

    assert generation_result.finished
    assert all(output.finish_reason == "cancelled"
               for output in generation_result.outputs)
    assert all(output.prompt_logprobs == []
               for output in generation_result.outputs)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "context_logits, rows, output, message",
    [(None, [torch.zeros(2, 2, dtype=torch.float64)
             ], [], "first generated token"),
     (torch.zeros(3, 4), None, [], "first generated token"),
     (None, [torch.zeros(2, 2, dtype=torch.float64)
             ], [13], "last prediction row")],
    ids=["first_token", "first_token_full_logits", "last_prompt_row"])
def test_incomplete_prompt_logprobs_raise_the_per_request_error(
        context_logits: torch.Tensor | None, rows: list[torch.Tensor] | None,
        output: list[int], message: str) -> None:
    """These raise IncompleteContextLogitsError, which fails only one request."""
    generation_result = SimpleNamespace(
        _logprob_params=LogprobParams(prompt_logprobs=0),
        _streaming=False,
        _generation_request=SimpleNamespace(prompt_token_ids=[10, 11, 12]))
    result = SimpleNamespace(is_sequence_final=True,
                             finish_reasons=[FinishReason.LENGTH],
                             output_token_ids=[output])
    response = SimpleNamespace(
        result=SimpleNamespace(context_logits=context_logits,
                               context_prompt_logprob_rows=rows,
                               context_prompt_last_logprobs=None,
                               get_result=lambda: result))
    with pytest.raises(base_worker.IncompleteContextLogitsError, match=message):
        base_worker._compute_pytorch_prompt_logprobs(generation_result,
                                                     response)


@pytest.mark.cpu_only
# A streamed output never repeats the prompt.
@pytest.mark.parametrize("streaming, output_token_ids",
                         [(False, [10, 11, 12, 13]), (True, [13])])
def test_prompt_logprobs_take_the_first_token_after_a_prompt_in_the_output(
        monkeypatch: pytest.MonkeyPatch, streaming: bool,
        output_token_ids: list[int]) -> None:
    """A non-streamed output starts with the prompt unless exclude_input_from_output."""
    calls = []

    def compute(k_prompt_logprobs: int,
                context_logits: torch.Tensor | None,
                prompt_token_ids: list[int] | None = None,
                simple_prompt_logprobs: bool = False) -> LogProbsResult:
        calls.append(prompt_token_ids)
        return LogProbsResult(prompt=[])

    monkeypatch.setattr(base_worker, "compute_prompt_logprobs", compute)
    generation_result = SimpleNamespace(
        _logprob_params=LogprobParams(prompt_logprobs=0),
        _streaming=streaming,
        _generation_request=SimpleNamespace(
            prompt_token_ids=[10, 11, 12],
            sampling_params=SamplingParams(exclude_input_from_output=False)))
    response = SimpleNamespace(
        result=SimpleNamespace(context_logits=object(),
                               context_prompt_logprob_rows=None,
                               get_result=lambda: SimpleNamespace(
                                   output_token_ids=[output_token_ids])))
    base_worker._compute_pytorch_prompt_logprobs(generation_result, response)
    assert calls == [[11, 12, 13]]


@pytest.mark.cpu_only
def test_successful_terminal_response_still_requires_prompt_logits(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing requested logits are tolerated only for cancelled sequences."""
    released = []
    monkeypatch.setattr(base_worker, "release_undelivered_response",
                        released.append)
    generation_result = SimpleNamespace(
        _logprob_params=LogprobParams(prompt_logprobs=0), _streaming=False)
    worker = SimpleNamespace(_results={7: generation_result})
    request = LlmRequest(
        request_id=1,
        client_id=7,
        max_new_tokens=4,
        input_tokens=[10, 11, 12],
        sampling_config=SamplingParams()._get_sampling_config(),
        is_streaming=False,
        return_context_logits=True)
    request.finish_by_reason(FinishReason.LENGTH)
    response = request.create_response()
    assert response is not None
    # Fails this request alone: an exception would escape the batched loop.
    wrapped = base_worker._maybe_wrap_response(worker, response)
    assert isinstance(wrapped, ErrorResponse)
    assert "returned no logits for the prompt" in wrapped.error_msg
    # The client gets only the error, so the response's exported handles go.
    assert released == [response]


@pytest.mark.cpu_only
@pytest.mark.parametrize("logprobs", [None, 0, 2])
@pytest.mark.parametrize("prompt_logprobs", [None, 0, 2])
@pytest.mark.parametrize("return_context_logits", [False, True])
def test_output_config_preserves_sampler_and_prompt_logprobs(
        logprobs, prompt_logprobs, return_context_logits):
    params = SamplingParams(logprobs=logprobs,
                            prompt_logprobs=prompt_logprobs,
                            return_context_logits=return_context_logits)
    config = params._get_output_config()
    assert config.return_log_probs == (logprobs is not None)
    assert config.return_context_logits == (return_context_logits
                                            or prompt_logprobs is not None)


@pytest.mark.cpu_only
def test_get_startup_metrics_promotes_model_engine_stages() -> None:
    """Verify startup metrics promote saved engine stages while retaining executor metrics."""
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(
        metrics={
            "worker_start_seconds": 0.5,
            "initial_model_engine": {
                "total_warmup_seconds": 2.5
            },
            "final_model_engine": {
                "total_warmup_seconds": 3.5
            },
        },
        model_engine=SimpleNamespace(
            metrics={"must_not_be_reported": 1.0},
            model_loader=SimpleNamespace(
                metrics={"total_model_loading_seconds": 1.5}),
        ),
        draft_model_engine=SimpleNamespace(
            metrics={"must_not_be_reported": 1.0},
            model_loader=SimpleNamespace(
                metrics={"total_model_loading_seconds": 0.75}),
        ),
    )

    assert worker.get_startup_metrics() == {
        "initial_model_engine": {
            "total_warmup_seconds": 2.5
        },
        "final_model_engine": {
            "total_warmup_seconds": 3.5
        },
        "py_executor": {
            "worker_start_seconds": 0.5
        },
        "model_loader": {
            "total_model_loading_seconds": 1.5
        },
        "draft_model_loader": {
            "total_model_loading_seconds": 0.75
        },
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("primary_observed", [False, True])
def test_get_startup_metrics_preserves_loader_policy_metadata(
        primary_observed: bool) -> None:
    """Forward nested target and draft policies without conflating their status."""
    primary_policy = {
        "requested": "auto",
        "selected": "rank_striped_read_ahead",
        "activated": True,
        "effective": "native",
        "fallback_reason": "reader failed after activation",
    } if primary_observed else None
    draft_policy = {
        "requested": "native",
        "selected": "native",
        "activated": False,
        "effective": "native",
        "fallback_reason": None,
    }
    target_metadata = {
        "checkpoint_io_policy": primary_policy,
        "draft_checkpoint_io_policy": draft_policy,
    }
    draft_metadata = {"checkpoint_io_policy": draft_policy}
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(
        metrics={},
        model_engine=SimpleNamespace(model_loader=SimpleNamespace(
            metrics={"total_model_loading_seconds": 1.5},
            startup_metadata=target_metadata)),
        draft_model_engine=SimpleNamespace(model_loader=SimpleNamespace(
            metrics={"total_model_loading_seconds": 0.75},
            startup_metadata=draft_metadata)),
    )

    expected = deepcopy({
        "py_executor": {},
        "model_loader": {
            "total_model_loading_seconds": 1.5,
            **target_metadata,
        },
        "draft_model_loader": {
            "total_model_loading_seconds": 0.75,
            **draft_metadata,
        },
    })

    assert worker.get_startup_metrics() == expected


@pytest.mark.cpu_only
def test_enqueue_request_wraps_lora_load_error():

    def raise_load_error(lora_request):
        raise RuntimeError("bad adapter")

    worker = object.__new__(BaseWorker)
    # GC-time __del__ -> shutdown() reads this; __init__ is bypassed here, so
    # seed it to keep teardown a clean no-op.
    worker.doing_shutdown = False
    worker.engine = None
    worker._lora_manager = object()
    worker._load_lora_adapter = raise_load_error
    request = type(
        "Request", (), {
            "id": 1,
            "prompt_adapter_request": None,
            "prompt_embeds": None,
            "lora_request": type("LoraRequest", (), {"adapter_id": 999})(),
        })()

    with pytest.raises(RequestError,
                       match="Failed to load LoRA adapter: bad adapter"):
        worker._enqueue_request(request)


@pytest.fixture
def cp_worker(monkeypatch: pytest.MonkeyPatch) -> BaseWorker:
    worker = BaseWorker()
    monkeypatch.setattr(worker, "start", lambda: None)
    worker.rank = 0
    worker._lora_manager = None
    worker.max_seq_len = 16
    worker.engine = Mock(is_generation_model=True)
    worker.engine.enqueue_request.return_value = 1
    worker.doing_shutdown = True
    return worker


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cp_type,use_v2,prompt_len,max_tokens,expected",
    [
        ("HELIX", True, 15, 8, 1),
        ("HELIX", True, 16, 1, 0),
        ("HELIX", False, 30, 8, 1),
        ("ULYSSES", False, 15, None, 1),
        ("ULYSSES", True, 17, 1, 0),
        ("ULYSSES", True, 10, 3, 3),
    ],
)
def test_cp_generation_budget_at_sequence_limit(cp_worker: BaseWorker,
                                                cp_type: str, use_v2: bool,
                                                prompt_len: int,
                                                max_tokens: int | None,
                                                expected: int) -> None:
    worker = cp_worker
    worker.mapping = Mapping(world_size=2,
                             cp_size=2,
                             cp_config={"cp_type": cp_type})
    worker.engine.kv_cache_manager = Mock(
        spec=KVCacheManagerV2) if use_v2 else None
    request = GenerationRequest(
        prompt_token_ids=[1] * prompt_len,
        sampling_params=SamplingParams(max_tokens=max_tokens))
    if expected == 0:
        with pytest.raises(RequestRejectedError) as error:
            worker.submit(request)
        assert str(error.value) == context_length_exceeded_message(
            16, prompt_len)
        worker.engine.enqueue_request.assert_not_called()
        return

    worker.submit(request)
    admitted = worker.engine.enqueue_request.call_args.args[0]
    assert admitted.max_tokens == expected
    assert admitted.num_input_tokens == prompt_len


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunked,prompt_len", [(False, 8), (False, 9),
                                                (True, 9)])
def test_ulysses_prefill_budget(cp_worker: BaseWorker, chunked: bool,
                                prompt_len: int) -> None:
    """Every rank must fit the full prompt in one step unless prefill can split it."""
    worker = cp_worker
    worker.mapping = Mapping(world_size=2,
                             cp_size=2,
                             cp_config={"cp_type": "ULYSSES"})
    worker.llm_args = SimpleNamespace(enable_chunked_prefill=chunked,
                                      max_num_tokens=8)
    request = GenerationRequest(prompt_token_ids=[1] * prompt_len,
                                sampling_params=SamplingParams(max_tokens=1))
    if prompt_len == 9 and not chunked:
        with pytest.raises(RequestRejectedError, match=r"max_num_tokens \(8\)"):
            worker.submit(request)
        worker.engine.enqueue_request.assert_not_called()
    else:
        worker.submit(request)
        worker.engine.enqueue_request.assert_called_once()


@pytest.mark.cpu_only
def test_prompt_that_generates_nothing_may_fill_max_seq_len(
        cp_worker: BaseWorker) -> None:
    cp_worker.engine.is_generation_model = False
    for prompt_len in (16, 17):
        request = GenerationRequest(
            prompt_token_ids=[1] * prompt_len,
            sampling_params=SamplingParams(max_tokens=1))
        if prompt_len == 16:
            cp_worker.submit(request)
            continue
        with pytest.raises(RequestRejectedError) as error:
            cp_worker.submit(request)
        assert str(error.value) == context_length_exceeded_message(16, 17)
    cp_worker.engine.enqueue_request.assert_called_once()


def test_lora_request_does_not_probe_filesystem_on_init(tmp_path):
    missing_path = str(tmp_path / "private-lora-path")

    request = LoRARequest("missing", 1, missing_path)

    assert request.path == missing_path


@pytest.fixture
def lora_identity_worker() -> BaseWorker:
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = False
    worker._lora_model_config = None
    worker._lora_adapter_identities = {}
    worker._lora_adapter_id_locks = {}
    worker._lora_adapter_id_locks_guard = Lock()
    worker._lora_manager = Mock()
    worker._lora_manager.cpp_lora_weights = {}
    worker._lora_manager.cpp_lora_config = {}
    worker._lora_manager.load_from_ckpt.return_value = ["7"]
    worker.engine = Mock()
    return worker


@pytest.mark.cpu_only
@pytest.mark.parametrize("change_source", [False, True])
def test_lora_identity_rejects_conflicting_request(
        lora_identity_worker: BaseWorker, tmp_path: Path,
        change_source: bool) -> None:
    worker = lora_identity_worker
    path = str(tmp_path / "adapter")
    worker._load_lora_adapter(LoRARequest("first", 7, path))
    conflict = LoRARequest("second", 7,
                           path if change_source else str(tmp_path / "other"),
                           "nemo" if change_source else "hf")
    with (patch("tensorrt_llm.executor.base_worker.logger.warning")) as warning:
        with pytest.raises(RequestError, match="ID 7 is already bound"):
            worker._enqueue_request(
                SimpleNamespace(id=1,
                                prompt_adapter_request=None,
                                prompt_embeds=None,
                                lora_request=conflict))
    assert warning.call_args.args[1:3] == ("7", (path, "hf"))
    assert worker._lora_manager.load_from_ckpt.call_count == 1
    worker.engine.enqueue_request.assert_not_called()


@pytest.mark.cpu_only
def test_lora_identity_preserves_reuse(lora_identity_worker: BaseWorker,
                                       tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    worker = lora_identity_worker
    path = tmp_path / "adapter"
    path.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(path, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    worker._load_lora_adapter(LoRARequest("first", 7, str(path)))
    worker._lora_manager.load_from_ckpt.return_value = []
    with patch.object(Path,
                      "resolve",
                      side_effect=AssertionError("unexpected resolve")):
        worker._load_lora_adapter(LoRARequest("renamed", 7, str(path)))
    for alternate in ("adapter", str(alias), ""):
        worker._load_lora_adapter(LoRARequest("renamed", 7, alternate))
    assert worker._lora_adapter_identities == {"7": (str(path), "hf")}
    worker._lora_manager.load_from_ckpt.assert_called_with([""],
                                                           model_config=None,
                                                           uids=["7"],
                                                           ckpt_source="hf")
    worker._lora_manager.load_from_ckpt.return_value = ["8"]
    worker._load_lora_adapter(
        LoRARequest("independent", 8, str(tmp_path / "other")))


@pytest.mark.cpu_only
def test_lora_identity_preserves_id_only_first_use(
        lora_identity_worker: BaseWorker, tmp_path: Path) -> None:
    worker = lora_identity_worker
    worker._lora_manager.load_from_ckpt.return_value = []
    worker._load_lora_adapter(LoRARequest("cached", 7))
    assert worker._lora_adapter_identities == {"7": ("", "hf")}
    with pytest.raises(ValueError, match="already bound"):
        worker._load_lora_adapter(LoRARequest("new", 7, str(tmp_path)))
    assert worker._lora_manager.load_from_ckpt.call_count == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("empty_path", [False, True])
def test_lora_identity_failed_lookup_is_retryable(
        lora_identity_worker: BaseWorker, tmp_path: Path,
        empty_path: bool) -> None:
    worker = lora_identity_worker
    worker._lora_manager.load_from_ckpt.side_effect = FileNotFoundError(
        "missing")
    with pytest.raises(FileNotFoundError, match="missing"):
        worker._load_lora_adapter(
            LoRARequest("missing", 7,
                        "" if empty_path else str(tmp_path / "typo")))
    assert worker._lora_adapter_identities == {}
    worker._lora_manager.load_from_ckpt.side_effect = None
    worker._load_lora_adapter(
        LoRARequest("corrected", 7, str(tmp_path / "adapter")))
    assert worker._lora_adapter_identities == {
        "7": (str(tmp_path / "adapter"), "hf")
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("published_cache",
                         ["cpp_lora_weights", "cpp_lora_config"])
def test_lora_identity_retains_partial_binding(lora_identity_worker: BaseWorker,
                                               tmp_path: Path,
                                               published_cache: str) -> None:
    worker = lora_identity_worker

    def fail_after_publish(*args, **kwargs) -> None:
        getattr(worker._lora_manager, published_cache)["7"] = []
        raise RuntimeError("load failed")

    worker._lora_manager.load_from_ckpt.side_effect = fail_after_publish
    with pytest.raises(RuntimeError, match="load failed"):
        worker._load_lora_adapter(LoRARequest("first", 7, str(tmp_path / "a")))
    with pytest.raises(ValueError, match="already bound"):
        worker._load_lora_adapter(LoRARequest("second", 7, str(tmp_path / "b")))
    assert worker._lora_manager.load_from_ckpt.call_count == 1


@pytest.mark.cpu_only
def test_lora_identity_serializes_registration(lora_identity_worker: BaseWorker,
                                               tmp_path: Path) -> None:
    worker = lora_identity_worker
    load_started = Event()
    release_load = Event()

    class SignalingLock:

        def __init__(self) -> None:
            self._lock = Lock()
            self._attempts_lock = Lock()
            self._attempts = 0
            self.second_attempted = Event()

        def __enter__(self):
            with self._attempts_lock:
                self._attempts += 1
                if self._attempts == 2:
                    self.second_attempted.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            self._lock.release()

    def load_adapter(*args, **kwargs):
        load_started.set()
        assert release_load.wait(timeout=5)
        return ["7"]

    adapter_lock = SignalingLock()
    worker._lora_adapter_id_locks["7"] = adapter_lock
    worker._lora_manager.load_from_ckpt.side_effect = load_adapter
    requests = [
        LoRARequest("adapter", 7, str(tmp_path / name)) for name in ("a", "b")
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker._load_lora_adapter, requests[0])
        assert load_started.wait(timeout=5)
        second = pool.submit(worker._load_lora_adapter, requests[1])
        try:
            assert adapter_lock.second_attempted.wait(timeout=5)
        finally:
            release_load.set()
        futures = [first, second]
    assert sum(future.exception() is None for future in futures) == 1
    errors = [future.exception() for future in futures if future.exception()]
    assert isinstance(errors[0], ValueError)
    assert "already bound" in str(errors[0])
    assert worker._lora_manager.load_from_ckpt.call_count == 1


@pytest.mark.cpu_only
def test_lora_identity_allows_independent_registration(
        lora_identity_worker: BaseWorker, tmp_path: Path) -> None:
    worker = lora_identity_worker
    first_started = Event()
    release_first = Event()
    second_loaded = Event()

    def load_adapter(*args, uids, **kwargs):
        adapter_id = uids[0]
        if adapter_id == "7":
            first_started.set()
            assert release_first.wait(timeout=5)
        else:
            second_loaded.set()
        return [adapter_id]

    worker._lora_manager.load_from_ckpt.side_effect = load_adapter
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker._load_lora_adapter,
                            LoRARequest("first", 7, str(tmp_path / "a")))
        assert first_started.wait(timeout=5)
        second = pool.submit(worker._load_lora_adapter,
                             LoRARequest("second", 8, str(tmp_path / "b")))
        try:
            assert second_loaded.wait(timeout=5)
            assert second.result(timeout=5) is None
        finally:
            release_first.set()
        assert first.result(timeout=5) is None
    assert set(worker._lora_adapter_identities) == {"7", "8"}


def create_fake_llm_args(engine_path, tp_size: int = 1):
    """Create TorchLlmArgs for testing.

    Args:
        engine_path: Path to the model
        tp_size: Tensor parallel size

    Returns:
        TorchLlmArgs
    """
    llm_args = TorchLlmArgs(
        model=engine_path,
        tensor_parallel_size=tp_size,
        backend='pytorch',
        enable_iter_perf_stats=True,
        max_seq_len=2048,  # Set reasonable max sequence length
        max_batch_size=8,  # Set reasonable batch size for tests
        max_num_tokens=2048,  # Set reasonable max tokens
    )
    return llm_args


class FakeWorker(BaseWorker):

    def __init__(self, engine: str, tp_size: int = 1):
        llm_args = TorchLlmArgs(
            model=model_path,
            tensor_parallel_size=tp_size,
            backend='pytorch',
            enable_iter_perf_stats=True,
        )
        super().__init__(
            llm_args=llm_args,
            hf_model_dir=engine,
        )
        # Note: BaseWorker doesn't call setup_engine() automatically,
        # unlike GenerationExecutorWorker, so we need to call it manually
        self.setup_engine()
        self._started = False

    def start(self):
        """Override start to mark as started - no background threads needed for test."""
        if not self._started:
            self._started = True
            # For testing, we don't need background threads
            # The engine's await_responses will handle the mock responses

    def shutdown(self):
        self._started = False
        if self.engine is not None:
            self.engine.shutdown()
            self.engine = None


class TestWorkerBase:

    def test_create_engine(self):
        with FakeWorker(engine=model_path) as worker:
            print(f"Created engine: {worker.engine}")

    def test_submit_request(self):
        sampling_params = SamplingParams(max_tokens=10)
        request = GenerationRequest(prompt_token_ids=[3, 4, 5],
                                    sampling_params=sampling_params)
        with FakeWorker(engine=model_path) as worker:
            print(f"Created engine: {worker.engine}")
            result = worker.submit(request)

            # For PyTorch backend, the engine handles requests internally
            # We just need to give it some time to process
            timeout = 15.0  # 15 seconds timeout
            start_time = time.time()

            while not result.finished and (time.time() - start_time) < timeout:
                # Call await_responses with timeout to prevent hanging
                responses = worker.await_responses(timeout=0.5)
                time.sleep(0.1)

            if not result.finished:
                print(f"Request did not complete within {timeout} seconds")
            else:
                print(f"Request completed successfully")
                print(f"Result: {result}")

    def test_fetch_stats(self):
        request = GenerationRequest(
            prompt_token_ids=[3, 4, 5],
            sampling_params=SamplingParams(max_tokens=10))
        with FakeWorker(engine=model_path) as worker:
            result = worker.submit(request)

            # Give the engine time to start processing
            time.sleep(1)

            # Fetch stats while request is processing
            stats = worker.fetch_stats()
            print(f"Stats: {stats}")

            # Continue processing until completion or timeout
            timeout = 10.0
            start_time = time.time()
            while not result.finished and (time.time() - start_time) < timeout:
                worker.await_responses(timeout=0.5)
                time.sleep(0.1)

    @pytest.mark.parametrize("timeout", [0.1, 0.2, 1])
    def test_fetch_responses_timeout(self, timeout: float):
        with FakeWorker(engine=model_path) as worker:
            # Not submit any request, and let the await_responses timeout.
            start_time = time.time()
            results = worker.await_responses(timeout=timeout)
            elapsed = time.time() - start_time
            print(f"await_responses latency: {elapsed:.3f} seconds")
            assert timeout / 2 <= elapsed <= timeout * 2, f"Latency out of expected range: {elapsed}"


class TestRpcWorkerBaseTP2:

    def setup_method(self):
        # Use TorchLlmArgs for PyTorch backend with TP2
        self.llm_args = TorchLlmArgs(model=model_path,
                                     tensor_parallel_size=2,
                                     backend='pytorch')
        self.session = self.create_worker_session()

    def create_worker_session(self):
        # wait_shutdown: block shutdown until the workers exited, so a test
        # handed a live pool right after this one cannot race the GPU release.
        session = MpiPoolSession(n_workers=2, wait_shutdown=True)
        return session

    @pytest.mark.gpu2
    @skip_single_gpu
    def test_create_executor(self):
        futures = self.session.submit(
            TestRpcWorkerBaseTP2.create_executor,
            engine=model_path,
            llm_args=self.llm_args,
        )
        # Wait for completion
        for future in futures:
            future.result()

        self.session.shutdown()

    @staticmethod
    def create_executor(engine, llm_args):
        rank = mpi_rank()
        world_size = mpi_world_size()
        device_id = rank % torch.cuda.device_count()
        torch.cuda.set_device(device_id)

        print(f"[Test] Rank {rank}/{world_size} using device {device_id}")

        # Synchronize all workers before creating executor
        mpi_comm().barrier()

        print(f"[Test] Rank {rank} creating FakeWorker...")
        executor = FakeWorker(engine=engine, tp_size=2)

        # Note: setup_engine is already called in FakeWorker.__init__
        print(
            f"[Test] Rank {rank} FakeWorker created and setup_engine completed successfully"
        )

        executor.shutdown()


if __name__ == "__main__":
    test_worker_base = TestWorkerBase()
    test_worker_base.test_submit_request()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("drop_context_logits", [False, True])
@pytest.mark.parametrize("top_k,simple", [(0, False), (0, True), (2, False)])
def test_prompt_logprobs_preserve_token_alignment_and_streaming_cache(
        streaming, drop_context_logits, top_k, simple):
    import math

    from tensorrt_llm.executor.base_worker import _get_logprobs
    from tensorrt_llm.sampling_params import LogprobParams

    generation_result = SimpleNamespace(
        _streaming=streaming,
        _generation_request=SimpleNamespace(prompt_token_ids=[0, 1, 2]),
        _logprob_params=LogprobParams(prompt_logprobs=top_k,
                                      drop_context_logits=drop_context_logits,
                                      prompt_logprobs_simple_format=simple),
    )
    worker = SimpleNamespace(_results={7: generation_result})
    response_result = SimpleNamespace(
        is_final=False,
        context_logits=torch.tensor([[0., 1., 2., 3.]] * 3),
        context_prompt_logprob_rows=None,
        get_result=lambda: SimpleNamespace(output_token_ids=[[0]]),
    )

    def clear_context_logits():
        response_result.context_logits = None

    response = SimpleNamespace(client_id=7,
                               result=response_result,
                               clear_context_logits=clear_context_logits)
    result = _get_logprobs(worker, (response))

    normalizer = math.log(sum(math.exp(i) for i in range(4)))
    # Context logits predict the next prompt token; the last row predicts
    # the first generated token. The initial prompt token has no logprob.
    expected_tokens = [1, 2, 0]
    for entry, token in zip(result.prompt, expected_tokens):
        value = entry if simple else entry[token].logprob
        assert value == pytest.approx(token - normalizer)
        if not simple:
            assert entry[token].rank == 4 - token
    assert len(result.prompt) == len(expected_tokens)
    assert (response_result.context_logits is None) == drop_context_logits

    if streaming:
        # Later streaming responses can omit the already-consumed logits.
        response_result.context_logits = None
        cached_result = _get_logprobs(worker, (response))
        assert cached_result.prompt is result.prompt


@pytest.mark.cpu_only
def test_generation_logprobs_need_no_worker_recomputation():
    from tensorrt_llm.executor.base_worker import _get_logprobs

    worker = SimpleNamespace(
        _results={7: SimpleNamespace(_logprob_params=None)})
    # Generation logprobs come directly from the sampler's response tensors.
    response = SimpleNamespace(client_id=7,
                               result=SimpleNamespace(is_final=False))
    assert _get_logprobs(worker, (response)) is None


@pytest.mark.cpu_only
def test_prompt_adapter_rejected_before_loading_or_changing_tokens() -> None:
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        GenerationRequest(prompt_token_ids=[10, 11],
                          sampling_params=SamplingParams(max_tokens=1))
        GenerationRequest(prompt_token_ids=[10, 11],
                          sampling_params=SamplingParams(max_tokens=1),
                          prompt_adapter_request=None)
    assert not recorded

    with pytest.warns(DeprecationWarning,
                      match="prompt_adapter_request is deprecated"):
        request = GenerationRequest(
            prompt_token_ids=[10, 11],
            sampling_params=SamplingParams(max_tokens=1),
            prompt_adapter_request=object())
    request.id = 1
    # An unsupported adapter must fail before accessing any worker resources.
    with pytest.raises(RequestRejectedError,
                       match="Prompt adapters are not supported"):
        BaseWorker._enqueue_request((SimpleNamespace()), request)

    worker = MagicMock(rank=0,
                       _results={},
                       _client_id_to_request_id={},
                       _handle_background_error=None)
    worker._get_logprob_params.return_value = None
    worker._enqueue_request.side_effect = lambda req: BaseWorker._enqueue_request(
        (worker), req)
    with pytest.raises(RequestRejectedError,
                       match="Prompt adapters are not supported"):
        BaseWorker.submit((worker), request)
    assert worker._results == {}
    assert worker._client_id_to_request_id == {}
    assert request.prompt_token_ids == [10, 11]


@pytest.mark.cpu_only
@pytest.mark.parametrize("error_type",
                         [None, RequestError, ValueError, RuntimeError])
def test_submit_cleans_up_failed_enqueue(
        error_type: type[Exception] | None) -> None:
    request = GenerationRequest(prompt_token_ids=[10, 11],
                                sampling_params=SamplingParams(max_tokens=1))
    request.set_id(7)
    peer_result = object()
    worker = MagicMock(rank=0,
                       _results={8: peer_result},
                       _client_id_to_request_id={8: 80})
    worker._handle_background_error = MethodType(lambda self: None, worker)
    worker._get_logprob_params.return_value = None
    error = error_type("enqueue failed") if error_type else None

    def enqueue(req: GenerationRequest) -> int:
        assert worker._results[req.id]._generation_request is req
        if error is not None:
            raise error
        return 70

    worker._enqueue_request.side_effect = enqueue
    if error is not None:
        with pytest.raises(error_type, match="enqueue failed") as exc_info:
            BaseWorker.submit((worker), request)
        assert exc_info.value is error
        assert worker._results == {8: peer_result}
        assert worker._client_id_to_request_id == {8: 80}
    else:
        result = BaseWorker.submit((worker), request)
        assert worker._results == {7: result, 8: peer_result}
        assert worker._client_id_to_request_id == {7: 70, 8: 80}


@pytest.mark.cpu_only
def test_submit_rejection_reaches_postproc_worker() -> None:
    """The error of a request its submit rejected takes the request's postproc lane.

    The rejection leaves no result behind, and with postproc workers but no
    direct result route the postproc workers are the error's only way to the
    proxy; they pass an ErrorResponse through without request parameters.
    """
    request = GenerationRequest(prompt_token_ids=[10, 11],
                                sampling_params=SamplingParams(max_tokens=8))
    request.set_id(7)
    worker = MagicMock(
        rank=0,
        _results={},
        _client_id_to_request_id={},
        frontend_result_queues=None,
        result_queue=None,
        postproc_config=SimpleNamespace(num_postprocess_workers=2))
    worker._handle_background_error = MethodType(lambda self: None, worker)
    worker._get_logprob_params.return_value = None
    worker._enqueue_request.side_effect = RequestError(
        context_length_exceeded_message(max_context_length=131072,
                                        num_prompt_tokens=131263))
    with pytest.raises(RequestError) as exc_info:
        BaseWorker.submit(worker, request)
    assert worker._results == {}

    # What worker_main queues for the rejected request.
    error = ErrorResponse(request.id, exc_info.value, request.id)
    postproc_batches = [[], []]
    rsp_batch = []
    base_worker._send_rsp(worker,
                          error,
                          postproc_batches=postproc_batches,
                          rsp_batch=rsp_batch)

    assert postproc_batches[0] == []
    assert rsp_batch == []
    (inp, ) = postproc_batches[1]
    assert inp.rsp is error
    assert inp.sampling_params is None
    assert inp.postproc_params is None
    assert inp.disaggregated_params is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    ["cancel_first", "cancel_during_prepare", "auto", "strict", "malformed"])
def test_context_token_worker_admission_and_late_cancel(case: str) -> None:
    """Use the real submit/cancel boundaries, retaining an unrelated request."""
    from tensorrt_llm.disaggregated_params import (DisaggregatedParams,
                                                   DisaggScheduleStyle)
    from tensorrt_llm.executor.context_cancellation import \
        ContextCancellationReservations

    engine = Mock(kv_connector_manager=None)
    engine.supports_logical_context_cancellation.return_value = True
    engine._can_enqueue_cancellation.return_value = True
    engine.can_enqueue_requests.return_value = True
    worker = MagicMock(rank=0,
                       engine=engine,
                       _results={8: "healthy"},
                       _client_id_to_request_id={8: 80})
    worker._context_cancellation_reservations = ContextCancellationReservations(
    )
    worker._check_context_cancellation_capability = MethodType(
        BaseWorker._check_context_cancellation_capability, worker)
    worker.supports_logical_context_cancellation = MethodType(
        BaseWorker.supports_logical_context_cancellation, worker)
    worker._handle_background_error = MethodType(lambda self: None, worker)
    worker._get_logprob_params.return_value = None
    worker._effective_cache_salt = MethodType(BaseWorker._effective_cache_salt,
                                              worker)
    worker._request_logits_processors = MethodType(
        BaseWorker._request_logits_processors, worker)
    worker._enqueue_request = Mock(
        wraps=MethodType(BaseWorker._enqueue_request, worker))
    worker.mapping = SimpleNamespace(cp_size=1)
    worker.max_seq_len = 32
    engine.enqueue_request.return_value = 17
    token = BaseWorker.reserve_context_cancellation(
        worker, 17, "a" * 32,
        time.time_ns() // 1_000_000 + 60_000)
    request = GenerationRequest(
        prompt_token_ids=[10, 11],
        sampling_params=SamplingParams(max_tokens=1, end_id=2),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only",
            disagg_request_id=17,
            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
            context_cancellation_token=token))
    request.set_id(7)
    if case == "malformed":
        request.disaggregated_params.context_cancellation_token = "x.\u00e9"
        with pytest.raises(RequestError,
                           match="Invalid context cancellation token"):
            BaseWorker.submit(worker, request)
        worker._enqueue_request.assert_not_called()
        engine.enqueue_request.assert_not_called()
        assert worker._results == {8: "healthy"}
        assert worker._client_id_to_request_id == {8: 80}
    elif case == "cancel_first":
        assert BaseWorker.cancel_context_cancellation(worker,
                                                      token) == "not_submitted"
        with pytest.raises(RequestError, match="admission is closed"):
            BaseWorker.submit(worker, request)
        worker._enqueue_request.assert_not_called()
        engine.enqueue_request.assert_not_called()
        assert worker._results == {8: "healthy"}
        assert worker._client_id_to_request_id == {8: 80}
    elif case == "cancel_during_prepare":
        preparing, finish_prepare = Event(), Event()

        sampling_config = request.sampling_params._get_sampling_config

        def prepare() -> SamplingConfig:
            """Hold request construction before the engine queue boundary."""
            preparing.set()
            assert finish_prepare.wait(5)
            return sampling_config()

        def cancel_while_preparing() -> str:
            """An unrelated reservation and both cancellations can finish now."""
            peer = BaseWorker.reserve_context_cancellation(
                worker, 18, "b" * 32,
                time.time_ns() // 1_000_000 + 60_000)
            assert BaseWorker.cancel_context_cancellation(
                worker, peer) == "not_submitted"
            return BaseWorker.cancel_context_cancellation(worker, token)

        with patch.object(
                SamplingParams, "_get_sampling_config",
                side_effect=prepare), ThreadPoolExecutor(max_workers=2) as pool:
            submission = pool.submit(BaseWorker.submit, worker, request)
            try:
                assert preparing.wait(5)
                assert pool.submit(cancel_while_preparing).result(
                    timeout=5) == "not_submitted"
            finally:
                finish_prepare.set()
            with pytest.raises(RequestError, match="admission is closed"):
                submission.result(timeout=5)
        with pytest.raises(RequestError, match="admission is closed"):
            BaseWorker.submit(worker, request)
        worker._enqueue_request.assert_called_once()
        engine.enqueue_request.assert_not_called()
        engine.cancel_context_request.assert_not_called()
        assert worker._results == {8: "healthy"}
        assert worker._client_id_to_request_id == {8: 80}
    else:
        from tensorrt_llm.executor.worker import _incoming_requests
        from tensorrt_llm.executor.zmq_wire.disagg_codec import \
            DisaggNotSupportedError
        from tensorrt_llm.llmapi.engine_client.proxy import \
            GenerationExecutorProxy

        # Use the batched classic IPC path so the proxy must serialize the
        # request and rank zero must decode it before checking admission.
        sender = Mock(_closed=False, _submissions_closed=False)
        queue = Mock(spec=["get", "hmac_key"], hmac_key=b"test-wire-key")
        proxy = Mock(spec=GenerationExecutorProxy,
                     _frontend_postproc_pool=None,
                     peer_protocol_minor=2,
                     _serve_engine_wire_mode=case,
                     _request_sender=sender,
                     _frontend_id=0,
                     _wire_session_key=None,
                     request_queue=queue)
        proxy._request_send_stopped.return_value = False
        proxy._adapt_legacy_whisper_request.side_effect = (
            GenerationExecutorProxy._adapt_legacy_whisper_request)
        if case == "strict":
            with pytest.raises(DisaggNotSupportedError,
                               match="context_cancellation_token"):
                GenerationExecutorProxy._send_request(proxy, request)
            sender.send.assert_not_called()
            engine.enqueue_request.assert_not_called()
            assert BaseWorker.cancel_context_cancellation(
                worker, token) == "not_submitted"
            return
        assert GenerationExecutorProxy._send_request(proxy, request)
        sender.send.assert_called_once()
        (payload, ) = sender.send.call_args.args
        assert isinstance(payload, bytes)
        queue.get.side_effect = [[payload], None]
        (request, ) = _incoming_requests(queue, serve_engine_wire_mode=case)
        assert isinstance(request, GenerationRequest)
        BaseWorker.submit(worker, request)
        engine.enqueue_request.assert_called_once()
        envelope = engine.enqueue_request.call_args.args[0]
        assert envelope.py_disaggregated_params.context_cancellation_token == token
        # The completed HTTP result no longer owns routing; the exact token
        # still reaches the executor's retained request via its normal queue.
        BaseWorker._pop_result(worker, 7)
        assert BaseWorker.cancel_context_cancellation(worker, token) == "queued"
        engine.cancel_context_request.assert_called_once_with(token)
        assert worker._results == {8: "healthy"}
        assert worker._client_id_to_request_id == {8: 80}


@pytest.mark.cpu_only
@pytest.mark.parametrize("supported", [False, 1, None])
def test_context_token_worker_rejects_unsupported_capability(
        supported: object) -> None:
    """A worker cannot reserve or cancel on an absent or non-boolean capability."""
    engine = Mock()
    engine.supports_logical_context_cancellation.return_value = supported
    worker = Mock(rank=0, engine=engine)
    worker._check_context_cancellation_capability = MethodType(
        BaseWorker._check_context_cancellation_capability, worker)
    worker.supports_logical_context_cancellation = MethodType(
        BaseWorker.supports_logical_context_cancellation, worker)
    with pytest.raises(ValueError, match="not supported"):
        BaseWorker.reserve_context_cancellation(
            worker, 17, "a" * 32,
            time.time_ns() // 1_000_000 + 60_000)
    with pytest.raises(ValueError, match="not supported"):
        BaseWorker.cancel_context_cancellation(worker, "opaque")
    worker._context_cancellation_reservations.reserve.assert_not_called()
    worker._context_cancellation_reservations.cancel.assert_not_called()


@pytest.mark.cpu_only
def test_context_token_worker_does_not_acknowledge_closed_cancellation_queue(
) -> None:
    """A consumed token cannot return a queued receipt after enqueue rejection."""
    from tensorrt_llm.executor.context_cancellation import \
        ContextCancellationReservations

    engine = Mock()
    engine.supports_logical_context_cancellation.return_value = True
    engine.cancel_context_request.side_effect = RuntimeError(
        "cancellation queue is closed")
    worker = Mock(rank=0, engine=engine)
    worker._check_context_cancellation_capability = MethodType(
        BaseWorker._check_context_cancellation_capability, worker)
    worker.supports_logical_context_cancellation = MethodType(
        BaseWorker.supports_logical_context_cancellation, worker)
    worker._context_cancellation_reservations = ContextCancellationReservations(
    )
    token = worker._context_cancellation_reservations.reserve(
        17, "a" * 32,
        time.time_ns() // 1_000_000 + 60_000)
    with worker._context_cancellation_reservations.admission(
            token, 17) as enqueue_guard:
        with enqueue_guard:
            engine.enqueue_request(17)
    with pytest.raises(RuntimeError, match="queue is closed"):
        BaseWorker.cancel_context_cancellation(worker, token)
    engine.cancel_context_request.assert_called_once_with(token)


@pytest.mark.cpu_only
def test_context_token_worker_rejects_closed_admission_before_reserving(
) -> None:
    """A supported worker cannot issue a new token after request admission closes."""
    engine = Mock()
    engine.supports_logical_context_cancellation.return_value = True
    engine.can_enqueue_requests.return_value = False
    worker = Mock(rank=0, engine=engine)
    worker._check_context_cancellation_capability = MethodType(
        BaseWorker._check_context_cancellation_capability, worker)
    worker.supports_logical_context_cancellation = MethodType(
        BaseWorker.supports_logical_context_cancellation, worker)
    with pytest.raises(RuntimeError, match="admission is closed"):
        BaseWorker.reserve_context_cancellation(
            worker, 17, "a" * 32,
            time.time_ns() // 1_000_000 + 60_000)
    worker._context_cancellation_reservations.reserve.assert_not_called()


def _load_ray_executor(monkeypatch: pytest.MonkeyPatch) -> type:
    """Load the real Ray executor with cluster-only imports stubbed."""
    importlib.import_module("tensorrt_llm.executor.ray.utils")
    dependencies = {
        name: ModuleType(name)
        for name in (
            "ray",
            "ray.util",
            "ray.util.placement_group",
            "ray.util.scheduling_strategies",
            "tensorrt_llm.executor.ray.gpu_worker",
        )
    }
    placement = dependencies["ray.util.placement_group"]
    placement.get_current_placement_group = MagicMock()
    placement.placement_group = MagicMock()
    dependencies[
        "ray.util.scheduling_strategies"].PlacementGroupSchedulingStrategy = MagicMock(
        )
    gpu_worker = dependencies["tensorrt_llm.executor.ray.gpu_worker"]
    gpu_worker.RayGPUWorker = MagicMock()
    gpu_worker.RayWorkerWrapper = MagicMock()
    for name, module in dependencies.items():
        monkeypatch.setitem(sys.modules, name, module)
    package_root = Path(base_worker.__file__).parents[1]
    source = package_root / "llmapi/engine_client/ray_executor.py"
    spec = importlib.util.spec_from_file_location(
        "tensorrt_llm.llmapi.engine_client._submit_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RayExecutor


@pytest.mark.cpu_only
@pytest.mark.parametrize("executor_kind", ["rpc", "ray"])
@pytest.mark.parametrize("unsupported_adapter", [False, True])
def test_rpc_submit_rejects_prompt_adapters_before_dispatch(
        monkeypatch: pytest.MonkeyPatch, executor_kind: str,
        unsupported_adapter: bool) -> None:
    executor_class = RpcExecutorMixin if executor_kind == "rpc" else _load_ray_executor(
        monkeypatch)
    if unsupported_adapter:
        with pytest.warns(DeprecationWarning,
                          match="prompt_adapter_request is deprecated"):
            request = GenerationRequest(
                prompt_token_ids=[10, 11],
                sampling_params=SamplingParams(max_tokens=1),
                prompt_adapter_request=object(),
            )
    else:
        request = GenerationRequest(
            prompt_token_ids=[10, 11],
            sampling_params=SamplingParams(max_tokens=1))
    peer_result = object()
    proxy = MagicMock(_results={8: peer_result}, _handle_background_error=None)
    proxy._get_next_client_id.return_value = 7
    proxy._get_logprob_params.return_value = None

    if unsupported_adapter:
        with pytest.raises(RequestRejectedError,
                           match="Prompt adapters are not supported"):
            executor_class.submit(proxy, request)
        proxy.rpc_client.submit.assert_not_called()
        proxy._get_next_client_id.assert_not_called()
        assert request.id is None
        assert proxy._results == {8: peer_result}
    else:
        result = executor_class.submit(proxy, request)
        proxy.rpc_client.submit.assert_called_once_with(request)
        proxy.rpc_client.submit.return_value.remote.assert_called_once_with(
            need_response=False)
        assert request.id == 7
        assert proxy._results == {7: result, 8: peer_result}


@pytest.fixture
def multimodal_enqueue_case(
) -> tuple[BaseWorker, GenerationRequest, ExecutorRequestQueue]:
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 8, False, 0)
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.mapping = Mapping()
    worker.max_seq_len = 128
    worker.engine = SimpleNamespace(is_generation_model=True,
                                    enqueue_request=queue.enqueue_request)
    request = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=1, end_id=2),
        multimodal_params=MultimodalParams(
            multimodal_data={
                "mrope_config": {
                    "mrope_position_deltas": torch.tensor([[7]],
                                                          dtype=torch.int32)
                }
            }))
    request.set_id(11)
    return worker, request, queue


@pytest.mark.cpu_only
def test_enqueue_transfers_media_ownership(
    multimodal_enqueue_case: tuple[BaseWorker, GenerationRequest,
                                   ExecutorRequestQueue],
) -> None:
    worker, request, queue = multimodal_enqueue_case
    result = GenerationResult(request)
    request_id = worker._enqueue_request(request)
    item = queue.request_queue.get_nowait()
    assert item.id == request_id
    envelope = item.request
    assert envelope is not None
    assert envelope.inputs.multimodal_data is not None
    delta = envelope.inputs.multimodal_data["mrope_config"][
        "mrope_position_deltas"]
    tensor_ref = weakref.ref(delta)
    storage_ref = StorageWeakRef(delta.untyped_storage())
    del delta
    assert request.multimodal_params is None
    assert result._generation_request.multimodal_params is None
    assert torch.equal(tensor_ref(), torch.tensor([[7]], dtype=torch.int32))
    assert not storage_ref.expired()
    envelope.inputs.multimodal_data = None
    assert tensor_ref() is None
    assert storage_ref.expired()


class _RequestErrorWithField(RequestError):
    """A request error that carries a field, as structured engine errors do."""

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


@pytest.mark.cpu_only
@pytest.mark.parametrize("request_error", [False, True])
@pytest.mark.parametrize("accept_first", [False, True])
def test_failed_enqueue_preserves_media_ownership(
    multimodal_enqueue_case: tuple[BaseWorker, GenerationRequest,
                                   ExecutorRequestQueue],
    accept_first: bool,
    request_error: bool,
) -> None:
    worker, request, queue = multimodal_enqueue_case
    original_params = request.multimodal_params
    assert original_params is not None
    assert original_params.multimodal_data is not None
    assert worker.engine is not None

    # A request error reaches the caller as it is; any other error is
    # wrapped in one.
    error = (_RequestErrorWithField("enqueue failed", "prompt")
             if request_error else RuntimeError("enqueue failed"))

    def failing_enqueue(envelope: ExecutorRequest) -> None:
        if accept_first:
            queue.enqueue_request(envelope)
        raise error

    worker.engine.enqueue_request = failing_enqueue
    with pytest.raises(RequestError, match="enqueue failed") as raised:
        worker._enqueue_request(request)
    assert (raised.value is error) == request_error
    if request_error:
        assert isinstance(raised.value, _RequestErrorWithField)
        assert raised.value.field == "prompt"
    assert request.multimodal_params is original_params
    assert torch.equal(
        original_params.multimodal_data["mrope_config"]
        ["mrope_position_deltas"], torch.tensor([[7]], dtype=torch.int32))
    if accept_first:
        queued_request = queue.request_queue.get_nowait().request
        assert queued_request is not None
        assert queued_request.py_multimodal_data is original_params.multimodal_data
    else:
        assert queue.request_queue.empty()


@pytest.mark.cpu_only
@pytest.mark.parametrize("ignore_eos", [False, True])
@pytest.mark.parametrize("simple", [False, True])
def test_worker_enqueues_serializable_python_input_envelope(
        ignore_eos: bool, simple: bool) -> None:
    import pickle

    from tensorrt_llm._torch.pyexecutor.llm_request import \
        executor_request_to_llm_request
    from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.sampling_params import LogprobMode

    captured = []
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.max_seq_len = 20
    worker.engine = SimpleNamespace(
        is_generation_model=True,
        enqueue_request=lambda request: captured.append(request) or 42)
    request = GenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=2,
            end_id=7,
            ignore_eos=ignore_eos,
            n=3,
            top_k=10,
            logprobs=0 if simple else 2,
            logprobs_mode=LogprobMode.PROCESSED,
            logprobs_simple_format=simple,
            return_routed_experts=True,
        ),
        multimodal_params=MultimodalParams(
            multimodal_data={"embedding": torch.ones(2, 4)}),
        arrival_time=123.0,
    ).set_id(11)

    request._checkpoint_validation_token = "private-probe" if simple else None
    assert worker._enqueue_request(request) == 42
    assert len(captured) == 1
    envelope = captured[0]
    assert isinstance(envelope, ExecutorRequest)
    assert not hasattr(envelope.request, "py_logprobs_mode")
    restored = pickle.loads(pickle.dumps(envelope))
    assert restored.py_checkpoint_validation_token == request._checkpoint_validation_token
    parent = executor_request_to_llm_request(42, restored, [43, 44], False)
    for translated in (parent, *parent.child_requests):
        assert translated.py_client_id == 11
        assert translated.py_original_end_id == 7
        assert translated.py_end_id == (-1 if ignore_eos else 7)
        assert translated.py_logprobs_mode == LogprobMode.PROCESSED
        assert translated.py_logprobs_simple_format is simple
        assert translated.py_num_logprobs == (0 if simple else 2)
        assert translated.py_return_routed_experts
        torch.testing.assert_close(translated.py_multimodal_data["embedding"],
                                   torch.ones(2, 4))


@pytest.mark.cpu_only
@pytest.mark.parametrize("output", ["generation_logits", "logprobs"])
@pytest.mark.parametrize("request_type", ["context_only", "generation_only"])
@pytest.mark.parametrize("schedule_style",
                         ["GENERATION_FIRST", "CONTEXT_FIRST"])
def test_generation_first_rejects_generation_logits(request_type: str,
                                                    schedule_style: str,
                                                    output: str) -> None:
    # The auxiliary transfer carries no first-token logits, whatever the
    # prompt, and under one-model speculative decoding no first-token logprob.
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    captured = []
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.max_seq_len = 20
    worker.engine = SimpleNamespace(
        is_generation_model=True,
        kv_cache_transceiver=object(),
        enqueue_request=lambda request: captured.append(request) or 42)
    logits = output == "generation_logits"
    if not logits:
        worker.llm_args = SimpleNamespace(speculative_config=SimpleNamespace(
            spec_dec_mode=SimpleNamespace(use_one_engine=lambda: True)))
    request = GenerationRequest(
        [1, 2, 3],
        SamplingParams(max_tokens=2,
                       return_generation_logits=logits,
                       logprobs=None if logits else 0,
                       logprobs_simple_format=not logits),
        disaggregated_params=DisaggregatedParams(
            request_type=request_type,
            first_gen_tokens=[4],
            ctx_request_id=5,
            disagg_request_id=5,
            schedule_style=getattr(base_worker.DisaggScheduleStyle,
                                   schedule_style)),
    ).set_id(11)

    if schedule_style == "GENERATION_FIRST":
        with pytest.raises(RequestRejectedError,
                           match="return_generation_logits"
                           if logits else "logprobs are not supported"):
            worker._enqueue_request(request)
        assert not captured
    else:
        assert worker._enqueue_request(request) == 42


@pytest.mark.cpu_only
# One-model drafting admits only logprobs=0 in the simple format.
@pytest.mark.parametrize("logprobs", [None, 0])
@pytest.mark.parametrize("mtp", [True, False])
@pytest.mark.parametrize("schedule_style",
                         ["GENERATION_FIRST", "CONTEXT_FIRST"])
def test_generation_first_logprobs_refused_with_one_model_drafting(
        logprobs: int | None, mtp: bool, schedule_style: str) -> None:
    # A generation_first request never receives the first token's score, so
    # with one-model drafting asking for logprobs is refused before enqueue.
    # context_first hands the score over.
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    captured = []
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.max_seq_len = 20
    worker.llm_args = SimpleNamespace(speculative_config=MTPDecodingConfig(
        max_draft_len=1) if mtp else None)
    worker.engine = SimpleNamespace(
        is_generation_model=True,
        kv_cache_transceiver=object(),
        enqueue_request=lambda request: captured.append(request) or 42)
    request = GenerationRequest(
        [1, 2, 3],
        SamplingParams(max_tokens=2,
                       logprobs=logprobs,
                       logprobs_simple_format=logprobs is not None),
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=[4],
            ctx_request_id=5,
            disagg_request_id=5,
            schedule_style=getattr(base_worker.DisaggScheduleStyle,
                                   schedule_style)),
    ).set_id(11)
    if logprobs is not None and mtp and schedule_style == "GENERATION_FIRST":
        with pytest.raises(RequestError, match="generation_first"):
            worker._enqueue_request(request)
        assert not captured
    else:
        assert worker._enqueue_request(request) == 42


@pytest.mark.cpu_only
def test_generation_only_request_keeps_only_prompt_embeds_identity() -> None:
    # A generation_first generation-only request carries the rows; the worker
    # enqueues only their identity.
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    _, embeds = build_prompt_embeds([1, 2, 3], torch.ones(3, 4))
    stub = _prompt_embeds_worker("float16")
    captured = []
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.max_seq_len = 20
    worker.llm_args = stub.llm_args
    worker._cache_manager_keys_rows = stub._cache_manager_keys_rows
    worker.engine = SimpleNamespace(
        is_generation_model=True,
        kv_cache_transceiver=object(),
        model_engine=stub.engine.model_engine,
        enqueue_request=lambda request: captured.append(request) or 42)
    request = GenerationRequest(
        [1, 2, 3],
        SamplingParams(max_tokens=2),
        prompt_embeds=embeds,
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=[4],
            ctx_request_id=5,
            disagg_request_id=5,
            schedule_style=base_worker.DisaggScheduleStyle.GENERATION_FIRST),
    ).set_id(11)

    assert worker._enqueue_request(request) == 42
    enqueued = captured[0].inputs.prompt_embeds
    assert enqueued.embeds is None
    assert enqueued.digest == embeds.digest
    assert enqueued.row_digests == embeds.row_digests
    assert request.prompt_embeds.embeds is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("request_type", ["context_only", "generation_only"])
def test_first_postproc_params_carry_prompt_embeds_identity(
        request_type: str) -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    _, embeds = build_prompt_embeds(None, torch.ones(3, 8))
    result = SimpleNamespace(
        _params_transmitted=False,
        sampling_params=None,
        postproc_params=None,
        disaggregated_params=DisaggregatedParams(request_type=request_type),
        _generation_request=SimpleNamespace(prompt_embeds=embeds))

    _, _, params = base_worker._get_params_for_first_rsp(
        SimpleNamespace(_results={1: result}), 1)

    if request_type == "context_only":
        # A postproc record has no request, so the context result reads it here.
        assert params.prompt_embeds.digest == embeds.digest
        assert params.prompt_embeds.embeds is None
    else:
        assert params.prompt_embeds is None
    assert base_worker._get_params_for_first_rsp(
        SimpleNamespace(_results={1: result}), 1) == (None, None, None)


def _prompt_embeds_worker(torch_dtype: str,
                          keys_rows: bool = True) -> SimpleNamespace:
    """A worker serving a hidden-size-4 model that admits prompt_embeds.

    The checkpoint config names no dtype; the model runs in ``torch_dtype``.
    """
    model = SimpleNamespace(
        supports_prompt_embeds=True,
        prompt_embeds_config_unsupported_reason=lambda: None,
        config=SimpleNamespace(hidden_size=4, torch_dtype=None),
        model_config=SimpleNamespace(torch_dtype=torch_dtype),
    )
    return SimpleNamespace(
        llm_args=SimpleNamespace(
            speculative_config=None,
            parallel_config=SimpleNamespace(enable_attention_dp=False,
                                            cp_size=1),
        ),
        engine=SimpleNamespace(model_engine=SimpleNamespace(model=model)),
        _cache_manager_keys_rows=lambda: keys_rows,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case, match",
    [
        ("no_rows", "carries no rows"),
        ("no_backend", "requires the PyTorch backend"),
        ("speculative_decoding",
         r"with speculative decoding \(the engine is not set up\)"),
        ("speculative_decoding_admitted", None),
        ("attention_dp", "with attention data parallelism"),
        ("context_parallel", "with context parallelism"),
        ("model_refusal", "by SimpleNamespace: it reads token ids"),
        # An encoder-only executor has no model_engine.
        ("no_model_engine", "requires a decoder-only generation model"),
        ("hidden_size",
         r"hidden size \(3\) does not match the model hidden size \(4\)"),
        ("past_prompt", "positions exceed the prompt length"),
        # The float16 limit, the largest bfloat16 below it, and 65536 in each.
        ("float32_at_limit", None),
        ("float32_above_limit", "float16 range"),
        ("bfloat16_below_limit", None),
        ("bfloat16_above_limit", "float16 range"),
        # A bfloat16 model: float32 rows up to its limit, and the float32 limit.
        ("float32_at_bfloat16_limit", None),
        ("float32_above_bfloat16_limit", "bfloat16 range"),
    ])
def test_prompt_embeds_admission(case: str, match: str | None) -> None:
    # Each rejection reaches the caller with its reason; the worker serves a
    # float16 model unless the case names bfloat16's limit.
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    worker = _prompt_embeds_worker(
        "bfloat16" if case.endswith("bfloat16_limit") else "float16")
    rows, prompt_len = torch.ones(2, 4), 2
    if case == "no_backend":
        worker.llm_args = None
    elif case.startswith("speculative_decoding"):
        # Refused until setup_engine records the engine's verdict (None admits).
        worker.llm_args.speculative_config = object()
        worker._speculative_prompt_embeds_reason = (
            None if case.endswith("admitted") else
            BaseWorker._speculative_prompt_embeds_reason)
    elif case == "attention_dp":
        worker.llm_args.parallel_config.enable_attention_dp = True
    elif case == "context_parallel":
        worker.llm_args.parallel_config.cp_size = 2
    elif case == "model_refusal":
        worker.engine.model_engine.model.prompt_embeds_config_unsupported_reason = (
            lambda: "it reads token ids")
    elif case == "no_model_engine":
        worker.engine = SimpleNamespace()
    elif case == "hidden_size":
        rows = torch.ones(2, 3)
    elif case == "past_prompt":
        prompt_len = 1
    else:
        value = {
            "float32_at_limit": 65504.0,
            "bfloat16_below_limit": 65280.0,
            "float32_at_bfloat16_limit": torch.finfo(torch.bfloat16).max,
            "float32_above_bfloat16_limit": torch.finfo(torch.float32).max,
        }.get(case, 65536.0)
        dtype = torch.float32 if case.startswith("float32") else torch.bfloat16
        rows = torch.tensor([[0.5, -value, 1.0, 2.0]], dtype=dtype)
    _, embeds = build_prompt_embeds(None, rows)
    request = GenerationRequest(list(range(prompt_len)),
                                SamplingParams(max_tokens=1),
                                prompt_embeds=embeds)
    if case == "no_rows":
        request.prompt_embeds = SimpleNamespace(embeds=None)
    if match is None:
        BaseWorker._check_prompt_embeds(worker, request)
    else:
        with pytest.raises(RequestRejectedError, match=match):
            BaseWorker._check_prompt_embeds(worker, request)


def _speculative_prompt_embeds_engine(
        draft_model: Any, target_manager_cls: type,
        draft_manager_cls: type | None) -> SimpleNamespace:
    """An engine with ``draft_model`` as its drafter.

    Managers are left unconstructed: only their class declarations are read.
    """
    model = SimpleNamespace(spec_worker=object(), draft_model=draft_model)
    return SimpleNamespace(
        model_engine=SimpleNamespace(model=model),
        kv_cache_manager=object.__new__(target_manager_cls),
        draft_kv_cache_manager=(None if draft_manager_cls is None else
                                object.__new__(draft_manager_cls)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("case, match", [
    ("mtp_eagle", None),
    ("separate_v2_draft_manager", None),
    ("ngram", "decoding mode NGRAM"),
    ("vanilla_mtp", "decoding mode MTP;"),
    ("dynamic_tree", "dynamic tree"),
    ("suffix_automaton", "suffix automaton"),
    ("relaxed_acceptance", "relaxed acceptance"),
    ("shared_target_kv", "over the target KV cache"),
    ("pipeline_parallel", "pipeline parallelism"),
    ("drafter_without_rows", "MTP drafter that does not read"),
    ("draft_manager_keys_ids", "draft KV cache manager \\(KVCacheManager\\)"),
    pytest.param("v1_target_and_draft", None, marks=pytest.mark.post_merge),
    ("mtp_inside_the_model", "MTP drafter that does not read"),
])
def test_speculative_prompt_embeds_allowlist(case: str,
                                             match: str | None) -> None:
    # Only one-model MTP-Eagle with a row-reading drafter admits
    # prompt_embeds; each other mode is named in the reason.
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.executor.base_worker import \
        _speculative_prompt_embeds_unsupported_reason
    from tensorrt_llm.llmapi.llm_args import (MTPDecodingConfig,
                                              NGramDecodingConfig,
                                              SAEnhancerConfig)

    config = {
        "ngram":
        lambda: NGramDecodingConfig(max_draft_len=3),
        "vanilla_mtp":
        lambda: MTPDecodingConfig(max_draft_len=3, use_mtp_vanilla=True),
        "dynamic_tree":
        lambda: MTPDecodingConfig(
            max_draft_len=3, use_dynamic_tree=True, dynamic_tree_max_topK=2),
        "suffix_automaton":
        lambda: MTPDecodingConfig(max_draft_len=3, sa_config=SAEnhancerConfig()
                                  ),
        "relaxed_acceptance":
        lambda: MTPDecodingConfig(max_draft_len=3,
                                  use_relaxed_acceptance_for_thinking=True),
    }.get(case, lambda: MTPDecodingConfig(max_draft_len=3))()
    if case == "shared_target_kv":
        config._use_shared_kv_cache = True
    llm_args = SimpleNamespace(
        speculative_config=config,
        parallel_config=SimpleNamespace(
            pp_size=2 if case == "pipeline_parallel" else 1))
    draft_model = {
        "mtp_inside_the_model": None,
        "drafter_without_rows": SimpleNamespace(takes_prompt_embeds_rows=False),
    }.get(case, SimpleNamespace(takes_prompt_embeds_rows=True))
    engine = _speculative_prompt_embeds_engine(
        draft_model,
        KVCacheManager if case == "v1_target_and_draft" else KVCacheManagerV2, {
            "separate_v2_draft_manager": KVCacheManagerV2,
            "draft_manager_keys_ids": KVCacheManager,
            "v1_target_and_draft": KVCacheManager,
        }.get(case))
    reason = _speculative_prompt_embeds_unsupported_reason(llm_args, engine)
    if match is None:
        assert reason is None
    else:
        assert re.search(match, reason), reason


@pytest.mark.cpu_only
def test_setup_engine_records_speculative_prompt_embeds_reason(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # The verdict is computed once from the built engine, and admission reads
    # it. A model that runs MTP inside its own forward (no draft model) starts.
    import tensorrt_llm._torch.pyexecutor.model_loader as model_loader
    import tensorrt_llm._torch.pyexecutor.py_executor_creator as creator
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    engine = SimpleNamespace(
        max_seq_len=None,
        model_engine=SimpleNamespace(
            model=SimpleNamespace(spec_worker=object(), draft_model=None)),
        kv_cache_manager=None,
        draft_kv_cache_manager=None)
    monkeypatch.setattr(BaseWorker, "_configure_device", lambda self: None)
    monkeypatch.setattr(model_loader, "construct_checkpoint_loader",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(creator, "create_py_executor", lambda **kwargs: engine)
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._backend = "pytorch"
    worker._hf_model_dir = None
    worker._tokenizer = None
    worker._resource_governor_queue = None
    worker._lora_config = None
    worker.llm_args = SimpleNamespace(
        speculative_config=MTPDecodingConfig(max_draft_len=3),
        parallel_config=SimpleNamespace(to_mapping=lambda: None, pp_size=1),
        checkpoint_loader=None,
        checkpoint_format=None,
        mx_config=None,
        checkpoint_io_policy=None,
        load_format=None,
        is_partial_model_loading=False,
        max_seq_len=None,
    )
    BaseWorker.setup_engine(worker)
    assert worker.engine is engine
    assert worker._speculative_prompt_embeds_reason == (
        "an MTP drafter that does not read prompt-embedding rows")


@pytest.mark.cpu_only
@pytest.mark.parametrize("request_type", ["context_only", "generation_only"])
@pytest.mark.parametrize(
    "v2", [True, pytest.param(False, marks=pytest.mark.post_merge)],
    ids=["v2", "v1"])
@pytest.mark.parametrize("schedule_style",
                         [None, "CONTEXT_FIRST", "GENERATION_FIRST"])
def test_prompt_embeds_disaggregated_deployment_checks(
        request_type: str, v2: bool, schedule_style: str | None) -> None:
    # Both roles pass the full checks under every schedule style; the V1
    # transceiver cannot key blocks by rows.
    # The generation role holds only the identity of float32 rows for a float16 model.
    from tensorrt_llm.disaggregated_params import (DisaggregatedParams,
                                                   DisaggScheduleStyle)
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    _, pe = build_prompt_embeds([1, 2, 3], torch.ones(3, 4))
    request = GenerationRequest(
        [1, 2, 3],
        SamplingParams(max_tokens=1),
        prompt_embeds=pe.identity_only()
        if request_type == "generation_only" else pe,
        disaggregated_params=DisaggregatedParams(
            request_type=request_type,
            schedule_style=None
            if schedule_style is None else DisaggScheduleStyle[schedule_style],
        ),
    )
    worker = _prompt_embeds_worker("float16", keys_rows=v2)
    if v2:
        BaseWorker._check_prompt_embeds(worker, request)
    else:
        with pytest.raises(RequestRejectedError,
                           match="use_kv_cache_manager_v2"):
            BaseWorker._check_prompt_embeds(worker, request)


@pytest.mark.cpu_only
@pytest.mark.parametrize("request_type", ["context_only", "generation_only"])
@pytest.mark.parametrize("candidates", [
    dict(n=2, top_k=4),
    dict(n=1, best_of=2, top_k=4),
    dict(n=2, use_beam_search=True),
    dict(use_beam_search=True, beam_width_array=[1, 2])
])
def test_prompt_embeds_generation_first_rejects_candidates(
        candidates: dict, request_type: str) -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    _, pe = build_prompt_embeds([1, 2, 3], torch.ones(3, 4))
    request = GenerationRequest(
        [1, 2, 3],
        SamplingParams(max_tokens=1, **candidates),
        prompt_embeds=pe,
        disaggregated_params=DisaggregatedParams(
            request_type=request_type,
            schedule_style=base_worker.DisaggScheduleStyle.GENERATION_FIRST))
    worker = _prompt_embeds_worker("float16", keys_rows=True)
    with pytest.raises(RequestRejectedError, match="only n=1 and best_of=1"):
        BaseWorker._check_prompt_embeds(worker, request)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "v2, connector, keys_rows",
    [(True, None, True),
     pytest.param(False, None, False, marks=pytest.mark.post_merge),
     (True, object(), False)],
    ids=["v2", "v1", "v2_connector"],
)
def test_prompt_embeds_cache_salt(v2: bool, connector: object | None,
                                  keys_rows: bool) -> None:
    # Where blocks are keyed by ids alone (V1, external KV stores) the salt scopes the prompt.
    import pickle

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
        KVCacheManagerV2
    from tensorrt_llm.inputs.prompt_embeds import (build_prompt_embeds,
                                                   prompt_embeds_cache_salt)

    _, pe = build_prompt_embeds([1, 2, 3], torch.ones(3, 4))
    params = SamplingParams(max_tokens=1)
    worker = SimpleNamespace(
        llm_args=SimpleNamespace(kv_connector_config=connector),
        _cache_manager_keys_rows=lambda: v2,
    )
    worker._kv_cache_keys_prompt_embeds = lambda: BaseWorker._kv_cache_keys_prompt_embeds(
        worker)
    plain = GenerationRequest([1, 2, 3], params, cache_salt="s")
    embeds = GenerationRequest([1, 2, 3],
                               params,
                               cache_salt="s",
                               prompt_embeds=pe)
    assert embeds.cache_salt == "s"
    assert BaseWorker._effective_cache_salt(worker, plain) == "s"
    salt = BaseWorker._effective_cache_salt(worker, embeds)
    assert salt == ("s" if keys_rows else prompt_embeds_cache_salt(
        "s", pe.digest))
    assert KVCacheManagerV2.keys_prompt_embeds_rows
    # A plain request cannot claim the derived salt of an embedding request.
    derived = prompt_embeds_cache_salt("s", pe.digest)
    claimed = GenerationRequest([1, 2, 3], params, cache_salt=derived)
    assert BaseWorker._effective_cache_salt(worker,
                                            claimed) not in (derived, None)
    restored = pickle.loads(pickle.dumps(embeds))
    assert torch.equal(restored.prompt_embeds.embeds, pe.embeds)
    assert restored.prompt_embeds.row_digests == pe.row_digests


@pytest.mark.cpu_only
@pytest.mark.parametrize("behind_proxy", [False, True])
def test_only_a_worker_behind_the_proxy_stores_no_result(
        behind_proxy: bool) -> None:
    """An RPC or Ray worker fails its pending requests by their results."""
    request = GenerationRequest(prompt_token_ids=[10, 11],
                                sampling_params=SamplingParams(max_tokens=1))
    request.set_id(7)
    worker = MagicMock(rank=0,
                       proxy_holds_results=behind_proxy,
                       postproc_queues=None,
                       enable_postprocess_parallel=False,
                       _results={},
                       _client_id_to_request_id={})
    worker._get_logprob_params = MethodType(BaseWorker._get_logprob_params,
                                            worker)
    worker._handle_background_error = MethodType(lambda self: None, worker)

    result = BaseWorker.submit(worker, request)

    assert (result is None) == behind_proxy
    assert worker._results == {7: result}


def _llm_response(client_id: int,
                  *,
                  final: bool = True,
                  prefill_only: bool = True,
                  perf_metrics: bool = False,
                  error: str | None = None,
                  context_logits: object = None,
                  prompt_rows: list[torch.Tensor] | None = None,
                  prompt_last_row: torch.Tensor | None = None) -> LlmResponse:
    result = None
    if error is None:
        py_result = SimpleNamespace(
            context_logits=context_logits,
            context_prompt_logprob_rows=prompt_rows,
            context_prompt_last_logprobs=prompt_last_row)
        result = LlmResult(b"serialized", py_result, is_final=final)
        result.ends_after_context = final and prefill_only
        result.return_perf_metrics = perf_metrics
    return LlmResponse(request_id=100 + client_id,
                       error_msg=error,
                       result=result,
                       client_id=client_id)


@pytest.mark.cpu_only
def test_other_ranks_pack_final_responses_and_the_leader_forwards_them(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Packing reads no perf metrics, which would deserialize the result.
    monkeypatch.setattr(base_worker, "get_metrics_dict",
                        Mock(side_effect=AssertionError))
    # The leader finishes these itself: only the final response of a request
    # that ended after its context pass and asked for no perf metrics is packed.
    kept = [(104, _llm_response(4, final=False)),
            (105, _llm_response(5, error="boom")),
            (106, _llm_response(6, context_logits="logits")),
            (107, _llm_response(7, prefill_only=False)),
            (108, _llm_response(8, perf_metrics=True))]

    pairs = base_worker.pack_final_responses([(101, _llm_response(1)), *kept,
                                              (103, _llm_response(3))])

    assert pairs[:5] == kept
    (_, packed), = pairs[5:]
    assert packed.client_ids == [1, 3]
    first, second = pickle.loads(packed.payload)
    assert type(first) is LlmResponse and type(second) is LlmResponse
    assert first.client_id == 1 and first.result.is_final
    assert second.client_id == 3
    assert base_worker.pack_final_responses(kept) == kept

    sent = []
    worker = SimpleNamespace(
        enable_postprocess_parallel=False,
        postproc_config=SimpleNamespace(num_postprocess_workers=0),
        frontend_result_queues=None,
        result_queue=SimpleNamespace(put=sent.append),
        _has_background_error=lambda: False,
        _results={
            1: None,
            3: None,
            9: None
        },
        _client_id_to_request_id={
            1: 101,
            3: 103,
            9: 109
        })
    worker._results_lock = RLock()
    worker._streaming_clients = None
    worker._pop_result = MethodType(BaseWorker._pop_result, worker)

    AwaitResponseHelper(worker).handle_for_ipc_batched([packed])

    assert sent == [[packed]]
    assert worker._results == {9: None}
    assert worker._client_id_to_request_id == {9: 109}

    # A queued background error answers the requests of the next batch instead.
    sent.clear()
    errors = Queue()
    errors.put(RuntimeError("background boom"))
    worker._error_queue = errors
    worker._has_background_error = lambda: not errors.empty()
    worker._results = {1: None, 3: None, 9: None}
    worker._client_id_to_request_id = {1: 101, 3: 103, 9: 109}

    AwaitResponseHelper(worker).handle_for_ipc_batched([packed, packed])

    assert sent == [[
        ErrorResponse(1, "background boom", 101),
        ErrorResponse(3, "background boom", 103), packed
    ]]
    assert worker._results == {9: None}
    assert worker._client_id_to_request_id == {9: 109}


@pytest.mark.cpu_only
def test_leader_sends_packed_finals_after_the_rest_of_a_drain(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A request's streamed chunk reaches the proxy before its packed final."""
    monkeypatch.setattr(base_worker, "get_metrics_dict", lambda response: {})
    channel = ResponseChannel()
    chunk = _llm_response(2, final=False)
    # Request 1 finishes, then request 2 streams a chunk and finishes, each in
    # an iteration of its own and all before the leader drains its channel.
    for responses in ([(101, _llm_response(1))], [(102, chunk)],
                      [(102, _llm_response(2))]):
        channel.publish(base_worker.pack_final_responses(responses))
    drained = channel.await_any(0, is_shutdown=lambda: False)

    sent = []
    worker = SimpleNamespace(
        enable_postprocess_parallel=False,
        postproc_config=SimpleNamespace(num_postprocess_workers=0),
        frontend_result_queues=None,
        result_queue=SimpleNamespace(put=sent.append),
        _refused_client_ids=set(),
        _has_background_error=lambda: False,
        _results={
            1: None,
            2: None
        },
        _client_id_to_request_id={
            1: 101,
            2: 102
        })
    worker._results_lock = RLock()
    worker._streaming_clients = None
    worker._pop_result = MethodType(BaseWorker._pop_result, worker)

    AwaitResponseHelper(worker).handle_for_ipc_batched(drained)

    (batch, ) = sent
    order = [getattr(response, "client_ids", response) for response in batch]
    assert order == [chunk, [1], [2]]
    assert not worker._results


def _make_disagg_worker(
    kv_cache_transceiver: object | None = None,
) -> tuple[BaseWorker, ExecutorRequestQueue]:
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 8, False, 0)
    worker = object.__new__(BaseWorker)
    worker.rank = 0
    worker.doing_shutdown = True
    worker.proxy_holds_results = False
    worker.postproc_queues = None
    worker.postproc_config = SimpleNamespace(enabled=False)
    worker._lora_manager = None
    worker.mapping = Mapping()
    worker.max_seq_len = 128
    worker._results = {}
    worker._client_id_to_request_id = {}
    worker._last_client_id = 0
    worker.start = lambda: None
    worker._handle_background_error = MethodType(lambda self: None, worker)
    worker._get_logprob_params = lambda req: None
    worker.engine = SimpleNamespace(
        is_generation_model=True,
        kv_cache_transceiver=kv_cache_transceiver,
        enqueue_request=queue.enqueue_request,
    )
    return worker, queue


@pytest.mark.cpu_only
@pytest.mark.parametrize("request_type", ["generation_only", "context_only"])
def test_submit_rejects_disaggregated_request_type_without_transceiver(
        request_type: str) -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    worker, queue = _make_disagg_worker(kv_cache_transceiver=None)
    rejected = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
        disaggregated_params=DisaggregatedParams(request_type=request_type),
    )
    with pytest.raises(RequestError, match="kv_cache_transceiver is disabled"):
        worker.submit(rejected)

    assert worker._results == {}
    assert worker._client_id_to_request_id == {}
    assert queue.get_request_queue_size() == 0

    plain = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
    )
    ctrl = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
        disaggregated_params=DisaggregatedParams(
            request_type="context_and_generation"),
    )
    assert worker.submit(plain) is not None
    assert worker.submit(ctrl) is not None
    assert queue.get_request_queue_size() == 2
    plain_item = queue.request_queue.get_nowait()
    ctrl_item = queue.request_queue.get_nowait()
    assert (plain_item.request.request_type ==
            RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)
    assert (ctrl_item.request.request_type ==
            RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)


@pytest.mark.cpu_only
def test_enqueue_wraps_invalid_disaggregated_params_as_request_error() -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    worker, queue = _make_disagg_worker(kv_cache_transceiver=object())

    missing_type = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
        disaggregated_params=DisaggregatedParams(request_type=None),
    )
    with pytest.raises(RequestError, match="Unknown request type"):
        worker.submit(missing_type)

    missing_ctx_id = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only"),
    )
    with pytest.raises(RequestError, match="ContextPhaseParams"):
        worker.submit(missing_ctx_id)

    assert worker._results == {}
    assert queue.get_request_queue_size() == 0

    valid_ctx = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )
    valid_gen = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, end_id=2),
        disaggregated_params=DisaggregatedParams(request_type="generation_only",
                                                 ctx_request_id=7),
    )
    assert worker.submit(valid_ctx) is not None
    assert worker.submit(valid_gen) is not None
    assert queue.get_request_queue_size() == 2
    ctx_item = queue.request_queue.get_nowait()
    gen_item = queue.request_queue.get_nowait()
    assert ctx_item.request.request_type == RequestType.REQUEST_TYPE_CONTEXT_ONLY
    assert gen_item.request.request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY
    assert gen_item.request.context_phase_params is not None
    assert gen_item.request.context_phase_params.req_id == 7
