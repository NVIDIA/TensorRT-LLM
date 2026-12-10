# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib
import importlib.util
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import (LlmRequest,
                                                        LlmRequestState,
                                                        LlmResponse, LlmResult,
                                                        PyResult)
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.bindings.internal.batch_manager import LlmRequestType
from tensorrt_llm.llmapi.mpi_session import MpiPoolSession

# isort: off
from utils.llm_data import llm_models_root
from utils.util import skip_single_gpu
# isort: on

from tensorrt_llm.executor import base_worker
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.postproc_worker import PostprocWorker
from tensorrt_llm.executor.rank_failure_requests import RankFailureError
from tensorrt_llm.executor.request import GenerationRequest, LoRARequest
from tensorrt_llm.executor.result import GenerationResult, LogProbsResult
from tensorrt_llm.executor.rpc_proxy_mixin import RpcExecutorMixin
from tensorrt_llm.executor.utils import ErrorResponse, RequestError
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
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
    monkeypatch.setattr("tensorrt_llm.executor.result._build_perf_metrics_dict",
                        lambda value: value)

    wrapped = base_worker._maybe_wrap_response(
        SimpleNamespace(_results=results), response)

    if return_metrics is False:
        assert wrapped is response
        deserialize.assert_not_called()
    else:
        assert wrapped.request_perf_metrics is metrics
        deserialize.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("drop_context_logits", [False, True])
@pytest.mark.parametrize("simple", [False, True])
def test_prompt_logprobs_computation_and_streaming_cache(
        monkeypatch, streaming, drop_context_logits, simple):
    prompt_logprobs = [-0.5, -0.25, -0.125] if simple else [{11: "logprob"}]
    logits = object()
    calls = []

    def compute(k, context_logits, prompt_token_ids, *, simple_prompt_logprobs):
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

    def unexpected_compute(*args, **kwargs):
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
    assert base_worker._get_logprobs(worker, response) is None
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

    def unexpected_compute(*args, **kwargs):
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
    generation_result._cached_prompt_logprobs = cached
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
def test_successful_terminal_response_still_requires_prompt_logits() -> None:
    """Missing requested logits are tolerated only for cancelled sequences."""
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
    with pytest.raises(AssertionError, match="context_logits must not be None"):
        base_worker._maybe_wrap_response(worker, response)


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
            "lora_request": type("LoraRequest", (), {"adapter_id": 999})(),
        })()

    with pytest.raises(RequestError,
                       match="Failed to load LoRA adapter: bad adapter"):
        worker._enqueue_request(request)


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
    with patch("tensorrt_llm.executor.base_worker.logger.warning") as warning:
        with pytest.raises(RequestError, match="ID 7 is already bound"):
            worker._enqueue_request(
                SimpleNamespace(id=1,
                                prompt_adapter_request=None,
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
    result = _get_logprobs(worker, response)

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
        cached_result = _get_logprobs(worker, response)
        assert cached_result.prompt is result.prompt


@pytest.mark.cpu_only
def test_generation_logprobs_need_no_worker_recomputation():
    from tensorrt_llm.executor.base_worker import _get_logprobs

    worker = SimpleNamespace(
        _results={7: SimpleNamespace(_logprob_params=None)})
    # Generation logprobs come directly from the sampler's response tensors.
    response = SimpleNamespace(client_id=7,
                               result=SimpleNamespace(is_final=False))
    assert _get_logprobs(worker, response) is None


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
    with pytest.raises(RequestError, match="Prompt adapters are not supported"):
        BaseWorker._enqueue_request(SimpleNamespace(), request)

    worker = MagicMock(rank=0,
                       _results={},
                       _client_id_to_request_id={},
                       _handle_background_error=None)
    worker._get_logprob_params.return_value = None
    worker._enqueue_request.side_effect = lambda req, **kwargs: BaseWorker._enqueue_request(
        worker, req, **kwargs)
    with pytest.raises(RequestError, match="Prompt adapters are not supported"):
        BaseWorker.submit(worker, request)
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

    def enqueue(req: GenerationRequest, **kwargs) -> int:
        assert worker._results[req.id]._generation_request is req
        if error is not None:
            raise error
        return 70

    worker._enqueue_request.side_effect = enqueue
    if error is not None:
        with pytest.raises(error_type, match="enqueue failed") as exc_info:
            BaseWorker.submit(worker, request)
        assert exc_info.value is error
        assert worker._results == {8: peer_result}
        assert worker._client_id_to_request_id == {8: 80}
    else:
        result = BaseWorker.submit(worker, request)
        assert worker._results == {7: result, 8: peer_result}
        assert worker._client_id_to_request_id == {7: 70, 8: 80}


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
    source = Path(base_worker.__file__).parent / "ray" / "executor.py"
    spec = importlib.util.spec_from_file_location(
        "tensorrt_llm.executor.ray._submit_test", source)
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
        with pytest.raises(RequestError,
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

    assert worker._enqueue_request(request) == 42
    assert len(captured) == 1
    envelope = captured[0]
    assert isinstance(envelope, ExecutorRequest)
    assert not hasattr(envelope.request, "py_logprobs_mode")
    restored = pickle.loads(pickle.dumps(envelope))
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


def _ipc_worker(monkeypatch, fault_tolerance=True):
    """Return the executor worker of rank 0 past its startup and its response helper.

    The worker has two postprocessing workers. A request's responses go to its
    postprocessing worker and its errors go to the result queue.
    """
    monkeypatch.setattr(
        base_worker, "GenerationResult",
        lambda request, **kwargs: SimpleNamespace(
            _params_transmitted=False,
            _streaming=True,
            sampling_params="sampling params",
            postproc_params="postproc params",
            disaggregated_params=None,
        ))
    monkeypatch.setattr(base_worker, "_maybe_wrap_response",
                        lambda worker, response: response)
    worker = BaseWorker(llm_args=TorchLlmArgs(
        model="dummy",
        enable_wide_ep_fault_tolerance=fault_tolerance,
        enable_attention_dp=True,
        tensor_parallel_size=2,
        max_seq_len=4096,
        moe_config={"load_balancer": {
            "num_slots": 4
        }},
    ))
    worker.doing_shutdown = True  # Nothing to shut down at exit.
    worker.rank = 0
    worker.engine = SimpleNamespace(_can_enqueue_cancellation=lambda: True,
                                    cancel_request=Mock())
    worker.start = Mock()
    worker._get_logprob_params = Mock(return_value=None)
    worker._handle_background_error = Mock()
    worker._has_background_error = Mock(return_value=False)
    # The engine numbers the enqueued requests from 100 on.
    worker._enqueue_request = Mock(side_effect=range(100, 200))
    worker.postproc_config = SimpleNamespace(num_postprocess_workers=2,
                                             enabled=True)
    worker.postproc_queues = [Mock(), Mock()]
    worker.frontend_result_queues = None
    worker.result_queue = Mock()
    return worker, base_worker.AwaitResponseHelper(worker)


def _submit(worker, client_id, multimodal_params=None):
    request = SimpleNamespace(id=client_id,
                              streaming=False,
                              sampling_params=SamplingParams(),
                              multimodal_params=multimodal_params,
                              disaggregated_params=None)
    worker.submit(request)
    return request


def _sent(worker):
    """Map each client id to the outputs and error types that reached the client."""
    sent = {}
    for postproc_queue in worker.postproc_queues:
        for (batch, ), _ in postproc_queue.put.call_args_list:
            for item in batch:
                sent.setdefault(item.rsp.client_id, []).append(
                    ("output", item.sampling_params))
    for (batch, ), _ in worker.result_queue.put.call_args_list:
        for error in batch:
            assert isinstance(error, ErrorResponse)
            sent.setdefault(error.client_id, []).append(
                ("error", type(error.error_msg)))
    return sent


def _output(client_id, final=False):
    return LlmResponse(request_id=1,
                       result=SimpleNamespace(is_final=final),
                       client_id=client_id)


def _ended_by_rank_failure(client_id, request_id, resubmit=True):
    """Return the RankFailureError response of the client's request ``request_id``."""
    return LlmResponse(request_id=request_id,
                       error_msg=RankFailureError(resubmit=resubmit),
                       client_id=client_id)


@pytest.mark.cpu_only
def test_worker_reenqueues_unanswered_failed_request(monkeypatch):
    """Check that a request a rank failure ended is resubmitted at each failure while it has no response.

    A later rank failure can fail a request id again that a resubmit replaced; that error does not
    resubmit the request a second time.
    """
    worker, helper = _ipc_worker(monkeypatch)
    requests = {client_id: _submit(worker, client_id) for client_id in (7, 8)}
    helper.handle_for_ipc_batched([_output(8), _ended_by_rank_failure(7, 100)])
    assert worker._enqueue_request.call_args_list[-1].args == (requests[7], )
    assert worker.outstanding_requests() == {102: 7, 101: 8}
    assert _sent(worker) == {8: [("output", "sampling params")]}

    helper.handle_for_ipc_batched([_output(7), _ended_by_rank_failure(8, 101)])
    assert _sent(worker) == {
        # The first response of the resubmitted request.
        7: [("output", "sampling params")],
        8: [("output", "sampling params"), ("error", RankFailureError)],
    }
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 102)])
    assert _sent(worker)[7][-1] == ("error", RankFailureError)
    assert worker._enqueue_request.call_count == 3

    _submit(worker, 9)
    helper.handle_for_ipc_batched([_ended_by_rank_failure(9, 103)])
    # A second rank failure fails the replaced request id again and the resubmitted one.
    helper.handle_for_ipc_batched(
        [_ended_by_rank_failure(9, 103),
         _ended_by_rank_failure(9, 104)])
    assert 9 not in _sent(worker)
    assert worker._enqueue_request.call_count == 6
    assert worker.outstanding_requests() == {105: 9}
    # Every error that reached a client belongs to a request no rank holds.
    worker.engine.cancel_request.assert_not_called()


@pytest.mark.cpu_only
def test_worker_resubmits_request_keeping_its_id_once(monkeypatch):
    """Check that a request whose resubmit keeps its request id is resubmitted once.

    A disaggregated request keeps its request id, so a later failure of that id cannot be told
    from a failure of the request it replaced; resubmitting again could run it twice. That later
    failure may have counted the resubmit as lost while it waited in rank 0's queue, so the error
    that reaches the client cancels it and the worker drops what the resubmit still sends.
    """
    worker, helper = _ipc_worker(monkeypatch)
    worker._enqueue_request = Mock(return_value=100)
    _submit(worker, 7)
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 100)])
    assert worker._enqueue_request.call_count == 2
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 100)])
    assert worker._enqueue_request.call_count == 2
    assert _sent(worker) == {7: [("error", RankFailureError)]}
    worker.engine.cancel_request.assert_called_once_with(100)
    helper.handle_for_ipc_batched([_output(7), _output(7, final=True)])
    assert _sent(worker) == {7: [("error", RankFailureError)]}
    assert 7 not in worker._refused_client_ids


@pytest.mark.cpu_only
def test_worker_reenqueues_multimodal_input(monkeypatch):
    """Check that a multimodal request is resubmitted with its multimodal input."""
    worker, helper = _ipc_worker(monkeypatch)
    multimodal_input = object()
    params = SimpleNamespace(multimodal_input=multimodal_input)
    enqueued = []

    def enqueue(request, **kwargs):
        # The enqueue consumes the multimodal input.
        enqueued.append((request.multimodal_params,
                         request.multimodal_params.multimodal_input))
        request.multimodal_params.multimodal_input = None
        return 100 + len(enqueued)

    worker._enqueue_request = Mock(side_effect=enqueue)
    request = _submit(worker, 7, multimodal_params=params)
    del request.multimodal_params
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 101)])
    assert enqueued == [(params, multimodal_input)] * 2
    assert _sent(worker) == {}
    assert worker.outstanding_requests() == {102: 7}
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 102)])
    assert enqueued == [(params, multimodal_input)] * 3
    assert worker.outstanding_requests() == {103: 7}


def _engine_request(client_id, prompt, max_tokens):
    return LlmRequest(request_id=100,
                      client_id=client_id,
                      max_new_tokens=max_tokens,
                      input_tokens=prompt,
                      sampling_config=SamplingParams()._get_sampling_config(),
                      is_streaming=True,
                      exclude_input_from_output=True)


def _stream(request, tokens, final=False):
    """Return the responses of ``request`` streaming ``tokens``; the last one ends it if ``final``."""
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    responses = []
    for index, token in enumerate(tokens):
        request.add_new_token(token, 0)
        if final and index == len(tokens) - 1:
            request.finish_by_reason(FinishReason.LENGTH)
        responses.append(request.create_response())
    return responses


def _streaming_request(client_id, **sampling):
    request = GenerationRequest(prompt_token_ids=[10, 11, 12],
                                sampling_params=SamplingParams(**sampling),
                                streaming=True)
    request.set_id(client_id)
    return request


@pytest.mark.cpu_only
def test_worker_continues_streamed_request_after_rank_failure(monkeypatch):
    """Check that a streamed request a rank failure ended continues after the tokens its client has.

    The continuation's prompt is the prompt plus the tokens sent, it generates the tokens left, and
    its client receives the same tokens as without the failure. A second rank failure, which also
    fails the replaced request id again, continues the continuation once more.
    """
    worker, helper = _ipc_worker(monkeypatch)
    request = _streaming_request(7, max_tokens=8, min_tokens=4)
    worker.submit(request)
    sent = _stream(_engine_request(7, [10, 11, 12], 8), [20, 21, 22])
    for response in sent:
        helper.handle_for_ipc_batched([response])
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 100)])
    continuation, = worker._enqueue_request.call_args.args
    params = continuation.sampling_params
    assert continuation.id == 7
    assert continuation.prompt_token_ids == [10, 11, 12, 20, 21, 22]
    assert (params.max_tokens, params.min_tokens) == (5, 1)
    assert request.prompt_token_ids == [10, 11, 12]
    assert (request.sampling_params.max_tokens,
            request.sampling_params.min_tokens) == (8, 4)
    # The client has the sampling params since the first output.
    assert _sent(worker) == {
        7: [("output", "sampling params"), ("output", None), ("output", None)]
    }
    assert worker.outstanding_requests() == {101: 7}

    more = _stream(
        _engine_request(7, continuation.prompt_token_ids, params.max_tokens),
        [23, 24])
    for response in more:
        helper.handle_for_ipc_batched([response])
    helper.handle_for_ipc_batched(
        [_ended_by_rank_failure(7, 100),
         _ended_by_rank_failure(7, 101)])
    second, = worker._enqueue_request.call_args.args
    assert worker._enqueue_request.call_count == 3
    assert second.prompt_token_ids == [10, 11, 12, 20, 21, 22, 23, 24]
    assert (second.sampling_params.max_tokens,
            second.sampling_params.min_tokens) == (3, 0)
    assert _sent(worker) == {
        7: [("output", "sampling params")] + [("output", None)] * 4
    }
    assert worker.outstanding_requests() == {102: 7}

    result = GenerationResult(request)
    rest = _stream(_engine_request(7, second.prompt_token_ids,
                                   second.sampling_params.max_tokens),
                   [25, 26, 27],
                   final=True)
    for response in [*sent, *more, *rest]:
        result._handle_response(response)
    assert result.finished
    assert result.outputs[0].token_ids == [20, 21, 22, 23, 24, 25, 26, 27]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    ["two_sequences", "logits", "logprobs", "perf_metrics", "not_streaming"])
def test_worker_fails_request_it_cannot_continue(monkeypatch, case):
    """Check that a request a continuation cannot finish gets its RankFailureError after output.

    With logprobs, even only the sampled token's (0), the client's cumulative log probability
    would restart with a continuation; with perf metrics, the client's would time only the
    continuation.
    """
    worker, helper = _ipc_worker(monkeypatch)
    sampling = {
        "two_sequences": {
            "n": 2,
            "temperature": 1.0
        },
        "logits": {
            "return_generation_logits": True
        },
        "logprobs": {
            "logprobs": 0
        },
        "perf_metrics": {
            "return_perf_metrics": True
        },
        "not_streaming": {},
    }[case]
    request = _streaming_request(7, max_tokens=8, **sampling)
    request.streaming = case != "not_streaming"
    worker.submit(request)
    helper.handle_for_ipc_batched(
        _stream(_engine_request(7, [10, 11, 12], 8), [20]))
    helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 100)])
    assert worker._enqueue_request.call_count == 1
    assert _sent(worker) == {
        7: [("output", "sampling params"), ("error", RankFailureError)]
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", [
    "cancelled", "cancelled_during_enqueue", "flag_off", "waits_for_replacement"
])
def test_worker_ends_request_after_rank_failure(monkeypatch, case):
    """Check that a request a rank failure ended is not resubmitted.

    Its client cancelled it, before or during the resubmit, it cannot run before a replacement
    joins, or the flag is off.
    """
    worker, helper = _ipc_worker(monkeypatch,
                                 fault_tolerance=case != "flag_off")
    worker.engine = Mock(**{"can_enqueue_requests.return_value": True})
    _submit(worker, 7)
    during_enqueue = case == "cancelled_during_enqueue"
    if during_enqueue:
        worker._enqueue_request.side_effect = lambda request, **kwargs: (
            worker.abort_request(7), 101)[1]
    elif case == "cancelled":
        worker.abort_request(7)
    helper.handle_for_ipc_batched([
        _ended_by_rank_failure(7, 100, resubmit=case != "waits_for_replacement")
    ])
    if during_enqueue:
        assert worker.engine.cancel_request.call_args.args == (101, )
        assert _sent(worker) == {}
    else:
        assert worker._enqueue_request.call_count == 1
        assert _sent(worker) == {7: [("error", RankFailureError)]}


@pytest.mark.cpu_only
def test_worker_sends_response_whose_request_a_cancel_stops_tracking(
        monkeypatch):
    """Check that a client cancel racing a request's last tracked response does not fail it.

    The response thread looks the request up, then stops tracking it; the cancel, on another
    thread, stops tracking it between the two.
    """
    worker, helper = _ipc_worker(monkeypatch)
    worker.engine = Mock(**{"can_enqueue_requests.return_value": True})
    _submit(worker, 7)
    rank_failure_requests = worker._rank_failure_requests

    class CancelledAfterLookup(dict):

        def get(self, client_id, default=None):
            tracked = super().get(client_id, default)
            worker.abort_request(client_id)
            return tracked

    rank_failure_requests._tracked = CancelledAfterLookup(
        rank_failure_requests._tracked)
    helper.handle_for_ipc_batched([_output(7)])
    assert worker.engine.cancel_request.call_args.args == (100, )
    assert _sent(worker) == {7: [("output", "sampling params")]}
    assert rank_failure_requests._tracked == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize("same_batch", [True, False])
@pytest.mark.parametrize("resubmit", [True, False])
def test_worker_withholds_rank_failure_after_final_response(
        monkeypatch, resubmit, same_batch):
    """Check that a request's RankFailureError after its final response does not reach the client.

    Rank 0 fails the requests that were outstanding when it read them, so a request that got its
    final response meanwhile still gets the error.
    """
    worker, helper = _ipc_worker(monkeypatch)
    _submit(worker, 7)
    responses = [
        _output(7, final=True),
        _ended_by_rank_failure(7, 100, resubmit=resubmit)
    ]
    if same_batch:
        helper.handle_for_ipc_batched(responses)
    else:
        for response in responses:
            helper.handle_for_ipc_batched([response])
    assert _sent(worker) == {7: [("output", "sampling params")]}
    assert worker._enqueue_request.call_count == 1
    assert worker.outstanding_requests() == {}


@pytest.mark.cpu_only
def test_worker_fails_request_before_id_stored(monkeypatch):
    """Check that a request a rank failure ended before its submit returned is not resubmitted."""
    worker, helper = _ipc_worker(monkeypatch)

    def enqueue(request, **kwargs):
        if worker._enqueue_request.call_count == 1:
            helper.handle_for_ipc_batched([_ended_by_rank_failure(7, 100)])
        return 99 + worker._enqueue_request.call_count

    worker._enqueue_request.side_effect = enqueue
    _submit(worker, 7)
    assert worker._enqueue_request.call_count == 1
    assert _sent(worker) == {7: [("error", RankFailureError)]}
    # The submit stored the request id after the error, so the id stays without a result.
    assert worker._client_id_to_request_id == {7: 100}
    assert worker.outstanding_requests() == {}


@pytest.mark.cpu_only
def test_resubmit_stores_the_new_request_id(monkeypatch):
    """Check that a resubmit enqueues the request again only while its result is pending."""
    worker, _ = _ipc_worker(monkeypatch, fault_tolerance=False)
    request = _submit(worker, 7)
    assert worker.resubmit(7, request)
    assert worker._enqueue_request.call_args.args == (request, )
    assert worker._client_id_to_request_id == {7: 101}
    worker._enqueue_request.side_effect = RequestError("shutting down")
    assert not worker.resubmit(7, request)
    assert worker._client_id_to_request_id == {7: 101}
    worker._results.pop(7)
    assert not worker.resubmit(7, request)


def _set_up_engine(monkeypatch, worker, rank_failure_recovery):
    """Set up the worker's engine, whose rank failure recovery is ``rank_failure_recovery``."""
    engine = SimpleNamespace(max_seq_len=None,
                             rank_failure_recovery=rank_failure_recovery)
    # Patching create_py_executor first imports py_executor_creator, so that
    # module keeps the real construct_checkpoint_loader after the test.
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor_creator.create_py_executor",
        Mock(return_value=engine))
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.model_loader.construct_checkpoint_loader",
        Mock())
    worker._configure_device = Mock()
    worker.setup_engine()
    assert worker.engine is engine


@pytest.mark.cpu_only
@pytest.mark.parametrize("fault_tolerance", [True, False])
def test_worker_gives_engine_its_outstanding_requests(monkeypatch,
                                                      fault_tolerance):
    """Check that the engine's rank failure recovery, if any, reads the outstanding requests."""
    worker, _ = _ipc_worker(monkeypatch, fault_tolerance=fault_tolerance)
    recovery = Mock() if fault_tolerance else None
    _set_up_engine(monkeypatch, worker, recovery)
    if fault_tolerance:
        _submit(worker, 7)
        recovery.set_outstanding_requests.assert_called_once()
        outstanding, = recovery.set_outstanding_requests.call_args.args
        assert outstanding() == {100: 7}


def _worker_enqueueing_to_engine(monkeypatch):
    """Return the worker, the outstanding requests its engine's rank failure recovery reads, and request 7.

    The worker prepares a request and enqueues it to the engine, which numbers
    the requests from 100 on. Preparing request 7 loads its LoRA adapter.
    """
    worker, _ = _ipc_worker(monkeypatch)
    recovery = Mock()
    _set_up_engine(monkeypatch, worker, recovery)
    outstanding, = recovery.set_outstanding_requests.call_args.args
    del worker._enqueue_request
    worker.engine.is_generation_model = True
    worker.engine.enqueue_request = Mock(side_effect=range(100, 200))
    worker._lora_manager = Mock(cpp_lora_config={"3": None})
    worker._load_lora_adapter = Mock()
    lora_request = LoRARequest("adapter", 3, "/adapter")
    request = GenerationRequest([10, 11],
                                SamplingParams(max_tokens=1),
                                lora_request=lora_request)
    return worker, outstanding, request.set_id(7)


@pytest.mark.cpu_only
def test_submit_without_fault_tolerance_does_not_track_the_enqueue(monkeypatch):
    """Check that a submit with fault tolerance off does not track its enqueue as in progress."""
    worker, _ = _ipc_worker(monkeypatch, fault_tolerance=False)
    _set_up_engine(monkeypatch, worker, None)
    del worker._enqueue_request
    worker.engine.is_generation_model = True
    worker.engine.enqueue_request = Mock(return_value=100)
    worker._enqueue_in_progress = Mock(wraps=worker._enqueue_in_progress)
    worker.submit(
        GenerationRequest([10, 11], SamplingParams(max_tokens=1)).set_id(7))
    worker._enqueue_in_progress.assert_not_called()
    assert worker._client_id_to_request_id == {7: 100}


def _start(function, *args):
    """Call ``function(*args)`` on a thread; return the thread and a list that gets the result.

    The list gets the RequestError that the call raises instead.
    """
    outcome = []

    def call():
        try:
            outcome.append(function(*args))
        except RequestError as error:
            outcome.append(error)

    thread = Thread(target=call, daemon=True)
    thread.start()
    return thread, outcome


@pytest.mark.cpu_only
@pytest.mark.parametrize("resubmit", [False, True])
def test_outstanding_requests_do_not_wait_for_a_request_in_preparation(
        monkeypatch, resubmit):
    """Check that the outstanding requests do not wait for an enqueue that prepares its request.

    Preparing a request, such as loading its LoRA adapter from disk, may take
    long, and the executor cannot take the request before it is prepared. The
    rank failure recovery reads the outstanding requests without it.
    """
    worker, outstanding, request = _worker_enqueueing_to_engine(monkeypatch)
    if resubmit:
        worker.submit(request)
    preparing, prepared = Event(), Event()

    def load_lora_adapter(lora_request):
        preparing.set()
        prepared.wait()

    worker._load_lora_adapter = load_lora_adapter
    enqueue, _ = _start(
        partial(worker.resubmit, 7) if resubmit else worker.submit, request)
    try:
        assert preparing.wait(timeout=5)
        reader, read = _start(outstanding)
        reader.join(timeout=5)
        assert not reader.is_alive()
        assert read == [{100: 7} if resubmit else {}]
    finally:
        prepared.set()
    enqueue.join(timeout=5)
    assert not enqueue.is_alive()
    assert outstanding() == {101 if resubmit else 100: 7}


@pytest.mark.cpu_only
@pytest.mark.parametrize("enqueued", [True, False])
@pytest.mark.parametrize("resubmit", [False, True])
def test_outstanding_requests_wait_for_an_enqueue_in_progress(
        monkeypatch, resubmit, enqueued):
    """Check that the outstanding requests include an enqueue in progress.

    The executor may take a request, and the request's rank may fail, before
    the submit or resubmit stores the request id. The rank failure recovery
    then reads the outstanding requests on the executor thread and must find
    the request under that id, so that it ends the request with a rank failure
    error. A failed enqueue stores no request id and does not keep the
    recovery waiting.
    """
    worker, outstanding, request = _worker_enqueueing_to_engine(monkeypatch)
    if resubmit:
        worker.submit(request)
    taken, release = Event(), Event()
    number = worker.engine.enqueue_request

    def enqueue_request(executor_request):
        # The executor can take the request before the enqueue returns its id.
        taken.set()
        release.wait()
        if not enqueued:
            raise RuntimeError("enqueue failed")
        return number(executor_request)

    worker.engine.enqueue_request = enqueue_request
    enqueue, _ = _start(
        partial(worker.resubmit, 7) if resubmit else worker.submit, request)
    try:
        assert taken.wait(timeout=5)
        reader, read = _start(outstanding)
        reader.join(timeout=0.1)
        assert reader.is_alive()
    finally:
        release.set()
    reader.join(timeout=5)
    enqueue.join(timeout=5)
    assert not reader.is_alive()
    assert not enqueue.is_alive()
    if enqueued:
        assert read == [{101 if resubmit else 100: 7}]
    else:
        # A failed resubmit keeps the request id of the first enqueue.
        assert read == [{100: 7} if resubmit else {}]
        assert worker._client_id_to_request_id == ({7: 100} if resubmit else {})


@pytest.mark.cpu_only
@pytest.mark.parametrize("route",
                         ["error_queue", "postprocessing", "in_process"])
def test_rank_failure_error_after_final_response_is_dropped(monkeypatch, route):
    """Check that a rank failure error that follows a request's final response is dropped.

    Rank 0 fails the requests that no active rank holds after a rank failure,
    including request 7, whose final response the worker thread has not handled
    yet. That response comes first and ends request 7; request 8 had none, and
    its error is not resubmittable, so its client gets it on every route.
    """
    worker, helper = _ipc_worker(monkeypatch)
    _submit(worker, 7)
    _submit(worker, 8)
    final = LlmResponse(request_id=100,
                        result=LlmResult(b"",
                                         PyResult(prompt_len=1,
                                                  max_new_tokens=1),
                                         is_final=True),
                        client_id=7)
    responses = [
        final,
        LlmResponse(request_id=100, error_msg=RankFailureError(), client_id=7),
        LlmResponse(request_id=101,
                    error_msg=RankFailureError(resubmit=False),
                    client_id=8),
    ]
    if route == "in_process":
        worker.result_queue = None
        queues = [Queue(), Queue()]
        worker._results[7].queue, worker._results[8].queue = queues
        helper.handle_for_worker(responses)
        delivered = [
            queue.get_nowait() for queue in queues for _ in range(queue.qsize())
        ]
    else:
        if route == "postprocessing":
            worker.result_queue = None
        helper.handle_for_ipc_batched(responses)
        queues = [*worker.postproc_queues, worker.result_queue]
        delivered = [
            item.rsp if isinstance(item, PostprocWorker.Input) else item
            for queue in queues if queue is not None
            for call in queue.put.call_args_list for item in call.args[0]
        ]

    delivered.sort(key=lambda response: response.client_id)
    assert [response.client_id for response in delivered] == [7, 8]
    assert delivered[0] is final
    assert isinstance(delivered[1].error_msg, RankFailureError)
    assert worker.outstanding_requests() == {}
